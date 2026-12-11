#pragma once
// CUDA route of solver: device-owned factor, triangular solves and PCG.
#include "apxchol/solver/solve.h"
#include "apxchol/detail/buffer.h"
#include "apxchol/detail/checkpoint.h"
#include "apxchol/detail/csc_matrix.h"
#include "apxchol/detail/dense.h"
#include "apxchol/solver/cuda_context.h"
#include "apxchol/solver/pcg_cuda.h"
#include "apxchol/solver/detail/device_memory_error.h"
#include "apxchol/solver/detail/gpu_diagnostics.h"
#include "apxchol/solver/detail/pcg_reduction.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <exception>
#include <thread>
#include <omp.h>
#include <chrono>
#include <cstdio>
#include <memory>
#include <optional>
#include <span>
#include <system_error>
#include <stdexcept>
#include <string>
#include <vector>

namespace apxchol::detail {

// A factor whose last kDataflowTailMaxRows rows span at least this many
// elimination rounds gets a dense tail of that size. The reverse sweep waits
// once per round, so most of its waiting sits in such a tail. On the test
// suite's GKS factors, graphs and 3-D grids span 136 to 1,987 rounds there,
// and 2-D grids, FEM, circuit and IPM operators 43 to 77.
inline constexpr std::size_t kDenseTailMinRounds = 128;

/// First column of F's dense tail, or -1. By default the tail is the
/// trailing dependency chain: the columns of its last single-vertex rounds
/// and any columns after the last round, which are eliminated one at a
/// time. When the last kDataflowTailMaxRows rows span at least
/// kDenseTailMinRounds rounds (a column after the last round counts as
/// one), the tail is those rows. The rounds are saved with the factor, so a
/// fresh, reloaded or adopted factor gets the same tail.
inline std::int64_t cuda_dense_tail_begin(const factorization& F) {
    if (F.rounds.empty()) return -1;
    const std::size_t m = static_cast<std::size_t>(F.L.rows()) - !F.sddm;
    std::size_t end = 0;
    for (const auto& round : F.rounds) end += round.is_size;
    if (m >= 2 * std::size_t(kDataflowTailMaxRows)) {
        const std::size_t lo = m - kDataflowTailMaxRows;
        std::size_t rounds = end < m ? m - std::max(end, lo) : 0, last = end;
        for (auto r = F.rounds.rbegin(); r != F.rounds.rend() && last > lo; ++r) {
            rounds += r->is_size && last - r->is_size < m;
            last -= r->is_size;
        }
        if (rounds >= kDenseTailMinRounds) return static_cast<std::int64_t>(lo);
    }
    std::size_t begin = end;
    for (auto r = F.rounds.rbegin(); r != F.rounds.rend() && r->is_size <= 1; ++r)
        begin -= r->is_size;
    return begin < m ? static_cast<std::int64_t>(begin) : -1;
}

// solver validates options and arguments, selects the route and rejects
// overlapping calls; the route trusts its arguments. Copies share the
// factor and operator and own their device workspace and stream.
class cuda_route {
public:
    // Panel widths solve_columns and apply_columns accept, widest first.
    static constexpr std::array<int, 6> solve_widths{32, 16, 8, 4, 2, 1};
    static constexpr std::array<int, 1> apply_widths{1};

    /// Factorizes A on the device, or uploads the host factor F when it is
    /// not null (exactly, if F is an installed factor). cp receives setup
    /// timings and is not retained.
    cuda_route(csc_ref<double> A, const solve_options& opts,
                      checkpoint* cp, factorization* F)
        : opts_(opts.factor_opts) {
        auto factor = std::make_shared<factorization>();
        // An adopted host factor gives the scaling reference itself. A factor
        // built on the device leaves it to the operator it was built from.
        double fp32_reference = gpu_scaling::operator_reference_scale(A);
        if (F) {
            if (factorization_access::device_factor(*F))
                throw std::invalid_argument("apxchol: supply a host factor without a device capsule");
            if (!F->sddm && F->L.rows() == 1)
                throw std::invalid_argument("CUDA cannot adopt a scalar Laplacian factor");
            *factor = std::move(*F);
            if (factor->L.has_values()) {
                const auto rows = static_cast<node_index>(factor->L.rows());
                fp32_reference = gpu_scaling::factor_reference_scale(
                    *factor, factor->sddm ? rows : rows - 1);
            }
            install_factor(*factor, cp);
        } else {
            factorize(*factor, A, cp);
        }
        F_ = std::move(factor);
        // Lumping changes only the factorization; the GPU operator uses A itself.
        if (cp) { cp->descend("setup"); cp->tick(); }
        const auto operator_setup_begin = gpu_setup_diagnostic_clock::now(opts_.verbose);
        gpcg_.setup(A, F_->perm, opts_.verbose, fp32_reference);
        if (cp) { (*cp)("gpu_pcg_setup"); cp->ascend(); }
        if (opts_.verbose) {
            const double operator_setup_wall_s = std::chrono::duration<double>(
                gpu_setup_diagnostic_clock::now(opts_.verbose) - operator_setup_begin).count();
            // Host API interval, disjoint from factorize/install. The device
            // builder completes inside setup. Common benchmark timing adds its
            // own completion boundary.
            std::fprintf(stderr,
                "[gpu-operator-setup-receipt] operator_setup_wall_s=%.17g\n",
                operator_setup_wall_s);
        }
    }

    /// Solves the columns of B, a panel of one of solve_widths, into X.
    /// timings, when not null, receives the PCG checkpoints.
    void solve_columns(const_matrix_ref B, matrix_ref X, const const_matrix_ref* X0,
                       std::span<solve_result> results, checkpoint* timings,
                       double tol, int max_iter) {
        if (const std::int64_t width = fitting_width(B.cols()); width < B.cols()) {
            for (std::int64_t first = 0; first < B.cols(); first += width) {
                std::optional<const_matrix_ref> initial;
                if (X0) initial.emplace(X0->middle_cols(first, width));
                solve_columns(B.middle_cols(first, width), X.middle_cols(first, width),
                              initial ? &*initial : nullptr, results.subspan(first, width),
                              timings, tol, max_iter);
            }
            return;
        }
        if (timings) { timings->descend("pcg"); timings->tick(); }
        const auto run = [&]<unsigned Columns>() {
            std::array<int, Columns> iterations{};
            std::array<double, Columns> residuals{};
            gpcg_.solve_panel<Columns>(*this, B, X, tol, max_iter, iterations, residuals,
                                       !F_->sddm, X0);
            for (unsigned q = 0; q < Columns; ++q) {
                results[q].iterations = iterations[q];
                results[q].residual = residuals[q];
                results[q].converged = residuals[q] < tol;
            }
        };
        if (B.cols() == 32) run.template operator()<32>();
        else if (B.cols() == 16) run.template operator()<16>();
        else if (B.cols() == 8) run.template operator()<8>();
        else if (B.cols() == 4) run.template operator()<4>();
        else if (B.cols() == 2) run.template operator()<2>();
        else run.template operator()<1>();
        if (timings) { (*timings)("gpu_pcg_loop"); timings->ascend(); }
        for (auto& result : results) result.backend = solve_backend::gpu;
    }

    /// Solves every column of B into X. A call with two or more full 32-column
    /// panels keeps up to kMaxConcurrentPanels of them in flight, each on a copy
    /// of this route with its own stream and workspace. The 32-column path is
    /// fixed for the whole call before any panel starts, and a copy is used only
    /// if it holds the same path, so results do not depend on how many panels
    /// run at once. Narrower panels for the remaining columns follow on this route.
    void solve_all(const_matrix_ref B, matrix_ref X, const const_matrix_ref* X0,
                   std::span<solve_result> results, checkpoint* timings,
                   double tol, int max_iter) {
        std::int64_t first = 0;
        const std::int64_t panels = B.cols() / 32;
        if (panels >= 1 && fitting_width(32) == 32) {
            // #177's first iterations apply to SDDM solves without an initial guess.
            const auto path = gpcg_.hold_panel_path(F_->sddm && !X0 && max_iter > 0);
            const struct release {
                cuda_pcg& pcg;
                ~release() { pcg.release_panel_path(); }
            } held{gpcg_};
            std::vector<std::unique_ptr<cuda_route>> copies;
            const auto wanted = std::min<std::int64_t>(panels, kMaxConcurrentPanels);
            while (std::int64_t(copies.size()) + 1 < wanted) {
                auto copy = copy_with_path(path, F_->sddm && !X0 && max_iter > 0);
                if (!copy) break;
                copies.push_back(std::move(copy));
            }
            if (timings) { timings->descend("pcg"); timings->tick(); }
            run_panels(copies, B, X, X0, results, tol, max_iter, panels);
            if (timings) { (*timings)("gpu_pcg_loop"); timings->ascend(); }
            first = panels * 32;
        }
        while (first < B.cols()) {
            const int width = *std::find_if(solve_widths.begin(), solve_widths.end(),
                [&](int w) { return w <= B.cols() - first; });
            std::optional<const_matrix_ref> initial;
            if (X0) initial.emplace(X0->middle_cols(first, width));
            solve_columns(B.middle_cols(first, width), X.middle_cols(first, width),
                          initial ? &*initial : nullptr, results.subspan(first, width),
                          timings, tol, max_iter);
            first += width;
        }
    }

    /// z = M^{-1} r for one column, through host-side permutation and centering:
    /// Laplacian center → P → L^{-1} → L^{-T} → P^{-1} → center; SDDM skips centering.
    void apply_columns(const_matrix_ref R, matrix_ref Z) {
        const std::int64_t n = R.rows();
        const auto size = static_cast<std::size_t>(n);
        buffer<double> b(size), z(size);
        const auto r = R.col(0);
        for (std::int64_t v = 0; v < n; ++v) b[v] = r[v];
        const node_index* P = F_->perm.data();
        const bool center = !F_->sddm;
        const int workers = cpu_solve_threads(n);
        const std::size_t need = part_capacity();
        if (part_.size() < need) part_.resize(need);
        scratch_.resize(n);
        const double mean = center
            ? det_sum_columns<1>(b.data(), n, part_.data())[0] / static_cast<double>(n) : 0.0;
        #pragma omp parallel for schedule(static) if(workers > 1) num_threads(workers)
        for (std::int64_t v = 0; v < n; ++v)
            z[P[v]] = b[v] - (center ? mean : 0.0);
        trsv_.solve_LLt(z.data(), scratch_.data(), gpcg_.stream(), gpcg_.fp32_reference());
        double* out = scratch_.data();
        if (!F_->sddm) out[n - 1] = 0.0;
        const double shift = center
            ? det_sum_columns<1>(out, n, part_.data())[0] / static_cast<double>(n) : 0.0;
        #pragma omp parallel for schedule(static) if(workers > 1) num_threads(workers)
        for (std::int64_t v = 0; v < n; ++v)
            z[v] = out[P[v]] - shift;
        const auto column = Z.col(0);
        for (std::int64_t v = 0; v < n; ++v) column[v] = z[v];
    }

    /// Shares the factor, the device triangular-solve storage and the device
    /// operator; allocates this copy's device workspace and stream.
    cuda_route(const cuda_route& other)
        : opts_(other.opts_), F_(other.F_), trsv_(other.trsv_), gpcg_(other.gpcg_) {}

    /// Permutation, rounds and flags; L keeps only its column pointers.
    const factorization& factor() const { return *F_; }
    /// The installed preconditioner (factorization.h), downloaded from the
    /// device triangular solves on each call.
    factorization installed_factor() const {
        factorization F;
        F.perm = F_->perm;
        F.sddm = F_->sddm;
        F.lumped_offdiag = F_->lumped_offdiag;
        F.rounds = F_->rounds;
        F.storage = factor_storage();
        trsv_.export_installed(F.L, static_cast<node_index>(F_->perm.size()), F.scale);
        return F;
    }
    /// Entries of installed_factor().L.
    std::uint64_t factor_nnz() const { return trsv_.stored_nnz(); }
    factor_storage_type factor_storage() const {
        return trsv_.fp16() ? factor_storage_type::fp16 : factor_storage_type::fp32;
    }
    /// The device triangular solves; cuda_pcg calls solve_LLt_dev through it.
    const cuda_sptrsv& trsv() const { return trsv_; }
    const cuda_pcg& pcg() const { return gpcg_; }
    /// The original operator in FP64 CSC, downloaded from the device.
    csc_matrix<double> original_operator() const;

private:
    // Most 32-column panels kept in flight by one solve_all call.
    static constexpr std::int64_t kMaxConcurrentPanels = 4;

    // A copy that holds a 32-column workspace and the same path, leaving an
    // eighth of the device free; null when it does not fit.
    std::unique_ptr<cuda_route> copy_with_path(const cuda_pcg::panel_path& path, bool recurrence) {
        try {
            auto copy = std::make_unique<cuda_route>(*this);
            copy->trsv_.reserve_panel(32);
            copy->gpcg_.reserve_panel(32);
            if (copy->gpcg_.hold_panel_path(recurrence) != path) return nullptr;
            const cuda_device_scope device(copy->gpcg_.device(), cuda_device_scope::checked{});
            std::size_t free = 0, total = 0;
            if (cudaMemGetInfo(&free, &total) != cudaSuccess || free < total / 8) {
                (void)cudaGetLastError();
                return nullptr;
            }
            return copy;
        } catch (const device_memory_error&) {
            (void)cudaGetLastError();
        } catch (const std::overflow_error&) {
        }
        return nullptr;
    }

    // Workers take full panels in order from a shared counter. The first
    // error stops the others from taking more and is rethrown here.
    void run_panels(std::vector<std::unique_ptr<cuda_route>>& copies,
                    const_matrix_ref B, matrix_ref X, const const_matrix_ref* X0,
                    std::span<solve_result> results, double tol, int max_iter,
                    std::int64_t panels) {
        const int workers = static_cast<int>(copies.size()) + 1;
        const int threads = std::max(1, omp_get_max_threads() / workers);
        std::atomic<std::int64_t> next{0};
        std::atomic<bool> failed{false};
        std::vector<std::exception_ptr> errors(workers);
        const auto work = [&](cuda_route& route, int worker) {
            const int previous = omp_get_max_threads();
            omp_set_num_threads(threads);
            try {
                while (!failed.load()) {
                    const std::int64_t panel = next.fetch_add(1);
                    if (panel >= panels) break;
                    const std::int64_t first = panel * 32;
                    std::optional<const_matrix_ref> initial;
                    if (X0) initial.emplace(X0->middle_cols(first, 32));
                    route.solve_columns(B.middle_cols(first, 32), X.middle_cols(first, 32),
                                        initial ? &*initial : nullptr,
                                        results.subspan(first, 32), nullptr, tol, max_iter);
                }
            } catch (...) {
                errors[worker] = std::current_exception();
                failed = true;
            }
            omp_set_num_threads(previous);
        };
        std::vector<std::thread> pool;
        pool.reserve(copies.size());
        // A thread that cannot start leaves its panels to the running workers.
        for (std::size_t k = 0; k < copies.size(); ++k) {
            try {
                pool.emplace_back(work, std::ref(*copies[k]), static_cast<int>(k) + 1);
            } catch (const std::system_error&) {
                break;
            }
        }
        work(*this, 0);
        for (auto& thread : pool) thread.join();
        for (const auto& error : errors)
            if (error) std::rethrow_exception(error);
    }

    // Reserves device workspace for the widest panel, halving from columns,
    // that the device can hold and the packed 32-bit indices can address,
    // before any solving starts. Both reservations keep the previous
    // workspace on failure. Panels of four or fewer columns are never narrowed.
    std::int64_t fitting_width(std::int64_t columns) {
        std::int64_t width = columns;
        for (; width > 4; width /= 2) {
            bool trsv_reserved = false;
            try {
                trsv_.reserve_panel(static_cast<unsigned>(width));
                trsv_reserved = true;
                gpcg_.reserve_panel(static_cast<unsigned>(width));
                break;
            } catch (const device_memory_error&) {
                (void)cudaGetLastError();
            } catch (const std::overflow_error&) {
            }
            // A triangular-solve workspace reserved before PCG failed would
            // otherwise hold memory the narrower panel needs. A failed
            // triangular-solve reservation keeps its previous workspace.
            if (trsv_reserved) trsv_.release_panel();
        }
        return width;
    }

    void factorize(factorization& F, csc_ref<double> A, checkpoint* cp) {
        [[maybe_unused]] const auto factorize_install_begin =
            gpu_setup_diagnostic_clock::now(opts_.verbose);
        cuda_context::prewarm();
        F = factorize_for_solver(A, opts_, cp, setup_route::gpu);
        // Reject inadmissible factors before installation can initialize
        // CUDA or upload host arrays.
        const auto& device = factorization_access::device_factor(F);
        if (!device || device.use_count() != 1 || device->empty())
            throw std::invalid_argument("GPU route requires a unique nonempty device-owned factor");
        install_factor(F, cp);
        // Complete the adopted factor's queued setup work before returning.
        const auto setup_completion = cudaDeviceSynchronize();
        if (setup_completion != cudaSuccess)
            throw std::runtime_error(std::string("GPU setup completion: ") +
                                     cudaGetErrorString(setup_completion));
        if (cp) { cp->descend("setup"); (*cp)("gpu_setup_complete"); cp->ascend(); }
        if (opts_.verbose) {
            // Host API duration; device-adopted setup additionally completed its work.
            const double factorize_install_wall_s = std::chrono::duration<double>(
                gpu_setup_diagnostic_clock::now(opts_.verbose) - factorize_install_begin).count();
            const auto& drop = trsv_.drop_stats();
            std::fprintf(stderr,
                "[gpu-setup-receipt] factorize_install_wall_s=%.17g "
                "n=%lld rounds=%zu raw_factor_nnz=%zu stored_nnz=%llu adopted=%d "
                "fp16=%d host_factor_array_bytes=%zu adoption_download_bytes=%zu "
                "factor_drop_rel=%.17g dropped_threshold=%llu dropped_flush=%llu\n",
                factorize_install_wall_s, static_cast<long long>(F.perm.size()),
                F.rounds.size(), static_cast<std::size_t>(F.L.nonZeros()),
                static_cast<unsigned long long>(trsv_.stored_nnz()),
                trsv_.adopted_device_factor() ? 1 : 0, trsv_.fp16() ? 1 : 0,
                F.L.row_indices().size() * sizeof(node_index) + F.L.values().size() * sizeof(factor_value_t),
                trsv_.adoption_host_download_bytes(), drop.rel,
                static_cast<unsigned long long>(drop.dropped_threshold),
                static_cast<unsigned long long>(drop.dropped_flush));
        }
    }

    /// Device triangular-solve setup from F: adopts its device capsule, or
    /// uploads its host arrays.
    void install_factor(factorization& F, checkpoint* cp) {
        // SpTRSV setup is setup work: record it under "setup" so the
        // setup/solve split stays complete.
        if (cp) { cp->descend("setup"); cp->tick(); }
        // Device init, on its OWN checkpoint label. CUDA creates the primary
        // context lazily inside the first CUDA call. factorize() prewarms it
        // on a helper thread; pay only the REMAINING wait here, under
        // "cuda_init", so sptrsv_setup below reports its own work only.
        const double cuda_init_s = cuda_context::ensure_context();
        if (cp) (*cp)("cuda_init");
        if (opts_.verbose)
            std::fprintf(stderr, "[sptrsv-setup gpu] %-22s %8.2f ms  (context creation %.2f ms)\n",
                         "cuda_init", cuda_init_s * 1e3, cuda_context::context_seconds() * 1e3);
        auto& device = factorization_access::device_factor(F);
        const std::int64_t tail_begin = cuda_dense_tail_begin(F);
        if (device) {
            trsv_.setup_adopting_device_factor(std::move(*device), opts_, tail_begin);
            device.reset();
        } else {
            const auto n = static_cast<node_index>(F.L.rows());
            const node_index m = F.sddm ? n : n - 1;
            if (F.storage == factor_storage_type::automatic)
                trsv_.setup(F.L, m, opts_, tail_begin);
            else
                trsv_.install_exact(F.L, m, F.storage == factor_storage_type::fp16,
                                    F.scale.data(), opts_, tail_begin);
        }
        if (cp) { (*cp)("sptrsv_setup"); cp->ascend(); }
        // The device holds its own copy; installed_factor() downloads it.
        detail::sparse_csc_access::release_values(F.L);
        std::vector<float>().swap(F.scale);
    }

    factor_options opts_;
    // Shared by copies and immutable once constructed.
    std::shared_ptr<const factorization> F_;
    cuda_sptrsv trsv_;
    cuda_pcg gpcg_;
    // Host workspace of apply_columns.
    buffer<double> scratch_;
    std::vector<double> part_;
};
} // namespace apxchol::detail
