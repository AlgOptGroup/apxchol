#pragma once
// GPU-owned operator and reusable PCG workspace. Kernels use native FP64,
// fixed reductions and the shared device recurrence; the host reads only the
// completed state, once per batch of iterations. The core links cudart alone.

#include "apxchol/detail/buffer.h"
#include "apxchol/detail/csc_matrix.h"
#include "apxchol/detail/dense.h"
#include <cmath>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cuda_runtime.h>
#include <limits>
#include <memory>
#include <mutex>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

#include "apxchol/solver/pcg_cuda_kernels.h"
#include "apxchol/solver/panel.h"
#include "apxchol/solver/detail/cpu_parallel.h"
#include "apxchol/solver/detail/gpu_pcg.h"
#include "apxchol/solver/detail/pcg_restart.h"
#include "apxchol/solver/detail/gpu_scaling.h"
#include "apxchol/solver/detail/gpu_diagnostics.h"
#include "apxchol/solver/sptrsv/cuda.h"

namespace apxchol::detail {
class cuda_route;

#define APXCHOL_PCG_CUDA_CHECK(c)      apxchol::detail::check_cuda((c), #c)

/// All-on-device PCG. Construct once per matrix; reusable across solves.
class cuda_pcg {
    friend class cuda_route;
public:
    /// PCG iterations per host wait. A wait costs about 10 us and a skipped
    /// iteration after convergence 18-25 us; batches of 2-8 were within noise
    /// of each other and 16-32 slowed small systems.
    static constexpr unsigned batch_iterations = 4;

    cuda_pcg() = default;
    /// Shares the device operator, which is read-only after setup, and
    /// allocates its own vectors and stream, so copies solve concurrently.
    cuda_pcg(const cuda_pcg& other)
        : n_(other.n_), narrow_(other.narrow_), op_(other.op_), spmv_lanes_(other.spmv_lanes_) {
        if (!other.ready_) return;
        device_ = other.device_;
        const detail::cuda_device_scope device(device_, detail::cuda_device_scope::checked{});
        try {
            APXCHOL_PCG_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
            reserve_columns(1);
        } catch (...) {
            destroy();
            throw;
        }
        ready_ = true;
    }
    cuda_pcg& operator=(const cuda_pcg&) = delete;
    ~cuda_pcg() { destroy(); }

    /// Build the device-side full-symmetric CSR of the PERMUTED input
    /// (A_perm = P L P^T). The apxchol factor was built on A_perm, so the
    /// preconditioner's trsv_.solve_LLt_dev expects permuted input and gives
    /// permuted output. Running PCG entirely in permuted space lets us avoid
    /// per-iter permute/unpermute on device.
    /// fp32_reference is the gpu_scaling::reference_scale of the
    /// preconditioner the solves will use, 1 when the caller has none.
    void setup(csc_ref<double> L,
               const std::vector<node_index>& perm, bool verbose = false,
               double fp32_reference = 1.0)
    {
        destroy();
        n_ = static_cast<int64_t>(L.n);

        // This owner has one operator-construction route. Unsupported stored
        // formats fail before PCG state is allocated; no host CSR is built.
        if constexpr (sizeof(node_index) != sizeof(std::uint32_t))
            throw std::invalid_argument("GPU PCG requires 32-bit node indices; request CPU explicitly");
        if (static_cast<std::uint64_t>(L.n) > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
            static_cast<std::uint64_t>(L.nnz()) > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
            perm.size() < static_cast<std::size_t>(n_))
            throw std::invalid_argument("GPU PCG requires a compressed square int32-sized operator and a complete permutation");
        // The device builder reads int offsets; narrow 64-bit ones.
        std::vector<int> narrowed_offsets;
        const int* offsets = reinterpret_cast<const int*>(L.ptr);
        if constexpr (sizeof(edge_index) != sizeof(int)) {
            narrowed_offsets.assign(L.ptr, L.ptr + static_cast<std::size_t>(n_) + 1);
            offsets = narrowed_offsets.data();
        }

        // Allocate the permutation before accepting device ownership. The
        // factor supplied this validated bijection; the builder checks the CSC.
        auto op = std::make_shared<operator_storage>();
        op->perm.assign(perm.begin(), perm.begin() + n_);
        APXCHOL_PCG_CUDA_CHECK(cudaGetDevice(&device_));
        op->device = device_;
        op->fp32_reference = fp32_reference;
        if (!cuda_pcg_kernels::try_build_permuted_operator_csr(
                static_cast<int>(n_), static_cast<int>(L.nnz()),
                offsets, reinterpret_cast<const int*>(L.idx), L.val,
                reinterpret_cast<const std::uint32_t*>(perm.data()), -1, op->matrix))
            throw std::invalid_argument("GPU PCG requires sorted, unique, fully paired CSC storage; request CPU explicitly");
        op_ = std::move(op);
        APXCHOL_PCG_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));

        spmv_lanes_ = cuda_pcg_kernels::spmv_lanes_for(n_ > 0 ? static_cast<double>(op_->matrix.nnz) / static_cast<double>(n_) : 1.0);
        // Scalar-only sessions retain one column of storage. The first panel
        // grows this same workspace transactionally, then reuses it.
        reserve_columns(1);

        // Complete owned setup before returning, including direct cuda_pcg
        // callers. The input CSC storage may end immediately after this call.
        APXCHOL_PCG_CUDA_CHECK(cudaDeviceSynchronize());
        if (verbose)
            std::fprintf(stderr, "[gpu-operator-builder] route=device completion_wait=1\n");
        ready_ = true;
    }

    /// Solve A*X = B for 1, 2, 4, 8, 16 or 32 columns via PCG using a
    /// device-capable preconditioner, whose `trsv().solve_LLt_dev` runs per
    /// iteration. Reports iteration counts and final relative residuals.
    template<unsigned Columns, class Precond>
    void solve_panel(const Precond& precond, const_matrix_ref b_host, matrix_ref x_host,
                    double tol, int max_iter, std::array<int, Columns>& iterations,
                    std::array<double, Columns>& residuals, bool laplacian,
                    const const_matrix_ref* x0 = nullptr) {
        solve_columns<Columns>(precond, b_host, x_host, tol, max_iter, iterations,
                               residuals, laplacian, x0);
    }

    bool ready() const { return ready_; }
    int64_t n() const { return n_; }
    /// Reference magnitude of the FP32 sweeps' input (gpu_scaling.h).
    double fp32_reference() const { return op_ ? op_->fp32_reference : 1.0; }
    /// Grows this copy's workspace to hold a panel of this many columns. On
    /// device_memory_error or overflow_error the previous workspace stays in use.
    void reserve_panel(unsigned columns) {
        if (std::uint64_t(n_) > std::numeric_limits<unsigned>::max() / columns)
            throw std::overflow_error("GPU RHS panel exceeds packed index range");
        const detail::cuda_device_scope device(device_, detail::cuda_device_scope::checked{});
        reserve_columns(columns);
    }
    int64_t nnz() const { return op_ ? op_->matrix.nnz : 0; }
    /// Operator storage precision resolved at setup (FP32 only when exact).
    bool fp32_operator() const { return op_ && op_->matrix.fp32; }
    /// This copy's stream; every solve is ordered on it.
    cudaStream_t stream() const { return stream_; }
    /// Device operator values; copies share them.
    const void* device_operator_values() const {
        return !op_ ? nullptr : op_->matrix.fp32 ? static_cast<const void*>(op_->matrix.values_f32)
                                                 : static_cast<const void*>(op_->matrix.values_f64);
    }
    /// Threads per row of the SpMV resolved from the average row length.
    int spmv_lanes() const { return spmv_lanes_; }
    /// The device this copy's operator and workspace live on.
    int device() const { return device_; }

    /// The memory-dependent choices of a 32-column solve.
    struct panel_path {
        bool subtotals = false;   // shared subtotal plan and this copy's flags
        bool recurrence = false;  // #177's first iterations, workspace held
        bool operator==(const panel_path&) const = default;
    };
    /// Fixes this copy's 32-column path until release_panel_path(), so every
    /// panel of one call takes the same path whatever memory other copies
    /// hold. Builds the shared subtotal plan first, which only the first
    /// caller does. recurrence requests the #177 workspace; the caller passes
    /// false when the call is not eligible for it.
    panel_path hold_panel_path(bool recurrence) {
        const detail::cuda_device_scope device(device_, detail::cuda_device_scope::checked{});
        panel_path path;
        if (subtotal_eligible()) {
            build_subtotals();
            path.subtotals = subtotals_ready();
        }
        if (recurrence) {
            recurrence_ = apxchol::detail::cuda_panel::acquire(op_->pair_cache, stream_,
                static_cast<int>(n_), op_->matrix, spmv_lanes_);
            path.recurrence = recurrence_ != nullptr;
        }
        held_ = true;
        return path;
    }
    /// Returns to choosing per call; frees the held recurrence workspace.
    void release_panel_path() noexcept {
        const detail::cuda_device_scope device(device_, device_ >= 0);
        recurrence_.reset();
        held_ = false;
    }

private:
    template<unsigned Columns, class Precond>
    void solve_columns(const Precond& precond, const_matrix_ref b_host, matrix_ref x_host,
                       double tol, int max_iter, std::array<int, Columns>& iterations,
                       std::array<double, Columns>& residuals, bool laplacian,
                       const const_matrix_ref* x0) {
        auto stopped = solve_columns_once<Columns>(precond, b_host, x_host, tol, max_iter,
                                                    iterations, residuals, laplacian, x0);
        for (unsigned q = 0; q < Columns; ++q) {
            buffer<double> solution;
            const auto output = x_host.col(q);
            const auto restart = [&](int progress, int remaining) {
                return detail::pcg_restart(stopped[q], residuals[q] < tol, residuals[q],
                                           progress, remaining);
            };
            detail::pcg_continue(iterations[q], max_iter, restart, [&](int remaining) {
                if (solution.empty()) {
                    solution.resize(static_cast<std::size_t>(n_));
                    for (int64_t v = 0; v < n_; ++v) solution[v] = output[v];
                }
                const matrix_ref current(solution.data(), n_);
                const const_matrix_ref rhs = b_host.col(q), initial = current;
                std::array<int, 1> count{};
                std::array<double, 1> residual{};
                const auto next = solve_columns_once<1>(precond, rhs, current, tol,
                    remaining, count, residual, laplacian, &initial);
                residuals[q] = residual[0];
                stopped[q] = next[0];
                return count[0];
            });
            if (!solution.empty())
                for (int64_t v = 0; v < n_; ++v) output[v] = solution[v];
        }
    }

    template<unsigned Columns, class Precond>
    std::array<bool, Columns> solve_columns_once(const Precond& precond,
                       const_matrix_ref b_host, matrix_ref x_host, double tol, int max_iter,
                       std::array<int, Columns>& iterations,
                       std::array<double, Columns>& residuals, bool laplacian,
                       const const_matrix_ref* x0) {
        static_assert(Columns == 1 || Columns == 2 || Columns == 4 ||
                      Columns == 8 || Columns == 16 || Columns == 32);
        if (std::uint64_t(n_) > std::numeric_limits<unsigned>::max() / Columns)
            throw std::overflow_error("GPU RHS panel exceeds packed index range");
        if (!ready_) throw std::logic_error("apxchol: cuda_pcg::solve called before setup()");
        if (b_host.rows() != n_ || b_host.cols() != Columns ||
            x_host.rows() != n_ || x_host.cols() != Columns ||
            (x0 && (x0->rows() != n_ || x0->cols() != Columns)))
            throw std::invalid_argument("cuda_pcg::solve: dimensions mismatch");
        const detail::cuda_device_scope device(device_, detail::cuda_device_scope::checked{});
        reserve_columns(Columns);
        const auto& perm = op_->perm;
        // Row-interleaved host panel: entry (v, q) at v * Columns + q.
        buffer<double> packed(static_cast<std::size_t>(n_) * Columns);
        const auto lane = [&](buffer<double>& panel, unsigned q) {
            return matrix_ref(panel.data() + q, n_, 1, Columns, n_ * Columns);
        };
        std::array<double, Columns> scales{}, bnorm{}, max_b{}, max_x0{};
        bool any_active = false, any_warm = false;
        std::fill_n(h_state_, Columns, cuda_pcg_kernels::solve_state{});
        // perm is a bijection, so rows write disjoint panel entries. A maximum
        // does not depend on the order in which the team folds it.
        const int workers = detail::cpu_solve_threads(static_cast<std::size_t>(n_) * Columns);
        // One slot per requested worker: the team is never larger.
        std::vector<std::array<double, Columns>> part_b(workers), part_x0(workers);
        #pragma omp parallel if(workers > 1) num_threads(workers)
        {
            std::array<double, Columns> local_b{}, local_x0{};
            #pragma omp for schedule(static) nowait
            for (int64_t v = 0; v < n_; ++v) {
                for (unsigned q = 0; q < Columns; ++q) {
                    const double rhs = b_host(v, q);
                    packed[perm[v] * Columns + q] = rhs;
                    local_b[q] = std::max(local_b[q], std::abs(rhs));
                    if (x0) local_x0[q] = std::max(local_x0[q], std::abs((*x0)(v, q)));
                }
            }
            part_b[omp_get_thread_num()] = local_b;
            part_x0[omp_get_thread_num()] = local_x0;
        }
        for (int t = 0; t < workers; ++t)
            for (unsigned q = 0; q < Columns; ++q) {
                max_b[q] = std::max(max_b[q], part_b[t][q]);
                max_x0[q] = std::max(max_x0[q], part_x0[t][q]);
            }
        for (double maximum : max_b) any_active |= maximum != 0;
        if (!any_active) {
            for (int64_t q = 0; q < x_host.cols(); ++q)
                for (int64_t v = 0; v < n_; ++v) x_host(v, q) = 0.0;
            iterations.fill(0);
            residuals.fill(0);
            return {};
        }
        const std::size_t vector_bytes = n_ * Columns * sizeof(double);
        APXCHOL_PCG_CUDA_CHECK(cudaMemcpyAsync(vectors_.rhs, packed.data(), vector_bytes, cudaMemcpyHostToDevice, stream_));
        for (unsigned q = 0; q < Columns; ++q) {
            scales[q] = 1;
            bnorm[q] = 1; // Inactive zero columns never divide by a zero norm.
            if (max_b[q] == 0) continue;
            scales[q] = detail::gpu_scaling::fp32_scale(std::max(max_b[q], max_x0[q]),
                                                         op_->fp32_reference);
            // The norm does not depend on the row order, so fold the caller's
            // contiguous column instead of a strided lane of the panel.
            bnorm[q] = detail::gpu_scaling::scaled_norm(b_host.col(q), scales[q]);
            if (!std::isnormal(bnorm[q] * bnorm[q]))
                throw std::invalid_argument("CUDA solve: RHS and initial guess exceed the common scaling range");
            auto& st = h_state_[q];
            st.thr = tol;
            st.active = 1;
            if (max_x0[q] != 0) { st.alpha = 1; any_warm = true; }
        }
        cuda_pcg_kernels::initialize<Columns>(stream_, n_, vectors_, scales);
        APXCHOL_PCG_CUDA_CHECK(cudaMemcpyAsync(vectors_.state, h_state_, Columns * sizeof(*vectors_.state), cudaMemcpyHostToDevice, stream_));
        // Width changes reinterpret the reused storage; clear every grounded
        // coordinate on entry rather than inheriting a prior width's contents.
        constexpr bool narrow = iteration<Precond, Columns>::narrow_z;
        use_preconditioned(narrow);
        if (laplacian && n_) {
            if (narrow)
                APXCHOL_PCG_CUDA_CHECK(cudaMemsetAsync(vectors_.preconditioned + (n_ - 1) * Columns, 0, Columns * sizeof(float), stream_));
            else
                APXCHOL_PCG_CUDA_CHECK(cudaMemsetAsync(vectors_.z + (n_ - 1) * Columns, 0, Columns * sizeof(double), stream_));
        }
        iteration<Precond, Columns> commands{*this, precond, bnorm};
        buffer<double> warm;
        if (any_warm) {
            warm.resize(static_cast<std::size_t>(n_) * Columns);
            for (int64_t v = 0; v < n_; ++v)
                for (unsigned q = 0; q < Columns; ++q)
                    warm[perm[v] * Columns + q] = h_state_[q].alpha ? (*x0)(v, q) * scales[q] : 0;
            if (laplacian)
                for (unsigned q = 0; q < Columns; ++q)
                    if (h_state_[q].alpha) {
                        const auto column = lane(warm, q);
                        const double mean = vec::mean(column);
                        for (int64_t v = 0; v < n_; ++v) column[v] -= mean;
                    }
            APXCHOL_PCG_CUDA_CHECK(cudaMemcpyAsync(vectors_.p, warm.data(), vector_bytes, cudaMemcpyHostToDevice, stream_));
            // alpha=1 only for warm columns; cold p=0 and alpha=0. Their
            // iteration-zero convergence check is suppressed by finalize.
            cuda_pcg_kernels::step<Columns>(stream_, detail::gpu_pcg::operation::multiply, n_,
                vectors_, op_->matrix, spmv_lanes_);
            commands.step(detail::gpu_pcg::operation::residual);
            commands.finalize(detail::gpu_pcg::kFinalizeCheck, 0);
        }
        std::array<bool,Columns> exhausted{};
        bool used_panel=false;
        if constexpr(Columns==32) {
            if(!laplacian && !x0 && max_iter>0 && spmv_lanes_==32) {
                unsigned zeros=0;
                for(unsigned q=0;q<32;++q)if(max_b[q]==0)zeros|=1u<<q;
                if(!held_ || recurrence_)
                used_panel=apxchol::detail::cuda_panel::run(op_->pair_cache,stream_,n_,vectors_,op_->matrix,spmv_lanes_,bnorm,zeros,
                    max_iter,&commands,[](void* ptr,double* z){
                        auto& cmd=*static_cast<iteration<Precond,32>*>(ptr);
                        auto& v=cmd.s.vectors_;
                        cmd.precond.trsv().template solve_LLt_dev<32>(v.r,z,&v.state->active,
                            sizeof(cuda_pcg_kernels::solve_state)/sizeof(unsigned),cmd.s.stream_);
                    },[](void* ptr){static_cast<iteration<Precond,32>*>(ptr)->step(detail::gpu_pcg::operation::multiply);}, exhausted,
                    recurrence_.get());
            }
        }
        if(!used_panel)detail::gpu_pcg::solve(commands,std::max(max_iter,0));
        cuda_pcg_kernels::finish<Columns>(stream_, n_, vectors_, op_->matrix, spmv_lanes_, laplacian, scales, bnorm);
        APXCHOL_PCG_CUDA_CHECK(cudaMemcpyAsync(h_state_, vectors_.state,
            Columns * sizeof(*vectors_.state), cudaMemcpyDeviceToHost, stream_));
        APXCHOL_PCG_CUDA_CHECK(cudaMemcpyAsync(packed.data(), vectors_.x, vector_bytes, cudaMemcpyDeviceToHost, stream_));
        APXCHOL_PCG_CUDA_CHECK(cudaStreamSynchronize(stream_));
        for (unsigned q = 0; q < Columns; ++q) {
            if (h_state_[q].active & cuda_pcg_kernels::kSolutionOverflow)
                throw std::overflow_error("CUDA solve: solution exceeds the finite range");
            if (h_state_[q].active & cuda_pcg_kernels::kSolutionUnderflow)
                throw std::underflow_error("CUDA solve: solution underflows to zero");
        }
        #pragma omp parallel for schedule(static) if(workers > 1) num_threads(workers)
        for (int64_t v = 0; v < n_; ++v)
            for (unsigned q = 0; q < Columns; ++q)
                x_host(v, q) = packed[perm[v] * Columns + q];
        std::array<bool, Columns> stopped{};
        for (unsigned q = 0; q < Columns; ++q) {
            iterations[q] = h_state_[q].iters;
            residuals[q] = h_state_[q].rr;
            stopped[q] = h_state_[q].tolerance_stop != 0 || exhausted[q];
        }
        return stopped;
    }

    template<class Precond, unsigned Columns>
    struct iteration {
        static constexpr unsigned batch_iterations = cuda_pcg::batch_iterations;
        cuda_pcg& s;
        const Precond& precond;
        std::array<double, Columns> bnorm;
        // The triangular solve leaves its FP32 result unwidened when it can.
        static constexpr bool narrow_z = requires(const Precond& m, const double* input, float* output,
                                                  const unsigned* active, cudaStream_t stream) {
            m.trsv().template solve_LLt_dev_narrow<Columns>(input, output, active, 1u, stream);
        };
        void precondition() const {
            static_assert(sizeof(cuda_pcg_kernels::solve_state) % sizeof(unsigned) == 0);
            if constexpr (narrow_z)
                precond.trsv().template solve_LLt_dev_narrow<Columns>(s.vectors_.r, s.vectors_.preconditioned,
                    &s.vectors_.state->active, sizeof(cuda_pcg_kernels::solve_state) / sizeof(unsigned),
                    s.stream_);
            else
                precond.trsv().template solve_LLt_dev<Columns>(s.vectors_.r, s.vectors_.z,
                    &s.vectors_.state->active, sizeof(cuda_pcg_kernels::solve_state) / sizeof(unsigned),
                    s.stream_);
        }
        void finalize(unsigned mode, unsigned it) const {
            // Vector kernels run one thread per panel element.
            const int lanes = mode == detail::gpu_pcg::kFinalizeAlpha ? s.spmv_lanes_ : static_cast<int>(Columns);
            const int blocks = cuda_pcg_kernels::pcg_blocks(s.n_ * lanes);
            cuda_pcg_kernels::finalize<Columns>(s.stream_, s.vectors_.partial, blocks, s.vectors_.state, mode, it, bnorm);
        }
        void step(detail::gpu_pcg::operation op) const {
            if constexpr (Columns == 32) {
                if (op == detail::gpu_pcg::operation::multiply && s.subtotal_eligible()) {
                    s.build_subtotals();
                    if (s.subtotals_ready()) {
                        cuda_pcg_kernels::multiply_subtotals(s.stream_, static_cast<int>(s.n_),
                            s.vectors_, s.op_->matrix, *s.op_->subtotals, s.subtotal_flags_);
                        return;
                    }
                }
            }
            cuda_pcg_kernels::step<Columns>(s.stream_, op, s.n_, s.vectors_, s.op_->matrix, s.spmv_lanes_);
        }
        template<class Record>
        bool submit(bool, Record&& record) const {
            record();
            APXCHOL_PCG_CUDA_CHECK(cudaMemcpyAsync(s.h_state_, s.vectors_.state, Columns * sizeof(*s.vectors_.state), cudaMemcpyDeviceToHost, s.stream_));
            APXCHOL_PCG_CUDA_CHECK(cudaStreamSynchronize(s.stream_));
            bool active = false;
            for (unsigned q = 0; q < Columns; ++q) active |= s.h_state_[q].active != 0;
            return active;
        }
    };

    bool subtotal_eligible() const {
        return spmv_lanes_ == 32 && !op_->matrix.fp32 && n_ <= (1 << 20);
    }
    // Builds the shared plan on first use and this copy's flags once.
    void build_subtotals() {
        std::call_once(op_->subtotal_once, [&] {
            op_->subtotals = cuda_pcg_kernels::build_subtotals(static_cast<int>(n_), op_->matrix);
        });
        if (op_->subtotals && !subtotal_unavailable_ && !subtotal_flags_ && !held_)
            subtotal_unavailable_ = !optional_cuda_allocation(
                cudaMalloc(&subtotal_flags_, 2 * sizeof(unsigned)), "CUDA subtotal flags");
    }
    bool subtotals_ready() const { return op_->subtotals && subtotal_flags_; }

    static void release_workspace(cuda_pcg_kernels::workspace& vectors, cuda_pcg_kernels::solve_state*& host) noexcept {
        for (void* pointer : std::initializer_list<void*>{vectors.x, vectors.r, vectors.ap,
                vectors.p, vectors.z, vectors.rhs, vectors.preconditioned, vectors.partial, vectors.state})
            if (pointer) (void)cudaFree(pointer);
        vectors = {};
        if (host) { (void)cudaFreeHost(host); host = nullptr; }
    }

    void reserve_columns(unsigned columns) {
        if (columns <= capacity_) return;
        cuda_pcg_kernels::workspace next{};
        cuda_pcg_kernels::solve_state* next_host = nullptr;
        try {
            for (double** pointer : {&next.x, &next.r, &next.p, &next.ap, &next.rhs})
                APXCHOL_PCG_CUDA_CHECK(cudaMalloc(pointer, columns * n_ * sizeof(double)));
            // One preconditioned-residual vector, in the precision in use.
            if (narrow_)
                APXCHOL_PCG_CUDA_CHECK(cudaMalloc(&next.preconditioned, columns * n_ * sizeof(float)));
            else
                APXCHOL_PCG_CUDA_CHECK(cudaMalloc(&next.z, columns * n_ * sizeof(double)));
            APXCHOL_PCG_CUDA_CHECK(cudaMalloc(&next.partial, columns * cuda_pcg_kernels::kMaxBlocks * sizeof(double)));
            APXCHOL_PCG_CUDA_CHECK(cudaMalloc(&next.state, columns * sizeof(cuda_pcg_kernels::solve_state)));
            APXCHOL_PCG_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&next_host),
                columns * sizeof(cuda_pcg_kernels::solve_state), cudaHostAllocDefault));
        } catch (...) {
            release_workspace(next, next_host);
            throw;
        }
        // Every solve reinitializes its inputs. Publish only after all new
        // allocations succeed; an allocation failure keeps the old owner usable.
        release_workspace(vectors_, h_state_);
        vectors_ = next;
        h_state_ = next_host;
        capacity_ = columns;
    }

    // Keeps the preconditioned residual in FP32 when the triangular solve
    // leaves its result unwidened, and in FP64 otherwise. A workspace is
    // reserved in FP64 until the first solve, so switching to FP32 frees
    // memory first and cannot run short of what was reserved.
    void use_preconditioned(bool narrow) {
        if (narrow == narrow_ && (narrow ? vectors_.preconditioned != nullptr : vectors_.z != nullptr)) return;
        if (narrow) {
            (void)cudaFree(vectors_.z);
            vectors_.z = nullptr;
            narrow_ = true;
            APXCHOL_PCG_CUDA_CHECK(cudaMalloc(&vectors_.preconditioned, capacity_ * n_ * sizeof(float)));
        } else {
            double* wide = nullptr;
            APXCHOL_PCG_CUDA_CHECK(cudaMalloc(&wide, capacity_ * n_ * sizeof(double)));
            (void)cudaFree(vectors_.preconditioned);
            vectors_.preconditioned = nullptr;
            vectors_.z = wide;
            narrow_ = false;
        }
    }

    void destroy() noexcept {
        // A failed setup may own arrays before ready_ becomes true.
        const detail::cuda_device_scope device(device_, device_ >= 0);
        release_workspace(vectors_, h_state_);
        recurrence_.reset();
        held_ = false;
        if (subtotal_flags_) (void)cudaFree(subtotal_flags_);
        subtotal_flags_ = nullptr;
        subtotal_unavailable_ = false;
        if (stream_) (void)cudaStreamDestroy(stream_);
        stream_ = nullptr;
        op_.reset();
        capacity_ = 0;
        spmv_lanes_ = 1;
        ready_ = false;
        device_ = -1;
    }

    // Shared by copies and freed by the last one: the permuted operator and
    // the host-side permutation map (perm.indices()) that permutes
    // b -> b_perm and x_perm -> x.
    struct operator_storage {
        int device = -1;
        cuda_pcg_kernels::operator_csr matrix;
        std::vector<node_index> perm;
        // gpu_scaling::reference_scale, fixed at setup.
        double fp32_reference = 1.0;
        mutable apxchol::detail::cuda_panel::Cache pair_cache;
        mutable std::once_flag subtotal_once;
        mutable std::shared_ptr<const cuda_pcg_kernels::subtotal_operator> subtotals;
        operator_storage() = default;
        operator_storage(const operator_storage&) = delete;
        operator_storage& operator=(const operator_storage&) = delete;
        ~operator_storage() {
            const detail::cuda_device_scope scope(device, device >= 0);
            pair_cache.plan.reset();
            subtotals.reset();
            for (void* pointer : std::initializer_list<void*>{matrix.row_ptr, matrix.col_idx,
                    matrix.values_f64, matrix.values_f32, matrix.row_map})
                if (pointer) (void)cudaFree(pointer);
        }
    };

    int64_t n_ = 0;
    int device_ = -1;
    bool ready_ = false;
    unsigned capacity_ = 0;
    bool narrow_ = false; // The workspace holds the FP32 preconditioned residual.
    std::shared_ptr<const operator_storage> op_;
    // Per-copy: the solve stream, vectors and host-visible exit state.
    unsigned* subtotal_flags_ = nullptr;
    bool subtotal_unavailable_ = false;
    // Between hold_panel_path() and release_panel_path(): no per-call
    // allocation decides the path, and recurrence_ is the held workspace.
    bool held_ = false;
    std::unique_ptr<apxchol::detail::cuda_panel::Workspace> recurrence_;
    cudaStream_t stream_ = nullptr;
    cuda_pcg_kernels::workspace vectors_{};
    cuda_pcg_kernels::solve_state* h_state_ = nullptr;
    // SpMV row mapping (threads per row).
    int     spmv_lanes_  = 1;

};

#undef APXCHOL_PCG_CUDA_CHECK

}  // namespace apxchol::detail
