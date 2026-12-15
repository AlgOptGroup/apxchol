#pragma once

#include "network_layer.h"
#include "apxchol/detail/dense.h"
#include "apxchol/solver/detail/cpu_parallel.h"
#include "apxchol/solver/detail/gpu_scaling.h"
#include "apxchol/solver/detail/pcg_restart.h"
#include "apxchol/solver/detail/solver_route.h"
#include <limits>
#include <omp.h>

namespace apxchol::detail {

// Exact elimination joins the neighbors of a pivot. Every component keeps a
// survivor and every new edge stays in the original component. Find labels
// once on the smallest graph, then copy them back through the pivot layers.
struct network_components {
    std::vector<node_index> low, full;
    std::vector<node_index> sizes;

    void find(csc_ref<double> s) {
        low.assign(s.n, s.n);
        std::vector<node_index> stack;
        for (node_index root = 0; root < s.n; ++root) {
            if (low[root] != s.n) continue;
            const auto label = static_cast<node_index>(sizes.size());
            sizes.push_back(0);
            low[root] = label;
            stack.push_back(root);
            while (!stack.empty()) {
                const auto j = stack.back();
                stack.pop_back();
                ++sizes.back();
                for (auto p = s.ptr[j]; p < s.ptr[j + 1]; ++p) {
                    const auto i = s.idx[p];
                    if (low[i] == s.n) {
                        low[i] = label;
                        stack.push_back(i);
                    }
                }
            }
        }
        if (sizes.size() == 1) std::vector<node_index>().swap(low);
    }

    static std::vector<node_index> expand(csc_ref<double> a, const network_layer& layer,
                                          std::span<const node_index> labels) {
        std::vector<node_index> result(a.n);
        for (node_index j = 0; j < a.n; ++j) {
            // Pivots have positive degree and only surviving neighbors.
            auto i = j;
            if (layer.id[j] < 0) {
                const auto p = a.ptr[j];
                i = a.idx[p + (a.idx[p] == j)];
            }
            result[j] = labels[layer.id[i]];
        }
        return result;
    }

    // After restriction the component sum is unchanged. Projecting a sum s
    // over k survivors costs s^2/k of the original squared residual budget.
    bool compatible(std::span<const double> b, double allowance) const {
        std::vector<current_sum> sums(sizes.size());
        for (std::size_t j = 0; j < b.size(); ++j)
            sums[full.empty() ? 0 : full[j]].add(b[j]);
        double lost = 0;
        for (std::size_t c = 0; c < sizes.size(); ++c) {
            const double s = sums[c].value();
            lost += s * s / sizes[c];
        }
        return lost <= allowance * allowance;
    }

    void center(std::vector<double>& x, std::span<const node_index> labels) const {
        if (labels.empty()) {
            const auto n = static_cast<std::int64_t>(x.size());
            const double mean = vec::mean({x.data(), n});
            const int workers = cpu_solve_threads(n);
            #pragma omp parallel for if(workers > 1) num_threads(workers) schedule(static)
            for (std::int64_t j = 0; j < n; ++j) x[j] -= mean;
            return;
        }
        std::vector<current_sum> sums(sizes.size());
        std::vector<node_index> counts(sizes.size());
        for (std::size_t j = 0; j < x.size(); ++j) {
            sums[labels[j]].add(x[j]);
            ++counts[labels[j]];
        }
        for (std::size_t c = 0; c < sums.size(); ++c)
            sums[c] = {sums[c].value() / counts[c]};
        for (std::size_t j = 0; j < x.size(); ++j) x[j] -= sums[labels[j]].sum;
    }
};

struct network_solve {
    network_layer first, second;
    network_components components;
    double bnorm = 0;

    bool prepare(csc_ref<double> a, std::span<const double> b, double tol) {
        // Even n degree-three pivots touch at most 7n entries. Reject dense
        // inputs and an obvious shift without allocating any graph storage.
        if (!a.n || a.n > INT_MAX || a.nnz() > INT_MAX || a.nnz() > 35LL * a.n ||
            !a.ptr[1] || a.idx[0] != 0 || a.val[0] != double(a.ptr[1] - 1)) return false;
        const const_matrix_ref rhs(b.data(), a.n);
        bnorm = std::sqrt(vec::squared_norm(rhs));
        if (!(bnorm >= 0x1p-350 && bnorm <= 0x1p350)) return false;
        // Cauchy-Schwarz gives a necessary test before we know the components.
        const double allowance = std::min(1.e-12, tol * 1.e-3) * bnorm;
        if (std::abs(vec::sum(rhs)) > allowance * std::sqrt(double(a.n))) return false;
        first.build_exact(a, true);
        if (!first.dropped) return false;
        second.build_exact(first.S.ref(), false);
        components.find(last().S.ref());
        if (!components.low.empty()) {
            std::vector<node_index> mid;
            if (second.dropped) mid = network_components::expand(first.S.ref(), second, components.low);
            components.full = network_components::expand(a, first, second.dropped ? mid : components.low);
        }
        if (!components.compatible(b, allowance)) return false;
        if (second.dropped) second.retain_pivot_entries(first.S);
        return true;
    }

    network_layer& last() { return second.dropped ? second : first; }

    // Sum currents rather than subtract a large diagonal product from
    // thousands of nearly equal potentials. Keep the original, unprojected b.
    double residual(csc_ref<double> a, std::span<const double> b, std::span<const double> x) const {
        const int workers = cpu_spmv_threads(a.n, a.nnz());
        auto error = [&](node_index j) {
            current_sum ax;
            for (auto p = a.ptr[j]; p < a.ptr[j + 1]; ++p)
                ax.add(x[j] - x[a.idx[p]]);
            ax.add(-b[j]);
            return ax.value();
        };
        std::vector<double> sums(workers);
        #pragma omp parallel if(workers > 1) num_threads(workers)
        {
            const auto [lo, hi] = work_balanced_range(a.ptr, a.n);
            double sq = 0;
            for (auto j = lo; j < hi; ++j) {
                const double r = error(j);
                sq += r * r;
            }
            sums[omp_get_thread_num()] = sq;
        }
        const double squared = std::accumulate(sums.begin(), sums.end(), 0.);
        if (std::isnormal(squared)) return std::sqrt(squared) / bnorm;
        // Tiny currents can disappear in a subtraction or when squaring.
        // Accumulate both potentials separately on this rare path.
        buffer<double> r(a.n);
        #pragma omp parallel if(workers > 1) num_threads(workers)
        {
            const auto [lo, hi] = work_balanced_range(a.ptr, a.n);
            for (auto j = lo; j < hi; ++j) {
                current_sum ax;
                for (auto p = a.ptr[j]; p < a.ptr[j + 1]; ++p) {
                    ax.add(x[j]);
                    ax.add(-x[a.idx[p]]);
                }
                ax.add(-b[j]);
                r[j] = ax.value();
            }
        }
        const const_matrix_ref values(r.data(), a.n);
        const double largest = vec::max_abs(values);
        if (!largest || !std::isfinite(largest)) return largest;
        const double scale = gpu_scaling::pow2_scale(largest);
        return (gpu_scaling::scaled_norm(values, scale) / bnorm) / scale;
    }

    solve_result run(csc_ref<double> a, std::span<const double> b, double tol, int budget,
                     solver& owner, checkpoint* timings) {
        checkpoint::interval solve(timings, "pcg");
        if (timings) timings->descend("pcg");
        auto mid = first.restrict_load(a, b);
        auto low = second.dropped ? second.restrict_load(first.S.ref(), mid) : std::move(mid);
        components.center(low, components.low);
        const double g2 = vec::squared_norm({low.data(), static_cast<std::int64_t>(low.size())});
        const double gnorm = std::sqrt(g2);
        if (timings) { (*timings)("restrict_load"); timings->ascend(); }
        solve_result out, y;
        auto lift = [&](std::span<const double> u) {
            if (!second.dropped) return first.lift(a, b, u);
            return first.lift(a, b, second.lift(first.S.ref(), mid, u));
        };
        auto recover = [&](std::span<const double> u, bool inner_done) {
            if (timings) { timings->descend("pcg"); timings->tick(); }
            auto x = lift(u);
            components.center(x, components.full);
            double r = residual(a, b, x);
            // Adding a small current to a large potential can erase it before
            // centering. Reconstruct from the centered survivors before
            // asking PCG for a more accurate solution of the same system.
            if (inner_done && r >= tol && std::isfinite(r)) {
                std::vector<double> centered(low.size());
                for (node_index j = 0; j < a.n; ++j) {
                    int i = first.id[j];
                    if (i >= 0 && second.dropped) i = second.id[i];
                    if (i >= 0) centered[i] = x[j];
                }
                auto refined = lift(centered);
                const double next = residual(a, b, refined);
                if (next < r) {
                    x = std::move(refined);
                    r = next;
                }
            }
            if (out.x.empty() || r < out.residual) {
                out.x = std::move(x);
                out.residual = r;
                out.converged = r < tol;
            }
            if (timings) { (*timings)("recover_and_verify"); timings->ascend(); }
        };
        // A negligible correction can underflow in the reduced solve.
        // Verify the recovered zero guess against the original load first.
        if (gnorm < tol * bnorm) recover(std::vector<double>(low.size()), true);
        // In exact arithmetic recovery leaves zero residual on the pivots and
        // the Schur residual on survivors. Allow 0.1% for recovery roundoff.
        double inner = gnorm > tol * bnorm ? tol * .999 * (bnorm / gnorm) : .999;
        auto attempt = [&](int remaining) {
            y = owner.solve(low, inner, remaining, y.x);
            if (!components.low.empty()) components.center(y.x, components.low);
            recover(y.x, y.converged);
            inner = std::max(inner * .25, std::numeric_limits<double>::min());
            return y.iterations;
        };
        // If g2 underflows, ||g||/||b|| is below 2^-160 by the bound in
        // prepare(). A failed check then reflects recovery roundoff. Solving
        // the scaled correction can underflow when converted back to double.
        if (!out.converged && std::isnormal(g2)) out.iterations = attempt(budget);
        pcg_continue(out.iterations, budget, [&](auto progress, auto remaining) {
            return pcg_restart(y.converged, out.converged, out.residual, progress, remaining);
        }, attempt);
        out.solve_seconds = solve.finish();
        return out;
    }
};

} // namespace apxchol::detail
