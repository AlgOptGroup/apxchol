#pragma once

#include "network_layer.h"
#include "apxchol/detail/dense.h"
#include "apxchol/solver/detail/cpu_parallel.h"
#include "apxchol/solver/detail/pcg_restart.h"
#include "apxchol/solver/detail/solver_route.h"
#include <chrono>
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
        std::vector<double> sums(workers);
        #pragma omp parallel if(workers > 1) num_threads(workers)
        {
            const auto [lo, hi] = work_balanced_range(a.ptr, a.n);
            double sq = 0;
            for (auto j = lo; j < hi; ++j) {
                current_sum ax;
                for (auto p = a.ptr[j]; p < a.ptr[j + 1]; ++p)
                    ax.add(x[j] - x[a.idx[p]]);
                ax.add(-b[j]);
                sq += ax.value() * ax.value();
            }
            sums[omp_get_thread_num()] = sq;
        }
        return std::sqrt(std::accumulate(sums.begin(), sums.end(), 0.)) / bnorm;
    }

    solve_result run(csc_ref<double> a, std::span<const double> b, double tol, int budget,
                     const solve_options& opts) {
        auto owner = solver_access::make(last().S.ref(), opts);
        last().S.clear();
        const auto start = std::chrono::steady_clock::now();
        auto mid = first.restrict_load(a, b);
        auto low = second.dropped ? second.restrict_load(first.S.ref(), mid) : std::move(mid);
        components.center(low, components.low);
        const auto gnorm = std::sqrt(vec::squared_norm({low.data(), static_cast<std::int64_t>(low.size())}));
        // In exact arithmetic recovery leaves zero residual on the pivots and
        // the Schur residual on survivors. Allow 0.1% for recovery roundoff.
        double inner = gnorm > 0 ? std::min(.999, tol * .999 * (bnorm / gnorm)) : tol;
        solve_result out, y;
        auto attempt = [&](int remaining) {
            y = owner.solve(low, inner, remaining, y.x);
            if (!components.low.empty()) components.center(y.x, components.low);
            if (second.dropped) {
                const auto z = second.lift(first.S.ref(), mid, y.x);
                out.x = first.lift(a, b, z);
            } else {
                out.x = first.lift(a, b, y.x);
            }
            components.center(out.x, components.full);
            out.residual = residual(a, b, out.x);
            out.converged = out.residual < tol;
            inner = std::max(inner * .25, std::numeric_limits<double>::min());
            return y.iterations;
        };
        out.iterations = attempt(budget);
        pcg_continue(out.iterations, budget, [&](auto progress, auto remaining) {
            return pcg_restart(y.converged, out.converged, out.residual, progress, remaining);
        }, attempt);
        out.solve_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start).count();
        return out;
    }
};

} // namespace apxchol::detail
