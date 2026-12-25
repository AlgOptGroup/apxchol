#pragma once

#include "apxchol/csc_work.h"
#include "apxchol/detail/csc_matrix.h"
#include "apxchol/detail/parallel_exception.h"
#include "apxchol/detail/random_bits.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

namespace apxchol::detail {

// Compensated sums retain small currents when two hub contributions cancel.
struct current_sum {
    double sum = 0, carry = 0;
    void add(double x) {
        const double next = sum + x;
        carry += std::abs(sum) >= std::abs(x) ? (sum - next) + x : (x - next) + sum;
        sum = next;
    }
    double value() const { return sum + carry; }
};

// Screen degrees one to four before scanning weights. Once admitted,
// include degree five and check the actual coverage and growth risk.
struct network_layer {
    csc_matrix<double> S;
    node_index survivors = 0;
    std::vector<int> id; // -1 on pivots, reduced index elsewhere

    // Only called for pivots, whose columns have length at most six.
    static double pivot_diagonal(csc_ref<double> a, node_index i) {
        return a.val[lower_bound_position(a.idx, a.ptr[i], a.ptr[i + 1], i)];
    }

    // Explicit diagonal, ordered weighted degree, two matching orientations.
    // Conservative exponent limits keep each new weight >= 2^-98 even
    // when a degree-five pivot has two light and three heavy neighbors.
    static bool laplacian(csc_ref<double> a) {
        std::vector<edge_index> next(a.ptr, a.ptr + a.n);
        for (node_index j = 0; j < a.n; ++j) {
            const auto diag = next[j];
            if (diag == a.ptr[j + 1] || a.idx[diag] != j) return false;
            double degree = 0;
            for (auto t = a.ptr[j]; t < a.ptr[j + 1]; ++t) {
                const auto i = a.idx[t];
                if (j == i) continue;
                if (!(-a.val[t] >= 0x1p-32 && -a.val[t] <= 0x1p32)) return false;
                degree -= a.val[t];
                if (i > j) {
                    const auto u = next[i]++;
                    if (u == a.ptr[i + 1] || a.idx[u] != j || a.val[u] != a.val[t]) return false;
                }
            }
            if (a.val[diag] != degree) return false;
        }
        return true;
    }

    // Each missing pair contributes one in total, shared by all its proposing
    // pivots. An existing pair contributes zero. The explicit diagonals ensure
    // a direct edge is seen before either sorted column runs out.
    double new_edge_share(csc_ref<double> a, node_index i, node_index j) const {
        auto l = a.ptr[i], r = a.ptr[j];
        unsigned count = 0;
        for (int step = 0; l < a.ptr[i + 1] && r < a.ptr[j + 1]; ++step) {
            if (step == 64) return 1.; // Charge the maximum on a long intersection.
            const auto x = a.idx[l], y = a.idx[r];
            if (x == j || y == i) return 0.;
            if (x == y && id[x] < 0) ++count;
            l += x <= y;
            r += y <= x;
        }
        return 1. / count; // At least the pivot that proposed (i, j).
    }

    // Predict growth of the matrix before allocating it. Draw a uniform slot
    // among ten per vertex, rejecting nonpivots and nonexistent pairs. This
    // private stream never consumes the caller's factorization randomness.
    bool fits(csc_ref<double> a, std::int64_t proposals, std::int64_t removed) const {
        if (2 * proposals <= removed) return true;
        constexpr unsigned pairs[][2] = {{0, 1}, {0, 2}, {1, 2}, {0, 3}, {1, 3}, {2, 3},
                                         {0, 4}, {1, 4}, {2, 4}, {3, 4}};
        constexpr auto slots = std::size(pairs);
        constexpr int samples = 512;
        auto state = random_bits::mix(12321);
        int used = 0;
        double sum = 0;
        for (int draw = 0; draw < 16 * samples && used < samples; ++draw) {
            const auto slot = random_bits::bounded(&state, std::uint64_t(slots) * a.n);
            const auto i = node_index(slot / slots);
            if (id[i] >= 0) continue;
            const auto [j, k] = pairs[slot % slots];
            if (k >= a.ptr[i + 1] - a.ptr[i] - 1) continue;
            const auto* row = a.idx + a.ptr[i];
            const auto neighbor = [&](unsigned x) { return row[x + (row[x] >= i)]; };
            sum += new_edge_share(a, neighbor(j), neighbor(k));
            ++used;
        }
        // Round the one-sided Hoeffding allowance sqrt(512 log(64) / 2) up.
        // Inconclusive estimates stay on the ordinary solver.
        return used == samples && 2 * proposals * (sum + 33) <= samples * removed;
    }

    // Each independent degree-d pivot removes 2d+1 stored entries and
    // proposes d(d-1)/2 undirected pairs, some of which may coincide.
    bool select(csc_ref<double> a) {
        const auto* p = a.ptr;
        if (a.nnz() <= a.n) return false;
        const auto enough = [&](std::int64_t links) {
            return 8 * links >= a.nnz() - a.n; // at least a quarter of undirected edges
        };
        std::int64_t raw = 0;
        #pragma omp parallel for schedule(static) reduction(+ : raw)
        for (node_index j = 0; j < a.n; ++j) {
            const auto width = p[j + 1] - p[j];
            if (width > 1 && width <= 5) raw += width - 1;
        }
        if (!enough(raw) || !laplacian(a)) return false;
        id.assign(a.n, 0);
        std::int64_t touched = 0, pivots = 0, proposals = 0;
        for (unsigned d = 1; d <= 5; ++d) {
            const auto start = touched;
            for (node_index j = 0; j < a.n; ++j) {
                if (id[j] || p[j + 1] - p[j] != d + 1) continue;
                for (auto l = p[j]; l < p[j + 1]; ++l) id[a.idx[l]] = 1;
                id[j] = -1;
                touched += d;
            }
            const auto count = (touched - start) / d;
            pivots += count;
            proposals += count * (d * (d - 1) / 2);
        }
        return enough(touched) && fits(a, proposals, 2 * touched + pivots);
    }

    // Existing edges first, then pivot contributions in original vertex
    // order. Sort ties by emission order for identical sums on both sides.
    struct term {
        node_index row;
        edge_index seq;
        double value;
    };
    void assemble(csc_ref<double> a, node_index j, edge_index begin, std::vector<term>& work) {
        work.clear();
        auto add = [&](node_index i, double x) {
            work.push_back({node_index(id[i]), edge_index(work.size()), x});
        };
        for (auto p = a.ptr[j]; p < a.ptr[j + 1]; ++p) {
            const auto i = a.idx[p];
            if (id[i] >= 0) add(i, i == j ? 0. : a.val[p]);
        }
        for (auto p = a.ptr[j]; p < a.ptr[j + 1]; ++p) {
            const auto i = a.idx[p];
            if (id[i] >= 0 || a.ptr[i + 1] - a.ptr[i] == 2) continue;
            const double d = pivot_diagonal(a, i);
            for (auto t = a.ptr[i]; t < a.ptr[i + 1]; ++t) {
                const auto k = a.idx[t];
                if (k != i && k != j) add(k, -(a.val[p] * a.val[t]) / d);
            }
        }
        std::sort(work.begin(), work.end(),
                  [](term l, term r) { return l.row != r.row ? l.row < r.row : l.seq < r.seq; });
        auto out = begin;
        for (auto e : work) {
            if (out != begin && S.idx()[out - 1] == e.row)
                S.val()[out - 1] += e.value;
            else {
                S.idx()[out] = e.row;
                S.val()[out++] = e.value;
            }
        }
        double degree = 0;
        auto diag = begin;
        for (auto t = begin; t < out; ++t) {
            if (S.idx()[t] == node_index(id[j]))
                diag = t;
            else
                degree -= S.val()[t];
        }
        S.val()[diag] = degree;
        S.ptr()[id[j] + 1] = out - begin;
    }

    bool build(csc_ref<double> a) {
        if (!select(a)) return false;
        node_index n = 0;
        for (int& i : id)
            if (i >= 0) i = n++;
        if (n < 3) return false;
        // Count before merging. A pivot edge is replaced with d-1 entries.
        std::vector<edge_index> cap(n + 1);
        std::uint64_t total = 0;
        #pragma omp parallel reduction(+ : total)
        {
            const auto [lo, hi] = work_balanced_range(a.ptr, a.n);
            for (auto j = lo; j < hi; ++j)
                if (id[j] >= 0) {
                    std::uint64_t count = 0;
                    for (auto t = a.ptr[j]; t < a.ptr[j + 1]; ++t) {
                        const auto i = a.idx[t];
                        count += id[i] >= 0 ? 1u : a.ptr[i + 1] - a.ptr[i] - 2;
                    }
                    total += count;
                    cap[id[j] + 1] = edge_index(count);
                }
        }
        if (total > INT_MAX) return false;
        std::partial_sum(cap.begin(), cap.end(), cap.begin());
        survivors = n;
        S.resize(n, cap[n]);
        S.ptr()[0] = 0;
        parallel_exception failed;
        #pragma omp parallel
        {
            failed.run([&] {
                const auto [lo, hi] = work_balanced_range(a.ptr, a.n);
                std::vector<term> work;
                for (auto j = lo; j < hi; ++j)
                    if (id[j] >= 0) assemble(a, j, cap[id[j]], work);
            });
        }
        failed.rethrow();
        auto* p = S.ptr();
        std::partial_sum(p, p + n + 1, p);
        for (node_index i = 0; i < n; ++i)
            if (p[i] != cap[i]) {
                const auto len = p[i + 1] - p[i];
                std::memmove(S.idx() + p[i], S.idx() + cap[i], len * sizeof(node_index));
                std::memmove(S.val() + p[i], S.val() + cap[i], len * sizeof(double));
            }
        return true;
    }

    std::vector<double> restrict_load(csc_ref<double> a, std::span<const double> b) const {
        std::vector<double> low(survivors);
        #pragma omp parallel
        {
            const auto [lo, hi] = work_balanced_range(a.ptr, a.n);
            for (auto j = lo; j < hi; ++j) {
                if (id[j] < 0) continue;
                current_sum z{b[j]};
                for (auto l = a.ptr[j]; l < a.ptr[j + 1]; ++l) {
                    const auto i = a.idx[l];
                    if (id[i] >= 0) continue;
                    // A high-degree survivor can collect thousands of
                    // tiny terms before two large contributions cancel.
                    z.add(-a.val[l] * (b[i] / pivot_diagonal(a, i)));
                }
                low[id[j]] = z.value();
            }
        }
        return low;
    }

    std::vector<double> lift(csc_ref<double> a, std::span<const double> b, std::span<const double> y) const {
        std::vector<double> x(a.n);
        #pragma omp parallel
        {
            const auto [lo, hi] = work_balanced_range(a.ptr, a.n);
            for (auto j = lo; j < hi; ++j) {
                if (id[j] >= 0)
                    x[j] = y[id[j]];
                else {
                    double z = b[j], d = 0;
                    for (auto l = a.ptr[j]; l < a.ptr[j + 1]; ++l) {
                        const auto i = a.idx[l];
                        if (i == j)
                            d = a.val[l];
                        else
                            z -= a.val[l] * y[id[i]];
                    }
                    x[j] = z / d;
                }
            }
        }
        return x;
    }
};

} // namespace apxchol::detail
