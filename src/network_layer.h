#pragma once

#include "apxchol/csc_work.h"
#include "apxchol/detail/csc_matrix.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace apxchol::detail {

// Compensated sums retain small currents when two hub contributions cancel.
struct current_sum {
    double sum = 0, carry = 0;
    void add(double x) {
        const double next = sum + x;
        carry += std::abs(sum) >= std::abs(x)
            ? (sum - next) + x : (x - next) + sum;
        sum = next;
    }
    double value() const { return sum + carry; }
};

// After CSC validation, check the exact degree and each off-diagonal before
// allocating selection scratch. An isolate needs an explicit zero diagonal.
inline bool unit_columns(csc_ref<double> a) {
    bool valid = true;
    #pragma omp parallel reduction(&& : valid)
    {
        const auto [lo, hi] = work_balanced_range(a.ptr, a.n);
        for (auto j = lo; j < hi && valid; ++j) {
            const auto begin = a.ptr[j], end = a.ptr[j + 1];
            const double degree = double(end - begin) - 1;
            bool diagonal = false;
            for (auto p = begin; p < end; ++p) {
                diagonal |= a.idx[p] == j;
                if (a.val[p] != (a.idx[p] == j ? degree : -1.)) {
                    valid = false;
                    break;
                }
            }
            valid &= diagonal;
        }
    }
    return valid;
}

// Check pairing exactly before using either orientation to reserve storage.
// In column order each lower entry must consume the next upper entry of
// its partner's sorted column. Its diagonal must be next when we reach it.
inline bool paired_columns(csc_ref<double> a) {
    std::vector<edge_index> next(a.ptr, a.ptr + a.n);
    for (node_index j = 0; j < a.n; ++j) {
        if (next[j] == a.ptr[j + 1] || a.idx[next[j]] != j) return false;
        for (auto p = next[j] + 1; p < a.ptr[j + 1]; ++p) {
            const auto i = a.idx[p];
            if (next[i] == a.ptr[i + 1] || a.idx[next[i]++] != j) return false;
        }
    }
    return true;
}

// Eliminate independent pivots P with diagonal block D exactly.
// S = A_RR - A_RP D^{-1} A_PR on the surviving vertices R.
struct network_layer {
    // S.nnz() is capacity. Only S.ref() exposes the compacted entries, with
    // logical size S.ref().nnz(). Never copy or traverse the unused tail.
    csc_matrix<double> S;
    std::vector<int> id;
    int dropped = 0;

    void build_exact(csc_ref<double> a, bool first) {
        static_assert(sizeof(node_index) == 4 && sizeof(edge_index) == 4);
        *this = {};
        const auto n = a.n;
        const auto* p = a.ptr;
        const auto* r = a.idx;
        const auto* v = a.val;
        // Demand a fifth of the rows and, on the first pass, a fifth of
        // stored entries touched by degree 1-3 pivots (at most seven each).
        auto enough = [n](std::int64_t count) { return 5 * count >= n; };
        auto substantial = [a](std::int64_t count) { return 5 * count >= a.nnz(); };
        std::int64_t raw = 0, touch = 0, leaves = 0, prefix = 0;
        bool empty = false;
        #pragma omp parallel for schedule(static) reduction(+ : raw, touch, leaves) reduction(|| : empty)
        for (node_index j = 0; j < n; ++j) {
            const auto width = p[j + 1] - p[j];
            empty |= width == 0;
            if (width >= 2 && width <= (first ? 4u : 6u)) {
                ++raw;
                leaves += width == 2;
                touch += 2 * width - 1;
            }
        }
        if (empty || !enough(raw) || (first && (!substantial(touch) || !unit_columns(a)))) return;

        // Each leaf rules out at most one other degree-one to degree-three site.
        id.resize(n);
        auto skip = [&] { *this = {}; };
        std::int64_t bound = a.nnz();
        auto select = [&](unsigned lo, unsigned hi, bool check_neighbors = false) {
            for (unsigned d = lo; d <= hi; ++d) {
                for (node_index j = 0; j < n; ++j) {
                    if (p[j + 1] - p[j] != d + 1 || id[j]) continue;
                    for (auto l = p[j]; l < p[j + 1]; ++l) {
                        const auto i = r[l];
                        if (check_neighbors && i != j && !id[i]) {
                            const auto other = p[i + 1] - p[i] - 1;
                            if (other >= 1 && other <= 3) {
                                --raw;
                                touch -= 2 * other + 1;
                            }
                        }
                        id[i] = 1;
                    }
                    id[j] = -1;
                    prefix += d + 1;
                    ++dropped;
                    // Remove the row and column (2d+1) and insert at most
                    // d(d-1) directed off-diagonals into existing columns.
                    bound += std::int64_t(d) * (d - 1) - 2 * d - 1;
                }
            }
        };
        const bool check = first && (!enough(raw - leaves) || !substantial(touch - 7 * leaves));
        select(1, 1, check);
        if (check && (!enough(raw) || !substantial(touch))) return skip();
        select(2, 3);
        if (first && (!enough(dropped) || !substantial(2 * prefix - dropped))) return skip();
        select(4, 5);
        if (!enough(dropped) || n - dropped < 3 || bound > INT_MAX) return skip();
        if (first && !paired_columns(a)) return skip();

        if (bound <= 0) throw std::logic_error("apxchol: invalid Schur capacity");
        node_index k = 0;
        for (int& i : id) if (i >= 0) i = static_cast<int>(k++);
        buffer<double> diag(n);
        std::vector<edge_index> cap(k + 1);
        #pragma omp parallel
        {
            const auto [lo, hi] = work_balanced_range(p, n);
            for (auto j = lo; j < hi; ++j) {
                std::int64_t count = p[j + 1] - p[j];
                double value = 0;
                for (auto l = p[j]; l < p[j + 1]; ++l) {
                    const auto i = r[l];
                    if (i == j) value = v[l];
                    else if (id[i] < 0) count += std::int64_t(p[i + 1] - p[i]) - 3;
                }
                diag[j] = value;
                if (id[j] >= 0) cap[id[j] + 1] = static_cast<edge_index>(count);
            }
        }
        std::partial_sum(cap.begin(), cap.end(), cap.begin());
        if (cap[k] != bound) throw std::logic_error("apxchol: Schur capacity mismatch");
        S.resize(k, cap[k]);
        auto* rows = S.idx();
        auto* vals = S.val();
        auto* out = S.ptr();
        out[0] = 0;
        struct contribution { node_index row; edge_index seq; double x; };
        std::exception_ptr failed;
        #pragma omp parallel
        {
            const auto [lo, hi] = work_balanced_range(p, n);
            std::vector<contribution> wide;
            try {
                for (auto j = lo; j < hi; ++j) {
                    if (id[j] < 0) continue;
                    const node_index c = id[j];
                    const auto len = cap[c + 1] - cap[c];
                    auto* keys = rows + cap[c];
                    double* values = vals + cap[c];
                    edge_index used = 0;
                    auto gather = [&](auto emit) {
                        for (auto l = p[j]; l < p[j + 1]; ++l)
                            if (id[r[l]] >= 0 && r[l] != j) emit(id[r[l]], v[l]);
                        for (auto l = p[j]; l < p[j + 1]; ++l) {
                            const auto i = r[l];
                            if (id[i] >= 0) continue;
                            for (auto u = p[i]; u < p[i + 1]; ++u) {
                                if (r[u] == i || r[u] == j) continue;
                                emit(id[r[u]], -(v[l] * v[u]) / diag[i]);
                            }
                        }
                        emit(c, 0.);
                    };
                    if (len <= 24) {
                        gather([&](node_index row, double x) {
                            edge_index pos = 0;
                            while (pos < used && keys[pos] < row) ++pos;
                            if (pos < used && keys[pos] == row) {
                                values[pos] += x;
                                return;
                            }
                            for (auto h = used; h > pos; --h) {
                                keys[h] = keys[h - 1];
                                values[h] = values[h - 1];
                            }
                            keys[pos] = row;
                            values[pos] = x;
                            ++used;
                        });
                    } else {
                        wide.clear();
                        wide.reserve(len);
                        gather([&](node_index row, double x) {
                            wide.push_back({row, static_cast<edge_index>(wide.size()), x});
                        });
                        std::sort(wide.begin(), wide.end(), [](contribution l, contribution r) {
                            return l.row != r.row ? l.row < r.row : l.seq < r.seq;
                        });
                        for (auto z : wide) {
                            if (used && keys[used - 1] == z.row) values[used - 1] += z.x;
                            else {
                                keys[used] = z.row;
                                values[used++] = z.x;
                            }
                        }
                    }
                    // This path only reduces Laplacians. Sum merged weights
                    // in graph builder order to avoid inventing grounding
                    // through repeated subtraction from a large diagonal.
                    edge_index diagonal = 0;
                    double degree = 0;
                    for (edge_index h = 0; h < used; ++h) {
                        if (keys[h] == c) diagonal = h;
                        else degree -= values[h];
                    }
                    values[diagonal] = degree;
                    out[c + 1] = used;
                }
            } catch (...) {
                #pragma omp critical(apxchol_schur_error)
                {
                    if (!failed) failed = std::current_exception();
                }
            }
        }
        if (failed) std::rethrow_exception(failed);
        diag.clear();
        std::partial_sum(out, out + k + 1, out);
        // Compact forward. Every preceding column only shrank.
        for (node_index c = 0; c < k; ++c) {
            const auto size = out[c + 1] - out[c];
            if (size == 0 || cap[c] == out[c]) continue;
            std::memmove(rows + out[c], rows + cap[c], size * sizeof(node_index));
            std::memmove(vals + out[c], vals + cap[c], size * sizeof(double));
        }
    }

    // Once the Schur complement is built, restriction reads the pivot entries
    // in surviving columns and lifting reads the pivot columns themselves.
    // Keep both orientations in their original order, including pivot diagonals.
    void retain_pivot_entries(csc_matrix<double>& input) const {
        const auto a = input.ref();
        auto keep = [&](node_index j, edge_index p) {
            return id[j] < 0 || id[a.idx[p]] < 0;
        };
        csc_matrix<double> kept(a.n, 0);
        auto* offsets = kept.ptr();
        offsets[0] = 0;
        #pragma omp parallel
        {
            const auto [lo, hi] = work_balanced_range(a.ptr, a.n);
            for (auto j = lo; j < hi; ++j) {
                edge_index count = 0;
                for (auto p = a.ptr[j]; p < a.ptr[j + 1]; ++p)
                    count += keep(j, p);
                offsets[j + 1] = count;
            }
        }
        std::partial_sum(offsets, offsets + a.n + 1, offsets);
        kept.resize_nonzeros(offsets[a.n]);
        #pragma omp parallel
        {
            const auto [lo, hi] = work_balanced_range(a.ptr, a.n);
            for (auto j = lo; j < hi; ++j) {
                auto out = offsets[j];
                for (auto p = a.ptr[j]; p < a.ptr[j + 1]; ++p) {
                    if (!keep(j, p)) continue;
                    kept.idx()[out] = a.idx[p];
                    kept.val()[out++] = a.val[p];
                }
            }
        }
        input = std::move(kept);
    }

    std::vector<double> restrict_load(csc_ref<double> a, std::span<const double> b) const {
        std::vector<double> low(a.n - dropped);
        #pragma omp parallel
        {
            const auto [lo, hi] = work_balanced_range(a.ptr, a.n);
            for (auto j = lo; j < hi; ++j) {
                if (id[j] < 0) continue;
                current_sum z{b[j]};
                for (auto l = a.ptr[j]; l < a.ptr[j + 1]; ++l) {
                    const auto i = a.idx[l];
                    if (id[i] >= 0) continue;
                    const auto d = lower_bound_position(a.idx, a.ptr[i], a.ptr[i + 1], i);
                    // A high-degree survivor can collect thousands of
                    // tiny terms before two large contributions cancel.
                    z.add(-a.val[l] * (b[i] / a.val[d]));
                }
                low[id[j]] = z.value();
            }
        }
        return low;
    }

    std::vector<double> lift(csc_ref<double> a, std::span<const double> b,
                             std::span<const double> y) const {
        std::vector<double> x(a.n);
        #pragma omp parallel
        {
            const auto [lo, hi] = work_balanced_range(a.ptr, a.n);
            for (auto j = lo; j < hi; ++j) {
                if (id[j] >= 0) x[j] = y[id[j]];
                else {
                    double z = b[j], d = 0;
                    for (auto l = a.ptr[j]; l < a.ptr[j + 1]; ++l) {
                        const auto i = a.idx[l];
                        if (i == j) d = a.val[l];
                        else z -= a.val[l] * y[id[i]];
                    }
                    x[j] = z / d;
                }
            }
        }
        return x;
    }
};

} // namespace apxchol::detail
