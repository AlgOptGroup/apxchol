#pragma once

#include "apxchol/types.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace apxchol::detail::subtotal {

struct host_plan {
    std::vector<int> rows, tile{0}, classes{0}, members, direct{0}, singles, literal{0}, columns;
    std::vector<unsigned char> masks;
    std::vector<double> values;
};

// Input is the selected original-row CSR, with columns already in factor order.
// The operator constructor has checked that the rows and permutation are
// canonical.
template <class Entry> inline host_plan build(int n, const int* ptr, const int* row_map, Entry entry) {
    if (n <= 0 || n > (1 << 20))
        return {};
    std::vector<std::array<unsigned, 4>> keys(n), signatures(n);
    for (int row = 0; row < n; ++row)
        for (unsigned k = 0; k < 4; ++k)
            keys[row_map[row]][k] =
                static_cast<unsigned>(splitmix64_mix((std::uint64_t(k + 1) << 32) + row));
    std::size_t units = 0;
    for (int row = 0; row < n; ++row) {
        signatures[row].fill(std::numeric_limits<unsigned>::max());
        for (int e = ptr[row]; e < ptr[row + 1]; ++e) {
            const auto [c, v] = entry(e);
            if (!std::isfinite(v) || std::abs(v) > 0x1p32)
                return {};
            if (v != -1.0 || c == row_map[row])
                continue;
            ++units;
            for (int k = 0; k < 4; ++k)
                signatures[row][k] = std::min(signatures[row][k], keys[c][k]);
        }
    }
    // Even complete reuse of the unit terms must be capable of halving work.
    if (units <= std::size_t(ptr[n]) / 2)
        return {};
    host_plan p;
    p.rows.resize(n);
    std::iota(p.rows.begin(), p.rows.end(), 0);
    std::sort(p.rows.begin(), p.rows.end(), [&](int a, int b) {
        if (signatures[a] != signatures[b])
            return signatures[a] < signatures[b];
        return a < b;
    });
    std::vector<unsigned char> membership(n);
    std::vector<int> touched;
    std::array<std::vector<int>, 256> bins;
    std::uint64_t consumers = 0;
    for (int base = 0; base < n; base += 8) {
        const int count = std::min(8, n - base);
        touched.clear();
        for (auto& bin : bins)
            bin.clear();
        for (int lane = 0; lane < count; ++lane) {
            const int row = p.rows[base + lane];
            for (int e = ptr[row]; e < ptr[row + 1]; ++e) {
                const auto [c, v] = entry(e);
                if (v == -1 && c != row_map[row]) {
                    if (!membership[c])
                        touched.push_back(c);
                    membership[c] |= 1u << lane;
                } else {
                    p.columns.push_back(c);
                    p.values.push_back(v);
                }
            }
            p.literal.push_back(static_cast<int>(p.values.size()));
        }
        for (int c : touched) {
            bins[membership[c]].push_back(c);
            membership[c] = 0;
        }
        std::array<std::vector<int>, 8> plain;
        for (unsigned mask = 1; mask < 256; ++mask) {
            const auto& bin = bins[mask];
            const unsigned m = std::popcount(mask);
            if (bin.size() * (m - 1) > m + 1) {
                p.members.insert(p.members.end(), bin.begin(), bin.end());
                p.classes.push_back(static_cast<int>(p.members.size()));
                p.masks.push_back(static_cast<unsigned char>(mask));
                consumers += m;
            } else if (!bin.empty()) {
                for (int lane = 0; lane < count; ++lane)
                    if (mask & (1u << lane))
                        plain[lane].insert(plain[lane].end(), bin.begin(), bin.end());
            }
        }
        p.tile.push_back(static_cast<int>(p.masks.size()));
        for (int lane = 0; lane < count; ++lane) {
            p.singles.insert(p.singles.end(), plain[lane].begin(), plain[lane].end());
            p.direct.push_back(static_cast<int>(p.singles.size()));
        }
    }
    const auto visits =
        consumers + p.members.size() + p.masks.size() + p.singles.size() + p.values.size();
    if (visits * 2 >= static_cast<unsigned>(ptr[n]))
        return {};
    return p;
}
// Stream the existing device CSR in chunks. Store one column word for a unit
// coefficient and an index into the exact literal arrays for every other value.
struct compact_entries {
    std::vector<int> codes, literal_columns;
    std::vector<double> literals;
    void append(int column, double value) {
        if (value == -1.) {
            codes.push_back(column);
        } else {
            codes.push_back(~static_cast<int>(literals.size()));
            literal_columns.push_back(column);
            literals.push_back(value);
        }
    }
    std::pair<int, double> operator()(int e) const {
        int code = codes[e];
        if (code >= 0)
            return {code, -1.};
        return {literal_columns[~code], literals[~code]};
    }
};
inline host_plan build(int n, const int* ptr, const int* col, const double* values, const int* map) {
    return build(n, ptr, map, [&](int e) { return std::pair{col[e], values[e]}; });
}
} // namespace apxchol::detail::subtotal
