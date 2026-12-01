#pragma once

#include "apxchol/types.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory_resource>
#include <numeric>
#include <utility>
#include <vector>

namespace apxchol::detail::subtotal {

// Account simultaneous capacities, including both buffers during vector growth.
// This limit applies only to temporary CPU storage of the optional optimization.
class host_budget final : public std::pmr::memory_resource {
    std::size_t limit_, used_ = 0;
    void* do_allocate(std::size_t bytes, std::size_t alignment) override {
        if (bytes > limit_ - used_)
            throw std::bad_alloc{};
        void* p = std::pmr::new_delete_resource()->allocate(bytes, alignment);
        used_ += bytes;
        return p;
    }
    void do_deallocate(void* p, std::size_t bytes, std::size_t alignment) override {
        std::pmr::new_delete_resource()->deallocate(p, bytes, alignment);
        used_ -= bytes;
    }
    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override {
        return this == &other;
    }

  public:
    explicit host_budget(std::size_t limit) : limit_(limit) {}
    std::size_t used() const { return used_; }
};
struct host_plan {
    std::pmr::vector<int> rows, tile, classes, members, direct, singles, literal, columns;
    std::pmr::vector<unsigned char> masks;
    std::pmr::vector<double> values;
    host_plan(std::pmr::memory_resource* r = std::pmr::get_default_resource())
        : rows(r), tile(r), classes(r), members(r), direct(r), singles(r), literal(r), columns(r),
          masks(r), values(r) {}
};

// Input is the selected original-row CSR, with columns already in factor order.
// The operator constructor has checked that the rows and permutation are
// canonical.
template <class Entry>
inline host_plan build(int n, const int* ptr, const int* row_map, Entry entry,
                       std::pmr::memory_resource* memory = std::pmr::get_default_resource()) {
    if (n <= 0 || n > (1 << 20))
        return {};
    std::pmr::vector<std::array<unsigned, 4>> keys(n, memory), signatures(n, memory);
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
    host_plan p(memory);
    for (auto* offsets : {&p.tile, &p.classes, &p.direct, &p.literal})
        offsets->push_back(0);
    p.rows.resize(n);
    std::iota(p.rows.begin(), p.rows.end(), 0);
    std::sort(p.rows.begin(), p.rows.end(), [&](int a, int b) {
        if (signatures[a] != signatures[b])
            return signatures[a] < signatures[b];
        return a < b;
    });
    std::pmr::vector<unsigned char> membership(n, memory);
    std::pmr::vector<int> touched(memory);
    std::pmr::vector<std::pmr::vector<int>> bins(memory), plain(memory);
    bins.resize(256);
    plain.resize(8);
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
        for (auto& lane : plain)
            lane.clear();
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
        // Work already emitted cannot be recovered by any remaining tile.
        if ((consumers + p.members.size() + p.masks.size() + p.singles.size() + p.values.size()) * 2 >=
            static_cast<unsigned>(ptr[n]))
            return {};
    }
    return p;
}
// Stream the existing device CSR in chunks. Store one column word for a unit
// coefficient and an index into the exact literal arrays for every other value.
struct compact_entries {
    std::pmr::vector<int> codes, literal_columns;
    std::pmr::vector<double> literals;
    explicit compact_entries(std::pmr::memory_resource* r = std::pmr::get_default_resource())
        : codes(r), literal_columns(r), literals(r) {}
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
