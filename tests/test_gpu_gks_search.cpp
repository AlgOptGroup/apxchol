#include "apxchol/detail/gks_search.h"
#include "../src/metal_setup/layout.h"
#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include <vector>

namespace {
struct native_order {
    bool at_most(double value, double target) const { return value <= target; }
};
}

TEST(GpuGksSearch, NativeSearchMatchesIndependentLinearUpperBound) {
    for (unsigned size = 1; size <= 257; ++size) {
        std::vector<double> prefix(size);
        for (unsigned i = 0; i < size; ++i) prefix[i] = i / 3;
        for (unsigned first = 0; first < size; ++first) {
            for (double target : {-1., 0., 1., double(size / 3),
                    std::nextafter(double(size / 3), 0.),
                    std::numeric_limits<double>::infinity()}) {
                unsigned expected = size - 1;
                for (unsigned i = first; i < size; ++i) {
                    if (prefix[i] > target) { expected = i; break; }
                }
                EXPECT_EQ(apxchol::detail::gks_upper_bound(prefix.data(), first,
                    size, target, native_order{}), expected);
            }
            EXPECT_EQ(apxchol::detail::gks_upper_bound(prefix.data(), first, size,
                std::numeric_limits<double>::quiet_NaN(), native_order{}), first);
        }
    }
}

TEST(GpuGksSearch, CompensatedSearchPreservesLowPartAndUnorderedComparison) {
    using math_type = sparse_round::compensated_math;
    using wide = math_type::wide;
    const std::vector<wide> prefix{{0,0}, {1,0}, {1,0x1p-25f},
        {1,0x1p-25f}, {1,0x1p-24f}, {2,0}};
    const auto order = sparse_round::prefix_order<math_type>{math_type{}};
    for (unsigned first = 0; first < prefix.size(); ++first) {
        for (wide target : std::vector<wide>{{-1,0}, {0,0}, {1,0},
                {1,0x1p-26f}, {1,0x1p-25f}, {1,0x1p-24f}, {2,0}}) {
            unsigned expected = prefix.size() - 1;
            const double exact_target = double(target.hi) + double(target.lo);
            for (unsigned i = first; i < prefix.size(); ++i) {
                if (double(prefix[i].hi) + double(prefix[i].lo) > exact_target) {
                    expected = i; break;
                }
            }
            EXPECT_EQ(apxchol::detail::gks_upper_bound(prefix.data(), first,
                unsigned(prefix.size()), target, order), expected);
        }
        const wide unordered{std::numeric_limits<float>::quiet_NaN(), 0};
        EXPECT_EQ(apxchol::detail::gks_upper_bound(prefix.data(), first,
            unsigned(prefix.size()), unordered, order), prefix.size() - 1);
    }
}
