#include <gtest/gtest.h>
#include "apxchol/detail/gks_search.h"
#include "apxchol/types.h"
#include "apxchol/solver/gpu_device_selection.h"
#include "apxchol/solver/elimination/gpu_round_shadow.h"
#include "apxchol/solver/detail/residual_policy.h"
#define APXCHOL_GPU_CODE(...) __VA_ARGS__
#define APXCHOL_GPU_FUNCTION inline
#define APXCHOL_GPU_UINT64 std::uint64_t
#include "../src/metal_setup/gks_star.inc"
#undef APXCHOL_GPU_UINT64
#undef APXCHOL_GPU_FUNCTION
#undef APXCHOL_GPU_CODE

TEST(GpuRandom, SharedMixerMatchesIndependentReference) {
    namespace detail = apxchol::detail;
    constexpr std::uint64_t step = 0x9E3779B97F4A7C15ULL;
    for (std::uint64_t i = 0; i < 65536; ++i) {
        const auto input = i * step;
        auto reference_state = input - step;
        const auto expected = detail::round_shadow_reference_detail::next_random(reference_state);
        ASSERT_EQ(reference_state, input);
        ASSERT_EQ(detail::random_bits::mix(input), expected);
        ASSERT_EQ(detail::splitmix64_mix(input), expected);
        ASSERT_EQ(sparse_round::random_bits(input), expected);
    }
    static_assert(detail::random_bits::mix(0) == 0);
    static_assert(detail::random_bits::mix(1) == 0x5692161D100B05E5ULL);
    static_assert(detail::random_bits::mix(~std::uint64_t(0)) == 0xB4D055FCF2CBBD7BULL);
}

TEST(GpuRandom, ConsumersPreserveStreamAdvanceAndResidualDraw) {
    namespace detail = apxchol::detail;
    constexpr std::uint64_t step = 0x9E3779B97F4A7C15ULL;
    for (std::uint64_t seed : {std::uint64_t(0), std::uint64_t(1), ~std::uint64_t(0), step}) {
        auto reference_state = seed;
        const auto expected = detail::round_shadow_reference_detail::next_random(reference_state);
        EXPECT_EQ(detail::gpu_device_selection_mix(seed), expected);
        for (unsigned u : {0u, 1u, 0xffffffffu}) {
            for (unsigned v : {0u, 3u, 0xffffffffu}) {
                const auto combined = seed ^ (std::uint64_t(u) * step)
                    ^ (std::uint64_t(v) * 0xBF58476D1CE4E5B9ULL);
                std::uint64_t state = combined - step;
                const auto bits = detail::round_shadow_reference_detail::next_random(state);
                EXPECT_EQ(residual_sparsify::draw_bits(u, v, seed), bits >> 11);
            }
        }
    }
}
