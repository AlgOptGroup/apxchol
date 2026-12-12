APXCHOL_GPU_CODE(
namespace apxchol { namespace detail { namespace random_bits {
// SplitMix64 output permutation. Stream advancement belongs to each caller.
APXCHOL_GPU_FUNCTION APXCHOL_GPU_UINT64 mix(APXCHOL_GPU_UINT64 value) {
    value = (value ^ (value >> 30)) * APXCHOL_GPU_UINT64(0xBF58476D1CE4E5B9UL);
    value = (value ^ (value >> 27)) * APXCHOL_GPU_UINT64(0x94D049BB133111EBUL);
    return value ^ (value >> 31);
}

// Consume full 64-bit draws until reduction modulo the positive bound is unbiased.
template<class StatePointer>
APXCHOL_GPU_FUNCTION APXCHOL_GPU_UINT64 bounded(StatePointer state, APXCHOL_GPU_UINT64 bound) {
    const auto threshold = -bound % bound;
    APXCHOL_GPU_UINT64 value;
    do {
        *state += APXCHOL_GPU_UINT64(0x9E3779B97F4A7C15UL);
        value = mix(*state);
    } while (value < threshold);
    return value % bound;
}
}}}
)
