APXCHOL_GPU_CODE(
namespace apxchol { namespace detail { namespace random_bits {
// SplitMix64 output permutation. Stream advancement belongs to each caller.
APXCHOL_GPU_FUNCTION APXCHOL_GPU_UINT64 mix(APXCHOL_GPU_UINT64 value) {
    value = (value ^ (value >> 30)) * APXCHOL_GPU_UINT64(0xBF58476D1CE4E5B9UL);
    value = (value ^ (value >> 27)) * APXCHOL_GPU_UINT64(0x94D049BB133111EBUL);
    return value ^ (value >> 31);
}
}}}
)
