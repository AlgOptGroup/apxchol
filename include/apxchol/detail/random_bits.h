#pragma once
#include <cstdint>
#define APXCHOL_GPU_CODE(...) __VA_ARGS__
#if defined(__CUDACC__)
#define APXCHOL_GPU_FUNCTION __host__ __device__ inline constexpr
#else
#define APXCHOL_GPU_FUNCTION inline constexpr
#endif
#define APXCHOL_GPU_UINT64 std::uint64_t
#include "random_bits.inc"
#undef APXCHOL_GPU_UINT64
#undef APXCHOL_GPU_FUNCTION
#undef APXCHOL_GPU_CODE
