#pragma once
#define APXCHOL_GPU_CODE(...) __VA_ARGS__
#ifdef __CUDACC__
#define APXCHOL_GPU_FUNCTION __host__ __device__ inline
#else
#define APXCHOL_GPU_FUNCTION inline
#endif
#include "binary_partition.inc"
#undef APXCHOL_GPU_FUNCTION
#undef APXCHOL_GPU_CODE
