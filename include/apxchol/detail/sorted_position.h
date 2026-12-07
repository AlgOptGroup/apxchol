#pragma once
#include "binary_partition.h"
#define APXCHOL_GPU_CODE(...) __VA_ARGS__
#ifdef __CUDACC__
#define APXCHOL_GPU_FUNCTION __host__ __device__ inline
#else
#define APXCHOL_GPU_FUNCTION inline
#endif
#include "sorted_position.inc"
#undef APXCHOL_GPU_FUNCTION
#undef APXCHOL_GPU_CODE
