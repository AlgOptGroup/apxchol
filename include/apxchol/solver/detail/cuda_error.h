#pragma once
#include "device_memory_error.h"
#include <cuda_runtime.h>
#include <stdexcept>

namespace apxchol::detail {
inline void check_cuda(cudaError_t error, const char* operation) {
    if (error == cudaSuccess) return;
    auto message = std::string(operation) + ": " + cudaGetErrorString(error);
    if (error == cudaErrorMemoryAllocation)
        throw device_memory_error(std::move(message));
    throw std::runtime_error(std::move(message));
}
// Only a failed, optional cudaMalloc may be declined. Consume its last-error
// state so the following ordinary kernel does not report the handled OOM.
inline bool optional_cuda_allocation(cudaError_t status, const char* operation) {
    if (status != cudaErrorMemoryAllocation) {
        check_cuda(status,operation);
        return true;
    }
    auto pending=cudaGetLastError();
    if (pending!=cudaErrorMemoryAllocation) check_cuda(pending,operation);
    return false;
}
} // namespace apxchol::detail
