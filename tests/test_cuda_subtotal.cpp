#include "../src/cuda_subtotal_plan.h"
#include <cstring>
#include <gtest/gtest.h>
#include <map>
#ifdef APXCHOL_USE_CUDA
#include "../src/cuda_buffer.cuh"
#include "apxchol/solver/detail/cuda_error.h"
#include "apxchol/solver/pcg_cuda_kernels.h"
#endif

namespace {
struct square {
    static constexpr int n = 65;
    std::vector<int> ptr{0}, col, map;
    std::vector<double> value;
    square() {
        for (int r = 0; r < n; ++r)
            map.push_back(n - 1 - r);
        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < n; ++c) {
                col.push_back(map[c]);
                value.push_back(c == r ? 128. : (c + r == 7 ? -0.25 : -1.));
            }
            ptr.push_back(static_cast<int>(col.size()));
        }
    }
};
TEST(CudaSubtotalHost, ReconstructsPermutedRowsAndTail) {
    square a;
    auto p =
        apxchol::detail::subtotal::build(a.n, a.ptr.data(), a.col.data(), a.value.data(), a.map.data());
    ASSERT_EQ(p.rows.size(), a.n);
    for (int i = 0; i < a.n; ++i) {
        int r = p.rows[i];
        std::map<int, double> want, got;
        for (int e = a.ptr[r]; e < a.ptr[r + 1]; ++e)
            want.emplace(a.col[e], a.value[e]);
        for (int k = p.tile[i / 8]; k < p.tile[i / 8 + 1]; ++k)
            if (p.masks[k] & (1u << (i % 8))) {
                for (int e = p.classes[k]; e < p.classes[k + 1]; ++e)
                    ASSERT_TRUE(got.emplace(p.members[e], -1.).second);
            }
        for (int e = p.direct[i]; e < p.direct[i + 1]; ++e)
            ASSERT_TRUE(got.emplace(p.singles[e], -1.).second);
        for (int e = p.literal[i]; e < p.literal[i + 1]; ++e)
            ASSERT_TRUE(got.emplace(p.columns[e], p.values[e]).second);
        EXPECT_EQ(got, want);
    }
}
TEST(CudaSubtotalHost, RejectsUnprofitableAndUnsafeCoefficients) {
    square a;
    auto build = [&] {
        return apxchol::detail::subtotal::build(a.n, a.ptr.data(), a.col.data(), a.value.data(),
                                                a.map.data());
    };
    a.value[0] = 0x1p33;
    EXPECT_TRUE(build().rows.empty());
    a.value[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(build().rows.empty());
    std::fill(a.value.begin(), a.value.end(), -.5);
    EXPECT_TRUE(build().rows.empty());
}
TEST(CudaSubtotalHost, BudgetChargesVectorReallocationAndUnwinds) {
    using namespace apxchol::detail::subtotal;
    host_budget small(100);
    {
        std::pmr::vector<int> v(&small);
        v.reserve(10);
        EXPECT_THROW(v.reserve(20), std::bad_alloc);
        EXPECT_EQ(small.used(), 40u);
    }
    EXPECT_EQ(small.used(), 0u);
    square a;
    host_budget rejected(3500);
    EXPECT_THROW(build(
                     a.n, a.ptr.data(), a.map.data(),
                     [&](int i) { return std::pair{a.col[i], a.value[i]}; }, &rejected),
                 std::bad_alloc);
    EXPECT_EQ(rejected.used(), 0u);
}
#ifdef APXCHOL_USE_CUDA
namespace k = apxchol::detail::cuda_pcg_kernels;
void checked(cudaError_t rc, const char* = nullptr) {
    if (rc != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(rc));
}
template <class T> using device_buffer = apxchol::detail::cuda_buffer<T, checked>;
template <class T> void upload(device_buffer<T>& dst, const std::vector<T>& src) {
    checked(cudaMemcpy(dst.get(), src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
}
template <class T> std::vector<T> readback(device_buffer<T>& src, size_t n) {
    std::vector<T> v(n);
    checked(cudaMemcpy(v.data(), src.get(), n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
TEST(CudaSubtotalDevice, OnlyOptionalAllocationExhaustionIsRecoverable) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        GTEST_SKIP();
    std::size_t free = 0, total = 0;
    checked(cudaMemGetInfo(&free, &total));
    void* unused = nullptr;
    auto rc = cudaMalloc(&unused, total + 1);
    ASSERT_EQ(rc, cudaErrorMemoryAllocation);
    EXPECT_FALSE(apxchol::detail::optional_cuda_allocation(rc, "optional allocation"));
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    EXPECT_THROW(apxchol::detail::optional_cuda_allocation(cudaErrorInvalidValue, "invalid allocation"),
                 std::runtime_error);
}
TEST(CudaSubtotalDevice, OrdinaryFallbackAndAllGroupMasks) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        GTEST_SKIP();
    square h;
    device_buffer<int> ptr(h.ptr.size()), col(h.col.size()), map(h.n);
    device_buffer<double> value(h.value.size());
    upload(ptr, h.ptr);
    upload(col, h.col);
    upload(map, h.map);
    upload(value, h.value);
    k::operator_csr a{};
    a.row_ptr = ptr.get();
    a.col_idx = col.get();
    a.values_f64 = value.get();
    a.row_map = map.get();
    a.nnz = h.col.size();
    auto plan = k::build_subtotals(h.n, a);
    ASSERT_TRUE(plan);
    const int count = h.n * 32, partials = k::pcg_blocks(count) * 32;
    device_buffer<double> p(count), ap(count), partial(partials);
    device_buffer<unsigned> flags(2);
    device_buffer<k::solve_state> status(32);
    k::workspace w{};
    w.p = p.get();
    w.ap = ap.get();
    w.partial = partial.get();
    w.state = status.get();
    const std::vector<double> poison(count, -12345.), oldpartial(partials, -987.);
    for (unsigned mask : {0xffffffffu, 0xff000001u, 0x80000000u, 0u}) {
        for (double exceptional : {0., 0x1p449, std::numeric_limits<double>::infinity(),
                                   std::numeric_limits<double>::quiet_NaN()}) {
            const bool unsafe = exceptional != 0.;
            std::vector<k::solve_state> state(32);
            std::vector<double> dir(count);
            for (int q = 0; q < 32; ++q) {
                state[q].active = (mask >> q) & 1;
                for (int r = 0; r < h.n; ++r)
                    dir[r * 32 + q] = state[q].active ? double((r * 3 + q) % 11 - 5)
                                                      : std::numeric_limits<double>::quiet_NaN();
            }
            if (unsafe && mask)
                dir[std::countr_zero(mask)] = exceptional;
            upload(p, dir);
            upload(status, state);
            upload(ap, poison);
            upload(partial, oldpartial);
            k::step<32>(nullptr, apxchol::detail::gpu_pcg::operation::multiply, h.n, w, a, 32);
            auto expected = readback(ap, count), dots = readback(partial, partials);
            upload(ap, poison);
            upload(partial, oldpartial);
            cudaStream_t stream;
            checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            checked(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            k::multiply_subtotals(stream, h.n, w, a, *plan, flags.get());
            cudaGraph_t graph;
            checked(cudaStreamEndCapture(stream, &graph));
            cudaGraphExec_t exec;
            checked(cudaGraphInstantiate(&exec, graph, 0));
            checked(cudaGraphLaunch(exec, stream));
            checked(cudaStreamSynchronize(stream));
            checked(cudaGraphExecDestroy(exec));
            checked(cudaGraphDestroy(graph));
            checked(cudaStreamDestroy(stream));
            auto observed_mask = readback(flags, 2);
            EXPECT_EQ(observed_mask[0], mask);
            EXPECT_EQ(observed_mask[1], unsafe && mask ? (1u << std::countr_zero(mask)) : 0u);
            auto observed = readback(ap, count), observed_dot = readback(partial, partials);
            EXPECT_EQ(std::memcmp(observed.data(), expected.data(), count * sizeof(double)), 0);
            EXPECT_EQ(std::memcmp(observed_dot.data(), dots.data(), partials * sizeof(double)), 0);
        }
    }
    // Extreme but admitted directions, including cancellation and gradual underflow.
    for (double scale : {0x1p448, std::numeric_limits<double>::denorm_min()}) {
        std::vector<k::solve_state> state(32);
        state[0].active = 1;
        std::vector<double> dir(count, std::numeric_limits<double>::quiet_NaN());
        for (int r = 0; r < h.n; ++r)
            dir[r * 32] = r % 2 ? -scale : scale;
        upload(p, dir);
        upload(status, state);
        upload(ap, poison);
        upload(partial, oldpartial);
        k::multiply_subtotals(nullptr, h.n, w, a, *plan, flags.get());
        EXPECT_EQ(readback(flags, 2), (std::vector<unsigned>{1, 0}));
        auto out = readback(ap, count), part = readback(partial, partials);
        std::vector<long double> refdot(partials / 32), absdot(partials / 32), dot_bound(partials / 32);
        const long double eps = std::numeric_limits<double>::epsilon(),
                          tiny = std::numeric_limits<double>::denorm_min();
        for (int r = 0; r < h.n; ++r) {
            long double exact = 0, magnitude = 0;
            for (int e = h.ptr[r]; e < h.ptr[r + 1]; ++e) {
                long double term = (long double)h.value[e] * dir[h.col[e] * 32];
                exact += term;
                magnitude += std::abs(term);
            }
            auto bound = 8 * (h.n + 8) * (eps * magnitude + tiny);
            EXPECT_LE(std::abs(out[h.map[r] * 32] - exact), bound);
            int block = (r / 8) % (partials / 32);
            const long double v = dir[h.map[r] * 32];
            refdot[block] += v * exact;
            absdot[block] += std::abs(v) * magnitude;
            dot_bound[block] += std::abs(v) * bound;
        }
        for (int b = 0; b < partials / 32; ++b)
            EXPECT_LE(std::abs(part[b * 32] - refdot[b]), dot_bound[b] + 64 * (eps * absdot[b] + tiny));
    }
}
#endif
} // namespace
