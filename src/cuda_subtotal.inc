// Included in the CUDA PCG implementation namespace.
namespace {
struct optional_plan_oom {};
void subtotal_allocation(cudaError_t status, const char* operation) {
    if (!optional_cuda_allocation(status, operation))
        throw optional_plan_oom{};
}
template <class T>
using subtotal_buffer = detail::cuda_buffer<T, subtotal_allocation, operator_allocation>;
} // namespace
struct subtotal_operator {
    subtotal_buffer<int> rows, tile, classes, members, direct, singles, literal, columns;
    subtotal_buffer<unsigned char> masks;
    subtotal_buffer<double> values;
};

std::shared_ptr<const subtotal_operator> build_subtotals(int n, const operator_csr& a) try {
    // Bound the optional host staging independently of available GPU memory.
    if (n <= 0 || n > (1 << 20) || a.fp32 || a.nnz <= 0 || a.nnz > (1 << 28))
        return {};
    // A sparse sample is a conservative admission heuristic: rejecting an
    // otherwise profitable operator only selects its ordinary CUDA multiply.
    constexpr int sample_width = 256, sample_count = 4;
    if (a.nnz >= sample_width * sample_count) {
        std::array<double, sample_width> sample;
        unsigned units = 0;
        for (int k = 0; k < sample_count; ++k) {
            const auto first = std::int64_t(k) * (a.nnz - sample_width) / (sample_count - 1);
            operator_check(cudaMemcpy(sample.data(), a.values_f64 + first, sizeof(sample),
                                      cudaMemcpyDeviceToHost));
            units += std::count(sample.begin(), sample.end(), -1.);
        }
        if (units * 2 <= sample_width * sample_count)
            return {};
    }
    subtotal::host_budget memory(std::size_t(1536) << 20);
    auto fetch = [&]<class T>(const T* device, std::size_t count) {
        std::pmr::vector<T> host(count, &memory);
        operator_check(cudaMemcpy(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    };
    auto make = [&] {
        auto ptr = fetch(a.row_ptr, n + 1), map = fetch(a.row_map, n);
        subtotal::compact_entries input(&memory);
        input.codes.reserve(a.nnz);
        const int chunk = std::min(a.nnz, 1 << 20);
        std::pmr::vector<int> columns(chunk, &memory);
        std::pmr::vector<double> values(chunk, &memory);
        for (int first = 0; first < a.nnz; first += chunk) {
            int count = std::min(chunk, a.nnz - first);
            operator_check(cudaMemcpy(columns.data(), a.col_idx + first, count * sizeof(int),
                                      cudaMemcpyDeviceToHost));
            operator_check(cudaMemcpy(values.data(), a.values_f64 + first, count * sizeof(double),
                                      cudaMemcpyDeviceToHost));
            for (int i = 0; i < count; ++i) {
                if (!std::isfinite(values[i]) || std::abs(values[i]) > 0x1p32)
                    return subtotal::host_plan{};
                input.append(columns[i], values[i]);
            }
            if (input.literals.size() > static_cast<unsigned>(a.nnz) / 2)
                return subtotal::host_plan{};
        }
        return subtotal::build(n, ptr.data(), map.data(), [&](int e) { return input(e); }, &memory);
    };
    auto h = make();
    if (h.rows.empty())
        return {};
    const std::size_t bytes =
        sizeof(int) * (h.rows.size() + h.tile.size() + h.classes.size() + h.members.size() +
                       h.direct.size() + h.singles.size() + h.literal.size() + h.columns.size()) +
        h.masks.size() + sizeof(double) * h.values.size();
    std::size_t available, total;
    operator_check(cudaMemGetInfo(&available, &total));
    // Keep room for widening the preconditioned vector and ordinary solver
    // scratch.
    if (bytes + std::size_t(n) * 32 * sizeof(double) + total / 8 > available)
        return {};
    auto d = std::make_shared<subtotal_operator>();
    auto upload = []<class T>(subtotal_buffer<T>& dst, const std::pmr::vector<T>& src) {
        if (src.empty())
            return;
        dst.allocate(src.size(), "CUDA subtotal plan");
        operator_check(
            cudaMemcpy(dst.get(), src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    };
    upload(d->rows, h.rows);
    upload(d->tile, h.tile);
    upload(d->classes, h.classes);
    upload(d->members, h.members);
    upload(d->direct, h.direct);
    upload(d->singles, h.singles);
    upload(d->literal, h.literal);
    upload(d->columns, h.columns);
    upload(d->masks, h.masks);
    upload(d->values, h.values);
    // Publish only after uploads complete, including use on a copied owner's
    // stream.
    operator_check(cudaStreamSynchronize(nullptr));
    return d;
} catch (const optional_plan_oom&) {
    return {};
} catch (const detail::device_memory_error&) {
    // Copies, synchronization and other CUDA operations are mandatory checks.
    throw;
} catch (const std::bad_alloc&) {
    return {};
}

namespace {
struct subtotal_view {
    const int *tile_offsets, *class_offsets, *class_cols;
    const unsigned char* class_masks;
    const int *rows, *direct_offsets, *direct_cols, *literal_offsets, *literal_cols;
    const double* literal_values;
};

__global__ void subtotal_guard(int n, workspace v, unsigned* flags) {
    const unsigned q = threadIdx.x % 32;
    const bool active = v.state[q].active != 0;
    const unsigned mask = __ballot_sync(0xffffffffu, active);
    if (blockIdx.x == 0 && threadIdx.x == 0)
        flags[0] = mask;
    if (!mask)
        return;
    bool bad = false;
    if (active) {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * 32; i += gridDim.x * blockDim.x) {
            const double x = v.p[i];
            bad |= !isfinite(x) || fabs(x) > 0x1p448;
        }
    }
    const unsigned unsafe = __ballot_sync(0xffffffffu, bad);
    if (q == 0 && unsafe)
        atomicOr(flags + 1, unsafe);
}
__global__ void membership(int n, subtotal_view plan, const int* row_map, const double* p, double* ap,
                           const unsigned* flags) {
    const unsigned first_column = 8 * blockIdx.y;
    const unsigned mask = (flags[0] >> first_column) & 255u;
    if (!mask || ((flags[1] >> first_column) & 255u))
        return;
    __shared__ double totals[255][8];
    const int tile = blockIdx.x, warp = threadIdx.x / 32, q = threadIdx.x % 8,
              lane = (threadIdx.x % 32) / 8;
    const bool active = ((mask >> q) & 1u) != 0;
    const int first = plan.tile_offsets[tile], last = plan.tile_offsets[tile + 1];
    for (int c = first + warp; c < last; c += 8) {
        double sum = 0.0;
        if (active) {
            for (int i = plan.class_offsets[c] + lane; i < plan.class_offsets[c + 1]; i += 4)
                sum += p[std::size_t(plan.class_cols[i]) * 32 + first_column + q];
        }
        sum += __shfl_down_sync(0xffffffffu, sum, 16);
        sum += __shfl_down_sync(0xffffffffu, sum, 8);
        if (lane == 0)
            totals[c - first][q] = sum;
    }
    __syncthreads();
    const int row = 8 * tile + warp;
    if (row >= n)
        return; // All lanes in the same warp take this exit.
    double value = 0.0;
    if (active) {
        for (int j = plan.direct_offsets[row] + lane; j < plan.direct_offsets[row + 1]; j += 4)
            value -= p[std::size_t(plan.direct_cols[j]) * 32 + first_column + q];
        for (int j = plan.literal_offsets[row] + lane; j < plan.literal_offsets[row + 1]; j += 4)
            value = fma(plan.literal_values[j],
                        p[std::size_t(plan.literal_cols[j]) * 32 + first_column + q], value);
        for (int c = first + lane; c < last; c += 4)
            if ((plan.class_masks[c] >> warp) & 1u)
                value -= totals[c - first][q];
    }
    value += __shfl_down_sync(0xffffffffu, value, 16);
    value += __shfl_down_sync(0xffffffffu, value, 8);
    if (lane == 0 && active)
        ap[std::size_t(row_map[plan.rows[row]]) * 32 + first_column + q] = value;
}

// Each CTA makes the same choice for all its threads. The ordinary branch
// executes the original public multiply body with its original 256-thread grid.
__global__ void subtotal_finish(int n, operator_csr a, workspace v, const unsigned* flags) {
    if (!flags[0])
        return;
    const unsigned first = blockIdx.y * 8, mask = (flags[0] >> first) & 255u;
    if ((flags[1] >> first) & 255u) {
        auto ordinary = [&]<unsigned First>() {
            step_body<operation::multiply, 32, 32, double, 8, First>(n, v, a.row_ptr, a.col_idx,
                                                                     a.values_f64, a.row_map);
        };
        switch (blockIdx.y) {
        case 0:
            ordinary.template operator()<0>();
            break;
        case 1:
            ordinary.template operator()<8>();
            break;
        case 2:
            ordinary.template operator()<16>();
            break;
        default:
            ordinary.template operator()<24>();
            break;
        }
        return;
    }
    if (threadIdx.x >= 64)
        return;
    const unsigned q = threadIdx.x / 8, lane = threadIdx.x % 8;
    double sum = 0;
    if (mask & (1u << q)) {
        for (int row = blockIdx.x * 8 + lane; row < n; row += gridDim.x * 8) {
            const auto i = std::size_t(a.row_map[row]) * 32 + first + q;
            sum = fma(v.p[i], v.ap[i], sum);
        }
    }
    for (int offset = 4; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset, 8);
    if (!lane)
        v.partial[blockIdx.x * 32 + first + q] = sum;
}
} // namespace

void multiply_subtotals(cudaStream_t stream, int n, workspace v, const operator_csr& a,
                        const subtotal_operator& d, unsigned* flags) {
    const int blocks = pcg_blocks(std::int64_t(n) * 32);
    operator_check(cudaMemsetAsync(flags + 1, 0, sizeof(unsigned), stream));
    subtotal_guard<<<blocks, 256, 0, stream>>>(n, v, flags);
    operator_check(cudaGetLastError());
    const subtotal_view plan{d.tile.get(),    d.classes.get(), d.members.get(), d.masks.get(),
                             d.rows.get(),    d.direct.get(),  d.singles.get(), d.literal.get(),
                             d.columns.get(), d.values.get()};
    membership<<<dim3((n + 7) / 8, 4), 256, 0, stream>>>(n, plan, a.row_map, v.p, v.ap, flags);
    operator_check(cudaGetLastError());
    subtotal_finish<<<dim3(blocks, 4), 256, 0, stream>>>(n, a, v, flags);
    operator_check(cudaGetLastError());
}
