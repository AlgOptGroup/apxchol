#include <gtest/gtest.h>
#include <apxchol/solver/detail/gpu_pcg.h>
#include <apxchol/solver/detail/gpu_scaling.h>
#include <apxchol/solver/detail/pcg_restart.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace pcg = apxchol::detail::gpu_pcg;

namespace {
struct recurrence_math {
    bool positive(double x) const { return x > 0 && std::isfinite(x); }
    bool valid_residual(double x) const { return x >= 0 && std::isfinite(x); }
    bool accept_ratio(double x) const { return std::isfinite(x); }
    double ratio(double x, double y) const { return x / y; }
    bool converged(double x, double threshold) const { return x < threshold; }
};

struct step_math {
    using wide = double;
    using scalar = double;
    double preconditioned(double z) const { return z; }
    double add_product(double sum, double a, double b) const { return sum + a * b; }
    double update_solution(double x, double alpha, double p) const { return x + alpha * p; }
    double subtract_product(double a, double b, double c) const { return a - b * c; }
    double direction(double z, double p, double beta) const { return z + beta * p; }
    double add_entry(double sum, const double* hi, const double*, unsigned e, double p) const {
        return sum + hi[e] * p;
    }
    double sum_row(double sum) const { return sum; }
};

template<unsigned Width>
struct commands {
    static constexpr unsigned batch_iterations = Width;
    unsigned stop;
    bool active = true;
    unsigned batches = 0, initializations = 0, iterations = 0, directions = 0, preconditions = 0;
    template<class Record>
    bool submit(bool first, Record&& record) {
        EXPECT_EQ(first, batches++ == 0);
        record();
        return active;
    }
    void precondition() { preconditions += active; }
    void step(pcg::operation) const {}
    void finalize(unsigned mode, unsigned it) {
        if (!active) return;
        switch (mode) {
            case pcg::kFinalizeRzInit: ++initializations; break;
            case pcg::kFinalizeRz: ++directions; break;
            case pcg::kFinalizeAlpha: EXPECT_EQ(it, iterations + 1); break;
            case pcg::kFinalizeCheck: iterations = it; active = it < stop; break;
        }
    }
};
} // namespace

TEST(GpuPcg, MappedMultiplyPreservesOutputAndDotProduct) {
    auto check = []<unsigned Columns, class Offset>() {
        const std::array<Offset, 3> perm{2, 0, 1};
        constexpr double A[3][3]{{4, -1, 0}, {-1, 5, -2}, {0, -2, 6}};
        for (bool mapped : {false, true}) {
            SCOPED_TRACE(::testing::Message() << Columns << " mapped=" << mapped);
            std::array<Offset, 4> ptr{};
            std::array<Offset, 9> col{};
            std::array<double, 9> values{};
            for (unsigned row = 0; row < 3; ++row) {
                unsigned original = row;
                if (!mapped)
                    while (perm[original] != Offset(row)) original = (original + 1) % 3;
                ptr[row + 1] = ptr[row];
                for (unsigned other = 0; other < 3; ++other) if (A[original][other] != 0) {
                    const auto e = ptr[row + 1]++;
                    col[e] = perm[other];
                    values[e] = A[original][other];
                }
            }
            std::array<double, 3 * Columns> x{}, r{}, ap{}, p{}, z{}, expected{};
            std::array<pcg::solve_state<double, double>, Columns> state{};
            for (unsigned q = 0; q < Columns; ++q) {
                state[q].active = q != 1;
                state[q].alpha = 0.25;
                for (unsigned row = 0; row < 3; ++row)
                    p[perm[row] * Columns + q] = 1 + row + 0.5 * q;
                for (unsigned row = 0; row < 3; ++row)
                    for (unsigned other = 0; other < 3; ++other)
                        expected[perm[row] * Columns + q] += A[row][other] * p[perm[other] * Columns + q];
            }
            ap.fill(-77);
            r.fill(1);
            const pcg::workspace<double, double> work{x.data(), r.data(), ap.data(), p.data(), z.data(), nullptr, state.data()};
            pcg::column_sums<double, Columns> total{};
            for (int offset = 0; offset < 2; ++offset) {
                const pcg::pcg_work<std::int64_t> range{0, 4, 2, offset, 3};
                const auto sum = mapped
                    ? pcg::step_columns<1, Columns>(pcg::operation::multiply, step_math{}, work,
                          ptr.data(), col.data(), values.data(), static_cast<const double*>(nullptr), range, 0, perm.data())
                    : pcg::step_columns<1, Columns>(pcg::operation::multiply, step_math{}, work,
                          ptr.data(), col.data(), values.data(), static_cast<const double*>(nullptr), range, 0);
                for (unsigned q = 0; q < Columns; ++q) total.values[q] += sum.values[q];
            }
            for (unsigned q = 0; q < Columns; ++q) {
                double expected_dot = 0;
                for (unsigned row = 0; row < 3; ++row) {
                    const auto i = row * Columns + q;
                    EXPECT_EQ(ap[i], state[q].active ? expected[i] : -77);
                    expected_dot += expected[i] * p[i];
                }
                EXPECT_EQ(total.values[q], state[q].active ? expected_dot : 0);
            }
            pcg::step_columns<1, Columns>(pcg::operation::residual, step_math{}, work,
                ptr.data(), col.data(), values.data(), static_cast<const double*>(nullptr),
                pcg::pcg_work<std::int64_t>{0, 3, 1, 0, 3}, 0, perm.data());
            for (unsigned row = 0; row < 3; ++row) for (unsigned q = 0; q < Columns; ++q) {
                const auto i = row * Columns + q;
                EXPECT_EQ(x[i], state[q].active ? 0.25 * p[i] : 0);
                EXPECT_EQ(r[i], state[q].active ? 1 - 0.25 * expected[i] : 1);
            }
        }
    };
    check.operator()<1, int>();
    check.operator()<4, int>();
    check.operator()<1, unsigned>();
    check.operator()<4, unsigned>();
}

TEST(GpuPcg, ProductsRequireFinitePositiveValues) {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (auto mode : {pcg::kFinalizeRzInit, pcg::kFinalizeRz, pcg::kFinalizeAlpha}) {
        for (double product : {0.0, -1.0, inf, -inf, nan, 1.0}) {
            SCOPED_TRACE(::testing::Message() << mode << ' ' << product);
            pcg::solve_state<double, double> state{};
            state.rz = 2;
            state.active = 1;
            state.iters = 3;
            state = pcg::advance(recurrence_math{}, state, mode, product, 4);
            EXPECT_EQ(state.active, unsigned(product == 1.0));
            EXPECT_EQ(state.iters, 3u);
            EXPECT_EQ(state.tolerance_stop, 0u);
            if (product != 1.0) {
                EXPECT_EQ(state.rz, 2);
            } else if (mode == pcg::kFinalizeAlpha) {
                EXPECT_EQ(state.alpha, 2);
            } else {
                EXPECT_EQ(state.rz, 1);
                EXPECT_EQ(state.beta, mode == pcg::kFinalizeRzInit ? 0 : 0.5);
            }
        }
    }
}

TEST(GpuPcg, OverflowingCoefficientsBreakDownBeforeUpdatingTheSolution) {
    const double small = std::numeric_limits<double>::min();
    const double large = std::numeric_limits<double>::max();
    for (auto mode : {pcg::kFinalizeRz, pcg::kFinalizeAlpha}) {
        SCOPED_TRACE(mode);
        pcg::solve_state<double, double> state{};
        state.rz = mode == pcg::kFinalizeRz ? small : large;
        state.active = 1;
        state = pcg::advance(recurrence_math{}, state, mode,
                             mode == pcg::kFinalizeRz ? large : small, 1);
        EXPECT_EQ(state.active, 0u);
        EXPECT_EQ(state.iters, 0u);
        EXPECT_EQ(state.tolerance_stop, 0u);
    }
}

TEST(GpuPcg, ResidualCheckCountsTheCompletedIterationEvenOnBreakdown) {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (double residual_squared : {-1.0, inf, nan, 0.0}) {
        SCOPED_TRACE(residual_squared);
        pcg::solve_state<double, double> state{};
        state.active = 1;
        state.thr = 1e-16;
        state = pcg::advance(recurrence_math{}, state, pcg::kFinalizeCheck,
                             residual_squared, 4);
        EXPECT_EQ(state.active, 0u);
        EXPECT_EQ(state.iters, 4u);
        EXPECT_EQ(state.tolerance_stop, unsigned(residual_squared == 0.0));
        if (!std::isnan(residual_squared)) {
            EXPECT_EQ(state.rr, residual_squared);
        }
    }
}

TEST(GpuPcg, DevicePredicationRespectsIterationLimitsAndConvergence) {
    const auto check = [&]<unsigned Width>() {
        for (unsigned limit : {0u, 1u, 5u, 9u}) for (unsigned stop : {1u, 3u, 9u}) {
            SCOPED_TRACE(::testing::Message() << Width << ' ' << limit << ' ' << stop);
            commands<Width> gpu{stop};
            pcg::solve(gpu, limit);
            const unsigned expected = std::min(limit, stop);
            EXPECT_EQ(gpu.initializations, unsigned(expected > 0));
            EXPECT_EQ(gpu.iterations, expected);
            EXPECT_EQ(gpu.directions, expected ? expected - 1 : 0);
            EXPECT_EQ(gpu.preconditions, expected);
            EXPECT_EQ(gpu.batches, std::max(1u, (expected + Width - 1) / Width));
        }
    };
    check.template operator()<1>();
    check.template operator()<4>();
    check.template operator()<8>();
}

TEST(GpuPcg, ResidualGrowthDoesNotStopBeforeTolerance) {
    pcg::solve_state<double, double> state{};
    state.thr = 1e-16;
    state.active = 1;
    for (unsigned iteration : {1u, 50u, 100u, 150u}) {
        state = pcg::advance(recurrence_math{}, state, pcg::kFinalizeCheck, 4.0, iteration);
        EXPECT_EQ(state.active, 1u);
        EXPECT_EQ(state.iters, iteration);
        EXPECT_EQ(state.rr, 4.0);
    }
    state = pcg::advance(recurrence_math{}, state, pcg::kFinalizeCheck, 1e-18, 151);
    EXPECT_EQ(state.active, 0u);
    EXPECT_EQ(state.iters, 151u);
}

TEST(GpuPcg, InputScalingKeepsOrdinaryValuesAndNormalizesExtremes) {
    namespace scaling = apxchol::detail::gpu_scaling;
    for (const double value : {0.0, 1.0, 1.5})
        EXPECT_EQ(scaling::fp32_scale(value), 1.0);
    for (const double value : {0x1p-32, 0x1p32, 1e-100, 1e100, std::numeric_limits<double>::min(),
                               std::numeric_limits<double>::max()}) {
        const double scale = scaling::fp32_scale(value);
        EXPECT_TRUE(std::isfinite(scale));
        EXPECT_GE(value * scale, 1.0);
        EXPECT_LT(value * scale, 2.0);
        EXPECT_EQ((value * scale) / scale, value);
    }
    const double tiny = std::numeric_limits<double>::denorm_min();
    const double scale = scaling::fp32_scale(tiny);
    EXPECT_TRUE(std::isnormal(float(tiny * scale)));
    EXPECT_EQ((tiny * scale) / scale, tiny);
}

TEST(GpuPcg, InputScalingFollowsTheReferenceMagnitude) {
    namespace scaling = apxchol::detail::gpu_scaling;
    // The power of two at the square root of the diagonal scale.
    EXPECT_EQ(scaling::reference_scale(1.0, 1.0), 1.0);
    EXPECT_EQ(scaling::reference_scale(4e30, 4e30), 0x1p50);
    EXPECT_EQ(scaling::reference_scale(4e-30, 4e-30), 0x1p-49);
    EXPECT_EQ(scaling::reference_scale(0x1p-40, 0x1p80), 0x1p10);
    EXPECT_EQ(scaling::reference_scale(std::numeric_limits<double>::infinity(), 0.0), 1.0);
    // A reference of 1 is the rule without one.
    for (const double value : {0.0, 0x1p-33, 0x1p-32, 3.0, 0x1p32, 0x1p33, 1e-100, 1e100})
        EXPECT_EQ(scaling::fp32_scale(value, 1.0), scaling::fp32_scale(value));
    for (const double reference : {0x1p-49, 0x1p50}) {
        for (const double relative : {1.0, 1.5})
            EXPECT_EQ(scaling::fp32_scale(reference * relative, reference), 1.0);
        for (const double value : {reference * 0x1p-33, reference * 0x1p-32, reference * 0x1p32,
                                   reference * 0x1.8p32, 1e-200, 1.0, 1e200}) {
            const double scale = scaling::fp32_scale(value, reference);
            EXPECT_NE(scale, 1.0);
            EXPECT_GE(value * scale, reference);
            EXPECT_LT(value * scale, 2 * reference);
            EXPECT_EQ((value * scale) / scale, value);
        }
    }
}

TEST(GpuPcg, OnlyVerifiedToleranceFailuresCanRestartWithinTheBudget) {
    using apxchol::detail::pcg_restart;
    EXPECT_TRUE(pcg_restart(true, false, 2e-8, 4, 1));
    EXPECT_FALSE(pcg_restart(false, false, 2e-8, 4, 1));
    EXPECT_FALSE(pcg_restart(true, true, 1e-9, 4, 1));
    EXPECT_FALSE(pcg_restart(true, false, 2e-8, 0, 1));
    EXPECT_FALSE(pcg_restart(true, false, 2e-8, 4, 0));
    for (double value : {std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()})
        EXPECT_FALSE(pcg_restart(true, false, value, 4, 1));
}

TEST(GpuPcg, ContinuationChargesEachCompletedAttempt) {
    using apxchol::detail::pcg_continue;
    auto restart = [](auto progress, auto remaining) {
        return apxchol::detail::pcg_restart(true, false, 2e-8, progress, remaining);
    };
    struct failure {};
    int total = 4;
    EXPECT_THROW(pcg_continue(total, 10, restart, [&](int remaining) {
        if (remaining == 4) throw failure{};
        EXPECT_EQ(6, remaining);
        return 2;
    }), failure);
    EXPECT_EQ(6, total);

    std::int64_t wide = std::int64_t(std::numeric_limits<int>::max()) + 1;
    pcg_continue(wide, 10, restart, [](int) { ADD_FAILURE(); return 1; });
    EXPECT_EQ(std::int64_t(std::numeric_limits<int>::max()) + 1, wide);
}

TEST(GpuPcg, ContinuationStopsOnZeroProgressOrExhaustedBudget) {
    for (int last : {0, 3}) {
        int iterations = 2;
        std::vector<int> budgets;
        apxchol::detail::pcg_continue(iterations, 8, [](int progress, int remaining) {
            return apxchol::detail::pcg_restart(true, false, 2e-8, progress, remaining);
        }, [&](int remaining) {
            budgets.push_back(remaining);
            return budgets.size() == 1 ? 3 : last;
        });
        EXPECT_EQ(budgets, (std::vector<int>{6, 3}));
        EXPECT_EQ(iterations, 5 + last);
    }
}
