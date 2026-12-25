#include <gtest/gtest.h>
#include <algorithm>
#include "csc_test_util.h"
#include "scoped_env.h"
#include "apxchol/detail/checkpoint.h"
#include "apxchol/solver/solve.h"
#include "apxchol/solver/detail/solve_backend.h"
#include "apxchol/solver/detail/solver_route.h"
#include <array>
#include <cstdlib>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#if !defined(APXCHOL_USE_METAL) && !defined(APXCHOL_USE_CUDA) && !defined(APXCHOL_64BIT_EDGE_INDICES)
#include "../src/network_solve.h"
#include "grid_laplacian.h"
#endif

using csc_access = apxchol::detail::sparse_csc_access;
namespace test = apxchol::test;

namespace {

#if defined(APXCHOL_USE_METAL)
constexpr int cpu_guard_rows = 32 * 1024;
#elif defined(APXCHOL_USE_CUDA)
constexpr int cpu_guard_rows = 1;
#endif

test::sparse_matrix operator_matrix(int n = 65) {
    std::vector<test::triplet> entries;
    for (int i = 0; i < n; ++i) {
        entries.push_back({i, i, 5.0});
        for (int offset : {1, 7}) {
            const int j = (i + offset) % n;
            entries.push_back({i, j, -1.0});
            entries.push_back({j, i, -1.0});
        }
    }
    return test::from_triplets(n, n, entries);
}

using apxchol::test::linspaced;
using apxchol::test::with_entry;
void expect_solution(const test::sparse_matrix& matrix,
                     const std::vector<double>& rhs, const apxchol::solve_result& result) {
    ASSERT_EQ(result.x.size(), static_cast<std::size_t>(matrix.rows));
    EXPECT_TRUE(test::all_finite(result.x));
    EXPECT_LT(test::relative_residual(matrix, result.x, rhs), 1e-8);
}

std::vector<apxchol::solve_options> host_only_options() {
    std::vector<apxchol::solve_options> options(4);
    options[0].factor_opts.experimental.partitioner = apxchol::partitioner_kind::priority_greedy;
    options[1].factor_opts.experimental.cpu_schedule = apxchol::cpu_sptrsv_schedule::levels;
    options[2].factor_opts.experimental.sampler = apxchol::clique_sampler::trace_cycle;
    options[2].factor_opts.experimental.exact_core_max_h = 3;
    options[3].factor_opts.experimental.sampler = apxchol::clique_sampler::trace_cycle;
    options[3].factor_opts.experimental.double_cycle_min_h = 4;
    return options;
}
} // namespace

TEST(SolveRoutes, CpuRouteTypeIsIndependentOfCudaBuild) {
    static_assert(std::is_same_v<decltype(std::declval<apxchol::detail::cpu_route&>().trsv()),
                                 const apxchol::detail::omp_sptrsv&>);
    SUCCEED();
}

TEST(SolveRoutes, ExplicitCpuDoesNotPrewarm) {
#if defined(APXCHOL_USE_CUDA)
    const bool started = apxchol::detail::cuda_context::state().started;
    if (const char* visible = std::getenv("CUDA_VISIBLE_DEVICES");
        visible && std::string(visible) == "-1") {
        // The dedicated CTest runs this before any device test, in a fresh process.
        EXPECT_FALSE(started);
    }
#endif
    const auto matrix = operator_matrix();
    const std::vector<double> rhs = linspaced(matrix.rows, 1.0, 2.0);
    apxchol::solve_options options;
    options.backend = apxchol::solve_backend::cpu;
    const auto result = apxchol::solve(test::csc(matrix), rhs, 1e-10, std::nullopt, {}, options);
    EXPECT_EQ(result.backend, apxchol::solve_backend::cpu);
    expect_solution(matrix, rhs, result);
    // A reusable solver on the CPU route stays on CPU as well, including
    // preconditioner applications for an external Krylov solver.
    apxchol::solver reusable(test::csc(matrix), options);
    const auto reused = reusable.solve(rhs, 1e-10);
    EXPECT_EQ(reused.backend, apxchol::solve_backend::cpu);
    expect_solution(matrix, rhs, reused);
    EXPECT_TRUE(test::all_finite(reusable.apply(rhs)));
    const auto factor = apxchol::factorize(test::csc(matrix));
    EXPECT_EQ(csc_access::vals(factor.L).size(), factor.L.nonZeros());
    EXPECT_EQ(csc_access::inner(factor.L).size(), factor.L.nonZeros());
    EXPECT_EQ(factor.perm.size(), static_cast<std::size_t>(matrix.rows));
#if defined(APXCHOL_USE_CUDA)
    EXPECT_FALSE(apxchol::detail::factorization_access::device_factor(factor));
#endif
#if defined(APXCHOL_USE_CUDA)
    EXPECT_EQ(apxchol::detail::cuda_context::state().started, started);
#endif
}

#if !defined(APXCHOL_USE_METAL) && !defined(APXCHOL_USE_CUDA) && !defined(APXCHOL_64BIT_EDGE_INDICES)
TEST(SolveRoutes, OneShotRecoversIndependentPairsWithoutIterations) {
    // Eliminating one endpoint of every edge leaves one zero equation per
    // component. A balanced load needs no PCG steps on the reduced graph.
    constexpr int n = 80;
    std::vector<test::triplet> t;
    std::vector<double> b(n);
    for (int i = 0; i < n; i += 2) {
        t.insert(t.end(), {{i, i, 1}, {i + 1, i + 1, 1}, {i + 1, i, -1}, {i, i + 1, -1}});
        b[i] = 1;
        b[i + 1] = -1;
    }
    const auto matrix = test::from_triplets(n, n, t);
    apxchol::solve_options options;
    options.backend = apxchol::solve_backend::cpu;
    for (auto sampler : {apxchol::clique_sampler::gks, apxchol::clique_sampler::trace_cycle}) {
        options.factor_opts.experimental.sampler = sampler;
        const auto r = apxchol::solve(test::csc(matrix), b, 1.e-8, 1, {}, options);
        ASSERT_TRUE(r.converged);
        EXPECT_EQ(r.iterations, 0);
        EXPECT_EQ(test::relative_residual(matrix, r.x, b), 0.);
        EXPECT_EQ(r.residual, 0.);
        for (int i = 0; i < n; ++i) EXPECT_EQ(r.x[i], .5 * b[i]);
    }
    EXPECT_FALSE(apxchol::solve(test::csc(matrix), b, 1.e-8, 0, {}, options).converged);

    auto weighted = matrix;
    for (auto& v : std::span(weighted.values).last(4)) v *= 2.;
    const auto heavy = apxchol::solve(test::csc(weighted), b, 1.e-8, 1, {}, options);
    ASSERT_TRUE(heavy.converged);
    EXPECT_EQ(heavy.iterations, 0);
    EXPECT_EQ(heavy.x[n - 2] - heavy.x[n - 1], .5);

    // Still sorted, with the correct degree in every column.
    // Moving one endpoint without its transpose breaks symmetry.
    auto unpaired = matrix;
    unpaired.row_idx[unpaired.col_ptr[n - 1]] = n - 3;
    EXPECT_THROW(apxchol::solve(test::csc(unpaired), b, 1.e-8, 5, {}, options),
                 std::invalid_argument);

    b[0] += 1;
    b[2] -= 1;  // Balanced globally, incompatible on two components.
    const apxchol::detail::csc_input input(test::csc(matrix));
    EXPECT_FALSE(apxchol::detail::network_solve{}.prepare(input, b, 1.e-8));
    const auto bad = apxchol::solve(test::csc(matrix), b, 1.e-8, 5, {}, options);
    EXPECT_FALSE(bad.converged);
    EXPECT_GE(bad.residual, 1.e-8);
}

TEST(SolveRoutes, OneShotVerifiesNegligibleReducedLoadsBeforePcg) {
    // Eliminating vertex 0 leaves only the perturbation at two survivors.
    const auto a = test::grid_laplacian(1, 64);
    std::vector<double> b(64);
    b[0] = 1;
    b[1] = -1;
    for (double h : {1.e-12, 0x1p-600, std::numeric_limits<double>::denorm_min()}) {
        b[3] = h;
        b[7] = -h;
        const auto r = apxchol::solve(test::csc(a), b, 1.e-8, 1);
        ASSERT_TRUE(r.converged);
        EXPECT_EQ(r.iterations, 0);
        EXPECT_EQ(r.x[0] - r.x[1], 1.);
        EXPECT_GT(r.residual, 0.);
        EXPECT_DOUBLE_EQ(r.residual, h);
    }
    // Eight individually unscalable currents have a representable relative norm.
    b[0] = 2;
    b[1] = -2;
    const double h = std::numeric_limits<double>::denorm_min();
    for (int i = 0; i < 8; ++i) b[3 + 4 * i] = i % 2 ? -h : h;
    EXPECT_EQ(apxchol::solve(test::csc(a), b).residual, h);
}

TEST(SolveRoutes, OneShotRecoversLeafCurrentsAfterCentering) {
    // Before centering, the path endpoint is about 128. Adding each leaf
    // load there loses the same low bit 1024 times at the hub.
    constexpr int end = 256, leaves = 1024, n = end + 2 + leaves;
    constexpr double load = 0x1p-11 + 0x1p-48;
    apxchol::detail::graph g(n);
    for (int i = 0; i < end; ++i) g.add_edge(i, i + 1, 1.);
    for (int i = end + 1; i < n - 1; ++i) g.add_edge(0, i, 1.);
    g.add_edge(end, n - 1, 1.);
    const auto a = test::from_csc(apxchol::detail::laplacian(g).ref());
    std::vector<double> b(n);
    b[0] = 1 - leaves * load;
    b[end] = -1;
    std::fill(b.begin() + end + 1, b.end() - 1, load);
    apxchol::solve_options options;
    options.num_threads = 1;
    const auto r = apxchol::solve(test::csc(a), b, 1.e-12, 200, {}, options);
    EXPECT_TRUE(r.converged);
    EXPECT_LT(r.residual, 1.e-12);
    double current = r.x[0] - r.x[1];
    for (int i = end + 1; i < n - 1; ++i) current += r.x[0] - r.x[i];
    EXPECT_NEAR(current, b[0], 1.e-12);
}

static test::sparse_matrix clique_with_leaves(int k, int leaves_per_vertex) {
    const int n = k * (1 + leaves_per_vertex);
    apxchol::detail::graph g(n);
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < i; ++j) g.add_edge(i, j, 1.);
    for (int i = k; i < n; ++i) g.add_edge(i, i % k, 1.);
    return test::from_csc(apxchol::detail::laplacian(g).ref());
}

TEST(SolveRoutes, OneShotChecksLeafCurrentAtTolerance) {
    const auto a = clique_with_leaves(16, 3);
    // Divert a small part of the leaf load to vertex 1. The zero guess
    // misses tolerance only if the low bit of the leaf current is counted.
    constexpr double load = 1.1616, tol = 1.e-8;
    std::vector<double> b(a.rows);
    b[16] = load;
    b[0] = load * tol - load;
    b[1] = -(b[0] + load);
    const auto r = apxchol::solve(test::csc(a), b, tol);
    ASSERT_TRUE(r.converged);
    EXPECT_GT(r.iterations, 0);
    EXPECT_LT(test::relative_residual(a, r.x, b), tol);
}

TEST(SolveRoutes, OneShotReportsLeafErrorWithTinyUnrelatedLoad) {
    const auto a = clique_with_leaves(16, 3);
    std::vector<double> b(a.rows);
    b[16] = 1.1616;
    b[0] = -b[16];
    b[1] = 1.e-100;
    b[2] = -b[1];
    const auto r = apxchol::solve(test::csc(a), b);
    ASSERT_TRUE(r.converged);
    EXPECT_EQ(r.iterations, 0);
    // Centering leaves opposite errors of 2^-53 at the leaf and its parent.
    // The tiny pair has a normal squared norm but negligible relative weight.
    EXPECT_DOUBLE_EQ(r.residual, 0x1p-53 / b[16]);
}

TEST(SolveRoutes, OneShotPreservesTheSamplerOnTheReducedClique) {
    // Three unloaded leaves per vertex reduce away, leaving the clique.
    constexpr int k = 16, n = 4 * k;
    const auto a = clique_with_leaves(k, 3);
    const auto s = clique_with_leaves(k, 0);
    std::vector<double> b(n);
    b[0] = 1;
    b[6] = -1;
    apxchol::solve_options options;
    options.num_threads = 1;
    const apxchol::detail::csc_input input(test::csc(a));
    apxchol::detail::checkpoint timings;
    for (auto sampler : {apxchol::clique_sampler::gks, apxchol::clique_sampler::trace_cycle}) {
        options.factor_opts.experimental.sampler = sampler;
        const auto y = apxchol::solver(test::csc(s), options).solve(std::span(b).first(k), 1.e-8, 1);
        const auto r = apxchol::solve(test::csc(a), b, 1.e-8, 1, {}, options);
        ASSERT_EQ(r.iterations, 1);
        for (int i = 0; i < n; ++i)
            EXPECT_NEAR(r.x[i] - r.x[0], y.x[i % k] - y.x[0], 1.e-12);

        // The profiled CLI path includes recovery once, even after a short solve.
        const double before = timings.total("pcg");
        const auto profiled = apxchol::detail::solver_access::solve_once(
            input, b, 1.e-8, 1, {}, options, &timings);
        EXPECT_EQ(profiled.x, r.x);
        EXPECT_EQ(profiled.residual, r.residual);
        EXPECT_NEAR(timings.total("pcg") - before, profiled.solve_seconds, 1.e-12);
        EXPECT_GT(timings.total("pcg.recover_and_verify"), 0.);
        EXPECT_GT(timings.total("pcg.exit_check"), 0.);
        EXPECT_GT(timings.total("setup.network_reduction"), 0.);
    }
    std::vector<double> guess(n);
    guess[31] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(apxchol::solve(test::csc(a), b, 1.e-8, 1, guess, options), std::invalid_argument);
}

// Every pivot joins five of the m survivors, at the given offsets around a
// ring. Each survivor also has `leaves` leaves. Pivots come first, then survivors.
static test::sparse_matrix degree_five_pivots(int m, std::array<int, 5> offsets, int leaves) {
    const int n = (2 + leaves) * m;
    apxchol::detail::graph g(n);
    for (int i = 0; i < m; ++i) {
        for (int k = 0; k < 5; ++k)
            g.add_edge(i, m + (i + offsets[k]) % m, (1 + (3 * i + 7 * k) % 31) / 8.);
        for (int k = 0; k < leaves; ++k) g.add_edge(m + i, (2 + k) * m + i, 1 + k);
    }
    return test::from_csc(apxchol::detail::laplacian(g).ref());
}

TEST(SolveRoutes, OneShotMatchesTheDenseSchurComplement) {
    constexpr int m = 41;
    const auto matrix = degree_five_pivots(m, {0, 1, 2, 3, 4}, 2);
    const int n = static_cast<int>(matrix.rows);
    const auto x = test::random_vector(n, 42);
    const auto b = test::multiply(matrix, x);
    const apxchol::detail::csc_input input(test::csc(matrix));
    apxchol::detail::network_solve plan;
    ASSERT_TRUE(plan.prepare(input, b, 1.e-8));
    const auto& layer = plan.layer;
    ASSERT_EQ(layer.survivors, m);

    const auto A = test::to_dense(matrix);
    const auto S = test::to_dense(test::from_csc(layer.S.ref()));
    const auto low = layer.restrict_load(input, b);
    std::vector<double> y(m);
    for (int i = 0; i < n; ++i) {
        const int r = layer.id[i];
        ASSERT_EQ(r >= 0, i >= m && i < 2 * m);
        if (r < 0) continue;
        y[r] = x[i];
        double load = b[i];
        for (int p = 0; p < n; ++p)
            if (layer.id[p] < 0) load -= A(i, p) * b[p] / A(p, p);
        EXPECT_NEAR(low[r], load, 1.e-12);
        for (int j = m; j < 2 * m; ++j) {
            double expected = A(i, j);
            for (int p = 0; p < n; ++p)
                if (layer.id[p] < 0) expected -= A(i, p) * A(p, j) / A(p, p);
            EXPECT_NEAR(S(r, layer.id[j]), expected, 1.e-12);
            EXPECT_EQ(S(r, layer.id[j]), S(layer.id[j], r));
        }
    }
    const auto lifted = layer.lift(input, b, y);
    for (int i = 0; i < n; ++i) EXPECT_NEAR(lifted[i], x[i], 1.e-12);

    const auto r = apxchol::solve(test::csc(matrix), b, 1.e-8, 500);
    ASSERT_TRUE(r.converged);
    EXPECT_LT(test::relative_residual(matrix, r.x, b), 1.e-8);
}

TEST(SolveRoutes, OneShotSkipsAReductionThatAddsEntries) {
    // The same pivots, but no two of them share a pair of neighbors. Each
    // removes 11 entries and adds 20, more than the leaves save.
    const auto matrix = degree_five_pivots(41, {0, 1, 4, 14, 16}, 2);
    std::vector<double> b(matrix.rows);
    b[0] = 1;
    b[6] = -1;
    const apxchol::detail::csc_input input(test::csc(matrix));
    apxchol::detail::network_solve plan;
    EXPECT_FALSE(plan.prepare(input, b, 1.e-8));
    EXPECT_TRUE(plan.layer.S.empty());
    const auto r = apxchol::solve(test::csc(matrix), b, 1.e-8, 500);
    ASSERT_TRUE(r.converged);
    EXPECT_LT(test::relative_residual(matrix, r.x, b), 1.e-8);
}

TEST(SolveRoutes, OneShotNeedsPivotsOnAQuarterOfTheEdges) {
    // A clique of 21 vertices has 210 edges, so 70 leaves are a quarter of all.
    for (int leaves : {69, 70}) {
        constexpr int k = 21;
        apxchol::detail::graph g(k + leaves);
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < i; ++j) g.add_edge(i, j, 1.);
        for (int i = 0; i < leaves; ++i) g.add_edge(i % k, k + i, 1.);
        const auto matrix = apxchol::detail::laplacian(g);
        std::vector<double> b(k + leaves);
        b[0] = 1;
        b[1] = -1;
        apxchol::detail::network_solve plan;
        EXPECT_EQ(plan.prepare(matrix.ref(), b, 1.e-8), leaves == 70);
    }
}

TEST(SolveRoutes, OneShotChecksOriginalEquationsAfterReduction) {
    // A path, a star and a stored zero diagonal. The reduction shortens the
    // path and collapses the star to an isolated vertex.
    constexpr int n = 135;
    std::vector<test::triplet> edges{{134, 134, 0}};
    auto connect = [&](int i, int j) {
        edges.insert(edges.end(), {{i, i, 1}, {j, j, 1}, {i, j, -1}, {j, i, -1}});
    };
    for (int i = 1; i < 128; ++i) connect(i - 1, i);
    for (int i = 129; i < 134; ++i) connect(128, i);
    const auto matrix = test::from_triplets(n, n, edges);
    std::vector<double> b(n);
    b[0] = 1;
    b[127] = -1;
    b[128] = -5;
    std::fill(b.begin() + 129, b.begin() + 134, 1.);
    const auto r = apxchol::solve(test::csc(matrix), b, 1.e-8, 100);
    ASSERT_TRUE(r.converged);
    EXPECT_LE(r.iterations, 100);
    EXPECT_NEAR(r.residual, test::relative_residual(matrix, r.x, b), 1.e-11);
    EXPECT_NEAR(r.x[0] - r.x[127], 127., 1.e-4);
    EXPECT_EQ(r.x[134], 0.);
    for (int i = 129; i < 134; ++i) EXPECT_NEAR(r.x[i] - r.x[128], 1., 1.e-10);

    // A shift at an interior vertex must be retained even when all edges
    // are unit weight. Dropping it changes the solution by a constant.
    const auto shifted = with_entry(matrix, 65, 65, 3.);
    const auto grounded = apxchol::solve(test::csc(shifted), b, 1.e-8, 100);
    ASSERT_TRUE(grounded.converged);
    EXPECT_NEAR(grounded.x[65], 0., 1.e-6);
    b[65] += 1;
    const auto s = apxchol::solve(test::csc(shifted), b, 1.e-8, 100);
    ASSERT_TRUE(s.converged);
    expect_solution(shifted, b, s);
    EXPECT_NEAR(s.x[65], 1., 1.e-6);
}
#endif

TEST(SolveRoutes, OneShotUsesTheInitialGuess) {
    const auto matrix = operator_matrix();
    const std::vector<double> rhs = linspaced(matrix.rows, 1.0, 2.0);
    apxchol::solve_options options;
    options.backend = apxchol::solve_backend::cpu;
    const auto cold = apxchol::solve(test::csc(matrix), rhs, 1e-10, std::nullopt, {}, options);
    ASSERT_TRUE(cold.converged);
    ASSERT_GT(cold.iterations, 0);
    const auto warm = apxchol::solve(test::csc(matrix), rhs, 1e-10, std::nullopt, cold.x, options);
    EXPECT_TRUE(warm.converged);
    EXPECT_LT(warm.iterations, cold.iterations);
    const std::vector<double> short_guess(matrix.rows - 1, 0.0);
    EXPECT_THROW(apxchol::solve(test::csc(matrix), rhs, 1e-10, std::nullopt, short_guess, options),
                 std::invalid_argument);
}

TEST(SolveRoutes, AutomaticSelectionRespectsConfigurationAndAvailability) {
    const auto matrix = operator_matrix();
    const std::vector<double> rhs(matrix.rows, 1.0);
    const auto cases = host_only_options();
    ASSERT_EQ(cases.size(), 4u);
    for (std::size_t i = 0; i < cases.size(); ++i) {
        SCOPED_TRACE(i);
        EXPECT_EQ(apxchol::detail::select_solve_backend(cases[i]),
                  apxchol::solve_backend::cpu);
        const auto result = apxchol::solve(test::csc(matrix), rhs, std::nullopt, std::nullopt, {}, cases[i]);
        EXPECT_EQ(result.backend, apxchol::solve_backend::cpu);
        expect_solution(matrix, rhs, result);
    }
}

TEST(SolveRoutes, ScalarAutomaticUsesCpuWithoutPrewarming) {
#if defined(APXCHOL_USE_CUDA)
    const bool started = apxchol::detail::cuda_context::state().started;
#endif
    const auto matrix = operator_matrix(1);
    const std::vector<double> rhs(1, 1.0);
    apxchol::solve_options options;
    EXPECT_EQ(test::select_solve_backend(options, matrix),
              apxchol::solve_backend::cpu);
    apxchol::solver owner(test::csc(matrix), options);
    EXPECT_EQ(owner.backend(), apxchol::solve_backend::cpu);
    EXPECT_EQ(owner.factor_storage(), apxchol::factor_storage_type::fp32);
    expect_solution(matrix, rhs, owner.solve(rhs));
    if (apxchol::detail::omp_sptrsv::fp16_supported()) {
        options.factor_opts.factor_storage = apxchol::factor_storage_type::fp16;
        apxchol::solver half(test::csc(matrix), options);
        EXPECT_EQ(half.backend(), apxchol::solve_backend::cpu);
        EXPECT_EQ(half.factor_storage(), apxchol::factor_storage_type::fp16);
        expect_solution(matrix, rhs, half.solve(rhs));
    }
#if defined(APXCHOL_USE_CUDA)
    EXPECT_EQ(apxchol::detail::cuda_context::state().started, started);
#endif
}

#if defined(APXCHOL_USE_METAL) || defined(APXCHOL_USE_CUDA)
TEST(SolveRoutes, AutomaticCpuGuardBoundary) {
    const apxchol::solve_options options;
    const auto at_boundary = operator_matrix(cpu_guard_rows);
    EXPECT_EQ(test::select_solve_backend(options, at_boundary),
              apxchol::solve_backend::cpu);
    const auto above_boundary = operator_matrix(cpu_guard_rows + 1);
    EXPECT_EQ(test::select_solve_backend(options, above_boundary),
              apxchol::detail::select_solve_backend(options));
}
#endif

#if defined(APXCHOL_USE_METAL)
TEST(SolveRoutes, MetalGpuSupportsFp32AndFp16Storage) {
    if (!apxchol::backend_available(apxchol::solve_backend::gpu)) GTEST_SKIP() << "no usable Metal device";
    const auto matrix = operator_matrix();
    const std::vector<double> rhs = linspaced(matrix.rows, 1.0, 2.0);
    for (auto storage : {apxchol::factor_storage_type::fp32, apxchol::factor_storage_type::fp16}) {
        SCOPED_TRACE(storage == apxchol::factor_storage_type::fp16 ? "float16" : "float32");
        apxchol::solve_options options;
        options.backend = apxchol::solve_backend::gpu;
        options.factor_opts.factor_storage = storage;
        const auto result = apxchol::solve(test::csc(matrix), rhs, 1e-10, std::nullopt, {}, options);
        EXPECT_EQ(result.backend, apxchol::solve_backend::gpu);
        expect_solution(matrix, rhs, result);
    }
}
#endif
TEST(SolveRoutes, ExplicitGpuRejectsUnsupportedConfigurationsBeforeSetup) {
#if defined(APXCHOL_USE_CUDA)
    const bool started = apxchol::detail::cuda_context::state().started;
#endif
    const auto matrix = operator_matrix();
    const std::vector<double> rhs(matrix.rows, 1.0);
    auto cases = host_only_options();
    ASSERT_EQ(cases.size(), 4u);
    for (auto& options : cases) {
        options.backend = apxchol::solve_backend::gpu;
        EXPECT_THROW(apxchol::detail::select_solve_backend(options), std::invalid_argument);
        EXPECT_THROW(apxchol::solve(test::csc(matrix), rhs, std::nullopt, std::nullopt, {}, options), std::invalid_argument);
    }
#if defined(APXCHOL_USE_CUDA)
    EXPECT_EQ(apxchol::detail::cuda_context::state().started, started);
#endif
}

TEST(SolveRoutes, CommonOwnerRejectsEmptyInput) {
    const test::sparse_matrix empty(0, 0);
    for (const auto backend : {apxchol::solve_backend::automatic,
                              apxchol::solve_backend::cpu, apxchol::solve_backend::gpu}) {
        apxchol::solve_options options;
        options.backend = backend;
        EXPECT_THROW(apxchol::solver(test::csc(empty), options), std::invalid_argument);
    }
}

TEST(SolveRoutes, CpuFactorReuseAndExportRemainAvailable) {
    const auto matrix = operator_matrix();
    apxchol::solve_options options;
    options.backend = apxchol::solve_backend::cpu;
    apxchol::solver solver(test::csc(matrix), options);
    ASSERT_FALSE(csc_access::vals(solver.factor().L).empty());
    auto factor = solver.factor();
    apxchol::solver adopted(test::csc(matrix), std::move(factor), options);
    for (double offset : {0.5, 2.0}) {
        const std::vector<double> rhs = linspaced(matrix.rows, offset, offset + 1);
        const auto result = adopted.solve(rhs);
        EXPECT_EQ(result.backend, apxchol::solve_backend::cpu);
        expect_solution(matrix, rhs, result);
    }
}

TEST(SolveRoutes, FactorStorageAppliesToNewFactorsAndAdoptionKeepsIt) {
    const auto matrix = operator_matrix();
    const std::vector<double> rhs = linspaced(matrix.rows, 1.0, 2.0);
    for (bool fp16 : {false, true}) {
        apxchol::solve_options options;
        options.backend = apxchol::solve_backend::cpu;
        options.factor_opts.factor_storage = fp16
            ? apxchol::factor_storage_type::fp16 : apxchol::factor_storage_type::fp32;
#if defined(APXCHOL_USE_CUDA)
        EXPECT_EQ(apxchol::detail::cuda_sptrsv::fp16_resolved(options.factor_opts.factor_storage), fp16);
#endif
        if (fp16 && !apxchol::detail::omp_sptrsv::fp16_supported()) {
            EXPECT_THROW(apxchol::solver(test::csc(matrix), options), std::runtime_error);
            continue;
        }
        apxchol::solver original(test::csc(matrix), options);
        auto factor = original.factor();
        // The installed factor keeps its storage whatever the options say.
        options.factor_opts.factor_storage = fp16
            ? apxchol::factor_storage_type::fp32 : apxchol::factor_storage_type::fp16;
        apxchol::solver adopted(test::csc(matrix), std::move(factor), options);
        const auto storage = fp16 ? apxchol::factor_storage_type::fp16
                                  : apxchol::factor_storage_type::fp32;
        EXPECT_EQ(original.factor_storage(), storage);
        EXPECT_EQ(adopted.factor_storage(), storage);
        expect_solution(matrix, rhs, original.solve(rhs, 1e-10));
        expect_solution(matrix, rhs, adopted.solve(rhs, 1e-10));
    }
}

TEST(SolveRoutes, RequiredGpuPreconditionerValidatesHostFactorsBeforeCuda) {
#if !defined(APXCHOL_USE_CUDA)
    GTEST_SKIP() << "CUDA preconditioner type required";
#else
    const bool started = apxchol::detail::cuda_context::state().started;
    const auto matrix = operator_matrix();
    const auto valid = apxchol::factorize(test::csc(matrix));
    ASSERT_FALSE(apxchol::detail::factorization_access::device_factor(valid));
    auto options = apxchol::solve_options{};
    options.backend = apxchol::solve_backend::gpu;
    for (int defect = 0; defect < 6; ++defect) {
        auto malformed = valid;
        switch (defect) {
            case 0: malformed.perm[1] = malformed.perm[0]; break;
            case 1: csc_access::outer(malformed.L).back()++; break;
            case 2: csc_access::vals(malformed.L).front() = 0; break;
            case 3: csc_access::inner(malformed.L).front() = malformed.L.rows(); break;
            case 4: csc_access::vals(malformed.L).front() = std::numeric_limits<float>::quiet_NaN(); break;
            case 5: csc_access::release_values(malformed.L); break;
        }
        EXPECT_THROW(apxchol::solver(test::csc(matrix), malformed, options), std::invalid_argument) << defect;
    }
    EXPECT_THROW(apxchol::solver(test::csc(operator_matrix(32)), valid, options), std::invalid_argument);
    apxchol::factorization grounded;
    csc_access::n(grounded.L) = 1;
    csc_access::outer(grounded.L) = {0, 0};
    grounded.perm = {0};
    grounded.sddm = false;
    try {
        apxchol::solver rejected(test::csc(test::sparse_matrix(1, 1)), grounded, options);
        FAIL() << "a scalar Laplacian CUDA factor must be rejected";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what()).find("scalar Laplacian"), std::string::npos);
    }
    EXPECT_EQ(apxchol::detail::cuda_context::state().started, started);
#endif
}

TEST(SolveRoutes, AutomaticAndExplicitGpuUseOwnedSetup) {
#if !defined(APXCHOL_USE_CUDA) || defined(APXCHOL_64BIT_NODE_INDICES)
    GTEST_SKIP() << "32-bit-node CUDA solve required";
#else
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) GTEST_SKIP() << "CUDA unavailable";
    const auto matrix = operator_matrix(std::max(65, cpu_guard_rows + 1));
    const std::vector<double> rhs = linspaced(matrix.rows, 1.0, 2.0);
    for (const auto backend : {apxchol::solve_backend::automatic, apxchol::solve_backend::gpu}) {
        for (const auto sampler : {apxchol::clique_sampler::gks, apxchol::clique_sampler::trace_cycle}) {
            SCOPED_TRACE(static_cast<int>(backend));
            SCOPED_TRACE(static_cast<int>(sampler));
            apxchol::solve_options options;
            options.backend = backend;
            options.factor_opts.experimental.sampler = sampler;
            apxchol::detail::checkpoint timings;
            const auto result = test::with_timings(matrix, options, timings).solve(rhs, 1e-10);
            EXPECT_EQ(result.backend, apxchol::solve_backend::gpu);
            EXPECT_GT(timings.total("setup.gpu_owned_factorization"), 0.0);
            EXPECT_GT(timings.total("pcg.gpu_pcg_loop"), 0.0);
            expect_solution(matrix, rhs, result);
        }
    }
#endif
}

TEST(SolveRoutes, UnsupportedStoredLayoutSelectsCpuBeforeSetup) {
#if !defined(APXCHOL_USE_CUDA) || defined(APXCHOL_64BIT_NODE_INDICES)
    GTEST_SKIP() << "32-bit-node CUDA route required";
#else
    {
        // Numerically symmetric, but the device builder needs stored mates.
        const auto matrix = with_entry(operator_matrix(std::max(65, cpu_guard_rows + 1)), 0, 2, 0.0);
        const std::vector<double> rhs(matrix.rows, 1.0);
        apxchol::solve_options options;
        ASSERT_EQ(test::select_solve_backend(options, matrix), apxchol::solve_backend::cpu);
        apxchol::detail::checkpoint timings;
        const auto result = test::with_timings(matrix, options, timings).solve(rhs);
        EXPECT_EQ(result.backend, apxchol::solve_backend::cpu);
        EXPECT_GT(timings.total("setup.backend_selection"), 0.0);
        expect_solution(matrix, rhs, result);
        options.backend = apxchol::solve_backend::gpu;
        EXPECT_THROW(apxchol::solve(test::csc(matrix), rhs, std::nullopt, std::nullopt, {}, options), std::invalid_argument);
    }
#endif
}

#if defined(APXCHOL_USE_METAL)
TEST(SolveRoutes, OperatorOutsideMetalRangeSelectsCpuBeforeSetup) {
    auto matrix = test::scaled(test::identity(cpu_guard_rows + 1), 0x1p104);
    const std::vector<double> rhs(matrix.rows, 1.0);
    apxchol::solve_options options;
    EXPECT_EQ(test::select_solve_backend(options, matrix), apxchol::solve_backend::cpu);
    apxchol::detail::checkpoint timings;
    const auto result = test::with_timings(matrix, options, timings).solve(rhs);
    EXPECT_EQ(result.backend, apxchol::solve_backend::cpu);
    EXPECT_GT(timings.total("setup.backend_selection"), 0.0);
    expect_solution(matrix, rhs, result);
    options.backend = apxchol::solve_backend::gpu;
    EXPECT_THROW(apxchol::solve(test::csc(matrix), rhs, std::nullopt, std::nullopt, {}, options), std::exception);

    options.backend = apxchol::solve_backend::automatic;
    matrix = with_entry(matrix, 0, 0, std::numeric_limits<double>::infinity());
    EXPECT_THROW(apxchol::solve(test::csc(matrix), rhs, std::nullopt, std::nullopt, {}, options), std::invalid_argument);
}
#endif

TEST(SolveRoutes, HiddenDeviceUsesCpuAutomaticallyAndRejectsExplicitGpu) {
#if !defined(APXCHOL_USE_CUDA) || defined(APXCHOL_64BIT_NODE_INDICES)
    GTEST_SKIP() << "32-bit-node CUDA route required";
#else
    const char* visible = std::getenv("CUDA_VISIBLE_DEVICES");
    if (!visible || std::string(visible) != "-1")
        GTEST_SKIP() << "exercised by solve_routes_no_cuda_device in a fresh hidden-device process";
    const auto matrix = operator_matrix(std::max(65, cpu_guard_rows + 1));
    const std::vector<double> rhs(matrix.rows, 1.0);
    apxchol::solve_options options;
    EXPECT_EQ(apxchol::detail::select_solve_backend(options), apxchol::solve_backend::cpu);
    const auto automatic = apxchol::solve(test::csc(matrix), rhs, std::nullopt, std::nullopt, {}, options);
    EXPECT_EQ(automatic.backend, apxchol::solve_backend::cpu);
    expect_solution(matrix, rhs, automatic);
    options.backend = apxchol::solve_backend::gpu;
    EXPECT_THROW(apxchol::solve(test::csc(matrix), rhs, std::nullopt, std::nullopt, {}, options), std::exception);
    apxchol::solve_options cpu;
    cpu.backend = apxchol::solve_backend::cpu;
    expect_solution(matrix, rhs, apxchol::solve(test::csc(matrix), rhs, std::nullopt, std::nullopt, {}, cpu));
#endif
}

TEST(SolveRoutes, IncompatibleBuildRejectsExplicitGpuAndAutoSelectsCpu) {
#if defined(APXCHOL_USE_METAL) || (defined(APXCHOL_USE_CUDA) && !defined(APXCHOL_64BIT_NODE_INDICES))
    GTEST_SKIP() << "exercised by the CPU-only and wide-node configurations";
#else
    apxchol::solve_options options;
    EXPECT_EQ(apxchol::detail::select_solve_backend(options), apxchol::solve_backend::cpu);
#if defined(APXCHOL_USE_CUDA)
    const bool started = apxchol::detail::cuda_context::state().started;
#endif
    const auto matrix = operator_matrix();
    const std::vector<double> rhs(matrix.rows, 1.0);
    const auto result = apxchol::solve(test::csc(matrix), rhs, std::nullopt, std::nullopt, {}, options);
    EXPECT_EQ(result.backend, apxchol::solve_backend::cpu);
    expect_solution(matrix, rhs, result);
    options.backend = apxchol::solve_backend::gpu;
    EXPECT_THROW(apxchol::solve(test::csc(matrix), rhs, std::nullopt, std::nullopt, {}, options), std::invalid_argument);
#if defined(APXCHOL_USE_CUDA)
    EXPECT_EQ(apxchol::detail::cuda_context::state().started, started);
#endif
#endif
}

TEST(SolveRoutes, GpuSingletonSddmAndUnsupportedEmptyFactorAreExplicit) {
#if !defined(APXCHOL_USE_CUDA) || defined(APXCHOL_64BIT_NODE_INDICES)
    GTEST_SKIP() << "32-bit-node CUDA solve required";
#else
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) GTEST_SKIP() << "CUDA unavailable";
    apxchol::solve_options options;
    options.backend = apxchol::solve_backend::gpu;
    const test::sparse_matrix matrix = test::scaled(test::identity(1), 2.0);
    const apxchol::solver owner(test::csc(matrix), options);
    ASSERT_TRUE(std::get<apxchol::detail::cuda_route>(
        apxchol::detail::solver_access::route(owner)).trsv().adopted_device_factor());
    const std::vector<double> rhs(1, 2.0);
    const auto result = apxchol::solve(test::csc(matrix), rhs, 1e-10, std::nullopt, {}, options);
    EXPECT_EQ(result.backend, apxchol::solve_backend::gpu);
    expect_solution(matrix, rhs, result);

    // The current device finalizer does not support a zero-dimensional L11.
    // A singleton Laplacian is a valid CPU problem; automatic selection keeps
    // this unsupported factor on CPU before setup.
    const test::sparse_matrix singleton_laplacian(1, 1);
    const std::vector<double> zero(1, 0.0);
    apxchol::solve_options cpu;
    cpu.backend = apxchol::solve_backend::cpu;
    const auto trivial = apxchol::solve(test::csc(singleton_laplacian), zero, std::nullopt, std::nullopt, {}, cpu);
    EXPECT_EQ(trivial.backend, apxchol::solve_backend::cpu);
    EXPECT_EQ(trivial.iterations, 0);
    EXPECT_EQ(trivial.residual, 0.0);
    EXPECT_EQ(test::max_abs(trivial.x), 0.0);
    EXPECT_THROW(apxchol::solve(test::csc(singleton_laplacian), zero, std::nullopt, std::nullopt, {}, options), std::invalid_argument);
    options.backend = apxchol::solve_backend::automatic;
    const auto automatic = apxchol::solve(test::csc(singleton_laplacian), zero, std::nullopt, std::nullopt, {}, options);
    EXPECT_EQ(automatic.backend, apxchol::solve_backend::cpu);
    EXPECT_EQ(automatic.residual, 0.0);
    EXPECT_EQ(test::max_abs(automatic.x), 0.0);
#endif
}

#if defined(APXCHOL_USE_CUDA)
TEST(SolveRoutes, CudaTriangularSolveWithoutFactorThrows) {
    const apxchol::detail::cuda_sptrsv empty;
    std::vector<double> x(1, 1.0);
    EXPECT_THROW(empty.solve_LLt(x.data(), x.data()), std::logic_error);
    EXPECT_THROW(empty.solve_LLt_dev<1>(x.data(), x.data()), std::logic_error);
}
#endif

TEST(SolveRoutes, OneCallSamplerFollowsTheColumnCountOnCpu) {
    apxchol::solve_options options;
    options.backend = apxchol::solve_backend::cpu;
    for (std::int64_t columns : {1, 4, 15}) {
        auto o = options;
        apxchol::detail::choose_sampler(o, columns);
        EXPECT_EQ(o.factor_opts.experimental.sampler, apxchol::clique_sampler::gks) << columns;
    }
    for (std::int64_t columns : {16, 64}) {
        auto o = options;
        apxchol::detail::choose_sampler(o, columns);
        EXPECT_EQ(o.factor_opts.experimental.sampler, apxchol::clique_sampler::trace_cycle) << columns;
    }
}

TEST(SolveRoutes, OneCallSamplerUsesTheGpuThresholdOnlyWhereTheGpuIsChosen) {
    apxchol::solve_options options;
    std::int64_t threshold = 16;
    if (apxchol::detail::select_solve_backend(options) == apxchol::solve_backend::gpu) {
#if !defined(APXCHOL_USE_CUDA)
        threshold = 8;   // Metal
#endif
    }
    auto below = options, at = options;
    apxchol::detail::choose_sampler(below, threshold - 1);
    apxchol::detail::choose_sampler(at, threshold);
    EXPECT_EQ(below.factor_opts.experimental.sampler, apxchol::clique_sampler::gks) << threshold;
    EXPECT_EQ(at.factor_opts.experimental.sampler, apxchol::clique_sampler::trace_cycle) << threshold;
}
