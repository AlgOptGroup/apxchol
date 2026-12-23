#include <gtest/gtest.h>
#include "csc_test_util.h"
#include "scoped_env.h"
#include "scoped_omp_threads.h"
#include "apxchol/graph/conversions.h"
#include "apxchol/operator_class.h"
#include "apxchol/solver/detail/gpu_diagnostics.h"
#include "apxchol/solver/elimination/gpu_round_shadow.h"
#include "apxchol/solver/gpu_block_frontend.h"
#include "apxchol/solver/solve.h"
#include "apxchol/solver/detail/solver_route.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <vector>

using csc_access = apxchol::detail::sparse_csc_access;

namespace {
using apxchol::node_index;
using matrix = apxchol::test::sparse_matrix;
using host_graph = apxchol::detail::graph;
using apxchol::detail::gpu_round_shadow_input;

struct weighted_edge { int u, v; double weight; };

// Eligibility of a fixture as the library's CSC; a matrix that is not square
// is never eligible.
bool gpu_owned_csc_supported(const matrix& A) {
    const apxchol::test::internal_csc input(A);
    return input.square() && apxchol::detail::gpu_owned_csc_supported(input.ref());
}

using apxchol::test::set_entry;
// An operator_view of a fixture, keeping the converted input alive.
struct viewed {
    apxchol::test::internal_csc input;
    apxchol::detail::operator_view op;
    explicit viewed(const matrix& A) : input(A), op(input.ref()) {}
};

matrix make_matrix(int n, const std::vector<weighted_edge>& edges, double shift = 0.0) {
    std::vector<apxchol::test::triplet> entries;
    std::vector<double> diagonal(n, shift);
    for (const auto& e : edges) {
        entries.push_back({e.u, e.v, -e.weight});
        entries.push_back({e.v, e.u, -e.weight});
        diagonal[e.u] += e.weight; diagonal[e.v] += e.weight;
    }
    for (int v = 0; v < n; ++v) entries.push_back({v, v, diagonal[v]});
    return apxchol::test::from_triplets(n, n, entries);
}

[[maybe_unused]] matrix selector_matrix() {
    std::vector<weighted_edge> edges;
    for (int u = 0; u < 12; ++u)
        for (int v = u + 1; v < 12; ++v) edges.push_back({u, v, 1.0});
    for (int u = 12; u < 127; ++u)
        if (u != 62 && u != 63 && u != 64) edges.push_back({u, u + 1, 0.5});
    for (int u = 14; u < 120; u += 9) edges.push_back({u, u + 7, 2.0});
    edges.push_back({0, 128, 0.0}); // Stored zero remains a topological incidence.
    return make_matrix(132, edges); // Includes disconnected components and isolates.
}

[[maybe_unused]] gpu_round_shadow_input host_snapshot(const matrix& A) {
    auto graph = apxchol::detail::make_graph(apxchol::test::internal_csc(A));
    return apxchol::detail::make_gpu_round_shadow_input(
        graph, std::span<const node_index>{}, 0);
}

[[maybe_unused]] void expect_same_snapshot(const gpu_round_shadow_input& got,
                          const gpu_round_shadow_input& expected) {
    ASSERT_EQ(got.vertex_count, expected.vertex_count);
    EXPECT_EQ(got.owner_offsets, expected.owner_offsets);
    EXPECT_EQ(got.active, expected.active);
    EXPECT_EQ(got.pivots, expected.pivots);
    EXPECT_EQ(got.seeds, expected.seeds);
    ASSERT_EQ(got.excess.size(), expected.excess.size());
    for (std::size_t v = 0; v < got.excess.size(); ++v)
        EXPECT_EQ(std::bit_cast<std::uint64_t>(got.excess[v]),
                  std::bit_cast<std::uint64_t>(expected.excess[v])) << "excess vertex=" << v;
    ASSERT_EQ(got.incidences.size(), expected.incidences.size());
    for (std::size_t i = 0; i < got.incidences.size(); ++i) {
        EXPECT_EQ(got.incidences[i].owner, expected.incidences[i].owner) << i;
        EXPECT_EQ(got.incidences[i].neighbor, expected.incidences[i].neighbor) << i;
        EXPECT_EQ(std::bit_cast<std::uint64_t>(double(got.incidences[i].weight)),
                  std::bit_cast<std::uint64_t>(double(expected.incidences[i].weight))) << i;
    }
}

} // namespace

TEST(GpuDirectCscHost, RejectsUnsupportedStoredFormatsBeforeCuda) {
    scoped_omp_threads serial(1);
    const auto valid = make_matrix(3, {{0,1,1.0},{0,2,2.0},{1,2,0.5}});
    ASSERT_TRUE(gpu_owned_csc_supported(valid));
    std::vector<matrix> unsupported;
    unsupported.emplace_back(0, 0);
    unsupported.emplace_back(2, 3);
    for (bool lower : {false, true}) {
        std::vector<apxchol::test::triplet> entries{{0,0,1.0},{1,1,1.0}};
        entries.push_back({lower ? 1 : 0, lower ? 0 : 1, -1.0});
        unsupported.push_back(apxchol::test::from_triplets(2, 2, entries));
    }
    for (int corruption = 0; corruption < 8; ++corruption) {
        auto bad = valid;
        switch (corruption) {
        case 0: bad.row_idx[1] = bad.row_idx[0]; break; // duplicate
        case 1: std::swap(bad.row_idx[0], bad.row_idx[1]); break;
        case 2: bad.row_idx[1] = -1; break;
        case 3: bad.row_idx[1] = 3; break;
        case 4: bad.col_ptr[1] = -1; break;
        case 5: bad.col_ptr[2] = bad.col_ptr[3] + 1; break;
        case 6: bad.col_ptr[2] = -1; break;
        case 7: bad.col_ptr[0] = 1; break;
        }
        unsupported.push_back(std::move(bad));
    }
    ASSERT_EQ(unsupported.size(), 12u);
    for (std::size_t i = 0; i < unsupported.size(); ++i) {
        SCOPED_TRACE(i);
        EXPECT_FALSE(gpu_owned_csc_supported(unsupported[i]));
#if defined(APXCHOL_USE_CUDA) && defined(APXCHOL_GPU_ROUND_SHADOW_TEST_FAULTS)
        // No runtime/device probe: unsupported layouts must stop on the host.
        const auto got = gpu_owned_csc_supported(unsupported[i])
            ? apxchol::detail::gpu_initial_owned_csc_for_test(apxchol::test::internal_csc(unsupported[i]))
            : apxchol::detail::gpu_owned_csc_test_result{};
        EXPECT_FALSE(got.eligible); EXPECT_TRUE(got.initial.incidences.empty());
#endif
    }
}

TEST(GpuDirectCscHost, CertifiedEligibilityMatchesRawForValidatedInputs) {
    scoped_omp_threads serial(1);
    std::vector<matrix> fixtures;
    fixtures.push_back(make_matrix(4, {{0,1,1.0},{1,2,2.0}}, 0.5));
    fixtures.emplace_back(0, 0);
    fixtures.emplace_back(4, 4); // Isolates, no stored entries.
    fixtures.push_back(make_matrix(3, {}, 1.0));
    auto tolerated = fixtures.front();
    set_entry(tolerated, 0,1, -std::nextafter(1.0, 2.0));
    fixtures.push_back(tolerated);
    fixtures.push_back(make_matrix(3, {{0,1,std::numeric_limits<double>::denorm_min()}}, 1.0));
    auto paired_zero = make_matrix(3, {{0,1,0.0}}, 1.0);
    set_entry(paired_zero, 0,1, -0.0);
    fixtures.push_back(paired_zero);
    // Validation ignores zeros; structural eligibility must still reject a
    // missing zero mate, including balanced but unrelated upper/lower zeros.
    for (bool lower : {false, true}) {
        auto one_zero = make_matrix(3, {}, 1.0);
        set_entry(one_zero, lower ? 1 : 0, lower ? 0 : 1, 0.0);
        const viewed checked(one_zero);
        EXPECT_EQ(checked.op.scan().offdiag_nnz, 0);
        EXPECT_FALSE(gpu_owned_csc_supported(checked.op));
        fixtures.push_back(one_zero);
    }
    auto unrelated_zeros = make_matrix(3, {}, 1.0);
    set_entry(unrelated_zeros, 1,0, 0.0);
    set_entry(unrelated_zeros, 1,2, -0.0);
    EXPECT_FALSE(gpu_owned_csc_supported(viewed(unrelated_zeros).op));
    fixtures.push_back(unrelated_zeros);
    auto lumped = make_matrix(3, {{0,1,1.0},{1,2,-1e-6}}, 1.0);
    const viewed op_lumped(lumped);
    EXPECT_EQ(op_lumped.op.lumped(), 2);
    fixtures.push_back(lumped);
    for (std::size_t i = 0; i < fixtures.size(); ++i) {
        SCOPED_TRACE(i);
        const viewed checked(fixtures[i]);
        EXPECT_EQ(gpu_owned_csc_supported(checked.op), gpu_owned_csc_supported(checked.op.matrix()));
    }
}

TEST(GpuDirectCscHost, CertifiedEligibilityRejectsDuplicateAndUnsortedZeroColumns) {
    scoped_omp_threads serial(1);
    for (bool duplicate : {false, true}) {
        auto A = make_matrix(4, {{0,2,0.0},{0,3,0.0}}, 1.0);
        ASSERT_EQ(A.row_idx[1], 2);
        ASSERT_EQ(A.row_idx[2], 3);
        if (duplicate) A.row_idx[2] = 2;
        else std::swap(A.row_idx[1], A.row_idx[2]);
        // The numerical scan has no edges to reject. Strict layout validation
        // must run even when an operator_view was constructed successfully.
        const viewed checked(A);
        ASSERT_EQ(checked.op.scan().offdiag_nnz, 0);
        EXPECT_FALSE(gpu_owned_csc_supported(checked.op));
        EXPECT_FALSE(gpu_owned_csc_supported(A));
    }
}

TEST(GpuDirectCscHost, NumericalCertificateRejectsMissingTinyNonzeroMates) {
    scoped_omp_threads serial(1);
    for (double weight : {1.0, std::numeric_limits<double>::denorm_min()}) {
        for (bool lower : {false, true}) {
            auto A = make_matrix(3, {}, 1.0);
            set_entry(A, lower ? 1 : 0, lower ? 0 : 1, -weight);
            EXPECT_THROW((void)viewed(A), std::invalid_argument);
        }
        auto balanced = make_matrix(3, {}, 1.0);
        set_entry(balanced, 1,0, -weight);
        set_entry(balanced, 1,2, -weight);
        EXPECT_THROW((void)viewed(balanced), std::invalid_argument);
    }
}

TEST(GpuDirectCsc, InitialArraysMatchHostBuilderIncludingRoundingAndSignedZero) {
#if !defined(APXCHOL_USE_CUDA) || !defined(APXCHOL_GPU_ROUND_SHADOW_TEST_FAULTS)
    GTEST_SKIP() << "CUDA direct CSC experiment and test hooks required";
#else
    if (!apxchol::detail::gpu_round_shadow_runtime_available()) GTEST_SKIP() << "CUDA unavailable";
    std::vector<matrix> fixtures;
    fixtures.push_back(make_matrix(9, {{0,3,2.0},{1,3,0.5},{3,4,0x1p-10},{5,6,4.0}}));
    fixtures.push_back(make_matrix(1, {}));
    fixtures.push_back(make_matrix(1, {}, 2.5));
    fixtures.emplace_back(7, 7); // Compressed, all isolates, no stored diagonal.
    fixtures.push_back(make_matrix(5, {{0,1,1.0+0x1p-24},
        {0,2,std::nextafter(1.0+0x1p-24, 2.0)}, {0,3,0x1p24+1.0}, {3,4,0x1p-140}}, 0.5));
    auto asymmetric = make_matrix(4, {{0,1,1.0},{2,3,1.0+0x1p-25}});
    for (int v = 0; v < 4; ++v) set_entry(asymmetric, v,v, 2.0);
    set_entry(asymmetric, 0,1, -std::nextafter(1.0, 2.0));
    set_entry(asymmetric, 2,3, -std::nextafter(1.0+0x1p-25, 2.0));
    const viewed tolerated(asymmetric);
    EXPECT_EQ(tolerated.op.lumped(), 0);
    fixtures.push_back(asymmetric); // Tolerated asymmetry still uses LOWER weights twice.
    // Zero row sums by the lower triangle. The tolerated upper entry must not
    // ground the component.
    auto ungrounded = make_matrix(2, {{0,1,1.0}});
    set_entry(ungrounded, 0,1, -(1.0 - 5e-11));
    EXPECT_EQ(host_snapshot(ungrounded).excess, std::vector<double>(2, 0.0));
    fixtures.push_back(ungrounded);
    auto signed_zero = make_matrix(3, {{0,1,-0.0}}, 1.0);
    set_entry(signed_zero, 1,0, +0.0); set_entry(signed_zero, 0,1, -0.0);
    fixtures.push_back(signed_zero);
    for (int threads : {1, 3}) {
        scoped_omp_threads team(threads);
        for (std::size_t i = 0; i < fixtures.size(); ++i) {
            SCOPED_TRACE(threads);
            SCOPED_TRACE(i);
            const auto& A = fixtures[i];
            ASSERT_TRUE(gpu_owned_csc_supported(A));
            const auto expected = host_snapshot(A);
            const auto got = apxchol::detail::gpu_initial_owned_csc_for_test(apxchol::test::internal_csc(A));
            ASSERT_TRUE(got.eligible);
            expect_same_snapshot(got.initial, expected);
            EXPECT_EQ(got.sddm, std::any_of(expected.excess.begin(), expected.excess.end(),
                [](double x) { return x > 0.0; }));
            EXPECT_EQ(got.initial.active, std::vector<std::uint8_t>(A.rows, 1));
            for (const auto& edge : got.initial.incidences) {
                const double canonical = static_cast<double>(static_cast<float>(
                    -A.coeff(std::max(edge.owner,edge.neighbor),std::min(edge.owner,edge.neighbor))));
                EXPECT_EQ(std::bit_cast<std::uint64_t>(double(edge.weight)), std::bit_cast<std::uint64_t>(canonical));
            }
        }
    }
    // Both endpoints of an asymmetric pair subtract its lower value.
    const auto asymmetry = host_snapshot(asymmetric);
    EXPECT_EQ(std::bit_cast<std::uint64_t>(asymmetry.excess[0]),
              std::bit_cast<std::uint64_t>(asymmetry.excess[1]));
    const auto zeros = host_snapshot(signed_zero);
    ASSERT_EQ(zeros.incidences.size(), 2u);
    EXPECT_TRUE(std::signbit(zeros.incidences[0].weight));
    EXPECT_TRUE(std::signbit(zeros.incidences[1].weight));
#endif
}

TEST(GpuDirectCsc, ExcessUsesOriginalOrderedDoublesAndStrictThreshold) {
#if !defined(APXCHOL_USE_CUDA) || !defined(APXCHOL_GPU_ROUND_SHADOW_TEST_FAULTS)
    GTEST_SKIP() << "CUDA direct CSC experiment and test hooks required";
#else
    if (!apxchol::detail::gpu_round_shadow_runtime_available()) GTEST_SKIP() << "CUDA unavailable";
    scoped_omp_threads serial(1);
    constexpr double diagonal = 1e12;
    const double equal = diagonal - 1.0;
    auto A = make_matrix(6, {{0,1,equal},{2,3,std::nextafter(equal,diagonal)},
                            {4,5,std::nextafter(equal,0.0)}});
    for (int v = 0; v < 6; ++v) set_entry(A, v,v, diagonal);
    ASSERT_EQ(diagonal - equal, diagonal * 1e-12);
    const auto expected = host_snapshot(A);
    EXPECT_EQ(expected.excess[0], 0.0); EXPECT_EQ(expected.excess[2], 0.0);
    EXPECT_GT(expected.excess[4], 1.0);
    {
        const auto got = apxchol::detail::gpu_initial_owned_csc_for_test(apxchol::test::internal_csc(A));
        ASSERT_TRUE(got.eligible);
        expect_same_snapshot(got.initial, host_snapshot(A));
        EXPECT_TRUE(got.sddm);
    }
    // Deliberate non-associative degree: retaining CSC row encounter order is
    // observable in the full fp64 excess even though the edge pool is fp32.
    auto ordered = make_matrix(5, {{0,1,0x1p40},{0,2,0x1p-13},{0,3,0x1p-13},{0,4,4.0}});
    set_entry(ordered, 0,0, 0x1p40 + 16.0);
    const auto want = host_snapshot(ordered);
    EXPECT_EQ(want.excess[0], 12.0);
    expect_same_snapshot(apxchol::detail::gpu_initial_owned_csc_for_test(apxchol::test::internal_csc(ordered)).initial, want);
#endif
}

TEST(GpuDirectCsc, InvalidNumericalInputsFailWithoutPublishingAnInitialSnapshot) {
#if !defined(APXCHOL_USE_CUDA) || !defined(APXCHOL_GPU_ROUND_SHADOW_TEST_FAULTS)
    GTEST_SKIP() << "CUDA direct CSC experiment and test hooks required";
#else
    if (!apxchol::detail::gpu_round_shadow_runtime_available()) GTEST_SKIP() << "CUDA unavailable";
    scoped_omp_threads serial(1);
    const auto valid = make_matrix(2, {{0,1,1.0}}, 1.0);
    for (int fault = 0; fault < 3; ++fault) {
        auto A = valid;
        if (fault == 0) set_entry(A, 0,1, std::numeric_limits<double>::quiet_NaN());
        if (fault == 1) set_entry(A, 0,0, std::numeric_limits<double>::infinity());
        if (fault == 2) set_entry(A, 1,0, 1.0); // Negative canonical graph weight.
        SCOPED_TRACE(fault);
        ASSERT_TRUE(gpu_owned_csc_supported(A));
        EXPECT_THROW((void)apxchol::detail::gpu_initial_owned_csc_for_test(apxchol::test::internal_csc(A)), std::invalid_argument);
    }
    const double overflow = 2.0 * static_cast<double>(std::numeric_limits<float>::max());
    auto A = make_matrix(2, {{0,1,overflow}});
    EXPECT_THROW((void)apxchol::detail::gpu_initial_owned_csc_for_test(apxchol::test::internal_csc(A)), std::invalid_argument);
#endif
}

TEST(GpuDirectCsc, FirstSelectorHasCorrectCandidatesAndIndependentProgress) {
#if !defined(APXCHOL_USE_CUDA)
    GTEST_SKIP() << "CUDA direct CSC required";
#else
    if (!apxchol::detail::gpu_round_shadow_runtime_available()) GTEST_SKIP() << "CUDA unavailable";
    scoped_omp_threads serial(1);
    const auto A = selector_matrix();
    const auto graph = apxchol::detail::make_graph(apxchol::test::internal_csc(A));
    ASSERT_TRUE(gpu_owned_csc_supported(A));
    std::vector<node_index> active(graph.n()); std::iota(active.begin(),active.end(),node_index{0});
    for (double quantile : {0.0, 0.3, 0.8}) {
        SCOPED_TRACE(quantile);
        apxchol::detail::gpu_round_shadow_session owner(true);
        std::unique_ptr<apxchol::detail::gpu_block_frontend> direct;
        owner.initialize_owned_csc(apxchol::detail::gpu_owned_csc_host_buffers(apxchol::test::internal_csc(A)), direct);
        apxchol::partition_options options;
        options.degree_quantile = quantile;
        const auto got = direct->prepare(active, options, 42, 0);
        const auto degrees = direct->host_active_degrees();
        std::size_t degree_sum = 0;
        for (node_index v : active) degree_sum += graph.adj_count(v);
        EXPECT_EQ(got.average_degree, double(degree_sum) / active.size());
        ASSERT_EQ(degrees.size(), active.size());
        for (node_index v : active) EXPECT_EQ(degrees[v], graph.adj_count(v));
        const auto candidate_view = direct->host_candidates();
        const std::vector<node_index> candidates(candidate_view.begin(),candidate_view.end());
        double threshold = options.degree_multiplier * got.average_degree;
        if (quantile > 0.0 && quantile < 1.0) {
            std::vector<node_index> sorted(degrees.begin(), degrees.end());
            std::sort(sorted.begin(), sorted.end());
            threshold = sorted[static_cast<std::size_t>(quantile * (sorted.size()-1))];
        }
        std::vector<node_index> wanted;
        for (node_index v : active) if (degrees[v] <= threshold) wanted.push_back(v);
        EXPECT_EQ(candidates, wanted);
        EXPECT_EQ(got.candidate_count, wanted.size());
        const auto selected = direct->select_block_greedy().data;
        ASSERT_FALSE(selected.empty());
        EXPECT_EQ(direct->select_block_greedy().data, selected);
        // The owned four-pass law need not finish maximality. Its exact
        // priority/snapshot contract is checked by GpuBoundedSelection.
        std::string receipt = std::to_string(direct->selected_degree_work());
        for (const auto vertex : selected) receipt += ":" + std::to_string(vertex);
        RecordProperty(std::string("direct_selection_") + std::to_string(quantile), receipt);
        std::vector<bool> picked(graph.n(),false);
        std::size_t degree_work = 0;
        for (node_index v : selected) {
            ASSERT_LT(v,graph.n());
            EXPECT_TRUE(std::binary_search(candidates.begin(),candidates.end(),v));
            ASSERT_FALSE(picked[v]); picked[v]=true; degree_work+=graph.adj_count(v);
        }
        for (node_index v : candidates) {
            bool neighbor_picked = false;
            for (const auto& edge : graph.neighbors(v)) neighbor_picked |= picked[edge.to];
            if (picked[v]) {
                EXPECT_FALSE(neighbor_picked);
            }
        }
        EXPECT_EQ(direct->selected_degree_work(), degree_work);
        EXPECT_EQ(direct->transfers().owned_residual_binds, 1u);
    }
#endif
}

TEST(GpuDirectCsc, InitialOwnerOutlivesInputAndRetiresEveryBorrowedSelectorRead) {
#if !defined(APXCHOL_USE_CUDA)
    GTEST_SKIP() << "CUDA direct CSC required";
#else
    if (!apxchol::detail::gpu_round_shadow_runtime_available()) GTEST_SKIP() << "CUDA unavailable";
    scoped_omp_threads serial(1);
    for (int operation = 0; operation < 5; ++operation) {
        SCOPED_TRACE(operation);
        auto owner = std::make_unique<apxchol::detail::gpu_round_shadow_session>(true);
        std::unique_ptr<apxchol::detail::gpu_block_frontend> direct;
        const auto original = selector_matrix();
        const auto graph = apxchol::detail::make_graph(apxchol::test::internal_csc(original));
        {
            auto temporary = original;
            ASSERT_TRUE(gpu_owned_csc_supported(temporary));
            owner->initialize_owned_csc(apxchol::detail::gpu_owned_csc_host_buffers(apxchol::test::internal_csc(temporary)), direct);
            // The owner must retain neither values nor index pointers.
            std::fill(temporary.values.begin(), temporary.values.end(), 0.0);
            std::fill(temporary.row_idx.begin(), temporary.row_idx.end(), 0);
            std::fill(temporary.col_ptr.begin(), temporary.col_ptr.end(), 0);
        }
        std::vector<node_index> active(graph.n()); std::iota(active.begin(),active.end(),node_index{0});
        apxchol::partition_options options;
        // Independent owned-policy oracle, built from the original host graph.
        // A generic CSR selector follows a different regional selection law.
        std::vector<node_index> degrees(graph.n()), candidates, expected_selected;
        std::size_t degree_sum = 0;
        for (auto v : active) { degrees[v] = graph.adj_count(v); degree_sum += degrees[v]; }
        // The oracle must resolve an unset quantile exactly as the library
        // does, or it grades the selector against a cap nobody asked for.
        const double q_cap = options.degree_quantile.value_or(
            apxchol::detail::degree_quantile_host_default);
        double threshold = options.degree_multiplier * double(degree_sum) / graph.n();
        if (q_cap > 0.0 && q_cap < 1.0) {
            auto sorted = degrees; std::sort(sorted.begin(), sorted.end());
            threshold = sorted[static_cast<std::size_t>(q_cap * (sorted.size() - 1))];
        }
        constexpr std::uint64_t seed = 42, phase = 0;
        auto key = [](node_index v) {
            std::uint64_t z = (seed ^ (phase * 0xD6E8FEB86659FD93ULL) ^ v) + 0x9E3779B97F4A7C15ULL;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        auto precedes = [&](node_index a, node_index b) {
            if (degrees[a] != degrees[b]) return degrees[a] < degrees[b];
            const auto ha = key(a), hb = key(b);
            return ha != hb ? ha < hb : a < b;
        };
        std::vector<unsigned char> status(graph.n(), 2);
        for (auto v : active) if (degrees[v] <= threshold) { candidates.push_back(v); status[v] = 0; }
        for (unsigned pass = 0; pass < 4; ++pass) {
            std::vector<node_index> winners;
            for (auto v : candidates) if (status[v] == 0) {
                bool wins = true;
                for (const auto& edge : graph.neighbors(v))
                    if (status[edge.to] == 0 && precedes(edge.to, v)) wins = false;
                if (wins) winners.push_back(v);
            }
            if (winners.empty()) break;
            for (auto v : winners) status[v] = 1;
            for (auto v : winners) for (const auto& edge : graph.neighbors(v))
                if (status[edge.to] == 0) status[edge.to] = 2;
        }
        std::size_t expected_work = 0;
        for (auto v : candidates) if (status[v] == 1) {
            expected_selected.push_back(v); expected_work += degrees[v];
        }
        ASSERT_FALSE(expected_selected.empty());
        direct->prepare(active, options, seed, phase);
        const auto selected = direct->select_block_greedy().data;
        EXPECT_EQ(selected, expected_selected);
        EXPECT_EQ(direct->select_block_greedy().data, selected);
        const auto got_candidates = direct->host_candidates(), got_degrees = direct->host_active_degrees();
        EXPECT_EQ(std::vector<node_index>(got_candidates.begin(), got_candidates.end()), candidates);
        EXPECT_EQ(std::vector<node_index>(got_degrees.begin(), got_degrees.end()), degrees);
        EXPECT_EQ(direct->selected_degree_work(), expected_work);
        EXPECT_EQ(direct->transfers().owned_residual_binds, 1u);
        owner.reset();
        try {
            switch (operation) {
            case 0: (void)direct->prepare(active,options); break;
            case 1: (void)direct->select_block_greedy(); break;
            case 2: (void)direct->host_candidates(); break;
            case 3: (void)direct->host_active_degrees(); break;
            case 4: (void)direct->device_selection(); break;
            }
            ADD_FAILURE() << "retired numerical owner was accepted";
        } catch (const std::exception& error) {
            EXPECT_NE(std::string(error.what()).find("residual generation is retired"),std::string::npos) << error.what();
        }
    }
#endif
}

TEST(GpuDirectCsc, ConsumingSolveRetainsDefaultFp16DropAndOriginalResidualWithoutGraphHandback) {
#if !defined(APXCHOL_USE_CUDA) || defined(APXCHOL_64BIT_NODE_INDICES)
    GTEST_SKIP() << "32-bit-node CUDA operator construction required";
#else
    if (!apxchol::detail::gpu_round_shadow_runtime_available()) GTEST_SKIP() << "CUDA unavailable";
    scoped_omp_threads serial(1);
    constexpr int n = 257;
    std::vector<weighted_edge> edges;
    for (int u = 0; u < n; ++u) for (int offset : {1,7}) edges.push_back({u,(u+offset)%n,1.0});
    for (double shift : {0.0, 1.0}) {
        SCOPED_TRACE(shift);
        const auto A = make_matrix(n,edges,shift);
        std::vector<double> exact(n);
        for (int v = 0; v < n; ++v) exact[v] = std::sin(v + 0.25);
        const std::vector<double> b = apxchol::test::multiply(A, exact);
        apxchol::solve_options setup;
        setup.backend = apxchol::solve_backend::gpu;
        setup.factor_opts.verbose = true;
        testing::internal::CaptureStderr();
        std::optional<apxchol::solver> owner;
        try { owner.emplace(apxchol::test::csc(A), setup); }
        catch (...) { const auto trace=testing::internal::GetCapturedStderr(); ADD_FAILURE()<<trace; throw; }
        const auto trace = testing::internal::GetCapturedStderr();
        const auto& preconditioner = std::get<apxchol::detail::cuda_route>(
            apxchol::detail::solver_access::route(*owner));
        ASSERT_NE(trace.find("[gpu-owned-csc] n=257 "),std::string::npos) << trace;
        EXPECT_NE(trace.find("host_graph_bytes=0 host_snapshot_bytes=0 selector_edge_upload_bytes=0"),std::string::npos) << trace;
        EXPECT_NE(trace.find("factor_entry_download_bytes=0"),std::string::npos) << trace;
        EXPECT_EQ(trace.find("handback_download_bytes="),std::string::npos) << trace;
        ASSERT_TRUE(preconditioner.trsv().adopted_device_factor());
        EXPECT_TRUE(preconditioner.trsv().fp16());
        EXPECT_GT(preconditioner.trsv().drop_stats().rel,0.0);
        EXPECT_TRUE(csc_access::vals(preconditioner.factor().L).empty());
        EXPECT_TRUE(csc_access::inner(preconditioner.factor().L).empty());
        EXPECT_GT(preconditioner.factor().rounds.size(),2u);
        apxchol::solve_options options;
        options.backend = apxchol::solve_backend::gpu;
        const auto solved = apxchol::solve(apxchol::test::csc(A), b, 1e-8, 1000, {}, options);
        ASSERT_EQ(solved.x.size(),static_cast<std::size_t>(n));
        EXPECT_LE(apxchol::test::relative_residual(A,solved.x,b),1e-8);
    }
#endif
}

// A sparse ring with a 100-vertex clique: the rounds peel the ring and leave
// the clique, a dense residual that the setup factors as one exact block.
TEST(GpuDirectCsc, DenseResidualTailSolvesToTolerance) {
#if !defined(APXCHOL_USE_CUDA) || defined(APXCHOL_64BIT_NODE_INDICES)
    GTEST_SKIP() << "32-bit-node CUDA operator construction required";
#else
    if (!apxchol::detail::gpu_round_shadow_runtime_available()) GTEST_SKIP() << "CUDA unavailable";
    constexpr int n = 3000, clique = 100;
    std::vector<weighted_edge> edges;
    for (int u = 0; u < n; ++u) edges.push_back({u, (u + 1) % n, 1.0 + (u % 5)});
    for (int u = 0; u < clique; ++u)
        for (int v = u + 1; v < clique; ++v) edges.push_back({u * 30, v * 30, 0.5 + ((u + v) % 3)});
    for (const auto sampler : {apxchol::clique_sampler::gks, apxchol::clique_sampler::trace_cycle})
    for (double shift : {0.0, 1e-3}) {
        SCOPED_TRACE(testing::Message() << int(sampler) << " " << shift);
        const auto A = make_matrix(n, edges, shift);
        std::vector<double> exact(n);
        for (int v = 0; v < n; ++v) exact[v] = std::cos(0.5 * v);
        if (shift == 0.0) {
            const double mean = std::accumulate(exact.begin(), exact.end(), 0.0) / n;
            for (double& x : exact) x -= mean;
        }
        const std::vector<double> b = apxchol::test::multiply(A, exact);
        apxchol::solve_options setup;
        setup.backend = apxchol::solve_backend::gpu;
        setup.factor_opts.verbose = true;
        setup.factor_opts.experimental.sampler = sampler;
        testing::internal::CaptureStderr();
        std::optional<apxchol::solver> owner;
        try { owner.emplace(apxchol::test::csc(A), setup); }
        catch (...) { ADD_FAILURE() << testing::internal::GetCapturedStderr(); throw; }
        const auto log = testing::internal::GetCapturedStderr();
        EXPECT_NE(log.find("[gpu-dense-tail]"), std::string::npos) << log;
        const auto result = owner->solve(b, 1e-8, 500);
        EXPECT_TRUE(result.converged);
        EXPECT_LE(apxchol::test::relative_residual(A, result.x, b), 1e-8);
    }
#endif
}

// The tail covers the last kDataflowTailMaxRows rows when they span at least
// kDenseTailMinRounds rounds, and the trailing chain otherwise.
TEST(GpuDirectCsc, DenseTailWidensOnDeepTails) {
#if !defined(APXCHOL_USE_CUDA)
    GTEST_SKIP() << "CUDA build required";
#else
    using apxchol::detail::cuda_dense_tail_begin;
    using apxchol::detail::kDenseTailMinRounds;
    constexpr std::size_t wide = apxchol::detail::kDataflowTailMaxRows, m = 3 * wide;
    // SDDM factor of m rows: one round of `head` rows, then rounds of `step`
    // rows, then `chain` single-vertex rounds.
    auto factor = [&](std::size_t step, std::size_t chain) {
        apxchol::factorization F;
        F.sddm = true;
        csc_access::resize(F.L, node_index(m));
        const std::size_t head = m - chain - (wide - chain) / step * step;
        F.rounds.push_back({m, head});
        for (std::size_t done = head; done < m - chain; done += step) F.rounds.push_back({m - done, step});
        for (std::size_t k = 0; k < chain; ++k) F.rounds.push_back({chain - k, 1});
        return F;
    };
    const std::size_t shallow = wide / (kDenseTailMinRounds / 2);   // about half the rounds
    EXPECT_EQ(cuda_dense_tail_begin(factor(shallow, 0)), -1);
    EXPECT_EQ(cuda_dense_tail_begin(factor(shallow, 10)), std::int64_t(m - 10));
    EXPECT_EQ(cuda_dense_tail_begin(factor(wide / kDenseTailMinRounds, 0)), std::int64_t(m - wide));
    // A chain of kDenseTailMinRounds single rows is deep by itself.
    EXPECT_EQ(cuda_dense_tail_begin(factor(wide, kDenseTailMinRounds)), std::int64_t(m - wide));
    // Columns after the last round count as one round each.
    auto open = factor(shallow, 0);
    std::size_t dropped = 0;
    while (dropped < kDenseTailMinRounds) { dropped += open.rounds.back().is_size; open.rounds.pop_back(); }
    EXPECT_EQ(cuda_dense_tail_begin(open), std::int64_t(m - wide));
#endif
}

// The dense tail reaches the triangular solve: the solver applies the tail
// block by its exact inverse, for one right-hand side and for a panel, and the
// solutions match the CPU route (no dense tail) within the PCG tolerance.
TEST(GpuDirectCsc, DenseTailSolveMatchesTheCpuRoute) {
#if !defined(APXCHOL_USE_CUDA) || defined(APXCHOL_64BIT_NODE_INDICES)
    GTEST_SKIP() << "32-bit-node CUDA operator construction required";
#else
    if (!apxchol::detail::gpu_round_shadow_runtime_available()) GTEST_SKIP() << "CUDA unavailable";
    // Ring with chords (well conditioned) and a 100-vertex clique left dense.
    constexpr int n = 3000, clique = 100, columns = 8;
    std::vector<weighted_edge> edges;
    for (int u = 0; u < n; ++u) {
        edges.push_back({u, (u + 1) % n, 1.0 + (u % 5)});
        if (const int v = (37 * u + 11) % n; v != u) edges.push_back({u, v, 0.5});
    }
    for (int u = 0; u < clique; ++u)
        for (int v = u + 1; v < clique; ++v) edges.push_back({u * 30, v * 30, 0.5 + ((u + v) % 3)});
    const double tol = 1e-10;
    for (const auto sampler : {apxchol::clique_sampler::gks, apxchol::clique_sampler::trace_cycle})
    for (double shift : {0.0, 1e-3}) {
        SCOPED_TRACE(testing::Message() << int(sampler) << " " << shift);
        const auto A = make_matrix(n, edges, shift);
        std::vector<double> B(std::size_t(n) * columns);
        for (int q = 0; q < columns; ++q) {
            std::vector<double> exact(n);
            for (int v = 0; v < n; ++v) exact[v] = std::cos(0.5 * v + q);
            const auto b = apxchol::test::multiply(A, exact);
            std::copy(b.begin(), b.end(), B.begin() + std::ptrdiff_t(q) * n);
        }
        auto solve_all = [&](apxchol::solve_backend backend, std::string* log) {
            apxchol::solve_options setup;
            setup.backend = backend;
            setup.factor_opts.verbose = log != nullptr;
            setup.factor_opts.experimental.sampler = sampler;
            if (log) testing::internal::CaptureStderr();
            std::optional<apxchol::solver> owner;
            try { owner.emplace(apxchol::test::csc(A), setup); }
            catch (...) { if (log) ADD_FAILURE() << testing::internal::GetCapturedStderr(); throw; }
            std::vector<double> X(B.size() + std::size_t(n));   // the batch, then the scalar solve
            const auto single = owner->solve(std::span<const double>(B.data(), n), tol, 1000);
            EXPECT_TRUE(single.converged);
            const auto batch = owner->solve(apxchol::const_matrix_view{B.data(), n, columns, n},
                                            apxchol::matrix_view{X.data(), n, columns, n}, tol, 1000);
            if (log) *log = testing::internal::GetCapturedStderr();
            for (const auto& column : batch.columns) EXPECT_TRUE(column.converged);
            std::copy(single.x.begin(), single.x.end(), X.begin() + std::ptrdiff_t(columns) * n);
            return X;
        };
        std::string log;
        const auto gpu = solve_all(apxchol::solve_backend::gpu, &log);
        EXPECT_NE(log.find("[apxchol] dense tail solve: rows="), std::string::npos) << log;
        {
            // The preconditioner itself: the GPU factor applied on CUDA (tail by
            // its inverse) and on CPU (substitution) agree to FP32 rounding.
            apxchol::solve_options setup;
            setup.backend = apxchol::solve_backend::gpu;
            setup.factor_opts.experimental.sampler = sampler;
            apxchol::solver device(apxchol::test::csc(A), setup);
            apxchol::solve_options host;
            host.backend = apxchol::solve_backend::cpu;
            apxchol::solver cpu_owner(apxchol::test::csc(A), device.factor(), host);
            std::vector<double> r(n);
            for (int v = 0; v < n; ++v) r[v] = std::sin(0.3 * v) + (v % 7 == 0 ? 1.0 : 0.0);
            const auto z_gpu = device.apply(r), z_cpu = cpu_owner.apply(r);
            double diff = 0, ref = 0;
            for (int v = 0; v < n; ++v) {
                diff = std::max(diff, std::abs(z_gpu[v] - z_cpu[v]));
                ref = std::max(ref, std::abs(z_cpu[v]));
            }
            EXPECT_LE(diff, 1e-4 * ref);
        }
        const auto cpu = solve_all(apxchol::solve_backend::cpu, nullptr);
        for (int q = 0; q <= columns; ++q) {
            std::vector<double> diff(n), ref(cpu.begin() + std::ptrdiff_t(q) * n, cpu.begin() + std::ptrdiff_t(q + 1) * n);
            for (int v = 0; v < n; ++v) diff[v] = gpu[std::size_t(q) * n + v] - ref[v];
            if (shift == 0.0) {   // Laplacian: compare up to the constant vector
                const double d = std::accumulate(diff.begin(), diff.end(), 0.0) / n;
                const double r = std::accumulate(ref.begin(), ref.end(), 0.0) / n;
                for (double& x : diff) x -= d;
                for (double& x : ref) x -= r;
            }
            const auto norm = [](const std::vector<double>& x) {
                return std::sqrt(std::inner_product(x.begin(), x.end(), x.begin(), 0.0));
            };
            EXPECT_LE(norm(diff), 1e-6 * norm(ref)) << "column " << q;
        }
    }
#endif
}
