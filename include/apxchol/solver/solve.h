#pragma once
#include "apxchol/solver/factorization.h"
#include "apxchol/views.h"
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace apxchol {
namespace detail {
struct checkpoint;
struct solver_access;
template<class T> struct csc_ref;
}

/// Relative residual tolerance of a solve that does not pass one.
inline constexpr double default_tol      = 1e-8;
/// Iteration budget of a solve that does not pass one.
inline constexpr int    default_max_iter = 200;

enum class solve_backend { automatic, cpu, gpu };

/// CPU/automatic are always available without querying a device. GPU requires
/// a usable device and compatible compiled kernels; options may still be unsupported.
bool backend_available(solve_backend backend) noexcept;

/// Setup options. The tolerance and iteration budget are solve arguments.
struct solve_options {
    /// Factor construction and triangular-solve storage controls.
    factor_options factor_opts{};
    /// Select a complete setup/solve route; execution errors never change it.
    solve_backend backend = solve_backend::automatic;
    /// CPU thread ceiling for setup and every solve/apply. Positive values
    /// override the calling OpenMP task's setting; 0 inherits it.
    /// Small workloads may use fewer threads.
    int num_threads = 0;
};

namespace detail {
/// tol must be finite and positive; max_iter nonnegative.
void validate_solve_parameters(double tol, int max_iter);
void validate_solve_options(const solve_options& opts);
}

struct solve_result {
    /// The solution, or empty when the solve wrote into caller storage.
    std::vector<double> x;
    std::int64_t iterations = 0;
    /// Relative residual checked against the original operator and RHS.
    double residual      = 0.0;
    /// Whether the checked residual is below the requested tolerance.
    bool converged = false;
    /// Wall-clock seconds spent in the solve call. Zero in batch columns,
    /// which share the batch total.
    double solve_seconds = 0.0;
    solve_backend backend = solve_backend::cpu;
};

struct batch_solve_result {
    // Solutions are written to caller storage; each column's x remains empty.
    std::vector<solve_result> columns;
    /// Wall-clock seconds spent solving all columns.
    double solve_seconds = 0.0;
};

/// Reusable solver owning one CPU or GPU backend, selected once at setup.
/// solve_backend::cpu keeps setup and solves on CPU, also in GPU builds.
/// Copies the operator during construction; the caller's arrays need not
/// outlive the constructor. solve() and apply() use this object's workspace, so
/// they are non-const. Concurrent non-const calls on one object are not allowed:
/// use a copy per thread, or batch the right-hand sides
/// (see "Thread safety" in docs/usage.md). An overlapping call throws.
/// Copies share the factor and operator, on a GPU in device memory.
/// Every solve verifies the returned residual against the original operator/RHS.
/// Supplied factors use CPU in automatic mode; an explicit GPU request uploads them.
/// Invalid input or options and unsupported requests throw std::invalid_argument;
/// execution failures throw std::runtime_error or a type derived from it.
class solver {
    friend struct detail::solver_access;
public:
    explicit solver(csc_view A, const solve_options& opts = {});
    explicit solver(csc_view64 A, const solve_options& opts = {});
    /// Adopt F without rebuilding it. positive_offdiag_tolerance still bounds
    /// operator validation, and backend and num_threads apply. Factor storage and
    /// dropping apply to a construction factor from factorize(); an installed
    /// factor from factor() is adopted exactly (factorization.h).
    solver(csc_view A, factorization F, const solve_options& opts = {});
    solver(csc_view64 A, factorization F, const solve_options& opts = {});
    ~solver();
    solver(solver&&) noexcept;
    solver& operator=(solver&&) noexcept;
    solver(const solver& other);
    solver& operator=(const solver& other);

    /// Solve Ax=b to relative residual tol within max_iter iterations.
    /// Omitted values use default_tol and default_max_iter. An explicit tol
    /// must be finite and positive, an explicit max_iter nonnegative (zero
    /// only checks the initial guess). x0 supplies an optional initial guess;
    /// an empty x0 starts from zero. Inspect converged in the result even when
    /// the iteration budget is exhausted.
    solve_result solve(std::span<const double> b, std::optional<double> tol = std::nullopt,
                       std::optional<int> max_iter = std::nullopt,
                       std::span<const double> x0 = {});
    /// Write into caller storage; the returned result leaves x empty.
    solve_result solve(std::span<const double> b, std::span<double> x,
                       std::optional<double> tol = std::nullopt,
                       std::optional<int> max_iter = std::nullopt,
                       std::span<const double> x0 = {});
    /// Independent RHS columns, with bounded panel workspace. The output range
    /// must be disjoint from the RHS and initial-guess ranges, including any
    /// padding between columns. tol/max_iter apply to each column.
    /// X0.data == nullptr starts every column from zero.
    batch_solve_result solve(const_matrix_view B, matrix_view X,
                             std::optional<double> tol = std::nullopt,
                             std::optional<int> max_iter = std::nullopt,
                             const_matrix_view X0 = {});
    /// Apply the preconditioner to finite vector or matrix input.
    std::vector<double> apply(std::span<const double> r);
    /// Input and output ranges must be disjoint, including padding between columns.
    void apply(const_matrix_view R, matrix_view Z);

    /// The installed preconditioner, the factor the solves actually use
    /// (factorization.h): after dropping and storage rounding, in the
    /// solver's storage. Built on demand from the triangular-solve arrays; a
    /// GPU solver downloads them.
    factorization factor() const;
    /// Operator dimension.
    std::int64_t rows() const;
    /// Stored entries in the original operator, after input canonicalization
    /// and before preconditioner lumping or dropping.
    std::int64_t operator_nnz() const;
    /// Selected route: cpu or gpu, never automatic.
    solve_backend backend() const;
    /// Installed triangular-solve storage: fp16 or fp32, never automatic.
    factor_storage_type factor_storage() const;
    /// Wall-clock seconds spent constructing this solver, or in load()
    /// including reading the file. Copies keep the original's value.
    double setup_seconds() const;

    /// Save the original operator and the installed factor (factor()) in a
    /// portable binary file (docs/serialization.md). Writes path.tmp first and
    /// renames it onto path, so an existing file is replaced atomically.
    void save(const std::filesystem::path& path) const;
    /// Restore a saved solver without factorizing again. Storage and dropping
    /// come from the file; backend, threads and positive_offdiag_tolerance apply as with
    /// solver(A, F, opts). Automatic adoption uses CPU.
    static solver load(const std::filesystem::path& path, const solve_options& opts = {});

private:
    solver(const detail::csc_ref<double>& A, factorization* F,
           const solve_options& opts, detail::checkpoint* timings);
    struct impl;
    std::unique_ptr<impl> impl_;
};

/// Solve Ax = b once with tol, max_iter and the initial guess x0 as in solver::solve.
/// Without x0, CPU-only builds with 32-bit indices can eliminate vertices
/// with at most five neighbors from a Laplacian before factorizing the smaller system.
/// This needs edge weights in [2^-32, 2^32], diagonal entries exactly equal to
/// their edge weights summed in row order, enough such vertices and no expected
/// growth. Other inputs use the full matrix.
/// Recovery can satisfy the tolerance without any PCG iterations. The solver
/// checks the returned solution against the original A and b.
/// Automatic selects GPU when the compiled backend is available and compatible,
/// otherwise CPU. Explicit GPU selects device-owned CUDA or Metal setup and solve,
/// according to the build.
/// Unsupported inputs and execution failures are errors, never a CPU retry.
solve_result solve(csc_view A, std::span<const double> b,
                   std::optional<double> tol = std::nullopt,
                   std::optional<int> max_iter = std::nullopt,
                   std::span<const double> x0 = {},
                   const solve_options& opts = {});
solve_result solve(csc_view64 A, std::span<const double> b,
                   std::optional<double> tol = std::nullopt,
                   std::optional<int> max_iter = std::nullopt,
                   std::span<const double> x0 = {},
                   const solve_options& opts = {});

} // namespace apxchol
