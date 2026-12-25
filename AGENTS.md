# AGENTS.md

## Scope and evidence

- Deliver the requested scope. Prefer removing redundancy to adding modes, options or knobs. Keep this file current when builds, APIs, defaults or architecture change.
- A user-visible change adds a line to `CHANGELOG.md` under `Unreleased` in the same PR, marked breaking where it is; benchmark-internal and CI-only changes usually need none.
- State a result as fact only with evidence from the current session; label historical results and hypotheses. Audits report the complete denominator, checked/total and exclusions.
- Factor identity requires structure and value digests; equal fill, iterations, residuals or seeds are not identity.
- Check the worktree, branch and dirty state before editing; give concurrent agents explicit file ownership. Keep private notes, runbooks and campaign records out of tracked source.

## Build and validation

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j6
ctest --test-dir build --output-on-failure        # unit tests, CLI checks, examples
./build/tests/unit_tests --gtest_filter='FactorizeTest.PermutationIsValid'
```

Run focused regressions first, then the relevant suite. CUDA and Metal correctness needs a matching build and device; CI only compiles CUDA. Check affected Python (`pytest python/tests`) and Octave (`octave/build.sh`) interfaces. Keep timing separate from builds and other workloads.

## Where things live

- Algorithm defaults and their rationale: `include/apxchol/solver/factor_options.h`. Build options: root `CMakeLists.txt` and `cmake/apxchol_core.cmake`, which the root, Python and benchmark projects share.
- `APXCHOL_INDEX_WIDTH=32|64_EDGES|64` selects vertex/offset widths of 32/32, 32/64 or 64/64 bits; the default is `32`.
- `cmake/apxchol_version.cmake` is the version source for native builds and Python packages. Release tags must be `v` followed by that version.
- `cmake/core` builds just the native library and defaults to portable code (`APXCHOL_NATIVE_ARCH=OFF`); standalone root, local Python and benchmark builds default to native tuning; `cmake/apxchol_core.cmake` declares `APXCHOL_NATIVE_ARCH` once. The arch flag is PRIVATE and nothing about it reaches consumers; a user `-march`/`-mcpu` replaces the flag. Root `add_subdirectory` embedding defaults to portable core only; CLI/tests/examples are opt-in there, while standalone root defaults remain enabled. Source consumers include `cmake/apxchol_core.cmake` and call `apxchol_add_core()` at their top level; installed consumers use `find_package(apxchol CONFIG)`. Both link `apxchol::core`; installed consumers must use the same OpenMP runtime family.
- `.github/scripts/build-sdk.sh` packages the shared native install with portable tuning; `tests/check_sdk_archive.py` extracts it and builds the `tests/cmake_install` save/load consumer. Python wheels do not install the SDK.
- Eigen is used only by `benchmarks/` (competitors and input generators; `benchmarks/eigen.cmake`). The library, bindings, CLI, tests and packages neither use nor ship it.
- `solver` (`src/solve.cpp`) validates options and solve/apply arguments, selects the route, sets the thread budget, guards concurrent calls and splits RHS columns into panels. It dispatches to `detail::cpu_route`, `detail::cuda_route` or `detail::metal_route`, which share the interface in `solver/detail/solver_route.h`. Route methods trust their arguments, while route setup keeps backend-specific input checks; each route owns its factor, triangular solves and PCG. Tests and the benchmark read route state through `detail::solver_access::route`.
- Portable save/load: `solver::save`/`solver::load` (`src/solver_archive.cpp`) and `docs/serialization.md`; the versioned binary format stores the original CSC operator and the installed factor (after dropping, in its FP32 or scaled FP16 storage), which `load()` reinstalls exactly. Typed arrays carry explicit widths, byte order and CRC-32C checksums; loading validates and prepares the backend without memory mapping.
- MATLAB/Octave builds use `octave/CMakeLists.txt` and the shared `apxchol::core` target. Archive methods reuse native save/load.
- Public API scope and compatibility: `docs/api.md`. Precision and storage: `docs/precision.md`. Extension seams: `docs/extending.md`.
- Internal storage: `detail/csc_matrix.h` (borrowed `csc_ref`, owned `csc_matrix` on node_index/edge_index, transpose, unpermute, triplet assembly), `detail/dense.h` (strided `dense_ref` views and vector reductions) and `detail/buffer.h` (64-byte aligned, uninitialized). The public API takes borrowed views (`views.h`: `csc_view`/`csc_view64`, `matrix_view`/`const_matrix_view`, spans), checked and converted once in `detail/csc_input.h`; same-width index arrays are borrowed. Tests hold matrices as `test::sparse_matrix` (int32 CSC) and `std::vector`, with small reference helpers (dense Cholesky, products) in `tests/csc_test_util.h`. The CLI reads Matrix Market through fast_matrix_market's triplet and array handlers and assembles with `csc_from_triplets`; bindings import foreign CSC arrays with `detail/csc_import.h`.
- Operator validation and M-matrix lumping: `operator_class`. Every surface reads input as the operator. One rule in `operator_class` (`detail::is_graph_adjacency`) backs `--convert-input`, `apxchol.as_operator` and `apxchol_as_operator`; the CLI's logging lives in `src/mtx_input.h`.
- Measurement contracts: `benchmarks/README.md`.
- `docs/input-formats.md` includes the programs in `examples/input_formats`. Its C++ programs form a separate CMake project, so their Eigen and CHOLMOD dependencies never reach the library; `ci.yml` builds and runs them, the Octave job runs the `.m` file and `docs.yml` the SciPy one.
- CLI archives: `.github/workflows/cli.yml` uses the `cli` install component, bundles OpenMP/notices, and runs `tests/check_cli_archive.py` after relocation.
- Documentation: `python docs/build.py` reuses the guides, public C++ comments, Python docstrings and CLI help; `docs/performance.py` and matplotlib generate the charts and tables used by the Performance pages from `docs/performance/*.json` and their CSV files. Build instructions are in `CONTRIBUTING.md`; generated HTML goes to `build/docs`.

## Route invariants

- In CPU-only 32/32 builds, a one-shot C++ solve or a single CLI right-hand side can eliminate independent vertices with at most five neighbors from a Laplacian before factorization. Preserve the requested sampler, check compatibility per component and verify the lifted solution against the original equations. Reusable solvers, batches and calls with an initial guess use the full operator.
- Solver controls are typed per-instance options, not environment variables. Validate them before setup; `drop_tolerance` is in `[0, 1]`. Tolerance and iteration budget are per-call solve arguments in every interface (omitted: `default_tol`, `default_max_iter`), never options. Bindings share compiled defaults. Libraries are quiet by default. Reusable solvers expose `setup_seconds` and solve results expose `solve_seconds`; the per-stage `detail::checkpoint` tree is recorded only when attached through `detail::solver_access::make(A, opts, &timings)` (CLI `-v`, tests, benchmark `--profile`). Setup uses one enclosing interval for `setup_seconds` and the setup profile; exclusive stage labels plus `unattributed` must sum to that interval, including input validation and temporary cleanup. Standard OpenMP/CUDA runtime and build controls remain external; research controls live in `factor_options::experimental` (outside the 1.x promise and absent from the CLI and bindings; the one-call entry points choose the trace-cycle sampler by column count through `detail::choose_sampler`, without exposing it); reference-only tuning stays internal to tests.
- Errors have two classes: `std::invalid_argument` for invalid input or options and unsupported requests, `std::runtime_error` (or a standard subclass) for execution failures, including an unavailable device. Python maps them to `ValueError`/`RuntimeError`, MATLAB/Octave to `apxchol:badInput`/`apxchol:error`. `std::logic_error` marks internal bugs only. Messages from `solver`'s own checks start with `apxchol:`.
- `solve_backend` (`automatic`, `cpu`, `gpu`) fixes one complete setup/solve route before setup. Explicit GPU requests fail for unsupported options, input or devices. Once selected, errors never retry on another route. Report the selected route in results and CLI output.
- `solver`'s CPU route, including `apply` inside an external Krylov solver, and public `factorize()` stay on CPU in GPU builds and must not initialize CUDA (`SolveRoutes.ExplicitCpuDoesNotPrewarm`). Disabled or pristine GPU lifetimes must not initialize CUDA either.
- `backend_available()` checks build/device availability, not compatibility with every solver option. CPU and automatic queries never initialize a GPU.
- CUDA and Metal construct new factors on device or upload an explicitly supplied host factor. Operator conversion and PCG remain on device. CUDA can build an optional host plan for sharing repeated matrix entries in 32-column recurrence products (`src/cuda_subtotal_plan.h`, `src/cuda_subtotal.inc`). Its construction and upload belong to first-use Solve time, and its immutable device arrays are shared by solver copies. GPU routes require compressed, sorted, unique, fully paired CSC input. Automatic selection uses CPU otherwise. Both routes report a recomputed FP64 residual against the original operator, with verification inside Solve timing.

## Determinism and numerical invariants

- Run-to-run reproducibility at a fixed thread count is not a hard requirement. A change may give it up for measured speed or memory without losing precision; the PR says so and updates `docs/precision.md`, `docs/serialization.md` where reloads are affected, and `CHANGELOG.md`.
- Public solver preconditioner application rejects non-finite inputs and centers Laplacian input/output on every call; only internal PCG uses periodic centering. All backends derive `converged` from the original-system exit residual and effective tolerance, with verification included in Solve timing.
- Solves stop on verified tolerance, the iteration budget or numerical breakdown. A failed original-residual check after apparent convergence can continue within the remaining budget; breakdown does not restart. Eligible 32-column CUDA SDDM solves without an initial guess can use a flexible recurrence for at most 15 iterations, then continue unfinished columns with ordinary CUDA PCG within the remaining budget. Its cached operator plan is shared, and history/workspace belong to each call and enter device-memory preflight. Residual growth or a temporary plateau is not a stopping condition.
- Canonical neighbors sort by weight, then vertex. Preserve ordered duplicate sums, exact cumulative weights, `upper_bound` sampling and per-elimination random streams.
- OpenMP work uses the actual team size, never the requested one; every logical range must execute under reduced or nested teams. Caller-operator loops split work with `detail::work_balanced_range`; reductions stay thread-ordered.
- Partitioner conflict resolution is deterministic for a given graph, context and team size. Symmetric-input pairing shortcuts must preserve results bit for bit. Prune skipping must retain its full-walk audit for hidden eligible vertices; it need not reproduce the same factor as full pruning.
- Residual importance normalization uses fixed ordered 16,384-item partials, invariant to thread count. `detail::vec` reductions (norms, sums, means) use fixed 8,192-element blocks summed in block order, also invariant to thread count. Same-graph selection and same-factor solves are deterministic for the same execution configuration, including panel width, scaling reference, selected recurrence and multiply path. A CUDA reload can change the scaling reference, and available memory can change plan admission. Independently rebuilt parallel factors need not be identical (see `docs/precision.md`).
- GPU selection guarantees independence and progress, not the CPU's selected set; GPU floating folds may differ from CPU while preserving the sampling law.

## Memory invariants

- Uninitialized output buffers (`big_alloc<T,32,false,false>`, L11 temporaries) must be fully overwritten before first read; writer threads perform first touch.
- Release transients at their last use and preserve factor-buffer lifetime through assembly; `clear()` does not release capacity. Requested and retained GPU scratch enter memory preflight.

## Test map

| Change | Tests |
|---|---|
| Graph, partitioners, elimination, sampling | `FactorizeTest.*`, `FactorizeDeterminism.*`, `AllStrategies/*`, `VecPoolAos.*`, `DirectedCscGraph.*`, `PruneSkip.*`, `IncrementalDegreeGate.*`, `TreeSampler.*`, `CycleSampler.*`, `Custom*` |
| Residual sparsification | `ResidualBlocked*`, `ResidualSparsify*` |
| CPU triangular solves, storage | `SpTRSV*`, `CriticalSchedule.*`, `BigAlloc.*`, `FP16.*`, `LowPrec*`, `FactorStorage.*` |
| Root embedding | `tests/cmake_subdirectory`, with default options and with tests ON / CLI OFF; GPU parents enable CUDA or OBJCXX before adding the root |
| Operators, input, routes, owners | `Operator*`, `MMatrixLumping.*`, `PermutedOperator.*`, `MtxInput*`, `AdjacencyInputRegression.*`, `SolveRoutes.*`, `Solve*`, `Solver.*`, `Checkpoint.*` |
| CUDA | `Gpu*`, `CudaSubtotal*`, `CudaDeviceScope.*`, `gpu_panel_trial_threshold`, `gpu_factor_finalize_leak_check` and `gpu_factor_setup_initcheck` (with compute-sanitizer), `python/tests/test_backend.py` on a device |
| Metal | `Metal*`, `GpuDataflowPlan.*`; also under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` |
| Benchmark harness | `benchmarks/tests` (unittest) and the benchmark project's CTest contracts |

Integration correctness is not performance acceptance: compare original-system quality, setup, solve, one-RHS total, reuse and memory against a frozen baseline, following `benchmarks/README.md`.

## Writing for people

Before you change documentation, `--help`, error messages or docstrings, read `docs/writing/guides/PRINCIPLES.md` and
the house profile below. In a fresh clone, first run `git submodule update --init -- docs/writing`.

- A PR, an issue, a review or a commit message: read the relevant section of `docs/writing/guides/ENGINEERING.md`.
- A new option, mode or public parameter: read `docs/writing/guides/STEWARDSHIP.md`.
- Text that teaches how the method works: read `docs/writing/guides/TEACHING.md`.
- Code written with an LLM agent, before you submit or review it: run the checklists in `docs/writing/guides/LLM_CODE.md`.

`docs/writing/` is a submodule of [ratschlab/writing-rules](https://github.com/ratschlab/writing-rules), pinned to one
revision. The text check installs its linter from the same checkout. Move the pin in a reviewed change of its own.

The guides and the house profile apply to everything a person reads in this repository:

- `README.md`, `python/README.md`, `octave/README.md` and the guides in `docs/`.
- The CLI's `--help` and the Python docstrings.
- The messages of exceptions that reach a user.
- `CHANGELOG.md` and `SECURITY.md`.
- PR descriptions, review comments and commit messages.

They don't apply to code comments or debug logs.

## House profile

apxchol follows the shared writing guides with these differences. P refers to `docs/writing/guides/PRINCIPLES.md`.
"Check R1" and so on are the text checks below.

- Check R1, on: no semicolons in prose. Split the sentence or use a list. Reason: a project choice, which P10 leaves to
  each project.
- P4, stricter: factor defaults and limits come from `include/apxchol/solver/factor_options.h`. Solve defaults
  (`default_tol`, `default_max_iter`) come from `include/apxchol/solver/solve.h`. A change to a value updates every
  copy (CLI help, docstrings, READMEs, `docs/usage.md`) in the same commit. Reason: option text is copied by hand into
  up to 6 places.
- Check R4, on: when another flag, value or the CPU backend fixes an error, the message names it. Reason: most option
  and backend errors have such a fix.
- Check R7, narrowed: no "soon", "shortly", "a while" or "eventually", and digits for numbers with units. "May" and
  "might" stay allowed. Reason: P4 keeps real uncertainty, and a word list can't tell it from hedging.
- Check R8, on: the terms live in `styles/Apxchol/R8.yml`. A new term goes into it in the same commit. Reason: one
  term per thing across all interfaces.
- ENGINEERING "Commit titles and bodies", stricter: the subject has 72 characters or fewer. A performance change gives
  before and after numbers with the machine and command. Reason: performance evidence must stay in the history.
- ENGINEERING "Pull request descriptions", added: name the `CHANGELOG.md` line. A performance change gives numbers with
  the command, matrix and machine. Reason: CONTRIBUTING.md asks for a CHANGELOG line with every user-visible change.
- ENGINEERING "Reviews and review replies", added: apxchol adopts that section's Must, Should and Nit scale. One
  finding per comment, with one word from the scale. Automated reviewers such as cubic keep their own P0–P3 priority
  and add no Must, Should or Nit. Read P0 and P1 as Must, P2 as Should and P3 as Nit. Reason: two labels on one
  finding can disagree, and cubic reads this file.

The text check runs the shared writing-rules linter. It needs Vale 3.26.0 on `PATH` and the linter from
`docs/writing`:

```sh
python3 -m venv .venv
.venv/bin/pip install ./docs/writing
mkdir -p .writing && .venv/bin/writing-rules export-package .writing/WritingRules.zip && vale sync --no-global
.venv/bin/writing-rules check
```

`writing-rules.json` lists the files in scope, and `writing-rules-baseline.json` holds their known hits. The check
fails only when a file gains one of these hits:

- R1: a semicolon in prose.
- R4: "sorry", "oops", "whoops", "something went wrong", "an error occurred" or "unknown error".
- R7: "soon", "shortly", "a while", "eventually", or a number in words before a unit.
- R8: a banned term from `styles/Apxchol/R8.yml`.

`.vale.ini` turns these on. `styles/Apxchol/R7.yml` replaces the shared R7, which also flags "may" and "might". The
check also lists R2 (sentences over 30 words) and R6 (passive voice) as suggestions, and they never fail. The rest of
the house profile is for the reviewer. Text outside the scope, such as commit messages and PR descriptions, is not
linted.

The check counts every match, so a paragraph with 2 semicolons has 2 R1 hits. A file with fewer hits than its
baseline passes and the output lists it under `reductions`. Lower the baseline with `writing-rules check
--update-baseline`, which refuses increases. A deliberate exception takes a comment on that line or the line before:
`text-rules-allow: <rule> <term> <reason>`, such as `text-rules-allow: R8 kmer the flag name`. The reason is
required, and the exception covers only that term.

