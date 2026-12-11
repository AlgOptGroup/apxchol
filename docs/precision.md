# Precision and factor storage

Choose factor storage with `factor_options::factor_storage` in C++ or
`factor_storage` in Python. The default is FP32 on CPU and Metal and scaled
FP16 on CUDA. Python accepts `"auto"`, `"float16"`, `"float32"` and NumPy dtypes.

| Stage | Precision |
|---|---|
| Mutable residual graph | FP32 edge weights. CPU and CUDA aggregate in FP64, Metal in double-float. |
| Assembled factor | FP32 before dropping and storage rounding |
| CPU triangular solve | FP32 or scaled FP16 off-diagonals, with FP64 row sums. Batch sweeps store their results in FP32. |
| CUDA triangular solve | Scaled FP16 or FP32 off-diagonals, with FP32 arithmetic |
| Metal triangular solve | FP32 or scaled FP16 off-diagonals, with FP32 arithmetic |
| FP16 scales and diagonals | FP32 on all three backends |
| CPU and CUDA iteration | FP64 vectors and reductions. CUDA retains the preconditioned residual in FP32. |
| Metal iteration | FP32 and double-float arithmetic, with an FP64 residual check on the host |

CUDA applies the last dense block through an inverse computed in FP64 and
stored in FP32. For an ill-conditioned block, applying the stored inverse can be less accurate than triangular substitution. The
inverse and its transpose occupy up to 34 MB for 2,048 columns.

Archives retain the installed factor after dropping and rounding. Python
exports those rounded values in a float64 array.

CPU FP16 is available on x86 CPUs with AVX/F16C and on Apple ARM64, including
portable wheels. Unsupported explicit requests fail at setup. The CPU path
selects available conversion and SIMD instructions at runtime.

The GPU operator may use FP32 storage when the original values are exactly
representable; this is separate from narrowing a preconditioner.
CUDA rescales extreme RHS and initial-guess vectors by a common power of two and
restores the solution scale on return. Intermediate triangular-solve values
must still fit FP32.

Built-in solves verify the final relative residual in FP64: CUDA checks on
the device, Metal on the host. Verification uses the original symmetric
operator (canonical lower-triangle coefficients) and unmodified RHS, before
any preconditioner lumping.

If a recursive tolerance stop fails this check, the solver can continue from
the current solution within the remaining iteration budget. Numerical breakdown
does not restart. Check the returned `converged` flag. CUDA retains one extra
FP64 RHS vector per allocated panel column for verification.

CUDA's arithmetic depends on the panel width, selected recurrence and matrix
multiply. Solving a right-hand side alone or in a panel checks the same
tolerance, but solution bits and iteration counts can differ.

For eligible 32-column panels, CUDA reuses sums of repeated exact −1 off-diagonal
entries across matrix rows. Other coefficients are multiplied individually.
It prepares an additional plan on first use and shares it
across solver copies. Building the plan costs host work and device memory.
Its selection depends on the operator and available device memory, so reloading
a solver can change the addition order even at the same panel width. The final
residual check always uses the original operator.

CUDA can also start eligible 32-column SDDM solves without an initial guess
with a flexible recurrence. It alternates the stored factor with diagonal
and paired 2-by-2 blocks derived from the operator, retaining iteration
history in FP32. This path requires at most 1,048,576 rows, a majority of
exact −1 off-diagonal entries, at most one stronger negative neighbor per
row, safe reciprocal pairs and the existing 32-lane matrix layout. First
use may scan the operator even when it rejects the input. Solver copies
share the resulting plan, while each call allocates its own workspace.

For 707,883 rows, that workspace occupies about 2.7 GiB and the cached plan
adds about 19 MiB, alongside the other solver storage. Admission requires
enough free device memory to leave a 4 GiB margin. Unsupported operators
or an optional allocation failure retain ordinary CUDA PCG.
The workspace check runs on each call. A later call can use the recurrence
after memory becomes available, including on another solver copy. Only
structural operator rejection is cached permanently.
The recurrence uses at most 15 iterations within the requested budget.
If it reaches that limit and the original residual is still above tolerance,
the solver continues each unfinished column with ordinary CUDA PCG within
the remaining budget. Numerical breakdown does not restart.

CPU panels add each row's terms in stored order at every width. The compiler
may contract the multiply-adds of 2- and 4-column panels differently from
those of single right-hand sides and 8-column panels, so the same right-hand
side can differ in the last digits between panel widths.

CPU batched solves (panels of 2, 4 or 8 columns) store the result of each
triangular sweep in FP32. A row gathers FP32 values, widens them, accumulates
its sum in FP64 and rounds only the value it stores. The backward sweep applies
the FP16 input scale in FP64 before that rounding, as CUDA does. An 8-column
row is then 32 bytes instead of 64, and the sweeps are bound by the bytes they
move. Single right-hand sides, `apply()` and the Eigen preconditioner keep
FP64 sweeps. A panel column and the single solve of the same right-hand side
therefore apply preconditioners that differ by FP32 rounding, and their
iteration counts can differ by 1.

A CPU batched solve with at least as many 8-column panels as threads solves
each panel on a single thread. A panel's reductions then add in single-thread
order, so its columns can differ in the last digits from the same panel solved
in a smaller call on all threads. Repeating the same call gives the same bits.

CPU panels and CUDA scale every right-hand-side column relative to the
preconditioner. With diagonal scale `d` the FP32 sweeps turn a residual `r`
into about `r / sqrt(d)` and then `r / d`. The reference magnitude is the power
of two at `sqrt(d)`, where `d` is the geometric mean of the smallest and
largest `L_jj^2` of the factor. It is read once at setup from the host factor.
A factor that CUDA builds on the device stays there, and the positive diagonal
entries of the operator it was built from stand in for it. A residual near the
reference keeps all three values the same distance from the FP32 limits.

Each column is multiplied by the power of two that brings its largest
right-hand-side or initial-guess entry into [reference, 2 reference), whatever
its size. A zero right-hand side is not scaled, because its solution is
zero whatever the initial guess. The iteration runs on the scaled residual, and the solution is
returned in the caller's units. Powers of two change no significand, so
tolerances, reported residuals, `converged` and iteration counts are those of
the unscaled system, and a result differs from an unscaled run only where an
FP32 intermediate would have overflowed or lost bits to underflow. Operators
and right-hand sides of very different magnitudes therefore converge as they
do in FP64, and so do small right-hand sides on a factor whose diagonal spans
60 decades. CPU single right-hand-side solves keep FP64 sweeps and are not
scaled this way.

Metal follows a different rule. It scales a column so that the largest entry
of its initial residual is in [1, 2), runs the sweeps on that, and multiplies
their result by the reference magnitude of the operator's diagonal. Its sweeps
therefore see an input near 1 for every operator, and it accepts operator
values within 2^-100 to 2^100.

One reference serves the whole factor. The widest factor tested has squared
diagonal entries spanning 60 decades, about 2^200. A wider one can push the
sweeps of some rows out of the FP32 range on every backend.

## Scaled FP16 contract

`drop_tolerance` ranges from 0 to 1. Zero disables threshold dropping.
Each column uses its largest absolute off-diagonal value as its scale, or
one if all off-diagonals are zero. FP16 storage also uses one if the reciprocal
scale or the diagonal divided by the scale is nonfinite in FP32. Dropping
and rounding use the resulting scale. When entries
remain, compensation redistributes the dropped mass before rounding.

Each retained off-diagonal is divided by its column scale and converted to
FP16. Conversion normally rounds to nearest with ties to even. FP16
subnormals become signed zero. The FP32 diagonal absorbs the rounding
residual. Invalid final diagonals or scales are rejected.

Let `S` be the diagonal matrix of column scales. CPU and CUDA use the
scaled factor `L S^-1`. Their forward sweep returns `S y` and the backward sweep divides
each input by its squared column scale. CPU
arithmetic widens to FP64, GPU triangular-solve arithmetic to FP32. A stored
FP16 factor is not an FP16 outer solve. CPU and GPU-host preparation share the
narrowing/flush rules in `lowprec.h`; CUDA and Metal finalize device-owned factors on the device.
Metal reconstructs FP32 coefficients before multiplication; each column stores an FP32 scale and compensated diagonal.

## Apple Metal PCG

Metal's device setup orders the entries of each forward-solve row by thread
timing. A Metal solver reloaded from a [saved archive](serialization.md) is
therefore as precise and as fast as the original and takes the same number of
iterations, but agrees with it to FP32 rounding rather than bit for bit: about
3e-7 relative for preconditioner applications and 5e-10 for solutions on the
large matrices measured. CPU reloads are bit-identical at the same thread count.
CUDA reloads can change solution bits and iteration counts even at the same
panel width. Reloading a device-built factor can change the RHS scaling
reference from the operator's diagonal to the stored factor's diagonal.
Available device memory can also change the selected recurrence or matrix
multiply path.
The original-system residual check still determines convergence.

Metal factorizes [supported inputs](usage.md#native-gpu-input-and-options) on the device and prepares FP32 or scaled FP16 solve storage with compensated dropping. [The solver](usage.md#reuse-batches-and-initial-guesses) accepts vector or matrix right-hand sides, reusing its factor and workspace.

Double-float represents a value as the sum of two FP32 numbers, giving about
48 significant bits but not IEEE FP64 precision or range. Metal uses it for
x, r, A p and fixed-tree reductions. The operator uses FP32 when all values
are exactly representable there, and double-float otherwise. Directions p,
preconditioned residuals z, alpha and beta are FP32. Setup accumulates degrees and diagonal excess in double-float; graph weights and constructed factor values are FP32.

Each RHS (or initial residual b - A x0) is scaled by an exact power of two,
targeting a largest magnitude in [1, 2) within FP64's exponent range. The host
computes `(tol ||b|| s)^2` in FP64; the device stops when its recursive squared
residual is strictly below that threshold. Breakdown is not convergence.
The FP64 exit check described above also covers early exits and breakdown.

Laplacian iterations use grounded coordinates. Host FP64 centering applies to
the initial residual and returned solution, and to both sides of `apply`.
Repeatability covers the same factor and execution configuration, not different
host thread counts, devices, OS/compiler versions or independent factorizations.

Runtime compilation uses safe math and disables contraction where supported;
`backend_available(solve_backend::gpu)` checks rounding, intermediate precision
and FMA on the Metal device.
Metal rejects inputs outside these ranges:

- Nonzero operator values and unscaled factor diagonals: magnitude in [2^-100, 2^100].
- Factor off-diagonals: finite values.
- Factor/operator offsets: signed 32-bit integers; the operator must have fewer than 2^30 stored entries.

## Accuracy and configuration choice

FP16 applies to the installed triangular-solve arrays, which `solver::factor()`
exports, not to the mutable graph or the assembled construction factor. Graph weights always use FP32; scaled FP16 graph
storage is not supported.

Low-precision preconditioning can retain final solution accuracy while changing
iteration count. Select precision using original-system residuals, total solve
cost and memory on the intended inputs; smaller storage alone is not a speed
guarantee. Bitwise factor repeatability is a separate property from convergence.

A fixed factor seed determines the per-vertex random streams, but does not
promise byte-identical independently rebuilt parallel factors. Thread arrival
order can change floating-point sums, which can change sampled edges as well as
factor values. FP32 rounding may hide some differences that FP64 retains; neither
precision makes floating-point addition independent of order. FP16 factor storage
is applied later and does not make factor construction deterministic.

Selection is deterministic for the same graph, candidates, selector state and
actual thread team. Reusing one factor avoids the variability of rebuilding
it; moving a host factor to a GPU does not change how it was constructed.

Solves that reuse the same prepared factor are reproducible with the same
execution configuration, including backend, thread count, hardware and build.
Reloading a Metal factor can change rounding, as described in the
[archive guide](serialization.md). Bit-for-bit reproducibility is not guaranteed across
releases: a release may change results, within the documented precision, when
that makes setup or solves measurably faster or smaller. The changelog lists
such changes.

The [benchmark protocol](../benchmarks/README.md) describes how to compare
supported configurations without changing timing boundaries.
