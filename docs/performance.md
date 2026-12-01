# Performance

The headline charts below use the 31 October 2026 Euler campaign, measured
before 1.0.0 at apxchol revision `1c4abb35`. They do not measure later solver
changes. Other platforms record their own dates and revisions.

The charts compare setup plus one solve on 27 matrices. Each ratio uses two
qualifying times on the same matrix and right-hand side. ParAC variants with
a different input or stopping rule appear in the platform records. A dash
means unmeasured. A label starting with `ref` describes the apxchol run.

```{toctree}
:hidden:

Euler (x86_64 + CUDA) <performance-euler>
LeoMed (x86_64 + CUDA) <performance-leomed>
Daint (ARM64 + CUDA) <performance-daint>
Apple M1 Max (CPU + Metal) <performance-mac>
```

| Platform | Hardware | Routes |
|---|---|---|
| [Euler](performance-euler.md) | 2 × AMD EPYC 9554, 8 × RTX 4090 | CPU, CUDA |
| [LeoMed](performance-leomed.md) | AMD EPYC Milan (28 virtual cores), RTX 4090 | CPU, CUDA |
| [Daint](performance-daint.md) | NVIDIA GH200 (72-core Grace, Hopper) | ARM CPU, CUDA |
| [Apple M1 Max](performance-mac.md) | M1 Max, 32 GB unified memory | ARM CPU, Metal |

## Speedup over each solver family

![Speedup of apxchol over each solver family on Euler](performance/euler-families.svg)

On the RTX 4090 the median competitor time divided by apxchol time was
1.66× for AMGCL (26 pairs), 1.26× for BoomerAMG (23) and 1.20× for AMGX (22).

Each dot is a matrix. The larger dot marks the median and the band covers
the middle half of the measured ratios. Counts show how many of the 27 matrices
had a qualifying pair. Each family uses its fastest eligible variant.

## Where apxchol wins

![apxchol against the fastest other solver on each matrix, by kind of matrix](performance/euler-best-other.svg)

apxchol finished faster than the fastest qualifying competitor on 16 of 27
CPU matrices and 15 of 26 CUDA matrices. On the remaining CUDA matrix,
com-LiveJournal, only apxchol met the accuracy and time criteria.

## Every matrix

Each cell is the speedup of apxchol over the family's fastest variant on that
matrix. `protocol` means the available variants used a different right-hand side or stopping rule. `cap` means the solver exceeded its time cap. The cap is the larger of
30 s and 20 times the fastest completed apxchol setup + solve meeting the
1e-8 tolerance on that matrix and device. Displayed speedups use apxchol's default configuration, so a capped
run does not establish a fixed speed ratio. `fail`, `oom` and `nc` mean it failed,
ran out of memory or did not converge, and `n/a` means it does not accept that input. The
[Euler page](performance-euler.md) breaks each family into its variants.

### CPU

![CPU speedup by solver family and matrix](performance/euler-cpu-families.svg)

{download}`Full-size CPU chart <performance/euler-cpu-families.svg>`

### CUDA

![CUDA speedup by solver family and matrix](performance/euler-gpu-families.svg)

{download}`Full-size CUDA chart <performance/euler-gpu-families.svg>`

An asterisk (`*`) marks a solver whose setup includes input adaptation by the
benchmark (connected components, a pinned vertex per component, or component
slices), which it needs to accept a singular or disconnected Laplacian. The
2026-10-31 campaign shown here predates that measurement, so it has none.

## How results are measured

The family charts use shared inputs. A result counts only if
the residual of the original system meets the tolerance of 1e-8. Setup and
solve are timed separately, and the charts use their sum. A solver that fails,
runs out of memory or exceeds its time cap is shown with that status, not
dropped. The [measurement contract](../benchmarks/README.md#measurement-contract)
gives the details. To run the comparison on your own hardware, use the
[benchmark harness](../benchmarks/README.md).

For batched and repeated solves, see the
[batching case study](batching.md#larger-graph-youtube).
