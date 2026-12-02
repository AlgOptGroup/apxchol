# Euler: x86_64 and CUDA

ETH Euler `eu-g6` node: 2 × AMD EPYC 9554 (64 cores each) and 8 × NVIDIA
RTX 4090 (24 GB). CPU series use 64 threads on one socket. CMG is serial.
The campaign planned 810 results (27 matrices × 30 solver configurations).
563 met the 1e-8 residual tolerance within the time cap. Of the other results,
149 were unsupported, 57 exceeded the cap, 24 failed, 11 ran out of memory
and 6 did not converge.

Competitors are capped at 20 times apxchol's fastest setup + solve time on the
same matrix and device, and at least 30 s. A run over the cap is shown as
`cap`, not as a time. Other labels: `fail` (failed), `oom` (out of memory),
`nc` (did not converge) and `n/a` (input not supported).

An asterisk (`*`) marks a time whose setup includes input adaptation by the
benchmark. The benchmark finds connected components, pins one vertex per
component or slices components, so that the solver accepts a singular or
disconnected Laplacian. The `adapt_s` column of the data files gives that part of setup.
The historical headline and scaling results have empty `adapt_s` values
(not measured). The November follow-ups below report measured adaptation and
mark it with an asterisk.

The [Performance page](performance.md) groups solvers into families and
compares apxchol with each family's fastest variant. This page shows every
variant, how closely the variants of a family agree, and setup and solve
separately.

```{note}
ParAC runs in two ways. "Own RHS" uses ParAC's own zero-sum right-hand side.
"Shared RHS" uses the campaign's common right-hand side. Most
`n/a` cells are ParAC: its Physics mode grounds a singular Laplacian by
dropping a row, and its Graph mode cannot solve a disconnected graph with a
single zero-sum right-hand side. CMG runs as the canonical MATLAB code and as
a serial native port of it. BoomerAMG "cut" forces very high-degree rows to
fine points (`CoarsenCutFactor` 10).

AMGX 2.5.0 runs its shipped `PCG_CLASSICAL_V_JACOBI` configuration on every
matrix. It runs out of the RTX 4090's 24 GB during setup on iter0010 and on
the four largest social graphs; every other shipped AMGX configuration fails
the same way on iter0010.

BoomerAMG on thermal2 solves the whole operator. The harness used to solve
each connected component of this disconnected SDDM matrix separately, which
built 959 BoomerAMG hierarchies per setup. On coAuthorsDBLP, the default
BoomerAMG GPU setup time is a slow outlier: a recheck measured 0.16 s, the
same as the "cut" variant, instead of 0.32 s.
```

## CPU

Each cell is a variant's setup + solve time divided by that of apxchol's
default configuration (GKS) on the same matrix.

![Euler CPU: every variant on every matrix](performance/euler-cpu-variants.svg)

How far apart the variants of each family are, on the matrices where both
finished: the median and largest ratio of their setup + solve times.

```{include} performance/euler-cpu-agreement.md
```

Setup and solve in seconds, for apxchol and each family's fastest variant on
that matrix:

```{include} performance/euler-cpu-times.md
```

## CUDA

The GPU apxchol series use the default degree quantile 0.5, plus 0.8 and 0.2
for comparison with Daint.

![Euler CUDA: every variant on every matrix](performance/euler-gpu-variants.svg)

```{include} performance/euler-gpu-agreement.md
```

```{include} performance/euler-gpu-times.md
```

## Thread scaling

Setup + solve time from 1 to 128 threads on three matrices. 128 threads use
both sockets. Competitors are capped at 20 times apxchol's time at the same
thread count, and a cross marks a run over the cap.

![Euler: setup + solve time against thread count](performance/euler-scaling.svg)

## Skitter CPU thread scaling

The table combines all 40 Skitter configurations on the EPYC 7742. Numbers are
setup plus one solve in seconds. ParAC reached the time limit during preparation
at each thread count (`t/o`). The later allocations supplied the one- and
two-thread measurements and the four-thread BoomerAMG measurement.
The runs used separate builds and allocations. The 1-, 2- and 4-thread
ParAC attempts ran on another node.

```{include} performance/euler-skitter-cpu-times.md
```

[Run details and data](performance-euler-followups.md) identify each build and
also cover grid and interior-point scaling on other Euler nodes.

```{toctree}
:hidden:

performance-euler-followups
```

## Provenance

[Every result](performance/euler-20261031.csv), the
[thread-scaling series](performance/euler-20261031-scaling.csv) and
[what all results share](performance/euler-20261031.json): apxchol revision
`1c4abb35`, hardware, toolchains, tolerance and the cap rule. The header identifies the full research extract by path and
checksum. That extract contains the individual repeats, checksums and reasons
for missing results. The runs recorded device-wide GPU memory use only.
