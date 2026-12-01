# LeoMed: x86_64 and CUDA

ETH LeoMed nodes: AMD EPYC Milan with 28 virtual cores per node, and one
NVIDIA RTX 4090 (24 GB) for the CUDA series. Headline CPU series use 28 threads on a
whole node.

The headline results are from 14 November 2026 at revision `7dee3a3a`.
A dash means unmeasured. These gaps are excluded from comparisons and win counts.
For RCHOL and Laplacians.jl, see the
[separate follow-up measurements](performance-leomed-followups.md).

Competitors are capped at 20 times apxchol's fastest setup + solve time on the
same matrix and device, or 30 s if that is longer. A run over the cap is shown
as `cap`, not as a time. Other labels: `fail` (failed), `oom` (out of memory),
`nc` (did not converge) and `n/a` (input not supported).

An asterisk (`*`) marks a time whose setup includes input adaptation by the
benchmark. The benchmark finds connected components, pins one vertex per
component or slices components, so that the solver accepts a singular or
disconnected Laplacian. The `adapt_s` column of the data files gives that part
of setup.

## CPU

![LeoMed CPU: apxchol speedup by solver family and matrix](performance/leomed-cpu-families.svg)

{download}`Full-size CPU chart <performance/leomed-cpu-families.svg>`

![LeoMed CPU: every variant on every matrix](performance/leomed-cpu-variants.svg)

```{include} performance/leomed-cpu-agreement.md
```

```{include} performance/leomed-cpu-times.md
```

## CUDA

![LeoMed CUDA: speedup of apxchol over each family on every matrix](performance/leomed-gpu-families.svg)

![LeoMed CUDA: every variant on every matrix](performance/leomed-gpu-variants.svg)

```{include} performance/leomed-gpu-agreement.md
```

```{include} performance/leomed-gpu-times.md
```

## Follow-up measurements

RCHOL and Laplacians.jl had no timings in the headline CPU table. Separate runs produced 30 qualifying timings out of 54 configurations for each family. The later runs also cover shared-input ParAC and CPU thread scaling. [Timings, outcomes and methods](performance-leomed-followups.md).

```{toctree}
:hidden:

performance-leomed-followups
```

## Provenance

[Every result](performance/leomed-20261114.csv) and
[what all results share](performance/leomed-20261114.json): apxchol revision
`7dee3a3a`, hardware, toolchains, tolerance and the cap rule.
