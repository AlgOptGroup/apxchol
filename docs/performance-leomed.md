# LeoMed: x86_64 and CUDA

ETH LeoMed nodes: AMD EPYC Milan with 28 virtual cores per node, and one
NVIDIA RTX 4090 (24 GB) for the CUDA series. Headline CPU series use 28 threads on a
whole node.

The CPU table combines results from 14–18 November 2026 at revision
`7dee3a3a`. It shows setup and solve times for the fastest qualifying
variant of each family on each matrix. When none qualified, it shows the outcome.
The CUDA table and the comparison charts use the 14 November campaign.

Competitors are capped at 20 times apxchol's fastest setup + solve time on the
same matrix and device, or 30 s if that is longer. A run over the cap is shown
as `cap`, not as a time. Other labels: `fail` (failed), `oom` (out of memory),
`nc` (did not converge), `t/o` (timeout) and `n/a` (input not supported).

A dash denotes an unmeasured cell and contributes no win or ratio.

An asterisk (`*`) marks a time whose setup includes input adaptation by the
benchmark. The benchmark finds connected components, pins one vertex per
component or slices components, so that the solver accepts a singular or
disconnected Laplacian. The `adapt_s` column of the data files gives that part
of setup.

## CPU

RCHOL and ParAC were measured on 17 November, and Laplacians.jl on
18 November. The other columns were measured on 14 November. The later
runs used a 28-vCPU node. Their caps use the apxchol reference from job
10017196 on that node. RCHOL needed a different compiler and physical
core placement was unverified. [Per-variant results and methods](performance-leomed-followups.md)
give the toolchains, input preparation and repetition counts.

```{include} performance/leomed-cpu-times.md
```

### Within-campaign comparisons

![LeoMed CPU: apxchol speedup by solver family and matrix](performance/leomed-cpu-families.svg)

{download}`Full-size CPU chart <performance/leomed-cpu-families.svg>`

![LeoMed CPU: every variant on every matrix](performance/leomed-cpu-variants.svg)

```{include} performance/leomed-cpu-agreement.md
```

## CUDA

![LeoMed CUDA: speedup of apxchol over each family on every matrix](performance/leomed-gpu-families.svg)

![LeoMed CUDA: every variant on every matrix](performance/leomed-gpu-variants.svg)

```{include} performance/leomed-gpu-agreement.md
```

```{include} performance/leomed-gpu-times.md
```

## Follow-up measurements

The RCHOL and Laplacians.jl columns each draw on 30 qualifying timings across 54 configurations. The later runs also cover shared-input ParAC and CPU thread scaling. [Timings, outcomes and methods](performance-leomed-followups.md).

```{toctree}
:hidden:

performance-leomed-followups
```

## Provenance

[Every result](performance/leomed-20261114.csv) and
[what all results share](performance/leomed-20261114.json): apxchol revision
`7dee3a3a`, hardware, toolchains, tolerance and the cap rule.
