# LeoMed follow-up measurements

## November RCHOL follow-up

Serial RCHOL failed on every matrix with the headline compiler, LLVM 20.1.8. This separate run on compute-biomed-20 used source `7dee3a3a`, clang 22.1.8 and native tuning. The host exposes a virtualized EPYC-Milan topology with 28 vCPUs. Physical-core and NUMA placement are not established. pRCHOL reports 16 effective workers in its 21 outcomes with repeat measurements.

All 54 outcomes are retained: 30 completed measurements, 21 over-cap results and three failures. Completed measurements meet the original-system tolerance of 1e-8 in all three retained runs. These are descriptive costs from one allocation and do not enter the historical headline rankings.

The frozen cap rule counts the warmup as well as retained runs. The table flags warmup-only cap exceedances and processes stopped before complete repeat measurements. The pRCHOL YouTube result also misses tolerance after 500 iterations, even though its raw status is over cap. It is not an accurate solution. The failure notes report the observed errors without assigning an unverified native cause.

```{include} performance/leomed-20261117-rchol-10019793-table.md
```

[RCHOL outcomes](performance/leomed-20261117-rchol-10019793.csv) and [RCHOL provenance](performance/leomed-20261117-rchol-10019793.json)

## November CPU follow-ups

Five allocations on compute-biomed-20 covered 234 planned results. The two ParAC builds produced 31 eligible timings on the shared RHS. Another 15 completed above the cap, 58 used unsupported routes and four timed out. The C++ scaling runs produced 72 timings. Julia qualification stopped before any of its 54 measurements. The following tables keep each allocation separate from the headline scores.

### Portable ParAC

```{include} performance/leomed-20261117-10019826-table.md
```

[Download costs and outcomes](performance/leomed-20261117-10019826.csv) and [Measurement provenance](performance/leomed-20261117-10019826.json)

### MKL ParAC

```{include} performance/leomed-20261117-10019827-table.md
```

[Download costs and outcomes](performance/leomed-20261117-10019827.csv) and [Measurement provenance](performance/leomed-20261117-10019827.json)

### Skitter thread scaling

```{include} performance/leomed-20261117-10020051-table.md
```

[Download costs and outcomes](performance/leomed-20261117-10020051.csv) and [Measurement provenance](performance/leomed-20261117-10020051.json)

### Grid and IPM thread scaling

```{include} performance/leomed-20261117-10020052-table.md
```

[Download costs and outcomes](performance/leomed-20261117-10020052.csv) and [Measurement provenance](performance/leomed-20261117-10020052.json)

### Julia AC and AC2

The first run stopped before any of the 54 measurements. The following run provides the timings.

[Download costs and outcomes](performance/leomed-20261117-10020053.csv) and [Measurement provenance](performance/leomed-20261117-10020053.json)


### Julia AC and AC2 follow-up

On 18 November, both Julia solvers passed qualification. Across 27 matrices, 30 of the 54 outcomes yielded eligible timings, 18 exceeded the time cap, 4 were unsupported and the 2 apache2 outcomes were classified as nonconverged. Both solvers missed the residual tolerance on apache2 and G3_circuit, for 4 tolerance failures in total. The G3_circuit outcomes are included in the 18 capped results. For AC2 on com-Orkut, one repeat finished in 1,538 s and exceeded the cap. A later process timed out.

```{include} performance/leomed-20261118-10030941-table.md
```

[Download costs and outcomes](performance/leomed-20261118-10030941.csv) and [Measurement provenance](performance/leomed-20261118-10030941.json)
