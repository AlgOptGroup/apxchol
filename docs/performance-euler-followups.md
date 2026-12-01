# Euler follow-up measurements

## November scaling follow-ups

These two profiles use separate exclusive EPYC 9654 allocations and source revision `7dee3a3a`, with clang 19.1.3 and x86-64-v3. Each contains 40 measurements at the original-system tolerance of 1e-8. At 64 threads, work stays on one socket. 128 threads use 96 cores on one socket and 32 on the other. These profiles are separate from the [Euler headline comparison](performance-euler.md).

C++ series use one warmup and three retained runs. ParAC uses three measured runs without a warmup. The 1,800-second limit covers the whole run, including preparation and repetitions. Setup includes measured input adaptation. BoomerAMG also includes its once-charged initialization.

### Grid 2000 × 2000

![Grid follow-up: setup plus solve by thread count on eu-g9-052-3](performance/euler-21174947-descriptive-scaling-scaling.svg)

```{include} performance/euler-21174947-descriptive-scaling-table.md
```

[Grid measurements](performance/euler-21174947-descriptive-scaling.csv) and [Grid provenance](performance/euler-21174947-descriptive-scaling.json)

### IPM iter0040

ParAC's 32-thread observation includes a Julia producer time of 23.26 seconds, compared with about 5 seconds at adjacent thread counts. Its cause is unknown. The diamond retains that observation while excluding it from the trend line.

![IPM follow-up: setup plus solve by thread count on eu-g9-052-4, with the preparation outlier marked separately](performance/euler-21174948-descriptive-scaling-scaling.svg)

```{include} performance/euler-21174948-descriptive-scaling-table.md
```

[IPM measurements](performance/euler-21174948-descriptive-scaling.csv) and [IPM provenance](performance/euler-21174948-descriptive-scaling.json)

## Shared-node follow-ups

These additional profiles retain 185 outcomes separately from the exclusive runs and historical rankings. The shared allocations used boost and source `7dee3a3a`. ParAC used a gcc+clang 12.2.0+19.1.3 driver with unknown ISA flags. The C++ scaling series used clang 19.1.3 with native tuning. Saved-vector original-system grades were reviewed, but the remote vector bytes were not replayed locally.

### Shared-node thread scaling

The grid and IPM profiles each contain 35 completed measurements from job 21003377 on eu-g6-038. C++ uses one warmup and three retained runs. ParAC uses three measured runs without a warmup. ParAC preparation and solving are largely serial, so nominal thread counts do not establish parallel efficiency. These allocations are distinct from the exclusive follow-ups above.

![Shared grid: setup plus solve by thread count](performance/euler-21003377-grid-2000-scaling.svg)

```{include} performance/euler-21003377-grid-2000-table.md
```

[Shared grid measurements](performance/euler-21003377-grid-2000.csv) and [Provenance](performance/euler-21003377-grid-2000.json)

![Shared IPM: setup plus solve by thread count](performance/euler-21003377-iter0040-scaling.svg)

```{include} performance/euler-21003377-iter0040-table.md
```

[Shared IPM measurements](performance/euler-21003377-iter0040.csv) and [Provenance](performance/euler-21003377-iter0040.json)

### Shared-RHS ParAC records

The two headline follow-ups retain 108 outcomes: 35 cost-eligible completions, 11 over-cap results, 58 unsupported inputs and four timeouts. Portable and MKL ran in separate shared 64-thread allocations, on eu-g6-038 and eu-g6-032 respectively. These are absolute descriptive costs. No matched apxchol ratio or portable-versus-MKL speedup is inferred. Setup here excludes the separately retained inclusive graph-serialization cost.

Caps come from the predeclared historical `ed63b8bc` table. Portable grid3d_250 exceeds its 128.44994-second cap by 0.56%. A shared-only reference would admit it. Its original over-cap classification remains visible. Over-cap timings stay blank even when the solution met tolerance.

#### Portable ParAC

```{include} performance/euler-21013867-parac-followup-table.md
```

[Portable ParAC records](performance/euler-21013867-parac-followup.csv) and [Provenance](performance/euler-21013867-parac-followup.json)

#### MKL ParAC

```{include} performance/euler-21013868-parac-followup-table.md
```

[MKL ParAC records](performance/euler-21013868-parac-followup.csv) and [Provenance](performance/euler-21013868-parac-followup.json)

The earlier Skitter profile contains seven 1,800-second timeouts. No native-solve evidence was collected for those cells. Missing dimensions, residuals and costs remain missing.

#### Earlier Skitter timeouts

```{include} performance/euler-21003376-skitter-timeouts-table.md
```

[Earlier Skitter timeouts records](performance/euler-21003376-skitter-timeouts.csv) and [Provenance](performance/euler-21003376-skitter-timeouts.json)

## Skitter follow-up on EPYC 7742

This exclusive allocation on eu-g5-041-1 used source revision `7dee3a3a`, clang 19.1.3 and x86-64-v3. It produced 23 completed C++ measurements at the original-system tolerance of 1e-8. Up to 64 threads stay on one socket. At 128 threads, work uses 64 cores on each socket. Keep this allocation separate from the EPYC 9654 and 9554 profiles above.

![Skitter: measured setup plus solve on EPYC 7742](performance/euler-21174263-cpp-scaling-scaling.svg)

```{include} performance/euler-21174263-cpp-scaling-table.md
```

[Measured costs](performance/euler-21174263-cpp-scaling.csv) and [Measurement provenance](performance/euler-21174263-cpp-scaling.json)

The complete scope was 40 slots. The other 17 are retained below: five ParAC preparation-stage timeouts, eleven slots not run for budget, and one BoomerAMG interruption when the allocation budget ran out. None of the five ParAC attempts reached its native solver. These outcomes establish no ParAC solve-speed comparison. An em dash means there is no recorded solver result, with the controller's reason shown beside it.

```{include} performance/euler-21174263-status-coverage-table.md
```

[Remaining outcomes](performance/euler-21174263-status-coverage.csv) and [Outcome provenance](performance/euler-21174263-status-coverage.json)

## Additional Skitter CPU measurements

Two allocations on the EPYC 7742 filled nine previously unmeasured solver and thread-count combinations. Job 21205904 used 1 thread. Job 21205906 used 2 threads and also measured four-thread BoomerAMG. Each job built its own binary. The tables report costs for each allocation separately.

### Single-thread costs

```{include} performance/euler-20261117-21205904-table.md
```

[Download costs and outcomes](performance/euler-20261117-21205904.csv) and [Measurement provenance](performance/euler-20261117-21205904.json)

### Two- and four-thread costs

```{include} performance/euler-20261117-21205906-table.md
```

[Download costs and outcomes](performance/euler-20261117-21205906.csv) and [Measurement provenance](performance/euler-20261117-21205906.json)


## Skitter ParAC at 1, 2 and 4 threads

On 19 November, job 21589131 ran the three ParAC configurations left unmeasured by job 21174263. All three reached the time limit during preparation.

```{include} performance/euler-20261119-21589131-table.md
```

[Download outcomes](performance/euler-20261119-21589131.csv) and [Measurement provenance](performance/euler-20261119-21589131.json)
