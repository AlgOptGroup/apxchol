# Command line

The `apxchol` executable solves one system, or a batch of right-hand sides,
read from Matrix Market files. Get it from a [CLI archive](install.md#cli-archives)
or a [source build](building.md).

```bash
apxchol matrix.mtx --rhs rhs.mtx -o solution.mtx
apxchol graph.mtx --convert-input --random-rhs --tol 1e-8
apxchol --help
```

The CLI reads the input file as the operator `A`. If it is a graph adjacency matrix,
`--convert-input` solves its Laplacian instead; see
[converting input](usage.md#converting-input-to-an-operator). Without it, an
adjacency matrix is rejected with an error that suggests the conversion.

Pass exactly one of:

- `--rhs FILE`: a dense Matrix Market vector, or an `n` by `k` matrix whose
  columns are solved as one batch. From `k = 16` on CPU and CUDA (8 on
  Metal) the factor uses the trace-cycle sampler, which costs more setup but
  needs fewer iterations per column. With `--backend auto` the threshold
  follows the backend predicted before the matrix is checked.
- `--random-rhs`: a random right-hand side for experiments, compatible with
  each connected component of a Laplacian.

`--x0 FILE` reads an initial guess shaped like the right-hand side (`n` by
`k`); without it the solve starts from zero.

With one right-hand side and no `--x0`, a CPU-only build with 32-bit
indices can eliminate vertices with at most five neighbors from a
Laplacian before PCG. This needs edge weights between 2^-32 and 2^32, and each
diagonal entry must be exactly the sum of its edge weights added in row order.
`--convert-input` builds the diagonal this way. The vertices must also touch
at least a quarter of the edges, and removing them must not be expected to add
entries. Other inputs use the full matrix. The solver recovers the full solution
and checks its residual on the original system. If recovery alone solves the
system, the CLI reports 0 iterations. Look for `network_reduction` in the `-v`
output.

`-o FILE` writes the solution as a dense `n` by `k` Matrix Market array.
The CLI prints the selected backend, iterations and residual for each column.
`-v` adds a timing breakdown. `-q` prints errors only. The exit status is 0 when
every column converges, 1 when a column misses the tolerance (the solution is
still written), and 2 on an error: a rejected input or option value, an
execution failure, or a solution that cannot be written. Options the parser rejects, such as an unknown
value or a missing input file, exit with a nonzero CLI11 error code.

Common options:

| Option | Default | Meaning |
|---|---|---|
| `--tol` | `1e-8` | Relative residual tolerance |
| `--max-iter` | `200` | PCG iteration budget |
| `--backend` | `auto` | `auto`, `cpu` or `gpu`; see [choosing CPU or GPU](usage.md#choosing-cpu-or-gpu) |
| `--threads` | `0` | CPU thread ceiling; `0` uses the OpenMP default |
| `--seed` | `42` | Seed for factorization and `--random-rhs` |

The [command-line reference](reference/cli.md) lists every option. It is
generated from `--help` of this documentation's revision.
