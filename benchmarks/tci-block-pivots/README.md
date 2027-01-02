# Blocked pivot selection for one TCI bond

This standalone experiment measures the choice of row and column indices on an
already evaluated matrix. It leaves the library, its workspace and its defaults
unchanged. The lockfile fixes the benchmark dependencies, including colmat
0.37.2 and threadteam 0.7.6. Use a release build with the default target CPU.
The original runs used Rust 1.100.0 on an Apple M5 Max.

## Reproduce

Run these commands from this directory. The large suite uses up to 12 threads,
writes several hundred MB of temporary data and needs several GB of free memory.

```sh
cargo test --release --locked
mkdir -p results
./run.sh smoke > results/smoke.csv
./run.sh large > results/large.csv
```

The small run covers a captured two-site matrix and a tall panel. The large run
regenerates three inputs, measures thread scaling, compares block widths and
tests rank truncation. The scripts write CSV to stdout and generation logs to
stderr. Each sample replaces files with the same bit count, beta and mu in
`data/`. The files contain little-endian u64 dimensions followed by column-major
f64 entries. Generated matrices and results stay local.

For a custom run, pass bits per coordinate, beta, mu, sweep count and generation
rank cap to `sample`. Pass the file, a positive odd trial count and one or more
`method:threads` pairs to `green-pivot`.

```sh
cargo run --release --locked --bin sample -- 14 4000 0.7 8 640
file=data/r14_b4000_m0.7_full.bin
cargo run --release --locked --bin green-pivot -- "$file" 5 rr:1 r32_16:4 j32_16:4
FIXK=640 cargo run --release --locked --bin green-pivot -- "$file" 5 fixedrr:1 fixed16:4 trim64:4 end32:4
```

## Inputs

The [QuanticsTCI.jl Green's function example](https://github.com/tensor4all/QuanticsTCI.jl/blob/a2a83fbd9dd4edb897130eb872061fb967803ce3/example/gk_2d.ipynb)
motivates the model. We use the magnitude of the lowest Matsubara Green's
function on a square lattice with unit hopping,

```text
|G| = 1 / sqrt((mu - 2 cos(kx) - 2 cos(ky))^2 + (pi/beta)^2).
```

Each coordinate covers [0, 2π) with interleaved bits, most significant first.
Use mu = 0.7 to move away from half filling. The generator initializes 32
global pivots with seed 871623, alternates TCI2 sweeps at tolerance 1e-5 and
chooses the eligible cut maximizing the smaller adjacent index-set size.

* `_full` captures the actual function batch on the next forward two-site sweep.
* `_tall` combines five left bits and uses the old right indices plus up to as
  many additional candidates. For at least 13 bits and beta at most 500,
  `_right_tall` also combines up to eleven right bits and transposes the result.
  These simulate panels for [block rook search](https://arxiv.org/abs/2407.02454)
  using the same TCI state. They do not trace the library's lazy rook search.

## Methods

| Selector | Operation |
| --- | --- |
| `rr:1` | Library `rrlu_pivots` with complete pivoting. |
| `lu:8`, `qr:8` | Eight row partitions, full-width LU or pivoted QR tournament, then residual correction. Intended for tall inputs. |
| `b32:8` | Up to 32 pivots per update, complete pivoting in local panels. Other widths include 16, 64 and 128. |
| `r32_16:8` | Recursively subdivide local panels to 16 columns. Use complete pivoting on the final candidate cross. |
| `j32_16:8` | Same selection with packed gathers, parallel solves, reversible swaps and column maxima computed alongside the Schur update. |
| `fixedrr`, `fixed16` | Stop complete or blocked pivoting at rank FIXK, default 640. |
| `trim64` | Oversample by 64 and reselect FIXK pivots on the original candidate cross. |
| `end32`, `local16` | Finish the last 32 residual pivots by complete pivoting, or oversample the last 64 by 16 and trim locally. |

For block width B, take the 2B columns with largest residual peaks. Merge row
shortlists in a binary tournament over up to eight partitions and retain the
global maximum. Pick at most B pivots on the small cross. Halve the proposed
block if either side's largest absolute interpolation coefficient exceeds 16,
down to one pivot. Update the trailing matrix by GEMM. Finish with complete
pivoting when the short side is at most 2B or the peak falls below four times
the stopping tolerance. The guard and switching thresholds are experimental.

## Reading the CSV

Each method gets a warm-up and a fresh cross reconstruction outside the timer.
The timer includes input copying, pivot selection, checks on coefficients,
updates and the final complete-pivot tail. It excludes team construction, I/O,
function sampling, TCI sweeps and reconstruction. The reported error is

```text
maxabs(A - A[:,J] solve(A[I,J], A[I,:])) / maxabs(A).
```

Tolerance runs require error below 1e-5 with no generation rank cap. Fixed-rank
runs require the requested rank and report the achieved error even when large.
Timed repetitions must return identical indices. Running r and j together at
the same width, leaf size and thread count also checks the ordered pivot lists
against each other. Complete pivoting can choose different pivots and ranks.

Phase counters describe the median trial. Some are nested or fused and do not
sum to the total. A zero can mean an uninstrumented phase. Compare elapsed
times on the same host. Full TCI throughput and errors across a sweep require
separate experiments.
