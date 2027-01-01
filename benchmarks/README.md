# Benchmarks

This directory contains benchmark code for comparing Rust and Julia implementations.

## Structure

- `rust/`: the `tensor4all-benchmarks` package. Every workspace Rust performance
  harness is an `[[example]]` target of that package; add new harnesses there
  as examples instead of including them from a library crate's `examples/`.
  Two features are opt-in: `diagnostics` (TreeACI branch counters, used by
  `benchmark_branch_cost`) and `hdf5` (`inspect_mps_inputs`,
  `benchmark_packed_treetns`). Every other
  harness runs with the default feature set.
- `julia/`: Julia benchmark code using `ITensors.jl`, `ITensorMPS.jl`, or
  `AlternatingCrossInterpolation.jl`.
- `results/`: saved benchmark commands and representative local outputs.
- Crate-local `benches/`: Criterion microbenchmarks that are useful for Rust
  regression tracking but not meant as the cross-language source of truth.

Use ignored unit tests only when the benchmark needs crate-private state or
instrumentation. Once the required hooks can be exposed cleanly, move the
runner body into `benchmarks/rust/` and keep the crate-local entry point thin.

## Running Benchmarks

A tensor4all-built CPU pool takes its worker count from
`set_default_cpu_threads` if the caller set it, else Rayon's own default
(`RAYON_NUM_THREADS`, see Rayon's documentation), which is evaluated under the
main thread's allowed CPU mask and may be lower than that mask's CPU count
because of cgroup quotas. The `RAYON_NUM_THREADS=1` commands below therefore pin
the pool again. The pool's workers are confined to the main thread's allowed
CPU set snapshot on Linux; inline operations and scheduler lane threads are
not moved.

tenferro has one CPU backend, the faer-backed `tlinalg`/`cpueinsum`/`tcontract`
stack, on every platform (tenferro-rs#2609 removed the vendor BLAS/LAPACK
providers, Apple Accelerate included), so its threads are the tensor4all pool's.
The vendor thread variables (`OPENBLAS_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`,
...) in the commands below are kept for runs that also start Julia.

### Cargo feature isolation

The Rust benchmark package defaults to native TreeTN dependencies. M6a
contraction, M6b sibling merging, and M6c elementwise library kernels do not
require SimpleTT. The committed `benchmark_m6c_elementwise` harness builds with
no extra feature. Input/operator generation is a separate dependency: #1333
migrated Fourier construction, and #1334 migrated Interpolative QTT to TreeTN.
The M6a Fourier harness `benchmark_m6a_fourier` needs the `patched-fourier`
feature.

| Feature | Targets / dependencies enabled |
| --- | --- |
| `fourier` | `benchmark_merge_refine`, `benchmark_merge_refine_intended_regime`; native `quanticstransform` Fourier construction with `simplett-transforms` disabled |
| `patched-fourier` | `benchmark_m6a_fourier`; `fourier` plus `patched_fourier_transform` (`quanticstransform/partitioned`) |
| `legacy-comparisons` | `issue566_perf_candidates`, `issue566_perf_candidates2`; explicit SimpleTT, TCI, and TreeTN bridge comparisons |
| `itensorlike` | `benchmark_tt_ops`; TreeTN-backed ITensors-style facade |
| `hdf5` | `inspect_mps_inputs`, `benchmark_packed_treetns`; HDF5 plus the ITensors-style facade |
| `diagnostics` | TreeACI branch counters (no legacy dependencies) |
| `cuda` | `benchmark_treersi_cuda_step1` and optional CUDA mode of `benchmark_treersi_sketch`; CUDA sketch execution |

Select a feature with `--features <name>` when building the corresponding
example. The TreeTN crate's separate `cached_evaluator` comparison benchmark
requires `--features simplett-bridge`. Cargo unifies features across selected
packages, so keep M6 builds separate from `legacy-comparisons` and from
whole-workspace builds when auditing dependencies. Run
`python3 scripts/check-m6-dependencies.py` to check resolved normal/build
packages and activated features, including benchmark dev-dependencies.
This packaging change preserves numerical tolerances and benchmark protocols;
it makes no speedup claim.

### Rust

#### ACI summation gate (#1127)

`sum_benchmark` and `scripts/run-sum-benchmark.py` prepare the complete
same-library comparison of one ACI run, sequential and balanced pairwise
truncation, density-matrix summation, an exact N-ary sum, and an exact N-ary
sum truncated once. They use existing public APIs; this harness does not add
an ACI summation API or establish that the proposal passes its gate.
Pull-request CI compiles the worker and runs the runner's tests
(`scripts/test-run-sum-benchmark.py`). The worker's own tests need the
`fourier` feature, so they run nightly in the feature matrix's
`fourier-without-simplett` configuration:
`cargo test --locked -p tensor4all-benchmarks --features fourier --example sum_benchmark`.

Use a clean, committed checkout on **Linux** with Rust, Cargo and Python 3.9+.
Choose CPU numbers from the actual machine's topology, for example with
`lscpu -e=CPU,CORE,SOCKET,ONLINE`. Reserve the measured CPU and its SMT siblings
for the experiment. Confine every other userspace process, including shells,
editors and any agent, to observer CPUs before starting. The runner audits
thread affinities and refuses overlapping or unverifiable placement; it does
not reconfigure other processes or the machine. Merely running the command
under `taskset` does not confine its ancestors or other agents.

The launch mask must initially include both the measured and observer CPUs;
the runner immediately confines itself to observers and gives only the child
the measured CPU. From the repository root, substitute your reserved CPU sets
and a new output directory. Keep it under ignored `target/` or outside the checkout so run
artifacts cannot make the measured source dirty:

```bash
taskset -c 0-4 python3 scripts/run-sum-benchmark.py \
  --cpu 4 --observer-cpus 0-3 \
  --output target/sum-gate
```

The CPU numbers above are only an example. On many 4-core/8-thread hosts CPU 4
is the SMT sibling of CPU 0, so that command is refused there. Take the
measured CPU's siblings from
`/sys/devices/system/cpu/cpu<N>/topology/thread_siblings_list` and choose
observers outside that list.

**Building on another machine.** Where nothing may be compiled on the benchmark
host, build in a clean checkout of the same commit on another Linux machine of
the same architecture:

```bash
python3 scripts/run-sum-benchmark.py --build-only --target-cpu znver4 \
  --output target/sum-build
```

Name the CPU of the *benchmark host* (`rustc --print target-cpus` lists the
names; `native` is refused, since it would mean the build machine). Without
`--target-cpu` the worker gets rustc's baseline for the architecture. The
option sets rustc flags only; C code built by dependencies follows `CFLAGS`.
Copy the whole directory (`sum_benchmark`, `build.json`, `build.stdout`,
`build.stderr`) to the host and measure there with `--prebuilt`:

```bash
taskset -c 0-4 python3 scripts/run-sum-benchmark.py \
  --prebuilt target/sum-build --cpu 4 --observer-cpus 0-3 \
  --output target/sum-gate
```

This never calls Cargo or rustc, so the host needs only Python, Git and a clean
checkout. The run stops before the first sample unless the commit, the source,
lockfile and binary hashes, the release profile, the architecture and the CPU
features agree with `build.json`. The files are copied into the run's output.
The build machine's Cargo configuration hashes are kept in the record and not
compared with this host's. The binary links the build machine's glibc, whose
version must not be newer than the host's; add `--smoke` for a short check that
the binary runs.

**Checking the host only.** `--audit-only` runs the host checks without a build
or samples, for example inside a batch job:

```bash
taskset -c 0-4 python3 scripts/run-sum-benchmark.py --audit-only \
  --cpu 4 --observer-cpus 0-3 --output target/sum-audit
```

It checks the process and affinity visibility, the idle load of the protected
CPUs over `--idle-seconds`, and the clock policy. It then keeps the measured
CPU busy for `--prime-seconds` and checks its frequency under that load with a
CPU cycle counter, which needs `kernel.perf_event_paranoid` of at most 1. It
prints every thread that may run on a protected CPU, writes `audit.json`, and
exits with 0 (`AUDIT_OK`) or 2.

**Processes of the node itself.** Slurm's `slurmstepd` and the root services of
a node may run on every CPU, and the user of a job cannot move them. The audit
and the runs accept every thread whose real user is root, unless the runner is
root itself. Every other thread that may run on a protected CPU is still a
failure. Accepted processes are recorded with their name, CPU affinity and CPU
time. A run is refused if one of them used more than 1% of a core on the
protected CPUs between the first and the last sample
(`max_node_process_fraction` in `protocol.json`). Linux does not record on which
CPU a process spent its time, so the smaller of two upper bounds is compared
with the limit: the CPU time of the process, and the time the protected CPUs
were busy with anything but the worker. `summary.json` lists both the CPU time
and the bound under `node_processes`; `audit.json` lists the processes under
`accepted_node_processes`. The limits on idle load and on external activity
during a sample (`--max-external-busy-fraction`) cover all activity on the
protected CPUs, including that of node processes.

The runner builds the locked release example with the benchmark package’s
`fourier` feature. It records the actual commit, build command, the worker's
features and the resolved `tenferro-cpu` package and features as Cargo
reported them, toolchain, source/lockfile and binary hashes, and freezes the
protocol before sampling. Each operation runs in a fresh process with all seven
CPU-library thread variables set to one. Identical time-based priming,
input preparation and oracle construction are outside operation timing.
Per-process peak RSS includes those phases and dense verification. The
runner holds a checkout lock, checks provenance and host validity throughout,
retains raw errors, and never overwrites an existing run or selectively
retries a cell. Use host-visible `/proc` without `hidepid` in the initial PID
namespace; container-only process visibility cannot prove host isolation. The
default guards require readable, positive `scaling_cur_freq` observations on
every protected CPU, stable frequency, low protected-core idle activity and
low timing dispersion.

The frequency of a sample is the average over its timed summation. The worker
reads a Linux perf counter of its own CPU cycles directly before and after the
summation and divides the increase by the time the counter ran. Nothing reads
the clock in between: a read of `scaling_cur_freq` from another CPU can
interrupt the measured one. Priming and validation do not enter this average.
An average does not show short dips, but it is the frequency that determines
the run time. The counter must cover at least 90% of the summation, or the
sample is invalid. It includes kernel cycles and therefore needs hardware
counters and `kernel.perf_event_paranoid` of at most 1; `--audit-only` reports
if the host does not allow it. Before the first sample, the runner measures 20
slices of a busy loop of `--prime-seconds` on the measured CPU with the same
counter and freezes their range, without the first slice, in `protocol.json`.
The ratio of the highest to the lowest frequency over this baseline and all
samples must stay within `--max-frequency-ratio`, in the run and when it is
replayed. The baseline is part of this check but not of the reported range of
an arm, so a run can be rejected although its arms agree. The
`scaling_cur_freq` readings before and after each sample are recorded, not
compared. An error of the affinity audit during a sample invalidates the sample
but does not stop the worker. The default and ceiling of the ratio is
`time-ratio-limit ** -0.5` (1.118 for the 0.8 gate): run time scales at most
like 1/frequency, so a 1.25x clock gap could by itself produce a 0.8 time
ratio, while at the ceiling the clock explains at most half of the gate's
logarithmic gap. `summary.json` reports each arm's measured-CPU frequency range
and, for each principal case, the spread across the selected arms.
The clock policy is frozen at preflight and checked at every sample: each
protected CPU's governor, driver, `scaling_min_freq`, `scaling_max_freq`,
`cpuinfo_max_freq` and per-policy `boost`, and the host-wide
`cpufreq/boost` and `intel_pstate/no_turbo` switches (`None` where a file
does not exist). A change invalidates the run. Each sample records its UTC
start time. `build.json` records `rustc -Vv` and `cargo -V` as the build ran
them, and the C toolchain variables a build script reads (`CC`, `CFLAGS`,
`CXX`, `CXXFLAGS`, ... and their per-target forms). Cargo configuration
files are recorded by path and SHA-256 rather than by content, since a
`config.toml` may hold a registry token; the hash identifies the file, but the
configuration cannot be reconstructed from it. `summary.json` repeats the run's
provenance (commit, source, lockfile, binary and build hashes, toolchain,
clock policy, boost state) and the run-wide frequency spread.
Missing frequency observations invalidate the run. Configure
a stable performance governor or frequency on the isolated host if observed
clock changes violate the declared bound.

The full suite covers the seeded Fourier cancellation case with 4, 5 and 6
Fourier qubits plus three spectators, including three input seeds at the
principal 6-qubit case. It also covers #1107's smooth, random and mixed
complex chains at `R=12`, `D=10`, and `N=8,16,32,64`. Input seed zero keeps
#1107's original streams; each further input seed starts every #1107 term and
every Fourier size from its own random stream, so neighbouring seeds do not
reuse each other's draws. Every output is compared
with a bounded dense reference; Fourier outputs also use an independent
normalized DFT with the documented bit order. Pointwise cancellation is
measured as `|sum_i t_i(x)| / sum_i |t_i(x)|`, with error on those entries
reported separately.

Defaults use five repetitions and a fixed grid of ACI tolerances
`1e-8,1e-10` and squared discarded-weight cutoffs `1e-16,1e-20`. The declared
accuracy limits are relative Frobenius error and maximum absolute error
divided by the reference maximum, both at most `1e-8`. The summary selects
the fastest configuration meeting those limits for every repetition; all
inaccurate configurations remain in the raw record. These are comparisons
within the declared grid, not a claim of globally optimal tuning.

The proposed winning threshold is a time ratio at most `0.8` against both
the fastest accurate pairwise method and density summation on every principal
Fourier seed, using the upper 95% bootstrap bound. At least 10% of each
principal grid must have a cancellation ratio at most `0.1`. This 20%
threshold is the harness's declared proposal, not an additional requirement
imposed by the maintainer. Missing accurate arms, incomplete samples or
failed host/provenance checks make the result `INCONCLUSIVE`; accurate runs
without the required advantage fail the proposed performance gate. A smoke
run cannot pass the full gate.

Use `--help` for settings, smoke execution and analysis of a preserved run.
Commit any protocol changes before running; settings are frozen before the
first sample. The complete suite launches hundreds of fresh processes and
can take substantial time. A positive summary still needs maintainer review
of the case, accuracy and resource costs before any new public API is added.

#### Density-matrix sums (#1126)

`density_sum_benchmark` compares two summation methods in the same library:
the density-matrix sweep and an exact N-ary sum truncated once. It uses the
complex smooth, random and mixed chain families of #1107, with dense residual
checks outside the measured operation. Run one method per process to measure
peak RSS, which includes setup and verification:

```bash
cargo build --release -p tensor4all-benchmarks --example density_sum_benchmark
RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  /usr/bin/time -l ./target/release/examples/density_sum_benchmark smooth density 12 64
```

Arguments are family (`smooth`, `random`, `mixed`), method (`density`, `nary`),
site count and term count. The dense reference restricts this harness to
2–16 binary sites; production summation has no such restriction.
The [local comparison and raw samples](results/2026-11-10-density-sum.md)
include the required `R=12, N=64` families and the host-isolation limits.

#### Fixed-rank RSVD and Lanczos (#1108)

`benchmark_randomized_factorization` diagnoses Fit/Zipup costs; its
`--decompositions` mode compares SVD, RSVD and the existing faer Lanczos driver
on identical column-major inputs at matched accuracy. It prints the GEMM/QR
share of RSVD's total time. This is an internal algorithm comparison.

Build the reference with `python3 scripts/build-rsvd-reference.py`. It identifies
the exact transitive faer artifacts from Cargo JSON and compiles a standalone
reference executable, adding no library dependency. Set `T4A_LANCZOS_REFERENCE`
to the printed binary, pin Rayon/BLAS thread variables and CPU affinity as above,
then run `benchmark_randomized_factorization --decompositions`. Its
`--contractions` mode compares Fit/Zipup against small bounded dense oracles.
See the [experiment summary](../docs/experiments/2026-11-03-randomized-factorization.md)
for results, archived protocols, and the limits of these diagnostics.

#### Merge-refine schedule (#752)

`benchmark_merge_refine` compares the level-coupled schedule against the greedy
reconstruction engine on the same subset-operator target, and against applying the
complete transform to the whole input at once. It records the schedule's structural
counters (applications, additions, projections, compressions, per-level items,
refinement stops), the retained and transient ranks, stored parameters, elapsed
time, the measured bound, and the deviation from the dense exact trajectory. The
body lives in `rust/benchmark_merge_refine.rs`.

```bash
T4A_BENCH_GIT_COMMIT=$(git rev-parse HEAD) \
  cargo build --release -p tensor4all-benchmarks --features fourier --example benchmark_merge_refine
RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  taskset -c 2 ./target/release/examples/benchmark_merge_refine
```

This is a single-revision comparison, not a baseline/candidate regression gate, so
the paired protocol below does not apply; keep the thread variables and affinity
pinned anyway so the timings are comparable. Recorded output:
[`2026-09-16-merge-refine-schedule.md`](results/2026-09-16-merge-refine-schedule.md).

#### Merge-refine in the intended regime (#777 item F4)

`benchmark_merge_refine_intended_regime` runs the same schedule against the same
whole-state application on a localized chirp input whose patch transforms are
high rank, with few input patches and many output bits. It sweeps the output bit
count, and it prints one JSON line per output depth so a per-level table costs no
library instrumentation (each depth is a separate run of the prefix trajectory).
The body lives in `rust/benchmark_merge_refine_intended_regime.rs`; one method per
process keeps the `/usr/bin/time` peak RSS attributable to it, and
`rust/collect_merge_refine_intended_regime.py` folds a directory of those
per-process logs into one CSV.

```bash
T4A_BENCH_GIT_COMMIT=$(git rev-parse HEAD) \
  cargo build --release -p tensor4all-benchmarks --features fourier --example benchmark_merge_refine_intended_regime
# one cell is three invocations; this is the exact arm, writing the collector's pair
RAYON_NUM_THREADS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 VECLIB_MAXIMUM_THREADS=8 \
  taskset -c 8-15 /usr/bin/time -f "wall_s %e cpu_pct %P maxrss_kb %M" \
  ./target/release/examples/benchmark_merge_refine_intended_regime \
  --bits 20 --input-depth 2 --output-depth 2 --goal 8 --rtol 1e-6 --repeats 1 \
  --schedule-only --only exact > target/f4/r20.only-exact.jsonl 2> target/f4/r20.only-exact.err
python3 benchmarks/rust/collect_merge_refine_intended_regime.py --dir target/f4 --out out.csv
```

`--baseline-only`, `--schedule-only --only exact|adaptive`, `--no-per-level` and
`--no-deviation` select what one process measures. The input generator (a
windowed chirp, `chirp()` in the harness) and the dense reference DFT are part of
the harness, so `--no-deviation` drops the output reference and the dense
per-term comparison; the dense input construction remains, so a cell's peak RSS is
only a statement about the schedule up to that construction cost. Arguments are
the bit count, the input patch depth, the output depth, the rank goal, the
tolerance, the chirp rate and the repeat count; `--input-tol` sets the TT-SVD
threshold that builds the input chain. Recorded output:
[`2026-11-11-merge-refine-intended-regime.md`](results/2026-11-11-merge-refine-intended-regime.md).

#### TreeACI branch cost attribution (#732)

`benchmark_branch_cost` uses the same hub core coefficients and the same
elementary leaf tensors at degrees 2, 3 and 4. Fusing adjacent bond/physical
axes into a leaf is an exact tensor-product regrouping; a dense oracle verifies
that each topology represents the same function. Actual hub bond products are
16, 64, 256 and 1024. This is a controlled local-cost experiment, not a replay
of the downstream GW calculation; fused leaves intentionally have different
physical dimensions and are excluded from the hub fit.

Build release binaries at the baseline and candidate revisions with the same
benchmark source and lockfile. The benchmark lives in
`rust/benchmark_treeaci_branch_cost.rs`; the `diagnostics` feature of
`tensor4all-benchmarks` enables the TreeACI branch counters, so a baseline
predating the counters builds without it. Supply each revision via
`T4A_BENCH_GIT_COMMIT` at build time, and keep
each executable in a distinct path. First measure noise by passing the same
feature-disabled baseline binary as both sides:

```bash
T4A_BENCH_GIT_COMMIT=$(git rev-parse HEAD) \
  cargo build --release -p tensor4all-benchmarks --example benchmark_branch_cost
python3 scripts/run-treeaci-branch-cost.py \
  --baseline /path/to/baseline --candidate /path/to/baseline \
  --baseline-commit BASELINE_HASH --candidate-commit BASELINE_HASH \
  --pairs 5 --repeats 5 --cpu 2 --output target/branch-noise.json
```

Then run the complete paired baseline/candidate experiment, declaring
`--max-regression` only after the independent noise study supports a bound.
The runner pins affinity and all Rayon/BLAS thread variables to one, alternates
A/B order, preserves every case and failure, and reports paired medians with
bootstrap intervals. Any predeclared dispersion, load, frequency, execution or
correctness failure makes the entire experiment `INCONCLUSIVE`. Existing output
files are never replaced. NumPy is required (`python3 -m pip install numpy`).

For attribution, build the candidate with `--features diagnostics` and repeat
the paired run against its feature-disabled build, without a regression gate.
This explicitly measures observer overhead. Node records include actual
dimensions, unique-component/candidate/caller batch statistics, exclusive
message and frame time, inclusive query time, per-node kernel buckets and cache
counts. Kernel buckets are subdivisions of phase time. Query cache high-water
observations cover the whole evaluator and must not be summed across centers.

The default suite has 120 cases: both f64 and Complex64, all four bond profiles,
all three degrees, ACI with the same seed/tolerance/global-Guard settings, and
cold/warm queries of 8 and 32 points. `--full` has 432 cases, adding physical
dimension 3 and query sizes 2 and 128. Setup and dense correctness checks are
outside query timings; ACI timings include initialization and sweeps. One
untimed warm-up precedes each case. Outputs are consumed with value-dependent
`black_box` and every timed result is checked numerically.

For each scalar/physical-dimension/batch/cache/phase/operand stratum, the report
fits `ns/point = intercept + beta*S + gamma3*[z=3] + gamma4*[z=4]`, where
`S = d * product(incident_bond_dims)`. It reports every residual, actual miss
fractions and batch sizes. These are descriptive fits, not causal proof:
anisotropic bonds, batching and algorithm-route thresholds can leave systematic
residuals even at identical S. The report never equates all residual work with
avoidable overhead. Test the analysis with:

```bash
python3 scripts/test-treeaci-branch-cost.py
```

The [2026-09-06 report](results/2026-09-06-treeaci-branch-cost.md) retains the
complete paired case summaries, all fitted coefficients and experiment hashes.
It localizes a candidate-frame residual without claiming a production speedup
or resolving the downstream GW workload.

The [#686 completion comparison](results/2026-10-09-treeaci-686-completion.md)
records scalar leaf/group reuse against merged #863, with the full initial
inconclusive matrix and a separately declared complete confirmation using
unchanged gates. Exact numerical/count parity and effort regressions support
the issue closure; the timing evidence is descriptive.

#### Adaptive TreeTN patch representation (M4)

`benchmark_tree_patch_representation` compares eager patches, which retain
projected site axes masked to zero, with a compact candidate that selects each
projected site value and removes that axis. Patches come from the real
`patched_interpolate` driver with `TreeTciInterpolator`. The workload is the
spectral function `eta / ((e - mu)^2 + eta^2)` of a three-dimensional
tight-binding band `e = -2 (cos 2 pi x + cos 2 pi y + cos 2 pi z)` on `bits`
quantics bits per variable, on an interleaved chain (`chain`) or on a tree whose
site-free root of degree three carries one arm per variable (`tree`). The
body is `rust/benchmark_tree_patch_representation.rs`. Modes:

- `calibrate <chain|tree> <bits> <eta> <cap>`: one monolithic TreeTCI run, to
  find parameters whose unpatched rank is realistic;
- `patch <chain|tree> <bits> <eta> <cap>`: one patched run; patch count and
  per-patch realized bond dimensions;
- `check <chain|tree> <bits> <eta> <cap>`: payload, conversion, and every
  correctness check, without timing;
- `measure <chain|tree> <bits> <eta> <cap> [label]`: the pre-registered
  comparison.

`measure` times `TreeTN::norm`, `TreeTN::truncate` with bond cap `cap / 2` at
the chain middle or the tree root, and the direct sum `TreeTN::add` of a patch
with itself. The `norm` and `truncate` operands are cloned before the timer
starts; only the operation is timed, and results are dropped after the timer
stops. A timing sample is one pass over all patches (repeated so a sample lasts
at least 200 ms). Per operation it runs one warm-up pass per representation,
then an eager/eager noise study, then alternating eager/compact pairs. Only the
`select_indices` and rebuild of the compact conversion are timed. Correctness
is checked independently of the conversion: the eager network is evaluated at
full sample points and the compact network at the same points restricted to its
active sites; the eager network must vanish outside its projector; norms must
agree; and the results of `truncate` and `add` are compared the same way.

```bash
T4A_BENCH_GIT_COMMIT=$(git rev-parse HEAD) \
  cargo build --release -p tensor4all-benchmarks \
    --example benchmark_tree_patch_representation
RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLAS_NUM_THREADS=1 \
  taskset -c 2 ./target/release/examples/benchmark_tree_patch_representation \
    measure chain 12 1.2 128 run-a
```

Pre-register the workloads, the thresholds, and the decision rule in
`results/` before collecting timings, run every configuration in at least two
independent processes, and save the complete stdout as JSONL beside the
protocol; do not replace an existing result file. No protocol for this
runner has been committed yet (M4 is deferred; see the roadmap).

#### Fixed-depth tree pQTCI partition exploration (M5)

`benchmark_m5_fixed_depth_partition` fixes the first `k` quantics bits in a
chosen order and runs one uncapped TreeTCI per resulting patch, on chains and
branched trees. It is an exploratory study, not a run of the adaptive pQTCI
driver and not a comparison of split selectors. The source lives in
`rust/benchmark_m5_fixed_depth_partition.rs`.

```bash
cargo run --release -p tensor4all-benchmarks \
  --example benchmark_m5_fixed_depth_partition -- \
  ridge tree 8 0.03 0,1,2,3,4,5,6 msb 16 20
```

The recorded runs, their matched-accuracy comparison, and their caveats are in
[`2026-10-03-m5-fixed-depth-exploration.md`](results/2026-10-03-m5-fixed-depth-exploration.md).

#### Patched momentum Fourier transform (M6a)

`benchmark_m6a_fourier` applies the 2D momentum Fourier transform
`G0(kx, ky, n) -> G(rx, ry, n)` to the gw-rs Matsubara G0 on the comb CTTN or
`tt_nblock`, with one arm per route: `contract_adaptive` with the operator
written on the state's whole tree by `LinearOperator::to_state_network`
(`patched-contract`), `apply_linear_operator` with adaptive SRC on the
unpatched G0 (`unpatched-src`), `patched_fourier_transform`
(`patched-merge-refine`, optionally with the certified application through
`--certified-share`, chains only), and SRC on every patch separately
(`patched-src-each`, diagnostic). Accuracy is measured against the exact FFT
on sampled Matsubara slices, drawn from `--ref-seed` (default 42)
independently of the interpolation `--seed`, so every seed is scored on the
same points; `--check-dense true` compares with the dense DFT
on the whole grid instead and validates the conventions at small `R`. The
source lives in `rust/benchmark_m6a_fourier.rs`; it shares the G0 grid
(`rust/g0_grid.rs`) with the M6c harness.

```bash
cargo run --release -p tensor4all-benchmarks --features patched-fourier \
  --example benchmark_m6a_fourier -- \
  --r 4 --temperature 0.1 --topology cttn --arm patched-contract \
  --g0-cap 16 --cap 16 --rtol 1e-6 --check-dense true
```

No measurement at production size is recorded yet.

#### Patched element-wise operations (M6c)

`benchmark_m6c_elementwise` runs `patched_elementwise` with the TreeACI kernel
on the gw-rs Matsubara G0 (the Dyson map of three exact rank-2 inputs, its
square, and the square of two differently partitioned G0) on the comb CTTN or
`tt_nblock`, and compares it with unpatched TreeACI and B0. Errors are exact
over the grid for `R <= 7` and importance-sampled otherwise. The source lives
in `rust/benchmark_m6c_elementwise.rs`.

```bash
cargo run --release -p tensor4all-benchmarks \
  --example benchmark_m6c_elementwise -- \
  g0 patched-aci --r 6 --temperature 0.1 --cap 16 --exhaustive true \
  --variants "rtol=1e-3;rtol=1e-3,engine-tol-factor=3"
```

The exploratory runs, the TreeACI kernel tolerance factor, the
`tt_nblock` comparison (parameters, time and a traced breakdown), and the
acceptance and stop-condition measurements of #1274 (diagnostic options
`--audit`, `--error-norm`, `--max-reference`, `--trace-calls`,
`--trace-history`) are in
[`2026-11-11-m6c-elementwise.md`](results/2026-11-11-m6c-elementwise.md); its
tables are generated from the raw output by
`results/m6c-elementwise/report.py`.

#### TreeTCI global pivot search (#792)

`benchmark_global_search` runs the default TreeTCI loop (`DefaultProposer`,
global pivot search on, tolerance `1e-8`, seed 1) on a 129-site rank-2 cosine
chain, an `R = 20` quantics chain and a branched tree (three arms of 10 sites
around a degree-3 centre). Wall time covers the optimization and the final
materialization. Besides the minimum and median of three runs, each case prints
the quantities that must be identical between two builds for the timings to be
compared at matched accuracy: function evaluations, rank and error histories
(error bit patterns), a fingerprint of every pivot set of the run, and the
sampled error of the result on 2000 `ChaCha8Rng` points. The body lives in
`rust/benchmark_treetci_global_search.rs`.
Build it at the baseline and candidate revisions and keep the binaries apart:

For correctness repairs that change the search algorithm, trajectories may
intentionally differ. Report requested tolerance, sampled error and evaluation
counts alongside the complete timings, and describe the comparison as an
algorithmic cost tradeoff. The [retained-coordinate search comparison](results/2026-10-07-treetci-global-walk.md)
uses this protocol; it does not attribute timing differences solely to readout.

```bash
T4A_BENCH_GIT_COMMIT=$(git rev-parse HEAD) \
  cargo build --release -p tensor4all-benchmarks --example benchmark_global_search
RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  taskset -c 2 ./target/release/examples/benchmark_global_search [case]
```

An optional case name (`chain_cos_129`, `quantics_chain_r20`,
`tree_3x10_plus_centre`) runs one case only. The
[2026-09-30 report](results/2026-09-30-treetci-global-search.md) records the
paired #792 comparison, the readout rounding margins, and a 200-seed
`StdRng`/`ChaCha8Rng` quality comparison of the global search.

#### TreeTCI optional target memo (#802)

`benchmark_memo plain` and `benchmark_memo memo` compare a disabled target
memo with a 256 MiB logical payload budget. The eight cases cover chains and
site-free-centre trees, two sizes, and cheap versus synthetic expensive
deterministic targets. Timing includes initialization, optimization, final
materialization and cache drop. See the
[paired protocol](2026-10-08-treetci-memo-protocol.md) for the complete cases,
correctness checks, confidence intervals and acceptance gates.

```bash
cargo build --release -p tensor4all-benchmarks --example benchmark_memo
RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  taskset -c 2 ./target/release/examples/benchmark_memo memo
```

The benchmark package depends on `tensor4all-core` with its default features, so
the former `--features tensor4all-core/default` is implied by every target here.

The [2026-10-09 scalar frame-builder report](results/2026-10-09-scalar-frame-batch-layout.md)
uses the same 120-case protocol for batch-local axis metadata reuse (#686).
It preserves all case summaries and intervals without a production speedup claim.

#### Chain evaluator cache-frontier controls (#671)

The Criterion group `hiroshi_chain_evaluator_parity` compares TTCache and
TreeTN on identical 16-site f64 chains, physical dimension 2, bond dimensions
64/128/256 and a 64-point Cartesian coordinate batch. It retains the original
`treetn_cold`/`treetn_warm` vertex-center controls and adds
`treetn_around_split_*` (erased output) and `treetn_typed_around_split_*`
(typed output) using the public `EvaluationHint::around` API used by TreeACI
coordinate scans. A warm vertex contraction and a cached bond-split dot
product perform different final work even when they return identical values.

```bash
RAYON_NUM_THREADS=1 BLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TENFERRO_NUM_THREADS=1 \
  taskset -c 2 cargo bench -p tensor4all-treetn --features simplett-bridge --bench cached_evaluator -- \
  hiroshi_chain_evaluator_parity --warm-up-time 1 --measurement-time 1
```

The 24 cases check every TreeTN cold/warm route against TTCache before timing.
Evaluator construction and oracle output conversion are outside timing; each
API's native output remains in timing. This compares routes within one
library revision, not a baseline/candidate speedup. The short host-specific
[2026-10-09 report](results/2026-10-09-chain-cache-frontier.md) records all
estimates and intervals. Neither the residual gap nor the topology proxy
alone establishes a correctness bug or resolves the real SGW workload.

#### Adaptive SRC incremental-QR growth copy share (#1752)

`benchmark_src_copy_share` measures adaptive-mode SRC scaling on both the chain
path (`src_chain.rs`, 22-site `d = 2` open MPO-MPS rooted at `S00`) and the
rooted-tree path (`src_tree.rs`, 15-node `d = 4` complete binary tree MPO-MPS
rooted at `N00`). Each requested sketch width `W` is its own deterministic random
MPO-MPS draw (seeded with `1752_0001 + W` for `chain` and `1752_0002 + W` for
`tree`), because the input bond dimensions are a function of `W` (`mps_bond = W / 8`)
and a single seed cannot express the same operator at every width; width-to-width
ratios therefore mix data variation with rank growth. Within each width `W`,
adaptive-mode SRC grows from `min_rank = 2` in steps of `rank_increment = 3`
with `rtol = 1e-12` and `final_svd = false` up to `W`. The assertion
`effective_max_bond == width` pins only the network maximum bond dimension (not
every cut — e.g., only 3 of 21 chain cuts reach `1024`), and `bonds_at_max`
shows how many cuts reach `W`. The source lives in
`rust/benchmark_src_copy_share.rs`.

Default sweep (`f64`, `--widths 64,128,256,512`, `--warmup 1 --reps 1`):

```bash
RAYON_NUM_THREADS=1 BLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  cargo run --release -p tensor4all-benchmarks --example benchmark_src_copy_share
```

Full width sweep including `1024` (omitted from the default to keep default run
time short: ~50–60 s with `--warmup 1 --reps 1` vs ~10 s for `64..=512`):

```bash
RAYON_NUM_THREADS=1 BLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  cargo run --release -p tensor4all-benchmarks --example benchmark_src_copy_share \
  -- --widths 64,128,256,512,1024
```

Pass `--dtype c64` or `--dtype both` for complex runs, or `--include-fixed-tree`
to also time fixed-rank rooted-tree SRC, which uses `EnvironmentCache::batch`.
Recorded output:
[`2026-12-12-src-copy-share-1752.md`](results/2026-12-12-src-copy-share-1752.md).

#### Tree-RSI sketch scaling (#1753)

`benchmark_treersi_sketch` measures the step-1 `hadamard_many_with_rng_in` path
(dispatch through `ExecutionContext`, host-resident `Dense<T>`, merged in
`#1217`) across `chi_max` in `{256, 512, 1024, 2048, 4096}`, physical dimension
`d = 2`, scalar types `f64` and `c64`, and CPU thread counts `1` and all
available cores, with `k = ceil(chi_max / d) + oversampling` (`oversampling = 5`
by default, per `crates/tensor4all-treersi/src/plan.rs`). The workload is the
Hadamard product of two deterministic random 28-site `d = 2` chains rooted at
node `27` with bond dimensions tapered to `min(chi_max, 2^j, 2^(28 - j))`. In
addition to end-to-end `hadamard_many_with_rng_in` timing, it times one
representative full-size interior sketched edge's public primitives
(`contract_axis_to_probe` GEMM, the `contract_axis_diag_probe` einsum and,
separately, its readback, and the `matrix_luci_row_interpolation_owned_on_session`
row ID, whose pivot search is sequential but whose dense kernels use the
cell's thread count) on the same shapes, and (under `--features cuda` with `--backend cuda` or `--backend both`)
splits the step-1 CUDA sketch contractions into explicit host-to-device
(`upload_cuda`), device kernel (`Session::einsum` + `synchronize`), and
device-to-host (`download`) times. The source lives in
`rust/benchmark_treersi_sketch.rs`.

Every record line carries its measurement environment: host, CPU model,
`nproc` (CPUs in the affinity mask), governor, sysfs boost flag, SMT state,
`cpuinfo_max_freq`, the `scaling_cur_freq` of the allowed CPUs sampled while
the record's runs execute (range over all CPUs and over the busiest core), the
`rustc` on `PATH`, the source commit and dirty flag, the build features and the
exact command line (each argument quoted). CUDA records add the GPU driver and
SM / memory clocks read with `nvidia-smi` (`gpu_*`). Firmware settings such as the BIOS CPB switch are not
readable from sysfs and the harness does not report them; the Slurm wrapper
below states the host owner's setting (`T4A_BIOS_CPB`). Do not infer boost
from sysfs `cpufreq/boost`. `--output PATH` truncates the file (`--append`
keeps it).

The sketch share that decides #1158 step 2 comes from the bench-only
`tensor4all-treersi` feature `phase-timing` (`phase_timing` module): built with
`--features treersi-phase-timing`, the harness also prints `record=rsi_phases`,
the same runs attributed to setup, sketch (with its nested `to_probe` and
`diag_probe` contractions), exact, candidate, local matmul, Hadamard, row ID,
gather and publish, plus the sketch and row-ID shares and the sum of the dense
contraction phases. Measure production wall time with the default build and
report the phase build's overhead against it.
`rust/treersi_sketch_tables.py CLEAN.log PHASES.log` prints the results tables
from the record files, including a per-row metadata table.
`rust/benchmark_treersi_sketch/slurm/cell.sbatch` runs one cell as a Slurm job
from a clean checkout and brackets the harness records with
`record=job_env phase=start|end` lines: Asia/Tokyo wall clock with offset,
host, `nproc`, governor, BIOS CPB, SMT, `scaling_cur_freq` of a CPU under a
one-core full load, `rustc -V`, commit, the exact command line and the
`squeue` snapshot taken at submit. `submit.sh` there submits one job per cell
and build, `--warmup 1 --reps 3`; the #1753 results were taken with

```bash
T4A_BIOS_CPB=Disabled benchmarks/rust/benchmark_treersi_sketch/slurm/submit.sh all
```

run on `evo2` from the repository root of the measured commit.

Default sweep (full CPU matrix `chi_max = 256..=4096`, `f64` + `c64`, `1` and
all available cores, `--warmup 1 --reps 3`; no extra flags required):

```bash
cargo run --release -p tensor4all-benchmarks --example benchmark_treersi_sketch
```

Single-point run (for per-cell Slurm jobs):

```bash
cargo run --release -p tensor4all-benchmarks --example benchmark_treersi_sketch -- \
  --chis 256 --dtypes f64 --threads 1 --warmup 1 --reps 3
```

Optional CUDA run (requires `--features cuda` and visible CUDA ordinal 0):

```bash
cargo run --release -p tensor4all-benchmarks --features cuda \
  --example benchmark_treersi_sketch -- --backend cuda --chis 256,512,1024,2048,4096
```

Phase attribution build:

```bash
cargo run --release -p tensor4all-benchmarks --features treersi-phase-timing \
  --example benchmark_treersi_sketch -- --chis 4096 --warmup 1 --reps 3
```

Recorded CPU output (`evo2`):
[`2026-12-13-treersi-sketch-1753.md`](results/2026-12-13-treersi-sketch-1753.md).
Every row in that file is generated from the committed tree via
`slurm/submit.sh` / `slurm/cell.sbatch` (`--warmup 1 --reps 3`, clean and
`treersi-phase-timing` builds) and tabulated verbatim by
`treersi_sketch_tables.py`. The file currently holds all four decisive `chi_max = 4096` cells (`f64` and
`c64`, 1 and 16 threads, jobs `66`–`73`); the remaining `chi_max = 256..2048`
cells (jobs `74`–`105`) are running or queued on `evo2` and added as they
finish.

#### Other Rust benchmarks

```bash
cd crates/tensor4all-itensorlike
cargo run --release -p tensor4all-itensorlike --example benchmark_contract
```

Projected local-operator apply:

```bash
RAYON_NUM_THREADS=1 cargo run -p tensor4all-benchmarks --example benchmark_projected_apply --release -- 38 32 32 3 0
```

Prepared local linsolve:

```bash
RAYON_NUM_THREADS=1 cargo run -p tensor4all-benchmarks --example benchmark_local_linsolve --release -- 38 32 32 1 10 30 0
```

### SRC performance gates

`benchmark_src` uses deterministic MPO--MPS chains and maximum-degree-3 binary
trees. It rejects oversized input fixtures and dense correctness oracles before
allocation; override the 512 MiB input or 256 MiB oracle defaults only with an
explicit memory budget:

```bash
commit=$(git rev-parse HEAD)
T4A_BENCH_GIT_COMMIT=$commit \
  cargo build --release -p tensor4all-treetn --example benchmark_src
python3 scripts/run-src-benchmark-gates.py \
  --candidate target/release/examples/benchmark_src \
  --candidate-commit "$commit" --suite quick --pairs 1 --reps 1 \
  --expected-backend tenferro \
  --output /tmp/src-quick.json
```

A promotion study builds baseline and candidate binaries separately with their
own `T4A_BENCH_GIT_COMMIT`, then passes both binaries and commits to the runner.
Use at least 5 pairs for the quick suite and 10 for `--suite full`; declare
`--primary`, `--required-improvement-percent`,
`--allowed-regression-percent`, and `--max-dispersion-percent` before running.
The runner rejects commit, release-profile, backend, or feature mismatches. The
JSON report records binary SHA-256 values, raw output, timings, correctness,
peak RSS, load, paired medians/MAD, and bootstrap intervals. All Rayon/BLAS
thread counts are fixed to one. `T4A_BENCH_MAX_INPUT_BYTES` and
`T4A_BENCH_MAX_DENSE_BYTES` control fixture/oracle preflight; runner flags
`--max-rss-mib` and `--max-virtual-mib` separately control measured RSS and
`RLIMIT_AS`.

The required CPU lane uses tenferro's CPU backend. `benchmark_src` reports the
enabled backend features, which are empty except for `tenferro-cuda`; a binary
built before tensor4all-rs#1428 reports `tenferro-cpu-platform`, so the runner
rejects a pair that straddles that change. CUDA SRC is currently unsupported because the high-level SRC API does not
own an execution context and constructs CPU probes. Do not infer SRC support
from unrelated backend tests. On a CUDA host, verify the existing resident
TreeTN contraction lane separately:

```bash
cargo test --release -p tensor4all-treetn \
  --features tenferro-cuda --test integration -- --nocapture cuda_tree_contraction::
```

Two-site TreeTN DMRG against a Pauli Heisenberg Hamiltonian
`sum_(i,j in E) X_i X_j + Y_i Y_j + Z_i Z_j` on chain and star topologies.
The benchmark compresses the summed MPO before timing, uses the repository
ITensors-compatible relative discarded squared singular-value tail cutoff
`1e-12`, and performs one untimed DMRG warm-up per topology. It reports runtime
and accuracy against a small dense exact reference. The star case uses a leaf
DMRG root in both Rust and Julia because ITensorNetworks.jl requires a leaf root
when converting an `OpSum` to a TTN. The Rust benchmark runs all requested
sweeps, without sweep-to-sweep energy early stopping:

```bash
RAYON_NUM_THREADS=1 BLAS_NUM_THREADS=1 cargo run -p tensor4all-benchmarks --example benchmark_dmrg --release -- 8 4 3
```

Two-site TreeTN TDVP against the same Pauli Heisenberg Hamiltonian on chain and
star topologies. The benchmark evolves an alternating product state, uses
`order = 2`, `maxdim = 32`, ITensors-compatible relative discarded squared
singular-value tail cutoff `1e-12`, and a Hermitian Krylov exponential with
`krylovdim = 30` and `tol = 1e-12`. Both runners use the numeric cap `100`,
though Julia's KrylovKit `maxiter` and Rust's `max_time_splits` are different
control mechanisms. It performs one untimed TDVP warm-up per topology and
reports runtime plus L2 error against a small dense exact evolution reference:

```bash
RAYON_NUM_THREADS=1 BLAS_NUM_THREADS=1 cargo run -p tensor4all-benchmarks --example benchmark_tdvp --release -- 8 4 3 0.02
```

Append `all`, `chain`, or `star` to the Rust command to run both topologies or
only one topology in a fresh process.

Non-AD local tensor operations:

```bash
RAYON_NUM_THREADS=1 cargo run -p tensor4all-benchmarks --example benchmark_tensor_ops --release -- 20000 6 2 2 6
```

TensorTrain-level operations against ITensorMPS:

```bash
RAYON_NUM_THREADS=1 cargo run -p tensor4all-benchmarks --features itensorlike --example benchmark_tt_ops --release -- --L 32 --zipup-L 10 --chis 4,8,16,32,64
```

TreeTN-aware adaptive patching on a deterministic sum of randomly placed
anisotropic Gaussians, stored as a two-node chain `TreeTN` and patched with
`tensor4all-partitionedtreetn::add_with_patching` (the port of the removed
`tensor4all-partitionedtt` case). The benchmark compares the static sequential
split order against the exact child-parameter-gain ordering at the same global
relative tolerance and `max_bond_dim`; the CLI keeps the old `--rtol` meaning
through the ITensorMPS convention `cutoff = rtol^2` under the default volume
allocation. It reports patch count, total TreeTN parameter count, max patch
bond dimension, dense-reference relative error, and best elapsed time:

```bash
RAYON_NUM_THREADS=1 cargo run -p tensor4all-benchmarks --example benchmark_patching --release -- --x 24 --y 16 --components 10 --max-bond-dim 3 --rtol 1e-8 --repeats 3
```

ACI elementwise TT chi scaling:

```bash
RAYON_NUM_THREADS=1 cargo bench -p tensor4all-aci --bench elementwise_scaling -- --sample-size 10
```

For Julia parity runs, pin both sides to one thread:

```bash
RAYON_NUM_THREADS=1 BLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
cargo bench -p tensor4all-aci --bench elementwise_scaling -- --sample-size 10
```

ACI local-step bucket timing:

```bash
RAYON_NUM_THREADS=1 \
T4A_STEP_TIMING_REPEATS=50 T4A_STEP_TIMING_N_SITES=16 \
T4A_STEP_TIMING_FIXED_SWEEPS=3 \
T4A_STEP_TIMING_CHIS=16,32,64,128 \
cargo test --release -p tensor4all-aci \
  local_update_step_timing -- --ignored --nocapture
```

Optional long `chi = 32` case:

```bash
RAYON_NUM_THREADS=1 cargo bench -p tensor4all-aci --bench elementwise_scaling -- aci_elementwise_chi_scaling_long --sample-size 10
```

MatrixLUCI Hilbert step timing:

```bash
RAYON_NUM_THREADS=1 \
T4A_MATRIX_LUCI_REPEATS=20 T4A_MATRIX_LUCI_SIZES=16,32,64 \
cargo test --release -p tensor4all-core \
  matrix_luci_hilbert_timing -- --ignored --nocapture
```

MatrixLU standalone Hilbert timing:

```bash
env \
RAYON_NUM_THREADS=1 BLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
T4A_MATRIX_LU_REPEATS=20 T4A_MATRIX_LU_SIZES=16,32,64,128 \
cargo run --release -p tensor4all-benchmarks --example benchmark_matrix_lu
```

Save and load many TreeTNs in the `TreeTN` v1 and the packed HDF5 layout
(arguments: trees, nodes, bond dimension, runs, directory for the files):

```bash
HDF5_USE_FILE_LOCKING=FALSE RAYON_NUM_THREADS=1 \
cargo run --release -p tensor4all-benchmarks --features hdf5 \
  --example benchmark_packed_treetns -- 600 60 2 3
```

Inspect Julia-dumped local linsolve inputs:

```bash
cargo run -p tensor4all-benchmarks --features hdf5 --example inspect_mps_inputs --release -- benchmarks/results/local_linsolve_inputs_N38_b32_o32.h5
```

### Julia

```bash
cd external/ITensorMPS.jl
julia benchmark/benchmark_contract.jl
```

Projected local-operator apply:

```bash
BLAS_NUM_THREADS=1 julia --project=benchmarks/julia benchmarks/julia/benchmark_projected_apply.jl 38 32 32 3 0
```

Prepared local linsolve:

```bash
BLAS_NUM_THREADS=1 julia --project=benchmarks/julia benchmarks/julia/benchmark_local_linsolve.jl 38 32 32 1 1 10
```

ITensorNetworks.jl two-site DMRG parity benchmark on matching chain and star
Pauli Heisenberg Hamiltonians:

```bash
export T4A_ITENSORNETWORKS_PATH=/home/shinaoka/tensor4all/ITensor/ITensorNetworks.jl
export T4A_ITN_BENCH_PROJECT=/tmp/t4a-itensornetworks-bench
julia --project=$T4A_ITN_BENCH_PROJECT -e 'using Pkg; Pkg.develop(path=ENV["T4A_ITENSORNETWORKS_PATH"]); Pkg.add(["Graphs", "ITensors", "TensorOperations"]); Pkg.instantiate()'
BLAS_NUM_THREADS=1 julia --project=$T4A_ITN_BENCH_PROJECT \
  benchmarks/julia/benchmark_dmrg_itensornetworks.jl 8 4 3
```

The temporary project keeps the local ITensorNetworks.jl checkout clean while
loading `TensorOperations.jl` so ITensorNetworks.jl can choose optimized
contraction sequences. The Julia runner performs one untimed DMRG warm-up per
topology before recording timings, so reported times exclude Julia compilation
and ITensorNetworks.jl first-call setup. Both runners use `cutoff = 1e-12` as a
relative discarded squared singular-value tail cutoff.

ITensorNetworks.jl two-site TDVP parity benchmark on matching chain and star
Pauli Heisenberg Hamiltonians:

```bash
export T4A_ITENSORNETWORKS_PATH=/home/shinaoka/tensor4all/ITensor/ITensorNetworks.jl
export T4A_ITN_BENCH_PROJECT=/tmp/t4a-itensornetworks-bench
julia --project=$T4A_ITN_BENCH_PROJECT -e 'using Pkg; Pkg.develop(path=ENV["T4A_ITENSORNETWORKS_PATH"]); Pkg.add(["Graphs", "ITensors", "TensorOperations", "KrylovKit"]); Pkg.instantiate()'
BLAS_NUM_THREADS=1 julia --project=$T4A_ITN_BENCH_PROJECT \
  benchmarks/julia/benchmark_tdvp_itensornetworks.jl 8 4 3 0.02
```

The Julia TDVP runner performs one untimed warm-up per topology, so reported
times exclude Julia compilation, ITensorNetworks.jl first-call setup, and
KrylovKit initialization. It uses `exponentiate_solver` with `ishermitian =
true`, `krylovdim = 30`, `tol = 1e-12`, and `maxiter = 100`. The Julia runner
asserts that the benchmark's selected leaf root matches ITensorNetworks.jl's
default TDVP sweep root for the chain and star graphs.

Non-AD local tensor operations:

```bash
BLAS_NUM_THREADS=1 julia --project=benchmarks/julia benchmarks/julia/benchmark_tensor_ops.jl 20000 6 2 2 6
```

TensorTrain-level operations against tensor4all:

```bash
BLAS_NUM_THREADS=1 julia --project=benchmarks/julia benchmarks/julia/benchmark_tt_ops.jl --L 32 --zipup-L 10 --chis 4,8,16,32,64
```

ACI elementwise TT chi scaling:

```bash
BLAS_NUM_THREADS=1 julia --project=benchmarks/julia benchmarks/julia/benchmark_aci_elementwise.jl --chis 2,4,8,16
```

ACI local-step bucket timing:

```bash
JULIA_NUM_THREADS=1 BLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
T4A_STEP_TIMING_REPEATS=50 \
julia benchmarks/julia/benchmark_aci_local_steps.jl --sites 16 --fixed-sweeps 3 --chis 16,32,64,128
```

MatrixLUCI Hilbert step timing:

```bash
JULIA_NUM_THREADS=1 BLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
T4A_MATRIX_LUCI_REPEATS=20 \
julia benchmarks/julia/benchmark_matrix_luci.jl --sizes 16,32,64
```

MatrixLU standalone Hilbert timing:

```bash
JULIA_NUM_THREADS=1 BLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
T4A_MATRIX_LU_REPEATS=20 \
julia benchmarks/julia/benchmark_matrix_lu.jl --sizes 16,32,64,128
```

Dump local linsolve inputs as ITensorMPS-compatible HDF5:

```bash
BLAS_NUM_THREADS=1 julia --project=benchmarks/julia benchmarks/julia/dump_local_linsolve_inputs.jl benchmarks/results/local_linsolve_inputs_N38_b32_o32.h5 38 32 32
```

## Benchmark Details

Both benchmarks perform MPO-MPO contraction using zip-up algorithm:
- Length: 10 sites
- Physical dimension: 2 (input and output per site)
- Bond dimension: 50
- Max rank: 50
- Includes orthogonalization time in measurements

The projected local-operator apply benchmarks isolate the local matvec hot path
used by two-site TreeTN/ITensor-style local solves. The Rust source of truth is
`benchmarks/rust/benchmark_projected_apply.rs` (the `tensor4all-benchmarks`
example of the same name); the Julia counterpart is
`benchmarks/julia/benchmark_projected_apply.jl`.

The prepared local linsolve benchmarks construct the operator, right-hand side,
and initial state once, then time the local solve body. They also report local
GMRES/apply/RHS/factorization buckets. Use Julia `maxiter=1, krylovdim=10` as a
rough match to Rust's `krylov_maxiter=10` total-iteration cap; KrylovKit's
`maxiter=10, krylovdim=30` performs far more local operator applications.

The non-AD local tensor operation benchmarks isolate `inner`, `norm`, affine
addition, and explicit `conj`-then-contract on a small dense tensor. The default
shape `[6, 2, 2, 6]` mirrors the small two-site local tensors observed in the
QuanticsNEGF long-time local Krylov test, where dispatch/allocation overhead can
dominate floating-point work.

The TensorTrain-level operation benchmarks compare tensor4all's
`TensorTrain::inner`, strict direct-sum MPS addition, and prepared MPO×MPO zipup
contraction against ITensorMPS.jl. They use deterministic Complex64 fixtures and
print CSV-style rows with sample counts, min/median/mean/max milliseconds,
result max bond dimension, and a checksum. The Rust source of truth is
`benchmarks/rust/benchmark_tt_ops.rs`, the `tensor4all-benchmarks` example of
the same name; the Julia counterpart is
`benchmarks/julia/benchmark_tt_ops.jl`.

The ACI elementwise benchmarks compare `tensor4all_aci::elementwise_batched`
with upstream `AlternatingCrossInterpolation.jl` on deterministic two-input TT
multiplication. The scaling axis is `chi`/`χ`, the maximum TT bond dimension of
the inputs and initial guess. The default smoke run covers `chi = 2, 4, 8, 16`.
`chi = 32` is a longer optional Rust case available through the
`aci_elementwise_chi_scaling_long` Criterion filter, and Julia can run the same
long case with `--chis 2,4,8,16,32`.

The ACI local-step benchmark isolates the local update buckets inside
elementwise ACI. Use `T4A_STEP_TIMING_N_SITES=16` and fixed sweeps when checking
`chi <= 128`; the old default `L = 12` has a central exact-rank bound of only
`64` for `local_dim = 2`, so it clamps `chi = 128`.

The MatrixLUCI Hilbert benchmarks isolate the matrix cross-interpolation step
used inside ACI local updates. They print CSV-style timing buckets for rrLU
pivot selection and factor construction on deterministic Hilbert matrices, with
both left- and right-orthogonal variants. Keep these benchmarks out of normal
test runs by using the ignored Rust test and the standalone Julia script.

The MatrixLU standalone Hilbert benchmarks isolate `rrlu_mut` and `rrlu`
without MatrixLUCI factor wrappers. The Rust source of truth is
`benchmarks/rust/benchmark_matrix_lu.rs`, the `tensor4all-benchmarks` example
of the same name; the Julia counterpart is
`benchmarks/julia/benchmark_matrix_lu.jl`.

`dump_local_linsolve_inputs.jl` writes the prepared local operator as
`operator_as_mps`, plus `rhs` and `init`, in one HDF5 file. The operator is a
Julia `MPO` stored through the `MPS` schema by saving its site tensors as
`MPS([H[i] for i in 1:length(H)])`; Rust reads all three groups with
`tensor4all_hdf5::load_mps`.
