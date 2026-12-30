# One GEMM column per shared first-child prefix (#1962)

## Decisions

- **Deduplicate inside the branch kernels.** The first fold of a branch message
  depends on a point only through the site value and the first child's message.
  The kernels number the distinct first-child assignments of each site-value group
  and give the GEMM one column per distinct one. The assignment ids already exist,
  so no message values are compared.
- The later folds stay per point and the child order is unchanged. Moving the
  deduplication into the assignment-batch builder waits for a second user of it.

## Pre-registration of the performance experiment

Written before the paired run and not changed after it. The tables in #1971 up to
this commit came from separate exploratory runs against an older `main`. They
informed the choice of cases and thresholds below, and they are not evidence for
the decision. All numbers in the PR body will come from this one run.

**Revisions.** Baseline: `main` at `248be6aeebe0f7d0185e257aa27a6265810bc54f`
(includes #1970). Candidate: `962ddfb719585a51caf27f2b73d251623558dafb`, the branch
rebased onto that commit. Later commits of the PR add only this record, the
experiment files and the results.

**Benchmark source.** [`docs/experiments/issue-1962-shared-prefixes/`](../experiments/issue-1962-shared-prefixes/):
the reproducer of #1962 (`main.rs`, `reference.rs`), its lock file, the run script
`run.sh` and the script `report.py`, which applies the gates below. Both builds use
the same harness source and lock file. The log records the hash of each binary.

**Build.** Cargo `release` profile, rustc 1.99.1, no extra compiler flags. The GEMM
backend is the workspace's pure-Rust CPU backend; no external BLAS.

**Hardware and placement.** One AMD EPYC 7713P (64 cores, one thread per core, one
NUMA node), Linux 6.8, `acpi-cpufreq` with the `schedutil` governor, boost enabled.
Frequencies are not fixed; core 0's frequency is logged before every process. The
process is pinned to core 0 (1 thread) or cores 0–3 (4 threads), which share one L3.
The backend thread count and `RAYON_NUM_THREADS` are both set to that number.

**Cases.** `Complex64`, bonds 16, 64 and 128, on 1 and 4 threads. A new evaluator per
call, so caches start cold. 156 product cases:

| trees | points | calls | cases |
|---|---|---|---|
| comb, binary | 1e5 | flat: default options | 12 |
| comb, binary | 1e5 | flat: one batch for all points | 12 |
| comb, binary | 1e5 | flat: `max_batch_points` 4, 16, 64, 256, 1024, 4096, 16384, 65536 | 96 |
| comb, binary | 1e5 | candidates (`Pairs`): default options, one batch | 24 |
| hub: one branch node with two chains, no shared prefix | 1e4 | flat: default options, one batch | 12 |

36 control cases: the reference evaluator of #1962 (`ref`, `ref_fixed`,
`ref_noshare`) on the comb and binary trees. This PR does not change its code, so its
ratios show the noise of the comparison. The earlier table "together with #1961" is
dropped, because the baseline now contains that change.

**Repetition.** 10 rounds. In each round, and for each thread count, both builds run
as fresh processes one after the other; the build that goes first alternates between
rounds. A process times every case 3 times, reversing the order of the calls each
time. That gives 30 samples per case and build. No case or round is repeated, dropped
or replaced.

**Statistic.** Per round, the median of the 3 baseline times over the median of the 3
candidate times. The reported ratio is the median of the 10 round ratios, above 1
when the candidate is faster. Its 95 % interval is a percentile bootstrap over the
rounds (10000 resamples, fixed seed). Medians and quartiles of the 30 samples are
reported next to it.

**Gates.**

- Primary: binary tree, bond 128, 1 thread, flat, one batch. The lower end of the
  interval must be at least 1.3, and the case must be resolved (below).
- Non-regression, for each of the other 155 product cases: the upper end of the
  interval must be at least 0.95, so no case may be slower by more than 5 % beyond
  its noise. The 5 % floor over 155 cases is strict on purpose: the comb at bond 16
  with 16384 points per batch (0.93 in the exploratory runs) may fail it, and then
  the change is not promoted.
- Resolution: a case is resolved when the width of its interval is at most 20 % of its
  ratio. The others are listed as not resolved. That does not block promotion, except
  for the primary case, which must be resolved.
- Values: within a process, all calls agree to 1e-10 of max |f|.
- Correctness: the `tensor4all-treetn` tests and those of its dependents pass on the
  candidate.

**Host-noise and validity gates.** If one of these fails, the whole run is
`INCONCLUSIVE`, and only a complete new run can replace it.

- Before every process: at most 1.0 CPU busy over 2 s among cores 0–7, the cores that
  share the benchmark's L3 cache.
- Machine-wide 1-minute load: at most 6, before and after every process.
- The same governor and boost setting throughout.
- Control ratios: geometric mean within 0.97–1.03, each one within 0.85–1.15.
- All 11520 samples are present and every process succeeds.

**Outcome.** Validity gates are read first. If they pass and any other gate fails,
the change is not promoted. It is promoted only if all gates pass.

## Result of the registered run

The first run ([`superseded-run/`](../experiments/issue-1962-shared-prefixes/superseded-run/results.md)) is kept but is not evidence: its log has one load record per pair of processes, so the per-process gates are not evidenced for every process. A complete new run under the same registration supersedes it.

**Decision: promoted.** In the new run all validity gates and all other gates pass. It is
complete: 80 processes, each with one record before and one after it, and 11520 samples,
nothing repeated or dropped. Full results:
[`results.md`](../experiments/issue-1962-shared-prefixes/results.md), with the rows in
[`results.csv`](../experiments/issue-1962-shared-prefixes/results.csv) and the raw log in
[`run.log.gz`](../experiments/issue-1962-shared-prefixes/run.log.gz).

**Primary result.** Binary tree, bond 128, 1 thread, flat, one batch: 1.85 times
faster, 95 % interval 1.76–1.94 (required: lower end at least 1.3, width at most 20 %
of the ratio; measured width 10 %).

**Validity.** At most 0.73 CPU busy on cores 0–7 and a machine load of at most 5.53;
governor and boost unchanged. Control ratios: geometric mean 1.01, range 0.98–1.06.
Values agree to 2.9e-15 of max |f|. None of the other 155 product cases is slower
beyond the 5 % floor.

**Limitations.**

- Other activity on the machine raised the load to 3.5–5.5 for about ten minutes in
  rounds 4 and 5. This is within the registered limits, and those rounds are included.
- Default flat calls do not gain (ratios 0.97–1.02 on the comb and binary trees): their
  internal batches are too small to share prefixes. Flat calls gain from about 256
  points per batch, clearly from about 1000, and at bond 16 at most 3 % at any batch size.
- Six flat cases at default or small batches, five of them on the comb, have ratios of
  0.98–0.99 with an interval entirely below 1.
- Four cases are not resolved, among them the binary tree at bond 64 on 1 thread with
  one batch (1.23, interval 1.07–1.35). They support no claim.
- On the hub, where no prefix is shared, no cost is visible, but bond 16 on 4 threads
  with default options is not resolved (1.00, interval 0.82–1.08).
- One machine, `Complex64` and one GEMM backend. Frequencies were not fixed.
