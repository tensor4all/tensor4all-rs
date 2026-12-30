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

That second run ([`superseded-run-2/`](../experiments/issue-1962-shared-prefixes/superseded-run-2/results.md)) passed all gates, but for an earlier candidate and without a case of many physical values. The amendment below replaces it.

## Amendment of the registration

Written before the run it governs and not changed after it. The registration above stays
as history. It holds for the new run too, except for what is stated here.

**Reason.** The earlier candidate built a hash map and two vectors for every
physical-value group, also for a group of one point, which has nothing to share. The
hub has two physical values, so it does not show that cost. The new candidate does
not number single-point groups, and the other groups of a kernel call reuse one map and
two vectors.

**Revisions.** Baseline: unchanged, `248be6aeebe0f7d0185e257aa27a6265810bc54f`.
Candidate: `28836b359dda10e70bf5e91ebb63ca77a9066446`. Later commits of the PR add only
this record, the experiment files, the results and the numbers in the changelog
fragment.

**Added cases.** `spread16` and `spread64`: a root, one branch node below it whose site
has dimension 16 or 64, and two chains of 10 sites. The chains are short, so their
messages are soon cached and the branch node does most of the work. Consecutive points
take the branch values 0, 1, … in turn, so a batch with no more points than the site
dimension holds only single-point groups. Points with the same value have distinct first-chain assignments,
so no case shares a prefix. 1e4 points, `Complex64`, bonds 16, 64 and 128, 1 and 4
threads:

| calls | groups in a batch, dimension 16 | dimension 64 | cases |
|---|---|---|---|
| flat: `max_batch_points` 16 | 16 of one point | 16 of one point | 12 |
| flat: `max_batch_points` 64 | 16 of 4 points | 64 of one point | 12 |
| flat: one batch | 16 of 625 points | 64 of 156 or 157 points | 12 |
| flat: default options | set by the evaluator | set by the evaluator | 12 |

That makes 204 product cases and, as before, 36 control cases.

**Processes.** In every round, thread count and build, a third process times the two new
trees after the hub. This gives 120 timed processes, each with one host-state record
before and one after it, and 14400 samples. `report.py` requires all of them.

**Statistic and gates.** Unchanged: 10 rounds of 3 repetitions, the same ratio and
interval, the same validity gates, the same primary case and thresholds. The
non-regression gate now covers the other 203 product cases, with the same 5 % floor for
the new ones. The correctness gate applies to the new candidate and includes the new
tests of single-point groups.

## Result of the amended run

**Decision: promoted.** All validity gates and all other gates pass. The run is
complete: 120 processes, each with one record before and one after it, and 14400
samples, nothing repeated or dropped. Full results:
[`results.md`](../experiments/issue-1962-shared-prefixes/results.md), with the rows in
[`results.csv`](../experiments/issue-1962-shared-prefixes/results.csv) and the raw log in
[`run.log.gz`](../experiments/issue-1962-shared-prefixes/run.log.gz).

**Primary result.** Binary tree, bond 128, 1 thread, flat, one batch: 1.88 times
faster, 95 % interval 1.81–1.97 (required: lower end at least 1.3, width at most 20 %
of the ratio; measured width 8 %).

**Non-regression.** None of the other 203 product cases is slower beyond the 5 % floor.
The 48 added cases have ratios of 0.98–1.04; the lowest upper end is 1.00.

**Validity.** At most 0.17 CPU busy on cores 0–7 and a machine load of at most 3.13;
governor and boost unchanged. Control ratios: geometric mean 0.99, range 0.96–1.02.
Values agree to 2.9e-15 of max |f|.

**Limitations.**

- Default flat calls do not gain (ratios 1.00–1.02 on the comb and binary trees): their
  internal batches are too small to share prefixes. Flat calls gain from about 256
  points per batch, clearly from about 1000, and at bond 16 at most 2 % at any batch size.
- Nine cases are not resolved and support no claim: the comb at bond 64 and the binary
  tree at bond 16, both on 1 thread with one batch; the binary tree at bond 128 on 4
  threads with 4, 16, 64 and 256 points per batch; the hub at bond 16 on 4 threads (both calls); and
  one added case, dimension 64 at bond 64 on 1 thread with one batch (0.99, interval
  0.89–1.15).
- The four binary cases at bond 128 have ratios of 1.00–1.02 but intervals up to 2.3,
  because two of the ten candidate processes ran small batches up to 3.6 times faster.
  The reference evaluator was faster in the same two processes, so this is not a gain of
  the change. Its cause is not known.
- One machine, `Complex64` and one GEMM backend. Frequencies were not fixed.

**Validator tightened after the fourth review.** `report.py` counted three samples per
case, side and round, but did not check their repetition numbers or point counts. It now
requires the repetitions 0, 1 and 2, each once, at the registered point count, and
refuses a log with an unreadable or misplaced sample. `test_report.py` covers this with
altered copies of the log. The report was regenerated from the same log, without a new
run: all 4800 groups are complete, and no measured number changed.
