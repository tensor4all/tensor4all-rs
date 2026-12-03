# Structured contraction before/after `contract_structured` (#1380 PR 2)

## Protocol (fixed before the paired run)

- **Question.** Does moving the structured (diagonal / copy-tensor) contraction
  from `tensor4all-core` into `tensor4all-tensorbackend::contract_structured`
  keep every result bit for bit, and what does it do to the time per call?
- **Baseline.** `71c41b02` (= `origin/main` `1f84070d` plus the regression
  tests and this harness, no library change).
- **Candidate.** `0fabd283` (the refactor on top of the baseline).
- **Harness.** `benchmarks/rust/benchmark_structured_contraction.rs`, the same
  source in both builds. Release profile, `cargo build --locked --release -p
  tensor4all-benchmarks --example benchmark_structured_contraction`, each tree
  in its own target directory.
- **Cases.** The ten cases of the harness, all through the context-free
  `tensor4all_core::contract` (the global CPU context, serial by default):
  diagonal relabel, delta traces (n = 512 and 64), a mixed c64 x f64 weighted
  trace, a copy tensor into a site tensor, the n-ary U S V sandwich (f64 128,
  f64 32, c64 x f64 128), diagonal x diagonal, and a same-ID prime-level
  relabel. Values are seeded random numbers.
- **Run.** One paired experiment on a quiet machine: the whole job runs alone on
  a pinned set of measurement cores, with a contamination check over the run;
  `RAYON_NUM_THREADS=1`. The two binaries alternate, before / after, three
  rounds each (ABABAB), `15` samples per case per process; a sample times
  enough calls to last at least 2 ms after 20 warm-up calls.
- **Statistic.** Per case, the median per-call time of each process, then the
  median over the three rounds of each binary; the reported ratio is
  after / before.
- **Gates.** Primary (correctness): every case prints the same result digest
  (FNV-1a over the bits of the dense column-major result) in all six
  processes. The digest covers values only. Each record also prints the
  result dtype and dimensions, which match across all six processes too.
  Output index identity and order are not in the digest; they are pinned by
  `crates/tensor4all-core/tests/structured_contraction_regression.rs`, which
  compares indices and values exactly against the densified contraction and
  passes on both the baseline and the candidate commits. Validity: the contamination check must pass; a failed check makes
  the whole paired run inconclusive and it is repeated in full. Non-regression
  flag: a ratio above 1.05 is reported as a regression; nothing is dropped or
  re-run selectively.

## Results

Host: AMD Ryzen 9 6900HX (8 cores / 16 threads, WSL2), one thread, measurement
cores 8-15. The run passed the contamination check (`CLEAN`, 0.35 % foreign
CPU time on the measurement cores); see
[`run-metadata.json`](2026-12-03-structured-contraction-1380/run-metadata.json).
Raw per-process output: `2026-12-03-structured-contraction-1380/{before,after}-r{1,2,3}.jsonl`.

| Case | Result dtype | Digest (all 6 runs) | Before median (us) | After median (us) | After / before |
|---|---|---|---:|---:|---:|
| `diag_relabel_f64_256x256` | f64 | `d8167d4bd6e49cae` identical | 24.85 | 24.00 | 0.966 |
| `delta_trace_f64_512` | f64 | `945d2560e112c409` identical | 400.82 | 48.72 | 0.122 |
| `delta_trace_f64_64` | f64 | `17d7feaeb40c922d` identical | 64.92 | 9.61 | 0.148 |
| `weighted_trace_c64xf64_512` | c64 | `31a931e9755142ab` identical | 441.02 | 110.78 | 0.251 |
| `copy3_site_f64_16x32x32` | f64 | `2e02692594a13f3b` identical | 23.25 | 23.48 | 1.010 |
| `usv_f64_128` | f64 | `bc9c179cd471c836` identical | 80.63 | 80.73 | 1.001 |
| `usv_c64xf64_128` | c64 | `008c60533fd29895` identical | 415.45 | 329.36 | 0.793 |
| `usv_f64_32` | f64 | `1f4dbded89a3e2b1` identical | 10.83 | 11.28 | 1.041 |
| `diag_diag_f64_1024` | f64 | `689538511ce4f7d7` identical | 6.71 | 6.68 | 0.996 |
| `prime_relabel_c64_256` | c64 | `6e233f0aa20591e8` identical | 97.64 | 39.03 | 0.400 |

- **Primary gate: pass.** Every case printed the same digest in all six
  processes, so the candidate returns the baseline's results bit for bit,
  including the mixed `c64 x f64` cases whose kernel route changed.
- **Non-regression flag: none.** The largest ratio is `usv_f64_32` at 1.041,
  below the 1.05 flag; the same-dtype cases without a diagonal extraction run
  the same kernel and sit within about 4 % of 1.
- **Where time went down.** Cases with a payload diagonal (the traces) no
  longer duplicate the payload and compile a graph to extract it, and mixed
  dtypes widen once and run the cached concrete plan instead of a compiled
  graph with `Convert` nodes.
- **Limits.** One host, one thread, one paired run of short samples; the
  ratios near 1 are within run-to-run noise and support "no regression", not a
  speed-up.
