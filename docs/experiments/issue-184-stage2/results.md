# Level-wide Stage 2 pair pool: R12 measurement (tensor4all-meta#184)

## Configuration

- Source: commit `0d12b0fc` (branch `feat/184-level-wide-stage2-main`, on main
  `88152ba5`). Binary built with
  `cargo build --release --manifest-path benchmarks/rust/Cargo.toml --features fermi-lanes --example benchmark_fermi_lanes`.
- Fixture: the #1680 R=12, T=0.01 fixture (`benchmark_fermi_lanes prepare DIR 12 0.01`,
  272 patches), as in [`../issue-1680-fermi/protocol.md`](../issue-1680-fermi/protocol.md).
- Workload: the #1680 protocol: normalized two-axis forward QFT,
  `MergePolicy::Tolerance`, `rtol = 1e-4`, `OperatorApplication::Certified`
  with share 0.5 and a 512 MiB per-leaf limit, `max_parallel_leaf_applications`
  equal to the lane count, and `CpuEngine::serial()` lanes. The only addition is
  the optional `SPLIT_DEPTH` argument: `2` sets
  `output_split_depth = Some(2)` (the four-corner layout of #184); omitted,
  it is `None`.
- Every run used `ai-run measure --mem 8G` on CPUs 8–15 with the
  single-thread environment in [`run.sh`](run.sh), one run per configuration,
  in the order of the table. All six are `verdict=CLEAN`, exit 0. In the
  committed `*-report.json` files, local absolute paths in `cmd` were replaced by
  repository-relative ones and `cwd` was removed. Nothing else was edited.

The Isometric Level 0 of #184 is a separate change and is not used here, so
these numbers are not comparable with the Isometric R12/R14 tables in the
issue.

## Results

| Configuration | Lanes | Full QFT (s) | Level 0 QFT (s) | Later stages, estimated (s) | Peak memory (GiB) | Error / allowance |
|---|---:|---:|---:|---:|---:|---|
| Level 0 only (`frontend-leaf`) | 1 | 77.81 | 77.81 | — | 0.87 | 1.023866 / 2.301664 |
| Level 0 only (`frontend-leaf`) | 4 | 24.85 | 24.85 | — | 0.97 | 1.023866 / 2.301664 |
| `full`, split depth 2 | 1 | 559.11 | 77.81 | 481.30 | 3.34 | 2.266787 / 2.301664 |
| `full`, split depth 2 | 4 | 175.46 | 24.85 | 150.62 | 4.91 | 2.266787 / 2.301664 |
| `full`, split depth `None` | 1 | 484.31 | 77.81 | 406.50 | 2.93 | 2.170391 / 2.301664 |
| `full`, split depth `None` | 4 | 350.43 | 24.85 | 325.58 | 4.18 | 2.170391 / 2.301664 |

"Full QFT" is the runner's `qft_seconds`. "Later stages" is the full QFT minus
the separate Level-0-only run, an estimate rather than an internal timer.
Peak memory is the cgroup `mem_peak` of the whole process, including fixture
loading and signature writing.

## Interpretation

- Correctness gate: for each configuration, the 1- and 4-lane output signatures
  are byte-identical (SHA-256 in [`signatures-sha256.txt`](signatures-sha256.txt)),
  and every stdout field except `lanes` and `qft_seconds` is identical, including
  the full `MergeRefineReport` debug text and the error-bound bit patterns.
- With the four-corner layout (split depth 2), every level after Level 0 needs no
  adaptive probe, so all of them run in the pool. The later stages are 3.20x
  faster on four lanes (481.3 s to 150.6 s), and the full QFT is 3.19x faster.
  Peak memory rises from 3.34 to 4.91 GiB.
- With split depth `None`, the adaptive levels still run serially, and only the
  merge-only levels run in the pool. The later stages are 1.25x faster (406.5 s
  to 325.6 s); peak memory rises from 2.93 to 4.18 GiB.
- One run per configuration: these are single measurements, not confidence
  intervals. The two schedules produce different outputs: split depth 2 ends
  with 16 depth-two regions (max bond 151), while the adaptive schedule keeps
  one unsplit region (max bond 328). Their times are therefore not a
  like-for-like comparison of the pool. The four retained corners of #184 would
  additionally need an `output_regions` filter, which the runner does not set.
- R14 was not measured. The earlier Stage 2 experiment in #184 exceeded the
  15 GiB host budget at R14 with two and four lanes. The pool now honours
  `max_parallel_leaf_applications`, which bounds concurrent pair merges, but no
  R14 run has shown which bound fits.
