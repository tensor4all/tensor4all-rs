# Candidate waves on the R=12 Fermi-surface case (#1497)

Effect of [region-ordered candidate waves](../../design/merge-refine-parallel-execution.md#region-ordered-candidate-waves)
on one full patched Fourier transform with adaptive output splitting.

## Configuration

- Versions: `main` at `6fc02306` and this change at `693ae2f7`. Binaries built
  with `cargo build --release --manifest-path benchmarks/rust/Cargo.toml --features fermi-lanes --example benchmark_fermi_lanes`.
- Workload: the R=12, T=0.01 fixture with 272 patches and the protocol of
  [issue-184-stage2](../issue-184-stage2/results.md), `bench FIXTURE LANES full`, with no
  `SPLIT_DEPTH`. Every level chooses its output split adaptively.
- Every run used `ai-run measure --mem 10G` on CPUs 8–15 with one thread per lane.
  All six are `verdict=CLEAN`, exit 0, one run per row. In the committed
  `*-report.json` files local paths in `cmd` and the labels were replaced and
  `cwd` was removed.

## Results

| Version | Lanes | Full QFT (s) | Peak memory (GiB) |
|---|---:|---:|---:|
| main | 1 | 476.34 | 2.92 |
| waves | 1 | 481.74 | 2.88 |
| main | 4 | 348.20 | 3.95 |
| waves | 4 | 268.75 | 4.58 |

On four lanes the transform is 1.30x faster and the peak memory is 0.63 GiB
higher. One lane prepares no waves. Its 1% difference is within what single runs can
show.

The time per level comes from two more builds of the same versions that print the
elapsed time of each level and of each long merge job. That instrumentation is not
part of this change. Four lanes:

| Level | Merges | Transient bond | main (s) | waves (s) |
|---:|---:|---:|---:|---:|
| 1 | 660 | 170 | 110.03 | 33.90 |
| 2 | 65 | 371 | 19.08 | 18.78 |
| 3 | 34 | 511 | 32.79 | 31.48 |
| 4 | 16 | 603 | 40.34 | 38.83 |
| 5 | 12 | 603 | 41.85 | 40.31 |
| 6 | 10 | 675 | 60.74 | 58.11 |
| 7 | 2 | 675 | 19.25 | 18.17 |
| Full QFT | | | 349.77 | 264.75 |

Merges count every candidate of the level. The transient bond is the maximum up to
that level. Levels 8 to 12 have one item and take no time.

## Interpretation

- **Correctness.** All six runs write the same output signature (SHA-256
  `e3b23c4ec25a93a23a8c29c1a2d09f7bb540cd416e64da4f10e6d71bbc54b7bc`),
  and every field of the result line except `lanes` and `qft_seconds` is identical,
  including the full report. No term is dropped in this case, so it does not
  exercise the `dropped_error` order; the unit tests do.
- **Where the gain is.** The region stops refining at level 1, so level 1 is the only
  level with adaptive probes. It is 3.2x faster. The later levels already ran in the
  level-wide pool.
- **What remains.** Levels 5 to 7 take 117 s of the 265 s. Their merge jobs longer
  than 0.5 s sum to 133 s, so they hardly overlap. Few input parents are left, and
  the siblings of one parent are added one after another. A different order of
  that sum would change the truncations and the result.
- **Limits.** One workload with one spectator cell, one run per row. A case whose
  regions keep refining at deeper levels was not measured.
