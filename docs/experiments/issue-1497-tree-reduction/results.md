# Tree-shaped sibling reduction on the R=12 Fermi-surface case (#1497)

Would adding the siblings of one input parent as a balanced tree shorten the deep
merge-only levels? Measured on one full patched Fourier transform, then **dropped**
([decision](https://github.com/tensor4all/tensor4all-rs/issues/1497#issuecomment-7750253218)).
The code is not merged. It is kept here as [`tree-reduction.patch`](tree-reduction.patch).

## What was measured

`tree-reduction.patch` (against `main` at `1eb0185b`) adds an option
`MergeRefineOptions::reduction_order`.

- **`Sequential`** is the default and today's order: `((c0 + c1) + c2) + c3`. A parent
  with `n` siblings takes `n - 1` rounds on lanes, because each addition waits for
  the previous one.
- **`Tree`** adds neighbouring siblings in pairs, then neighbouring pair sums, and
  carries an odd last one to the next round: `(c0 + c1) + (c2 + c3)`. A parent takes
  `ceil(log2 n)` rounds. It needs `MergePolicy::Tolerance`.

In the patch, the serial schedule and the lane pool perform the same additions in
the same order, so a Tree result does not depend on the lane count. Its unit and
integration tests pass. Because every addition is compressed within its share,
Tree truncates differently from Sequential: the two agree within the tolerance, not
bit for bit.

## Configuration

- Workload: the R=12, T=0.01 fixture with 272 patches and the protocol of
  [issue-1497-candidate-waves](../issue-1497-candidate-waves/results.md):
  `bench FIXTURE LANES full`, certified application, no `SPLIT_DEPTH`.
  `--tree` selects `ReductionOrder::Tree`.
- Binaries built from the patch at `c5ff1dcc` (`1eb0185b` plus the patch), with
  `cargo build --release --manifest-path benchmarks/rust/Cargo.toml --features fermi-lanes --example benchmark_fermi_lanes`
  and `RUSTFLAGS` unset. The Sequential rows run the same binary without `--tree`.
  That path is today's code, and its output signature equals the one recorded for
  `main` in `issue-1497-candidate-waves`.
- Every run used `ai-run measure --mem 10G` on CPUs 8–15 with one thread per lane.
  All six runs are `verdict=CLEAN`, exit 0, one run per row. In the committed
  `*-report.json` files, local paths in `cmd` and the labels were replaced and
  `cwd` was removed.

## Results

| Order | Lanes | Full QFT (s) | Peak memory (GiB) | `error_bound` | Compressions |
|---|---:|---:|---:|---:|---:|
| Sequential | 4 | 263.36 | 4.48 | 2.1704 | 799 |
| Tree | 4 | 255.63 | 4.75 | 2.1550 | 799 |
| Sequential | 1 | 470.02 | 2.95 | 2.1704 | 799 |
| Tree | 1 | 481.05 | 3.19 | 2.1550 | 799 |

The allowance (`absolute_tolerance`) is 2.3017 in every run. Compressions is the
transform's total, `MergeRefineReport::compressions` (660 of them at level 1).
Tree is 2.9% faster on four lanes and 2.3% slower on one lane, with 0.24–0.27 GiB
more peak memory.

Within each order, both lane counts write the same output signature:

- Sequential: `e3b23c4ec25a93a23a8c29c1a2d09f7bb540cd416e64da4f10e6d71bbc54b7bc`
- Tree: `f3d8fb73f3dc38df9a27f76b21727d7a04ba138b210989b0575d1c4d0af9a3ce`

## Time per level

Two more runs on four lanes print the wall time of every lane-pool round and of
every job in it. The instrumentation is [`profiling-sequential.patch`](profiling-sequential.patch)
(against `1eb0185b`) and [`profiling-tree.patch`](profiling-tree.patch) (against
`1eb0185b` with `tree-reduction.patch` applied, the tree being `c5ff1dcc`), and it is
not part of any change. Full QFT in these runs: 262.05 s Sequential and
254.35 s Tree. Level 1 is the adaptive level (two candidate calls). The other levels
have one output region and one large input parent.

| Level | Siblings of the large parent | Rounds Seq / Tree | Seq (s) | Tree (s) | Longest job per round, Seq (s) | Longest job per round, Tree (s) |
|---:|---:|---:|---:|---:|---|---|
| 1 | 2 | 1 / 1 | 32.9 | 32.8 | 0.8 | 0.7 |
| 2 | 4 | 3 / 2 | 18.6 | 18.2 | 3.6, 2.9, 3.8 | 4.1, 4.8 |
| 3 | 5 | 4 / 3 | 31.2 | 28.8 | 6.0, 5.4, 6.3, 7.2 | 6.3, 7.6, 7.7 |
| 4 | 5 | 4 / 3 | 38.5 | 34.2 | 10.1, 8.5, 9.3, 10.6 | 11.0, 11.0, 11.8 |
| 5 | 5 | 4 / 3 | 39.8 | 36.3 | 9.8, 10.0, 10.1, 9.9 | 12.0, 13.1, 11.3 |
| 6 | 7 | 6 / 3 | 57.6 | 54.4 | 13.3, 8.2, 6.7, 13.1, 8.5, 7.8 | 14.5, 8.9, **31.1** |
| 7 | 3 | 2 / 2 | 18.3 | 24.4 | 11.0, 7.3 | 17.1, 7.3 |
| 1–7 | | | 236.9 | 229.1 | | |

Levels 8 to 12 have one item and take no time.

## Interpretation

- **Fewer rounds, longer rounds.** Tree removes one round per level at levels 2–5
  and three at level 6, but
  each round is as long as its longest job, and that job is the large parent's.
  In Sequential each round adds one sibling to the growing sum. In Tree, later
  rounds add two partial sums that each carry several siblings. Compressing a sum
  costs roughly the cube of its bond dimension. At level 6 the last Tree round adds
  two halves of the seven siblings and takes 31.1 s alone, while three lanes are
  idle. Level 6 saves only 3.2 s of 57.6 s.
- **Level 7 is slower.** Both orders take two rounds there, but the first Tree job
  takes 17.1 s instead of 11.0 s. Its inputs are the outputs of a different level-6
  sum, truncated differently; their bond dimensions were not recorded.
- **One lane.** With one lane there is no parallel round to gain, and the larger
  operands only cost time: 2.3% slower.
- **The critical path is one merge job.** At the deep levels one job, the large
  parent's last addition, sets the time of the round. Shortening it needs that job
  to use several threads, which is a separate design question (#1497 keeps
  `ensure_serial_cpu_lanes` unchanged).
- **Limits.** One workload with one spectator cell, one run per row. The per-level
  rows come from single instrumented runs.
