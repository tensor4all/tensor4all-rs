# Isometric Level-0 follow-up (#1680, #184)

This follow-up records the accepted Isometric zip-up + Fit measurements for
the two requested operating points. The complete measurement report and
discussion are in [tensor4all-meta#184, comment 7614687295](https://github.com/tensor4all/tensor4all-meta/issues/184#issuecomment-7614687295);
the maintainer's confirmation and scope notes are in
[comment 7611095883](https://github.com/tensor4all/tensor4all-meta/issues/184#issuecomment-7611095883).
All four full-schedule `ai-run measure` runs and their separate Level-0 runs
were reported `verdict=CLEAN`, exit 0. These are single runs, not medians.

## Configuration and scope

The isolated experiment used a 2D Fermi-surface fixture, `SqrtEdgesWithRetry`,
`output_split_depth = 2` (four retained origin corners), Isometric zip-up plus
Fit with initial bond cap 8, `leaf_share = 0.50`, and an MPO `max_bond_dim` cap
of 100. Every lane used `CpuEngine::serial()` with the single-thread environment
variables. R12 used an 8 GiB measurement cap; R14 used 15 GiB.

This prototype also includes the **level-wide Stage 2 sibling-pair pool**. That
pool is a separate follow-up PR, as requested in #184, and is not included in
#1689. The measurements below therefore show the combined prototype's
Level-0 and Stage 2 behavior; the full-schedule speedups are not attributable
to #1689's Level-0-only parallelism. The Isometric path is also experimental
evidence, not a change to the library default in #1689.

## Full schedules

`Full wall` is the enclosing process measurement; `Full QFT` is the
benchmark's timer. `Level 0` is a separate leaf-only run at the same lane
count. `Stage 2` is the sum of instrumented per-level timers in the full run.
Consequently, the separate Level-0 and Stage-2 values need not sum to the full
QFT timer.

| R, T | Lanes | Full wall (QFT timer), s | Level 0 wall (QFT timer), s | Stage 2, s | Peak RSS, GiB | `max_transient_bond_dim` / `max_bond_dim` | Error / allowance |
|---|---:|---:|---:|---:|---:|---:|---:|
| 12, 0.01 | 1 | 334.04 (330.075) | 68.64 (64.019) | 262.428 | 3.245 | 253 / 62 | 2.271781 / 2.301664 |
| 12, 0.01 | 4 | 111.97 (108.040) | 24.74 (19.632) | 82.851 | 3.842 | 253 / 62 | 2.271781 / 2.301664 |
| 14, 0.003 | 1 | 1,926.83 (1,915.066) | 217.80 (202.556) | 1,681.452 | 11.045 | 549 / 187 | 17.750186 / 18.360864 |
| 14, 0.003 | 4 | 636.75 (624.910) | 83.00 (65.504) | 529.078 | 13.014 | 549 / 187 | 17.750186 / 18.360864 |

Stage 2 by level (seconds; levels after 8 took less than 0.001 s each):

| Level | R12, 1 lane | R12, 4 lanes | R14, 1 lane | R14, 4 lanes |
|---:|---:|---:|---:|---:|
| 1 | 130.790 | 41.417 | 597.965 | 183.175 |
| 2 | 61.316 | 19.461 | 347.781 | 109.168 |
| 3 | 19.824 | 6.392 | 149.787 | 45.823 |
| 4 | 16.495 | 5.098 | 151.719 | 50.119 |
| 5 | 14.483 | 4.474 | 152.372 | 48.896 |
| 6 | 17.228 | 5.294 | 130.663 | 42.189 |
| 7 | 2.291 | 0.713 | 130.653 | 41.888 |
| 8 | <0.001 | <0.001 | 20.510 | 7.815 |

For 1 to 4 lanes, full-QFT time fell by 3.05x at R12 and 3.06x at R14;
Stage 2 fell by 3.17x and 3.18x. Peak RSS increased from 3.245 to 3.842 GiB
at R12 and from 11.045 to 13.014 GiB at R14. No 8-lane run was made.

## Correctness and numerical limits

The 1- and 4-lane output signatures match byte-for-byte, and normalized
structured numerical reports match after excluding lane, timing, and debug
fields:

- R12 SHA-256: `64e1a87b361752c557e427b1b89c045b9c8b0320d8c3bc135468b8f35926bed5`
- R14 SHA-256: `bedcabe814a8815a82771b8bc54c1f0bebcfd78de254afbb505a7162d8ea7704`

The full reported error is within the global allowance at both points. At R14,
the aggregate Isometric application error is `4.703251 = 1.118786 + 3.584465`;
the two axis-specific allowances are `4.590216` and `8.061646`, so each axis
passes its own allowance. The earlier `5.070508` figure was likewise a sum of
two per-axis errors, not a value compared against either one of those
allowances.

With cap 100, the MPO's maximum per-axis bond was 14 at R12 and 13 at R14;
cap 16 produced the same dimensions, while cap 12 bound at 12. On four seeded
complex TT probes, the maximum sampled relative squared-norm defect was
`7.33e-15` (R12) and `7.11e-15` (R14). The full operator defect was not
computed, and these samples are not a worst-case bound. The schedule error
bound therefore still excludes a certified MPO-defect contribution. These
measurements support Isometric Level 0 at the two measured points; they do not
resolve the tighter-tolerance error floor or justify changing a library
default. The MPO default change requested in the latest #184 discussion is a
separate PR.
