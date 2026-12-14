# Level-zero lane scaling results (#1680)

The [protocol](protocol.md) was run on an AMD Ryzen 9 6900HX (8 cores, 16
logical CPUs), x86-64 Linux under WSL2. The release binary was confined to dedicated CPUs 8–15 with an 8 GiB cgroup cap. All CPU engines used one thread and the
thread environment was set as specified in the protocol. The
[measurement report](report.json) records `CLEAN`, zero OOM kills, 0% sampled
foreign CPU use on the measurement CPUs, and 0.22 busy CPUs elsewhere.
The [source and binary fingerprints](source-sha256.txt) identify the tested
worktree based on `5b392a54`.

The [complete observations](results.jsonl) contain all three rotated runs of
each case. Reports and the 16-leaf application count agreed across all runs;
separate regression tests compare tensors and floating-point report fields
bitwise. Medians in milliseconds and ratios of medians are:

| Bits per axis | 1 lane | 4 lanes | 8 lanes | 4 / 1 | 8 / 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 | 76.43 | 24.52 | 21.38 | 0.321 | 0.280 |
| 6 | 110.57 | 36.10 | 30.16 | 0.326 | 0.273 |

Both cases pass the predeclared 8-lane ratio threshold of 0.9. The 95% percentile
bootstrap intervals for the median paired 8/1 ratios, enumerating all 27
resamples of three paired repetitions, are [0.261, 0.284] and [0.252, 0.285],
respectively. Three repetitions are a very small sample: these intervals do not
characterize long-term host variability or other workloads.

These measurements use two interleaved axes, a synthetic rank-4 input, 16
leaves, and `output_depth = 0`. They establish scaling for the isolated leaf
phase plus front-end setup; they do not establish end-to-end scaling for the
larger Fermi-surface problem, a before/after regression against a separate base
binary, or later serial merge-refine levels.

An [initial complete run](initial-results.jsonl) and an
[intermediate complete run](intermediate-results.jsonl) are retained with their
[initial](initial-report.json) and [intermediate](intermediate-report.json)
`CLEAN` reports. The suite was rerun after extracting the replay and lane
routing code and again after applying the shared concurrency cap to uniform
leaf scheduling; the table uses the final build. Both earlier source states
were fingerprinted ([initial](initial-source-sha256.txt),
[intermediate](intermediate-source-sha256.txt)), but their full snapshots were
not retained, so the final run is the reproducible evidence for the current
implementation.
