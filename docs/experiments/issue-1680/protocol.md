# Level-zero lane scaling protocol (#1680)

The baseline is `origin/main` at `5b392a54`; the candidate is the worktree diff
on that commit, fingerprinted alongside the results. Compare the candidate's
single-lane serial delegation with its 4- and 8-lane paths in the same release
binary. This measures scaling of the new route, not a before/after regression
against a separate baseline build.

The workload is a deterministic complex chain with bond dimension 4, cut into
16 dyadic patches. Use normalized two-axis Fourier operators, certified leaf
application (share 0.5, relative allowance 0.01, 256 MiB estimated workspace
limit per leaf), and output depth zero to isolate leaf work while including
front-end setup. Run both interleaved two-axis shapes, 5 and 6 bits per axis.
This synthetic case does not claim to reproduce the Fermi-surface workload in
#1680, and depth zero does not measure later merge-refine levels.

Build `benchmark_leaf_lanes` in the release profile before measurement. Each
case executes three repetitions in rotated 1/4/8-lane order; compare medians.
Every lane uses `CpuEngine::serial()`. Run the completed binary through
an isolated 8 GiB cgroup on eight dedicated measurement CPUs (8–15), with
`RAYON_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`,
`MKL_NUM_THREADS=1`, and `BLAS_NUM_THREADS=1`. Keep all measurements and the
measurement JSON report together. Check the report for `verdict=CLEAN`; a
contaminated run invalidates the entire suite and is rerun in full.

The numerical gate is identical report fields and the expected leaf count in
every run; separate focused tests verify bitwise output tensors. A scaling claim
requires both cases to have an 8-lane/1-lane median ratio below 0.9 and no failed
numerical checks. A slower or inconclusive result remains visible and is not
recast as a success. No threshold is imposed on the 4-lane case; it is retained
to show the scaling trend.
