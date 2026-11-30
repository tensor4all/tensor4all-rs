# Ordinary test latency

## Decisions

- Keep ordinary tests deterministic and small without changing assertion
  tolerances. The project-first addition regression now pins the Volume and Norm
  cases that actually split and reach a discard-free leaf pass, rather than
  searching a parameter grid and conditionally asserting.
- Keep structural TreeACI oracle coverage in the ordinary suite, including
  scalar and multi-axis nodes, paths, branching, site-free nodes, both index
  orientations, both maps, and all four scalar kinds. Preserve the original
  multi-seed geometry sweep as heavy evidence.
- Use a low-degree asymmetric mixed polynomial for the ordinary three-dimensional
  QTT oracle, retaining all three core positions and all 512 grid points. Preserve
  the degree-15 exponential approximation as heavy evidence.
- Put the cache timing measurement and full tutorial runs in the heavy suite.
  The ordinary tutorial test independently verifies all four values of a small
  sine interpolation. The nightly selector also reaches private heavy unit-test
  modules, which need internal measurement helpers.
- The tiny GSE and coefficient-gradient fixtures remain unchanged. Profiling
  located their latency in the tenferro compiler: identity layout rewrites
  scanned the whole graph, and conjugation handling repeatedly allocated slot
  tables and copied shape metadata. The repair belongs in tenferro-rs
  (tensor4all/tenferro-rs#2678, with the matching Hataori pin in
  tensor4all/hataori-rs#52). The SDK pins first stayed at the revisions on
  `main`, so they would move only to commits on the upstream default branches.
  After both repairs merged, tenferro moved to `2bd44458` (the tenferro-rs#2678
  merge) and Hataori to `57d160a4` on its `main`, which pins the same tenferro
  revision, so one tenferro identity resolves. tenferro's own `main` was not
  used: Hataori does not pin it yet.
- The repaired tenferro revision also contains tenferro-rs#2725, which accepts
  rectangular input to the tenferro-backed full-pivot LU. That contract is
  accepted, not hidden: the backend and session tests that expected a
  non-square rejection now check the rectangular factor shapes and
  `P A Qᵀ = L U`, and the rejection path is covered by a rank-1 input. The
  colmat-backed capped LU and the full-pivot solve keep their own square
  checks.

## Verification conclusions and constraints

- Reduced TreeACI, QTT, project-first addition, and tutorial checks passed with
  existing numerical tolerances. Both preserved heavy tutorial runs also passed.
- Production negative controls were rejected: incorrect single-node batch
  packing by all four TreeACI dtypes, broadcasting the first refinement digit
  across QTT axes, splitting a truncated probe instead of the exact parent, and
  replacing the tutorial sine target with cosine. The split mutation reproduces
  the historical error of approximately `7.72e-5`.
- Independent fixture review found no actionable defects. The original broad
  oracle and exponential witnesses remain available to nightly execution.
- Before the pin bump, `Cargo.toml`, `Cargo.lock`, and the CUDA feature
  fixture lock were identical to `main`. On those pins, all 2,072 ordinary
  checks across the five affected crates passed in release mode.
- With the repaired pins, the GSE fixture runs in about 0.5 s and the
  coefficient-gradient solve in about 0.3 s. Before, they took 5.2 s and 1.35 s,
  measured in isolation on one macOS machine with the `ci` profile. Both
  fixtures and their assertions are unchanged. The only other lock change the
  bump brings is `t4a-cuda-kernels` 0.4, which the new tenferro GPU crate
  requires.
- The CUDA feature configuration, which builds the new GPU code and
  `t4a-cuda-kernels` 0.4, and the HDF5 crates were not built locally; hosted CI
  covers them.
- Strict local Clippy on Homebrew Rust 1.98 reports pre-existing
  `nonminimal_bool` diagnostics in unchanged core/treetn code. The focused
  changed-crate lint check passes with only that diagnostic allowed; no lint
  suppression was added to source.
- Local disk pressure required removing only task-owned completed validation
  artifacts; no other worktree's artifacts were removed.
