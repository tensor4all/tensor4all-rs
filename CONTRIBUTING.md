<!-- unified contribution policy: ../../docs/contributing/rust-repositories.md in tensor4all/tensor4all-meta -->
# Contributing to tensor4all-rs

Thank you for contributing. tensor4all-rs is in early development: public APIs may change, and fixes should remove obsolete paths rather than add compatibility shims.

## Start with an issue

Use the repository issue forms so the scope and acceptance criteria are visible before substantial work begins:

- [Bug report](https://github.com/tensor4all/tensor4all-rs/issues/new?template=bug_report.yml): include a minimal reproducer, expected behavior, Rust version, and platform when relevant.
- [Feature request](https://github.com/tensor4all/tensor4all-rs/issues/new?template=feature_request.yml): explain the use case, proposed behavior, and acceptance criteria. Link the related Tensor4all.jl issue for cross-repository work.

Small documentation and typo fixes may go directly to a pull request. For nontrivial, public-API, numerical, performance, or cross-crate changes, comment on the issue before implementation so maintainers can confirm the scope and dependency boundary.

## Prepare the change

1. Branch from the current `origin/main`.
2. Read [`AGENTS.md`](AGENTS.md), [`REPOSITORY_RULES.md`](REPOSITORY_RULES.md), and the relevant [architecture guide](docs/book/src/architecture.md).
3. Keep source code and documentation in English.
4. Add the smallest test that would fail without the change. Numerical tests must check a meaningful value, identity, residual, or reconstruction error rather than only shapes or finiteness.
5. Update rustdoc, guides, examples, and generated/public API claims affected by the change.
6. Follow the shared Work Logs And Design Records policy and the [local format](docs/worklogs/README.md) when a decision record is needed; small fixes and AI assistance alone do not require one.

### CI time budget and heavy tests

The standard pipeline (`CI_rs`) is declared to stay fast, and it carries one total
budget plus per-test limits:

- **40 minutes for the whole workflow.** The required `rollup-rs` gate measures the
  span from the run's first job start to its last job completion and fails above it,
  printing the per-job elapsed times. This gates completion; it does not cancel the
  run, and the gate's own scheduling wait is not charged to the pipeline.
- **5 minutes of suite execution** (`--budget-seconds 300`) in the test jobs, so a
  single test that makes the suite slower than that fails the job that ran it.
- **235 s of compile time** (`--compile-budget-seconds 235`) in the PR `Test`
  job, so a change that makes the job compile longer than its calibrated budget
  fails the job that ran it. Calibrated from the `Test` job's
  `build_finished_seconds` on the `ci-pr` runs after #2008: 169.7 s (run
  52755283676), 180.3 s (run 52767110424) and 171.3 s (run 52775165331); the
  slowest 180.3 s plus 30 % is 234.4 s, rounded up to 235 s. The compile-time
  budget is advisory (a warning, not a failure) when the Cargo cache has no hits
  (no `Fresh` lines) or when `Cargo.lock` differs from the pull request's base
  revision, because a cold or dependency-changing build is not a regression of
  our code; with a warm cache the 235 s limit still fails the job.
- **45 s per test in the PR `Test` job, 2 s per test in the optimized Linux
  nightly suite, and 30 s per heavy test** on the CI runner. The PR job runs the
  `ci-pr` profile (workspace crates at opt-level 0), so its limit is calibrated
  from the ten slowest tests there (slowest 30.6 s on run 52736560537 and 16.5 s
  on run 52731436078; runner CPU variance between AMD EPYC 9V45 and 7763,
  measured in those runs); the optimized `linux-nightly` job keeps the 2 s limit.
  `scripts/ci-build-diagnostics.py --test-limit-seconds` prints the
  ten slowest tests, requires a written `--slow-test-reason` next to the command
  for a test above the limit, and fails a test above twice the limit.

Do not raise these numbers to accommodate a slow test or a slow build. A test
that needs more is a heavy test:

- keep it in `tests/heavy_*.rs`, declared as a module in that package's
  `tests/main.rs` integration target, in a `heavy_*` submodule of an existing
  integration test when it needs that target's helpers, or in a private
  `heavy_*` unit-test module when it needs internal helpers, and mark it
  `#[ignore = "heavy: runs in the scheduled heavy-tests workflow (see CONTRIBUTING.md)"]`;
- [`.github/workflows/heavy-tests.yml`](.github/workflows/heavy-tests.yml) runs those
  tests nightly (`-E 'test(/(^|::)heavy_/)' --run-ignored ignored-only`), builds every
  target for the compile check, and opens or updates a `ci-nightly` issue when it fails.

What runs where (#1486): the full `CI_rs` pipeline runs on pull requests. A push to
`main` does not run it again: the pull request that produced the commit already ran
the checks, and branches are not required to be up to date, so a scheduled `CI_rs`
run on `main` (22:00 UTC) is the rolling safety net that re-checks the current tree
and refreshes the kache snapshot. That scheduled run and a manual dispatch also run
the rustdoc and mdBook examples; a push to `develop` only builds the libraries that
keep the `Doctests` cache warm. `Deploy Documentation` runs only when a push to
`main` touches a path the published site is built from, and it does not re-run the
examples. Only `main` saves the kache and Cargo caches; pull requests and both
`CI_rs` jobs restore from `main`'s newest kache snapshot.

Non-default feature configurations (system BLAS, provider injection, MPI,
diagnostics, HDF5 runtime loading, CUDA) cannot share the default build, so they
run in [`.github/workflows/feature-matrix.yml`](.github/workflows/feature-matrix.yml)
nightly, also outside this budget and with its own bound per configuration. See
[Supported feature configurations](#supported-feature-configurations) for the
declared matrix.

Run the heavy suite locally with:

```bash
cargo build --locked --profile ci --workspace --all-targets
cargo nextest run --locked --cargo-profile ci --workspace \
    --run-ignored ignored-only -E 'test(/(^|::)heavy_/)'
```

Example and bench targets stay out of the default suite for the same reason: they add
no test execution but roughly a quarter of its compile CPU. `cargo clippy --workspace
--all-targets` keeps them compiling on every pull request, and the nightly workflow
builds them. The cross-repository policy is the shared `CI Total Time Budget` rule
(`rules/common/docs-and-tests.md`); local validation is unchanged, see the
[local validation table](#validate-locally).

### API naming

Follow the repository vocabulary documented in the [architecture guide](docs/book/src/architecture.md#vocabulary-conventions):

- unsuffixed method for the ordinary operation;
- `_mut` for in-place mutation;
- `_into` when consuming `self`;
- `_batched` for batched input;
- `_owned` only when input ownership enables a distinct optimization.

Use `max_bond_dim: Option<usize>` for bond caps and `SvdTruncationPolicy` for SVD truncation. Dense flat buffers are column-major. Do not add scalar-specific Rust entry points when a generic API works; scalar-specific names belong at the C FFI boundary (paused, see tensor4all-rs#1994).

## Changelog entries

`CHANGELOG.md` is what a user reads before upgrading, so a pull request that changes
user-visible behavior, public API, diagnostics, or performance adds an entry. Do not edit
`CHANGELOG.md` for it: every PR inserting at the same place made the file conflict on
nearly every merge. Add one fragment file instead (#1503):

```text
changelog.d/<PR-number>-<kind>.md
```

- **`<PR-number>`** is this pull request's number. Open the PR first, then add the file.
  A second entry for the same PR and kind is `<PR-number>-<kind>-2.md` (`-3`, ...; never `-1`).
- **`<kind>`** picks the section: `behavior` (Behavior changes), `added` (Added),
  `breaking` (Breaking Rust API changes), `diagnostics` (Diagnostics), `performance`
  (Performance), or `fixed` (Fixed). A new heading is a separate decision, not a new kind —
  and a heading that already exists in `CHANGELOG.md` is not new, so add it to `KINDS` and to
  this list rather than inventing a section.
- **The body is one entry**, in the prose style of `CHANGELOG.md`: a single `- ` bullet,
  continuation lines indented two spaces, no headings. It describes the change for a *user*
  upgrading (what now behaves differently, what to do about it), not the diff.

```markdown
- `tensor4all-treeaci`: `TreeAciError::RollbackFailed { error, rollback }` (#1464).
  When a step fails and undoing its partial state fails too, the step's own error
  is returned in `error`; before, the rollback error replaced it.
```

`python3 scripts/changelog_fragments.py check --base origin/main --pr <N>` runs what CI
runs: it fails an unknown kind, a missing or mismatched PR number, an empty body, more than
one entry in a file, any `## Unreleased` section in `CHANGELOG.md`, and any other direct edit of
`CHANGELOG.md` (only a release, which consumes fragments, changes it).

At release, `python3 scripts/changelog_fragments.py release <version>` concatenates the
fragments into a `## <version>` section (grouped by kind, newest PR first) and deletes them.
`changelog.d/legacy-order.txt` pins the order of the entries migrated from the old
`## Unreleased` section for that first release and is deleted with them; it may only lose
entries. Migrated fragments keep the number cited in their original commit subject (often the
issue), so the PR-number match does not apply to them. A fragment ending in
a blank line keeps it; only migrated entries need that.

## Validate locally

Choose checks by the changed surface and risk, rather than duplicating hosted
CI before every push. Ordinary local checks use non-release profiles; the
existing `debug = 0` settings remain unchanged.

| Change | Local validation before pushing |
|--------|---------------------------------|
| Crate-local code | Formatting, focused changed-crate regression tests (or `cargo check` for compile-only changes), changed-crate Clippy, and relevant deterministic scripts. |
| Documentation/API | For prose only, check links and consistency. For changed examples/APIs, run affected crate doctests and rustdoc; run `./scripts/test-mdbook.sh` when guide snippets or their APIs change. |
| Cross-crate, manifests, dependencies, features | Expand checks to affected dependents and feature configurations; use the full workspace when the impact is workspace-wide or uncertain. Run boundary checks for dependency changes. |
| Numerical, FFI, unsafe, optimization-sensitive code | Run focused numerical/boundary regressions and relevant audits; include release tests where optimized behavior matters (including unsafe changes), and benchmarks for performance claims. |
| CI/helpers | Run the changed helper's tests and relevant deterministic checks; reproduce affected jobs as needed. Unknown changes use the conservative code-change tier. |
| Release preparation or hosted-CI failure reproduction | Run the applicable release gates or failing job commands; full local CI-equivalent validation is appropriate for broad failures or explicit maintainer requests. Publication remains human-only. |

Typical crate-local commands (replace the placeholders):

```bash
cargo fmt --all -- --check
cargo test -p <changed-crate> <test_filter>
cargo clippy -p <changed-crate> --all-targets -- -D warnings -D clippy::missing_errors_doc -D clippy::missing_panics_doc
```

Use `cargo test`, not Nextest, for HDF5 tests. A numerical regression that is
impractically slow without optimization may use release mode with the reason
recorded. Do not routinely run the same tests in both `release` and `ci`.
Numerical tolerances, coverage requirements, unsafe/FFI safety, and release or
publication approvals are not weakened by choosing focused local checks.

### Full validation reference (not an unconditional local gate)

Hosted CI remains required and authoritative for comprehensive tests, coverage,
documentation and feature/backend checks. Coverage and its per-file thresholds
run nightly in `.github/workflows/coverage.yml`, not on pull requests; a failing
night files a `ci-nightly` issue. That workflow pins its Rust toolchain because the
thresholds are measured percentages; bump it in a dedicated PR and re-measure there. Consult `.github/workflows/CI_rs.yml`
for the current commands and platform setup. The following commands are useful
when broader local validation is needed, not as a checklist for every push.
They require `cargo-nextest`, mdBook 0.5.2, and the HDF5 development library.

```bash
cargo fmt --all -- --check
cargo check -p tensor4all-tensorbackend --no-default-features --features explicit-context
cargo doc -p tensor4all-tensorbackend --no-deps --no-default-features --features explicit-context
cargo clippy --workspace --all-targets -- -D warnings -D clippy::missing_errors_doc -D clippy::missing_panics_doc
cargo nextest run --cargo-profile ci --workspace --exclude tensor4all-hdf5
cargo test --profile ci -p tensor4all-hdf5
cargo test --doc --profile ci --workspace -j 8
TENSOR4ALL_CARGO_PROFILE=ci ./scripts/test-mdbook.sh
cargo doc --workspace --no-deps
cargo run -p xtask --release -- api-dump
```

Also run maintenance checks relevant to changed public APIs or crate boundaries:

```bash
python3 scripts/audit-library-panics.py
python3 scripts/check-public-error-docs.py
python3 scripts/check-crate-boundaries.py
python3 scripts/check-implicit-engine-sites.py
./scripts/check-single-versions.sh
```

`check-implicit-engine-sites.py` is the #1376 ratchet. It takes a few
seconds and fails on a new implicit execution-engine site under `crates/*/src`.
A PR that removes sites shrinks `scripts/implicit-engine-sites-baseline.json`
with `--update-baseline`. See
[Explicit Execution Engine Ratchet](REPOSITORY_RULES.md#explicit-execution-engine-ratchet).

`check-single-versions.sh` fails when a crate whose types cross a boundary (the
CPU provider stack, the one faer identity, tenferro and hataori) resolves to two
versions. The manifests use compatible ranges rather than exact `=version`
pins so a dependency's patch fix can be locked with `cargo update` instead of a
pin bump through the whole chain; this check is the guard that keeps a range
from silently splitting an identity. It also fails when a committed lock under
`tests/feature-configurations/` resolves a registry or git package to anything
not in the root `Cargo.lock`, or when `crates/tensor4all-py/Cargo.lock` (its own
workspace root) resolves one of those identities differently, so a pin bump
must regenerate those locks too.

### Supported feature configurations

tenferro has one CPU backend (the faer-backed `tlinalg`/`cpueinsum`/`tcontract`
stack; tenferro-rs#2609 removed the vendor BLAS/LAPACK providers), so no crate
here has a backend feature. `--all-features` is still not a valid build target:
`hataori-mpi` and `hataori-mpi-rsmpi-rt` select mutually exclusive MPI backends. The repository declares the
configurations below and builds or audits exactly these. A configuration selects
its packages explicitly; `--workspace --no-default-features` is never used,
because the guide, tutorial, and benchmark packages are documented and built
with their default features.

| Configuration | Cargo selection | Verified by |
|---|---|---|
| default | Each crate's default features | PR CI Test, Doctests, and Lint (`cargo clippy --workspace --all-targets`); PR CI panic audit; nightly heavy-tests |
| default on macOS | Each crate's default features | Nightly `.github/workflows/macos-nightly.yml`: workspace tests and doctests (dispatch it on a branch to check before merging) |
| default on Linux x86-64 (optimized) | Each crate's default features | Nightly `.github/workflows/linux-nightly.yml`: workspace tests and doctests with `--cargo-profile ci` |
| explicit-context | `-p tensor4all-tensorbackend --no-default-features --features explicit-context` | PR CI Lint (`Check explicit-context-only build`) |
| opt-in-features | Every compute crate with `--no-default-features`, plus `partitioned` and `simplett-transforms` on quanticstransform, `simplett-bridge` on treetn, and `global-defaults` on treersi for their test targets. HDF5 uses `link`. | Nightly `.github/workflows/feature-matrix.yml`, including a panic audit |
| fourier-without-simplett | An isolated downstream build of `tensor4all-quanticstransform` with defaults disabled and `partitioned` enabled | PR CI Maintenance scripts checks the dependency graph, including the fixture's test dependencies. Nightly CI runs the Fourier layout and partitioned regression suites and the small patched example via `./scripts/check-fourier-dependencies.sh --run`, then `cargo test --locked -p tensor4all-quanticstransform --no-default-features --features partitioned` for the crate's own tests with `simplett-transforms` off. |
| m6-without-simplett | Default direct TreeTN and isolated partitionedtreetn/treeaci/treetci/treersi consumers; combined consumers with defaults on and off; benchmark default/diagnostics/Fourier configurations | PR CI Maintenance scripts runs `python3 scripts/check-m6-dependencies.py` against resolved normal/build package and feature graphs (also dev edges for benchmarks), including positive checks for explicit bridge and legacy comparison features. Lint separately checks opt-in benchmark targets. See [benchmark features](benchmarks/README.md#cargo-feature-isolation). |
| mpi | `-p tensor4all-partitionedtreetn -p tensor4all-interpolativeqtt --features hataori-mpi` (the system-MPI backends of the adaptive and interpolative patch drivers; the partitioned `hataori-mpi-rsmpi-rt` runtime backend is covered by `scripts/check-mpi-smoke.sh`, launched interpolative regressions by `scripts/check-interpolativeqtt-mpi.sh`) | Nightly feature matrix, including a panic audit |
| interpolativeqtt-parallel | `-p tensor4all-interpolativeqtt --features parallel` | Nightly feature matrix, lane tests, and a panic audit |
| interpolativeqtt-mpi-runtime | `-p tensor4all-interpolativeqtt --features hataori-mpi-rsmpi-rt` | Nightly feature matrix (compile and panic audit); local launched tests use `MPI_RT_LIB=/absolute/path/libmpiwrapper.so scripts/check-interpolativeqtt-mpi.sh hataori-mpi-rsmpi-rt` |
| diagnostics | `-p tensor4all-treetn -p tensor4all-treeaci --features diagnostics` | Nightly feature matrix, including a panic audit |
| treetci-serde | `-p tensor4all-treetci --features serde` | Nightly feature matrix, JSON round-trip tests, and a panic audit |
| hdf5-runtime-loading | `-p tensor4all-hdf5 --no-default-features --features runtime-loading` | Nightly feature matrix, including a panic audit |
| cuda | `-p tensor4all-core -p tensor4all-treetn -p tensor4all-treersi --features tenferro-cuda` | Nightly feature matrix, compile only; CUDA execution is verified locally on a GPU only |

The fourier-without-simplett nightly job also runs the tests of the #1127 ACI
summation worker, which need the benchmark package's `fourier` feature:
`cargo test --locked -p tensor4all-benchmarks --features fourier --example sum_benchmark`.

The PR CI panic audit compares the default configuration against
`scripts/library-panics-baseline.json`. A non-default configuration reuses that
baseline as an allowlist and does not report unmatched entries as stale, because
it selects a subset of the workspace; pass `--config-name NAME --package ...`
with the Cargo selection flags to audit one configuration:

```bash
python3 scripts/audit-library-panics.py --config-name diagnostics \
  -p tensor4all-treetn -p tensor4all-treeaci --features diagnostics
```

Adding a supported feature configuration means adding it to the matrix in
`.github/workflows/feature-matrix.yml` and to this table.

### Build artifacts

At session start, agents report the total allocated size of registered
worktrees' targets, including configured external targets, once per session.
See [inventory and cleanup](docs/design/build-profiles.md#artifact-cleanup) for
scope, deduplication and unavailable-path reporting. Keep reusable active
output, remove owned disposable output at task/worktree retirement, and review
long-lived targets periodically based on free space. Never automatically delete
shared or another task's output. No fixed machine-specific size limit applies.

Do not commit `target/`, coverage output, generated API dumps, or other build artifacts.

## Open the pull request

- Link the issue with `Closes #…` when the PR fully resolves it.
- Explain the behavior change and why it belongs in the selected crate/layer.
- Summarize validation conclusions and unverified areas; link supporting evidence or special reproduction conditions when needed, not a command history.
- Call out public API breaks, numerical tolerance changes, dense materialization, new dependencies, or cross-repository sequencing explicitly.
- Keep unrelated changes in separate PRs.

Required CI and the repository-rules review must pass. Maintainers normally squash-merge accepted PRs and delete the completed branch.
