- The C API crate `tensor4all-capi` is paused (#1994): it is excluded from the
  workspace and is no longer built or tested, and its C header check and
  coverage thresholds were removed. Its code remains in the repository; move
  it back to `members`, repair it against the current crates, and run
  `./scripts/check-capi-header.sh` and its tests to resume.
