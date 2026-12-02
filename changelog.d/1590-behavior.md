- `tensor4all-tensorbackend`: `CpuBackend::new()` is serial by default (#1563).
  The implicit process-global CPU context therefore starts no worker threads on
  first use; callers that want a pool opt in with `set_default_cpu_threads`,
  `RAYON_NUM_THREADS`, or `CpuBackend::with_threads`.
