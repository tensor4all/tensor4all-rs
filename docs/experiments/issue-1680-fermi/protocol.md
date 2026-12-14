# Fermi-surface lane validation protocol (#1680)

## Workload

Use the normalized forward two-axis QFT of the single-frequency complex Green's
function `G(kx,ky) = 1 / (i*pi*T + 2*cos(kx) + 2*cos(ky))` at half filling,
on `[0, 2*pi)^2`. Cases are `(R,T) = (12,0.01)` and `(14,0.003)` with `2^R`
points per axis. The producer uses degree-8 Chebyshev patches, tolerance
`0.1 * 1e-4 * rms(G)` and the existing binary-site embedding and sibling merge
with strict bond threshold 17, leaf slack share 0.5, and RMS allowance
`1e-4 * rms(G)`. The normalization scale is a 2048-by-2048 uniform quadrature;
this is an approximation to the grid RMS. Compute the sampled reconstruction
error on 500 ChaCha8-seeded grid points and record the produced patch count,
bond range, depth range and norm. The earlier #184 discussion reported 240 and
544 patches, but its source fixture is not available here; those counts are
context, not an assertion that the independently reconstructed fixtures are
identical.

The full `patched_fourier_transform_on_lanes` call uses normalized Fourier
options, `MergePolicy::Tolerance`, full default output depth, reconstruction
`rtol = 1e-4`, and `OperatorApplication::Certified` with share 0.5. Every leaf
has a 512 MiB estimated workspace limit. The simultaneous-leaf cap equals the
lane count (1, 2, 4 or 8), so the sum of those estimates is at most 4 GiB; the
8 GiB cgroup limit also covers inputs, output and unestimated allocations. The
lane engines are all `CpuEngine::serial()`. Other backend thread variables are
fixed to one. The run exercises the actual full adaptive schedule, not just
level zero. The public front end decides between the certified 1D product and
its documented fused fallback; failure or fallback must not be silently
presented as product performance.

## Execution and interpretation

Prepare each reusable HDF5 input fixture once under an 8 GiB memory limit.
Validate its contents and persist a complete source/configuration fingerprint.
Build the benchmark binary with `cargo build --release -p tensor4all-benchmarks --features fermi-lanes --example benchmark_fermi_lanes` before running it. Run the
finished binary once per case with one lane and `output_depth = 0`, through
both the Fourier front end and the direct certified-product scheduler. Compare
their full output signatures and reports to verify that the front end selected
the product path on that input. These proof runs also use an isolated measurement cgroup (CPUs 8–15, 8 GiB cap);
their timing is not the primary end-to-end comparison.

Then run the finished binary for every case and lane count in the order 1, 2, 4, 8, each
in its own isolated 8 GiB measurement cgroup on CPUs 8–15. Capture the benchmark's full QFT
elapsed time and measurement JSON report for each run. Each process reloads the
same fixture, and its reported cgroup peak includes fixture loading,
transform, and post-run signature writing. Compare tensor payload and projector
signatures byte-for-byte, and compare the complete structured reports including
floating-point bit patterns. A mismatch fails the correctness gate.

The predeclared suite has **one run per case and lane count**, because each full
R=14 serial schedule can take many minutes. It measures the end-to-end schedule
and peak process memory, but it does not yield a confidence interval or support
a strong speedup claim. All cases must be retained, including failures and
regressions. Only reports with `verdict=CLEAN` count; an interrupted,
contaminated, or memory-killed run is recorded and retried as a complete run,
never bypassing the job gate. A changed concurrency or memory policy is a new
configuration, not a replacement for a failed measurement. A separate
repeated paired experiment is needed for statistically supported claims.
