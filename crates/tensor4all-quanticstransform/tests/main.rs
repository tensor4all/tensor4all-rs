//! Integration tests for `tensor4all-quanticstransform` in one target.
//! Each former test target is a module, so test names keep the file name as
//! their prefix (filter with `<file>::`). The heavy test target stays separate
//! in `tests/heavy.rs`.

mod support;

mod cosine;
#[cfg(feature = "partitioned")]
mod graded_uniform_fourier;
#[cfg(feature = "simplett-transforms")]
mod integration_test;
#[cfg(feature = "partitioned")]
mod large_fourier_smoke;
mod multiaxis_fourier;
#[cfg(feature = "simplett-transforms")]
mod operator_layout;
#[cfg(feature = "partitioned")]
mod patched_cosine;
#[cfg(feature = "partitioned")]
mod patched_fourier;
#[cfg(feature = "simplett-transforms")]
mod phase_rotation_precision;
#[cfg(feature = "partitioned")]
mod qft_reconstruction;
