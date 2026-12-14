//! Integration tests for `tensor4all-tensorci` in one target.
//! Each former test target is a module, so test names keep the file name as
//! their prefix (filter with `<file>::`). Files that install process-global
//! state stay separate `[[test]]` targets in `Cargo.toml`.

mod batched_global_search;
mod batched_request_sequence;
mod dense_budget;
mod global_pivot_coordinate_search;
mod issue1358_chain_global_residual;
mod matrix_cache_layout;
mod matrix_tci2;
mod rng_stream_contract;
mod rook_four_site_ridge;
mod rook_zero_fibers;
mod scalar_sampling;
mod session_entry;
mod small_values;
mod smooth_ridge_tolerance;
mod tci2_tolerance;
