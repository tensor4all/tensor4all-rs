//! The start and cache refusals are typed `TreeTciError` variants.

use std::cell::Cell;

use tensor4all_core::CacheKeyError;
use tensor4all_treetci::{
    crossinterpolate2, DefaultProposer, TreeTCI2, TreeTciError, TreeTciGraph, TreeTciOptions,
};

#[test]
fn start_returns_zero_start_and_non_finite_start_naming_the_pivot() {
    let mut state =
        TreeTCI2::<f64>::new(vec![2, 2], TreeTciGraph::linear_chain(2).unwrap()).unwrap();
    let pivots = [vec![0, 0], vec![1, 1], vec![0, 1]];

    let error = state.start(&pivots, &[0.0, -0.0, 0.0]).unwrap_err();
    assert!(matches!(error, TreeTciError::ZeroStart), "{error:?}");

    // The first non-finite sample is named, not a later one.
    let error = state
        .start(&pivots, &[1.0, f64::NAN, f64::INFINITY])
        .unwrap_err();
    assert!(
        matches!(error, TreeTciError::NonFiniteStart { pivot: 1 }),
        "{error:?}"
    );
    assert_eq!(state.max_bond_dim(), 0, "a refused start changes nothing");
}

/// Runs `crossinterpolate2` with memoization on binary sites and returns the
/// error and whether the target was called.
fn memoized_run_on(n_sites: usize) -> (TreeTciError, bool) {
    let called = Cell::new(false);
    let error = crossinterpolate2::<f64, _, _, _, _>(
        |batch| {
            called.set(true);
            Ok::<_, anyhow::Error>(vec![1.0; batch.n_points()])
        },
        vec![2; n_sites],
        TreeTciGraph::linear_chain(n_sites).unwrap(),
        vec![vec![0; n_sites]],
        TreeTciOptions {
            evaluation_cache_bytes: Some(1 << 20),
            seed: Some(0),
            ..Default::default()
        },
        None,
        &DefaultProposer,
        &mut (),
    )
    .unwrap_err();
    (error, called.get())
}

#[test]
fn crossinterpolate2_returns_cache_key_before_calling_the_target() {
    // 130 bits: past the u128 side keys, within the cache's widest key.
    let (error, called) = memoized_run_on(130);
    assert!(
        matches!(
            error,
            TreeTciError::CacheKey {
                source: CacheKeyError::SideKeyUnsupported { .. }
            }
        ),
        "{error:?}"
    );
    assert!(!called, "the target must not be called");

    // 1100 bits: past every key the cache has.
    let (error, called) = memoized_run_on(1100);
    assert!(
        matches!(
            error,
            TreeTciError::CacheKey {
                source: CacheKeyError::Overflow { .. }
            }
        ),
        "{error:?}"
    );
    assert!(!called, "the target must not be called");
}
