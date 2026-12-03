//! The batched `update_pivots` branch must request exactly the entries the
//! unbatched branch evaluates, in the same order, and must not change the
//! result (#1609). The pinned fingerprint was recorded on `main` at
//! `1f84070d`, before the panel indices were built with their final capacity.

use std::cell::{Cell, RefCell};

use tensor4all_core::MultiIndex;
use tensor4all_tensorci::{crossinterpolate2, PivotSearchStrategy, TCI2Options};

const DIMS: [usize; 5] = [4, 3, 4, 3, 4];

fn oracle(index: &MultiIndex) -> f64 {
    // Sum of two separable terms plus a weak coupling, so the rank is above 2
    // and several sweeps run.
    let a: f64 = index.iter().map(|&i| 1.0 + 0.3 * i as f64).product();
    let b: f64 = index.iter().map(|&i| 1.0 / (1.0 + i as f64)).product();
    let c: f64 = index
        .iter()
        .map(|&i| (0.7 * i as f64).sin() + 1.5)
        .product();
    a + b + 0.01 * c
}

fn options() -> TCI2Options {
    TCI2Options {
        pivot_search: PivotSearchStrategy::Full,
        tolerance: 1e-10,
        nsearch: 0,
        max_nglobal_pivot: 0,
        strictly_nested: true,
        seed: Some(0),
        ..Default::default()
    }
}

fn fnv(hash: &mut u64, value: u64) {
    *hash ^= value;
    *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
}

/// Order-sensitive hash of a request sequence, including batch boundaries.
fn fingerprint(batches: &[Vec<MultiIndex>]) -> (usize, usize, u64) {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut entries = 0;
    for batch in batches {
        fnv(&mut hash, batch.len() as u64);
        for index in batch {
            entries += 1;
            for &coordinate in index {
                fnv(&mut hash, coordinate as u64);
            }
            fnv(&mut hash, u64::MAX);
        }
    }
    (batches.len(), entries, hash)
}

fn error_bits(errors: &[f64]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for error in errors {
        fnv(&mut hash, error.to_bits());
    }
    hash
}

#[test]
fn batched_panel_requests_match_unbatched_and_pinned_head() {
    let batches = RefCell::new(Vec::<Vec<MultiIndex>>::new());
    let batched = |indices: &[MultiIndex]| {
        batches.borrow_mut().push(indices.to_vec());
        indices.iter().map(oracle).collect::<Vec<_>>()
    };
    // Scalar calls of the batched fit are counted too, so an extra evaluation
    // outside the batch callback changes the total (#1609).
    let scalar_calls = Cell::new(0_usize);
    let scalar = |index: &MultiIndex| {
        scalar_calls.set(scalar_calls.get() + 1);
        oracle(index)
    };
    let pivots = vec![vec![0; DIMS.len()], DIMS.iter().map(|d| d - 1).collect()];
    let result = crossinterpolate2(
        scalar,
        Some(batched),
        DIMS.to_vec(),
        pivots.clone(),
        options(),
    )
    .unwrap();

    // Unbatched run: same trajectory, and every entry the batched run
    // requested, flattened, is the sequence of full-panel evaluations.
    let calls = RefCell::new(Vec::<MultiIndex>::new());
    let counted = |index: &MultiIndex| {
        calls.borrow_mut().push(index.clone());
        oracle(index)
    };
    let reference = crossinterpolate2::<_, _, fn(&[MultiIndex]) -> Vec<f64>>(
        counted,
        None,
        DIMS.to_vec(),
        pivots,
        options(),
    )
    .unwrap();
    assert_eq!(result.ranks, reference.ranks);
    assert_eq!(result.errors, reference.errors);
    let flattened: Vec<MultiIndex> = batches.borrow().iter().flatten().cloned().collect();
    let calls = calls.borrow();
    let mut cursor = 0;
    for request in &flattened {
        // Entries the unbatched run evaluates between panels (initial pivots,
        // cleanup) are skipped; the panel requests must appear in order.
        while calls[cursor] != *request {
            cursor += 1;
        }
        cursor += 1;
    }

    let (batch_count, entries, hash) = fingerprint(&batches.borrow());
    // Total evaluations (scalar calls plus batch entries) equal the unbatched
    // fit's evaluation count.
    // The pinned 566 scalar calls and 780 batch entries (1346 in total) were
    // also measured with the pre-change panel construction.
    assert_eq!(scalar_calls.get() + entries, calls.len());
    assert_eq!(
        (
            batch_count,
            scalar_calls.get(),
            entries,
            hash,
            result.ranks.clone(),
            error_bits(&result.errors),
            result.tci.rank(),
        ),
        (
            12,
            566,
            780,
            6914495429499533765,
            vec![3, 3, 3],
            8527246547501547830,
            3
        )
    );
}
