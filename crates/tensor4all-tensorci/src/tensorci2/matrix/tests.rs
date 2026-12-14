use super::*;
use crate::globalpivot::{GlobalPivotSearchInput, GlobalPivotSearchResult};
use std::cell::{Cell, RefCell};

const SHAPE: MatrixShape = MatrixShape { rows: 2, cols: 3 };

/// Accounted payload of one stored 2 x 3 `f64` point: its six entries.
const POINT_PAYLOAD: usize = 6 * std::mem::size_of::<f64>();

/// Entry `(i, j)` of the matrix at `x = (a, b)`; distinct for every slot.
fn value(x: &[usize], i: usize, j: usize) -> f64 {
    1000.0 * x[0] as f64 + 100.0 * x[1] as f64 + 10.0 * i as f64 + j as f64
}

fn layout_source<'a>(
    calls: &'a Cell<usize>,
    points_seen: &'a Cell<usize>,
) -> impl Fn(&[MultiIndex], &mut [f64]) + 'a {
    move |points, out| {
        calls.set(calls.get() + 1);
        points_seen.set(points_seen.get() + points.len());
        assert_eq!(out.len(), points.len() * 6);
        assert!(out.iter().all(|&v| v == 0.0), "out must start at default");
        for (p, x) in points.iter().enumerate() {
            for j in 0..3 {
                for i in 0..2 {
                    out[p * 6 + i + 2 * j] = value(x, i, j);
                }
            }
        }
    }
}

#[test]
fn entries_use_point_major_column_major_layout() {
    let calls = Cell::new(0);
    let seen = Cell::new(0);
    let mut state = SourceState::new(layout_source(&calls, &seen), SHAPE, &[3, 4]).unwrap();
    let requests: Vec<(&[usize], usize, usize)> = vec![
        (&[2, 3], 1, 2),
        (&[0, 1], 0, 1),
        (&[2, 3], 0, 0),
        (&[1, 0], 1, 0),
    ];
    let values = state.entries(&requests);
    for (&(x, i, j), v) in requests.iter().zip(&values) {
        assert_eq!(*v, value(x, i, j));
    }
    // Three distinct points in one batch, one callback call.
    assert_eq!((calls.get(), seen.get()), (1, 3));
}

#[test]
fn stats_count_source_points_requests_and_hits() {
    let calls = Cell::new(0);
    let seen = Cell::new(0);
    let mut state = SourceState::new(layout_source(&calls, &seen), SHAPE, &[3, 4]).unwrap();
    state.entries(&[(&[1, 1], 0, 0), (&[1, 1], 1, 2), (&[2, 2], 0, 0)]);
    // Second batch: one cached point, one new point.
    state.entries(&[(&[1, 1], 1, 1), (&[0, 3], 0, 2)]);
    let stats = state.finished_stats();
    assert_eq!(stats.source_points, 3);
    assert_eq!(stats.entry_requests, 5);
    assert_eq!(stats.cache_hits, 2);
    assert_eq!(stats.payload_bytes, 3 * POINT_PAYLOAD);
    assert!(stats.table_bytes > 0);
    assert_eq!(
        stats.retained_bytes,
        stats.table_bytes + stats.payload_bytes
    );
    assert_eq!(seen.get(), 3);
}

#[test]
fn single_entry_requests_hit_the_cache() {
    let calls = Cell::new(0);
    let seen = Cell::new(0);
    let mut state = SourceState::new(layout_source(&calls, &seen), SHAPE, &[3, 4]).unwrap();
    assert_eq!(
        state.entries(&[(&[2, 1], 1, 2)]),
        vec![value(&[2, 1], 1, 2)]
    );
    assert_eq!(
        state.entries(&[(&[2, 1], 0, 1)]),
        vec![value(&[2, 1], 0, 1)]
    );
    assert_eq!(calls.get(), 1);
}

fn noop(_: &[MultiIndex], _: &mut [f64]) {}

fn run(
    shape: MatrixShape,
    dims: Vec<usize>,
    pivots: Vec<MultiIndex>,
) -> Result<MatrixTCI2Result<f64>> {
    crossinterpolate2_matrix::<f64, _>(noop, shape, dims, pivots, TCI2Options::default())
}

#[test]
fn validation_rejects_malformed_problems_before_sampling() {
    let ok = MatrixShape { rows: 2, cols: 3 };
    assert!(matches!(
        run(MatrixShape { rows: 0, cols: 3 }, vec![2], vec![]),
        Err(TCIError::InvalidConfiguration { .. })
    ));
    assert!(matches!(
        run(MatrixShape { rows: 2, cols: 0 }, vec![2], vec![]),
        Err(TCIError::InvalidConfiguration { .. })
    ));
    assert!(matches!(
        run(ok, vec![], vec![]),
        Err(TCIError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        run(ok, vec![2, 0], vec![]),
        Err(TCIError::InvalidConfiguration { .. })
    ));
    assert!(matches!(
        run(
            MatrixShape {
                rows: usize::MAX,
                cols: 2
            },
            vec![2],
            vec![]
        ),
        Err(TCIError::DimensionMismatch { .. })
    ));
    // Pivot of the wrong length (physical-only index) and out of range.
    assert!(matches!(
        run(ok, vec![2], vec![vec![0, 0]]),
        Err(TCIError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        run(ok, vec![2], vec![vec![0, 2, 0]]),
        Err(TCIError::IndexOutOfBounds { .. })
    ));
    assert!(matches!(
        run(ok, vec![2], vec![vec![2, 0, 0]]),
        Err(TCIError::IndexOutOfBounds { .. })
    ));
}

#[test]
fn all_zero_initial_pivot_is_rejected() {
    assert!(matches!(
        run(SHAPE, vec![2], vec![]),
        Err(TCIError::InvalidPivot { .. })
    ));
}

#[test]
fn validation_runs_before_any_callback() {
    let calls = Cell::new(0);
    let result = crossinterpolate2_matrix::<f64, _>(
        |_: &[MultiIndex], _: &mut [f64]| calls.set(calls.get() + 1),
        SHAPE,
        vec![2, 0],
        vec![],
        TCI2Options::default(),
    );
    assert!(result.is_err());
    assert_eq!(calls.get(), 0);
}

#[test]
fn evaluate_checks_its_argument() {
    let fit = crossinterpolate2_matrix::<f64, _>(
        |points: &[MultiIndex], out: &mut [f64]| {
            for (p, x) in points.iter().enumerate() {
                out[p * 6..(p + 1) * 6].fill(1.0 + x[0] as f64);
            }
        },
        SHAPE,
        vec![3],
        vec![],
        TCI2Options {
            seed: Some(0),
            ..TCI2Options::default()
        },
    )
    .unwrap();
    assert!(matches!(
        fit.evaluate(&[0, 0]),
        Err(TCIError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        fit.evaluate(&[3]),
        Err(TCIError::IndexOutOfBounds { .. })
    ));
    let m = fit.evaluate(&[2]).unwrap();
    assert_eq!(m.as_col_major_slice().len(), 6);
    assert!(m
        .as_col_major_slice()
        .iter()
        .all(|v| (v - 3.0).abs() < 1e-9));
}

#[test]
fn col_major_gemm_multiplies_rectangular_operands() {
    // [[1, 2, 3], [4, 5, 6]] * [[1, 0], [0, 1], [1, 1]] (column-major storage)
    let a = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
    let b = [1.0, 0.0, 1.0, 0.0, 1.0, 1.0];
    assert_eq!(col_major_gemm(&a, 2, 3, &b, 2), vec![4.0, 10.0, 5.0, 11.0]);
}

/// Records every callback call as the list of points it received.
fn recording_source<'a>(
    log: &'a RefCell<Vec<Vec<Vec<usize>>>>,
) -> impl Fn(&[MultiIndex], &mut [f64]) + 'a {
    move |points, out| {
        log.borrow_mut().push(points.to_vec());
        for (p, x) in points.iter().enumerate() {
            for j in 0..3 {
                for i in 0..2 {
                    out[p * 6 + i + 2 * j] = value(x, i, j);
                }
            }
        }
    }
}

type OwnedRequests = Vec<(Vec<usize>, usize, usize)>;

/// One request batch with repeats, five distinct misses and (in the second
/// batch) cached points.
fn split_batches() -> (OwnedRequests, OwnedRequests) {
    let first = vec![
        (vec![2, 3], 1, 2),
        (vec![0, 1], 0, 1),
        (vec![2, 3], 0, 0), // repeat of the first point
        (vec![1, 0], 1, 0),
        (vec![0, 1], 1, 2), // repeat of the second point
        (vec![2, 0], 0, 2),
        (vec![1, 3], 1, 1),
    ];
    let second = vec![
        (vec![1, 0], 0, 0), // cached by the first batch
        (vec![0, 0], 1, 1), // new
        (vec![2, 3], 1, 0), // cached
    ];
    (first, second)
}

fn as_requests(batch: &[(Vec<usize>, usize, usize)]) -> Vec<(&[usize], usize, usize)> {
    batch
        .iter()
        .map(|(x, i, j)| (x.as_slice(), *i, *j))
        .collect()
}

#[test]
fn miss_split_is_deterministic_and_matches_the_unsplit_run() {
    let (first, second) = split_batches();

    // Unsplit run: the default chunk size is far above five points.
    let unsplit_log = RefCell::new(Vec::new());
    let mut unsplit = SourceState::new(recording_source(&unsplit_log), SHAPE, &[3, 4]).unwrap();
    let unsplit_values: Vec<Vec<f64>> = [&first, &second]
        .iter()
        .map(|batch| unsplit.entries(&as_requests(batch)))
        .collect();
    assert_eq!(
        unsplit_log
            .borrow()
            .iter()
            .map(Vec::len)
            .collect::<Vec<_>>(),
        vec![5, 1]
    );

    // Split run: chunks of at most two points.
    let log = RefCell::new(Vec::new());
    let mut split = SourceState::new(recording_source(&log), SHAPE, &[3, 4]).unwrap();
    split.max_points_per_call = 2;
    let split_values: Vec<Vec<f64>> = [&first, &second]
        .iter()
        .map(|batch| split.entries(&as_requests(batch)))
        .collect();

    // Call sizes [2, 2, 1] for the five distinct misses, then [1] for the
    // single new point of the second batch.
    let calls = log.borrow();
    assert_eq!(
        calls.iter().map(Vec::len).collect::<Vec<_>>(),
        vec![2, 2, 1, 1]
    );
    // First-occurrence order across the consecutive chunks.
    let seen_first: Vec<Vec<usize>> = calls[..3].iter().flatten().cloned().collect();
    assert_eq!(
        seen_first,
        vec![vec![2, 3], vec![0, 1], vec![1, 0], vec![2, 0], vec![1, 3]]
    );
    assert_eq!(calls[3], vec![vec![0, 0]]);

    // Values are identical to the unsplit run and to the target.
    assert_eq!(split_values, unsplit_values);
    for (batch, values) in [&first, &second].iter().zip(&split_values) {
        for ((x, i, j), v) in batch.iter().zip(values) {
            assert_eq!(*v, value(x, *i, *j));
        }
    }

    // Stats are independent of the chunk size.
    let stats = split.finished_stats();
    assert_eq!(stats, unsplit.finished_stats());
    assert_eq!(stats.source_points, 6);
    assert_eq!(stats.entry_requests, 10);
    assert_eq!(stats.cache_hits, 4);
    assert_eq!(stats.payload_bytes, 6 * POINT_PAYLOAD);
}

#[test]
fn scrambled_requests_keep_every_component_in_its_own_slot() {
    // Every (point, i, j) of the 3 x 4 grid, requested in a scrambled order
    // that interleaves the entries of different points and repeats some.
    let mut requests: Vec<(Vec<usize>, usize, usize)> = Vec::new();
    for a in 0..3 {
        for b in 0..4 {
            for j in 0..3 {
                for i in 0..2 {
                    requests.push((vec![a, b], i, j));
                }
            }
        }
    }
    let n = requests.len(); // 72
    assert_eq!(n, 72);
    // 72 and 29 are coprime, so this is a permutation of the 72 requests.
    let scrambled: Vec<_> = (0..n).map(|k| requests[(k * 29 + 7) % n].clone()).collect();
    let mut with_repeats = scrambled.clone();
    with_repeats.extend(scrambled[..10].iter().cloned());

    for chunk in [1, 2, 1000] {
        let calls = Cell::new(0);
        let seen = Cell::new(0);
        let mut state = SourceState::new(layout_source(&calls, &seen), SHAPE, &[3, 4]).unwrap();
        state.max_points_per_call = chunk;
        // Pre-cache a few points so cached and fresh blocks mix in one batch.
        state.entries(&[(&[1, 2], 0, 0), (&[2, 0], 0, 0)]);
        let values = state.entries(&as_requests(&with_repeats));
        let mut hit = std::collections::HashSet::new();
        for ((x, i, j), v) in with_repeats.iter().zip(&values) {
            assert_eq!(*v, value(x, *i, *j), "slot ({x:?}, {i}, {j})");
            hit.insert((x.clone(), *i, *j));
        }
        // No component lost: all 72 distinct slots were answered.
        assert_eq!(hit.len(), n);
        assert_eq!(state.finished_stats().source_points, 12);
    }
}

/// A state with the byte budget `limit` and the 2 x 3 `f64` test source.
fn limited_state<'a>(
    limit: usize,
    dims: &[usize],
    calls: &'a Cell<usize>,
    seen: &'a Cell<usize>,
) -> SourceState<f64, impl Fn(&[MultiIndex], &mut [f64]) + 'a> {
    SourceState::with_byte_limit(layout_source(calls, seen), SHAPE, dims, limit).unwrap()
}

/// The budget bounds the cache tables plus everything the chunks allocate.
fn assert_within_budget<F>(state: &SourceState<f64, F>)
where
    F: Fn(&[MultiIndex], &mut [f64]),
{
    let store = &state.store;
    let capacity: usize = store
        .chunks
        .iter()
        .map(|chunk| chunk.capacity() * std::mem::size_of::<f64>())
        .sum();
    assert!(
        capacity + store.cache.retained_bytes() <= store.byte_limit,
        "allocation {capacity} + tables {} over the limit {}",
        store.cache.retained_bytes(),
        store.byte_limit
    );
    assert_eq!(capacity, store.allocated_bytes());
    let stats = state.finished_stats();
    assert!(stats.retained_bytes <= store.byte_limit);
    assert_eq!(
        stats.retained_bytes,
        stats.table_bytes + stats.payload_bytes
    );
    assert!(stats.payload_bytes <= capacity);
}

#[test]
fn chunks_hold_whole_blocks_and_the_default_chunk_is_about_one_mebibyte() {
    let calls = Cell::new(0);
    let seen = Cell::new(0);
    let state = SourceState::new(layout_source(&calls, &seen), SHAPE, &[3, 4]).unwrap();
    // 48-byte blocks: the largest power of two of them within 1 MiB.
    assert_eq!(state.store.blocks_per_chunk(), 16384);
    assert_eq!(state.store.chunk_bytes(), 16384 * POINT_PAYLOAD);
    // A budget smaller than two blocks still admits one block per chunk.
    let tiny = limited_state(POINT_PAYLOAD, &[3, 4], &calls, &seen);
    assert_eq!(tiny.store.blocks_per_chunk(), 1);
}

#[test]
fn blocks_are_read_back_across_chunk_boundaries() {
    let calls = Cell::new(0);
    let seen = Cell::new(0);
    // Room for many chunks of four blocks each.
    let mut state = limited_state(1 << 14, &[3, 4], &calls, &seen);
    // Four blocks per chunk (set directly: a budget this large would pick a
    // bigger chunk), so the 12 points span 3 chunks.
    state.store.chunk_shift = 2;
    let mut requests: Vec<(Vec<usize>, usize, usize)> = Vec::new();
    for a in 0..3 {
        for b in 0..4 {
            requests.push((vec![a, b], 1, 2));
            requests.push((vec![a, b], 0, 1));
        }
    }
    let values = state.entries(&as_requests(&requests));
    for ((x, i, j), v) in requests.iter().zip(&values) {
        assert_eq!(*v, value(x, *i, *j));
    }
    assert_eq!(state.store.chunks.len(), 3);
    // A second pass answers every point from the chunks.
    let again = state.entries(&as_requests(&requests));
    assert_eq!(again, values);
    assert_eq!(state.finished_stats().source_points, 12);
    assert_within_budget(&state);
}

#[test]
fn one_budget_covers_tables_and_chunks_and_evicted_blocks_stay() {
    let calls = Cell::new(0);
    let seen = Cell::new(0);
    let mut probe = SourceState::new(layout_source(&calls, &seen), SHAPE, &[3, 4]).unwrap();
    probe.entries(&[(&[0, 0], 0, 0), (&[1, 0], 0, 0)]);
    let two_points = probe.finished_stats();
    assert_eq!(two_points.payload_bytes, 2 * POINT_PAYLOAD);

    // A budget that holds the tables and two blocks, one block per chunk.
    let limit = two_points.table_bytes + 2 * POINT_PAYLOAD;
    let mut state = limited_state(limit, &[3, 4], &calls, &seen);
    assert_eq!(state.store.blocks_per_chunk(), 1);
    state.entries(&[(&[0, 0], 0, 0), (&[1, 0], 0, 0)]);
    assert_within_budget(&state);
    let third = state.entries(&[(&[2, 0], 1, 2)]);
    assert_eq!(third, vec![value(&[2, 0], 1, 2)]);
    assert_within_budget(&state);
    let stats = state.finished_stats();
    assert_eq!(stats.source_points, 3);
    // Append-only: nothing admitted is reclaimed, so the payload never shrinks.
    assert!(stats.payload_bytes >= 2 * POINT_PAYLOAD);

    // Every point is still answered correctly, retained or not.
    let again = state.entries(&[(&[0, 0], 1, 2), (&[1, 0], 0, 1), (&[2, 0], 0, 2)]);
    assert_eq!(
        again,
        vec![
            value(&[0, 0], 1, 2),
            value(&[1, 0], 0, 1),
            value(&[2, 0], 0, 2)
        ]
    );
    assert_within_budget(&state);
    assert!(state.finished_stats().payload_bytes >= stats.payload_bytes);
}

#[test]
fn a_block_over_the_remaining_budget_is_kept_for_the_call_only() {
    let calls = Cell::new(0);
    let seen = Cell::new(0);
    // Smaller than one block: nothing can be admitted.
    let mut state = limited_state(POINT_PAYLOAD - 1, &[3, 4], &calls, &seen);
    let requests: Vec<(&[usize], usize, usize)> =
        vec![(&[1, 1], 1, 2), (&[0, 2], 0, 1), (&[1, 1], 0, 0)];
    let values = state.entries(&requests);
    for (&(x, i, j), v) in requests.iter().zip(&values) {
        assert_eq!(*v, value(x, i, j));
    }
    let stats = state.finished_stats();
    assert_eq!((stats.retained_bytes, stats.payload_bytes), (0, 0));
    assert!(state.store.chunks.is_empty());
    // The points are evaluated again on the next call.
    state.entries(&[(&[1, 1], 0, 0)]);
    assert_eq!(state.finished_stats().source_points, 3);
}

#[test]
fn a_block_that_fits_but_leaves_no_room_for_the_table_allocates_no_chunk() {
    let calls = Cell::new(0);
    let seen = Cell::new(0);
    // The chunk fits, but the table needs bytes the budget no longer has: the
    // insert is dropped and no chunk is allocated.
    let mut state = limited_state(POINT_PAYLOAD, &[3, 4], &calls, &seen);
    let values = state.entries(&[(&[1, 1], 1, 2)]);
    assert_eq!(values, vec![value(&[1, 1], 1, 2)]);
    assert_eq!(state.store.cache.dropped_inserts(), 1);
    assert!(state.store.chunks.is_empty());
    let stats = state.finished_stats();
    assert_eq!((stats.retained_bytes, stats.payload_bytes), (0, 0));
    state.entries(&[(&[1, 1], 0, 0)]);
    assert_eq!(state.finished_stats().source_points, 2);
}

#[test]
fn scrambled_passes_under_a_small_budget_stay_correct_and_bounded() {
    let calls = Cell::new(0);
    let seen = Cell::new(0);
    // 400 points of 48 bytes need about 19 KiB; the budget is 6 KiB.
    let dims = [20, 20];
    let mut state = limited_state(6 * 1024, &dims, &calls, &seen);
    let points: Vec<Vec<usize>> = (0..20)
        .flat_map(|a| (0..20).map(move |b| vec![a, b]))
        .collect();
    for pass in 0..4 {
        let requests: Vec<(&[usize], usize, usize)> = (0..points.len())
            .map(|k| {
                let x = &points[(k * 137 + pass * 29) % points.len()];
                (x.as_slice(), k % 2, k % 3)
            })
            .collect();
        let values = state.entries(&requests);
        for (&(x, i, j), v) in requests.iter().zip(&values) {
            assert_eq!(*v, value(x, i, j));
        }
        assert_within_budget(&state);
    }
    // The budget was too small for the 400 points: some were evaluated again.
    assert!(state.finished_stats().source_points > 400);
    assert!(state.store.cache.evicted_entries() + state.store.cache.dropped_inserts() > 0);
}

#[test]
fn a_fit_under_a_tiny_budget_matches_the_default_budget_fit() {
    let dims = vec![6, 6, 6, 6];
    let source = |points: &[MultiIndex], out: &mut [f64]| {
        for (p, x) in points.iter().enumerate() {
            let s: f64 = x.iter().map(|&c| 1.0 + 0.5 * c as f64).sum();
            let t: f64 = x.iter().map(|&c| 1.0 / (1.0 + c as f64)).product();
            for j in 0..3 {
                for i in 0..2 {
                    out[p * 6 + i + 2 * j] = (1 + i + 2 * j) as f64 * s + (1 + i) as f64 * t;
                }
            }
        }
    };
    let options = || TCI2Options {
        seed: Some(5),
        tolerance: 1e-10,
        ..TCI2Options::default()
    };
    let run = |state: SourceState<f64, _>| {
        let mut rng = seeded_rng(Some(5));
        fit_with_state(state, SHAPE, dims.clone(), vec![], options(), &mut rng).unwrap()
    };
    let reference = run(SourceState::new(source, SHAPE, &dims).unwrap());
    // 4 KiB holds a few dozen of the 1296 blocks, so the cache keeps evicting
    // and dropping and the arena fills up.
    let limit = 4 * 1024;
    let tiny = run(SourceState::with_byte_limit(source, SHAPE, &dims, limit).unwrap());
    assert_eq!(tiny.result.ranks, reference.result.ranks);
    assert_eq!(tiny.result.errors, reference.result.errors);
    for x in [[0, 0, 0, 0], [5, 4, 3, 2], [1, 5, 0, 3]] {
        let (a, b) = (tiny.evaluate(&x).unwrap(), reference.evaluate(&x).unwrap());
        assert_eq!(a.as_col_major_slice(), b.as_col_major_slice());
    }
    let (tiny_stats, reference_stats) = (tiny.sampling_stats(), reference.sampling_stats());
    assert!(tiny_stats.retained_bytes <= limit);
    assert!(tiny_stats.source_points > reference_stats.source_points);
    assert_eq!(tiny_stats.entry_requests, reference_stats.entry_requests);
}

/// Implements only the point entry, so the optimizer reaches the provided
/// default of `find_global_pivots_batched`: today's behaviour of the matrix fit.
struct PointOnlyFinder(DefaultGlobalPivotFinder);

impl GlobalPivotFinder for PointOnlyFinder {
    fn find_global_pivots<T, F>(
        &self,
        input: &GlobalPivotSearchInput<T>,
        f: &F,
        abs_tol: f64,
        rng: &mut dyn rand::RngCore,
    ) -> Result<GlobalPivotSearchResult>
    where
        T: Scalar + TTScalar,
        F: Fn(&MultiIndex) -> T,
    {
        self.0.find_global_pivots(input, f, abs_tol, rng)
    }
}

#[test]
fn the_batched_global_search_matches_the_point_search_below_the_byte_limit() {
    let dims = vec![6, 6, 6, 6];
    let source = |points: &[MultiIndex], out: &mut [f64]| {
        for (p, x) in points.iter().enumerate() {
            let s: f64 = x.iter().map(|&c| 1.0 + 0.5 * c as f64).sum();
            let t: f64 = x.iter().map(|&c| 1.0 / (1.0 + c as f64)).product();
            for j in 0..3 {
                for i in 0..2 {
                    out[p * 6 + i + 2 * j] = (1 + i + 2 * j) as f64 * s + (1 + i) as f64 * t;
                }
            }
        }
    };
    for seed in [5, 6, 7] {
        let options = || TCI2Options {
            seed: Some(seed),
            tolerance: 1e-10,
            ..TCI2Options::default()
        };
        let finder = DefaultGlobalPivotFinder::new(
            options().nsearch,
            options().max_nglobal_pivot,
            options().tol_margin_global_search,
        );
        // The default finder takes the batched entry of the fit's wrapper; the
        // point-only finder takes its scalar wrapper, as the fit did before.
        let mut rng = seeded_rng(Some(seed));
        let batched = fit_with_state_and_finder(
            SourceState::new(source, SHAPE, &dims).unwrap(),
            SHAPE,
            dims.clone(),
            vec![],
            options(),
            finder.clone(),
            &mut rng,
        )
        .unwrap();
        let mut rng = seeded_rng(Some(seed));
        let point = fit_with_state_and_finder(
            SourceState::new(source, SHAPE, &dims).unwrap(),
            SHAPE,
            dims.clone(),
            vec![],
            options(),
            PointOnlyFinder(finder),
            &mut rng,
        )
        .unwrap();

        // Far below the byte limit, so every counter agrees too.
        assert_eq!(batched.sampling_stats(), point.sampling_stats());
        assert!(batched.sampling_stats().source_points > 0);
        assert_eq!(batched.result.ranks, point.result.ranks);
        assert!(batched.result.ranks.iter().any(|&rank| rank >= 2));
        let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&batched.result.errors),
            bits(&point.result.errors),
            "seed {seed}"
        );
        let train_values = |fit: &MatrixTCI2Result<f64>| {
            let (values, _) = fit
                .result
                .tci
                .to_tensor_train()
                .unwrap()
                .full_tensor()
                .unwrap();
            bits(&values)
        };
        assert_eq!(train_values(&batched), train_values(&point), "seed {seed}");
    }
}

/// Fit of `F(x)[i, j] = value(x, i, j)`-like data on `dims`, exactly low rank.
fn fit_for_folding(dims: Vec<usize>) -> MatrixTCI2Result<f64> {
    crossinterpolate2_matrix::<f64, _>(
        |points: &[MultiIndex], out: &mut [f64]| {
            for (p, x) in points.iter().enumerate() {
                let s: f64 = x.iter().map(|&c| 1.0 + c as f64).sum();
                for j in 0..3 {
                    for i in 0..2 {
                        out[p * 6 + i + 2 * j] = (1 + i + 2 * j) as f64 * s;
                    }
                }
            }
        },
        SHAPE,
        dims,
        vec![],
        TCI2Options {
            seed: Some(3),
            tolerance: 1e-12,
            ..TCI2Options::default()
        },
    )
    .unwrap()
}

#[test]
fn folded_end_cores_carry_the_matrix_legs() {
    for dims in [vec![3], vec![3, 4], vec![3, 2, 4]] {
        let fit = fit_for_folding(dims.clone());
        let folded = fit.to_folded().unwrap();
        let core_dims = folded.core_dims();
        assert_eq!(folded.len(), dims.len());
        assert_eq!(folded.site_dims(), dims);
        assert!(!folded.is_empty());
        assert_eq!(core_dims[0][0], 2, "rows leads");
        assert_eq!(core_dims[dims.len() - 1][2], 3, "cols trails");
        for pair in core_dims.windows(2) {
            assert_eq!(pair[0][2], pair[1][0], "bonds match");
        }
    }
}

#[test]
fn folded_evaluate_checks_its_argument() {
    let folded = fit_for_folding(vec![3, 4]).to_folded().unwrap();
    assert!(matches!(
        folded.evaluate(&[0]),
        Err(TCIError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        folded.evaluate(&[0, 4]),
        Err(TCIError::IndexOutOfBounds { .. })
    ));
    let m = folded.evaluate(&[2, 1]).unwrap();
    // F[i, j] = (1 + i + 2 j) * (3 + 2) at x = (2, 1).
    for j in 0..3 {
        for i in 0..2 {
            assert!((m[[i, j]] - ((1 + i + 2 * j) * 5) as f64).abs() < 1e-9);
        }
    }
}

#[test]
fn folded_single_site_core_is_the_dense_slab_stack() {
    let fit = fit_for_folding(vec![3]);
    let folded = fit.to_folded().unwrap();
    assert_eq!(folded.core_dims(), vec![[2, 3, 3]]);
    assert_eq!(
        folded.retained_bytes(),
        2 * 3 * 3 * std::mem::size_of::<f64>()
    );
    for x in 0..3 {
        let a = folded.evaluate(&[x]).unwrap();
        let b = fit.evaluate(&[x]).unwrap();
        for (u, v) in a.as_col_major_slice().iter().zip(b.as_col_major_slice()) {
            assert!((u - v).abs() < 1e-9);
        }
    }
}

/// The pre-borrow readout: every slab is copied out with `slice_site` and the
/// end cores are read element by element with `get3`.
fn evaluate_with_slice_site(fit: &MatrixTCI2Result<f64>, x: &[usize]) -> Vec<f64> {
    let tci = &fit.result.tci;
    let MatrixShape { rows, cols } = fit.shape;
    let first = tci.site_tensor(0);
    let mut width = first.right_dim();
    let mut current = vec![0.0; rows * width];
    for a in 0..width {
        for i in 0..rows {
            current[i + rows * a] = *first.get3(0, i, a);
        }
    }
    for (k, &xk) in x.iter().enumerate() {
        let core = tci.site_tensor(k + 1);
        let slab = core.slice_site(xk);
        current = col_major_gemm(&current, rows, width, &slab, core.right_dim());
        width = core.right_dim();
    }
    let last = tci.site_tensor(x.len() + 1);
    let mut tail = vec![0.0; width * cols];
    for j in 0..cols {
        for a in 0..width {
            tail[a + width * j] = *last.get3(a, j, 0);
        }
    }
    col_major_gemm(&current, rows, width, &tail, cols)
}

#[test]
fn evaluate_is_bit_identical_to_slice_site_extraction() {
    for dims in [vec![3], vec![3, 4], vec![3, 2, 4]] {
        let fit = fit_for_folding(dims.clone());
        let mut x = vec![0; dims.len()];
        loop {
            let got = fit.evaluate(&x).unwrap();
            let want = evaluate_with_slice_site(&fit, &x);
            let got_bits: Vec<u64> = got
                .as_col_major_slice()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let want_bits: Vec<u64> = want.iter().map(|v| v.to_bits()).collect();
            assert_eq!(got_bits, want_bits, "dims {dims:?}, x = {x:?}");
            // Odometer over the physical coordinates.
            let Some(k) = (0..dims.len()).rev().find(|&k| x[k] + 1 < dims[k]) else {
                break;
            };
            x[k] += 1;
            x[k + 1..].fill(0);
        }
    }
}

#[test]
fn strided_gemm_reads_a_slab_in_place() {
    // A 2 x 3 x 2 core, column-major: element (l, s, r) = 1 + l + 2 s + 6 r.
    let core: Vec<f64> = (0..12).map(|i| 1.0 + i as f64).collect();
    let a = [1.0, 2.0, 3.0, 4.0]; // 2 x 2
    for s in 0..3 {
        let slab: Vec<f64> = (0..2)
            .flat_map(|r| (0..2).map(move |l| 1.0 + l as f64 + 2.0 * s as f64 + 6.0 * r as f64))
            .collect();
        assert_eq!(
            col_major_gemm_ld(&a, 2, 2, &core, 2 * s, 2 * 3, 2),
            col_major_gemm(&a, 2, 2, &slab, 2)
        );
    }
}

#[test]
fn strided_gemm_reads_both_operands_in_place() {
    // `a` is the slab at site 1 of a 2 x 3 x 2 core (a 2 x 2 matrix), `b` the
    // slab at site 2 of a 2 x 4 x 3 core (a 2 x 3 matrix).
    let a_core: Vec<f64> = (0..12).map(|i| 0.5 + i as f64 * 0.37).collect();
    let b_core: Vec<f64> = (0..24).map(|i| 1.0 - i as f64 * 0.11).collect();
    let (a_ref, b_ref) = (&a_core, &b_core);
    let a_slab: Vec<f64> = (0..2)
        .flat_map(|r| (0..2).map(move |l| a_ref[l + 2 * (1 + 3 * r)]))
        .collect();
    let b_slab: Vec<f64> = (0..3)
        .flat_map(|r| (0..2).map(move |l| b_ref[l + 2 * (2 + 4 * r)]))
        .collect();
    let strided = col_major_gemm_strided(&a_core, 2, 2 * 3, 2, 2, &b_core, 2 * 2, 2 * 4, 3);
    let copied = col_major_gemm(&a_slab, 2, 2, &b_slab, 3);
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&strided), bits(&copied));
}
