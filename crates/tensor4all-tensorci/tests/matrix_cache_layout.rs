//! The matrix entry's block storage is an internal layout (#1611): the callback
//! requests, the fit and the source-work counters must not depend on it. The
//! pinned values were recorded on `main` at `b9e1c9cf`, before the blocks were
//! stored contiguously. The byte fields of `MatrixSamplingStats` change by
//! design and are not pinned to that head; only their relations are checked.
//! The call count and the request-sequence hash were re-pinned for #1706,
//! when the global pivot search started passing each scan to the source as
//! one batch: the call shape changed, while the points, the counters, the
//! ranks, the errors and the read-out kept their `b9e1c9cf` values.

use std::cell::RefCell;
use tensor4all_tensorci::{crossinterpolate2_matrix, MatrixShape, TCI2Options};

const DIMS: [usize; 5] = [3, 2, 3, 2, 3];
const SHAPE: MatrixShape = MatrixShape { rows: 2, cols: 3 };

/// Entry `(i, j)` at `x`: two separable terms plus a weak coupling.
fn entry(x: &[usize], i: usize, j: usize) -> f64 {
    let a: f64 = x.iter().map(|&k| 1.0 + 0.3 * k as f64).product();
    let b: f64 = x.iter().map(|&k| 1.0 / (1.0 + k as f64)).product();
    let c: f64 = x.iter().map(|&k| (0.7 * k as f64).sin() + 1.5).product();
    (1.0 + i as f64) * a + (1.0 + 0.5 * j as f64) * b + 0.01 * c * (i + j) as f64
}

fn fnv(hash: &mut u64, value: u64) {
    *hash ^= value;
    *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
}

/// Order-sensitive hash of a request sequence, including call boundaries.
fn fingerprint(calls: &[Vec<Vec<usize>>]) -> (usize, usize, u64) {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut points = 0;
    for call in calls {
        fnv(&mut hash, call.len() as u64);
        for point in call {
            points += 1;
            for &coordinate in point {
                fnv(&mut hash, coordinate as u64);
            }
            fnv(&mut hash, u64::MAX);
        }
    }
    (calls.len(), points, hash)
}

fn bits_hash(values: impl IntoIterator<Item = f64>) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for value in values {
        fnv(&mut hash, value.to_bits());
    }
    hash
}

#[test]
fn block_layout_keeps_requests_counters_and_fit_of_the_pinned_head() {
    let calls = RefCell::new(Vec::<Vec<Vec<usize>>>::new());
    let source = |points: &[Vec<usize>], out: &mut [f64]| {
        calls.borrow_mut().push(points.to_vec());
        for (p, x) in points.iter().enumerate() {
            for j in 0..SHAPE.cols {
                for i in 0..SHAPE.rows {
                    out[p * SHAPE.rows * SHAPE.cols + i + SHAPE.rows * j] = entry(x, i, j);
                }
            }
        }
    };
    let options = TCI2Options {
        tolerance: 1e-10,
        seed: Some(3),
        ..TCI2Options::default()
    };
    let fit = crossinterpolate2_matrix::<f64, _>(
        source,
        SHAPE,
        DIMS.to_vec(),
        vec![vec![0; DIMS.len() + 2]], // internal chain [i, x.., j]
        options,
    )
    .unwrap();

    // The fit reproduces the function on every physical point.
    let mut readout = Vec::new();
    let mut point = vec![0; DIMS.len()];
    loop {
        let matrix = fit.evaluate(&point).unwrap();
        for j in 0..SHAPE.cols {
            for i in 0..SHAPE.rows {
                let exact = entry(&point, i, j);
                assert!((matrix[[i, j]] - exact).abs() <= 1e-8 * exact.abs().max(1.0));
                readout.push(matrix[[i, j]]);
            }
        }
        let Some(k) = (0..DIMS.len()).find(|&k| point[k] + 1 < DIMS[k]) else {
            break;
        };
        point[k] += 1;
        point[..k].fill(0);
    }

    let stats = *fit.sampling_stats();
    let (call_count, points, hash) = fingerprint(&calls.borrow());
    assert_eq!(points, stats.source_points);
    assert_eq!(
        (
            call_count,
            points,
            hash,
            stats.source_points,
            stats.entry_requests,
            stats.cache_hits,
            fit.result.ranks.clone(),
            bits_hash(fit.result.errors.iter().copied()),
            bits_hash(readout),
        ),
        (
            34,
            108,
            5813809619728645369,
            108,
            3520,
            3412,
            vec![6, 4, 4, 4],
            7931925449773727380,
            13577608089754268083,
        )
    );

    // Byte fields: at the default limit nothing is evicted, so the payload is
    // exactly the matrix data of every evaluated point.
    assert_eq!(
        stats.payload_bytes,
        stats.source_points * SHAPE.rows * SHAPE.cols * std::mem::size_of::<f64>()
    );
    assert_eq!(
        stats.retained_bytes,
        stats.table_bytes + stats.payload_bytes
    );
}
