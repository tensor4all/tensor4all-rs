use crate::{TreeTciEdge, TreeTciGraph};
use num_complex::Complex64;

pub(crate) fn assert_scalar_close(actual: f64, expected: f64, max_sample: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol * max_sample.max(1.0),
        "got {}, expected {}, tol {}, max_sample {}",
        actual,
        expected,
        tol,
        max_sample
    );
}

pub(crate) fn assert_complex_slice_close(
    actual: &[Complex64],
    expected: &[Complex64],
    max_sample: f64,
    tol: f64,
) {
    let max_diff = actual
        .iter()
        .zip(expected.iter())
        .map(|(actual, expected)| (*actual - *expected).norm())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff <= tol * max_sample.max(1.0),
        "maxabs diff {} exceeds tol {} * max_sample {}",
        max_diff,
        tol,
        max_sample
    );
}

/// The 7-site branching fixture shared by the crate's unit tests: sites 1 and
/// 4 have degree 3.
pub(crate) fn sample_graph() -> TreeTciGraph {
    TreeTciGraph::new(
        7,
        &[
            TreeTciEdge::new(0, 1),
            TreeTciEdge::new(1, 2),
            TreeTciEdge::new(1, 3),
            TreeTciEdge::new(3, 4),
            TreeTciEdge::new(4, 5),
            TreeTciEdge::new(4, 6),
        ],
    )
    .unwrap()
}

/// The deterministic global pivots used with [`sample_graph`]: the all-zero
/// point and the alternating point.
pub(crate) fn sample_pivots() -> Vec<Vec<usize>> {
    vec![vec![0; 7], vec![1, 0, 1, 0, 1, 0, 1]]
}

pub(crate) fn two_site_graph() -> TreeTciGraph {
    TreeTciGraph::new(2, &[TreeTciEdge::new(0, 1)]).unwrap()
}

/// Star topology with junction 0 and leaves 1, 2, 3; the caller chooses the
/// local dimensions.
pub(crate) fn star_graph() -> TreeTciGraph {
    TreeTciGraph::new(
        4,
        &[
            TreeTciEdge::new(0, 1),
            TreeTciEdge::new(0, 2),
            TreeTciEdge::new(0, 3),
        ],
    )
    .unwrap()
}

#[cfg(test)]
mod tests;
