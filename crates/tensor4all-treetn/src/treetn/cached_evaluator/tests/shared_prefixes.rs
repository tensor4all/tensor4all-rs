//! The grouped branch kernels fold a node's first child once per distinct
//! (physical value, first-child message) prefix, not once per point (#1962).

use super::edge_cut::typed_tree_from_edges;
use super::*;

/// A kernel scalar: deterministic values and a distance.
trait KernelScalar:
    BlasMul + Copy + Default + std::ops::AddAssign + std::ops::Mul<Output = Self>
{
    const KIND: ScalarKind;
    fn sample(value: usize) -> Self;
    fn distance(self, other: Self) -> f64;
}

impl KernelScalar for f64 {
    const KIND: ScalarKind = ScalarKind::F64;
    fn sample(value: usize) -> Self {
        (value % 17) as f64 * 0.25 - 2.0
    }
    fn distance(self, other: Self) -> f64 {
        (self - other).abs()
    }
}

impl KernelScalar for Complex64 {
    const KIND: ScalarKind = ScalarKind::C64;
    fn sample(value: usize) -> Self {
        Complex64::new(f64::sample(value), f64::sample(3 * value + 1))
    }
    fn distance(self, other: Self) -> f64 {
        (self - other).norm()
    }
}

/// Message columns of dimension `dim` for points reading `assignments`: equal
/// assignments give equal columns.
fn columns<T: KernelScalar>(assignments: &[usize], dim: usize) -> Vec<T> {
    assignments
        .iter()
        .flat_map(|&assignment| (0..dim).map(move |row| T::sample(7 * assignment + 5 * row)))
        .collect()
}

fn assert_equal_to_rounding<T: KernelScalar>(actual: &[T], expected: &[T]) {
    assert_eq!(actual.len(), expected.len());
    let worst = actual
        .iter()
        .zip(expected)
        .map(|(&actual, &expected)| actual.distance(expected))
        .fold(0.0, f64::max);
    // Entries reach about 500; the sums have 20 terms.
    assert!(worst <= 1.0e-11, "kernels differ by {worst:.2e}");
}

const N_POINTS: usize = 48;

/// Physical value of every point: 0 and 1 in turn.
fn physical_values() -> Vec<usize> {
    (0..N_POINTS).map(|point| point % 2).collect()
}

/// The two-child kernel against the kernel that folds child 1 once per point.
/// Returns the GEMM columns it asked for.
fn two_child_kernel_columns<T: KernelScalar>(child1_assignments: &[usize]) -> usize {
    let spec = BranchContractionSpec {
        strides: [1, 6, 12, 48],
        parent_axis: 0,
        physical_axis: 1,
        child_axis_1: 2,
        child_axis_2: 3,
        parent_dim: 6,
        child_dim_1: 4,
        child_dim_2: 5,
    };
    let raw = (0..6 * 2 * 4 * 5).map(T::sample).collect::<Vec<_>>();
    let physical_values = physical_values();
    let child1_columns = columns::<T>(child1_assignments, spec.child_dim_1);
    let child2_columns = columns::<T>(&(0..N_POINTS).collect::<Vec<_>>(), spec.child_dim_2);
    let per_point = TreeTNCachedEvaluator::<usize>::grouped_branch_message_contraction(
        &mut CachedEvaluationRoute::global(),
        spec,
        &raw,
        &physical_values,
        &child1_columns,
        &child2_columns,
    )
    .unwrap();
    BRANCH_PREFIX_COLUMNS.set(0);
    let shared = TreeTNCachedEvaluator::<usize>::grouped_branch_message_contraction_cached(
        &mut CachedEvaluationRoute::global(),
        &mut PreparedBranchSliceCache::new(0),
        &0,
        &1,
        T::KIND,
        BranchMessageBatch {
            spec,
            raw: &raw,
            physical_values: &physical_values,
            child1_columns: &child1_columns,
            child1_assignments,
            child2_columns: &child2_columns,
        },
    )
    .unwrap();
    assert_equal_to_rounding(&shared, &per_point);
    BRANCH_PREFIX_COLUMNS.get()
}

/// The three-child kernel against the flat kernel, which walks every point.
/// Returns the GEMM columns it asked for.
fn three_child_kernel_columns<T: KernelScalar>(first_assignments: &[usize]) -> usize {
    let spec = MultiBranchContractionSpec {
        strides: vec![1, 6, 12, 48, 144],
        parent_axis: 0,
        physical_axis: 1,
        child_axes: vec![2, 3, 4],
        parent_dim: 6,
        child_dims: vec![4, 3, 2],
    };
    let raw = (0..6 * 2 * 4 * 3 * 2).map(T::sample).collect::<Vec<_>>();
    let physical_values = physical_values();
    let own = (0..N_POINTS).collect::<Vec<_>>();
    let child_columns = vec![
        columns::<T>(first_assignments, 4),
        columns::<T>(&own, 3),
        columns::<T>(&own, 2),
    ];
    let per_point =
        scalar_multi_branch_message_contraction(&spec, &raw, &physical_values, &child_columns)
            .unwrap();
    BRANCH_PREFIX_COLUMNS.set(0);
    let shared = grouped_multi_branch_message_contraction(
        &mut CachedEvaluationRoute::global(),
        &spec,
        &raw,
        &physical_values,
        &child_columns,
        first_assignments,
    )
    .unwrap();
    assert_equal_to_rounding(&shared, &per_point);
    BRANCH_PREFIX_COLUMNS.get()
}

/// 48 points name six first-child messages, three under each physical value.
#[test]
fn points_sharing_a_prefix_share_one_gemm_column() {
    let assignments = (0..N_POINTS).map(|point| point % 6).collect::<Vec<_>>();
    assert_eq!(two_child_kernel_columns::<f64>(&assignments), 6);
    assert_eq!(two_child_kernel_columns::<Complex64>(&assignments), 6);
    assert_eq!(three_child_kernel_columns::<f64>(&assignments), 6);
    assert_eq!(three_child_kernel_columns::<Complex64>(&assignments), 6);
}

/// One message under both physical values is two prefixes: the slices differ.
#[test]
fn a_message_is_shared_only_within_one_physical_value() {
    let assignments = vec![3; N_POINTS];
    assert_eq!(two_child_kernel_columns::<f64>(&assignments), 2);
    assert_eq!(three_child_kernel_columns::<f64>(&assignments), 2);
}

/// Without a shared prefix the GEMM keeps one column per point.
#[test]
fn points_without_a_shared_prefix_keep_one_gemm_column_each() {
    let assignments = (0..N_POINTS).rev().collect::<Vec<_>>();
    assert_eq!(two_child_kernel_columns::<f64>(&assignments), N_POINTS);
    assert_eq!(
        two_child_kernel_columns::<Complex64>(&assignments),
        N_POINTS
    );
    assert_eq!(three_child_kernel_columns::<f64>(&assignments), N_POINTS);
    assert_eq!(
        three_child_kernel_columns::<Complex64>(&assignments),
        N_POINTS
    );
}

/// A batch read through the leaf 0 next to the hub 1, whose children carry the
/// chains 2 - 3 and 4 - 5: the hub's 32 assignments have 2 x 4 prefixes.
#[test]
fn evaluator_folds_a_branch_nodes_first_child_once_per_prefix() {
    let (tree, indices) =
        typed_tree_from_edges::<Complex64>(&[(0, 1), (1, 2), (2, 3), (1, 4), (4, 5)], &[8; 5]);
    let evaluate = |points: &[usize]| {
        let shape = [6, points.len() / 6];
        let points = ColMajorArrayRef::new(points, &shape).unwrap();
        let mut evaluator = TreeTNCachedEvaluator::new(
            &tree,
            &indices,
            CachedEvaluatorOptions {
                center: Some(0),
                ..Default::default()
            },
        )
        .unwrap();
        BRANCH_PREFIX_COLUMNS.set(0);
        let actual = evaluator.evaluate_batched(points).unwrap();
        assert_scalars_close(&actual, &tree.evaluate(&indices, points).unwrap());
        BRANCH_PREFIX_COLUMNS.get()
    };
    let all = (0..64usize)
        .flat_map(|bits| (0..6).map(move |site| (bits >> site) & 1))
        .collect::<Vec<_>>();
    assert_eq!(evaluate(&all), 8);
    // The second chain repeats the first: eight assignments, no shared prefix.
    let diagonal = (0..8usize)
        .flat_map(|bits| {
            [
                0,
                bits & 1,
                bits >> 1 & 1,
                bits >> 2,
                bits >> 1 & 1,
                bits >> 2,
            ]
        })
        .collect::<Vec<_>>();
    assert_eq!(evaluate(&diagonal), 8);
}
