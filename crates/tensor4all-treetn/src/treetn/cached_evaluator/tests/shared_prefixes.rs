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

/// What the first folds of one kernel call cost.
#[derive(Debug, PartialEq)]
struct FirstFold {
    /// GEMM columns, summed over the physical groups.
    columns: usize,
    /// Points whose first-child message was looked up.
    lookups: usize,
}

/// Runs `kernel` and returns its output with the cost of its first folds.
fn counted<T>(kernel: impl FnOnce() -> Result<Vec<T>>) -> (Vec<T>, FirstFold) {
    BRANCH_PREFIX_COLUMNS.set(0);
    BRANCH_PREFIX_LOOKUPS.set(0);
    let output = kernel().unwrap();
    let cost = FirstFold {
        columns: BRANCH_PREFIX_COLUMNS.get(),
        lookups: BRANCH_PREFIX_LOOKUPS.get(),
    };
    (output, cost)
}

/// Physical value of every point: 0 and 1 in turn.
fn two_values() -> Vec<usize> {
    (0..N_POINTS).map(|point| point % 2).collect()
}

/// The two-child kernel against the kernel that folds child 1 once per point.
/// Returns the cost of its first folds.
fn two_child_kernel<T: KernelScalar>(
    physical_values: &[usize],
    child1_assignments: &[usize],
) -> FirstFold {
    let physical_dim = physical_values.iter().max().unwrap() + 1;
    let spec = BranchContractionSpec {
        strides: [1, 6, 6 * physical_dim, 24 * physical_dim],
        parent_axis: 0,
        physical_axis: 1,
        child_axis_1: 2,
        child_axis_2: 3,
        parent_dim: 6,
        child_dim_1: 4,
        child_dim_2: 5,
    };
    let raw = (0..6 * physical_dim * 4 * 5)
        .map(T::sample)
        .collect::<Vec<_>>();
    let child1_columns = columns::<T>(child1_assignments, spec.child_dim_1);
    let child2_columns = columns::<T>(&(0..N_POINTS).collect::<Vec<_>>(), spec.child_dim_2);
    let per_point = TreeTNCachedEvaluator::<usize>::grouped_branch_message_contraction(
        &mut CachedEvaluationRoute::global(),
        spec,
        &raw,
        physical_values,
        &child1_columns,
        &child2_columns,
    )
    .unwrap();
    let (shared, cost) = counted(|| {
        TreeTNCachedEvaluator::<usize>::grouped_branch_message_contraction_cached(
            &mut CachedEvaluationRoute::global(),
            &mut PreparedBranchSliceCache::new(0),
            &0,
            &1,
            T::KIND,
            BranchMessageBatch {
                spec,
                raw: &raw,
                physical_values,
                child1_columns: &child1_columns,
                child1_assignments,
                child2_columns: &child2_columns,
            },
        )
    });
    assert_equal_to_rounding(&shared, &per_point);
    cost
}

/// The three-child kernel against the flat kernel, which walks every point.
/// Returns the cost of its first folds.
fn three_child_kernel<T: KernelScalar>(
    physical_values: &[usize],
    first_assignments: &[usize],
) -> FirstFold {
    let physical_dim = physical_values.iter().max().unwrap() + 1;
    let spec = MultiBranchContractionSpec {
        strides: vec![1, 6, 6 * physical_dim, 24 * physical_dim, 72 * physical_dim],
        parent_axis: 0,
        physical_axis: 1,
        child_axes: vec![2, 3, 4],
        parent_dim: 6,
        child_dims: vec![4, 3, 2],
    };
    let raw = (0..6 * physical_dim * 4 * 3 * 2)
        .map(T::sample)
        .collect::<Vec<_>>();
    let own = (0..N_POINTS).collect::<Vec<_>>();
    let child_columns = vec![
        columns::<T>(first_assignments, 4),
        columns::<T>(&own, 3),
        columns::<T>(&own, 2),
    ];
    let per_point =
        scalar_multi_branch_message_contraction(&spec, &raw, physical_values, &child_columns)
            .unwrap();
    let (shared, cost) = counted(|| {
        grouped_multi_branch_message_contraction(
            &mut CachedEvaluationRoute::global(),
            &spec,
            &raw,
            physical_values,
            &child_columns,
            first_assignments,
        )
    });
    assert_equal_to_rounding(&shared, &per_point);
    cost
}

/// Both kernels, for both scalar types, fold the first child at this cost.
fn assert_first_fold(physical_values: &[usize], assignments: &[usize], expected: FirstFold) {
    for cost in [
        two_child_kernel::<f64>(physical_values, assignments),
        two_child_kernel::<Complex64>(physical_values, assignments),
        three_child_kernel::<f64>(physical_values, assignments),
        three_child_kernel::<Complex64>(physical_values, assignments),
    ] {
        assert_eq!(cost, expected);
    }
}

/// 48 points name six first-child messages, three under each physical value.
#[test]
fn points_sharing_a_prefix_share_one_gemm_column() {
    let assignments = (0..N_POINTS).map(|point| point % 6).collect::<Vec<_>>();
    let expected = FirstFold {
        columns: 6,
        lookups: N_POINTS,
    };
    assert_first_fold(&two_values(), &assignments, expected);
}

/// One message under both physical values is two prefixes: the slices differ.
#[test]
fn a_message_is_shared_only_within_one_physical_value() {
    let expected = FirstFold {
        columns: 2,
        lookups: N_POINTS,
    };
    assert_first_fold(&two_values(), &[3; N_POINTS], expected);
}

/// Without a shared prefix the GEMM keeps one column per point.
#[test]
fn points_without_a_shared_prefix_keep_one_gemm_column_each() {
    let assignments = (0..N_POINTS).rev().collect::<Vec<_>>();
    let expected = FirstFold {
        columns: N_POINTS,
        lookups: N_POINTS,
    };
    assert_first_fold(&two_values(), &assignments, expected);
}

/// A point alone under its physical value has nothing to share: no lookup, even
/// when every point names the same message.
#[test]
fn a_point_alone_under_its_physical_value_is_not_looked_up() {
    let own_value = (0..N_POINTS).rev().collect::<Vec<_>>();
    for assignments in [vec![3; N_POINTS], (0..N_POINTS).collect()] {
        let expected = FirstFold {
            columns: N_POINTS,
            lookups: 0,
        };
        assert_first_fold(&own_value, &assignments, expected);
    }
}

/// Groups of 8, 4 and 1 points in one call: the groups with something to share
/// number their messages from zero, whatever an earlier group left behind.
#[test]
fn groups_of_different_sizes_number_their_messages_independently() {
    let physical_values = (0..N_POINTS)
        .map(|point| match point {
            0..32 => point % 4,
            32..40 => 4 + point % 2,
            _ => point,
        })
        .collect::<Vec<_>>();
    let assignments = (0..N_POINTS).map(|point| point / 4 % 3).collect::<Vec<_>>();
    // Values 0..4: 8 points on 3 messages. Values 4 and 5: 4 points on 2 messages. 8 single points.
    let expected = FirstFold {
        columns: 4 * 3 + 2 * 2 + 8,
        lookups: 40,
    };
    assert_first_fold(&physical_values, &assignments, expected);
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
