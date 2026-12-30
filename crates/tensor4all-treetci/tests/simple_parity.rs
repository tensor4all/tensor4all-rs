use crate::common;

use anyhow::Result;
use common::{assert_complex_samples_close, assert_real_samples_close};
use num_complex::Complex64;
use tensor4all_core::{AnyScalar, ColMajorArrayRef, DynIndex, IdxTensor};
use tensor4all_treetci::{
    crossinterpolate2, DefaultProposer, GlobalIndexBatch, SimpleProposer, TreeTciEdge,
    TreeTciGraph, TreeTciOptions,
};
use tensor4all_treetn::TreeTN;

/// Kept local to the integration target: the unit tests share
/// `crate::test_support::sample_graph`, which is `#[cfg(test)]` and not
/// visible to integration binaries.
fn sample_graph() -> TreeTciGraph {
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

/// The deterministic sample points checked on `sample_graph`.
const SAMPLE_POINTS_7: [[usize; 7]; 6] = [
    [0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 1, 1],
    [1, 1, 1, 1, 0, 0, 0],
    [0, 1, 0, 1, 0, 1, 0],
    [1, 0, 1, 0, 1, 0, 1],
    [1, 1, 1, 1, 1, 1, 1],
];

/// The deterministic sample points checked on the two-site tree.
const SAMPLE_POINTS_2: [[usize; 2]; 4] = [[0, 0], [0, 1], [1, 0], [1, 1]];

fn batch_eval_from_point<T: Clone>(
    point_eval: impl Fn(&[usize]) -> T,
) -> impl Fn(GlobalIndexBatch<'_>) -> Result<Vec<T>> {
    move |batch: GlobalIndexBatch<'_>| {
        let mut values = Vec::with_capacity(batch.n_points());
        let mut point = vec![0usize; batch.n_sites()];
        for p in 0..batch.n_points() {
            for (s, slot) in point.iter_mut().enumerate() {
                *slot = batch.get(s, p).unwrap();
            }
            values.push(point_eval(&point));
        }
        Ok(values)
    }
}

/// Site indices of `tn` in evaluation order and the position of each site's
/// index in that order.
fn site_layout(tn: &TreeTN<IdxTensor, usize>, n_sites: usize) -> (Vec<DynIndex>, Vec<usize>) {
    let (indices, _vertices) = tn.all_site_indices().unwrap();
    let pos: Vec<usize> = (0..n_sites)
        .map(|v| {
            let site_index = tn.site_space(&v).unwrap().iter().next().unwrap();
            indices
                .iter()
                .position(|index| index == site_index)
                .unwrap()
        })
        .collect();
    (indices, pos)
}

/// Evaluate `tn` at one site-assignment point.
fn evaluate_point(
    tn: &TreeTN<IdxTensor, usize>,
    indices: &[DynIndex],
    pos: &[usize],
    point: &[usize],
) -> AnyScalar {
    let mut data = vec![0usize; indices.len()];
    for (v, &val) in point.iter().enumerate() {
        data[pos[v]] = val;
    }
    let shape = [indices.len(), 1];
    let values = ColMajorArrayRef::new(&data, &shape).unwrap();
    tn.evaluate(indices, values)
        .unwrap()
        .into_iter()
        .next()
        .unwrap()
}

#[test]
fn simple_tree_parity_matches_reference_points() {
    let f = |idx: &[usize]| {
        let norm_sq = idx.iter().map(|&x| (x + 1) * (x + 1)).sum::<usize>() as f64;
        1.0 / (1.0 + norm_sq)
    };

    let tensor4all_treetci::TreeTciRunResult {
        treetn: tn,
        ranks: _ranks,
        errors: _errors,
        ..
    } = crossinterpolate2(
        batch_eval_from_point(f),
        vec![2; 7],
        sample_graph(),
        vec![vec![0; 7]],
        TreeTciOptions {
            tolerance: 1e-8,
            max_iter: 10,
            max_bond_dim: Some(5),
            scale_tolerance: true,
            ..Default::default()
        },
        Some(0),
        &SimpleProposer::seeded(0),
        &mut (),
    )
    .unwrap();

    let (indices, pos) = site_layout(&tn, 7);
    let got = SAMPLE_POINTS_7
        .into_iter()
        .map(|point| (point, evaluate_point(&tn, &indices, &pos, &point).real()))
        .collect::<Vec<_>>();
    assert_real_samples_close(&got, &f, 1e-8);
}

#[test]
fn simple_tree_product_function_is_exact_on_branching_tree() {
    let f = |idx: &[usize]| idx.iter().fold(1.0, |acc, &x| acc * (x as f64 + 1.0));

    let tensor4all_treetci::TreeTciRunResult {
        treetn: tn,
        ranks: _ranks,
        errors: _errors,
        ..
    } = crossinterpolate2(
        batch_eval_from_point(f),
        vec![2; 7],
        sample_graph(),
        vec![vec![0; 7]],
        TreeTciOptions {
            tolerance: 1e-12,
            max_iter: 8,
            max_bond_dim: Some(2),
            scale_tolerance: true,
            ..Default::default()
        },
        Some(0),
        &DefaultProposer,
        &mut (),
    )
    .unwrap();

    let (indices, pos) = site_layout(&tn, 7);
    let got = SAMPLE_POINTS_7
        .into_iter()
        .map(|point| (point, evaluate_point(&tn, &indices, &pos, &point).real()))
        .collect::<Vec<_>>();
    assert_real_samples_close(&got, &f, 1e-12);
}

#[test]
fn simple_tree_complex_product_function_is_exact_on_branching_tree() {
    let f = |idx: &[usize]| {
        idx.iter().fold(Complex64::new(1.0, 0.0), |acc, &x| {
            acc * Complex64::new(x as f64 + 1.0, 2.0 * x as f64 + 1.0)
        })
    };

    let tensor4all_treetci::TreeTciRunResult {
        treetn: tn,
        ranks: _ranks,
        errors: _errors,
        ..
    } = crossinterpolate2(
        batch_eval_from_point(f),
        vec![2; 7],
        sample_graph(),
        vec![vec![0; 7]],
        TreeTciOptions {
            tolerance: 1e-12,
            max_iter: 8,
            max_bond_dim: Some(2),
            scale_tolerance: true,
            ..Default::default()
        },
        Some(0),
        &DefaultProposer,
        &mut (),
    )
    .unwrap();

    let (indices, pos) = site_layout(&tn, 7);
    let got = SAMPLE_POINTS_7
        .into_iter()
        .map(|point| {
            let value = evaluate_point(&tn, &indices, &pos, &point);
            (point, Complex64::new(value.real(), value.imag()))
        })
        .collect::<Vec<_>>();
    assert_complex_samples_close(&got, &f, 1e-12);
}

#[test]
fn simple_tree_complex_product_function_is_exact_on_two_site_tree() {
    let graph = TreeTciGraph::new(2, &[TreeTciEdge::new(0, 1)]).unwrap();
    let f = |idx: &[usize]| {
        idx.iter().fold(Complex64::new(1.0, 0.0), |acc, &x| {
            acc * Complex64::new(x as f64 + 1.0, 2.0 * x as f64 + 1.0)
        })
    };

    let tensor4all_treetci::TreeTciRunResult {
        treetn: tn,
        ranks: _ranks,
        errors: _errors,
        ..
    } = crossinterpolate2(
        batch_eval_from_point(f),
        vec![2; 2],
        graph,
        vec![vec![0; 2]],
        TreeTciOptions {
            tolerance: 1e-12,
            max_iter: 8,
            max_bond_dim: Some(2),
            scale_tolerance: true,
            ..Default::default()
        },
        Some(0),
        &DefaultProposer,
        &mut (),
    )
    .unwrap();

    let (indices, pos) = site_layout(&tn, 2);
    let got = SAMPLE_POINTS_2
        .into_iter()
        .map(|point| {
            let value = evaluate_point(&tn, &indices, &pos, &point);
            (point, Complex64::new(value.real(), value.imag()))
        })
        .collect::<Vec<_>>();
    assert_complex_samples_close(&got, &f, 1e-12);
}
