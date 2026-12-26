//! #1078: the context-scoped shortening accepts a tree it did not build.
//!
//! A tree loaded from disk or materialised by TCI carries no eager runtime of
//! its own, so the context-scoped entries adopt it before the sweeps. A tree
//! whose tensors are bound to a *different* context stays an error: re-binding
//! those would copy their storage.

use std::sync::Arc;

use tensor4all_core::{DynIndex, ExecutionContext, IdxTensor, IndexLike};
use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext};
use tensor4all_treetn::{CanonicalForm, CanonicalizationOptions, TreeTN, TruncationOptions};

const SITES: usize = 4;

fn cpu_context(workers: usize) -> ExecutionContext {
    ExecutionContext::Cpu(Arc::new(CpuExecutionContext::from_backend(
        CpuBackend::with_threads(workers).expect("CPU backend"),
    )))
}

fn chain(host_storage: bool, context: Option<&ExecutionContext>) -> TreeTN<IdxTensor, usize> {
    let sites: Vec<DynIndex> = (0..SITES).map(|_| DynIndex::new_dyn(2)).collect();
    let bonds: Vec<DynIndex> = (0..SITES - 1).map(|_| DynIndex::new_dyn(2)).collect();
    let mut tensors = Vec::with_capacity(SITES);
    for site in 0..SITES {
        let mut indices = vec![sites[site].clone()];
        if site > 0 {
            indices.push(bonds[site - 1].clone());
        }
        if site + 1 < SITES {
            indices.push(bonds[site].clone());
        }
        let len: usize = indices.iter().map(|index| index.dim()).product();
        let data = (0..len).map(|entry| 1.0 + 0.25 * entry as f64).collect();
        tensors.push(
            match (host_storage, context) {
                (true, _) => IdxTensor::from_dense_compact(indices, data),
                (false, Some(context)) => IdxTensor::from_dense_in(context, indices, data),
                (false, None) => IdxTensor::from_dense(indices, data),
            }
            .expect("site tensor"),
        );
    }
    TreeTN::from_tensors(tensors, (0..SITES).collect()).expect("tree")
}

fn assert_same_values(left: &TreeTN<IdxTensor, usize>, right: &TreeTN<IdxTensor, usize>) {
    let left = left.to_dense().expect("dense left");
    let right = right.to_dense().expect("dense right");
    assert!(
        left.isapprox(&right, 1e-12, 1e-12).expect("compare"),
        "the two dense readouts disagree"
    );
}

fn options(max_bond_dim: usize) -> TruncationOptions {
    TruncationOptions::default().with_max_bond_dim(max_bond_dim)
}

#[test]
fn truncate_in_adopts_host_storage_and_matches_the_context_free_result() {
    let context = cpu_context(2);
    let tree = chain(true, None);

    let in_context = tree
        .clone()
        .truncate_in([0], options(1), &context)
        .expect("context-scoped truncation of a host-storage tree");
    let plain = tree
        .truncate([0], options(1))
        .expect("context-free truncation");

    assert_eq!(in_context.link_dims(), vec![1; SITES - 1]);
    assert_eq!(in_context.link_dims(), plain.link_dims());
    assert_same_values(&in_context, &plain);
}

#[test]
fn adopt_into_in_binds_every_node_tensor_and_keeps_the_values() {
    let context = cpu_context(2);
    let mut tree = chain(true, None);
    let before = tree.clone();

    tree.adopt_into_in(&context).expect("adoption");

    for node in tree.node_indices() {
        tree.tensor(node)
            .expect("node tensor")
            .validate_context(&context)
            .expect("adopted tensor belongs to the context");
    }
    assert_same_values(&tree, &before);
}

#[test]
fn a_failed_adoption_leaves_the_network_unchanged() {
    let (first, second) = (cpu_context(2), cpu_context(2));
    let mut tree = chain(true, None);
    let nodes = tree.node_indices();
    let last = *nodes.last().expect("a node");
    let bound = tree
        .tensor(last)
        .expect("node tensor")
        .adopt_into(&first)
        .expect("adoption of one tensor");
    tree.replace_tensor(last, bound).expect("replacement");

    tree.adopt_into_in(&second)
        .expect_err("the last tensor belongs to another context");

    // Host storage is valid in any context, a tensor adopted into `second` only
    // in that one.
    for node in nodes {
        tree.tensor(node)
            .expect("node tensor")
            .validate_context(&first)
            .expect("no tensor moved to the second context");
    }
}

#[test]
fn truncate_in_rejects_a_tree_bound_to_a_different_context() {
    let first = cpu_context(2);
    let second = cpu_context(2);
    let tree = chain(false, Some(&first));

    let error = tree
        .truncate_in([0], options(1), &second)
        .expect_err("a tensor bound to another context cannot be adopted without a copy");

    assert!(
        format!("{error:#}").contains("different execution context"),
        "unexpected error: {error:#}"
    );
}

#[test]
fn adopt_into_in_keeps_the_canonical_form() {
    let context = cpu_context(2);
    let mut tree = chain(true, None)
        .canonicalize([1], CanonicalizationOptions::default())
        .expect("canonicalization");
    let before = tree.clone();
    assert_eq!(tree.canonical_form(), Some(CanonicalForm::Unitary));

    tree.adopt_into_in(&context).expect("adoption");

    assert_eq!(tree.canonical_region(), before.canonical_region());
    assert_eq!(tree.canonical_form(), before.canonical_form());
    // The claim holds: the centre alone carries the norm.
    let center = tree.tensor_by_name(&1).expect("centre").norm().unwrap();
    let dense = before.to_dense().unwrap().norm().unwrap();
    assert!((center / dense - 1.0).abs() < 1e-12);
}

#[test]
fn failed_adoption_leaves_the_tree_unchanged() {
    let first = cpu_context(2);
    let second = cpu_context(2);
    let mut tree = chain(true, None);
    // Bind the last node alone to another context.
    let last = SITES - 1;
    let bound = tree
        .tensor_by_name(&last)
        .expect("last tensor")
        .adopt_into(&first)
        .expect("adoption of one tensor");
    tree.replace_tensor_by_name(&last, bound)
        .expect("replacement");

    let error = tree
        .adopt_into_in(&second)
        .expect_err("the last tensor belongs to another context");

    let reason = std::iter::successors(Some(&error as &dyn std::error::Error), |e| e.source())
        .map(|e| e.to_string())
        .collect::<Vec<_>>()
        .join(": ");
    assert!(reason.contains("different execution context"), "{reason}");
    // Had the failed call moved any tensor to `second`, it could not go to `first`.
    tree.adopt_into_in(&first)
        .expect("no tensor was bound to the second context");
}
