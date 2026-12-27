use std::cell::Cell;

use super::super::{
    zipup_control::Complete, ContractionOptions, ContractionTopology, GlobalLeaves, IdentityNodes,
    LeafOps,
};
use crate::{hadamard, CanonicalForm, SelectedIndexContractionError, TreeTN, TreeTNOperationError};
use tensor4all_core::{
    DynIndex, FactorizeOptions, FactorizeResult, IdxTensor, IndexLike, SvdTruncationPolicy,
};

struct CountedLeaves<'a> {
    base: &'a dyn LeafOps<IdxTensor>,
    contractions: Cell<usize>,
}

impl<'a> CountedLeaves<'a> {
    fn new(base: &'a dyn LeafOps<IdxTensor>) -> Self {
        Self {
            base,
            contractions: Cell::new(0),
        }
    }

    fn record_contraction(&self) {
        self.contractions.set(self.contractions.get() + 1);
    }
}

impl LeafOps<IdxTensor> for CountedLeaves<'_> {
    fn contract_pair(&self, lhs: &IdxTensor, rhs: &IdxTensor) -> anyhow::Result<IdxTensor> {
        self.record_contraction();
        self.base.contract_pair(lhs, rhs)
    }

    fn contract_list(&self, tensors: &[IdxTensor]) -> anyhow::Result<IdxTensor> {
        self.record_contraction();
        self.base.contract_list(tensors)
    }

    fn contract_refs(&self, tensors: &[&IdxTensor]) -> anyhow::Result<IdxTensor> {
        self.record_contraction();
        self.base.contract_refs(tensors)
    }

    fn outer_product(&self, lhs: &IdxTensor, rhs: &IdxTensor) -> anyhow::Result<IdxTensor> {
        self.record_contraction();
        self.base.outer_product(lhs, rhs)
    }

    fn factorize(
        &self,
        tensor: &IdxTensor,
        left: &[DynIndex],
        options: &FactorizeOptions,
    ) -> anyhow::Result<FactorizeResult<IdxTensor>> {
        self.base.factorize(tensor, left, options)
    }

    fn factorize_auto(
        &self,
        tensor: &IdxTensor,
        left: &[DynIndex],
        options: &FactorizeOptions,
    ) -> anyhow::Result<FactorizeResult<IdxTensor>> {
        self.base.factorize_auto(tensor, left, options)
    }
}

fn make_tree(
    edges: &[(usize, usize)],
    bond_dim: usize,
    site_dim: usize,
) -> (TreeTN<IdxTensor, usize>, Vec<DynIndex>) {
    let node_count = edges
        .iter()
        .flat_map(|(left, right)| [*left, *right])
        .max()
        .unwrap()
        + 1;
    let sites: Vec<_> = (0..node_count)
        .map(|_| DynIndex::new_dyn(site_dim))
        .collect();
    let bonds: Vec<_> = edges.iter().map(|_| DynIndex::new_dyn(bond_dim)).collect();
    let tensors = (0..node_count)
        .map(|node| {
            let mut indices = vec![sites[node].clone()];
            for (edge, (left, right)) in edges.iter().enumerate() {
                if *left == node || *right == node {
                    indices.push(bonds[edge].clone());
                }
            }
            let entries = indices.iter().map(|index| index.dim()).product();
            IdxTensor::from_dense(indices, vec![1.0; entries]).unwrap()
        })
        .collect();
    let tree = TreeTN::from_tensors(tensors, (0..node_count).collect()).unwrap();
    (tree, sites)
}

fn exact_zipup(
    left: &TreeTN<IdxTensor, usize>,
    right: &TreeTN<IdxTensor, usize>,
    center: usize,
    max_block_entries: Option<usize>,
    leaves: &dyn LeafOps<IdxTensor>,
) -> anyhow::Result<TreeTN<IdxTensor, usize>> {
    left.contract_zipup_controlled(
        right,
        &center,
        CanonicalForm::Unitary,
        Some(SvdTruncationPolicy::new(0.0)),
        None,
        max_block_entries,
        ContractionTopology::PruneScalarSubtrees,
        &IdentityNodes::new(),
        leaves,
        Complete,
    )
}

fn assert_same_values(left: &TreeTN<IdxTensor, usize>, right: &TreeTN<IdxTensor, usize>) {
    let left_values = left.contract_to_tensor().unwrap().to_vec::<f64>().unwrap();
    let right_values = right.contract_to_tensor().unwrap().to_vec::<f64>().unwrap();
    assert_eq!(left_values.len(), right_values.len());
    for (left, right) in left_values.into_iter().zip(right_values) {
        assert!((left - right).abs() < 1.0e-10, "{left} != {right}");
    }
}

#[test]
fn exact_zipup_checks_chain_and_general_tree_blocks_before_contracting() {
    const BOND_DIM: usize = 8;
    const SITE_DIM: usize = 4;
    const FIRST_BLOCK_ENTRIES: usize = SITE_DIM * SITE_DIM * BOND_DIM * BOND_DIM;
    const MAX_BLOCK_ENTRIES: usize = SITE_DIM * SITE_DIM * (SITE_DIM * SITE_DIM).pow(2);
    assert_eq!(ContractionOptions::default().max_block_entries, None);
    let cases = [
        ("chain", vec![(0, 1), (1, 2)]),
        ("tree", vec![(0, 2), (1, 2)]),
    ];

    for (name, edges) in cases {
        let (left, _) = make_tree(&edges, BOND_DIM, SITE_DIM);
        let (right, _) = make_tree(&edges, BOND_DIM, SITE_DIM);
        let base = GlobalLeaves;
        let counted = CountedLeaves::new(&base);

        let error = exact_zipup(&left, &right, 2, Some(FIRST_BLOCK_ENTRIES - 1), &counted)
            .expect_err("oversized exact block must fail");
        assert_eq!(
            counted.contractions.get(),
            0,
            "{name}: block allocated before check"
        );
        let error = error
            .downcast_ref::<TreeTNOperationError>()
            .expect("block error remains typed");
        match error {
            TreeTNOperationError::ZipupBlockEntriesLimitExceeded {
                node,
                entries,
                max_block_entries,
                ..
            } => {
                assert!(node == "0" || node == "1", "{name}: node {node}");
                assert_eq!(*entries, FIRST_BLOCK_ENTRIES, "{name}");
                assert_eq!(*max_block_entries, FIRST_BLOCK_ENTRIES - 1, "{name}");
            }
            other => panic!("{name}: unexpected error {other:?}"),
        }

        let equal_limit_leaves = CountedLeaves::new(&base);
        let equal_limit = exact_zipup(
            &left,
            &right,
            2,
            Some(MAX_BLOCK_ENTRIES),
            &equal_limit_leaves,
        )
        .expect("a block equal to the limit is allowed");
        assert!(equal_limit_leaves.contractions.get() > 0, "{name}");

        let no_limit_leaves = CountedLeaves::new(&base);
        let no_limit = exact_zipup(&left, &right, 2, None, &no_limit_leaves)
            .expect("None keeps the existing exact zip-up behavior");
        assert!(no_limit_leaves.contractions.get() > 0, "{name}");
        assert_same_values(&equal_limit, &no_limit);
    }
}

#[test]
fn block_entry_count_overflow_is_typed_and_zero_dimensions_do_not_overflow() {
    assert_eq!(super::super::checked_entry_product(&[usize::MAX, 2]), None);
    assert_eq!(
        super::super::checked_entry_product(&[usize::MAX, 2, 0]),
        Some(0)
    );

    let error = super::super::check_planned_block_entries("node-7", None, 100)
        .expect_err("overflow must be rejected");
    let error = error
        .downcast_ref::<TreeTNOperationError>()
        .expect("overflow error remains typed");
    assert!(matches!(
        error,
        TreeTNOperationError::ZipupBlockEntriesOverflow {
            node,
            max_block_entries: 100,
            ..
        } if node == "node-7"
    ));
}

#[test]
fn hadamard_preserves_the_typed_block_limit_error() {
    let edges = [(0, 1), (1, 2)];
    let (left, left_sites) = make_tree(&edges, 40, 20);
    let (right, right_sites) = make_tree(&edges, 40, 20);
    let pairs: Vec<_> = left_sites.into_iter().zip(right_sites).collect();
    let options = ContractionOptions::zipup()
        .with_svd_policy(SvdTruncationPolicy::new(0.0))
        .with_max_block_entries(0);

    let error = hadamard(&left, &right, &pairs, &2, options).unwrap_err();
    match error {
        SelectedIndexContractionError::ZipupBlockEntriesLimitExceeded {
            node,
            entries,
            max_block_entries,
            ..
        } => {
            assert!(node == "0" || node == "1");
            assert!(entries > max_block_entries);
            assert_eq!(max_block_entries, 0);
        }
        other => panic!("unexpected error: {other:?}"),
    }
}
