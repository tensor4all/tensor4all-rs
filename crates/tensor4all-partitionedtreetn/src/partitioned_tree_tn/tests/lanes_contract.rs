//! Unit tests for `lanes_contract` cooperative cancellation (#1495).

use std::sync::atomic::Ordering;

use hataori_tenferro::TenferroLanes;
use tenferro_cpu::CpuEngine;
use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_treetn::contraction::ContractionOptions;
use tensor4all_treetn::TreeTN;

use super::super::lanes_contract::LANE_CONTRACTED_PAIRS;
use super::super::{PartitionedContractionOptions, PartitionedTreeTN};
use crate::error::PartitionedTreeTNError;
use crate::projector::Projector;
use crate::subdomain_tree_tn::SubDomainTreeTN;

#[test]
fn lane_contract_cooperatively_cancels_later_items_after_first_error() {
    // 4 output groups (x = 0, 1, 2, 3), each receiving 2 compatible pairs
    // (k = 0, 1) -> 8 total pairs if uncancelled. With group_sum_limit_bytes = 1
    // on 1 lane, item 0 (x = 0) contracts its 2 pairs, fails GroupSumLimit,
    // sets `first_error_idx = 0`, and items 1, 2, 3 must execute ZERO pair
    // contractions.
    let x = DynIndex::new_dyn(4);
    let k = DynIndex::new_dyn(2);
    let y = DynIndex::new_dyn(2);
    let z = DynIndex::new_dyn(2);
    let b_left = DynIndex::new_dyn(2);
    let b_right = DynIndex::new_dyn(2);

    let make_left_tree = |seed: f64| {
        let t0 = IdxTensor::from_dense(
            vec![x.clone(), k.clone(), b_left.clone()],
            (0..16).map(|i| (i as f64 + seed).sin()).collect::<Vec<_>>(),
        )
        .expect("lt0");
        let t1 = IdxTensor::from_dense(
            vec![b_left.clone(), y.clone()],
            (0..4).map(|i| (i as f64 + seed).cos()).collect::<Vec<_>>(),
        )
        .expect("lt1");
        TreeTN::from_tensors(vec![t0, t1], vec![0usize, 1usize]).expect("lt")
    };
    let make_right_tree = |seed: f64| {
        let t0 = IdxTensor::from_dense(
            vec![k.clone(), b_right.clone()],
            (0..4).map(|i| (i as f64 + seed).sin()).collect::<Vec<_>>(),
        )
        .expect("rt0");
        let t1 = IdxTensor::from_dense(
            vec![b_right.clone(), z.clone()],
            (0..4).map(|i| (i as f64 + seed).cos()).collect::<Vec<_>>(),
        )
        .expect("rt1");
        TreeTN::from_tensors(vec![t0, t1], vec![0usize, 1usize]).expect("rt")
    };

    let mut left_patches = Vec::new();
    for ix in 0..4usize {
        for ik in 0..2usize {
            let proj = Projector::from_pairs([(x.clone(), ix), (k.clone(), ik)]).expect("lp");
            left_patches.push(
                SubDomainTreeTN::new(make_left_tree((ix * 2 + ik) as f64 + 1.0), proj).expect("ls"),
            );
        }
    }
    let mut right_patches = Vec::new();
    for ik in 0..2usize {
        let proj = Projector::from_pairs([(k.clone(), ik)]).expect("rp");
        right_patches
            .push(SubDomainTreeTN::new(make_right_tree(ik as f64 + 10.0), proj).expect("rs"));
    }
    let left = PartitionedTreeTN::from_subdomains(left_patches).expect("left");
    let right = PartitionedTreeTN::from_subdomains(right_patches).expect("right");

    let opts = PartitionedContractionOptions {
        contraction: ContractionOptions::zipup().with_max_bond_dim(4),
        group_sum_limit_bytes: 1,
        ..PartitionedContractionOptions::default()
    };
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial()]).expect("1 lane");

    LANE_CONTRACTED_PAIRS.store(0, Ordering::SeqCst);
    let err = left
        .contract_on_lanes(&right, &0, opts, None, &mut lanes)
        .expect_err("group_sum_limit_bytes=1 must fail on item 0");
    let contracted_pairs = LANE_CONTRACTED_PAIRS.load(Ordering::SeqCst);

    assert!(
        matches!(err, PartitionedTreeTNError::GroupSumLimit { terms: 2, .. }),
        "expected GroupSumLimit(terms=2), got {err:?}"
    );
    assert_eq!(
        contracted_pairs, 2,
        "cooperative cancellation must skip items 1..3 after item 0 fails; expected 2 pairs, got {contracted_pairs}"
    );
}
