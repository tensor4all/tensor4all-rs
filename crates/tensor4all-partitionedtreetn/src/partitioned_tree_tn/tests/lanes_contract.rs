//! Unit tests for `lanes_contract` cooperative cancellation (#1495).

use hataori_tenferro::TenferroLanes;
use tenferro_cpu::CpuEngine;
use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_treetn::contraction::ContractionOptions;
use tensor4all_treetn::TreeTN;

use super::super::{PartitionedContractionOptions, PartitionedTreeTN};
use super::count_pairs;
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

    let (result, contracted_pairs) =
        count_pairs(|| left.contract_on_lanes(&right, &0, opts, None, &mut lanes));
    let err = result.expect_err("group_sum_limit_bytes=1 must fail on item 0");

    assert!(
        matches!(err, PartitionedTreeTNError::GroupSumLimit { terms: 2, .. }),
        "expected GroupSumLimit(terms=2), got {err:?}"
    );
    assert_eq!(
        contracted_pairs, 2,
        "cooperative cancellation must skip items 1..3 after item 0 fails; expected 2 pairs, got {contracted_pairs}"
    );
}

fn bit_chain_with_values(
    k: &DynIndex,
    k_values: [f64; 2],
    bits: &[DynIndex],
    bit_values: [f64; 2],
) -> TreeTN<IdxTensor, usize> {
    let bonds: Vec<DynIndex> = (0..bits.len())
        .map(|_| DynIndex::new_bond(1).unwrap())
        .collect();
    let mut tensors = Vec::with_capacity(bits.len() + 1);
    tensors
        .push(IdxTensor::from_dense(vec![k.clone(), bonds[0].clone()], k_values.to_vec()).unwrap());
    for (i, bit) in bits.iter().enumerate() {
        let mut inds = vec![bonds[i].clone(), bit.clone()];
        if i + 1 < bits.len() {
            inds.push(bonds[i + 1].clone());
        }
        let values = if bit.dim == 1 {
            vec![bit_values[0]]
        } else {
            bit_values.to_vec()
        };
        tensors.push(IdxTensor::from_dense(inds, values).unwrap());
    }
    TreeTN::from_tensors(tensors, (0..=bits.len()).collect()).unwrap()
}

fn assert_partitions_bit_identical(left: &PartitionedTreeTN, right: &PartitionedTreeTN) {
    assert_eq!(left.len(), right.len());
    for (key, expected) in right {
        let actual = left.get(key).expect("missing output key");
        let actual_vals = actual.data().to_dense().unwrap().to_vec::<f64>().unwrap();
        let expected_vals = expected.data().to_dense().unwrap().to_vec::<f64>().unwrap();
        assert_eq!(
            actual_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected_vals
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "bit mismatch on key {key:?}"
        );
    }
}

#[test]
fn lane_contract_refines_unequal_depth_and_matches_serial_bit_for_bit() {
    use tensor4all_tensorbackend::explicit::Session;

    let n_bits = 13;
    let k = DynIndex::new_dyn(2);
    let x: Vec<DynIndex> = (0..n_bits).map(|_| DynIndex::new_dyn(2)).collect();
    let dummy: Vec<DynIndex> = (0..n_bits).map(|_| DynIndex::new_dyn(1)).collect();
    let left_tree = bit_chain_with_values(&k, [1.0, 2.0], &x, [1.0, 2.0]);
    let right_tree = bit_chain_with_values(&k, [3.0, 5.0], &dummy, [1.0, 1.0]);

    let mut l1 = vec![(k.clone(), 1)];
    l1.extend(x.iter().map(|bit| (bit.clone(), 0)));
    let left = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            left_tree.clone(),
            Projector::from_pairs([(k.clone(), 0)]).unwrap(),
        )
        .unwrap(),
        SubDomainTreeTN::new(left_tree, Projector::from_pairs(l1).unwrap()).unwrap(),
    ])
    .unwrap();
    let right = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            right_tree.clone(),
            Projector::from_pairs([(k.clone(), 0)]).unwrap(),
        )
        .unwrap(),
        SubDomainTreeTN::new(right_tree, Projector::from_pairs([(k.clone(), 1)]).unwrap()).unwrap(),
    ])
    .unwrap();
    let opts = ContractionOptions::zipup().with_max_bond_dim(4);

    let serial = left.contract(&right, &1, opts.clone()).unwrap();
    assert_eq!(serial.len(), n_bits + 1);

    let mut lanes1 = TenferroLanes::new(vec![CpuEngine::serial()]).unwrap();
    let on_1_lane = left
        .contract_on_lanes(&right, &1, opts.clone(), None, &mut lanes1)
        .unwrap();
    assert_partitions_bit_identical(&on_1_lane, &serial);

    let mut lanes2 = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let on_2_lanes = left
        .contract_on_lanes(&right, &1, opts.clone(), None, &mut lanes2)
        .unwrap();
    assert_partitions_bit_identical(&on_2_lanes, &serial);

    // No `contract_on_session` exists; verify `contract_selected_on_session`
    // matches bit-for-bit on the same refined keys.
    let layout: Vec<Projector> = serial.projectors().cloned().collect();
    let refined_left = left.refine_to(&layout).unwrap();
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let on_session = refined_left
        .contract_selected_on_session(&right, &1, opts, &layout, &mut session)
        .unwrap();
    assert_partitions_bit_identical(&on_session, &serial);
}

#[test]
fn lane_contract_is_independent_of_item_sites_and_index_id_order() {
    let mut a = DynIndex::new_dyn(2);
    let mut b = DynIndex::new_dyn(2);
    assert_ne!(a.id, b.id);
    if a.id > b.id {
        std::mem::swap(&mut a, &mut b);
    }

    let k = DynIndex::new_dyn(2);
    let unused_site = DynIndex::new_dyn(2);
    let opts = ContractionOptions::zipup().with_max_bond_dim(4);
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();

    for (x0, x1) in [(a.clone(), b.clone()), (b, a)] {
        let left_tree = TreeTN::from_tensors(
            vec![IdxTensor::from_dense(
                vec![k.clone(), x0.clone(), x1.clone(), unused_site.clone()],
                (0..16).map(|i| 1.0 + i as f64).collect(),
            )
            .unwrap()],
            vec![0usize],
        )
        .unwrap();
        let right_tree = TreeTN::from_tensors(
            vec![IdxTensor::from_dense(vec![k.clone()], vec![2.0_f64, 3.0]).unwrap()],
            vec![0usize],
        )
        .unwrap();
        let left = PartitionedTreeTN::from_subdomains(vec![
            SubDomainTreeTN::new(
                left_tree.clone(),
                Projector::from_pairs([(k.clone(), 0)]).unwrap(),
            )
            .unwrap(),
            SubDomainTreeTN::new(
                left_tree,
                Projector::from_pairs([(k.clone(), 1), (x0.clone(), 0), (x1.clone(), 0)]).unwrap(),
            )
            .unwrap(),
        ])
        .unwrap();
        let right = PartitionedTreeTN::from_subdomains(vec![
            SubDomainTreeTN::new(
                right_tree.clone(),
                Projector::from_pairs([(k.clone(), 0)]).unwrap(),
            )
            .unwrap(),
            SubDomainTreeTN::new(right_tree, Projector::from_pairs([(k.clone(), 1)]).unwrap())
                .unwrap(),
        ])
        .unwrap();

        let expected_keys = [
            Projector::from_pairs([(x0.clone(), 0), (x1.clone(), 0)]).unwrap(),
            Projector::from_pairs([(x0.clone(), 0), (x1.clone(), 1)]).unwrap(),
            Projector::from_pairs([(x0.clone(), 1)]).unwrap(),
        ];

        // Logical axis order is always (x0, x1), so `{x0=1}` stays unsplit
        // regardless of which index has the smaller DynIndex id.
        let serial = left.contract(&right, &0, opts.clone()).unwrap();
        assert_eq!(serial.len(), 3);
        for key in &expected_keys {
            assert!(
                serial.contains(key),
                "missing expected key {key:?} for x0.id={:?}, x1.id={:?}",
                x0.id,
                x1.id
            );
        }

        // `item_sites` is a scheduling hint only: None, [x0], and [x1] must
        // all return the exact same 3 cells and bit-identical patches.
        for item_sites in [
            None,
            Some(std::slice::from_ref(&x0)),
            Some(std::slice::from_ref(&x1)),
        ] {
            let on_lanes = left
                .contract_on_lanes(&right, &0, opts.clone(), item_sites, &mut lanes)
                .unwrap();
            assert_eq!(on_lanes.len(), 3);
            assert_partitions_bit_identical(&on_lanes, &serial);
        }

        // A site projected by no output cell is still rejected.
        let err = left
            .contract_on_lanes(
                &right,
                &0,
                opts.clone(),
                Some(std::slice::from_ref(&unused_site)),
                &mut lanes,
            )
            .unwrap_err();
        assert!(
            matches!(
                err,
                PartitionedTreeTNError::InvalidItemSites { ref index } if index == &unused_site
            ),
            "expected InvalidItemSites for unprojected site, got {err:?}"
        );
    }
}
