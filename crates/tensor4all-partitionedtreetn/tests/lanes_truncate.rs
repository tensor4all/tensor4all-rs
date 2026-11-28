//! Tests for `PartitionedTreeTN::truncate_adaptive_on_lanes` (#1495, #1498):
//! budget allocation (`Volume` and `Norm`), bond-cap enforcement, bit-for-bit
//! invariance across lane counts and `item_sites` groupings, serial parity,
//! coverage preservation, typed error reporting, and zero global-backend entry.

use std::collections::HashSet;
use std::sync::mpsc;
use std::time::Duration;

use hataori_tenferro::TenferroLanes;
use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_partitionedtreetn::{
    truncate_adaptive, BudgetAllocation, PartitionedTreeTN, PartitionedTreeTNError, Projector,
    SubDomainTreeTN,
};
use tensor4all_tensorbackend::with_default_backend;
use tensor4all_treetn::TreeTN;

fn make_lanes(count: usize) -> TenferroLanes {
    let engines = (0..count).map(|_| CpuEngine::serial()).collect();
    TenferroLanes::new(engines).expect("one serial CpuEngine per lane")
}

/// Build a 3-node complex chain `(0 -- 1 -- 2)` with site indices `k` (node 0),
/// `s` (node 1), and `x` (node 2), bond dimension `bond_dim`, and overall scale.
fn make_complex_chain(
    k: &DynIndex,
    s: &DynIndex,
    x: &DynIndex,
    bond_dim: usize,
    seed: f64,
    scale: f64,
) -> TreeTN<IdxTensor, usize> {
    let b01 = DynIndex::new_dyn(bond_dim);
    let b12 = DynIndex::new_dyn(bond_dim);

    let mut d0 = Vec::with_capacity(k.dim * bond_dim);
    for b in 0..bond_dim {
        for ik in 0..k.dim {
            let re = scale * (seed + 0.13 * (ik as f64) + 0.37 * (b as f64));
            let im = scale * (-0.21 * seed + 0.19 * (ik as f64) - 0.11 * (b as f64));
            d0.push(Complex64::new(re, im));
        }
    }

    let mut d1 = Vec::with_capacity(bond_dim * s.dim * bond_dim);
    for br in 0..bond_dim {
        for is in 0..s.dim {
            for bl in 0..bond_dim {
                let re = 0.5 + 0.07 * seed + 0.29 * (is as f64) + 0.17 * (bl as f64)
                    - 0.23 * (br as f64);
                let im = 0.11 * (is as f64) - 0.05 * (bl as f64) + 0.13 * (br as f64);
                d1.push(Complex64::new(re, im));
            }
        }
    }

    let mut d2 = Vec::with_capacity(bond_dim * x.dim);
    for ix in 0..x.dim {
        for b in 0..bond_dim {
            let re = 0.3 * seed - 0.41 * (ix as f64) + 0.31 * (b as f64);
            let im = 0.27 * (ix as f64) + 0.09 * (b as f64) - 0.15 * seed;
            d2.push(Complex64::new(re, im));
        }
    }

    let t0 = IdxTensor::from_dense(vec![k.clone(), b01.clone()], d0).unwrap();
    let t1 = IdxTensor::from_dense(vec![b01, s.clone(), b12.clone()], d1).unwrap();
    let t2 = IdxTensor::from_dense(vec![b12, x.clone()], d2).unwrap();
    TreeTN::from_tensors(vec![t0, t1, t2], vec![0usize, 1, 2]).unwrap()
}

fn assert_partitions_bit_identical(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
) {
    assert_eq!(actual.coverage(), expected.coverage(), "coverage mismatch");
    assert_eq!(actual.len(), expected.len(), "patch count mismatch");

    let expected_keys: HashSet<Projector> = expected.projectors().cloned().collect();
    let actual_keys: HashSet<Projector> = actual.projectors().cloned().collect();
    assert_eq!(actual_keys, expected_keys, "projector keys mismatch");

    for key in &expected_keys {
        let a_patch = actual.get(key).expect("missing actual patch");
        let e_patch = expected.get(key).expect("missing expected patch");
        assert_eq!(
            a_patch.data().link_dims(),
            e_patch.data().link_dims(),
            "link_dims mismatch for {key:?}"
        );
        for node in 0..3usize {
            let a_idx = a_patch.data().node_index(&node).unwrap();
            let e_idx = e_patch.data().node_index(&node).unwrap();
            let a_vals = a_patch
                .data()
                .tensor(a_idx)
                .unwrap()
                .to_vec::<Complex64>()
                .unwrap();
            let e_vals = e_patch
                .data()
                .tensor(e_idx)
                .unwrap()
                .to_vec::<Complex64>()
                .unwrap();
            assert_eq!(a_vals.len(), e_vals.len(), "tensor len mismatch");
            for (i, (av, ev)) in a_vals.iter().zip(e_vals.iter()).enumerate() {
                assert_eq!(
                    av.re.to_bits(),
                    ev.re.to_bits(),
                    "real bit mismatch at patch {key:?} node {node} entry {i}"
                );
                assert_eq!(
                    av.im.to_bits(),
                    ev.im.to_bits(),
                    "imag bit mismatch at patch {key:?} node {node} entry {i}"
                );
            }
        }
    }
}

fn assert_partitions_close_to_serial(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
    rtol: f64,
) {
    assert_eq!(actual.coverage(), expected.coverage(), "coverage mismatch");
    assert_eq!(actual.len(), expected.len(), "patch count mismatch");

    let expected_keys: HashSet<Projector> = expected.projectors().cloned().collect();
    let actual_keys: HashSet<Projector> = actual.projectors().cloned().collect();
    assert_eq!(actual_keys, expected_keys, "projector keys mismatch");

    for key in &expected_keys {
        let a_patch = actual.get(key).expect("missing actual patch");
        let e_patch = expected.get(key).expect("missing expected patch");
        assert_eq!(
            a_patch.data().link_dims(),
            e_patch.data().link_dims(),
            "link_dims mismatch for {key:?}"
        );
        let a_dense = a_patch
            .data()
            .contract_to_tensor()
            .unwrap()
            .to_vec::<Complex64>()
            .unwrap();
        let e_dense = e_patch
            .data()
            .contract_to_tensor()
            .unwrap()
            .to_vec::<Complex64>()
            .unwrap();
        assert_eq!(a_dense.len(), e_dense.len());
        let diff_norm: f64 = a_dense
            .iter()
            .zip(e_dense.iter())
            .map(|(a, e)| (a - e).norm_sqr())
            .sum::<f64>()
            .sqrt();
        let ref_norm: f64 = e_dense.iter().map(|e| e.norm_sqr()).sum::<f64>().sqrt();
        assert!(
            diff_norm <= rtol * ref_norm.max(1.0),
            "patch {key:?} relative difference {diff_norm:e} / {ref_norm:e} exceeds {rtol:e}"
        );
    }
}

fn partition_relative_error(
    original: &PartitionedTreeTN<usize>,
    truncated: &PartitionedTreeTN<usize>,
) -> f64 {
    let orig_dense = original
        .to_treetn()
        .unwrap()
        .contract_to_tensor()
        .unwrap()
        .to_vec::<Complex64>()
        .unwrap();
    let trunc_dense = truncated
        .to_treetn()
        .unwrap()
        .contract_to_tensor()
        .unwrap()
        .to_vec::<Complex64>()
        .unwrap();
    assert_eq!(orig_dense.len(), trunc_dense.len());
    let diff_norm: f64 = orig_dense
        .iter()
        .zip(trunc_dense.iter())
        .map(|(a, b)| (a - b).norm_sqr())
        .sum::<f64>()
        .sqrt();
    let orig_norm: f64 = orig_dense.iter().map(|a| a.norm_sqr()).sum::<f64>().sqrt();
    diff_norm / orig_norm.max(1.0)
}

#[test]
fn lane_truncation_keeps_budget() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(4);

    // Asymmetric multi-patch layout: coarse patch on k=0, finer patches on k=1.
    let pk0 = Projector::from_pairs([(k.clone(), 0)]).unwrap();
    let p10 = Projector::from_pairs([(k.clone(), 1), (s.clone(), 0)]).unwrap();
    let p11 = Projector::from_pairs([(k.clone(), 1), (s.clone(), 1)]).unwrap();

    let partition = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(make_complex_chain(&k, &s, &x, 4, 1.0, 1.0), pk0.clone()).unwrap(),
        SubDomainTreeTN::new(make_complex_chain(&k, &s, &x, 3, 2.0, 0.8), p10.clone()).unwrap(),
        SubDomainTreeTN::new(make_complex_chain(&k, &s, &x, 4, 3.0, 0.5), p11.clone()).unwrap(),
    ])
    .unwrap();

    let cutoff = 1e-6;
    let configured_cap = 2usize;
    let configured_bound = 1e-2;

    for allocation in [BudgetAllocation::Volume, BudgetAllocation::Norm] {
        let serial =
            truncate_adaptive(&partition, &0, cutoff, allocation, Some(configured_cap)).unwrap();
        let serial_layout: HashSet<Projector> = serial.projectors().cloned().collect();

        let groupings = vec![None, Some(vec![]), Some(vec![k.clone()])];

        let mut lanes_ref = make_lanes(1);
        let lane1_ref = partition
            .truncate_adaptive_on_lanes(
                &0,
                cutoff,
                allocation,
                Some(configured_cap),
                None,
                &mut lanes_ref,
            )
            .unwrap();
        assert_partitions_close_to_serial(&lane1_ref, &serial, 1e-12);

        for lane_count in [1usize, 2, 4] {
            let mut lanes = make_lanes(lane_count);
            for item_sites in &groupings {
                let lane_res = partition
                    .truncate_adaptive_on_lanes(
                        &0,
                        cutoff,
                        allocation,
                        Some(configured_cap),
                        item_sites.clone(),
                        &mut lanes,
                    )
                    .unwrap();
                let lane_layout: HashSet<Projector> = lane_res.projectors().cloned().collect();
                let lane_error = partition_relative_error(&partition, &lane_res);
                let largest_bond = lane_res
                    .values()
                    .flat_map(|patch| patch.data().link_dims())
                    .max()
                    .unwrap_or(0);

                assert_eq!(lane_layout, serial_layout);
                assert!(
                    lane_error <= configured_bound,
                    "allocation {allocation:?} error {lane_error:e} exceeded {configured_bound:e}"
                );
                assert!(
                    largest_bond <= configured_cap,
                    "allocation {allocation:?} largest_bond {largest_bond} exceeded {configured_cap}"
                );
                assert_partitions_bit_identical(&lane_res, &lane1_ref);
                assert_partitions_close_to_serial(&lane_res, &serial, 1e-12);
            }
        }
    }
}

#[test]
fn lane_truncation_volume_drops_small_patches_and_preserves_coverage() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);

    let p00 = Projector::from_pairs([(k.clone(), 0), (s.clone(), 0)]).unwrap();
    let p01 = Projector::from_pairs([(k.clone(), 0), (s.clone(), 1)]).unwrap();
    let p10 = Projector::from_pairs([(k.clone(), 1), (s.clone(), 0)]).unwrap();

    let partition = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(make_complex_chain(&k, &s, &x, 3, 1.0, 10.0), p00.clone()).unwrap(),
        SubDomainTreeTN::new(make_complex_chain(&k, &s, &x, 3, 2.0, 1e-4), p01.clone()).unwrap(),
        SubDomainTreeTN::new(make_complex_chain(&k, &s, &x, 3, 3.0, 1.0), p10.clone()).unwrap(),
    ])
    .unwrap();

    let mut lanes = make_lanes(2);

    let vol_serial =
        truncate_adaptive(&partition, &0, 1e-3, BudgetAllocation::Volume, Some(2)).unwrap();
    let vol_lanes = partition
        .truncate_adaptive_on_lanes(
            &0,
            1e-3,
            BudgetAllocation::Volume,
            Some(2),
            Some(vec![k.clone(), s.clone()]),
            &mut lanes,
        )
        .unwrap();
    assert_eq!(vol_lanes.len(), 2, "Volume should drop the tiny p01 patch");
    assert!(!vol_lanes.contains(&p01));
    assert_eq!(vol_lanes.coverage(), partition.coverage());
    assert_partitions_close_to_serial(&vol_lanes, &vol_serial, 1e-12);

    let norm_serial =
        truncate_adaptive(&partition, &0, 1e-3, BudgetAllocation::Norm, Some(2)).unwrap();
    let norm_lanes = partition
        .truncate_adaptive_on_lanes(
            &0,
            1e-3,
            BudgetAllocation::Norm,
            Some(2),
            Some(vec![s, k]),
            &mut lanes,
        )
        .unwrap();
    assert_eq!(norm_lanes.len(), 3, "Norm must not drop any nonzero patch");
    assert_eq!(norm_lanes.coverage(), partition.coverage());
    assert_partitions_close_to_serial(&norm_lanes, &norm_serial, 1e-12);
}

#[test]
fn lane_truncation_rejects_invalid_options_center_and_item_sites() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);
    let foreign = DynIndex::new_dyn(2);
    let wrong_dim_k = DynIndex::new(k.id, 3);

    let p0 = Projector::from_pairs([(k.clone(), 0)]).unwrap();
    let partition = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(make_complex_chain(&k, &s, &x, 2, 1.0, 1.0), p0).unwrap(),
    )
    .unwrap();
    let mut lanes = make_lanes(2);

    assert!(matches!(
        partition.truncate_adaptive_on_lanes(
            &0,
            -1.0,
            BudgetAllocation::Volume,
            None,
            None,
            &mut lanes,
        ),
        Err(PartitionedTreeTNError::InvalidOptions { .. })
    ));
    assert!(matches!(
        partition.truncate_adaptive_on_lanes(
            &0,
            f64::NAN,
            BudgetAllocation::Norm,
            None,
            None,
            &mut lanes,
        ),
        Err(PartitionedTreeTNError::InvalidOptions { .. })
    ));
    assert!(matches!(
        partition.truncate_adaptive_on_lanes(
            &0,
            1e-6,
            BudgetAllocation::Volume,
            Some(0),
            None,
            &mut lanes,
        ),
        Err(PartitionedTreeTNError::InvalidOptions { .. })
    ));
    assert!(matches!(
        partition.truncate_adaptive_on_lanes(
            &99,
            1e-6,
            BudgetAllocation::Volume,
            None,
            None,
            &mut lanes,
        ),
        Err(PartitionedTreeTNError::InvalidCenter)
    ));
    assert!(matches!(
        partition.truncate_adaptive_on_lanes(
            &0,
            1e-6,
            BudgetAllocation::Volume,
            None,
            Some(vec![foreign]),
            &mut lanes,
        ),
        Err(PartitionedTreeTNError::InvalidItemSites { .. })
    ));
    assert!(matches!(
        partition.truncate_adaptive_on_lanes(
            &0,
            1e-6,
            BudgetAllocation::Norm,
            None,
            Some(vec![s]),
            &mut lanes,
        ),
        Err(PartitionedTreeTNError::InvalidItemSites { .. })
    ));
    assert!(matches!(
        partition.truncate_adaptive_on_lanes(
            &0,
            1e-6,
            BudgetAllocation::Volume,
            None,
            Some(vec![wrong_dim_k]),
            &mut lanes,
        ),
        Err(PartitionedTreeTNError::SiteIndexMismatch)
    ));

    let empty = PartitionedTreeTN::<usize>::new();
    let empty_res = empty
        .truncate_adaptive_on_lanes(&0, 1e-6, BudgetAllocation::Volume, None, None, &mut lanes)
        .unwrap();
    assert!(empty_res.is_empty());
}

#[test]
fn lane_truncation_zero_global_engine_entry_multi_and_single_node_f32_c32() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(2);
    let p0 = Projector::from_pairs([(k.clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(k.clone(), 1)]).unwrap();

    // Multi-node f32 partition.
    let make_f32_chain = |seed: f32| {
        let b = DynIndex::new_dyn(2);
        let t0 = IdxTensor::from_dense(
            vec![k.clone(), b.clone()],
            vec![seed, seed + 1.0, seed + 2.0, seed + 3.0],
        )
        .unwrap();
        let t1 = IdxTensor::from_dense(vec![b, s.clone()], vec![1.0_f32, 0.5, 0.25, 2.0]).unwrap();
        TreeTN::from_tensors(vec![t0, t1], vec![0usize, 1]).unwrap()
    };
    let f32_part = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(make_f32_chain(1.5), p0.clone()).unwrap(),
        SubDomainTreeTN::new(make_f32_chain(2.5), p1.clone()).unwrap(),
    ])
    .unwrap();

    // 1-node Complex32 partition.
    let c32_t0 = IdxTensor::from_dense(
        vec![k.clone(), s.clone()],
        vec![
            Complex32::new(1.0, 0.5),
            Complex32::new(2.0, -0.5),
            Complex32::new(3.0, 0.25),
            Complex32::new(4.0, -0.25),
        ],
    )
    .unwrap();
    let c32_part = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(
            TreeTN::from_tensors(vec![c32_t0], vec![0usize]).unwrap(),
            p0.clone(),
        )
        .unwrap(),
    )
    .unwrap();

    let (f32_vol, f32_norm, c32_vol, c32_norm) = with_default_backend(|_global| {
        let (tx, rx) = mpsc::channel();
        let k_worker = k.clone();
        let worker = std::thread::spawn(move || {
            let mut lanes = make_lanes(2);
            let f32_v = f32_part
                .truncate_adaptive_on_lanes(
                    &0,
                    1e-5,
                    BudgetAllocation::Volume,
                    Some(1),
                    Some(vec![k_worker.clone()]),
                    &mut lanes,
                )
                .unwrap();
            let f32_n = f32_part
                .truncate_adaptive_on_lanes(
                    &0,
                    1e-5,
                    BudgetAllocation::Norm,
                    Some(1),
                    Some(vec![k_worker.clone()]),
                    &mut lanes,
                )
                .unwrap();
            let c32_v = c32_part
                .truncate_adaptive_on_lanes(
                    &0,
                    1e-5,
                    BudgetAllocation::Volume,
                    None,
                    Some(vec![k_worker.clone()]),
                    &mut lanes,
                )
                .unwrap();
            let c32_n = c32_part
                .truncate_adaptive_on_lanes(
                    &0,
                    1e-5,
                    BudgetAllocation::Norm,
                    None,
                    Some(vec![k_worker]),
                    &mut lanes,
                )
                .unwrap();
            tx.send((f32_v, f32_n, c32_v, c32_n)).unwrap();
        });
        let res = rx
            .recv_timeout(Duration::from_secs(10))
            .expect("truncate_adaptive_on_lanes blocked on global backend");
        worker.join().unwrap();
        res
    });

    assert_eq!(f32_vol.len(), 2);
    assert_eq!(f32_norm.len(), 2);
    for part in [&f32_vol, &f32_norm] {
        for key in [&p0, &p1] {
            let patch = part.get(key).unwrap();
            assert_eq!(patch.data().link_dims(), vec![1]);
            assert!(patch
                .data()
                .tensor(patch.data().node_index(&0).unwrap())
                .unwrap()
                .is_f32());
        }
    }
    assert_eq!(c32_vol.len(), 1);
    assert_eq!(c32_norm.len(), 1);
    for part in [&c32_vol, &c32_norm] {
        let patch = part.get(&p0).unwrap();
        assert!(patch
            .data()
            .tensor(patch.data().node_index(&0).unwrap())
            .unwrap()
            .is_c32());
    }
}
