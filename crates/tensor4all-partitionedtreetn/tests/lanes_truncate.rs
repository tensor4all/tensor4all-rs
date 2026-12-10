//! Tests for `truncate_adaptive_on_lanes` (#1495): budget allocation
//! (`Volume` and `Norm`), bond-cap enforcement, bit-for-bit invariance across
//! lane counts and `DynIndex` allocation order, serial parity, coverage
//! preservation, typed error reporting, and zero global-backend entry.

use std::collections::HashSet;
use std::sync::mpsc;
use std::time::Duration;

use hataori_tenferro::TenferroLanes;
use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tensor4all_core::{DynId, DynIndex, IdxTensor};
use tensor4all_partitionedtreetn::{
    truncate_adaptive, truncate_adaptive_on_lanes, truncate_adaptive_on_session,
    truncate_adaptive_with_budget_sites_on_session, truncate_adaptive_with_reference,
    truncate_adaptive_with_reference_on_lanes, BudgetAllocation, PartitionedTreeTN,
    PartitionedTreeTNError, Projector, SubDomainTreeTN,
};
use tensor4all_tensorbackend::explicit::Session;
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
                let cross = 1.0 / (1.0 + ((is + 1) * (bl + 1) + (br + 1) * (is + 2)) as f64);
                let re = 0.5 + 0.07 * seed + 0.29 * (is as f64) + 0.17 * (bl as f64)
                    - 0.23 * (br as f64)
                    + cross;
                let im = 0.11 * (is as f64) - 0.05 * (bl as f64) + 0.13 * (br as f64) - 0.5 * cross;
                d1.push(Complex64::new(re, im));
            }
        }
    }

    let mut d2 = Vec::with_capacity(bond_dim * x.dim);
    for ix in 0..x.dim {
        for b in 0..bond_dim {
            let cross = 1.0 / (1.0 + ((ix + 1) * (b + 1)) as f64);
            let re = 0.3 * seed - 0.41 * (ix as f64) + 0.31 * (b as f64) + cross;
            let im = 0.27 * (ix as f64) + 0.09 * (b as f64) - 0.15 * seed + 0.5 * cross;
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
        let mut nodes = e_patch.data().node_names();
        nodes.sort();
        for node in nodes {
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
    let s = DynIndex::new_dyn(4);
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

        let mut lanes_ref = make_lanes(1);
        let uncapped = truncate_adaptive_on_lanes(
            &mut lanes_ref,
            &partition,
            &0,
            1e-14,
            allocation,
            None,
            None,
        )
        .unwrap();
        let uncapped_largest_bond = uncapped
            .values()
            .flat_map(|patch| patch.data().link_dims())
            .max()
            .unwrap_or(0);
        assert!(
            uncapped_largest_bond > configured_cap,
            "allocation {allocation:?} uncapped largest_bond {uncapped_largest_bond} must exceed {configured_cap} so the cap is active"
        );
        let capped_tight = truncate_adaptive_on_lanes(
            &mut lanes_ref,
            &partition,
            &0,
            1e-14,
            allocation,
            Some(configured_cap),
            None,
        )
        .unwrap();
        let capped_tight_largest_bond = capped_tight
            .values()
            .flat_map(|patch| patch.data().link_dims())
            .max()
            .unwrap_or(0);
        assert_eq!(
            capped_tight_largest_bond, configured_cap,
            "allocation {allocation:?} tight-cutoff capped largest_bond must equal {configured_cap}"
        );

        let lane1_ref = truncate_adaptive_on_lanes(
            &mut lanes_ref,
            &partition,
            &0,
            cutoff,
            allocation,
            Some(configured_cap),
            None,
        )
        .unwrap();
        assert_partitions_close_to_serial(&lane1_ref, &serial, 1e-12);

        let mut engine = CpuEngine::serial();
        let mut session = Session::new(&mut engine);
        let on_session = truncate_adaptive_on_session(
            &mut session,
            &partition,
            &0,
            cutoff,
            allocation,
            Some(configured_cap),
        )
        .unwrap();
        assert_partitions_bit_identical(&on_session, &lane1_ref);
        let on_session_budget_sites = truncate_adaptive_with_budget_sites_on_session(
            &mut session,
            &partition,
            &0,
            cutoff,
            allocation,
            Some(configured_cap),
            None,
        )
        .unwrap();
        assert_partitions_bit_identical(&on_session_budget_sites, &lane1_ref);

        for lane_count in [1usize, 2, 4] {
            let mut lanes = make_lanes(lane_count);
            let lane_res = truncate_adaptive_on_lanes(
                &mut lanes,
                &partition,
                &0,
                cutoff,
                allocation,
                Some(configured_cap),
                None,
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
    .unwrap()
    .with_coverage(vec![p00.clone(), p01.clone(), p10.clone()])
    .unwrap();
    assert!(partition.coverage().is_some());

    let mut lanes = make_lanes(2);

    let vol_serial =
        truncate_adaptive(&partition, &0, 1e-3, BudgetAllocation::Volume, Some(2)).unwrap();
    let vol_lanes = truncate_adaptive_on_lanes(
        &mut lanes,
        &partition,
        &0,
        1e-3,
        BudgetAllocation::Volume,
        Some(2),
        None,
    )
    .unwrap();
    assert_eq!(vol_lanes.len(), 2, "Volume should drop the tiny p01 patch");
    assert!(!vol_lanes.contains(&p01));
    assert!(vol_lanes.coverage().is_some());
    assert_eq!(vol_lanes.coverage(), partition.coverage());
    assert_partitions_close_to_serial(&vol_lanes, &vol_serial, 1e-12);

    let norm_serial =
        truncate_adaptive(&partition, &0, 1e-3, BudgetAllocation::Norm, Some(2)).unwrap();
    let norm_lanes = truncate_adaptive_on_lanes(
        &mut lanes,
        &partition,
        &0,
        1e-3,
        BudgetAllocation::Norm,
        Some(2),
        None,
    )
    .unwrap();
    assert_eq!(norm_lanes.len(), 3, "Norm must not drop any nonzero patch");
    assert!(norm_lanes.coverage().is_some());
    assert_eq!(norm_lanes.coverage(), partition.coverage());
    assert_partitions_close_to_serial(&norm_lanes, &norm_serial, 1e-12);

    // Dropping all patches under Volume still preserves Some(...) coverage.
    let drop_all = truncate_adaptive_on_lanes(
        &mut lanes,
        &partition,
        &0,
        10.0,
        BudgetAllocation::Volume,
        Some(2),
        None,
    )
    .unwrap();
    assert!(drop_all.is_empty());
    assert!(drop_all.coverage().is_some());
    assert_eq!(drop_all.coverage(), partition.coverage());

    // Empty partition with explicit coverage preserves Some(...) coverage.
    let empty_with_cov = PartitionedTreeTN::<usize>::new()
        .with_coverage(vec![p00, p01])
        .unwrap();
    let empty_res = truncate_adaptive_on_lanes(
        &mut lanes,
        &empty_with_cov,
        &0,
        1e-6,
        BudgetAllocation::Volume,
        None,
        None,
    )
    .unwrap();
    assert!(empty_res.is_empty());
    assert!(empty_res.coverage().is_some());
    assert_eq!(empty_res.coverage(), empty_with_cov.coverage());
}

#[test]
fn lane_truncation_is_independent_of_index_allocation_order() {
    // Deterministic opposite DynId order A: k.id < s.id.
    let k_a = DynIndex::new(DynId(101), 2);
    let s_a = DynIndex::new(DynId(102), 2);
    let x_a = DynIndex::new(DynId(103), 3);

    // Deterministic opposite DynId order B: s.id < k.id.
    let s_b = DynIndex::new(DynId(201), 2);
    let k_b = DynIndex::new(DynId(202), 2);
    let x_b = DynIndex::new(DynId(203), 3);

    let build = |k: &DynIndex, s: &DynIndex, x: &DynIndex| {
        let mut subdomains = Vec::new();
        for ik in 0..2usize {
            for is in 0..2usize {
                let seed = 1.0 + (ik * 2 + is) as f64;
                let scale = 0.5 + 0.3 * (ik + is) as f64;
                let p = Projector::from_pairs([(k.clone(), ik), (s.clone(), is)]).unwrap();
                subdomains.push(
                    SubDomainTreeTN::new(make_complex_chain(k, s, x, 3, seed, scale), p).unwrap(),
                );
            }
        }
        PartitionedTreeTN::from_subdomains(subdomains).unwrap()
    };

    let part_a = build(&k_a, &s_a, &x_a);
    let part_b = build(&k_b, &s_b, &x_b);
    let mut lanes = make_lanes(2);

    for allocation in [BudgetAllocation::Volume, BudgetAllocation::Norm] {
        let res_a =
            truncate_adaptive_on_lanes(&mut lanes, &part_a, &0, 1e-6, allocation, Some(2), None)
                .unwrap();
        let res_b =
            truncate_adaptive_on_lanes(&mut lanes, &part_b, &0, 1e-6, allocation, Some(2), None)
                .unwrap();

        for ik in 0..2usize {
            for is in 0..2usize {
                let pa = Projector::from_pairs([(k_a.clone(), ik), (s_a.clone(), is)]).unwrap();
                let pb = Projector::from_pairs([(k_b.clone(), ik), (s_b.clone(), is)]).unwrap();
                let patch_a = res_a.get(&pa).unwrap();
                let patch_b = res_b.get(&pb).unwrap();
                assert_eq!(patch_a.data().link_dims(), patch_b.data().link_dims());
                for node in 0..3usize {
                    let va = patch_a
                        .data()
                        .tensor(patch_a.data().node_index(&node).unwrap())
                        .unwrap()
                        .to_vec::<Complex64>()
                        .unwrap();
                    let vb = patch_b
                        .data()
                        .tensor(patch_b.data().node_index(&node).unwrap())
                        .unwrap()
                        .to_vec::<Complex64>()
                        .unwrap();
                    assert_eq!(va.len(), vb.len());
                    for (i, (a, b)) in va.iter().zip(vb.iter()).enumerate() {
                        assert_eq!(
                            a.re.to_bits(),
                            b.re.to_bits(),
                            "{allocation:?} real bit mismatch at (k={ik}, s={is}) node {node} entry {i}"
                        );
                        assert_eq!(
                            a.im.to_bits(),
                            b.im.to_bits(),
                            "{allocation:?} imag bit mismatch at (k={ik}, s={is}) node {node} entry {i}"
                        );
                    }
                }
            }
        }
    }

    // Non-associative IEEE-754 Volume sum order: under logical (node, axis, coord)
    // order, both DynId orders sum ((((((1 + 1) + 2^54) + 1) + 1) + 1) + 1) + 1 == 2^54
    // (since 2.0 is half-ULP of 2^54 and rounds to even), so local_cutoff_squared
    // < 1.0 and all 8 patches survive; sorting by DynIndex allocation ID would
    // reorder order B to sum four 1.0s (= 4.0) before 2^54, giving 2^54 + 4.0 and
    // dropping the 7 small patches.
    let k_na_a = DynIndex::new(DynId(1), 2);
    let s_na_a = DynIndex::new(DynId(2), 4);
    let s_na_b = DynIndex::new(DynId(10), 4);
    let k_na_b = DynIndex::new(DynId(20), 2);
    let build_non_assoc = |k: &DynIndex, s: &DynIndex| {
        let mut subdomains = Vec::new();
        for ik in 0..2usize {
            for is in 0..4usize {
                let active = if ik == 0 && is == 2 {
                    Complex64::new(2.0_f64.powi(27), 0.0)
                } else {
                    Complex64::new(1.0, 0.0)
                };
                let b = DynIndex::new_dyn(1);
                let mut v0 = vec![Complex64::new(0.0, 0.0); 2];
                v0[ik] = active;
                let mut v1 = vec![Complex64::new(0.0, 0.0); 4];
                v1[is] = Complex64::new(1.0, 0.0);
                let t0 = IdxTensor::from_dense(vec![k.clone(), b.clone()], v0).unwrap();
                let t1 = IdxTensor::from_dense(vec![b, s.clone()], v1).unwrap();
                let tree = TreeTN::from_tensors(vec![t0, t1], vec![0usize, 1]).unwrap();
                let p = Projector::from_pairs([(k.clone(), ik), (s.clone(), is)]).unwrap();
                subdomains.push(SubDomainTreeTN::new(tree, p).unwrap());
            }
        }
        PartitionedTreeTN::from_subdomains(subdomains).unwrap()
    };
    let na_a = build_non_assoc(&k_na_a, &s_na_a);
    let na_b = build_non_assoc(&k_na_b, &s_na_b);
    let p_big = Projector::from_pairs([(k_na_a.clone(), 0), (s_na_a.clone(), 2)]).unwrap();
    let big_ns = na_a.get(&p_big).unwrap().norm_squared().unwrap();
    let sum_a = ((((((1.0 + 1.0) + big_ns) + 1.0) + 1.0) + 1.0) + 1.0) + 1.0;
    let cutoff = f64::from_bits((8.0 / sum_a).to_bits() - 1);
    let na_res_a = truncate_adaptive_on_lanes(
        &mut lanes,
        &na_a,
        &0,
        cutoff,
        BudgetAllocation::Volume,
        None,
        None,
    )
    .unwrap();
    let na_res_b = truncate_adaptive_on_lanes(
        &mut lanes,
        &na_b,
        &0,
        cutoff,
        BudgetAllocation::Volume,
        None,
        None,
    )
    .unwrap();
    let na_res_s_grouped = truncate_adaptive_on_lanes(
        &mut lanes,
        &na_a,
        &0,
        cutoff,
        BudgetAllocation::Volume,
        None,
        Some(std::slice::from_ref(&s_na_a)),
    )
    .unwrap();
    assert_eq!(na_res_a.len(), 8);
    assert_eq!(na_res_b.len(), 8);
    assert_eq!(na_res_s_grouped.len(), 8);
    assert_partitions_bit_identical(&na_res_s_grouped, &na_res_a);
}

#[test]
fn lane_truncation_rejects_invalid_options_and_center() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);

    let p0 = Projector::from_pairs([(k.clone(), 0)]).unwrap();
    let partition = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(make_complex_chain(&k, &s, &x, 2, 1.0, 1.0), p0).unwrap(),
    )
    .unwrap();
    let mut lanes = make_lanes(2);

    assert!(matches!(
        truncate_adaptive_on_lanes(
            &mut lanes,
            &partition,
            &0,
            -1.0,
            BudgetAllocation::Volume,
            None,
            None,
        ),
        Err(PartitionedTreeTNError::InvalidOptions { .. })
    ));
    assert!(matches!(
        truncate_adaptive_on_lanes(
            &mut lanes,
            &partition,
            &0,
            f64::NAN,
            BudgetAllocation::Norm,
            None,
            None,
        ),
        Err(PartitionedTreeTNError::InvalidOptions { .. })
    ));
    assert!(matches!(
        truncate_adaptive_on_lanes(
            &mut lanes,
            &partition,
            &0,
            1e-6,
            BudgetAllocation::Volume,
            Some(0),
            None,
        ),
        Err(PartitionedTreeTNError::InvalidOptions { .. })
    ));
    assert!(matches!(
        truncate_adaptive_on_lanes(
            &mut lanes,
            &partition,
            &99,
            1e-6,
            BudgetAllocation::Volume,
            None,
            None,
        ),
        Err(PartitionedTreeTNError::InvalidCenter)
    ));

    let empty = PartitionedTreeTN::<usize>::new();
    let empty_res = truncate_adaptive_on_lanes(
        &mut lanes,
        &empty,
        &0,
        1e-6,
        BudgetAllocation::Volume,
        None,
        None,
    )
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
        let worker = std::thread::spawn(move || {
            let mut lanes = make_lanes(2);
            let f32_v = truncate_adaptive_on_lanes(
                &mut lanes,
                &f32_part,
                &0,
                1e-5,
                BudgetAllocation::Volume,
                Some(1),
                None,
            )
            .unwrap();
            let f32_n = truncate_adaptive_on_lanes(
                &mut lanes,
                &f32_part,
                &0,
                1e-5,
                BudgetAllocation::Norm,
                Some(1),
                None,
            )
            .unwrap();
            let c32_v = truncate_adaptive_on_lanes(
                &mut lanes,
                &c32_part,
                &0,
                1e-5,
                BudgetAllocation::Volume,
                None,
                None,
            )
            .unwrap();
            let c32_n = truncate_adaptive_on_lanes(
                &mut lanes,
                &c32_part,
                &0,
                1e-5,
                BudgetAllocation::Norm,
                None,
                None,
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

#[test]
fn lane_truncation_item_sites_grouping_bit_identical_to_serial() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(3);
    let x = DynIndex::new_dyn(3);

    // Uneven groups: k=0 has 3 patches (including one negligible patch dropped
    // under Volume), while k=1 has 1 patch.
    let p00 = Projector::from_pairs([(k.clone(), 0), (s.clone(), 0)]).unwrap();
    let p01 = Projector::from_pairs([(k.clone(), 0), (s.clone(), 1)]).unwrap();
    let p02 = Projector::from_pairs([(k.clone(), 0), (s.clone(), 2)]).unwrap();
    let p10 = Projector::from_pairs([(k.clone(), 1), (s.clone(), 0)]).unwrap();

    let partition = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(make_complex_chain(&k, &s, &x, 3, 1.0, 5.0), p00.clone()).unwrap(),
        SubDomainTreeTN::new(make_complex_chain(&k, &s, &x, 3, 2.0, 1e-5), p01.clone()).unwrap(),
        SubDomainTreeTN::new(make_complex_chain(&k, &s, &x, 3, 3.0, 2.0), p02.clone()).unwrap(),
        SubDomainTreeTN::new(make_complex_chain(&k, &s, &x, 3, 4.0, 3.0), p10.clone()).unwrap(),
    ])
    .unwrap();

    let groupings: Vec<Option<Vec<DynIndex>>> = vec![
        None,
        Some(vec![]),
        Some(vec![k.clone()]),
        Some(vec![s.clone()]),
        Some(vec![k.clone(), s.clone()]),
        Some(vec![s.clone(), k.clone()]),
        Some(vec![k.clone(), k.clone()]),
    ];

    let cutoff = 1e-3;
    let max_bond_dim = Some(2);

    for allocation in [BudgetAllocation::Volume, BudgetAllocation::Norm] {
        let serial = truncate_adaptive(&partition, &0, cutoff, allocation, max_bond_dim).unwrap();
        let mut lanes_ref = make_lanes(1);
        let lane1_ref = truncate_adaptive_on_lanes(
            &mut lanes_ref,
            &partition,
            &0,
            cutoff,
            allocation,
            max_bond_dim,
            None,
        )
        .unwrap();
        assert_partitions_close_to_serial(&lane1_ref, &serial, 1e-12);
        if allocation == BudgetAllocation::Volume {
            assert_eq!(lane1_ref.len(), 3, "Volume must drop the tiny p01 patch");
            assert!(!lane1_ref.contains(&p01));
        } else {
            assert_eq!(lane1_ref.len(), 4, "Norm must retain all 4 patches");
        }

        for lane_count in [1usize, 2, 4] {
            let mut lanes = make_lanes(lane_count);
            for item_sites in &groupings {
                let res = truncate_adaptive_on_lanes(
                    &mut lanes,
                    &partition,
                    &0,
                    cutoff,
                    allocation,
                    max_bond_dim,
                    item_sites.as_deref(),
                )
                .unwrap();
                assert_partitions_bit_identical(&res, &lane1_ref);
                assert_partitions_close_to_serial(&res, &serial, 1e-12);
            }
        }
    }
}

#[test]
fn lane_truncation_rejects_invalid_item_sites() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);
    let foreign = DynIndex::new_dyn(2);
    let k_wrong_dim = DynIndex::new(k.id, 3);

    // Patch p00 projects both k and s; patch p1 only projects k (not s).
    let p00 = Projector::from_pairs([(k.clone(), 0), (s.clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(k.clone(), 1)]).unwrap();

    let partition = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(make_complex_chain(&k, &s, &x, 2, 1.0, 1.0), p00).unwrap(),
        SubDomainTreeTN::new(make_complex_chain(&k, &s, &x, 2, 2.0, 1.0), p1).unwrap(),
    ])
    .unwrap();

    let mut lanes = make_lanes(2);

    for allocation in [BudgetAllocation::Volume, BudgetAllocation::Norm] {
        // Outside-layout site -> InvalidItemSites.
        let err = truncate_adaptive_on_lanes(
            &mut lanes,
            &partition,
            &0,
            1e-6,
            allocation,
            None,
            Some(std::slice::from_ref(&foreign)),
        )
        .expect_err("outside-layout item_sites must fail");
        assert!(
            matches!(err, PartitionedTreeTNError::InvalidItemSites { ref index } if index == &foreign),
            "expected InvalidItemSites(foreign), got {err:?}"
        );

        // Unprojected site in layout -> InvalidItemSites.
        let err = truncate_adaptive_on_lanes(
            &mut lanes,
            &partition,
            &0,
            1e-6,
            allocation,
            None,
            Some(std::slice::from_ref(&x)),
        )
        .expect_err("unprojected layout site in item_sites must fail");
        assert!(
            matches!(err, PartitionedTreeTNError::InvalidItemSites { ref index } if index == &x),
            "expected InvalidItemSites(x), got {err:?}"
        );

        // Site projected by only a subset of patches -> InvalidItemSites.
        let err = truncate_adaptive_on_lanes(
            &mut lanes,
            &partition,
            &0,
            1e-6,
            allocation,
            None,
            Some(std::slice::from_ref(&s)),
        )
        .expect_err("non-universally-projected site in item_sites must fail");
        assert!(
            matches!(err, PartitionedTreeTNError::InvalidItemSites { ref index } if index == &s),
            "expected InvalidItemSites(s), got {err:?}"
        );

        // Same-ID site with mismatched dimension -> SiteIndexMismatch.
        let err = truncate_adaptive_on_lanes(
            &mut lanes,
            &partition,
            &0,
            1e-6,
            allocation,
            None,
            Some(std::slice::from_ref(&k_wrong_dim)),
        )
        .expect_err("dimension mismatch in item_sites must fail");
        assert!(
            matches!(err, PartitionedTreeTNError::SiteIndexMismatch),
            "expected SiteIndexMismatch, got {err:?}"
        );
    }
}

#[test]
fn truncate_adaptive_with_reference_matches_whole_partition_across_disjoint_pieces() {
    let k = DynIndex::new_dyn(3);
    let s = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(4);

    // 4 disjoint patches with heterogeneous volumes and norms so some are
    // dropped and some are retained & truncated.
    let p0 = SubDomainTreeTN::new(
        make_complex_chain(&k, &s, &x, 3, 1.0, 10.0),
        Projector::from_pairs([(k.clone(), 0), (s.clone(), 0)]).unwrap(),
    )
    .unwrap();
    let p1 = SubDomainTreeTN::new(
        make_complex_chain(&k, &s, &x, 3, 2.0, 1.0e-4),
        Projector::from_pairs([(k.clone(), 0), (s.clone(), 1)]).unwrap(),
    )
    .unwrap();
    let p2 = SubDomainTreeTN::new(
        make_complex_chain(&k, &s, &x, 3, 3.0, 5.0),
        Projector::from_pairs([(k.clone(), 1)]).unwrap(),
    )
    .unwrap();
    let p3 = SubDomainTreeTN::new(
        make_complex_chain(&k, &s, &x, 3, 4.0, 1.0e-5),
        Projector::from_pairs([(k.clone(), 2)]).unwrap(),
    )
    .unwrap();

    let whole =
        PartitionedTreeTN::from_subdomains(vec![p0.clone(), p1.clone(), p2.clone(), p3.clone()])
            .unwrap();
    let cutoff = 1.0e-3;
    let max_bond_dim = Some(2);
    let expected =
        truncate_adaptive(&whole, &0, cutoff, BudgetAllocation::Volume, max_bond_dim).unwrap();
    assert_eq!(
        expected.len(),
        2,
        "expected 2 surviving patches and 2 dropped patches"
    );

    let ref_norm_sq = whole.norm_squared().unwrap();
    // Volumes: p0=4, p1=4, p2=8, p3=8 => total_volume = 24.
    let total_volume = 24.0;

    let piece_a = PartitionedTreeTN::from_subdomains(vec![p0.clone(), p1.clone()]).unwrap();
    let piece_b = PartitionedTreeTN::from_subdomains(vec![p2.clone()]).unwrap();
    let piece_c = PartitionedTreeTN::from_subdomains(vec![p3.clone()]).unwrap();

    let mut reassembled_serial = Vec::new();
    for piece in [&piece_a, &piece_b, &piece_c] {
        let t = truncate_adaptive_with_reference(
            piece,
            &0,
            cutoff,
            ref_norm_sq,
            total_volume,
            max_bond_dim,
        )
        .unwrap();
        reassembled_serial.extend(t.values().cloned());
    }
    let serial_combined = PartitionedTreeTN::from_subdomains(reassembled_serial).unwrap();
    assert_partitions_bit_identical(&serial_combined, &expected);

    // Verify _on_lanes parity across lane counts and item_sites groupings.
    for n_lanes in [1, 2, 4] {
        for item_sites in [None, Some(std::slice::from_ref(&k))] {
            let mut lanes = make_lanes(n_lanes);
            let mut reassembled_lanes = Vec::new();
            for piece in [&piece_a, &piece_b, &piece_c] {
                let t = truncate_adaptive_with_reference_on_lanes(
                    &mut lanes,
                    piece,
                    &0,
                    cutoff,
                    ref_norm_sq,
                    total_volume,
                    max_bond_dim,
                    item_sites,
                )
                .unwrap();
                reassembled_lanes.extend(t.values().cloned());
            }
            let lanes_combined = PartitionedTreeTN::from_subdomains(reassembled_lanes).unwrap();
            assert_partitions_bit_identical(&lanes_combined, &expected);
        }
    }
}

#[test]
fn truncate_adaptive_with_reference_zero_volume_and_empty_partition() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);
    // p0 projects k=0, leaving s (dim 2) and x (dim 2) free => patch volume = 4.
    let p0 = SubDomainTreeTN::new(
        make_complex_chain(&k, &s, &x, 2, 1.0, 1.0),
        Projector::from_pairs([(k.clone(), 0)]).unwrap(),
    )
    .unwrap();
    let partition = PartitionedTreeTN::from_subdomains(vec![p0]).unwrap();
    let mut lanes = make_lanes(2);

    // Empty input partition + total_volume == 0.0 (and > 0.0) returns empty partition.
    let empty: PartitionedTreeTN<usize> = PartitionedTreeTN::new();
    for (ref_norm_sq, total_vol) in [(0.0, 0.0), (1.0, 0.0), (1.0, 4.0)] {
        let serial_empty =
            truncate_adaptive_with_reference(&empty, &0, 1e-6, ref_norm_sq, total_vol, None)
                .unwrap();
        assert!(serial_empty.is_empty());
        let lanes_empty = truncate_adaptive_with_reference_on_lanes(
            &mut lanes,
            &empty,
            &0,
            1e-6,
            ref_norm_sq,
            total_vol,
            None,
            None,
        )
        .unwrap();
        assert!(lanes_empty.is_empty());
    }

    // Non-empty piece + total_volume == 0.0 OR undersized total_volume (< 4.0) returns InvalidOptions.
    for (ref_norm_sq, total_vol) in [(0.0, 0.0), (1.0, 0.0), (1.0, 0.5), (1.0, 3.0)] {
        let err =
            truncate_adaptive_with_reference(&partition, &0, 1e-6, ref_norm_sq, total_vol, None)
                .expect_err("non-empty piece with undersized or zero total_volume must fail");
        assert!(
            matches!(err, PartitionedTreeTNError::InvalidOptions { .. }),
            "serial ({ref_norm_sq}, {total_vol}) returned {err:?}"
        );

        let err = truncate_adaptive_with_reference_on_lanes(
            &mut lanes,
            &partition,
            &0,
            1e-6,
            ref_norm_sq,
            total_vol,
            None,
            None,
        )
        .expect_err("lanes non-empty piece with undersized or zero total_volume must fail");
        assert!(
            matches!(err, PartitionedTreeTNError::InvalidOptions { .. }),
            "lanes ({ref_norm_sq}, {total_vol}) returned {err:?}"
        );
    }
}

#[test]
fn truncate_adaptive_with_reference_rejects_invalid_options() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);
    let p0 = SubDomainTreeTN::new(
        make_complex_chain(&k, &s, &x, 2, 1.0, 1.0),
        Projector::from_pairs([(k.clone(), 0)]).unwrap(),
    )
    .unwrap();
    let partition = PartitionedTreeTN::from_subdomains(vec![p0]).unwrap();
    let mut lanes = make_lanes(2);

    let invalid_cases = [
        // reference_norm_squared <= 0 or non-finite with non-zero total_volume
        (1e-6, 0.0, 4.0),
        (1e-6, -1.0, 4.0),
        (1e-6, f64::NAN, 4.0),
        (1e-6, f64::INFINITY, 4.0),
        (1e-6, f64::NEG_INFINITY, 4.0),
        // total_volume < 0 or non-finite
        (1e-6, 1.0, -1.0),
        (1e-6, 1.0, f64::NAN),
        (1e-6, 1.0, f64::INFINITY),
        (1e-6, 1.0, f64::NEG_INFINITY),
        // negative/non-finite reference_norm_squared even with zero total_volume
        (1e-6, -1.0, 0.0),
        (1e-6, f64::NAN, 0.0),
        (1e-6, f64::INFINITY, 0.0),
        // invalid cutoff
        (-1.0, 1.0, 4.0),
        (f64::NAN, 1.0, 4.0),
        (f64::INFINITY, 1.0, 4.0),
    ];

    for (cutoff, ref_norm_sq, total_vol) in invalid_cases {
        let err =
            truncate_adaptive_with_reference(&partition, &0, cutoff, ref_norm_sq, total_vol, None)
                .expect_err("expected InvalidOptions for serial");
        assert!(
            matches!(err, PartitionedTreeTNError::InvalidOptions { .. }),
            "serial ({cutoff}, {ref_norm_sq}, {total_vol}) returned {err:?}"
        );

        let err = truncate_adaptive_with_reference_on_lanes(
            &mut lanes,
            &partition,
            &0,
            cutoff,
            ref_norm_sq,
            total_vol,
            None,
            None,
        )
        .expect_err("expected InvalidOptions for lanes");
        assert!(
            matches!(err, PartitionedTreeTNError::InvalidOptions { .. }),
            "lanes ({cutoff}, {ref_norm_sq}, {total_vol}) returned {err:?}"
        );
    }
}
