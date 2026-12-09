//! Public-API tests for longest-processing-time-first (LPT) patch scheduling in
//! `PartitionedTreeTN::try_map_patches_on_lanes`,
//! `truncate_adaptive_on_lanes`,
//! `PartitionedTreeTN::contract_selected_on_lanes`, and
//! `partitioned_linsolve_on_lanes` (#1700, #1701).

use std::collections::HashMap;
use std::sync::Mutex;

use hataori_tenferro::TenferroLanes;
use tenferro_cpu::CpuEngine;
use tensor4all_core::{AnyScalar, DynIndex, IdxTensor, IndexLike};
use tensor4all_partitionedtreetn::{
    partitioned_linsolve, partitioned_linsolve_on_lanes, truncate_adaptive,
    truncate_adaptive_on_lanes, BudgetAllocation, LinsolveRoute, PartitionedTreeTN, Projector,
    SubDomainTreeTN,
};
use tensor4all_treetn::contraction::ContractionOptions;
use tensor4all_treetn::{IndexMapping, LinsolveOptions, TreeTN};

/// Build a 2-node chain `TreeTN` on `(s0, s1)` with an explicit bond of
/// dimension `bond_dim` and deterministic non-zero entries.
fn two_site_patch(
    s0: &DynIndex,
    s1: &DynIndex,
    bond_dim: usize,
    scale: f64,
    proj: Projector,
) -> SubDomainTreeTN<usize> {
    let bond = DynIndex::new_dyn(bond_dim);
    let d0 = s0.dim();
    let d1 = s1.dim();
    let mut data0 = vec![0.0_f64; d0 * bond_dim];
    let mut data1 = vec![0.0_f64; bond_dim * d1];
    for i in 0..d0 {
        for b in 0..bond_dim {
            data0[i * bond_dim + b] = scale * ((i + 1) as f64 + 0.1 * (b + 1) as f64);
        }
    }
    for b in 0..bond_dim {
        for j in 0..d1 {
            data1[b * d1 + j] = ((b + 1) as f64) * 0.25 + (j + 1) as f64;
        }
    }
    let t0 = IdxTensor::from_dense(vec![s0.clone(), bond.clone()], data0).unwrap();
    let t1 = IdxTensor::from_dense(vec![bond, s1.clone()], data1).unwrap();
    let tree = TreeTN::from_tensors(vec![t0, t1], vec![0usize, 1usize]).unwrap();
    let patch = SubDomainTreeTN::new(tree, proj).unwrap();
    assert_eq!(patch.max_bond_dim(), bond_dim);
    patch
}

/// Build a 3-node chain `TreeTN` on `(s0, s1, s2)` with independent bond
/// dimensions `(b01_dim, b12_dim)` so patches can share `max_bond_dim` while
/// differing in total tensor parameter count.
fn three_site_patch(
    s0: &DynIndex,
    s1: &DynIndex,
    s2: &DynIndex,
    b01_dim: usize,
    b12_dim: usize,
    scale: f64,
    proj: Projector,
) -> SubDomainTreeTN<usize> {
    let b01 = DynIndex::new_dyn(b01_dim);
    let b12 = DynIndex::new_dyn(b12_dim);
    let d0 = s0.dim();
    let d1 = s1.dim();
    let d2 = s2.dim();

    let mut data0 = vec![0.0_f64; d0 * b01_dim];
    for i in 0..d0 {
        for b in 0..b01_dim {
            data0[i * b01_dim + b] = scale * ((i + 1) as f64 + 0.1 * (b + 1) as f64);
        }
    }
    let mut data1 = vec![0.0_f64; b01_dim * d1 * b12_dim];
    for bl in 0..b01_dim {
        for m in 0..d1 {
            for br in 0..b12_dim {
                data1[(bl * d1 + m) * b12_dim + br] =
                    0.5 + 0.1 * (bl + 1) as f64 + 0.2 * (m + 1) as f64 + 0.05 * (br + 1) as f64;
            }
        }
    }
    let mut data2 = vec![0.0_f64; b12_dim * d2];
    for b in 0..b12_dim {
        for j in 0..d2 {
            data2[b * d2 + j] = ((b + 1) as f64) * 0.25 + (j + 1) as f64;
        }
    }

    let t0 = IdxTensor::from_dense(vec![s0.clone(), b01.clone()], data0).unwrap();
    let t1 = IdxTensor::from_dense(vec![b01, s1.clone(), b12.clone()], data1).unwrap();
    let t2 = IdxTensor::from_dense(vec![b12, s2.clone()], data2).unwrap();
    let tree = TreeTN::from_tensors(vec![t0, t1, t2], vec![0usize, 1usize, 2usize]).unwrap();
    let patch = SubDomainTreeTN::new(tree, proj).unwrap();
    assert_eq!(patch.max_bond_dim(), b01_dim.max(b12_dim));
    patch
}

fn heterogeneous_partition(bond_dims: &[usize]) -> (DynIndex, DynIndex, PartitionedTreeTN<usize>) {
    let s0 = DynIndex::new_dyn(bond_dims.len().max(1));
    let s1 = DynIndex::new_dyn(2);
    let patches: Vec<SubDomainTreeTN<usize>> = bond_dims
        .iter()
        .enumerate()
        .map(|(val, &bd)| {
            let proj = Projector::from_pairs([(s0.clone(), val)]).unwrap();
            two_site_patch(&s0, &s1, bd, (val + 1) as f64, proj)
        })
        .collect();
    let pttn = PartitionedTreeTN::from_subdomains(patches).unwrap();
    (s0, s1, pttn)
}

/// Assert that `observed` callback arrival order is consistent with a
/// `lane_count`-lane pull-queue executor dispatching items in
/// `expected_dispatch` order, without requiring any blocking synchronization
/// inside lane callbacks.
///
/// In a pull-queue executor with `lane_count` worker threads (`map_in_lanes`),
/// before any lane can claim item `dispatch_idx`, all `dispatch_idx` earlier
/// items have been claimed and at most `lane_count - 1` of them can still be
/// in flight on the other lanes; therefore at least
/// `dispatch_idx.saturating_sub(lane_count - 1)` earlier items must have
/// already completed their callback and recorded themselves in `observed`.
/// For `lane_count == 1` this reduces to exact equality `observed == expected_dispatch`.
fn assert_respects_lane_dispatch_order<T: Eq + std::fmt::Debug>(
    observed: &[T],
    expected_dispatch: &[T],
    lane_count: usize,
    context: &str,
) {
    assert!(lane_count >= 1, "{context}: lane_count must be >= 1");
    assert_eq!(
        observed.len(),
        expected_dispatch.len(),
        "{context}: item count mismatch (observed={observed:?}, expected={expected_dispatch:?})"
    );
    for (dispatch_idx, item) in expected_dispatch.iter().enumerate() {
        let obs_pos = observed
            .iter()
            .position(|seen| seen == item)
            .unwrap_or_else(|| {
                panic!("{context}: expected item {item:?} missing from observed order {observed:?}")
            });
        let min_obs_pos = dispatch_idx.saturating_sub(lane_count - 1);
        assert!(
            obs_pos >= min_obs_pos,
            "{context}: item {item:?} at expected dispatch index {dispatch_idx} \
             was observed at position {obs_pos}, earlier than the {lane_count}-lane \
             lower bound {min_obs_pos} (observed={observed:?}, expected={expected_dispatch:?})"
        );
    }
}

/// Assert bit-for-bit parity of two `f64` `PartitionedTreeTN` results:
/// canonical projector order, coverage, `link_dims`, and every tensor entry's
/// IEEE-754 bit pattern.
fn assert_partitions_bit_identical(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
    label: &str,
) {
    assert_eq!(actual.len(), expected.len(), "{label}: patch count");
    assert_eq!(actual.coverage(), expected.coverage(), "{label}: coverage");
    for ((a_proj, a_patch), (e_proj, e_patch)) in actual.iter().zip(expected.iter()) {
        assert_eq!(a_proj, e_proj, "{label}: canonical projector order");
        assert_eq!(
            a_patch.data().link_dims(),
            e_patch.data().link_dims(),
            "{label}: link_dims for {e_proj:?}"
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
                .to_vec::<f64>()
                .unwrap();
            let e_vals = e_patch
                .data()
                .tensor(e_idx)
                .unwrap()
                .to_vec::<f64>()
                .unwrap();
            assert_eq!(a_vals.len(), e_vals.len(), "{label}: tensor len");
            for (i, (av, ev)) in a_vals.iter().zip(e_vals.iter()).enumerate() {
                assert_eq!(
                    av.to_bits(),
                    ev.to_bits(),
                    "{label}: bit mismatch at patch {e_proj:?} node {node} entry {i}: {av} vs {ev}"
                );
            }
        }
    }
}

#[test]
fn try_map_patches_on_lanes_dispatches_heavy_patches_first() {
    // Canonical order of patches has bond dims [1, 4, 2, 4, 3].
    // On multiple lanes, LPT order dispatches bond dims
    // [4 (val=1), 4 (val=3), 3 (val=4), 2 (val=2), 1 (val=0)].
    // On a single lane (lane_count == 1), LPT reordering is intentionally
    // bypassed and canonical order is preserved (#1701).
    let (s0, _s1, pttn) = heterogeneous_partition(&[1, 4, 2, 4, 3]);
    let mut two_lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let seen = Mutex::new(Vec::new());

    let mapped = pttn
        .try_map_patches_on_lanes(
            |patch, session| {
                let val = patch.projector().get(&s0).unwrap();
                seen.lock().unwrap().push((val, patch.max_bond_dim()));
                let scaled = patch
                    .data()
                    .scale_on_session(AnyScalar::new_real(2.0), session)?;
                SubDomainTreeTN::new_on_session(scaled, patch.projector().clone(), session)
            },
            &mut two_lanes,
        )
        .unwrap();

    let dispatch_order = seen.into_inner().unwrap();
    let expected_lpt = vec![(1, 4), (3, 4), (4, 3), (2, 2), (0, 1)];
    assert_respects_lane_dispatch_order(
        &dispatch_order,
        &expected_lpt,
        2,
        "heterogeneous [1, 4, 2, 4, 3] on 2 lanes",
    );
    assert!(
        matches!(dispatch_order[0], (1, 4) | (3, 4)),
        "first observed patch on 2 lanes must be one of the two heaviest patches, got {:?}",
        dispatch_order[0]
    );

    // Output must match serial try_map_patches bit-identically and in dense values.
    let serial = pttn
        .try_map_patches(|patch| {
            let scaled = patch.data().scale(AnyScalar::new_real(2.0))?;
            SubDomainTreeTN::new(scaled, patch.projector().clone())
        })
        .unwrap();
    assert_partitions_bit_identical(&mapped, &serial, "try_map_patches 2 lanes vs serial");
    assert_eq!(
        mapped
            .to_treetn()
            .unwrap()
            .to_dense()
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        serial
            .to_treetn()
            .unwrap()
            .to_dense()
            .unwrap()
            .to_vec::<f64>()
            .unwrap()
    );

    // Four-way heaviest tie [1, 4, 2, 4, 4, 4]: ascending canonical tie-breaking
    // gives [(1, 4), (3, 4), (4, 4), (5, 4), (2, 2), (0, 1)]. On 2 lanes the
    // first observed patch must be (1, 4) or (3, 4), never (4, 4) or (5, 4),
    // which rules out descending tie-breaking under every OS schedule.
    let (s0_tie, _s1_tie, tied) = heterogeneous_partition(&[1, 4, 2, 4, 4, 4]);
    let seen_tie = Mutex::new(Vec::new());
    let _ = tied
        .try_map_patches_on_lanes(
            |patch, _| {
                let val = patch.projector().get(&s0_tie).unwrap();
                seen_tie.lock().unwrap().push((val, patch.max_bond_dim()));
                Ok(patch.clone())
            },
            &mut two_lanes,
        )
        .unwrap();
    let tie_order = seen_tie.into_inner().unwrap();
    assert_respects_lane_dispatch_order(
        &tie_order,
        &[(1, 4), (3, 4), (4, 4), (5, 4), (2, 2), (0, 1)],
        2,
        "4-way heaviest tie [1, 4, 2, 4, 4, 4] on 2 lanes",
    );

    // Equal max_bond_dim (4), differing param_count: 3-node patches with bond
    // pairs [(4, 1), (4, 1), (4, 4), (4, 4)] have strictly larger param_count
    // on patches 2 and 3, so LPT dispatches [2, 3, 0, 1]. On 2 lanes the first
    // observed patch must be 2 or 3 (disjoint from canonical {0, 1}).
    let ps0 = DynIndex::new_dyn(4);
    let ps1 = DynIndex::new_dyn(2);
    let ps2 = DynIndex::new_dyn(2);
    let param_patches: Vec<SubDomainTreeTN<usize>> = [(4usize, 1usize), (4, 1), (4, 4), (4, 4)]
        .iter()
        .enumerate()
        .map(|(val, &(b01, b12))| {
            let proj = Projector::from_pairs([(ps0.clone(), val)]).unwrap();
            three_site_patch(&ps0, &ps1, &ps2, b01, b12, (val + 1) as f64, proj)
        })
        .collect();
    let param_pttn = PartitionedTreeTN::from_subdomains(param_patches).unwrap();
    let seen_param = Mutex::new(Vec::new());
    let _ = param_pttn
        .try_map_patches_on_lanes(
            |patch, _| {
                seen_param
                    .lock()
                    .unwrap()
                    .push(patch.projector().get(&ps0).unwrap());
                Ok(patch.clone())
            },
            &mut two_lanes,
        )
        .unwrap();
    let param_order = seen_param.into_inner().unwrap();
    assert_respects_lane_dispatch_order(
        &param_order,
        &[2, 3, 0, 1],
        2,
        "equal max_bond_dim secondary param_count tie-break on 2 lanes",
    );

    // Single-lane bypass (#1701): 1 lane preserves canonical order and matches serial.
    let mut one_lane = TenferroLanes::new(vec![CpuEngine::serial()]).unwrap();
    let seen_one = Mutex::new(Vec::new());
    let mapped_one = pttn
        .try_map_patches_on_lanes(
            |patch, session| {
                let val = patch.projector().get(&s0).unwrap();
                seen_one.lock().unwrap().push((val, patch.max_bond_dim()));
                let scaled = patch
                    .data()
                    .scale_on_session(AnyScalar::new_real(2.0), session)?;
                SubDomainTreeTN::new_on_session(scaled, patch.projector().clone(), session)
            },
            &mut one_lane,
        )
        .unwrap();
    assert_eq!(
        seen_one.into_inner().unwrap(),
        vec![(0, 1), (1, 4), (2, 2), (3, 4), (4, 3)],
        "single-lane dispatch must preserve canonical patch order"
    );
    assert_partitions_bit_identical(&mapped_one, &serial, "try_map_patches 1 lane vs serial");
}

#[test]
fn try_map_patches_on_lanes_edge_cases_empty_single_and_equal_rank() {
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();

    // 0 patches
    let empty: PartitionedTreeTN<usize> = PartitionedTreeTN::new();
    let empty_out = empty
        .try_map_patches_on_lanes(|p, _| Ok(p.clone()), &mut lanes)
        .unwrap();
    assert!(empty_out.is_empty());

    // 1 patch
    let (_s0, _s1, single) = heterogeneous_partition(&[3]);
    let single_out = single
        .try_map_patches_on_lanes(|p, _| Ok(p.clone()), &mut lanes)
        .unwrap();
    assert_eq!(single_out.len(), 1);
    assert_partitions_bit_identical(&single_out, &single, "single patch identity map");
    assert_eq!(
        single_out
            .to_treetn()
            .unwrap()
            .to_dense()
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        single
            .to_treetn()
            .unwrap()
            .to_dense()
            .unwrap()
            .to_vec::<f64>()
            .unwrap()
    );

    // Equal-rank patches: deterministic ascending projector tie-breaking on 1 and 2 lanes.
    let (s0, _s1, equal) = heterogeneous_partition(&[2, 2, 2, 2]);
    let mut one_lane = TenferroLanes::new(vec![CpuEngine::serial()]).unwrap();
    let seen = Mutex::new(Vec::new());
    let _ = equal
        .try_map_patches_on_lanes(
            |patch, _| {
                seen.lock()
                    .unwrap()
                    .push(patch.projector().get(&s0).unwrap());
                Ok(patch.clone())
            },
            &mut one_lane,
        )
        .unwrap();
    assert_eq!(seen.into_inner().unwrap(), vec![0, 1, 2, 3]);

    let seen_two = Mutex::new(Vec::new());
    let _ = equal
        .try_map_patches_on_lanes(
            |patch, _| {
                seen_two
                    .lock()
                    .unwrap()
                    .push(patch.projector().get(&s0).unwrap());
                Ok(patch.clone())
            },
            &mut lanes,
        )
        .unwrap();
    let equal_order = seen_two.into_inner().unwrap();
    assert_respects_lane_dispatch_order(
        &equal_order,
        &[0, 1, 2, 3],
        2,
        "equal-rank [2, 2, 2, 2] on 2 lanes",
    );
}

#[test]
fn truncate_adaptive_on_lanes_matches_serial_with_heterogeneous_ranks() {
    let (_s0, _s1, pttn) = heterogeneous_partition(&[1, 4, 2, 4, 3]);
    for allocation in [BudgetAllocation::Volume, BudgetAllocation::Norm] {
        let serial = truncate_adaptive(&pttn, &0usize, 1.0e-6, allocation, Some(2)).unwrap();
        for n_lanes in [1usize, 2] {
            let mut lanes =
                TenferroLanes::new((0..n_lanes).map(|_| CpuEngine::serial()).collect()).unwrap();
            let on_lanes = truncate_adaptive_on_lanes(
                &mut lanes,
                &pttn,
                &0usize,
                1.0e-6,
                allocation,
                Some(2),
                None,
            )
            .unwrap();
            for (_proj, patch) in on_lanes.iter() {
                assert!(
                    patch.max_bond_dim() <= 2,
                    "truncate_adaptive_on_lanes({allocation:?}) lanes={n_lanes} exceeded max_bond_dim cap 2"
                );
            }
            assert_partitions_bit_identical(
                &on_lanes,
                &serial,
                &format!("truncate_adaptive({allocation:?}) lanes={n_lanes}"),
            );
            assert_eq!(
                on_lanes
                    .to_treetn()
                    .unwrap()
                    .to_dense()
                    .unwrap()
                    .to_vec::<f64>()
                    .unwrap(),
                serial
                    .to_treetn()
                    .unwrap()
                    .to_dense()
                    .unwrap()
                    .to_vec::<f64>()
                    .unwrap()
            );
        }
    }

    // Exercise the BudgetAllocation::Volume patch-dropping path on heterogeneous
    // ranks where one patch has tiny norm relative to the global cutoff.
    let s0 = DynIndex::new_dyn(5);
    let s1 = DynIndex::new_dyn(2);
    let drop_specs = [
        (1usize, 1.0e-9_f64),
        (4, 2.0),
        (2, 1.0e-9),
        (4, 4.0),
        (3, 5.0),
    ];
    let drop_patches: Vec<SubDomainTreeTN<usize>> = drop_specs
        .iter()
        .enumerate()
        .map(|(val, &(bd, scale))| {
            let proj = Projector::from_pairs([(s0.clone(), val)]).unwrap();
            two_site_patch(&s0, &s1, bd, scale, proj)
        })
        .collect();
    let drop_pttn = PartitionedTreeTN::from_subdomains(drop_patches).unwrap();
    let serial_drop = truncate_adaptive(
        &drop_pttn,
        &0usize,
        1.0e-4,
        BudgetAllocation::Volume,
        Some(2),
    )
    .unwrap();
    assert!(
        serial_drop.len() < drop_pttn.len(),
        "Volume allocation fixture must drop at least one tiny-norm patch"
    );
    for n_lanes in [1usize, 2] {
        let mut lanes =
            TenferroLanes::new((0..n_lanes).map(|_| CpuEngine::serial()).collect()).unwrap();
        let on_lanes = truncate_adaptive_on_lanes(
            &mut lanes,
            &drop_pttn,
            &0usize,
            1.0e-4,
            BudgetAllocation::Volume,
            Some(2),
            None,
        )
        .unwrap();
        assert_partitions_bit_identical(
            &on_lanes,
            &serial_drop,
            &format!("truncate_adaptive(Volume, patch-drop) lanes={n_lanes}"),
        );
    }
}

#[test]
fn contract_selected_on_lanes_matches_serial_with_heterogeneous_ranks() {
    let (s0, s1, left) = heterogeneous_partition(&[1, 4, 2, 3]);
    let s2 = DynIndex::new_dyn(2);
    // Project right on `s1` (node 1, matching `left`'s node 1) with heterogeneous bond dims.
    // Each wanted output projector on `s0` overlaps both right patches (`s1 = 0` and `s1 = 1`),
    // so every output item exercises multi-contribution GroupSum accumulation.
    let right_patches: Vec<SubDomainTreeTN<usize>> = [2usize, 3]
        .iter()
        .enumerate()
        .map(|(val, &bd)| {
            let proj = Projector::from_pairs([(s1.clone(), val)]).unwrap();
            two_site_patch(&s2, &s1, bd, 0.5 * (val + 1) as f64, proj)
        })
        .collect();
    let right = PartitionedTreeTN::from_subdomains(right_patches).unwrap();

    let wanted: Vec<Projector> = (0..4)
        .map(|val| Projector::from_pairs([(s0.clone(), val)]).unwrap())
        .collect();
    for (label, opts) in [
        ("default", ContractionOptions::default()),
        (
            "zipup-cap3",
            ContractionOptions::zipup().with_max_bond_dim(3),
        ),
    ] {
        let serial = left
            .contract_selected(&right, &0usize, opts.clone(), &wanted)
            .unwrap();
        for n_lanes in [1usize, 2] {
            let mut lanes =
                TenferroLanes::new((0..n_lanes).map(|_| CpuEngine::serial()).collect()).unwrap();
            let on_lanes = left
                .contract_selected_on_lanes(
                    &right,
                    &0usize,
                    opts.clone(),
                    &wanted,
                    None,
                    &mut lanes,
                )
                .unwrap();
            assert_partitions_bit_identical(
                &on_lanes,
                &serial,
                &format!("contract_selected({label}) lanes={n_lanes}"),
            );
            assert_eq!(
                on_lanes
                    .to_treetn()
                    .unwrap()
                    .to_dense()
                    .unwrap()
                    .to_vec::<f64>()
                    .unwrap(),
                serial
                    .to_treetn()
                    .unwrap()
                    .to_dense()
                    .unwrap()
                    .to_vec::<f64>()
                    .unwrap()
            );
        }
    }
}

#[test]
fn partitioned_linsolve_on_lanes_matches_serial_with_heterogeneous_ranks() {
    let s0_in = DynIndex::new_dyn(3);
    let s1_in = DynIndex::new_dyn(2);
    let s0_out = DynIndex::new_dyn(3);
    let s1_out = DynIndex::new_dyn(2);

    // Build patch-diagonal operator with heterogeneous bond dims [1, 3, 2].
    let mut op_patches = Vec::new();
    let mut rhs_patches = Vec::new();
    let mut init_patches = Vec::new();
    for (val, &bd) in [1usize, 3, 2].iter().enumerate() {
        let proj_rhs = Projector::from_pairs([(s0_in.clone(), val)]).unwrap();
        rhs_patches.push(two_site_patch(
            &s0_in,
            &s1_in,
            bd,
            (val + 1) as f64,
            proj_rhs.clone(),
        ));
        init_patches.push(two_site_patch(&s0_in, &s1_in, 1, 0.5, proj_rhs));

        // Identity-like diagonal operator patch on (s0_out, s0_in, bond) x (bond, s1_out, s1_in)
        // in column-major layout.
        let bond = DynIndex::new_dyn(bd);
        let mut d0 = vec![0.0_f64; 3 * 3 * bd];
        d0[val + val * 3] = (val + 2) as f64;
        let mut d1 = vec![0.0_f64; bd * 2 * 2];
        for i in 0..2 {
            d1[i * bd + i * bd * 2] = 1.0;
        }
        let t0 =
            IdxTensor::from_dense(vec![s0_out.clone(), s0_in.clone(), bond.clone()], d0).unwrap();
        let t1 = IdxTensor::from_dense(vec![bond, s1_out.clone(), s1_in.clone()], d1).unwrap();
        let op_tree = TreeTN::from_tensors(vec![t0, t1], vec![0usize, 1usize]).unwrap();
        let proj_op = Projector::from_pairs([(s0_out.clone(), val), (s0_in.clone(), val)]).unwrap();
        op_patches.push(SubDomainTreeTN::new(op_tree, proj_op).unwrap());
    }

    let op = PartitionedTreeTN::from_subdomains(op_patches).unwrap();
    let rhs = PartitionedTreeTN::from_subdomains(rhs_patches).unwrap();
    let init = PartitionedTreeTN::from_subdomains(init_patches).unwrap();

    let in_map = HashMap::from([
        (
            0usize,
            IndexMapping {
                true_index: s0_in.clone(),
                internal_index: s0_in.clone(),
            },
        ),
        (
            1usize,
            IndexMapping {
                true_index: s1_in.clone(),
                internal_index: s1_in.clone(),
            },
        ),
    ]);
    let out_map = HashMap::from([
        (
            0usize,
            IndexMapping {
                true_index: s0_in.clone(),
                internal_index: s0_out.clone(),
            },
        ),
        (
            1usize,
            IndexMapping {
                true_index: s1_in.clone(),
                internal_index: s1_out.clone(),
            },
        ),
    ]);

    let opts = LinsolveOptions::default().with_nfullsweeps(2);
    let serial = partitioned_linsolve(
        &op,
        &rhs,
        init.clone(),
        &0usize,
        opts.clone(),
        Some(in_map.clone()),
        Some(out_map.clone()),
    )
    .unwrap();
    assert_eq!(serial.route, LinsolveRoute::PatchLocal);

    for n_lanes in [1usize, 2] {
        let mut lanes =
            TenferroLanes::new((0..n_lanes).map(|_| CpuEngine::serial()).collect()).unwrap();
        let on_lanes = partitioned_linsolve_on_lanes(
            &mut lanes,
            &op,
            &rhs,
            init.clone(),
            &0usize,
            opts.clone(),
            Some(in_map.clone()),
            Some(out_map.clone()),
            None,
        )
        .unwrap();
        assert_eq!(on_lanes.route, LinsolveRoute::PatchLocal);
        assert_eq!(on_lanes.converged, serial.converged);
        assert_eq!(on_lanes.sweeps, serial.sweeps);
        assert_eq!(
            on_lanes.residual.map(f64::to_bits),
            serial.residual.map(f64::to_bits),
            "linsolve residual bits mismatch lanes={n_lanes}"
        );
        assert_eq!(
            on_lanes
                .patch_residuals
                .iter()
                .map(|(p, r)| (p.clone(), r.map(f64::to_bits)))
                .collect::<Vec<_>>(),
            serial
                .patch_residuals
                .iter()
                .map(|(p, r)| (p.clone(), r.map(f64::to_bits)))
                .collect::<Vec<_>>(),
            "linsolve patch_residuals bits mismatch lanes={n_lanes}"
        );
        assert_partitions_bit_identical(
            &on_lanes.solution,
            &serial.solution,
            &format!("partitioned_linsolve lanes={n_lanes}"),
        );
        assert_eq!(
            on_lanes
                .solution
                .to_treetn()
                .unwrap()
                .to_dense()
                .unwrap()
                .to_vec::<f64>()
                .unwrap(),
            serial
                .solution
                .to_treetn()
                .unwrap()
                .to_dense()
                .unwrap()
                .to_vec::<f64>()
                .unwrap()
        );
    }
}
