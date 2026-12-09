//! Tests for longest-processing-time-first (LPT) patch scheduling in
//! `*_on_lanes` dispatchers (#1700).

use std::collections::HashMap;
use std::sync::{Barrier, Mutex};

use hataori_tenferro::TenferroLanes;
use tenferro_cpu::CpuEngine;
use tensor4all_core::{AnyScalar, DynIndex, IdxTensor, IndexLike};
use tensor4all_partitionedtreetn::{
    partitioned_linsolve, partitioned_linsolve_on_lanes, truncate_adaptive,
    truncate_adaptive_on_lanes, BudgetAllocation, PartitionedTreeTN, Projector, SubDomainTreeTN,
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
    let wave1 = Barrier::new(2);
    let wave2 = Barrier::new(2);

    let mapped = pttn
        .try_map_patches_on_lanes(
            |patch, session| {
                let val = patch.projector().get(&s0).unwrap();
                let slot = {
                    let mut guard = seen.lock().unwrap();
                    let pos = guard.len();
                    guard.push((val, patch.max_bond_dim()));
                    pos
                };
                if slot < 2 {
                    wave1.wait();
                } else if slot < 4 {
                    wave2.wait();
                }
                let scaled = patch
                    .data()
                    .scale_on_session(AnyScalar::new_real(2.0), session)?;
                SubDomainTreeTN::new_on_session(scaled, patch.projector().clone(), session)
            },
            &mut two_lanes,
        )
        .unwrap();

    let dispatch_order = seen.into_inner().unwrap();
    assert_eq!(dispatch_order.len(), 5);
    let mut first_wave = dispatch_order[0..2].to_vec();
    first_wave.sort_unstable();
    assert_eq!(
        first_wave,
        vec![(1, 4), (3, 4)],
        "the two heaviest patches must be dispatched in the first wave across 2 lanes"
    );
    let mut second_wave = dispatch_order[2..4].to_vec();
    second_wave.sort_unstable();
    assert_eq!(
        second_wave,
        vec![(2, 2), (4, 3)],
        "middle-weight patches must be dispatched in the second wave"
    );
    assert_eq!(
        dispatch_order[4],
        (0, 1),
        "the lightest patch must be dispatched last"
    );

    // Output must match serial try_map_patches in projector order and dense values.
    let serial = pttn
        .try_map_patches(|patch| {
            let scaled = patch.data().scale(AnyScalar::new_real(2.0))?;
            SubDomainTreeTN::new(scaled, patch.projector().clone())
        })
        .unwrap();
    let lane_projs: Vec<Projector> = mapped.iter().map(|(p, _)| p.clone()).collect();
    let serial_projs: Vec<Projector> = serial.iter().map(|(p, _)| p.clone()).collect();
    assert_eq!(lane_projs, serial_projs);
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

    // Three-way heaviest tie [1, 4, 2, 4, 4]: LPT order with deterministic
    // ascending tie-breaking is [(1, 4), (3, 4), (4, 4), (2, 2), (0, 1)], so
    // wave 1 on 2 lanes must pick (1, 4) and (3, 4) before (4, 4).
    let (s0_tie, _s1_tie, tied) = heterogeneous_partition(&[1, 4, 2, 4, 4]);
    let seen_tie = Mutex::new(Vec::new());
    let tie_wave1 = Barrier::new(2);
    let tie_wave2 = Barrier::new(2);
    let _ = tied
        .try_map_patches_on_lanes(
            |patch, _| {
                let val = patch.projector().get(&s0_tie).unwrap();
                let slot = {
                    let mut guard = seen_tie.lock().unwrap();
                    let pos = guard.len();
                    guard.push((val, patch.max_bond_dim()));
                    pos
                };
                if slot < 2 {
                    tie_wave1.wait();
                } else if slot < 4 {
                    tie_wave2.wait();
                }
                Ok(patch.clone())
            },
            &mut two_lanes,
        )
        .unwrap();
    let tie_order = seen_tie.into_inner().unwrap();
    let mut tie_first = tie_order[0..2].to_vec();
    tie_first.sort_unstable();
    assert_eq!(
        tie_first,
        vec![(1, 4), (3, 4)],
        "tied heaviest patches must break ties by ascending canonical index"
    );
    let mut tie_second = tie_order[2..4].to_vec();
    tie_second.sort_unstable();
    assert_eq!(tie_second, vec![(2, 2), (4, 4)]);
    assert_eq!(tie_order[4], (0, 1));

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
    assert_eq!(
        mapped_one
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
    let equal_wave1 = Barrier::new(2);
    let _ = equal
        .try_map_patches_on_lanes(
            |patch, _| {
                let slot = {
                    let mut guard = seen_two.lock().unwrap();
                    let pos = guard.len();
                    guard.push(patch.projector().get(&s0).unwrap());
                    pos
                };
                if slot < 2 {
                    equal_wave1.wait();
                }
                Ok(patch.clone())
            },
            &mut lanes,
        )
        .unwrap();
    let equal_order = seen_two.into_inner().unwrap();
    let mut equal_first = equal_order[0..2].to_vec();
    equal_first.sort_unstable();
    let mut equal_second = equal_order[2..4].to_vec();
    equal_second.sort_unstable();
    assert_eq!(equal_first, vec![0, 1]);
    assert_eq!(equal_second, vec![2, 3]);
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
            let serial_projs: Vec<Projector> = serial.iter().map(|(p, _)| p.clone()).collect();
            let lane_projs: Vec<Projector> = on_lanes.iter().map(|(p, _)| p.clone()).collect();
            assert_eq!(lane_projs, serial_projs);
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
fn contract_selected_on_lanes_matches_serial_with_heterogeneous_ranks() {
    let (s0, s1, left) = heterogeneous_partition(&[1, 4, 2, 3]);
    let s2 = DynIndex::new_dyn(2);
    // Project right on `s1` (node 1, matching `left`'s node 1) with heterogeneous bond dims.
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
    let serial = left
        .contract_selected(&right, &0usize, ContractionOptions::default(), &wanted)
        .unwrap();
    for n_lanes in [1usize, 2] {
        let mut lanes =
            TenferroLanes::new((0..n_lanes).map(|_| CpuEngine::serial()).collect()).unwrap();
        let on_lanes = left
            .contract_selected_on_lanes(
                &right,
                &0usize,
                ContractionOptions::default(),
                &wanted,
                None,
                &mut lanes,
            )
            .unwrap();
        let serial_projs: Vec<Projector> = serial.iter().map(|(p, _)| p.clone()).collect();
        let lane_projs: Vec<Projector> = on_lanes.iter().map(|(p, _)| p.clone()).collect();
        assert_eq!(lane_projs, serial_projs);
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
        let serial_projs: Vec<Projector> = serial.solution.iter().map(|(p, _)| p.clone()).collect();
        let lane_projs: Vec<Projector> = on_lanes.solution.iter().map(|(p, _)| p.clone()).collect();
        assert_eq!(lane_projs, serial_projs);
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
