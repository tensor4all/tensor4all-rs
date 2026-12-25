use std::collections::HashMap;

use hataori_tenferro::TenferroLanes;
use tenferro_cpu::CpuEngine;
use tensor4all_core::{AnyScalar, DynIndex, IdxTensor};
use tensor4all_treetn::{contraction::ContractionOptions, IndexMapping, LinsolveOptions, TreeTN};

use super::{dispatch_trace, reorder_for_lpt, WorkCost};
use crate::{
    partitioned_linsolve, partitioned_linsolve_on_lanes, truncate_adaptive,
    truncate_adaptive_on_lanes, BudgetAllocation, LinsolveRoute, PartitionedTreeTN, Projector,
    SubDomainTreeTN,
};

fn make_lanes(count: usize) -> TenferroLanes {
    let engines = (0..count).map(|_| CpuEngine::serial()).collect();
    TenferroLanes::new(engines).expect("create TenferroLanes")
}

/// Build a 3-node chain `0 - 1 - 2` projected onto `s0 = coord` with internal
/// bond dimensions `bond_dim` (both bonds), distinct nonzero values, and
/// predictable `max_bond_dim() == bond_dim`.
fn make_state_patch(
    s0: &DynIndex,
    s1: &DynIndex,
    s2: &DynIndex,
    coord: usize,
    bond_dim: usize,
) -> SubDomainTreeTN<usize> {
    let b01 = DynIndex::new_dyn(bond_dim);
    let b12 = DynIndex::new_dyn(bond_dim);

    let mut d0 = vec![0.0_f64; s0.dim * bond_dim];
    for r in 0..bond_dim {
        // Only slice `s0 == coord` is populated; use clean dyadic weights so
        // singular values are well-separated and deterministic.
        d0[coord + s0.dim * r] = (1.0 + coord as f64) / (1usize << r.min(6)) as f64;
    }
    let mut d1 = vec![0.0_f64; bond_dim * s1.dim * bond_dim];
    for r in 0..bond_dim {
        for p in 0..s1.dim {
            let idx = r + bond_dim * (p + s1.dim * r);
            d1[idx] = if p == (r % s1.dim) { 1.0 } else { 0.25 };
        }
    }
    let mut d2 = vec![0.0_f64; bond_dim * s2.dim];
    for r in 0..bond_dim {
        for p in 0..s2.dim {
            d2[r + bond_dim * p] = if p == ((r + coord) % s2.dim) {
                1.0
            } else {
                0.125
            };
        }
    }

    let t0 = IdxTensor::from_dense(vec![s0.clone(), b01.clone()], d0).expect("t0");
    let t1 = IdxTensor::from_dense(vec![b01.clone(), s1.clone(), b12.clone()], d1).expect("t1");
    let t2 = IdxTensor::from_dense(vec![b12.clone(), s2.clone()], d2).expect("t2");

    let mut tree = TreeTN::<IdxTensor, usize>::new();
    let n0 = tree.add_tensor(0usize, t0).expect("n0");
    let n1 = tree.add_tensor(1usize, t1).expect("n1");
    let n2 = tree.add_tensor(2usize, t2).expect("n2");
    tree.connect(n0, &b01, n1, &b01).expect("connect 0-1");
    tree.connect(n1, &b12, n2, &b12).expect("connect 1-2");

    let proj = Projector::from_pairs([(s0.clone(), coord)]).expect("proj");
    SubDomainTreeTN::new(tree, proj).expect("subdomain")
}

/// Build a diagonal patch-local 3-node MPO on `s0_out = s0_in = coord` with
/// scalar diagonal action `(2.0 + coord) * I` and bond dimension `bond_dim`.
#[allow(clippy::too_many_arguments)]
fn make_diag_op_patch(
    s0_out: &DynIndex,
    s0_in: &DynIndex,
    s1_out: &DynIndex,
    s1_in: &DynIndex,
    s2_out: &DynIndex,
    s2_in: &DynIndex,
    coord: usize,
    bond_dim: usize,
) -> SubDomainTreeTN<usize> {
    let b01 = DynIndex::new_dyn(bond_dim);
    let b12 = DynIndex::new_dyn(bond_dim);

    let mut d0 = vec![0.0_f64; s0_out.dim * s0_in.dim * bond_dim];
    // Channel 0 carries the diagonal scale `(2.0 + coord)`; higher channels
    // are zero so the operator is exact `(2 + coord) * I` while having
    // `max_bond_dim() == bond_dim`.
    d0[coord + s0_out.dim * coord] = 2.0 + coord as f64;

    let mut d1 = vec![0.0_f64; bond_dim * s1_out.dim * s1_in.dim * bond_dim];
    for p in 0..s1_out.dim {
        // r0 = 0, r1 = 0
        let idx = bond_dim * (p + s1_out.dim * p);
        d1[idx] = 1.0;
    }

    let mut d2 = vec![0.0_f64; bond_dim * s2_out.dim * s2_in.dim];
    for p in 0..s2_out.dim {
        // r = 0
        let idx = bond_dim * (p + s2_out.dim * p);
        d2[idx] = 1.0;
    }

    let t0 =
        IdxTensor::from_dense(vec![s0_out.clone(), s0_in.clone(), b01.clone()], d0).expect("op t0");
    let t1 = IdxTensor::from_dense(
        vec![b01.clone(), s1_out.clone(), s1_in.clone(), b12.clone()],
        d1,
    )
    .expect("op t1");
    let t2 =
        IdxTensor::from_dense(vec![b12.clone(), s2_out.clone(), s2_in.clone()], d2).expect("op t2");

    let mut tree = TreeTN::<IdxTensor, usize>::new();
    let n0 = tree.add_tensor(0usize, t0).expect("op n0");
    let n1 = tree.add_tensor(1usize, t1).expect("op n1");
    let n2 = tree.add_tensor(2usize, t2).expect("op n2");
    tree.connect(n0, &b01, n1, &b01).expect("op connect 0-1");
    tree.connect(n1, &b12, n2, &b12).expect("op connect 1-2");

    let proj =
        Projector::from_pairs([(s0_out.clone(), coord), (s0_in.clone(), coord)]).expect("op proj");
    SubDomainTreeTN::new(tree, proj).expect("op subdomain")
}

fn assert_partitions_bit_identical(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
    label: &str,
    allow_signed_zero: bool,
) {
    assert_eq!(actual.len(), expected.len(), "{label}: patch count");
    assert_eq!(actual.coverage(), expected.coverage(), "{label}: coverage");
    for ((a_proj, a_patch), (e_proj, e_patch)) in actual.iter().zip(expected.iter()) {
        assert_eq!(a_proj, e_proj, "{label}: projector order");
        assert_eq!(
            a_patch.data().link_dims(),
            e_patch.data().link_dims(),
            "{label}: link_dims for {e_proj:?}"
        );
        assert_eq!(
            a_patch.budget_squared().map(f64::to_bits),
            e_patch.budget_squared().map(f64::to_bits),
            "{label}: budget_squared for {e_proj:?}"
        );
        for node in 0..3usize {
            let a_idx = a_patch.data().node_index(&node).expect("actual node");
            let e_idx = e_patch.data().node_index(&node).expect("expected node");
            let a_vals = a_patch
                .data()
                .tensor(a_idx)
                .expect("actual tensor")
                .to_vec::<f64>()
                .expect("actual f64");
            let e_vals = e_patch
                .data()
                .tensor(e_idx)
                .expect("expected tensor")
                .to_vec::<f64>()
                .expect("expected f64");
            assert_eq!(a_vals.len(), e_vals.len(), "{label}: tensor len");
            for (i, (av, ev)) in a_vals.iter().zip(e_vals.iter()).enumerate() {
                let equal =
                    av.to_bits() == ev.to_bits() || (allow_signed_zero && *av == 0.0 && *ev == 0.0);
                assert!(
                    equal,
                    "{label}: bit mismatch at patch {e_proj:?} node {node} entry {i}: {av} vs {ev}"
                );
            }
        }
    }
}

#[test]
fn lpt_dispatch_heaviest_first_stable_and_bitwise_identical_across_lanes() {
    // Four patches in canonical order s0 = 0, 1, 2, 3 with very different bond
    // dimensions [1, 6, 2, 6]:
    // - patches 1 and 3 tie for heaviest (bond_dim = 6, identical param count),
    //   so LPT must schedule 1 before 3 (stable canonical tie-break),
    // - patch 2 (bond_dim = 2) next,
    // - patch 0 (bond_dim = 1) last.
    // Expected multi-lane LPT dispatch order: [1, 3, 2, 0].
    // Expected single-lane dispatch order:    [0, 1, 2, 3] (existing path).
    let s0 = DynIndex::new_dyn(4);
    let s1 = DynIndex::new_dyn(2);
    let s2 = DynIndex::new_dyn(2);
    let s0_out = DynIndex::new_dyn(4);
    let s1_out = DynIndex::new_dyn(2);
    let s2_out = DynIndex::new_dyn(2);
    let bond_dims = [1usize, 6, 2, 6];
    let expected_canonical = vec![0usize, 1, 2, 3];
    let expected_lpt = vec![1usize, 3, 2, 0];

    let state = PartitionedTreeTN::from_subdomains(
        bond_dims
            .iter()
            .enumerate()
            .map(|(coord, &d)| make_state_patch(&s0, &s1, &s2, coord, d))
            .collect(),
    )
    .expect("state partition");

    // 1. try_map_patches_on_lanes: bit-identical to serial and across 1/2/4 lanes.
    let serial_mapped = state
        .try_map_patches(|patch| {
            let scaled = patch.data().scale(AnyScalar::new_real(1.5))?;
            SubDomainTreeTN::new(scaled, patch.projector().clone())
        })
        .expect("serial try_map_patches");
    for lane_count in [1usize, 2, 4] {
        let mut lanes = make_lanes(lane_count);
        let (mapped, trace) = dispatch_trace::capture(|| {
            state
                .try_map_patches_on_lanes(
                    |patch, session| {
                        let scaled = patch
                            .data()
                            .scale_on_session(AnyScalar::new_real(1.5), session)?;
                        SubDomainTreeTN::new_on_session(scaled, patch.projector().clone(), session)
                    },
                    &mut lanes,
                )
                .expect("try_map_patches_on_lanes")
        });
        assert_partitions_bit_identical(
            &mapped,
            &serial_mapped,
            &format!("try_map_patches lanes={lane_count}"),
            false,
        );
        let expected_order = if lane_count == 1 {
            &expected_canonical
        } else {
            &expected_lpt
        };
        assert_eq!(
            trace,
            vec![expected_order.clone()],
            "try_map_patches_on_lanes dispatch order for lanes={lane_count}"
        );
    }

    // 2. truncate_adaptive_on_lanes (Volume & Norm): bit-identical across 1/2/4
    //    lanes and matches serial output/rank.
    for allocation in [BudgetAllocation::Volume, BudgetAllocation::Norm] {
        let serial_trunc =
            truncate_adaptive(&state, &0usize, 1e-12, allocation, Some(3)).expect("serial trunc");
        let mut ref_lane1 = None;
        for lane_count in [1usize, 2, 4] {
            let mut lanes = make_lanes(lane_count);
            let (trunc, trace) = dispatch_trace::capture(|| {
                truncate_adaptive_on_lanes(
                    &mut lanes,
                    &state,
                    &0usize,
                    1e-12,
                    allocation,
                    Some(3),
                    None,
                )
                .expect("truncate_adaptive_on_lanes")
            });
            assert_partitions_bit_identical(
                &trunc,
                &serial_trunc,
                &format!("truncate_adaptive({allocation:?}) vs serial lanes={lane_count}"),
                false,
            );
            if let Some(ref lane1) = ref_lane1 {
                assert_partitions_bit_identical(
                    &trunc,
                    lane1,
                    &format!("truncate_adaptive({allocation:?}) vs 1-lane lanes={lane_count}"),
                    false,
                );
            } else {
                ref_lane1 = Some(trunc);
            }
            let expected_order = if lane_count == 1 {
                &expected_canonical
            } else {
                &expected_lpt
            };
            let expected_phases = match allocation {
                BudgetAllocation::Volume => 2,
                BudgetAllocation::Norm => 1,
            };
            assert_eq!(
                trace,
                vec![expected_order.clone(); expected_phases],
                "truncate_adaptive_on_lanes({allocation:?}) dispatch order for lanes={lane_count}"
            );
        }
    }

    // 3. contract_selected_on_lanes: diagonal MPO * state on all 4 output
    //    patches, bit-identical vs serial and across 1/2/4 lanes.
    let op = PartitionedTreeTN::from_subdomains(
        bond_dims
            .iter()
            .enumerate()
            .map(|(coord, &d)| {
                make_diag_op_patch(&s0_out, &s0, &s1_out, &s1, &s2_out, &s2, coord, d)
            })
            .collect(),
    )
    .expect("op partition");
    let wanted: Vec<Projector> = (0..4usize)
        .map(|coord| Projector::from_pairs([(s0_out.clone(), coord)]).expect("wanted"))
        .collect();
    let contract_opts = ContractionOptions::zipup().with_max_bond_dim(4);
    let serial_contract = op
        .contract_selected(&state, &0usize, contract_opts.clone(), &wanted)
        .expect("serial contract_selected");
    let mut ref_contract_lane1 = None;
    for lane_count in [1usize, 2, 4] {
        let mut lanes = make_lanes(lane_count);
        let (contracted, trace) = dispatch_trace::capture(|| {
            op.contract_selected_on_lanes(
                &state,
                &0usize,
                contract_opts.clone(),
                &wanted,
                None,
                &mut lanes,
            )
            .expect("contract_selected_on_lanes")
        });
        assert_partitions_bit_identical(
            &contracted,
            &serial_contract,
            &format!("contract_selected vs serial lanes={lane_count}"),
            false,
        );
        if let Some(ref lane1) = ref_contract_lane1 {
            assert_partitions_bit_identical(
                &contracted,
                lane1,
                &format!("contract_selected vs 1-lane lanes={lane_count}"),
                false,
            );
        } else {
            ref_contract_lane1 = Some(contracted);
        }
        let expected_order = if lane_count == 1 {
            &expected_canonical
        } else {
            &expected_lpt
        };
        assert_eq!(
            trace,
            vec![expected_order.clone()],
            "contract_selected_on_lanes dispatch order for lanes={lane_count}"
        );
    }

    // 4. partitioned_linsolve_on_lanes (PatchLocal): bit-identical solution,
    //    residual, patch_residuals, sweeps, and rank vs serial and across 1/2/4 lanes.
    let s0_in = DynIndex::new_dyn(4);
    let s1_in = DynIndex::new_dyn(2);
    let s2_in = DynIndex::new_dyn(2);
    let op_ls = PartitionedTreeTN::from_subdomains(
        bond_dims
            .iter()
            .enumerate()
            .map(|(coord, &d)| {
                make_diag_op_patch(&s0_out, &s0_in, &s1_out, &s1_in, &s2_out, &s2_in, coord, d)
            })
            .collect(),
    )
    .expect("linsolve op");
    let mut in_map = HashMap::new();
    in_map.insert(
        0usize,
        IndexMapping {
            true_index: s0.clone(),
            internal_index: s0_in,
        },
    );
    in_map.insert(
        1usize,
        IndexMapping {
            true_index: s1.clone(),
            internal_index: s1_in,
        },
    );
    in_map.insert(
        2usize,
        IndexMapping {
            true_index: s2.clone(),
            internal_index: s2_in,
        },
    );
    let mut out_map = HashMap::new();
    out_map.insert(
        0usize,
        IndexMapping {
            true_index: s0.clone(),
            internal_index: s0_out,
        },
    );
    out_map.insert(
        1usize,
        IndexMapping {
            true_index: s1.clone(),
            internal_index: s1_out,
        },
    );
    out_map.insert(
        2usize,
        IndexMapping {
            true_index: s2.clone(),
            internal_index: s2_out,
        },
    );
    let ls_opts = LinsolveOptions::default()
        .with_coefficients(AnyScalar::new_real(1.0), AnyScalar::new_real(1.0))
        .with_nfullsweeps(3)
        .with_gmres_tol(1e-11)
        .with_convergence_tol(1e-10);
    let serial_ls = partitioned_linsolve(
        &op_ls,
        &state,
        state.clone(),
        &0usize,
        ls_opts.clone(),
        Some(in_map.clone()),
        Some(out_map.clone()),
    )
    .expect("serial partitioned_linsolve");
    assert_eq!(serial_ls.route, LinsolveRoute::PatchLocal);

    let mut ref_ls_lane1 = None;
    for lane_count in [1usize, 2, 4] {
        let mut lanes = make_lanes(lane_count);
        let (ls_res, trace) = dispatch_trace::capture(|| {
            partitioned_linsolve_on_lanes(
                &mut lanes,
                &op_ls,
                &state,
                state.clone(),
                &0usize,
                ls_opts.clone(),
                Some(in_map.clone()),
                Some(out_map.clone()),
                None,
            )
            .expect("partitioned_linsolve_on_lanes")
        });
        assert_eq!(ls_res.route, LinsolveRoute::PatchLocal);
        assert_eq!(ls_res.converged, serial_ls.converged);
        assert_eq!(ls_res.sweeps, serial_ls.sweeps);
        assert_eq!(
            ls_res.residual.map(f64::to_bits),
            serial_ls.residual.map(f64::to_bits),
            "linsolve residual bits vs serial lanes={lane_count}"
        );
        assert_eq!(
            ls_res
                .patch_residuals
                .iter()
                .map(|(p, r)| (p.clone(), r.map(f64::to_bits)))
                .collect::<Vec<_>>(),
            serial_ls
                .patch_residuals
                .iter()
                .map(|(p, r)| (p.clone(), r.map(f64::to_bits)))
                .collect::<Vec<_>>(),
            "linsolve patch_residuals bits vs serial lanes={lane_count}"
        );
        // The 0.14 GMRES solve can return -0.0 for a zero entry depending on
        // lane dispatch order; signed zeros are numerically identical.
        assert_partitions_bit_identical(
            &ls_res.solution,
            &serial_ls.solution,
            &format!("linsolve vs serial lanes={lane_count}"),
            true,
        );
        if let Some(ref lane1) = ref_ls_lane1 {
            assert_partitions_bit_identical(
                &ls_res.solution,
                lane1,
                &format!("linsolve vs 1-lane lanes={lane_count}"),
                true,
            );
        } else {
            ref_ls_lane1 = Some(ls_res.solution);
        }
        let expected_order = if lane_count == 1 {
            &expected_canonical
        } else {
            &expected_lpt
        };
        assert_eq!(
            trace,
            vec![expected_order.clone()],
            "partitioned_linsolve_on_lanes dispatch order for lanes={lane_count}"
        );
    }
}

#[test]
fn partitions_map_orders_the_patches_of_every_partition_in_one_dispatch() {
    // Bond dimensions [1, 6] and [2, 6]: items 0 and 1 are the patches of the
    // first partition, items 2 and 3 those of the second. The heaviest patches
    // of both partitions start first, ties in canonical order.
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let s2 = DynIndex::new_dyn(2);
    let partitions = [[1usize, 6], [2, 6]].map(|bond_dims| {
        PartitionedTreeTN::from_subdomains(
            bond_dims
                .iter()
                .enumerate()
                .map(|(coord, &d)| make_state_patch(&s0, &s1, &s2, coord, d))
                .collect(),
        )
        .expect("state partition")
    });

    for (lane_count, expected_order) in [
        (1usize, vec![0usize, 1, 2, 3]),
        (2, vec![1, 3, 2, 0]),
        (4, vec![1, 3, 2, 0]),
    ] {
        let mut lanes = make_lanes(lane_count);
        let (mapped, trace) = dispatch_trace::capture(|| {
            PartitionedTreeTN::try_map_partitions_on_lanes(
                &partitions,
                |_, patch, _| Ok(patch.clone()),
                &mut lanes,
            )
            .expect("try_map_partitions_on_lanes")
        });
        assert_eq!(trace, vec![expected_order], "lanes={lane_count}");
        for (actual, expected) in mapped.iter().zip(&partitions) {
            assert_partitions_bit_identical(
                actual,
                expected,
                &format!("try_map_partitions lanes={lane_count}"),
                false,
            );
        }
    }
}

/// Build a 3-node chain `0 - 1 - 2` projected onto `(s0 = c0, s1 = c1)` with
/// internal bond dimension `bond_dim`.
fn make_two_site_state_patch(
    s0: &DynIndex,
    s1: &DynIndex,
    s2: &DynIndex,
    c0: usize,
    c1: usize,
    bond_dim: usize,
) -> SubDomainTreeTN<usize> {
    let b01 = DynIndex::new_dyn(bond_dim);
    let b12 = DynIndex::new_dyn(bond_dim);

    let mut d0 = vec![0.0_f64; s0.dim * bond_dim];
    for r in 0..bond_dim {
        d0[c0 + s0.dim * r] = (1.0 + c0 as f64 + 0.5 * c1 as f64) / (1usize << r.min(6)) as f64;
    }
    let mut d1 = vec![0.0_f64; bond_dim * s1.dim * bond_dim];
    for r in 0..bond_dim {
        let idx = r + bond_dim * (c1 + s1.dim * r);
        d1[idx] = 1.0;
    }
    let mut d2 = vec![0.0_f64; bond_dim * s2.dim];
    for r in 0..bond_dim {
        for p in 0..s2.dim {
            d2[r + bond_dim * p] = if p == ((r + c0 + c1) % s2.dim) {
                1.0
            } else {
                0.125
            };
        }
    }

    let t0 = IdxTensor::from_dense(vec![s0.clone(), b01.clone()], d0).expect("t0");
    let t1 = IdxTensor::from_dense(vec![b01.clone(), s1.clone(), b12.clone()], d1).expect("t1");
    let t2 = IdxTensor::from_dense(vec![b12.clone(), s2.clone()], d2).expect("t2");

    let mut tree = TreeTN::<IdxTensor, usize>::new();
    let n0 = tree.add_tensor(0usize, t0).expect("n0");
    let n1 = tree.add_tensor(1usize, t1).expect("n1");
    let n2 = tree.add_tensor(2usize, t2).expect("n2");
    tree.connect(n0, &b01, n1, &b01).expect("connect 0-1");
    tree.connect(n1, &b12, n2, &b12).expect("connect 1-2");

    let proj = Projector::from_pairs([(s0.clone(), c0), (s1.clone(), c1)]).expect("proj");
    SubDomainTreeTN::new(tree, proj).expect("subdomain")
}

/// Build a diagonal patch-local 3-node MPO projected onto `(s0 = c0, s1 = c1)`
/// with scalar diagonal action `(2.0 + c0 + c1) * I` and bond dimension `bond_dim`.
#[allow(clippy::too_many_arguments)]
fn make_two_site_diag_op_patch(
    s0_out: &DynIndex,
    s0_in: &DynIndex,
    s1_out: &DynIndex,
    s1_in: &DynIndex,
    s2_out: &DynIndex,
    s2_in: &DynIndex,
    c0: usize,
    c1: usize,
    bond_dim: usize,
) -> SubDomainTreeTN<usize> {
    let b01 = DynIndex::new_dyn(bond_dim);
    let b12 = DynIndex::new_dyn(bond_dim);

    let mut d0 = vec![0.0_f64; s0_out.dim * s0_in.dim * bond_dim];
    d0[c0 + s0_out.dim * c0] = 2.0 + (c0 + c1) as f64;

    let mut d1 = vec![0.0_f64; bond_dim * s1_out.dim * s1_in.dim * bond_dim];
    d1[bond_dim * (c1 + s1_out.dim * c1)] = 1.0;

    let mut d2 = vec![0.0_f64; bond_dim * s2_out.dim * s2_in.dim];
    for p in 0..s2_out.dim {
        d2[bond_dim * (p + s2_out.dim * p)] = 1.0;
    }

    let t0 =
        IdxTensor::from_dense(vec![s0_out.clone(), s0_in.clone(), b01.clone()], d0).expect("op t0");
    let t1 = IdxTensor::from_dense(
        vec![b01.clone(), s1_out.clone(), s1_in.clone(), b12.clone()],
        d1,
    )
    .expect("op t1");
    let t2 =
        IdxTensor::from_dense(vec![b12.clone(), s2_out.clone(), s2_in.clone()], d2).expect("op t2");

    let mut tree = TreeTN::<IdxTensor, usize>::new();
    let n0 = tree.add_tensor(0usize, t0).expect("op n0");
    let n1 = tree.add_tensor(1usize, t1).expect("op n1");
    let n2 = tree.add_tensor(2usize, t2).expect("op n2");
    tree.connect(n0, &b01, n1, &b01).expect("op connect 0-1");
    tree.connect(n1, &b12, n2, &b12).expect("op connect 1-2");

    let proj = Projector::from_pairs([
        (s0_out.clone(), c0),
        (s0_in.clone(), c0),
        (s1_out.clone(), c1),
        (s1_in.clone(), c1),
    ])
    .expect("op proj");
    SubDomainTreeTN::new(tree, proj).expect("op subdomain")
}

#[test]
fn lpt_grouped_item_sites_sums_work_cost_per_group() {
    // Two groups along `s0`:
    // - group 0 (`s0 = 0`): patches with bond_dims [5, 1] -> max = 5, sum = 6
    // - group 1 (`s0 = 1`): patches with bond_dims [4, 4] -> max = 4, sum = 8
    // Summing `WorkCost` over each group's members makes group 1 heavier than
    // group 0 (8 > 6), whereas taking the first or max patch would have put
    // group 0 first (5 > 4).
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let s2 = DynIndex::new_dyn(2);
    let s0_in = DynIndex::new_dyn(2);
    let s1_in = DynIndex::new_dyn(2);
    let s2_in = DynIndex::new_dyn(2);
    let s0_out = DynIndex::new_dyn(2);
    let s1_out = DynIndex::new_dyn(2);
    let s2_out = DynIndex::new_dyn(2);

    let coords_and_dims = [
        (0usize, 0usize, 5usize),
        (0usize, 1usize, 1usize),
        (1usize, 0usize, 4usize),
        (1usize, 1usize, 4usize),
    ];
    let state = PartitionedTreeTN::from_subdomains(
        coords_and_dims
            .iter()
            .map(|&(c0, c1, d)| make_two_site_state_patch(&s0, &s1, &s2, c0, c1, d))
            .collect(),
    )
    .expect("grouped state partition");
    let group_sites = [s0.clone()];

    for allocation in [BudgetAllocation::Volume, BudgetAllocation::Norm] {
        let serial_trunc =
            truncate_adaptive(&state, &0usize, 1e-12, allocation, Some(3)).expect("serial trunc");
        let expected_phases = match allocation {
            BudgetAllocation::Volume => 2,
            BudgetAllocation::Norm => 1,
        };
        for lane_count in [1usize, 2] {
            let mut lanes = make_lanes(lane_count);
            let (trunc, trace) = dispatch_trace::capture(|| {
                truncate_adaptive_on_lanes(
                    &mut lanes,
                    &state,
                    &0usize,
                    1e-12,
                    allocation,
                    Some(3),
                    Some(&group_sites),
                )
                .expect("grouped truncate_adaptive_on_lanes")
            });
            assert_partitions_bit_identical(
                &trunc,
                &serial_trunc,
                &format!("grouped truncate_adaptive({allocation:?}) lanes={lane_count}"),
                false,
            );
            let expected_order = if lane_count == 1 {
                vec![0usize, 1]
            } else {
                vec![1usize, 0]
            };
            assert_eq!(
                trace,
                vec![expected_order; expected_phases],
                "grouped truncate_adaptive_on_lanes({allocation:?}) dispatch order lanes={lane_count}"
            );
        }
    }

    let op_ls = PartitionedTreeTN::from_subdomains(
        coords_and_dims
            .iter()
            .map(|&(c0, c1, d)| {
                make_two_site_diag_op_patch(
                    &s0_out, &s0_in, &s1_out, &s1_in, &s2_out, &s2_in, c0, c1, d,
                )
            })
            .collect(),
    )
    .expect("grouped linsolve op");
    let mut in_map = HashMap::new();
    in_map.insert(
        0usize,
        IndexMapping {
            true_index: s0.clone(),
            internal_index: s0_in,
        },
    );
    in_map.insert(
        1usize,
        IndexMapping {
            true_index: s1.clone(),
            internal_index: s1_in,
        },
    );
    in_map.insert(
        2usize,
        IndexMapping {
            true_index: s2.clone(),
            internal_index: s2_in,
        },
    );
    let mut out_map = HashMap::new();
    out_map.insert(
        0usize,
        IndexMapping {
            true_index: s0.clone(),
            internal_index: s0_out,
        },
    );
    out_map.insert(
        1usize,
        IndexMapping {
            true_index: s1.clone(),
            internal_index: s1_out,
        },
    );
    out_map.insert(
        2usize,
        IndexMapping {
            true_index: s2.clone(),
            internal_index: s2_out,
        },
    );
    let ls_opts = LinsolveOptions::default()
        .with_coefficients(AnyScalar::new_real(1.0), AnyScalar::new_real(1.0))
        .with_nfullsweeps(3)
        .with_gmres_tol(1e-11)
        .with_convergence_tol(1e-10);
    let serial_ls = partitioned_linsolve(
        &op_ls,
        &state,
        state.clone(),
        &0usize,
        ls_opts.clone(),
        Some(in_map.clone()),
        Some(out_map.clone()),
    )
    .expect("serial grouped linsolve");
    for lane_count in [1usize, 2] {
        let mut lanes = make_lanes(lane_count);
        let (ls_res, trace) = dispatch_trace::capture(|| {
            partitioned_linsolve_on_lanes(
                &mut lanes,
                &op_ls,
                &state,
                state.clone(),
                &0usize,
                ls_opts.clone(),
                Some(in_map.clone()),
                Some(out_map.clone()),
                Some(&group_sites),
            )
            .expect("grouped partitioned_linsolve_on_lanes")
        });
        assert_eq!(ls_res.route, LinsolveRoute::PatchLocal);
        assert_eq!(
            ls_res.residual.map(f64::to_bits),
            serial_ls.residual.map(f64::to_bits),
            "grouped linsolve residual bits lanes={lane_count}"
        );
        assert_partitions_bit_identical(
            &ls_res.solution,
            &serial_ls.solution,
            &format!("grouped linsolve vs serial lanes={lane_count}"),
            true,
        );
        let expected_order = if lane_count == 1 {
            vec![0usize, 1]
        } else {
            vec![1usize, 0]
        };
        assert_eq!(
            trace,
            vec![expected_order],
            "grouped partitioned_linsolve_on_lanes dispatch order lanes={lane_count}"
        );
    }
}

/// Build a bare chain of `sites.len()` nodes with the given internal bond
/// dimensions and an empty projector. `bonds` sets `cubic_bond_cost`; `sites`
/// and `bonds` together set `param_count`, the `WorkCost` tie-break.
fn make_chain_with_bonds(
    sites: &[DynIndex],
    bonds: &[usize],
    scale: f64,
) -> SubDomainTreeTN<usize> {
    assert_eq!(sites.len(), bonds.len() + 1);
    let bond_indices: Vec<DynIndex> = bonds.iter().map(|&d| DynIndex::new_dyn(d)).collect();
    let mut tensors = Vec::with_capacity(sites.len());
    for i in 0..sites.len() {
        let mut inds = Vec::new();
        let mut dim = sites[i].dim;
        if i > 0 {
            inds.push(bond_indices[i - 1].clone());
            dim *= bonds[i - 1];
        }
        inds.push(sites[i].clone());
        if i + 1 < sites.len() {
            inds.push(bond_indices[i].clone());
            dim *= bonds[i];
        }
        let data: Vec<f64> = (0..dim).map(|k| scale * (1.0 + k as f64)).collect();
        tensors.push(IdxTensor::from_dense(inds, data).expect("chain tensor"));
    }
    let tree = TreeTN::from_tensors(tensors, (0..sites.len()).collect()).expect("chain tree");
    SubDomainTreeTN::from_treetn(tree).expect("chain subdomain")
}

#[test]
fn work_cost_weights_bonds_cubically_not_by_the_largest_bond() {
    let sites: Vec<DynIndex> = (0..5).map(|_| DynIndex::new_dyn(2)).collect();

    // `wide`: bonds (3, 1) -> max 3, Σ D = 4, Σ D³ = 27 + 1 = 28.
    let wide = make_chain_with_bonds(&sites[..3], &[3, 1], 1.0);
    // `medium`: bonds (2, 2, 2, 2) -> max 2, Σ D = 8, Σ D³ = 4 * 8 = 32.
    let medium = make_chain_with_bonds(&sites, &[2, 2, 2, 2], 1.0);
    assert!(
        wide.max_bond_dim() > medium.max_bond_dim(),
        "the old max-bond ranking must prefer the one-wide-bond chain"
    );
    assert!(
        WorkCost::of_subdomain(&wide) < WorkCost::of_subdomain(&medium),
        "four D=2 bond sweeps (32) cost more than one D=3 sweep (28)"
    );

    // `big`: bonds (4, 1) -> max 4, Σ D = 5, Σ D³ = 65.
    // `three_medium`: bonds (2, 2, 2) -> max 2, Σ D = 6, Σ D³ = 24.
    let big = make_chain_with_bonds(&sites[..3], &[4, 1], 1.0);
    let three_medium = make_chain_with_bonds(&sites[..4], &[2, 2, 2], 1.0);
    assert!(
        WorkCost::of_subdomain(&big) > WorkCost::of_subdomain(&three_medium),
        "a D=4 bond (64) outweighs three D=2 bonds (24) although its linear sum is smaller"
    );

    // The same `wide` (Σ D³ = 28) also beats `three_medium`, while squared
    // weights would invert that ranking (Σ D² = 10 < 12), so the ordering is
    // pinned to the cube and not to any lower power.
    assert!(
        WorkCost::of_subdomain(&wide) > WorkCost::of_subdomain(&three_medium),
        "a D=3 bond (27) outweighs three D=2 bonds (24) although its squared sum is smaller"
    );

    // Dispatch order follows the cubic cost, not the old max-bond order.
    let (dispatched, order) =
        reorder_for_lpt(2, vec![("wide", wide), ("medium", medium)], |(_, patch)| {
            WorkCost::of_subdomain(patch)
        });
    assert_eq!(
        order.expect("two items on two lanes are reordered"),
        vec![1usize, 0]
    );
    assert_eq!(dispatched[0].0, "medium");
}

#[test]
fn work_cost_breaks_cubic_ties_by_parameter_count() {
    // `param_count` is the documented tie-break: two trees with the same
    // Σ D³ must rank by total tensor size, so equal-cost items are not ordered
    // arbitrarily.
    //
    // Both chains carry one D=2 bond (Σ D³ = 8), so only the site dimensions
    // differ: 2x2 sites give 2 * (2 * 2) = 8 parameters, 1x4 sites give
    // 1 * 2 + 4 * 2 = 10.
    let square_sites = [DynIndex::new_dyn(2), DynIndex::new_dyn(2)];
    let oblong_sites = [DynIndex::new_dyn(1), DynIndex::new_dyn(4)];
    let chain = |sites: &[DynIndex]| make_chain_with_bonds(sites, &[2], 1.0);

    let square_cost = WorkCost::of_subdomain(&chain(&square_sites));
    let oblong_cost = WorkCost::of_subdomain(&chain(&oblong_sites));
    assert_eq!(
        square_cost.cubic_bond_cost, oblong_cost.cubic_bond_cost,
        "the tie-break case must have equal cubic bond cost"
    );
    assert!(
        oblong_cost > square_cost,
        "equal Σ D³ must rank the wider parameter count higher"
    );

    let (dispatched, order) = reorder_for_lpt(
        2,
        vec![
            ("square", chain(&square_sites)),
            ("oblong", chain(&oblong_sites)),
        ],
        |(_, patch)| WorkCost::of_subdomain(patch),
    );
    assert_eq!(
        order.expect("two items on two lanes are reordered"),
        vec![1usize, 0],
        "the tie-break decides the dispatch order"
    );
    assert_eq!(dispatched[0].0, "oblong");
}
