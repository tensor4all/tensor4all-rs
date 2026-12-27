//! Tests for full-topology implicit-identity patches (#1410 Step 2).

use super::*;
use crate::error::PartitionedTreeTNError;
use hataori_tenferro::TenferroLanes;
use tenferro_cpu::CpuEngine;
use tensor4all_core::{AnyScalar, DynIndex, IdxTensor};
use tensor4all_tensorbackend::with_default_backend;
use tensor4all_treetn::{contraction::ContractionOptions, TreeTN, TruncationOptions};

/// Build a 5-site chain state `0 - 1 - 2 - 3 - 4` with bond dim `bond_dim`
/// and physical dim `2` at every site.
fn build_chain_state(sites: &[DynIndex], bond_dim: usize, seed: u64) -> TreeTN<IdxTensor, usize> {
    let n = sites.len();
    let mut rng = Lcg(seed);
    let bonds: Vec<DynIndex> = (0..n - 1).map(|_| DynIndex::new_dyn(bond_dim)).collect();
    let mut tensors = Vec::with_capacity(n);
    for i in 0..n {
        let mut indices = Vec::new();
        if i > 0 {
            indices.push(bonds[i - 1].clone());
        }
        indices.push(sites[i].clone());
        if i + 1 < n {
            indices.push(bonds[i].clone());
        }
        let len: usize = indices.iter().map(|idx| idx.dim).product();
        let vals: Vec<f64> = (0..len).map(|_| rng.next_value()).collect();
        tensors.push(IdxTensor::from_dense(indices, vals).unwrap());
    }
    TreeTN::from_tensors(tensors, (0..n).collect()).unwrap()
}

/// Build a 1-element site-free scalar `1.0_f64` tensor with the given dim-1 bonds.
fn implicit_one_f64(bonds: Vec<DynIndex>) -> IdxTensor {
    IdxTensor::from_dense(bonds, vec![1.0_f64]).unwrap()
}

/// Build a 2x2 dense matrix tensor on `(s_out, s_in)` with the given bonds.
fn mat_tensor_f64(
    s_out: &DynIndex,
    s_in: &DynIndex,
    bonds: Vec<DynIndex>,
    mat: [f64; 4],
) -> IdxTensor {
    let mut indices = vec![s_out.clone(), s_in.clone()];
    indices.extend(bonds);
    IdxTensor::from_dense(indices, mat.to_vec()).unwrap()
}

/// Build a full-topology dense reference operator where `explicit_mats` gives
/// the 2x2 matrix at explicit sites and all other sites hold the 2x2 identity.
fn build_full_chain_operator(
    s_out: &[DynIndex],
    s_in: &[DynIndex],
    explicit_mats: &[(usize, [f64; 4])],
) -> TreeTN<IdxTensor, usize> {
    let n = s_out.len();
    let bonds: Vec<DynIndex> = (0..n - 1).map(|_| DynIndex::new_dyn(1)).collect();
    let eye = [1.0, 0.0, 0.0, 1.0];
    let mut tensors = Vec::with_capacity(n);
    for i in 0..n {
        let mut node_bonds = Vec::new();
        if i > 0 {
            node_bonds.push(bonds[i - 1].clone());
        }
        if i + 1 < n {
            node_bonds.push(bonds[i].clone());
        }
        let mat = explicit_mats
            .iter()
            .find(|(idx, _)| *idx == i)
            .map(|(_, m)| *m)
            .unwrap_or(eye);
        tensors.push(mat_tensor_f64(&s_out[i], &s_in[i], node_bonds, mat));
    }
    TreeTN::from_tensors(tensors, (0..n).collect()).unwrap()
}

/// Build an implicit-identity chain operator where `explicit_mats` gives the
/// 2x2 matrix at explicit sites and all other sites are implicit identity.
fn build_implicit_chain_operator(
    s_out: &[DynIndex],
    s_in: &[DynIndex],
    explicit_mats: &[(usize, [f64; 4])],
    projector: Projector,
) -> SubDomainTreeTN<usize> {
    let n = s_out.len();
    let bonds: Vec<DynIndex> = (0..n - 1).map(|_| DynIndex::new_dyn(1)).collect();
    let mut tensors = Vec::with_capacity(n);
    let mut implicit = Vec::new();
    for i in 0..n {
        let mut node_bonds = Vec::new();
        if i > 0 {
            node_bonds.push(bonds[i - 1].clone());
        }
        if i + 1 < n {
            node_bonds.push(bonds[i].clone());
        }
        if let Some((_, mat)) = explicit_mats.iter().find(|(idx, _)| *idx == i) {
            tensors.push(mat_tensor_f64(&s_out[i], &s_in[i], node_bonds, *mat));
        } else {
            tensors.push(implicit_one_f64(node_bonds));
            implicit.push(i);
        }
    }
    let tree = TreeTN::from_tensors(tensors, (0..n).collect()).unwrap();
    SubDomainTreeTN::with_implicit_identity_nodes(tree, projector, implicit).unwrap()
}

#[test]
fn constructor_getters_and_invariants() {
    let s_in: Vec<_> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let s_out: Vec<_> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let op = build_implicit_chain_operator(
        &s_out,
        &s_in,
        &[(0, [1.0, 2.0, 3.0, 4.0])],
        Projector::new(),
    );
    assert!(op.has_implicit_identity_nodes());
    assert!(!op.is_implicit_identity(&0));
    assert!(op.is_implicit_identity(&1));
    assert!(op.is_implicit_identity(&2));

    // Empty implicit set canonicalizes to false.
    let full_tree = build_full_chain_operator(&s_out, &s_in, &[(0, [1.0, 2.0, 3.0, 4.0])]);
    let full =
        SubDomainTreeTN::with_implicit_identity_nodes(full_tree.clone(), Projector::new(), [])
            .unwrap();
    assert!(!full.has_implicit_identity_nodes());
    assert!(!full.is_implicit_identity(&0));

    // Unknown node in implicit set is rejected.
    let err = SubDomainTreeTN::with_implicit_identity_nodes(
        full_tree.clone(),
        Projector::new(),
        [99usize],
    )
    .unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::InvalidOptions { .. }));

    // Node with site indices cannot be marked implicit identity.
    let err = SubDomainTreeTN::with_implicit_identity_nodes(full_tree, Projector::new(), [0usize])
        .unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::InvalidOptions { .. }));
}

#[test]
fn few_site_disconnected_support_matches_dense_reference() {
    let n = 5;
    let s_in: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let s_out: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let target_tree = build_chain_state(&s_in, 2, 0x1410_0001);
    let target = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::from_treetn(target_tree.clone()).unwrap(),
    )
    .unwrap();

    // Disconnected explicit support: sites 0 and 3 on a 5-site chain!
    let mats = vec![(0, [1.5, -0.5, 0.25, 2.0]), (3, [0.0, 1.0, -1.0, 0.5])];
    let op_patch = build_implicit_chain_operator(&s_out, &s_in, &mats, Projector::new());
    let op = PartitionedTreeTN::from_subdomain(op_patch).unwrap();

    let full_op_tree = build_full_chain_operator(&s_out, &s_in, &mats);
    let full_op =
        PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(full_op_tree).unwrap())
            .unwrap();

    let opts = ContractionOptions::default();
    let res_lr = op.contract(&target, &0, opts.clone()).unwrap();
    let res_rl = target.contract(&op, &0, opts.clone()).unwrap();
    let ref_lr = full_op.contract(&target, &0, opts.clone()).unwrap();

    // Output has s_out on sites 0, 3 and s_in on sites 1, 2, 4.
    let expected_out = [
        s_out[0].clone(),
        s_in[1].clone(),
        s_in[2].clone(),
        s_out[3].clone(),
        s_in[4].clone(),
    ];
    let ref_dense = ref_lr
        .to_dense::<f64>()
        .unwrap()
        .replaceind(&s_out[1], &s_in[1])
        .unwrap()
        .replaceind(&s_out[2], &s_in[2])
        .unwrap()
        .replaceind(&s_out[4], &s_in[4])
        .unwrap()
        .permute_indices(&expected_out)
        .unwrap();
    let lr_dense = res_lr
        .to_dense::<f64>()
        .unwrap()
        .permute_indices(&expected_out)
        .unwrap();
    let rl_dense = res_rl
        .to_dense::<f64>()
        .unwrap()
        .permute_indices(&expected_out)
        .unwrap();

    for (a, b) in lr_dense
        .to_vec::<f64>()
        .unwrap()
        .iter()
        .zip(ref_dense.to_vec::<f64>().unwrap().iter())
    {
        assert!((a - b).abs() < 1e-12, "lr mismatch: {a} vs {b}");
    }
    for (a, b) in rl_dense
        .to_vec::<f64>()
        .unwrap()
        .iter()
        .zip(ref_dense.to_vec::<f64>().unwrap().iter())
    {
        assert!((a - b).abs() < 1e-12, "rl mismatch: {a} vs {b}");
    }
}

#[test]
fn explicit_subset_with_bond_dim_gt_1_matches_dense_reference() {
    let n = 5;
    let s_in: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let s_out: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let target_tree = build_chain_state(&s_in, 2, 0x1410_0002);
    let target =
        PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(target_tree).unwrap())
            .unwrap();

    // Two-site operator on sites 1 and 2 with bond dim 2 between them; sites 0, 3, 4 implicit.
    let b01 = DynIndex::new_dyn(1);
    let b12 = DynIndex::new_dyn(2);
    let b23 = DynIndex::new_dyn(1);
    let b34 = DynIndex::new_dyn(1);
    let mut rng = Lcg(0x1410_0003);
    let t1_vals: Vec<f64> = (0..8).map(|_| rng.next_value()).collect();
    let t2_vals: Vec<f64> = (0..8).map(|_| rng.next_value()).collect();

    let t1 = IdxTensor::from_dense(
        vec![b01.clone(), s_out[1].clone(), s_in[1].clone(), b12.clone()],
        t1_vals.clone(),
    )
    .unwrap();
    let t2 = IdxTensor::from_dense(
        vec![b12.clone(), s_out[2].clone(), s_in[2].clone(), b23.clone()],
        t2_vals.clone(),
    )
    .unwrap();

    let op_tree = TreeTN::from_tensors(
        vec![
            implicit_one_f64(vec![b01.clone()]),
            t1.clone(),
            t2.clone(),
            implicit_one_f64(vec![b23.clone(), b34.clone()]),
            implicit_one_f64(vec![b34.clone()]),
        ],
        vec![0, 1, 2, 3, 4],
    )
    .unwrap();
    let op_patch =
        SubDomainTreeTN::with_implicit_identity_nodes(op_tree, Projector::new(), [0, 3, 4])
            .unwrap();
    assert!(op_patch.max_bond_dim() == 2);
    let op = PartitionedTreeTN::from_subdomain(op_patch).unwrap();

    // Full reference operator with identity matrices on 0, 3, 4.
    let eye = [1.0, 0.0, 0.0, 1.0];
    let full_tree = TreeTN::from_tensors(
        vec![
            mat_tensor_f64(&s_out[0], &s_in[0], vec![b01.clone()], eye),
            t1,
            t2,
            mat_tensor_f64(&s_out[3], &s_in[3], vec![b23.clone(), b34.clone()], eye),
            mat_tensor_f64(&s_out[4], &s_in[4], vec![b34.clone()], eye),
        ],
        vec![0, 1, 2, 3, 4],
    )
    .unwrap();
    let full_op =
        PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(full_tree).unwrap())
            .unwrap();

    let opts = ContractionOptions::default();
    let res = op.contract(&target, &0, opts.clone()).unwrap();
    let ref_res = full_op.contract(&target, &0, opts).unwrap();

    let expected_out = [
        s_in[0].clone(),
        s_out[1].clone(),
        s_out[2].clone(),
        s_in[3].clone(),
        s_in[4].clone(),
    ];
    let ref_dense = ref_res
        .to_dense::<f64>()
        .unwrap()
        .replaceind(&s_out[0], &s_in[0])
        .unwrap()
        .replaceind(&s_out[3], &s_in[3])
        .unwrap()
        .replaceind(&s_out[4], &s_in[4])
        .unwrap()
        .permute_indices(&expected_out)
        .unwrap();
    let res_dense = res
        .to_dense::<f64>()
        .unwrap()
        .permute_indices(&expected_out)
        .unwrap();
    for (a, b) in res_dense
        .to_vec::<f64>()
        .unwrap()
        .iter()
        .zip(ref_dense.to_vec::<f64>().unwrap().iter())
    {
        assert!((a - b).abs() < 1e-12, "bond>1 mismatch: {a} vs {b}");
    }
}

#[test]
fn pure_relabeling_all_implicit_identity() {
    let n = 4;
    let s_in: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let s_out: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let target_tree = build_chain_state(&s_in, 2, 0x1410_0004);
    let target =
        PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(target_tree).unwrap())
            .unwrap();

    // All nodes implicit identity -> exact identity with no arithmetic.
    let op_patch = build_implicit_chain_operator(&s_out, &s_in, &[], Projector::new());
    assert!(op_patch.has_implicit_identity_nodes());
    let op = PartitionedTreeTN::from_subdomain(op_patch).unwrap();

    let res = op
        .contract(&target, &0, ContractionOptions::default())
        .unwrap();
    assert_eq!(
        res.to_dense::<f64>().unwrap().to_vec::<f64>().unwrap(),
        target.to_dense::<f64>().unwrap().to_vec::<f64>().unwrap()
    );
}

#[test]
fn two_implicit_patches_compose_to_implicit_output() {
    let n = 4;
    let s0: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let s1: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let s2: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();

    // op_a acts on site 0 (s2[0] <- s1[0]); op_b acts on site 2 (s1[2] <- s0[2]).
    let op_a_patch =
        build_implicit_chain_operator(&s2, &s1, &[(0, [2.0, 0.0, 0.0, 3.0])], Projector::new());
    let op_b_patch =
        build_implicit_chain_operator(&s1, &s0, &[(2, [0.0, 1.0, 1.0, 0.0])], Projector::new());
    let op_a = PartitionedTreeTN::from_subdomain(op_a_patch).unwrap();
    let op_b = PartitionedTreeTN::from_subdomain(op_b_patch).unwrap();

    let composed = op_a
        .contract(&op_b, &0, ContractionOptions::default())
        .unwrap();
    let patch = composed.get(&Projector::new()).unwrap();
    assert!(patch.has_implicit_identity_nodes());
    assert!(!patch.is_implicit_identity(&0));
    assert!(patch.is_implicit_identity(&1));
    assert!(!patch.is_implicit_identity(&2));
    assert!(patch.is_implicit_identity(&3));
}

#[test]
fn lanes_parity_and_global_backend_watchdog() {
    let n = 4;
    let s_in: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let s_out: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let target_tree = build_chain_state(&s_in, 2, 0x1410_0005);
    let target = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            target_tree.clone(),
            Projector::from_pairs([(s_in[0].clone(), 0)]).unwrap(),
        )
        .unwrap(),
        SubDomainTreeTN::new(
            target_tree,
            Projector::from_pairs([(s_in[0].clone(), 1)]).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap();

    let op_patch = build_implicit_chain_operator(
        &s_out,
        &s_in,
        &[(2, [1.0, 2.0, -1.0, 0.5])],
        Projector::new(),
    );
    let op = PartitionedTreeTN::from_subdomain(op_patch).unwrap();

    let opts = ContractionOptions::default();
    let serial = op.contract(&target, &0, opts.clone()).unwrap();
    let wanted = vec![Projector::from_pairs([(s_in[0].clone(), 1)]).unwrap()];
    let serial_sel = op
        .contract_selected(&target, &0, opts.clone(), &wanted)
        .unwrap();

    for num_lanes in [1usize, 2, 4] {
        let mut lanes =
            TenferroLanes::new((0..num_lanes).map(|_| CpuEngine::serial()).collect()).unwrap();
        // Watchdog: install a dummy/explicit backend guard if available, or run under CpuBackend.
        let lane_res = op
            .contract_on_lanes(&target, &0, opts.clone(), None, &mut lanes)
            .unwrap();
        let lane_sel = op
            .contract_selected_on_lanes(&target, &0, opts.clone(), &wanted, None, &mut lanes)
            .unwrap();
        assert_eq!(
            lane_res.to_dense::<f64>().unwrap().to_vec::<f64>().unwrap(),
            serial.to_dense::<f64>().unwrap().to_vec::<f64>().unwrap()
        );
        assert_eq!(
            lane_sel
                .get(&wanted[0])
                .unwrap()
                .to_dense::<f64>()
                .unwrap()
                .to_vec::<f64>()
                .unwrap(),
            serial_sel
                .get(&wanted[0])
                .unwrap()
                .to_dense::<f64>()
                .unwrap()
                .to_vec::<f64>()
                .unwrap()
        );
    }

    // 2-thread held with_default_backend watchdog: on_lanes must not touch the global backend.
    let (locked_tx, locked_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let holder = std::thread::spawn(move || {
        with_default_backend(|_| {
            let _ = locked_tx.send(());
            let _ = release_rx.recv();
        });
    });
    locked_rx.recv().unwrap();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let op_c = op.clone();
    let target_c = target.clone();
    let opts_c = opts.clone();
    let worker = std::thread::spawn(move || {
        let mut l = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
        let res = op_c.contract_on_lanes(&target_c, &0, opts_c, None, &mut l);
        let _ = done_tx.send(res);
    });
    let watchdog = done_rx.recv_timeout(std::time::Duration::from_secs(5));
    let _ = release_tx.send(());
    let _ = holder.join();
    let _ = worker.join();
    assert!(watchdog
        .expect("contract_on_lanes deadlocked on global backend")
        .is_ok());
}

#[test]
fn total_operations_preserve_implicit_identity() {
    let n = 4;
    let s_in: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let s_out: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();

    let op1_patch = build_implicit_chain_operator(
        &s_out,
        &s_in,
        &[(0, [1.0, 2.0, 3.0, 4.0])],
        Projector::new(),
    );
    let op2_patch = build_implicit_chain_operator(
        &s_out,
        &s_in,
        &[(0, [0.5, -1.0, 0.0, 2.0])],
        Projector::new(),
    );
    let op1 = PartitionedTreeTN::from_subdomain(op1_patch).unwrap();
    let op2 = PartitionedTreeTN::from_subdomain(op2_patch).unwrap();

    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();

    // add & add_on_lanes
    let sum = op1.add(&op2).unwrap();
    assert!(sum
        .get(&Projector::new())
        .unwrap()
        .has_implicit_identity_nodes());
    let sum_lanes = op1.add_on_lanes(&op2, None, &mut lanes).unwrap();
    assert!(sum_lanes
        .get(&Projector::new())
        .unwrap()
        .has_implicit_identity_nodes());

    // axpby_truncated & axpby_truncated_on_lanes
    let axpby = op1
        .axpby_truncated(
            AnyScalar::new_real(2.0),
            &op2,
            AnyScalar::new_real(-1.0),
            &0,
            TruncationOptions::default(),
        )
        .unwrap();
    assert!(axpby
        .get(&Projector::new())
        .unwrap()
        .has_implicit_identity_nodes());
    let axpby_lanes = op1
        .axpby_truncated_on_lanes(
            AnyScalar::new_real(2.0),
            &op2,
            AnyScalar::new_real(-1.0),
            &0,
            TruncationOptions::default(),
            None,
            &mut lanes,
        )
        .unwrap();
    assert!(axpby_lanes
        .get(&Projector::new())
        .unwrap()
        .has_implicit_identity_nodes());

    // scale & scale_on_lanes
    let scaled = op1.scale(AnyScalar::new_real(3.0)).unwrap();
    assert!(scaled
        .get(&Projector::new())
        .unwrap()
        .has_implicit_identity_nodes());
    let scaled_lanes = op1
        .scale_on_lanes(AnyScalar::new_real(3.0), &mut lanes)
        .unwrap();
    assert!(scaled_lanes
        .get(&Projector::new())
        .unwrap()
        .has_implicit_identity_nodes());

    // conj & conj_on_lanes
    let conj = op1.conj().unwrap();
    assert!(conj
        .get(&Projector::new())
        .unwrap()
        .has_implicit_identity_nodes());
    let conj_lanes = op1.conj_on_lanes(&mut lanes).unwrap();
    assert!(conj_lanes
        .get(&Projector::new())
        .unwrap()
        .has_implicit_identity_nodes());

    // refine_to & refine_to_on_lanes
    let layout = vec![
        Projector::from_pairs([(s_in[0].clone(), 0)]).unwrap(),
        Projector::from_pairs([(s_in[0].clone(), 1)]).unwrap(),
    ];
    let refined = op1.refine_to(&layout).unwrap();
    assert_eq!(refined.len(), 2);
    assert!(refined
        .get(&layout[0])
        .unwrap()
        .has_implicit_identity_nodes());
    let refined_lanes = op1.refine_to_on_lanes(&layout, &mut lanes).unwrap();
    assert_eq!(refined_lanes.len(), 2);
    assert!(refined_lanes
        .get(&layout[0])
        .unwrap()
        .has_implicit_identity_nodes());

    // restrict & restrict_on_lanes
    let sel = vec![layout[0].clone()];
    let restricted = refined.restrict(&sel).unwrap();
    assert_eq!(restricted.len(), 1);
    assert!(restricted
        .get(&layout[0])
        .unwrap()
        .has_implicit_identity_nodes());
    let restricted_lanes = refined.restrict_on_lanes(&sel, &mut lanes).unwrap();
    assert_eq!(restricted_lanes.len(), 1);
    assert!(restricted_lanes
        .get(&layout[0])
        .unwrap()
        .has_implicit_identity_nodes());

    // truncate & truncate_on_session
    let mut trunc_patch = op1.get(&Projector::new()).unwrap().clone();
    trunc_patch
        .truncate(&0, TruncationOptions::default())
        .unwrap();
    assert!(trunc_patch.has_implicit_identity_nodes());
}

#[test]
fn documented_refusals_return_typed_error() {
    let n = 3;
    let s_in: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let s_out: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();

    let imp_patch = build_implicit_chain_operator(
        &s_out,
        &s_in,
        &[(0, [1.0, 0.0, 0.0, 1.0])],
        Projector::new(),
    );
    let full_patch = SubDomainTreeTN::from_treetn(build_full_chain_operator(
        &s_out,
        &s_in,
        &[(0, [1.0, 0.0, 0.0, 1.0])],
    ))
    .unwrap();

    // to_dense on implicit SubDomainTreeTN and PartitionedTreeTN -> ImplicitIdentityUnsupported
    assert!(matches!(
        imp_patch.to_dense::<f64>(),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported { .. })
    ));
    let imp = PartitionedTreeTN::from_subdomain(imp_patch.clone()).unwrap();
    let full = PartitionedTreeTN::from_subdomain(full_patch.clone()).unwrap();
    assert!(matches!(
        imp.to_dense::<f64>(),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported { .. })
    ));

    // add / axpby of implicit + full (both orders) -> ImplicitIdentityUnsupported
    assert!(matches!(
        imp_patch.add(&full_patch),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported { .. })
    ));
    assert!(matches!(
        imp.add(&full),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported { .. })
    ));
    assert!(matches!(
        full.add(&imp),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported { .. })
    ));
    assert!(matches!(
        imp.axpby_truncated(
            AnyScalar::new_real(1.0),
            &full,
            AnyScalar::new_real(1.0),
            &0,
            TruncationOptions::default(),
        ),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported { .. })
    ));
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial()]).unwrap();
    assert!(matches!(
        imp.add_on_lanes(&full, None, &mut lanes),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported { .. })
    ));
    assert!(matches!(
        imp.axpby_truncated_on_lanes(
            AnyScalar::new_real(1.0),
            &full,
            AnyScalar::new_real(1.0),
            &0,
            TruncationOptions::default(),
            None,
            &mut lanes,
        ),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported { .. })
    ));

    // Additional refusals: to_treetn, norm, norm_squared, inner, patch_norms, patch_distances, evaluate_batched*
    assert!(matches!(
        imp_patch.norm(),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported { .. })
    ));
    assert!(matches!(
        imp_patch.norm_squared(),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported { .. })
    ));
    assert!(matches!(
        imp_patch.inner(&imp_patch),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported { .. })
    ));
    assert!(matches!(
        imp.patch_norms(),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported { .. })
    ));
    assert!(matches!(
        imp.patch_distances(&imp),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported { .. })
    ));
    assert!(matches!(
        imp.to_treetn(),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported { .. })
    ));
    assert!(matches!(
        imp.norm(),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported { .. })
    ));
    assert!(matches!(
        imp.norm_squared(),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported { .. })
    ));
    assert!(matches!(
        imp.inner(&imp),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported { .. })
    ));
    assert!(matches!(
        imp.norm_on_lanes(&mut lanes),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported { .. })
    ));
    assert!(matches!(
        imp.patch_norms_on_lanes(&mut lanes),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported { .. })
    ));
    assert!(matches!(
        imp.patch_distances_on_lanes(&imp, &mut lanes),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported { .. })
    ));
    for keys in [KeySet::Identical, KeySet::Union] {
        assert!(matches!(
            patch_distances_borrowed(imp.iter(), imp.iter(), keys),
            Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                operation: "patch_distances_borrowed",
                ..
            })
        ));
        assert!(matches!(
            patch_distances_borrowed_on_lanes(imp.iter(), imp.iter(), keys, &mut lanes),
            Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                operation: "patch_distances_borrowed_on_lanes",
                ..
            })
        ));
    }
    let pts = [0usize, 0];
    let shape = [2usize, 1];
    let arr = tensor4all_core::ColMajorArrayRef::new(&pts, &shape).unwrap();
    assert!(matches!(
        imp.evaluate_batched(&[s_out[0].clone(), s_in[0].clone()], arr),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported { .. })
    ));
    assert!(matches!(
        imp.evaluate_batched_on_lanes(&[s_out[0].clone(), s_in[0].clone()], arr, &mut lanes),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported { .. })
    ));
}

#[test]
fn non_unit_placeholder_is_rejected_and_all_implicit_scale_preserves_factor() {
    let s_in: Vec<_> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let s_out: Vec<_> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let b01 = DynIndex::new_dyn(1);
    let b12 = DynIndex::new_dyn(1);
    let bad_tree = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![b01.clone()], vec![5.0_f64]).unwrap(),
            IdxTensor::from_dense(vec![b01, b12.clone()], vec![1.0_f64]).unwrap(),
            IdxTensor::from_dense(vec![b12], vec![1.0_f64]).unwrap(),
        ],
        vec![0, 1, 2],
    )
    .unwrap();
    let err = SubDomainTreeTN::with_implicit_identity_nodes(bad_tree, Projector::new(), [0, 1, 2])
        .unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::InvalidOptions { .. }));

    // Scaling an all-implicit patch by 3.0 must scale the target by 3.0 on contraction.
    let target_tree = build_chain_state(&s_in, 2, 0x1410_0009);
    let target =
        PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(target_tree).unwrap())
            .unwrap();
    let all_imp = PartitionedTreeTN::from_subdomain(build_implicit_chain_operator(
        &s_out,
        &s_in,
        &[],
        Projector::new(),
    ))
    .unwrap();
    let scaled_imp = all_imp.scale(AnyScalar::new_real(3.0)).unwrap();
    let res = scaled_imp
        .contract(&target, &0, ContractionOptions::default())
        .unwrap();
    let expected: Vec<f64> = target
        .to_dense::<f64>()
        .unwrap()
        .to_vec::<f64>()
        .unwrap()
        .into_iter()
        .map(|v| v * 3.0)
        .collect();
    for (a, b) in res
        .to_dense::<f64>()
        .unwrap()
        .to_vec::<f64>()
        .unwrap()
        .iter()
        .zip(expected.iter())
    {
        assert!(
            (a - b).abs() < 1e-12,
            "all-implicit scale mismatch: {a} vs {b}"
        );
    }
}

#[test]
fn real_relabeling_moves_projector_and_preserves_values() {
    let n = 4;
    let s_in: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let s_out: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let target_tree = build_chain_state(&s_in, 2, 0x1410_0010);
    let target = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            target_tree.clone(),
            Projector::from_pairs([(s_in[0].clone(), 0)]).unwrap(),
        )
        .unwrap(),
        SubDomainTreeTN::new(
            target_tree,
            Projector::from_pairs([(s_in[0].clone(), 1)]).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap();

    // Relabeling operator on site 0: identity matrix projected to (s_out[0]=k, s_in[0]=k);
    // sites 1, 2, 3 are implicit identity.
    let eye = [1.0, 0.0, 0.0, 1.0];
    let op = PartitionedTreeTN::from_subdomains(vec![
        build_implicit_chain_operator(
            &s_out,
            &s_in,
            &[(0, eye)],
            Projector::from_pairs([(s_out[0].clone(), 0), (s_in[0].clone(), 0)]).unwrap(),
        ),
        build_implicit_chain_operator(
            &s_out,
            &s_in,
            &[(0, eye)],
            Projector::from_pairs([(s_out[0].clone(), 1), (s_in[0].clone(), 1)]).unwrap(),
        ),
    ])
    .unwrap();

    let res = op
        .contract(&target, &0, ContractionOptions::default())
        .unwrap();
    assert_eq!(res.len(), 2);
    assert!(res.contains(&Projector::from_pairs([(s_out[0].clone(), 0)]).unwrap()));
    assert!(res.contains(&Projector::from_pairs([(s_out[0].clone(), 1)]).unwrap()));
    let expected_out = [
        s_out[0].clone(),
        s_in[1].clone(),
        s_in[2].clone(),
        s_in[3].clone(),
    ];
    let res_vals = res
        .to_dense::<f64>()
        .unwrap()
        .permute_indices(&expected_out)
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    let ref_vals = target
        .to_dense::<f64>()
        .unwrap()
        .replaceind(&s_in[0], &s_out[0])
        .unwrap()
        .permute_indices(&expected_out)
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    assert_eq!(res_vals, ref_vals);
}

#[test]
fn add_and_axpby_on_disconnected_explicit_supports_and_lanes_watchdog() {
    let n = 5;
    let s_in: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let s_out: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let target_tree = build_chain_state(&s_in, 2, 0x1410_0011);
    let target =
        PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(target_tree).unwrap())
            .unwrap();

    // Disconnected supports: op1 on site 0, op2 on site 3 (bridge nodes 1, 2; node 4 stays implicit).
    let op1 = PartitionedTreeTN::from_subdomain(build_implicit_chain_operator(
        &s_out,
        &s_in,
        &[(0, [1.0, 2.0, -1.0, 0.5])],
        Projector::new(),
    ))
    .unwrap();
    let op2 = PartitionedTreeTN::from_subdomain(build_implicit_chain_operator(
        &s_out,
        &s_in,
        &[(3, [0.5, -0.25, 1.5, 2.0])],
        Projector::new(),
    ))
    .unwrap();

    let sum = op1.add(&op2).unwrap();
    let sum_patch = sum.get(&Projector::new()).unwrap();
    assert!(sum_patch.has_implicit_identity_nodes());
    assert!(sum_patch.is_implicit_identity(&4));

    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let sum_lanes = op1.add_on_lanes(&op2, None, &mut lanes).unwrap();
    assert!(sum_lanes
        .get(&Projector::new())
        .unwrap()
        .is_implicit_identity(&4));

    // Verify (op1 + op2) * target == op1 * target + op2 * target.
    let opts = ContractionOptions::default();
    let lhs = sum.contract(&target, &0, opts.clone()).unwrap();
    let r1 = op1.contract(&target, &0, opts.clone()).unwrap();
    let r2 = op2.contract(&target, &0, opts.clone()).unwrap();
    let expected_out = [
        s_out[0].clone(),
        s_in[1].clone(),
        s_in[2].clone(),
        s_out[3].clone(),
        s_in[4].clone(),
    ];
    let lhs_v = lhs
        .to_dense::<f64>()
        .unwrap()
        .permute_indices(&expected_out)
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    let r1_v = r1
        .to_dense::<f64>()
        .unwrap()
        .replaceind(&s_in[3], &s_out[3])
        .unwrap()
        .permute_indices(&expected_out)
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    let r2_v = r2
        .to_dense::<f64>()
        .unwrap()
        .replaceind(&s_in[0], &s_out[0])
        .unwrap()
        .permute_indices(&expected_out)
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    for i in 0..lhs_v.len() {
        assert!(
            (lhs_v[i] - (r1_v[i] + r2_v[i])).abs() < 1e-12,
            "disconnected add mismatch at {i}: {} vs {}",
            lhs_v[i],
            r1_v[i] + r2_v[i]
        );
    }

    // 2-thread 5s recv_timeout watchdog under held with_default_backend.
    let (locked_tx, locked_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let holder = std::thread::spawn(move || {
        with_default_backend(|_| {
            let _ = locked_tx.send(());
            let _ = release_rx.recv();
        });
    });
    locked_rx.recv().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let op1_c = op1.clone();
    let op2_c = op2.clone();
    let target_c = target.clone();
    let worker = std::thread::spawn(move || {
        let mut l = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
        let res = (|| -> Result<()> {
            let _ = op1_c.contract_on_lanes(&target_c, &0, opts.clone(), None, &mut l)?;
            let _ = op1_c.add_on_lanes(&op2_c, None, &mut l)?;
            let _ = op1_c.add_truncated_on_lanes(
                &op2_c,
                &0,
                TruncationOptions::default(),
                None,
                &mut l,
            )?;
            let _ = op1_c.axpby_truncated_on_lanes(
                AnyScalar::new_real(2.0),
                &op2_c,
                AnyScalar::new_real(-1.0),
                &0,
                TruncationOptions::default(),
                None,
                &mut l,
            )?;
            let _ = op1_c.scale_on_lanes(AnyScalar::new_real(2.0), &mut l)?;
            let _ = op1_c.conj_on_lanes(&mut l)?;
            Ok(())
        })();
        let _ = tx.send(res);
    });
    let watchdog = rx.recv_timeout(std::time::Duration::from_secs(5));
    let _ = release_tx.send(());
    let _ = holder.join();
    let _ = worker.join();
    assert!(watchdog
        .expect("lane operations deadlocked on global backend")
        .is_ok());
}

#[test]
fn multi_contribution_contract_and_truncate_bond_dim_gt_1() {
    let n = 4;
    let s0: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let s1: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let s2: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();

    // Two patches on s1[0] = 0 and s1[0] = 1 with DIFFERENT explicit supports ({0,1} vs {0,2})
    // so contracting s1[0] produces 2 contributions with differing supports to the same output!
    let s_mid = [s1[0].clone(), s0[1].clone(), s0[2].clone(), s0[3].clone()];
    let op_a = PartitionedTreeTN::from_subdomains(vec![
        build_implicit_chain_operator(
            &s2,
            &s_mid,
            &[(0, [1.0, 2.0, 3.0, 4.0]), (1, [2.0, 0.0, 0.0, 0.5])],
            Projector::from_pairs([(s1[0].clone(), 0)]).unwrap(),
        ),
        build_implicit_chain_operator(
            &s2,
            &s_mid,
            &[(0, [0.5, -1.0, 2.0, 1.5]), (2, [0.0, 1.0, 1.0, 0.0])],
            Projector::from_pairs([(s1[0].clone(), 1)]).unwrap(),
        ),
    ])
    .unwrap();
    let op_b = PartitionedTreeTN::from_subdomains(vec![
        build_implicit_chain_operator(
            &s1,
            &s0,
            &[(0, [2.0, 0.0, 0.0, 1.0])],
            Projector::from_pairs([(s1[0].clone(), 0)]).unwrap(),
        ),
        build_implicit_chain_operator(
            &s1,
            &s0,
            &[(0, [1.0, 1.0, 0.0, 2.0])],
            Projector::from_pairs([(s1[0].clone(), 1)]).unwrap(),
        ),
    ])
    .unwrap();

    let opts = ContractionOptions::default();
    let serial = op_a.contract(&op_b, &0, opts.clone()).unwrap();
    assert!(serial
        .get(&Projector::new())
        .unwrap()
        .has_implicit_identity_nodes());
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let on_lanes = op_a
        .contract_on_lanes(&op_b, &0, opts.clone(), None, &mut lanes)
        .unwrap();
    assert!(on_lanes
        .get(&Projector::new())
        .unwrap()
        .has_implicit_identity_nodes());

    // Numerical parity of (serial * target) and (on_lanes * target) against sequential application.
    let target = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::from_treetn(build_chain_state(&s0, 2, 0x1410_0025)).unwrap(),
    )
    .unwrap();
    let ser_t = serial.contract(&target, &0, opts.clone()).unwrap();
    let lane_t = on_lanes
        .contract_on_lanes(&target, &0, opts.clone(), None, &mut lanes)
        .unwrap();
    let full_op_a = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            build_full_chain_operator(
                &s2,
                &s_mid,
                &[(0, [1.0, 2.0, 3.0, 4.0]), (1, [2.0, 0.0, 0.0, 0.5])],
            ),
            Projector::from_pairs([(s1[0].clone(), 0)]).unwrap(),
        )
        .unwrap(),
        SubDomainTreeTN::new(
            build_full_chain_operator(
                &s2,
                &s_mid,
                &[(0, [0.5, -1.0, 2.0, 1.5]), (2, [0.0, 1.0, 1.0, 0.0])],
            ),
            Projector::from_pairs([(s1[0].clone(), 1)]).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap();
    let ref_t = full_op_a
        .contract(&op_b.contract(&target, &0, opts.clone()).unwrap(), &0, opts)
        .unwrap();
    let out_order = [s2[0].clone(), s2[1].clone(), s2[2].clone(), s0[3].clone()];
    let ser_v = ser_t
        .to_dense::<f64>()
        .unwrap()
        .permute_indices(&out_order)
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    let lane_v = lane_t
        .to_dense::<f64>()
        .unwrap()
        .permute_indices(&out_order)
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    let ref_v = ref_t
        .to_dense::<f64>()
        .unwrap()
        .replaceind(&s2[3], &s0[3])
        .unwrap()
        .permute_indices(&out_order)
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    for i in 0..ref_v.len() {
        assert!((ser_v[i] - ref_v[i]).abs() < 1e-12);
        assert!((lane_v[i] - ref_v[i]).abs() < 1e-12);
    }

    // Self-contraction on a 2-site bond_dim > 1 implicit operator + truncate with implicit center = 0.
    let b01 = DynIndex::new_dyn(1);
    let b12 = DynIndex::new_dyn(2);
    let b23 = DynIndex::new_dyn(1);
    let mut rng = Lcg(0x1410_0020);
    let t1 = IdxTensor::from_dense(
        vec![b01.clone(), s1[1].clone(), s0[1].clone(), b12.clone()],
        (0..8).map(|_| rng.next_value()).collect(),
    )
    .unwrap();
    let t2 = IdxTensor::from_dense(
        vec![b12.clone(), s1[2].clone(), s0[2].clone(), b23.clone()],
        (0..8).map(|_| rng.next_value()).collect(),
    )
    .unwrap();
    let tree = TreeTN::from_tensors(
        vec![
            implicit_one_f64(vec![b01]),
            t1,
            t2,
            implicit_one_f64(vec![b23]),
        ],
        vec![0, 1, 2, 3],
    )
    .unwrap();
    let mut patch = SubDomainTreeTN::with_implicit_identity_nodes(
        tree,
        Projector::from_pairs([(s0[1].clone(), 0)]).unwrap(),
        [0, 3],
    )
    .unwrap();
    assert_eq!(patch.max_bond_dim(), 2);

    // Self-contraction of a bond_dim > 1 implicit-identity patch (same bond IDs on both sides).
    let self_op = PartitionedTreeTN::from_subdomain(patch.clone()).unwrap();
    let self_sq = self_op
        .contract(&self_op, &0, ContractionOptions::default())
        .unwrap();
    assert!(self_sq
        .get(&Projector::new())
        .unwrap()
        .has_implicit_identity_nodes());

    // Truncate with implicit center = 0 and max_bond_dim = 1; must preserve implicit nodes and masking.
    patch
        .truncate(&0, TruncationOptions::default().with_max_bond_dim(1))
        .unwrap();
    assert_eq!(patch.max_bond_dim(), 1);
    assert!(patch.is_implicit_identity(&0));
    assert!(patch.is_implicit_identity(&3));
    patch.validate_invariants().unwrap();

    // Verify post-SVD re-masking: the unprojected slice s0[1] == 1 on node 1 must be exact 0.0.
    let n1 = patch.data().node_index(&1).unwrap();
    let t1_masked = patch
        .data()
        .tensor(n1)
        .unwrap()
        .select_indices(&[s0[1].clone()], &[1])
        .unwrap();
    for v in t1_masked.to_vec::<f64>().unwrap() {
        assert_eq!(v, 0.0, "post-SVD unprojected slice must be exact 0.0");
    }
}

#[test]
fn heterogeneous_support_two_patch_contract_and_cross_edge_bond_aliasing() {
    let n = 3;
    let s_in: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let s_out: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();

    // Heterogeneous-support 2-patch left:
    // p0: {s_out[0]=0}, explicit {0}, implicit {1, 2}
    // p1: {s_out[0]=1, s_out[1]=0}, explicit {0, 1}, implicit {2}
    let p0 = build_implicit_chain_operator(
        &s_out,
        &s_in,
        &[(0, [1.0, 0.0, 0.0, 2.0])],
        Projector::from_pairs([(s_out[0].clone(), 0)]).unwrap(),
    );
    let p1 = build_implicit_chain_operator(
        &s_out,
        &s_in,
        &[(0, [1.0, 0.0, 0.0, 2.0]), (1, [3.0, 0.0, 0.0, 4.0])],
        Projector::from_pairs([(s_out[0].clone(), 1), (s_out[1].clone(), 0)]).unwrap(),
    );
    let left = PartitionedTreeTN::from_subdomains(vec![p0, p1]).unwrap();
    let right = PartitionedTreeTN::from_subdomain(build_implicit_chain_operator(
        &s_in,
        &s_in,
        &[],
        Projector::new(),
    ))
    .unwrap();

    // Must not panic or strip s_out[1]=0 regardless of HashMap iteration order (serial & lanes).
    let contracted = left
        .contract(&right, &0, ContractionOptions::default())
        .unwrap();
    assert_eq!(contracted.len(), 2);
    assert!(contracted
        .contains(&Projector::from_pairs([(s_out[0].clone(), 1), (s_out[1].clone(), 0)]).unwrap()));
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let contracted_lanes = left
        .contract_on_lanes(
            &right,
            &0,
            ContractionOptions::default(),
            Some(&[s_out[0].clone()]),
            &mut lanes,
        )
        .unwrap();
    assert_eq!(contracted_lanes.len(), 2);

    // Union-exhausted add_on_lanes closure: p_sum covers all 3 nodes on one patch while another
    // stays implicit; adding another implicit partition must succeed on both serial and lanes.
    let p_a = PartitionedTreeTN::from_subdomain(build_implicit_chain_operator(
        &s_out,
        &s_in,
        &[(0, [1.0, 0.0, 0.0, 1.0]), (1, [2.0, 0.0, 0.0, 2.0])],
        Projector::new(),
    ))
    .unwrap();
    let p_b = PartitionedTreeTN::from_subdomain(build_implicit_chain_operator(
        &s_out,
        &s_in,
        &[(2, [3.0, 0.0, 0.0, 3.0])],
        Projector::new(),
    ))
    .unwrap();
    let p_union = p_a.add(&p_b).unwrap();
    let p_union_lanes = p_a.add_on_lanes(&p_b, None, &mut lanes).unwrap();
    assert_eq!(p_union.len(), 1);
    assert_eq!(p_union_lanes.len(), 1);

    // Cross-edge bond-ID aliasing: left explicit on {0, 1} with bond b_shared on (0, 1),
    // right explicit on {1, 2} with the SAME DynIndex b_shared on (1, 2)!
    let s0: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let s1: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let s2: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let b_shared = DynIndex::new_dyn(2);
    let b12_l = DynIndex::new_dyn(1);
    let b01_r = DynIndex::new_dyn(1);
    let mut rng = Lcg(0x1410_0030);
    let l_tree = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(
                vec![s2[0].clone(), s1[0].clone(), b_shared.clone()],
                (0..8).map(|_| rng.next_value()).collect(),
            )
            .unwrap(),
            IdxTensor::from_dense(
                vec![
                    b_shared.clone(),
                    s2[1].clone(),
                    s1[1].clone(),
                    b12_l.clone(),
                ],
                (0..8).map(|_| rng.next_value()).collect(),
            )
            .unwrap(),
            implicit_one_f64(vec![b12_l]),
        ],
        vec![0, 1, 2],
    )
    .unwrap();
    let r_tree = TreeTN::from_tensors(
        vec![
            implicit_one_f64(vec![b01_r.clone()]),
            IdxTensor::from_dense(
                vec![b01_r, s1[1].clone(), s0[1].clone(), b_shared.clone()],
                (0..8).map(|_| rng.next_value()).collect(),
            )
            .unwrap(),
            IdxTensor::from_dense(
                vec![b_shared, s1[2].clone(), s0[2].clone()],
                (0..8).map(|_| rng.next_value()).collect(),
            )
            .unwrap(),
        ],
        vec![0, 1, 2],
    )
    .unwrap();
    let op_l = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::with_implicit_identity_nodes(l_tree, Projector::new(), [2]).unwrap(),
    )
    .unwrap();
    let op_r = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::with_implicit_identity_nodes(r_tree, Projector::new(), [0]).unwrap(),
    )
    .unwrap();
    let prod = op_l
        .contract(
            &op_r,
            &0,
            ContractionOptions::default().with_max_bond_dim(1),
        )
        .unwrap();
    assert_eq!(prod.get(&Projector::new()).unwrap().max_bond_dim(), 1);

    // Exact contraction numerical parity with cross-edge bond aliasing against sequential apply.
    let opts = ContractionOptions::default();
    let prod_exact = op_l.contract(&op_r, &0, opts.clone()).unwrap();
    let target = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::from_treetn(build_chain_state(
            &[s1[0].clone(), s0[1].clone(), s0[2].clone()],
            2,
            0x1410_0031,
        ))
        .unwrap(),
    )
    .unwrap();
    let got = prod_exact
        .contract(&target, &0, opts.clone())
        .unwrap()
        .to_dense::<f64>()
        .unwrap();
    let expected = op_l
        .contract(&op_r.contract(&target, &0, opts.clone()).unwrap(), &0, opts)
        .unwrap()
        .to_dense::<f64>()
        .unwrap()
        .permute_indices(&got.external_indices())
        .unwrap();
    for (a, b) in got
        .to_vec::<f64>()
        .unwrap()
        .iter()
        .zip(expected.to_vec::<f64>().unwrap().iter())
    {
        assert!(
            (a - b).abs() < 1e-12,
            "cross-edge aliasing mismatch: {a} vs {b}"
        );
    }
}

#[test]
fn full_patch_pairs_remain_bit_identical() {
    let n = 3;
    let s_in: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let s_out: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let target = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::from_treetn(build_chain_state(&s_in, 2, 0x1410_0012)).unwrap(),
    )
    .unwrap();

    // Build full operator with max_bond_dim == 2 so BOTH full operands have D > 1.
    let b01 = DynIndex::new_dyn(2);
    let b12 = DynIndex::new_dyn(2);
    let mut rng = Lcg(0x1410_0013);
    let op_tree = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(
                vec![s_out[0].clone(), s_in[0].clone(), b01.clone()],
                (0..8).map(|_| rng.next_value()).collect(),
            )
            .unwrap(),
            IdxTensor::from_dense(
                vec![b01, s_out[1].clone(), s_in[1].clone(), b12.clone()],
                (0..16).map(|_| rng.next_value()).collect(),
            )
            .unwrap(),
            IdxTensor::from_dense(
                vec![b12, s_out[2].clone(), s_in[2].clone()],
                (0..8).map(|_| rng.next_value()).collect(),
            )
            .unwrap(),
        ],
        vec![0, 1, 2],
    )
    .unwrap();
    let op_patch = SubDomainTreeTN::from_treetn(op_tree).unwrap();
    assert_eq!(op_patch.max_bond_dim(), 2);
    let op = PartitionedTreeTN::from_subdomain(op_patch).unwrap();

    let opts = ContractionOptions::default();
    let serial = op.contract(&target, &0, opts.clone()).unwrap();
    let direct = tensor4all_treetn::contraction::contract(
        op.get(&Projector::new()).unwrap().data(),
        target.get(&Projector::new()).unwrap().data(),
        &0,
        opts.clone(),
    )
    .unwrap();
    let s_bits: Vec<u64> = serial
        .to_dense::<f64>()
        .unwrap()
        .to_vec::<f64>()
        .unwrap()
        .into_iter()
        .map(f64::to_bits)
        .collect();
    let d_bits: Vec<u64> = direct
        .to_dense()
        .unwrap()
        .to_vec::<f64>()
        .unwrap()
        .into_iter()
        .map(f64::to_bits)
        .collect();
    assert_eq!(s_bits, d_bits);

    let mut lanes1 = TenferroLanes::new(vec![CpuEngine::serial()]).unwrap();
    let mut lanes2 = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let l1_bits: Vec<u64> = op
        .contract_on_lanes(&target, &0, opts.clone(), None, &mut lanes1)
        .unwrap()
        .to_dense::<f64>()
        .unwrap()
        .to_vec::<f64>()
        .unwrap()
        .into_iter()
        .map(f64::to_bits)
        .collect();
    let l2_bits: Vec<u64> = op
        .contract_on_lanes(&target, &0, opts, None, &mut lanes2)
        .unwrap()
        .to_dense::<f64>()
        .unwrap()
        .to_vec::<f64>()
        .unwrap()
        .into_iter()
        .map(f64::to_bits)
        .collect();
    assert_eq!(l1_bits, l2_bits);
}

#[test]
fn admits_on_session_contracts_diagonal_target_on_lanes() {
    let s_a = DynIndex::new_dyn(2);
    let s_b = DynIndex::new_dyn(2);
    let diag_target = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::from_treetn(
            TreeTN::from_tensors(
                vec![
                    IdxTensor::from_diag(vec![s_a.clone(), s_b.clone()], vec![2.0_f64, 3.0])
                        .unwrap(),
                ],
                vec![0usize],
            )
            .unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    let dense_target = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::from_treetn(
            TreeTN::from_tensors(
                vec![IdxTensor::from_dense(vec![s_a, s_b], vec![2.0_f64, 0.0, 0.0, 3.0]).unwrap()],
                vec![0usize],
            )
            .unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    let imp_op = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::with_implicit_identity_nodes(
            TreeTN::from_tensors(
                vec![IdxTensor::from_dense(vec![], vec![1.0_f64]).unwrap()],
                vec![0usize],
            )
            .unwrap(),
            Projector::new(),
            [0usize],
        )
        .unwrap(),
    )
    .unwrap();
    let options = ContractionOptions::default();
    let expected = imp_op
        .contract(&dense_target, &0, options.clone())
        .unwrap()
        .to_dense::<f64>()
        .unwrap();
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial()]).unwrap();
    let actual = imp_op
        .contract_on_lanes(&diag_target, &0, options, None, &mut lanes)
        .unwrap()
        .to_dense::<f64>()
        .unwrap();
    assert_eq!(actual.sub(&expected).unwrap().maxabs().unwrap(), 0.0);
}

#[test]
fn admission_refuses_ad_and_diag_on_add_axpby_scale_conj() {
    let s_in = DynIndex::new_dyn(2);
    let s_out = DynIndex::new_dyn(2);
    let bond = DynIndex::new_dyn(1);

    // Build an implicit-identity patch whose explicit node 0 has requires_grad = true.
    let grad_t0 = IdxTensor::from_dense(
        vec![s_out.clone(), s_in.clone(), bond.clone()],
        vec![1.0_f64, 0.0, 0.0, 2.0],
    )
    .unwrap()
    .enable_grad()
    .unwrap();
    let imp_grad = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::with_implicit_identity_nodes(
            TreeTN::from_tensors(
                vec![grad_t0, implicit_one_f64(vec![bond.clone()])],
                vec![0, 1],
            )
            .unwrap(),
            Projector::new(),
            [1],
        )
        .unwrap(),
    )
    .unwrap();

    // Build an implicit-identity patch whose explicit node 0 is diagonal (StorageKind::Diag) and node 1 is implicit.
    let b_diag = DynIndex::new_dyn(1);
    let diag_t0 = IdxTensor::from_diag(
        vec![DynIndex::new_dyn(1), DynIndex::new_dyn(1), b_diag.clone()],
        vec![2.0_f64],
    )
    .unwrap();
    assert_ne!(
        diag_t0.storage_kind(),
        tensor4all_tensorbackend::StorageKind::Dense
    );
    let imp_diag = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::with_implicit_identity_nodes(
            TreeTN::from_tensors(vec![diag_t0, implicit_one_f64(vec![b_diag])], vec![0, 1])
                .unwrap(),
            Projector::new(),
            [1],
        )
        .unwrap(),
    )
    .unwrap();

    // Build an implicit-identity patch whose explicit node 0 is digest-less (strided transposed view).
    let b_strided = DynIndex::new_dyn(1);
    let digestless_t0 = IdxTensor::from_dense(
        vec![s_in.clone(), s_out.clone(), b_strided.clone()],
        vec![1.0_f64, 2.0, 3.0, 4.0],
    )
    .unwrap()
    .permute_indices(&[s_out.clone(), s_in.clone(), b_strided.clone()])
    .unwrap();
    assert_eq!(digestless_t0.content_digest(), None);
    let imp_digestless = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::with_implicit_identity_nodes(
            TreeTN::from_tensors(
                vec![digestless_t0, implicit_one_f64(vec![b_strided])],
                vec![0, 1],
            )
            .unwrap(),
            Projector::new(),
            [1],
        )
        .unwrap(),
    )
    .unwrap();

    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial()]).unwrap();

    // All three non-admitted explicit operands (AD, diagonal, digest-less) must be refused
    // with ImplicitIdentityUnsupported and the exact operation label across all operations.
    for bad in [&imp_grad, &imp_diag, &imp_digestless] {
        assert!(matches!(
            bad.add(bad),
            Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                operation: "add",
                ..
            })
        ));
        assert!(matches!(
            bad.add_on_lanes(bad, None, &mut lanes),
            Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                operation: "add_on_lanes",
                ..
            })
        ));
        let tvs_err = tensor4all_core::TensorVectorSpace::axpby(
            bad,
            AnyScalar::new_real(2.0),
            bad,
            AnyScalar::new_real(-1.0),
        )
        .unwrap_err();
        assert!(
            tvs_err
                .to_string()
                .contains("axpby does not support implicit-identity patches"),
            "expected ImplicitIdentityUnsupported(axpby), got {tvs_err:?}"
        );
        assert!(matches!(
            bad.axpby_truncated(
                AnyScalar::new_real(2.0),
                bad,
                AnyScalar::new_real(-1.0),
                &0,
                TruncationOptions::default(),
            ),
            Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                operation: "axpby_truncated",
                ..
            })
        ));
        assert!(matches!(
            bad.axpby_truncated_on_lanes(
                AnyScalar::new_real(2.0),
                bad,
                AnyScalar::new_real(-1.0),
                &0,
                TruncationOptions::default(),
                None,
                &mut lanes,
            ),
            Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                operation: "axpby_truncated_on_lanes",
                ..
            })
        ));
        assert!(matches!(
            bad.scale(AnyScalar::new_real(3.0)),
            Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                operation: "scale",
                ..
            })
        ));
        assert!(matches!(
            bad.scale_on_lanes(AnyScalar::new_real(3.0), &mut lanes),
            Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                operation: "scale_on_lanes",
                ..
            })
        ));
        assert!(matches!(
            bad.conj(),
            Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                operation: "conj",
                ..
            })
        ));
        assert!(matches!(
            bad.conj_on_lanes(&mut lanes),
            Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                operation: "conj_on_lanes",
                ..
            })
        ));
        let mut bad_patch = bad.get(&Projector::new()).unwrap().clone();
        assert!(matches!(
            bad_patch.truncate(&0, TruncationOptions::default()),
            Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                operation: "truncate",
                ..
            })
        ));
        let mut engine = CpuEngine::serial();
        let mut sess = tensor4all_tensorbackend::explicit::Session::new(&mut engine);
        assert!(matches!(
            bad_patch.truncate_on_session(&0, TruncationOptions::default(), &mut sess),
            Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                operation: "truncate_on_session",
                ..
            })
        ));
        assert!(matches!(
            bad.conj_on_session(&mut sess),
            Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                operation: "conj_on_session",
                ..
            })
        ));
    }

    // Valid dense implicit-identity patch preserves content_digest().is_some() after all total ops.
    let b_ok = DynIndex::new_dyn(1);
    let ok_patch = SubDomainTreeTN::with_implicit_identity_nodes(
        TreeTN::from_tensors(
            vec![
                IdxTensor::from_dense(
                    vec![s_out.clone(), s_in.clone(), b_ok.clone()],
                    vec![1.0_f64, 2.0, 3.0, 4.0],
                )
                .unwrap(),
                implicit_one_f64(vec![b_ok]),
            ],
            vec![0, 1],
        )
        .unwrap(),
        Projector::new(),
        [1],
    )
    .unwrap();
    let ok_part = PartitionedTreeTN::from_subdomain(ok_patch.clone()).unwrap();
    assert!(ok_part
        .add(&ok_part)
        .unwrap()
        .get(&Projector::new())
        .unwrap()
        .content_digest()
        .is_some());
    assert!(ok_part
        .axpby_truncated(
            AnyScalar::new_real(2.0),
            &ok_part,
            AnyScalar::new_real(-1.0),
            &0,
            TruncationOptions::default(),
        )
        .unwrap()
        .get(&Projector::new())
        .unwrap()
        .content_digest()
        .is_some());
    assert!(ok_part
        .scale(AnyScalar::new_real(3.0))
        .unwrap()
        .get(&Projector::new())
        .unwrap()
        .content_digest()
        .is_some());
    assert!(ok_part
        .conj()
        .unwrap()
        .get(&Projector::new())
        .unwrap()
        .content_digest()
        .is_some());
    let mut trunc_ok = ok_patch;
    trunc_ok.truncate(&0, TruncationOptions::default()).unwrap();
    assert!(trunc_ok.content_digest().is_some());
}

#[test]
fn axpby_non_identity_scales_parity_and_mixed_operation_label() {
    let n = 4;
    let s_in: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let s_out: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let target = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::from_treetn(build_chain_state(&s_in, 2, 0x1410_0040)).unwrap(),
    )
    .unwrap();

    let op1 = PartitionedTreeTN::from_subdomain(build_implicit_chain_operator(
        &s_out,
        &s_in,
        &[(0, [1.0, 2.0, -1.0, 0.5])],
        Projector::new(),
    ))
    .unwrap();
    let op2 = PartitionedTreeTN::from_subdomain(build_implicit_chain_operator(
        &s_out,
        &s_in,
        &[(2, [0.5, -1.5, 2.0, 1.0])],
        Projector::new(),
    ))
    .unwrap();
    let full = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::from_treetn(build_full_chain_operator(
            &s_out,
            &s_in,
            &[(0, [1.0, 0.0, 0.0, 1.0])],
        ))
        .unwrap(),
    )
    .unwrap();

    // Non-identity scales a = 2.5, b = -1.5: numerical parity vs dense reference.
    let a = AnyScalar::new_real(2.5);
    let b = AnyScalar::new_real(-1.5);
    let comb = op1
        .axpby_truncated(a.clone(), &op2, b.clone(), &0, TruncationOptions::default())
        .unwrap();
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let comb_lanes = op1
        .axpby_truncated_on_lanes(
            a.clone(),
            &op2,
            b.clone(),
            &0,
            TruncationOptions::default(),
            None,
            &mut lanes,
        )
        .unwrap();

    let opts = ContractionOptions::default();
    let out_order = [
        s_out[0].clone(),
        s_in[1].clone(),
        s_out[2].clone(),
        s_in[3].clone(),
    ];
    let got = comb
        .contract(&target, &0, opts.clone())
        .unwrap()
        .to_dense::<f64>()
        .unwrap()
        .permute_indices(&out_order)
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    let got_lanes = comb_lanes
        .contract_on_lanes(&target, &0, opts.clone(), None, &mut lanes)
        .unwrap()
        .to_dense::<f64>()
        .unwrap()
        .permute_indices(&out_order)
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    let r1 = op1
        .contract(&target, &0, opts.clone())
        .unwrap()
        .to_dense::<f64>()
        .unwrap()
        .replaceind(&s_in[2], &s_out[2])
        .unwrap()
        .permute_indices(&out_order)
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    let r2 = op2
        .contract(&target, &0, opts)
        .unwrap()
        .to_dense::<f64>()
        .unwrap()
        .replaceind(&s_in[0], &s_out[0])
        .unwrap()
        .permute_indices(&out_order)
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    for i in 0..got.len() {
        let expected = 2.5 * r1[i] - 1.5 * r2[i];
        assert!((got[i] - expected).abs() < 1e-12);
        assert!((got_lanes[i] - expected).abs() < 1e-12);
    }

    // Mixed implicit + full axpby refusal must report exact operation label (not "add").
    assert!(matches!(
        op1.axpby_truncated(
            a.clone(),
            &full,
            b.clone(),
            &0,
            TruncationOptions::default()
        ),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
            operation: "axpby_truncated",
            ..
        })
    ));
    assert!(matches!(
        op1.axpby_truncated_on_lanes(
            a.clone(),
            &full,
            b.clone(),
            &0,
            TruncationOptions::default(),
            None,
            &mut lanes,
        ),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
            operation: "axpby_truncated_on_lanes",
            ..
        })
    ));

    // 1-site explicit node (not 2 sites) in implicit+implicit union must report exact axpby label.
    let s_a = DynIndex::new_dyn(2);
    let s_b = DynIndex::new_dyn(2);
    let b01_a = DynIndex::new_dyn(1);
    let b01_b = DynIndex::new_dyn(1);
    let one_site_l = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::with_implicit_identity_nodes(
            TreeTN::from_tensors(
                vec![
                    IdxTensor::from_dense(vec![s_a, b01_a.clone()], vec![1.0_f64, 2.0]).unwrap(),
                    implicit_one_f64(vec![b01_a]),
                ],
                vec![0, 1],
            )
            .unwrap(),
            Projector::new(),
            [1],
        )
        .unwrap(),
    )
    .unwrap();
    let one_site_r = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::with_implicit_identity_nodes(
            TreeTN::from_tensors(
                vec![
                    implicit_one_f64(vec![b01_b.clone()]),
                    IdxTensor::from_dense(vec![b01_b, s_b], vec![3.0_f64, 4.0]).unwrap(),
                ],
                vec![0, 1],
            )
            .unwrap(),
            Projector::new(),
            [0],
        )
        .unwrap(),
    )
    .unwrap();
    assert!(matches!(
        one_site_l.axpby_truncated(
            a.clone(),
            &one_site_r,
            b.clone(),
            &0,
            TruncationOptions::default(),
        ),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
            operation: "axpby_truncated",
            ..
        })
    ));
    assert!(matches!(
        one_site_l.axpby_truncated_on_lanes(
            a.clone(),
            &one_site_r,
            b.clone(),
            &0,
            TruncationOptions::default(),
            None,
            &mut lanes,
        ),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
            operation: "axpby_truncated_on_lanes",
            ..
        })
    ));

    // Mixed-partition vs mixed-partition refusal: both have has_implicit_identity_patches() == true,
    // but projector k=0 pairs imp with full and k=1 pairs full with imp.
    let k0 = Projector::from_pairs([(s_out[0].clone(), 0)]).unwrap();
    let k1 = Projector::from_pairs([(s_out[0].clone(), 1)]).unwrap();
    let imp_k0 =
        build_implicit_chain_operator(&s_out, &s_in, &[(0, [1.0, 0.0, 0.0, 1.0])], k0.clone());
    let imp_k1 =
        build_implicit_chain_operator(&s_out, &s_in, &[(0, [1.0, 0.0, 0.0, 1.0])], k1.clone());
    let full_k0 = SubDomainTreeTN::new(
        build_full_chain_operator(&s_out, &s_in, &[(0, [1.0, 0.0, 0.0, 1.0])]),
        k0,
    )
    .unwrap();
    let full_k1 = SubDomainTreeTN::new(
        build_full_chain_operator(&s_out, &s_in, &[(0, [1.0, 0.0, 0.0, 1.0])]),
        k1,
    )
    .unwrap();
    let part_a = PartitionedTreeTN::from_subdomains(vec![imp_k0, full_k1]).unwrap();
    let part_b = PartitionedTreeTN::from_subdomains(vec![full_k0, imp_k1]).unwrap();
    assert!(matches!(
        part_a.add(&part_b),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
            operation: "add",
            ..
        })
    ));
    assert!(matches!(
        part_a.add_on_lanes(&part_b, None, &mut lanes),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
            operation: "add_on_lanes",
            ..
        })
    ));
    assert!(matches!(
        part_a.axpby_truncated(
            a.clone(),
            &part_b,
            b.clone(),
            &0,
            TruncationOptions::default()
        ),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
            operation: "axpby_truncated",
            ..
        })
    ));
    assert!(matches!(
        part_a.axpby_truncated_on_lanes(
            a,
            &part_b,
            b,
            &0,
            TruncationOptions::default(),
            None,
            &mut lanes,
        ),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
            operation: "axpby_truncated_on_lanes",
            ..
        })
    ));
}

#[test]
fn output_sites_union_matches_per_pair_contraction_output_indices() {
    use tensor4all_core::IndexLike;
    let n = 3;
    let s_in: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let s_out: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();

    // Build `op` with unsorted node insertion order [2, 0, 1] so tree order != node-name order.
    let b01 = DynIndex::new_dyn(1);
    let b12 = DynIndex::new_dyn(1);
    let op_tree = TreeTN::from_tensors(
        vec![
            mat_tensor_f64(&s_out[2], &s_in[2], vec![b12.clone()], [2.0, 0.0, 0.0, 2.0]),
            mat_tensor_f64(&s_out[0], &s_in[0], vec![b01.clone()], [1.0, 0.0, 0.0, 1.0]),
            implicit_one_f64(vec![b01, b12]),
        ],
        vec![2, 0, 1],
    )
    .unwrap();
    let op = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::with_implicit_identity_nodes(op_tree, Projector::new(), [1]).unwrap(),
    )
    .unwrap();
    let target = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::from_treetn(build_chain_state(&s_in, 2, 0x1410_0050)).unwrap(),
    )
    .unwrap();

    let (_, _, partition_out) = prepare_contraction(&op, &target, &0).unwrap().unwrap();
    let pair_out = crate::subdomain_tree_tn::contraction_output_site_indices(
        op.get(&Projector::new()).unwrap().data(),
        target.get(&Projector::new()).unwrap().data(),
    )
    .unwrap();
    let part_set: std::collections::HashSet<_> = partition_out.iter().cloned().collect();
    let pair_set: std::collections::HashSet<_> = pair_out.iter().cloned().collect();
    assert_eq!(
        part_set.len(),
        partition_out.len(),
        "no duplicate partition output_sites"
    );
    assert_eq!(
        pair_set.len(),
        pair_out.len(),
        "no duplicate pair output_sites"
    );
    assert_eq!(part_set, pair_set);

    // No-drop and is_contractable exclusion check across all site indices of both operands.
    let op_sites: Vec<DynIndex> = op.union_node_sites().into_values().flatten().collect();
    let tgt_sites: Vec<DynIndex> = target.union_node_sites().into_values().flatten().collect();
    for s in &op_sites {
        let contracted = tgt_sites.iter().any(|t| s.is_contractable(t));
        assert_eq!(part_set.contains(s), !contracted);
    }
    for t in &tgt_sites {
        let contracted = op_sites.iter().any(|s| t.is_contractable(s));
        assert_eq!(part_set.contains(t), !contracted);
    }
}

/// Two disjoint implicit-identity patches: `axpby_truncated_on_lanes` and
/// `scale_on_lanes` must handle one-sided patches (only in `self` or only in
/// `other`) and report errors from the implicit-identity kernels.
#[test]
fn lanes_scale_axpby_one_sided_implicit_patches_and_errors() {
    let n = 3;
    let s_in: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let s_out: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let proj0 = Projector::from_pairs([(s_in[0].clone(), 0)]).unwrap();
    let proj1 = Projector::from_pairs([(s_in[0].clone(), 1)]).unwrap();
    let left = PartitionedTreeTN::from_subdomain(build_implicit_chain_operator(
        &s_out,
        &s_in,
        &[(0, [1.0, 2.0, 3.0, 4.0])],
        proj0.clone(),
    ))
    .unwrap();
    let right = PartitionedTreeTN::from_subdomain(build_implicit_chain_operator(
        &s_out,
        &s_in,
        &[(0, [0.5, -1.0, 0.0, 2.0])],
        proj1.clone(),
    ))
    .unwrap();

    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let comb = left
        .axpby_truncated_on_lanes(
            AnyScalar::new_real(2.0),
            &right,
            AnyScalar::new_real(-3.0),
            &0,
            TruncationOptions::default(),
            None,
            &mut lanes,
        )
        .unwrap();
    assert_eq!(comb.len(), 2);
    assert!(comb.get(&proj0).unwrap().has_implicit_identity_nodes());
    assert!(comb.get(&proj1).unwrap().has_implicit_identity_nodes());

    // Complex scalars on real implicit patches: errors must propagate from
    // every implicit-identity branch (both, left-only, right-only).
    let c = AnyScalar::new_complex(0.0, 1.0);
    let one = AnyScalar::new_real(1.0);
    let is_dtype_err = |r: Result<PartitionedTreeTN<usize>>| {
        matches!(r, Err(PartitionedTreeTNError::DTypeMismatch { .. }))
    };
    assert!(is_dtype_err(left.scale_on_lanes(c.clone(), &mut lanes)));
    for (a, b) in [(c.clone(), one.clone()), (one.clone(), c.clone())] {
        assert!(is_dtype_err(left.axpby_truncated_on_lanes(
            a,
            &right,
            b,
            &0,
            TruncationOptions::default(),
            None,
            &mut lanes,
        )));
    }
    // Both sides present: the sum promotes to complex instead of failing.
    assert!(left
        .axpby_truncated_on_lanes(
            one,
            &left,
            c,
            &0,
            TruncationOptions::default(),
            None,
            &mut lanes,
        )
        .is_ok());
}

/// Implicit-identity operands on different topologies are rejected by
/// `axpby_truncated_on_lanes` before any lane work starts.
#[test]
fn lanes_axpby_rejects_implicit_topology_mismatch() {
    let s_in: Vec<_> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let s_out: Vec<_> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let mats = [(0, [1.0, 0.0, 0.0, 1.0])];
    let short = PartitionedTreeTN::from_subdomain(build_implicit_chain_operator(
        &s_out[..3],
        &s_in[..3],
        &mats,
        Projector::new(),
    ))
    .unwrap();
    let long = PartitionedTreeTN::from_subdomain(build_implicit_chain_operator(
        &s_out,
        &s_in,
        &mats,
        Projector::new(),
    ))
    .unwrap();
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial()]).unwrap();
    let one = AnyScalar::new_real(1.0);
    assert!(short
        .axpby_truncated_on_lanes(
            one.clone(),
            &long,
            one,
            &0,
            TruncationOptions::default(),
            None,
            &mut lanes,
        )
        .is_err());
}

/// Build a deterministic `n`-node chain TreeTN with site indices `sites` and
/// uniform internal bond dimension `bond_dim`, canonicalized to `center`.
fn build_canonical_chain_state(
    sites: &[DynIndex],
    bond_dim: usize,
    canonical_center: Option<usize>,
) -> TreeTN<IdxTensor, usize> {
    let n = sites.len();
    let bonds: Vec<DynIndex> = (0..n.saturating_sub(1))
        .map(|_| DynIndex::new_dyn(bond_dim))
        .collect();
    let mut tensors = Vec::with_capacity(n);
    for i in 0..n {
        let mut indices = Vec::new();
        let mut numel = sites[i].dim;
        if i > 0 {
            indices.push(bonds[i - 1].clone());
            numel *= bond_dim;
        }
        indices.push(sites[i].clone());
        if i + 1 < n {
            indices.push(bonds[i].clone());
            numel *= bond_dim;
        }
        let data: Vec<f64> = (0..numel)
            .map(|k| ((i * 31 + k * 17 + 5) as f64 * 0.13).sin() + 0.25)
            .collect();
        tensors.push(IdxTensor::from_dense(indices, data).unwrap());
    }
    let mut tree = TreeTN::from_tensors(tensors, (0..n).collect()).unwrap();
    if let Some(c) = canonical_center {
        tree.canonicalize_mut([c], tensor4all_treetn::CanonicalizationOptions::default())
            .unwrap();
    }
    tree
}

/// Build a chain operator whose explicit support is `explicit_edges`-connected
/// subsets: every node in `explicit_nodes` carries `(s_out[i], s_in[i])` and
/// edges whose endpoints are both in `explicit_nodes` have bond dim `op_bond_dim`.
/// All other nodes are implicit-identity `[1]` placeholders with bond dim 1.
fn build_implicit_op_with_bond_dim(
    s_out: &[DynIndex],
    s_in: &[DynIndex],
    explicit_nodes: &[usize],
    op_bond_dim: usize,
) -> SubDomainTreeTN<usize> {
    let n = s_in.len();
    let explicit_set: std::collections::BTreeSet<usize> = explicit_nodes.iter().copied().collect();
    let bonds: Vec<DynIndex> = (0..n.saturating_sub(1))
        .map(|i| {
            let dim = if explicit_set.contains(&i) && explicit_set.contains(&(i + 1)) {
                op_bond_dim
            } else {
                1
            };
            DynIndex::new_dyn(dim)
        })
        .collect();
    let mut tensors = Vec::with_capacity(n);
    let mut implicit_nodes = Vec::new();
    for i in 0..n {
        let mut indices = Vec::new();
        if i > 0 {
            indices.push(bonds[i - 1].clone());
        }
        if explicit_set.contains(&i) {
            indices.push(s_out[i].clone());
            indices.push(s_in[i].clone());
        } else {
            implicit_nodes.push(i);
        }
        if i + 1 < n {
            indices.push(bonds[i].clone());
        }
        let numel: usize = indices.iter().map(|idx| idx.dim).product();
        let data: Vec<f64> = if explicit_set.contains(&i) {
            (0..numel)
                .map(|k| ((i * 19 + k * 23 + 3) as f64 * 0.17).cos() + 0.15)
                .collect()
        } else {
            vec![1.0_f64]
        };
        tensors.push(IdxTensor::from_dense(indices, data).unwrap());
    }
    let tree = TreeTN::from_tensors(tensors, (0..n).collect()).unwrap();
    SubDomainTreeTN::with_implicit_identity_nodes(tree, Projector::new(), implicit_nodes).unwrap()
}

fn assert_node_byte_and_storage_identical(
    input: &TreeTN<IdxTensor, usize>,
    output: &TreeTN<IdxTensor, usize>,
    node: usize,
) {
    let in_t = input.tensor(input.node_index(&node).unwrap()).unwrap();
    let out_t = output.tensor(output.node_index(&node).unwrap()).unwrap();
    assert_eq!(
        out_t.indices(),
        in_t.indices(),
        "untouched node {node} bond/site indices changed"
    );
    assert_eq!(
        out_t.content_digest(),
        in_t.content_digest(),
        "untouched node {node} content_digest changed"
    );
    let in_ptr = in_t
        .with_dense_host_slice::<f64, _>(|s| s.as_ptr() as usize)
        .unwrap();
    let out_ptr = out_t
        .with_dense_host_slice::<f64, _>(|s| s.as_ptr() as usize)
        .unwrap();
    assert_eq!(
        out_ptr, in_ptr,
        "untouched node {node} storage was reallocated/re-swept"
    );
    let in_bits: Vec<u64> = in_t
        .with_dense_host_slice::<f64, _>(|s| s.iter().map(|x| x.to_bits()).collect())
        .unwrap();
    let out_bits: Vec<u64> = out_t
        .with_dense_host_slice::<f64, _>(|s| s.iter().map(|x| x.to_bits()).collect())
        .unwrap();
    assert_eq!(
        out_bits, in_bits,
        "untouched node {node} tensor bytes changed"
    );
}

#[test]
fn targeted_truncation_preserves_untouched_nodes_and_matches_accuracy() {
    let n = 6;
    let s_in: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let s_out: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();

    // Full state with bond dim 4 everywhere, canonicalized at node 2 (inside touched {1, 2}).
    let state_tree = build_canonical_chain_state(&s_in, 4, Some(2));
    let state_patch = SubDomainTreeTN::from_treetn(state_tree.clone()).unwrap();
    let op_patch = build_implicit_op_with_bond_dim(&s_out, &s_in, &[1, 2], 2);

    let state_ptn = PartitionedTreeTN::from_subdomain(state_patch.clone()).unwrap();
    let op_ptn = PartitionedTreeTN::from_subdomain(op_patch.clone()).unwrap();

    // Exact (uncapped) reference.
    let exact_ptn = state_ptn
        .contract(&op_ptn, &2, ContractionOptions::default())
        .unwrap();
    let exact_dense = exact_ptn.to_dense::<f64>().unwrap();

    // Whole-tree truncated baseline for accuracy comparison.
    let mut whole_tree_baseline = exact_ptn.get(&Projector::new()).unwrap().data().clone();
    whole_tree_baseline
        .truncate_mut([2], TruncationOptions::default().with_max_bond_dim(3))
        .unwrap();
    let baseline_dense = whole_tree_baseline.to_dense().unwrap();
    let baseline_err = baseline_dense
        .axpby(
            AnyScalar::new_real(1.0),
            &exact_dense,
            AnyScalar::new_real(-1.0),
        )
        .unwrap()
        .maxabs()
        .unwrap();

    // Targeted truncation via PartitionedTreeTN::contract with max_bond_dim = 3.
    let opts = ContractionOptions::default().with_max_bond_dim(3);
    let targeted_ptn = state_ptn.contract(&op_ptn, &2, opts.clone()).unwrap();
    let targeted_tree = targeted_ptn.get(&Projector::new()).unwrap().data();

    // 1. Touched edge (1, 2) is capped at <= 3; untouched edges keep dim 4.
    targeted_tree.validate_ortho_consistency().unwrap();
    let bond_dim = |t: &TreeTN<IdxTensor, usize>, u: usize, v: usize| {
        t.bond_index(t.edge_between(&u, &v).unwrap()).unwrap().dim
    };
    assert!(bond_dim(targeted_tree, 1, 2) <= 3);
    assert_eq!(bond_dim(&state_tree, 2, 3), 4);
    assert_eq!(bond_dim(&state_tree, 3, 4), 4);
    for (u, v) in [(0, 1), (2, 3), (3, 4), (4, 5)] {
        assert_eq!(
            bond_dim(targeted_tree, u, v),
            bond_dim(&state_tree, u, v),
            "untouched edge ({u}, {v}) was truncated"
        );
    }

    // 2. Every untouched node {0, 3, 4, 5} is byte-identical and shares storage with input state.
    for node in [0, 3, 4, 5] {
        assert_node_byte_and_storage_identical(&state_tree, targeted_tree, node);
    }

    // 3. Targeted accuracy is at least as good as whole-tree truncation.
    let targeted_dense = targeted_ptn.to_dense::<f64>().unwrap();
    let targeted_err = targeted_dense
        .axpby(
            AnyScalar::new_real(1.0),
            &exact_dense,
            AnyScalar::new_real(-1.0),
        )
        .unwrap()
        .maxabs()
        .unwrap();
    assert!(
        targeted_err <= baseline_err + 1e-12,
        "targeted_err={targeted_err} exceeded baseline_err={baseline_err}"
    );

    // 4. Same invariants on explicit-session lanes path.
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial()]).unwrap();
    let lanes_ptn = state_ptn
        .contract_on_lanes(&op_ptn, &2, opts, None, &mut lanes)
        .unwrap();
    let lanes_tree = lanes_ptn.get(&Projector::new()).unwrap().data();
    lanes_tree.validate_ortho_consistency().unwrap();
    assert!(bond_dim(lanes_tree, 1, 2) <= 3);
    for (u, v) in [(0, 1), (2, 3), (3, 4), (4, 5)] {
        assert_eq!(bond_dim(lanes_tree, u, v), bond_dim(&state_tree, u, v));
    }
    for node in [0, 3, 4, 5] {
        assert_node_byte_and_storage_identical(&state_tree, lanes_tree, node);
    }
}

#[test]
fn targeted_truncation_existing_center_outside_touched_region() {
    let n = 6;
    let s_in: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let s_out: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();

    // Canonical center at 0 (outside touched {2, 3}); convex hull is {0, 1, 2, 3}.
    // Nodes {4, 5} lie strictly outside the hull and must never be touched.
    let state_tree = build_canonical_chain_state(&s_in, 4, Some(0));
    let state_ptn = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::from_treetn(state_tree.clone()).unwrap(),
    )
    .unwrap();
    let op_ptn = PartitionedTreeTN::from_subdomain(build_implicit_op_with_bond_dim(
        &s_out,
        &s_in,
        &[2, 3],
        2,
    ))
    .unwrap();

    let opts = ContractionOptions::default().with_max_bond_dim(3);
    let out_ptn = state_ptn.contract(&op_ptn, &2, opts).unwrap();
    let out_tree = out_ptn.get(&Projector::new()).unwrap().data();
    out_tree.validate_ortho_consistency().unwrap();

    let bond_dim = |t: &TreeTN<IdxTensor, usize>, u: usize, v: usize| {
        t.bond_index(t.edge_between(&u, &v).unwrap()).unwrap().dim
    };
    assert!(bond_dim(out_tree, 2, 3) <= 3);
    assert_eq!(bond_dim(&state_tree, 1, 2), 4);
    assert_eq!(bond_dim(&state_tree, 3, 4), 4);
    // Edge (0, 1) is on the QR path from leaf 0 (site dim 2) to 2, so full-rank QR caps it at 2.
    assert_eq!(bond_dim(out_tree, 0, 1), 2);
    for (u, v) in [(1, 2), (3, 4), (4, 5)] {
        assert_eq!(bond_dim(out_tree, u, v), bond_dim(&state_tree, u, v));
    }
    for node in [4, 5] {
        assert_node_byte_and_storage_identical(&state_tree, out_tree, node);
    }
}

#[test]
fn targeted_truncation_single_node_and_disconnected_regions() {
    let n = 6;
    let s_in: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let s_out: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();

    let state_tree = build_canonical_chain_state(&s_in, 4, Some(2));
    let state_ptn = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::from_treetn(state_tree.clone()).unwrap(),
    )
    .unwrap();
    let bond_dim = |t: &TreeTN<IdxTensor, usize>, u: usize, v: usize| {
        t.bond_index(t.edge_between(&u, &v).unwrap()).unwrap().dim
    };

    // Single-node touched region {2}: 0 internal touched edges -> all untouched nodes identical.
    let single_op =
        PartitionedTreeTN::from_subdomain(build_implicit_op_with_bond_dim(&s_out, &s_in, &[2], 2))
            .unwrap();
    let single_out = state_ptn
        .contract(
            &single_op,
            &2,
            ContractionOptions::default().with_max_bond_dim(3),
        )
        .unwrap();
    let single_tree = single_out.get(&Projector::new()).unwrap().data();
    for node in [0, 1, 3, 4, 5] {
        assert_node_byte_and_storage_identical(&state_tree, single_tree, node);
    }

    // Disconnected touched region {0, 1} U {4, 5}: both components truncated, bridge untouched.
    let disc_op = PartitionedTreeTN::from_subdomain(build_implicit_op_with_bond_dim(
        &s_out,
        &s_in,
        &[0, 1, 4, 5],
        2,
    ))
    .unwrap();
    let disc_out = state_ptn
        .contract(
            &disc_op,
            &0,
            ContractionOptions::default().with_max_bond_dim(3),
        )
        .unwrap();
    let disc_tree = disc_out.get(&Projector::new()).unwrap().data();
    disc_tree.validate_ortho_consistency().unwrap();
    assert!(bond_dim(disc_tree, 0, 1) <= 3);
    assert!(bond_dim(disc_tree, 4, 5) <= 3);
    for (u, v) in [(1, 2), (2, 3), (3, 4)] {
        assert_eq!(bond_dim(disc_tree, u, v), 4);
    }
}

/// Build an implicit-identity chain operator on `explicit_nodes` where node
/// `aniso_node` applies a strongly anisotropic diagonal `diag(1e4, 1e-4)` so
/// truncating another component against an un-canonicalized environment would
/// discard the dominant modes.
fn build_anisotropic_implicit_op(
    s_out: &[DynIndex],
    s_in: &[DynIndex],
    explicit_nodes: &[usize],
    aniso_node: usize,
    op_bond_dim: usize,
) -> SubDomainTreeTN<usize> {
    let n = s_in.len();
    let explicit_set: std::collections::BTreeSet<usize> = explicit_nodes.iter().copied().collect();
    let bonds: Vec<DynIndex> = (0..n.saturating_sub(1))
        .map(|i| {
            let dim = if explicit_set.contains(&i) && explicit_set.contains(&(i + 1)) {
                op_bond_dim
            } else {
                1
            };
            DynIndex::new_dyn(dim)
        })
        .collect();
    let mut tensors = Vec::with_capacity(n);
    let mut implicit_nodes = Vec::new();
    for i in 0..n {
        let mut indices = Vec::new();
        if i > 0 {
            indices.push(bonds[i - 1].clone());
        }
        if explicit_set.contains(&i) {
            indices.push(s_out[i].clone());
            indices.push(s_in[i].clone());
        } else {
            implicit_nodes.push(i);
        }
        if i + 1 < n {
            indices.push(bonds[i].clone());
        }
        let numel: usize = indices.iter().map(|idx| idx.dim).product();
        let data: Vec<f64> = if i == aniso_node {
            // Diagonal scaling diag(1e4, 1e-4) repeated across any incident bond legs.
            let mut vals = vec![0.0_f64; numel];
            let left_dim = if i > 0 { bonds[i - 1].dim } else { 1 };
            let right_dim = if i + 1 < n { bonds[i].dim } else { 1 };
            for l in 0..left_dim {
                for r in 0..right_dim {
                    for s in 0..2 {
                        let scale = if s == 0 { 1e4_f64 } else { 1e-4_f64 };
                        let idx = l + left_dim * (s + 2 * (s + 2 * r));
                        vals[idx] = scale;
                    }
                }
            }
            vals
        } else if explicit_set.contains(&i) {
            (0..numel)
                .map(|k| ((i * 19 + k * 23 + 3) as f64 * 0.17).cos() + 0.15)
                .collect()
        } else {
            vec![1.0_f64]
        };
        tensors.push(IdxTensor::from_dense(indices, data).unwrap());
    }
    let tree = TreeTN::from_tensors(tensors, (0..n).collect()).unwrap();
    SubDomainTreeTN::with_implicit_identity_nodes(tree, Projector::new(), implicit_nodes).unwrap()
}

#[test]
fn targeted_truncation_disconnected_and_mixed_size_anisotropic_accuracy() {
    let n = 6;
    let s_in: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let s_out: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let state_tree = build_canonical_chain_state(&s_in, 4, Some(2));
    let state_ptn =
        PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(state_tree).unwrap())
            .unwrap();

    for explicit in [&[0usize, 1, 4, 5][..], &[0usize, 1, 4][..]] {
        let op_ptn = PartitionedTreeTN::from_subdomain(build_anisotropic_implicit_op(
            &s_out, &s_in, explicit, 4, 2,
        ))
        .unwrap();
        let exact_ptn = state_ptn
            .contract(&op_ptn, &0, ContractionOptions::default())
            .unwrap();
        let exact_dense = exact_ptn.to_dense::<f64>().unwrap();

        let mut baseline = exact_ptn.get(&Projector::new()).unwrap().data().clone();
        baseline
            .truncate_mut([0], TruncationOptions::default().with_max_bond_dim(2))
            .unwrap();
        let baseline_dense = baseline.to_dense().unwrap();
        let baseline_err = baseline_dense
            .axpby(
                AnyScalar::new_real(1.0),
                &exact_dense,
                AnyScalar::new_real(-1.0),
            )
            .unwrap()
            .maxabs()
            .unwrap();

        let targeted_ptn = state_ptn
            .contract(
                &op_ptn,
                &0,
                ContractionOptions::default().with_max_bond_dim(2),
            )
            .unwrap();
        let targeted_tree = targeted_ptn.get(&Projector::new()).unwrap().data();
        targeted_tree.validate_ortho_consistency().unwrap();
        let targeted_dense = targeted_ptn.to_dense::<f64>().unwrap();
        let targeted_err = targeted_dense
            .axpby(
                AnyScalar::new_real(1.0),
                &exact_dense,
                AnyScalar::new_real(-1.0),
            )
            .unwrap()
            .maxabs()
            .unwrap();
        assert!(
            targeted_err <= baseline_err + 1e-8,
            "explicit={explicit:?}: targeted_err={targeted_err} exceeded baseline_err={baseline_err}"
        );
    }
}

#[test]
fn targeted_truncation_left_implicit_and_non_unitary_states() {
    let n = 6;
    let s_in: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let s_out: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let op_ptn = PartitionedTreeTN::from_subdomain(build_implicit_op_with_bond_dim(
        &s_out,
        &s_in,
        &[1, 2],
        2,
    ))
    .unwrap();
    let bond_dim = |t: &TreeTN<IdxTensor, usize>, u: usize, v: usize| {
        t.bond_index(t.edge_between(&u, &v).unwrap()).unwrap().dim
    };
    let opts = ContractionOptions::default().with_max_bond_dim(3);
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial()]).unwrap();

    // 1. Left-implicit operand: op.contract(&state) (eager + _on_lanes).
    let unitary_state = build_canonical_chain_state(&s_in, 4, Some(2));
    let unitary_ptn = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::from_treetn(unitary_state.clone()).unwrap(),
    )
    .unwrap();
    let exact_dense = op_ptn
        .contract(&unitary_ptn, &2, ContractionOptions::default())
        .unwrap()
        .to_dense::<f64>()
        .unwrap();
    let mut baseline = op_ptn
        .contract(&unitary_ptn, &2, ContractionOptions::default())
        .unwrap()
        .get(&Projector::new())
        .unwrap()
        .data()
        .clone();
    baseline
        .truncate_mut([2], TruncationOptions::default().with_max_bond_dim(3))
        .unwrap();
    let baseline_err = baseline
        .to_dense()
        .unwrap()
        .axpby(
            AnyScalar::new_real(1.0),
            &exact_dense,
            AnyScalar::new_real(-1.0),
        )
        .unwrap()
        .maxabs()
        .unwrap();

    for res in [
        op_ptn.contract(&unitary_ptn, &2, opts.clone()).unwrap(),
        op_ptn
            .contract_on_lanes(&unitary_ptn, &2, opts.clone(), None, &mut lanes)
            .unwrap(),
    ] {
        let tree = res.get(&Projector::new()).unwrap().data();
        tree.validate_ortho_consistency().unwrap();
        assert!(bond_dim(tree, 1, 2) <= 3);
        for (u, v) in [(0, 1), (2, 3), (3, 4), (4, 5)] {
            assert_eq!(bond_dim(tree, u, v), bond_dim(&unitary_state, u, v));
        }
        let err = res
            .to_dense::<f64>()
            .unwrap()
            .axpby(
                AnyScalar::new_real(1.0),
                &exact_dense,
                AnyScalar::new_real(-1.0),
            )
            .unwrap()
            .maxabs()
            .unwrap();
        assert!(
            err <= baseline_err + 1e-12,
            "left-implicit err={err} > baseline={baseline_err}"
        );
    }

    // 2. Uncanonicalized and non-unitary (LU, CI) input states (eager + _on_lanes).
    let uncanonicalized = build_canonical_chain_state(&s_in, 4, None);
    let mut lu_state = uncanonicalized.clone();
    lu_state
        .canonicalize_mut(
            [2],
            tensor4all_treetn::CanonicalizationOptions::default()
                .with_form(tensor4all_treetn::CanonicalForm::LU),
        )
        .unwrap();
    let mut ci_state = uncanonicalized.clone();
    ci_state
        .canonicalize_mut(
            [2],
            tensor4all_treetn::CanonicalizationOptions::default()
                .with_form(tensor4all_treetn::CanonicalForm::CI),
        )
        .unwrap();

    for state_tree in [uncanonicalized, lu_state, ci_state] {
        let state_ptn =
            PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(state_tree).unwrap())
                .unwrap();
        let exact = state_ptn
            .contract(&op_ptn, &2, ContractionOptions::default())
            .unwrap();
        let exact_d = exact.to_dense::<f64>().unwrap();
        let mut base = exact.get(&Projector::new()).unwrap().data().clone();
        base.truncate_mut([2], TruncationOptions::default().with_max_bond_dim(3))
            .unwrap();
        let base_err = base
            .to_dense()
            .unwrap()
            .axpby(
                AnyScalar::new_real(1.0),
                &exact_d,
                AnyScalar::new_real(-1.0),
            )
            .unwrap()
            .maxabs()
            .unwrap();

        for res in [
            state_ptn.contract(&op_ptn, &2, opts.clone()).unwrap(),
            state_ptn
                .contract_on_lanes(&op_ptn, &2, opts.clone(), None, &mut lanes)
                .unwrap(),
        ] {
            let tree = res.get(&Projector::new()).unwrap().data();
            tree.validate_ortho_consistency().unwrap();
            assert!(bond_dim(tree, 1, 2) <= 3);
            assert_eq!(bond_dim(tree, 2, 3), 4);
            assert_eq!(bond_dim(tree, 3, 4), 4);
            let err = res
                .to_dense::<f64>()
                .unwrap()
                .axpby(
                    AnyScalar::new_real(1.0),
                    &exact_d,
                    AnyScalar::new_real(-1.0),
                )
                .unwrap()
                .maxabs()
                .unwrap();
            assert!(
                err <= base_err + 1e-12,
                "non-unitary err={err} > base={base_err}"
            );
        }
    }
}

#[test]
fn empty_projector_subdomain_keeps_accurate_canonical_metadata() {
    // The empty-projector path returns a faithful copy of the input tensors,
    // so the canonical metadata it carries describes exactly those tensors.
    let sites: Vec<_> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let canonical = build_canonical_chain_state(&sites, 3, Some(1));
    let sub = SubDomainTreeTN::from_treetn(canonical.clone()).unwrap();
    let data = sub.data();
    assert_eq!(
        data.canonical_form(),
        Some(tensor4all_treetn::CanonicalForm::Unitary)
    );
    assert_eq!(data.canonical_region(), canonical.canonical_region());
    data.validate_ortho_consistency().unwrap();
    for node in 0..4usize {
        assert_node_byte_and_storage_identical(&canonical, data, node);
    }

    // A non-empty projector rebuilds the tensors and clears the metadata.
    let masked = SubDomainTreeTN::new(
        canonical,
        Projector::from_pairs([(sites[0].clone(), 0)]).unwrap(),
    )
    .unwrap();
    assert!(masked.data().canonical_region().is_empty());
}
