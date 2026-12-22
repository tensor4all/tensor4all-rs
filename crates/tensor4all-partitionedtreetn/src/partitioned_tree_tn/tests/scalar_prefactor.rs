//! Scalar-times-identity prefactor patches in `contract`, `contract_selected`,
//! `contract_on_lanes`, and `contract_selected_on_lanes` (#1410 Step 1).

use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::time::Duration;

use hataori_tenferro::TenferroLanes;
use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tensor4all_core::{
    DynIndex, IdxTensor, SvdTruncationPolicy, TensorContractionLike, TensorElement,
};
use tensor4all_treetn::contraction::{self, ContractionMethod, ContractionOptions};
use tensor4all_treetn::{SumEngine, TreeTN};

use super::*;
use crate::subdomain_tree_tn::{LANE_SCALAR_PREFACTOR_FAST_PATHS, SCALAR_PREFACTOR_FAST_PATHS};

fn serial_fast_paths() -> usize {
    SCALAR_PREFACTOR_FAST_PATHS.with(std::cell::Cell::get)
}

fn partition(data: TreeTN<IdxTensor, usize>) -> PartitionedTreeTN {
    PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(data).unwrap()).unwrap()
}

fn exact_bounded(method: ContractionMethod) -> ContractionOptions {
    ContractionOptions {
        method,
        max_bond_dim: Some(2),
        svd_policy: Some(SvdTruncationPolicy::new(0.25)),
        ..Default::default()
    }
}

fn truncating(method: ContractionMethod) -> ContractionOptions {
    ContractionOptions {
        method,
        max_bond_dim: Some(1),
        svd_policy: Some(SvdTruncationPolicy::new(0.25)),
        ..Default::default()
    }
}

fn assert_dense_tol(actual: &TreeTN<IdxTensor, usize>, expected: &IdxTensor, tol: f64) {
    let error = actual
        .to_dense()
        .unwrap()
        .sub(expected)
        .unwrap()
        .maxabs()
        .unwrap();
    assert!(error < tol, "dense max absolute error {error:e} >= {tol:e}");
}

fn build_state_tree<T: TensorElement>(
    sites: &[DynIndex],
    bond_dim: usize,
    value: impl Fn(f64) -> T,
) -> TreeTN<IdxTensor, usize> {
    let nodes = sites.len();
    let bonds: Vec<_> = (1..nodes).map(|_| DynIndex::new_dyn(bond_dim)).collect();
    let tensors = (0..nodes)
        .map(|node| {
            let mut indices = vec![sites[node].clone()];
            if node == 0 {
                indices.extend(bonds.iter().cloned());
            } else {
                indices.push(bonds[node - 1].clone());
            }
            let len: usize = indices.iter().map(|i| i.dim).product();
            let data = (0..len)
                .map(|i| value((i + node + 1) as f64 / 7.0))
                .collect();
            IdxTensor::from_dense(indices, data).unwrap()
        })
        .collect();
    TreeTN::from_tensors(tensors, (0..nodes).collect()).unwrap()
}

fn build_scalar_identity_tree<T: TensorElement>(
    inputs: &[DynIndex],
    outputs: &[DynIndex],
    node_scalars: &[T],
    zero: T,
    reverse_legs: bool,
) -> TreeTN<IdxTensor, usize> {
    let nodes = inputs.len();
    let bonds: Vec<_> = (1..nodes).map(|_| DynIndex::new_dyn(1)).collect();
    let tensors = (0..nodes)
        .map(|node| {
            let d = inputs[node].dim;
            let mut indices = if reverse_legs {
                vec![outputs[node].clone(), inputs[node].clone()]
            } else {
                vec![inputs[node].clone(), outputs[node].clone()]
            };
            if node == 0 {
                indices.extend(bonds.iter().cloned());
            } else {
                indices.push(bonds[node - 1].clone());
            }
            let mut data = vec![zero; d * d];
            for i in 0..d {
                data[i + i * d] = node_scalars[node];
            }
            IdxTensor::from_dense(indices, data).unwrap()
        })
        .collect();
    TreeTN::from_tensors(tensors, (0..nodes).collect()).unwrap()
}

fn check_scalar_prefactor_contract<T: TensorElement>(
    node_scalars: &[T],
    zero: T,
    tol: f64,
    reverse_legs: bool,
    value: impl Fn(f64) -> T,
) {
    let nodes = node_scalars.len();
    let inputs: Vec<_> = (0..nodes).map(|_| DynIndex::new_dyn(2)).collect();
    // Same logical IDs at different prime levels must remain output legs.
    let outputs: Vec<_> = inputs.iter().map(DynIndex::prime).collect();
    let state = build_state_tree(&inputs, 2, &value);
    let prefactor = build_scalar_identity_tree(&inputs, &outputs, node_scalars, zero, reverse_legs);
    let expected = state
        .to_dense()
        .unwrap()
        .contract_pair(&prefactor.to_dense().unwrap())
        .unwrap();

    let left = partition(state);
    let right = partition(prefactor);
    for method in [
        ContractionMethod::Zipup,
        ContractionMethod::Fit,
        ContractionMethod::Src,
    ] {
        for (a, b) in [(&left, &right), (&right, &left)] {
            for selected in [false, true] {
                let before = serial_fast_paths();
                let result = if selected {
                    a.contract_selected(b, &0, exact_bounded(method), &[Projector::new()])
                } else {
                    a.contract(b, &0, exact_bounded(method))
                }
                .unwrap();
                let after = serial_fast_paths();
                assert!(
                    after > before,
                    "expected scalar-prefactor fast path to execute for {method:?} (selected={selected})"
                );
                let patch = result.get(&Projector::new()).unwrap();
                assert_eq!(patch.data().link_dims(), vec![2; nodes - 1]);
                assert_dense_tol(patch.data(), &expected, tol);
            }
        }
    }
}

#[test]
fn scalar_prefactor_f64_f32_c64_c32_and_complex_real_combinations() {
    // Single-node (nodes = 1) and multi-node f64, including reversed leg order [s_out, s_in].
    check_scalar_prefactor_contract(&[2.5_f64], 0.0_f64, 1e-11, false, |x| x);
    check_scalar_prefactor_contract(&[2.5_f64, -1.5, 0.5], 0.0_f64, 1e-11, false, |x| x);
    check_scalar_prefactor_contract(&[2.5_f64, -1.5, 0.5], 0.0_f64, 1e-11, true, |x| x);
    // f32
    check_scalar_prefactor_contract(&[2.5_f32, -1.5, 0.5], 0.0_f32, 1e-5, false, |x| x as f32);
    // Complex64: complex scalar x complex patch
    check_scalar_prefactor_contract(
        &[
            Complex64::new(1.5, -0.5),
            Complex64::new(-2.0, 0.25),
            Complex64::new(0.5, 1.0),
        ],
        Complex64::new(0.0, 0.0),
        1e-11,
        false,
        |x| Complex64::new(x, 0.2 * x),
    );
    // Complex64: complex scalar x zero-imaginary-part Complex64 patch
    check_scalar_prefactor_contract(
        &[
            Complex64::new(0.0, 2.0),
            Complex64::new(1.0, -1.0),
            Complex64::new(0.5, 0.0),
        ],
        Complex64::new(0.0, 0.0),
        1e-11,
        false,
        |x| Complex64::new(x, 0.0),
    );
    // Mixed dtype (Complex64 prefactor x f64 patch) is rejected by ensure_same_dtype.
    {
        let s0 = DynIndex::new_dyn(2);
        let s1 = s0.prime();
        let real_state = partition(build_state_tree(std::slice::from_ref(&s0), 1, |x| x));
        let complex_pref = partition(build_scalar_identity_tree(
            std::slice::from_ref(&s0),
            std::slice::from_ref(&s1),
            &[Complex64::new(0.0, 2.0)],
            Complex64::new(0.0, 0.0),
            false,
        ));
        assert!(matches!(
            real_state.contract(&complex_pref, &0, truncating(ContractionMethod::Zipup)),
            Err(PartitionedTreeTNError::DTypeMismatch { .. })
        ));
    }
    // Complex64: real scalar x complex-valued patch
    check_scalar_prefactor_contract(
        &[
            Complex64::new(-3.0, 0.0),
            Complex64::new(0.5, 0.0),
            Complex64::new(2.0, 0.0),
        ],
        Complex64::new(0.0, 0.0),
        1e-11,
        false,
        |x| Complex64::new(x, -0.3 * x),
    );
    // Complex32
    check_scalar_prefactor_contract(
        &[
            Complex32::new(1.5, -0.5),
            Complex32::new(-2.0, 0.25),
            Complex32::new(0.5, 1.0),
        ],
        Complex32::new(0.0, 0.0),
        1e-5,
        false,
        |x| Complex32::new(x as f32, 0.2 * x as f32),
    );
}

#[test]
fn scalar_prefactor_two_prefactors_yield_prefactor() {
    let s0: Vec<_> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let s1: Vec<_> = s0.iter().map(DynIndex::prime).collect();
    let s2: Vec<_> = s1.iter().map(DynIndex::prime).collect();

    let p1 = partition(build_scalar_identity_tree(
        &s0,
        &s1,
        &[2.0_f64, -1.5, 0.5],
        0.0,
        false,
    ));
    let p2 = partition(build_scalar_identity_tree(
        &s1,
        &s2,
        &[-0.5_f64, 3.0, 1.0],
        0.0,
        false,
    ));
    let expected_p12 = p1
        .get(&Projector::new())
        .unwrap()
        .data()
        .to_dense()
        .unwrap()
        .contract_pair(
            &p2.get(&Projector::new())
                .unwrap()
                .data()
                .to_dense()
                .unwrap(),
        )
        .unwrap();

    let before = serial_fast_paths();
    let p12 = p1
        .contract(&p2, &0, truncating(ContractionMethod::Zipup))
        .unwrap();
    let mid = serial_fast_paths();
    assert!(
        mid > before,
        "two prefactors must use scalar-prefactor path"
    );

    let patch12 = p12.get(&Projector::new()).unwrap();
    assert_eq!(patch12.max_bond_dim(), 1);
    assert_dense_tol(patch12.data(), &expected_p12, 1e-11);

    // Contracting the resulting prefactor with a full patch must also use the fast path.
    let state = partition(build_state_tree(&s0, 2, |x| x));
    let expected_full = state
        .get(&Projector::new())
        .unwrap()
        .data()
        .to_dense()
        .unwrap()
        .contract_pair(&expected_p12)
        .unwrap();
    let full_out = state
        .contract(&p12, &0, exact_bounded(ContractionMethod::Zipup))
        .unwrap();
    let after = serial_fast_paths();
    assert!(
        after > mid,
        "product of two prefactors must remain a scalar prefactor"
    );
    let out_patch = full_out.get(&Projector::new()).unwrap();
    assert_eq!(out_patch.data().link_dims(), vec![2, 2]);
    assert_dense_tol(out_patch.data(), &expected_full, 1e-11);
}

#[test]
fn scalar_prefactor_non_identity_unit_bond_falls_back_and_nonunit_is_bit_identical() {
    // Non-identity unit-bond operator must NOT trigger the scalar-prefactor fast path.
    let s0 = DynIndex::new_dyn(2);
    let s1 = s0.prime();
    let state = partition(build_state_tree(std::slice::from_ref(&s0), 2, |x| x));
    let non_id = partition(
        TreeTN::from_tensors(
            vec![IdxTensor::from_dense(vec![s0, s1], vec![1.0_f64, 0.0, 0.0, -1.0]).unwrap()],
            vec![0],
        )
        .unwrap(),
    );
    let before = serial_fast_paths();
    let fallback = state
        .contract(&non_id, &0, truncating(ContractionMethod::Zipup))
        .unwrap();
    let after = serial_fast_paths();
    assert_eq!(
        after, before,
        "non-identity unit-bond patch must not take scalar-prefactor fast path"
    );
    let expected_fallback = state
        .get(&Projector::new())
        .unwrap()
        .data()
        .to_dense()
        .unwrap()
        .contract_pair(
            &non_id
                .get(&Projector::new())
                .unwrap()
                .data()
                .to_dense()
                .unwrap(),
        )
        .unwrap();
    assert_dense_tol(
        fallback.get(&Projector::new()).unwrap().data(),
        &expected_fallback,
        1e-11,
    );

    // Nonunit (D > 1) pairs must stay bit-identical to direct TreeTN contraction.
    let product = BlockProduct::new(None, 1.0);
    let options = exact_bounded(ContractionMethod::Zipup);
    let pairs = product
        .a
        .contract_pairs(&product.b, &0, &options, None, &Default::default())
        .unwrap();
    for (a, b, c) in pairs {
        assert!(a.max_bond_dim() > 1 && b.max_bond_dim() > 1);
        let expected_patch = a.contract(b, &0, options.clone()).unwrap().unwrap();
        let expected = expected_patch.data();
        assert_eq!(c.data().node_names(), expected.node_names());
        for name in expected.node_names() {
            let actual_t = c
                .data()
                .tensor(c.data().node_index(&name).unwrap())
                .unwrap();
            let expected_t = expected
                .tensor(expected.node_index(&name).unwrap())
                .unwrap();
            assert_eq!(
                actual_t
                    .to_vec::<f64>()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                expected_t
                    .to_vec::<f64>()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "D > 1 pair must be bit-identical"
            );
        }
    }
}

#[test]
fn scalar_prefactor_on_lanes_matches_serial_and_avoids_global_backend() {
    let inputs: Vec<_> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let outputs: Vec<_> = inputs.iter().map(DynIndex::prime).collect();
    let state = partition(build_state_tree(&inputs, 2, |x| x));
    let prefactor = partition(build_scalar_identity_tree(
        &inputs,
        &outputs,
        &[2.0_f64, -0.5, 3.0],
        0.0,
        false,
    ));
    let options = exact_bounded(ContractionMethod::Zipup);
    let serial = state.contract(&prefactor, &0, options.clone()).unwrap();
    let expected = serial
        .get(&Projector::new())
        .unwrap()
        .data()
        .to_dense()
        .unwrap();

    // Hold the process-global backend lock on the main thread while running
    // contract_on_lanes and contract_selected_on_lanes on a worker thread with
    // a 5-second watchdog: any accidental global-backend entry would deadlock.
    let state_w = state.clone();
    let prefactor_w = prefactor.clone();
    let options_w = options.clone();
    let (ready_tx, ready_rx) = mpsc::sync_channel::<()>(1);
    let (done_tx, done_rx) = mpsc::sync_channel(1);

    let (on_lanes, selected_on_lanes, delta_lanes, delta_selected) =
        tensor4all_tensorbackend::with_default_backend(|_| {
            let handle = std::thread::spawn(move || {
                ready_rx.recv().unwrap();
                let mut lanes =
                    TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
                let before = LANE_SCALAR_PREFACTOR_FAST_PATHS.load(Ordering::Relaxed);
                let on_lanes = state_w
                    .contract_on_lanes(&prefactor_w, &0, options_w.clone(), None, &mut lanes)
                    .unwrap();
                let mid = LANE_SCALAR_PREFACTOR_FAST_PATHS.load(Ordering::Relaxed);
                let selected_on_lanes = state_w
                    .contract_selected_on_lanes(
                        &prefactor_w,
                        &0,
                        options_w,
                        &[Projector::new()],
                        None,
                        &mut lanes,
                    )
                    .unwrap();
                let after = LANE_SCALAR_PREFACTOR_FAST_PATHS.load(Ordering::Relaxed);
                done_tx
                    .send((on_lanes, selected_on_lanes, mid - before, after - mid))
                    .unwrap();
            });
            ready_tx.send(()).unwrap();
            let result = done_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("lanes scalar-prefactor contraction deadlocked on global backend");
            handle.join().unwrap();
            result
        });

    assert!(
        delta_lanes > 0,
        "contract_on_lanes must use scalar-prefactor fast path"
    );
    assert!(
        delta_selected > 0,
        "contract_selected_on_lanes must use scalar-prefactor fast path"
    );
    assert_dense_tol(
        on_lanes.get(&Projector::new()).unwrap().data(),
        &expected,
        1e-11,
    );
    assert_dense_tol(
        selected_on_lanes.get(&Projector::new()).unwrap().data(),
        &expected,
        1e-11,
    );
}

#[test]
fn scalar_prefactor_ad_fallback_and_session_admission_parity() {
    // 1. On serial contract, an AD-tracked prefactor must NOT take the scalar-prefactor
    //    fast path (extracting primal floats would silently drop the gradient tape).
    let s0 = DynIndex::new_dyn(2);
    let s1 = s0.prime();
    let state = partition(build_state_tree(std::slice::from_ref(&s0), 2, |x| x));
    let tracked = IdxTensor::from_dense(vec![s0.clone(), s1.clone()], vec![2.0_f64, 0.0, 0.0, 2.0])
        .unwrap()
        .enable_grad()
        .unwrap();
    assert!(tracked.tracks_grad());
    let ad_prefactor = partition(TreeTN::from_tensors(vec![tracked], vec![0]).unwrap());

    let before = serial_fast_paths();
    let out = state
        .contract(&ad_prefactor, &0, truncating(ContractionMethod::Zipup))
        .unwrap();
    let after = serial_fast_paths();
    assert_eq!(
        after, before,
        "AD-tracked prefactor must fall back to contract_local_exact, not drop grad tape"
    );
    let expected = state
        .get(&Projector::new())
        .unwrap()
        .data()
        .to_dense()
        .unwrap()
        .contract_pair(
            &ad_prefactor
                .get(&Projector::new())
                .unwrap()
                .data()
                .to_dense()
                .unwrap(),
        )
        .unwrap();
    assert_dense_tol(out.get(&Projector::new()).unwrap().data(), &expected, 1e-11);

    // 2. On contract_on_lanes, Session admission must still refuse AD-tracked and
    //    non-uniform Diagonal-storage prefactors rather than bypassing admission via
    //    host slices. A uniform diagonal is a scaled Kronecker delta, which the session
    //    contracts into its dense neighbour as an exact identity (#1608).
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial()]).unwrap();
    assert!(
        state
            .contract_on_lanes(
                &ad_prefactor,
                &0,
                truncating(ContractionMethod::Zipup),
                None,
                &mut lanes,
            )
            .is_err(),
        "contract_on_lanes must refuse AD-tracked prefactor"
    );
    let uniform = IdxTensor::from_diag(vec![s0.clone(), s1.clone()], vec![2.0_f64, 2.0]).unwrap();
    assert!(uniform.is_diag());
    let uniform_prefactor = partition(TreeTN::from_tensors(vec![uniform], vec![0]).unwrap());
    let on_lanes = state
        .contract_on_lanes(
            &uniform_prefactor,
            &0,
            truncating(ContractionMethod::Zipup),
            None,
            &mut lanes,
        )
        .unwrap();
    let serial = state
        .contract(&uniform_prefactor, &0, truncating(ContractionMethod::Zipup))
        .unwrap();
    let serial_dense = serial
        .get(&Projector::new())
        .unwrap()
        .data()
        .to_dense()
        .unwrap();
    assert_dense_tol(
        on_lanes.get(&Projector::new()).unwrap().data(),
        &serial_dense,
        1e-12,
    );
    let diag = IdxTensor::from_diag(vec![s0.clone(), s1.clone()], vec![2.0_f64, 3.0]).unwrap();
    assert!(diag.is_diag());
    let diag_prefactor = partition(TreeTN::from_tensors(vec![diag], vec![0]).unwrap());
    let dense_diag_prefactor = partition(
        TreeTN::from_tensors(
            vec![
                IdxTensor::from_dense(vec![s0.clone(), s1.clone()], vec![2.0_f64, 0.0, 0.0, 3.0])
                    .unwrap(),
            ],
            vec![0],
        )
        .unwrap(),
    );
    let on_lanes = state
        .contract_on_lanes(
            &diag_prefactor,
            &0,
            truncating(ContractionMethod::Zipup),
            None,
            &mut lanes,
        )
        .unwrap();
    let dense_reference = state
        .contract(
            &dense_diag_prefactor,
            &0,
            truncating(ContractionMethod::Zipup),
        )
        .unwrap()
        .get(&Projector::new())
        .unwrap()
        .data()
        .to_dense()
        .unwrap();
    assert_dense_tol(
        on_lanes.get(&Projector::new()).unwrap().data(),
        &dense_reference,
        1e-11,
    );

    // 3. Structured session contraction serves Diagonal-storage targets for both identity and
    //    non-identity prefactors, while AD-tracked targets remain refused even on an unscaled node.
    let t_s0 = DynIndex::new_dyn(2);
    let t_s0_out = t_s0.prime();
    let t_s1 = DynIndex::new_dyn(2);
    let t_s1_out = t_s1.prime();
    let t_bond = DynIndex::new_dyn(1);
    let p_unit = DynIndex::new_dyn(1);

    let id_pref = partition(
        TreeTN::from_tensors(
            vec![
                IdxTensor::from_dense(
                    vec![t_s0.clone(), t_s0_out.clone(), p_unit.clone()],
                    vec![2.0_f64, 0.0, 0.0, 2.0],
                )
                .unwrap(),
                IdxTensor::from_dense(
                    vec![t_s1.clone(), t_s1_out.clone(), p_unit.clone()],
                    vec![1.5_f64, 0.0, 0.0, 1.5],
                )
                .unwrap(),
            ],
            vec![0, 1],
        )
        .unwrap(),
    );
    let non_id_pref = partition(
        TreeTN::from_tensors(
            vec![
                IdxTensor::from_dense(
                    vec![t_s0.clone(), t_s0_out, p_unit.clone()],
                    vec![1.0_f64, 0.0, 0.0, -1.0],
                )
                .unwrap(),
                IdxTensor::from_dense(
                    vec![t_s1.clone(), t_s1_out, p_unit],
                    vec![1.0_f64, 0.0, 0.0, 1.0],
                )
                .unwrap(),
            ],
            vec![0, 1],
        )
        .unwrap(),
    );
    let t_node0 =
        IdxTensor::from_dense(vec![t_s0.clone(), t_bond.clone()], vec![1.0_f64, 2.0]).unwrap();
    let t_bond2 = DynIndex::new_dyn(2);
    let t_node0_b2 =
        IdxTensor::from_dense(vec![t_s0, t_bond2.clone()], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    let diag_node1 =
        IdxTensor::from_diag(vec![t_s1.clone(), t_bond2.clone()], vec![3.0_f64, 5.0]).unwrap();
    assert!(diag_node1.is_diag());
    let diag_target =
        partition(TreeTN::from_tensors(vec![t_node0_b2.clone(), diag_node1], vec![0, 1]).unwrap());
    let dense_target = partition(
        TreeTN::from_tensors(
            vec![
                t_node0_b2,
                IdxTensor::from_dense(
                    vec![t_s1.clone(), t_bond2.clone()],
                    vec![3.0_f64, 0.0, 0.0, 5.0],
                )
                .unwrap(),
            ],
            vec![0, 1],
        )
        .unwrap(),
    );

    let ad_node1 = IdxTensor::from_dense(vec![t_s1, t_bond], vec![3.0_f64, 5.0])
        .unwrap()
        .enable_grad()
        .unwrap();
    assert!(ad_node1.tracks_grad());
    let ad_target = partition(TreeTN::from_tensors(vec![t_node0, ad_node1], vec![0, 1]).unwrap());

    for (pref_label, pref_part) in [("identity", &id_pref), ("non-identity", &non_id_pref)] {
        let actual = diag_target
            .contract_on_lanes(
                pref_part,
                &0,
                truncating(ContractionMethod::Zipup),
                None,
                &mut lanes,
            )
            .unwrap();
        let expected = dense_target
            .contract(pref_part, &0, truncating(ContractionMethod::Zipup))
            .unwrap()
            .get(&Projector::new())
            .unwrap()
            .data()
            .to_dense()
            .unwrap();
        assert_dense_tol(
            actual.get(&Projector::new()).unwrap().data(),
            &expected,
            1e-11,
        );

        assert!(
            ad_target
                .contract_on_lanes(
                    pref_part,
                    &0,
                    truncating(ContractionMethod::Zipup),
                    None,
                    &mut lanes,
                )
                .is_err(),
            "contract_on_lanes must still refuse AD-tracked target with {pref_label} prefactor"
        );
    }
}

#[test]
fn scalar_prefactor_preserves_eager_masking_and_reversed_active_in_leg_order() {
    // 1. Eager-masking invariant: 2-node tree where prefactor projects s_out on node 1
    //    with a zero tensor while target is unprojected on s_in. Scaling only node 0 by
    //    0.0 would leave node 1 nonzero outside out.projector(); fast path must decline.
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let s0_out = s0.prime();
    let s1_out = s1.prime();
    let target = partition(build_state_tree(&[s0.clone(), s1.clone()], 2, |x| x));
    let unit = DynIndex::new_dyn(1);
    let p_t0 = IdxTensor::from_dense(vec![s0, s0_out, unit.clone()], vec![1.0_f64, 0.0, 0.0, 1.0])
        .unwrap();
    let p_t1 = IdxTensor::from_dense(vec![s1, s1_out.clone(), unit], vec![0.0_f64, 0.0, 0.0, 0.0])
        .unwrap();
    let p_proj = Projector::from_pairs([(s1_out.clone(), 0)]).unwrap();
    let prefactor = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(
            TreeTN::from_tensors(vec![p_t0, p_t1], vec![0, 1]).unwrap(),
            p_proj.clone(),
        )
        .unwrap(),
    )
    .unwrap();

    let before = serial_fast_paths();
    let out = target
        .contract(&prefactor, &0, exact_bounded(ContractionMethod::Zipup))
        .unwrap();
    let after = serial_fast_paths();
    assert_eq!(
        after, before,
        "must not take scalar-prefactor fast path when self.projector fixes s_out without target fixing s_in"
    );
    let out_patch = out.get(&p_proj).unwrap();
    let node1 = out_patch
        .data()
        .tensor(out_patch.data().node_index(&1).unwrap())
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    assert!(
        node1.iter().all(|&v| v == 0.0),
        "node 1 must be eagerly masked to zero outside projector, got {node1:?}"
    );

    // 2. Reversed leg order [s_out, s_in] (in_first == false) with active_in = Some(0)
    //    and an asymmetric matrix: T(s_out=0, s_in=0) = 3.0, T(s_out=1, s_in=0) = 0.0,
    //    T(s_out=0, s_in=1) = 7.0 (irrelevant because target is projected at s_in = 0).
    let a = DynIndex::new_dyn(2);
    let b = a.prime();
    let proj_a0 = Projector::from_pairs([(a.clone(), 0)]).unwrap();
    let t_state = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(
            build_state_tree(std::slice::from_ref(&a), 1, |x| x),
            proj_a0,
        )
        .unwrap(),
    )
    .unwrap();
    // Column-major for [b (s_out), a (s_in)]:
    // col 0 (a=0): [b=0 -> 3.0, b=1 -> 0.0]
    // col 1 (a=1): [b=0 -> 7.0, b=1 -> 0.0]
    let asym = partition(
        TreeTN::from_tensors(
            vec![IdxTensor::from_dense(vec![b, a], vec![3.0_f64, 0.0, 7.0, 0.0]).unwrap()],
            vec![0],
        )
        .unwrap(),
    );
    let expected = t_state
        .values()
        .next()
        .unwrap()
        .data()
        .to_dense()
        .unwrap()
        .contract_pair(
            &asym
                .get(&Projector::new())
                .unwrap()
                .data()
                .to_dense()
                .unwrap(),
        )
        .unwrap();
    let before = serial_fast_paths();
    let res = t_state
        .contract(&asym, &0, truncating(ContractionMethod::Zipup))
        .unwrap();
    let after = serial_fast_paths();
    assert!(
        after > before,
        "reversed leg order [s_out, s_in] with active_in=Some(0) must take fast path"
    );
    assert_dense_tol(res.get(&Projector::new()).unwrap().data(), &expected, 1e-11);
}

#[test]
fn scalar_prefactor_add_and_mixed_sum_behavior() {
    // 1. Adding a prefactor patch to a full patch with the same site space works via
    //    standard TreeTN addition; adding an operator prefactor (s0, s1) to a state
    //    patch (s0) is refused with SiteIndexMismatch.
    let s0: Vec<_> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let s1: Vec<_> = s0.iter().map(DynIndex::prime).collect();
    let prefactor = partition(build_scalar_identity_tree(
        &s0,
        &s1,
        &[2.0_f64, 1.5],
        0.0,
        false,
    ));
    let state = partition(build_state_tree(&s0, 2, |x| x));
    assert!(matches!(
        prefactor.add(&state),
        Err(PartitionedTreeTNError::SiteIndexMismatch)
    ));

    let full_op = {
        let bond = DynIndex::new_dyn(2);
        let t0 = IdxTensor::from_dense(
            vec![s0[0].clone(), s1[0].clone(), bond.clone()],
            vec![1.0_f64, 2.0, 3.0, 4.0, 0.5, -0.5, 1.5, -1.5],
        )
        .unwrap();
        let t1 = IdxTensor::from_dense(
            vec![s0[1].clone(), s1[1].clone(), bond],
            vec![2.0_f64, 1.0, 0.0, 3.0, -1.0, 0.5, 2.0, 1.0],
        )
        .unwrap();
        partition(TreeTN::from_tensors(vec![t0, t1], vec![0, 1]).unwrap())
    };
    let expected_sum = prefactor
        .get(&Projector::new())
        .unwrap()
        .data()
        .to_dense()
        .unwrap()
        .add(
            &full_op
                .get(&Projector::new())
                .unwrap()
                .data()
                .to_dense()
                .unwrap(),
        )
        .unwrap();
    let added = prefactor.add(&full_op).unwrap();
    assert_dense_tol(
        added.get(&Projector::new()).unwrap().data(),
        &expected_sum,
        1e-11,
    );

    // 2. Mixed call: two contributions to Projector::new() (one genuine (1, 1) prefactor
    //    pair at {x: 0} exercising active_in = Some(0), one D = 2 full pair at {x: 1})
    //    are summed exactly and truncated once.
    let x = DynIndex::new_dyn(2);
    let y = x.prime();
    let z = DynIndex::new_dyn(2);
    let bond = DynIndex::new_dyn(2);
    let left_t0 =
        IdxTensor::from_dense(vec![x.clone(), bond.clone()], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    let left_t1 = IdxTensor::from_dense(vec![bond, z], vec![1.0_f64, 0.5, -0.5, 2.0]).unwrap();
    let left_tree = TreeTN::from_tensors(vec![left_t0, left_t1], vec![0, 1]).unwrap();
    let left = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            left_tree.clone(),
            Projector::from_pairs([(x.clone(), 0)]).unwrap(),
        )
        .unwrap(),
        SubDomainTreeTN::new(left_tree, Projector::from_pairs([(x.clone(), 1)]).unwrap()).unwrap(),
    ])
    .unwrap();

    // Right patch 0: scalar-times-identity on x -> y (masked at x = 0), unit bond.
    let unit = DynIndex::new_dyn(1);
    let r0_t0 = IdxTensor::from_dense(
        vec![x.clone(), y.clone(), unit.clone()],
        vec![3.0_f64, 0.0, 0.0, 0.0],
    )
    .unwrap();
    let r0_t1 = IdxTensor::from_dense(vec![unit], vec![1.0_f64]).unwrap();
    let r0 = SubDomainTreeTN::new(
        TreeTN::from_tensors(vec![r0_t0, r0_t1], vec![0, 1]).unwrap(),
        Projector::from_pairs([(x.clone(), 0)]).unwrap(),
    )
    .unwrap();

    // Right patch 1: D = 2 full patch (masked at x = 1).
    let r_bond = DynIndex::new_dyn(2);
    let r1_t0 = IdxTensor::from_dense(
        vec![x.clone(), y, r_bond.clone()],
        vec![0.0_f64, 1.5, 0.0, -0.5, 0.0, 2.0, 0.0, 0.75],
    )
    .unwrap();
    let r1_t1 = IdxTensor::from_dense(vec![r_bond], vec![1.0_f64, -1.0]).unwrap();
    let r1 = SubDomainTreeTN::new(
        TreeTN::from_tensors(vec![r1_t0, r1_t1], vec![0, 1]).unwrap(),
        Projector::from_pairs([(x, 1)]).unwrap(),
    )
    .unwrap();
    let right = PartitionedTreeTN::from_subdomains(vec![r0, r1]).unwrap();

    let options = exact_bounded(ContractionMethod::Zipup);
    let pairs = left
        .contract_pairs(&right, &0, &options, None, &Default::default())
        .unwrap();
    assert_eq!(pairs.len(), 2);
    let terms: Vec<_> = pairs.iter().map(|(_, _, c)| c).collect();
    let mut expected = SubDomainTreeTN::exact_sum_checked(&terms, SumEngine::Binary).unwrap();
    expected
        .truncate(&0, truncation_options_from_contraction(&options))
        .unwrap();

    let before = serial_fast_paths();
    let result = left
        .contract(
            &right,
            &0,
            PartitionedContractionOptions {
                group_sum: crate::GroupSum::Exact(SumEngine::Binary),
                ..options.into()
            },
        )
        .unwrap();
    let after = serial_fast_paths();
    assert_eq!(
        after - before,
        1,
        "mixed call must take scalar-prefactor fast path for r0 only"
    );
    let out = result.get(&Projector::new()).unwrap();
    assert_eq!(out.max_bond_dim(), 1);
    assert_dense_tol(out.data(), &expected.data().to_dense().unwrap(), 1e-11);
}

#[test]
fn scalar_prefactor_axis_order_and_patch_order_key_parity_with_contract_local_exact() {
    // Node 0 has two site indices [s0_in, s0_keep] plus bond; node 1 has [s1_in] plus bond.
    // Replacing s0_in -> s0_out in place would leave [s0_out, s0_keep] for both operand orders,
    // whereas contract_local_exact produces [s0_keep, s0_out] when target is left and
    // [s0_out, s0_keep] when prefactor is left, changing PatchOrderKey.
    let s0_in = DynIndex::new_dyn(2);
    let s0_keep = DynIndex::new_dyn(2);
    let s1_in = DynIndex::new_dyn(2);
    let s0_out = s0_in.prime();
    let s1_out = s1_in.prime();
    let bond = DynIndex::new_dyn(2);
    let unit = DynIndex::new_dyn(1);

    let t0 = IdxTensor::from_dense(
        vec![s0_in.clone(), s0_keep.clone(), bond.clone()],
        (0..8).map(|i| (i as f64 + 1.0) / 5.0).collect(),
    )
    .unwrap();
    let t1 =
        IdxTensor::from_dense(vec![s1_in.clone(), bond], vec![1.0_f64, -0.5, 0.25, 2.0]).unwrap();
    let target = partition(TreeTN::from_tensors(vec![t0, t1], vec![0, 1]).unwrap());

    let p0 = IdxTensor::from_dense(
        vec![s0_in, s0_out, unit.clone()],
        vec![2.0_f64, 0.0, 0.0, 2.0],
    )
    .unwrap();
    let p1 = IdxTensor::from_dense(
        vec![s1_in, s1_out.clone(), unit],
        vec![-1.5_f64, 0.0, 0.0, -1.5],
    )
    .unwrap();
    let prefactor = partition(TreeTN::from_tensors(vec![p0, p1], vec![0, 1]).unwrap());

    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial()]).unwrap();
    for (a, b, label) in [
        (&target, &prefactor, "target * prefactor"),
        (&prefactor, &target, "prefactor * target"),
    ] {
        let a_data = a.get(&Projector::new()).unwrap().data();
        let b_data = b.get(&Projector::new()).unwrap().data();
        let ref_tree = contraction::contract_local_exact(
            a_data,
            b_data,
            &0,
            contraction::ContractionTopology::PruneScalarSubtrees,
        )
        .unwrap();
        let ref_patch = SubDomainTreeTN::from_treetn(ref_tree).unwrap();

        let serial = a
            .contract(b, &0, exact_bounded(ContractionMethod::Zipup))
            .unwrap();
        let serial_patch = serial.get(&Projector::new()).unwrap();
        assert_eq!(
            serial_patch.data().node_site_indices(&0),
            ref_patch.data().node_site_indices(&0),
            "serial site axis order mismatch for {label}"
        );
        assert_eq!(
            serial_patch.data().node_site_indices(&1),
            ref_patch.data().node_site_indices(&1),
            "serial node 1 site axis order mismatch for {label}"
        );
        // Single-site node 1 ([s1_in, bond]) must rename s1_in -> s1_out in place
        // without transposing [s1_out, bond] -> [bond, s1_out].
        let node1_idx = serial_patch.data().node_index(&1).unwrap();
        assert_eq!(
            serial_patch.data().tensor(node1_idx).unwrap().indices()[0],
            s1_out,
            "single-site node 1 must keep s1_out at axis 0 without bond transpose for {label}"
        );
        assert_eq!(
            serial_patch.patch_order_key(),
            ref_patch.patch_order_key(),
            "serial patch_order_key mismatch for {label}"
        );

        let on_lanes = a
            .contract_on_lanes(
                b,
                &0,
                exact_bounded(ContractionMethod::Zipup),
                None,
                &mut lanes,
            )
            .unwrap();
        let lanes_patch = on_lanes.get(&Projector::new()).unwrap();
        assert_eq!(
            lanes_patch.data().node_site_indices(&0),
            ref_patch.data().node_site_indices(&0),
            "lanes site axis order mismatch for {label}"
        );
        assert_eq!(
            lanes_patch.patch_order_key(),
            ref_patch.patch_order_key(),
            "lanes patch_order_key mismatch for {label}"
        );
    }
}

#[test]
fn scalar_prefactor_non_contract_ops_truncate_refine_to_add_truncated() {
    let s0: Vec<_> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let s1: Vec<_> = s0.iter().map(DynIndex::prime).collect();
    let prefactor = partition(build_scalar_identity_tree(
        &s0,
        &s1,
        &[2.0_f64, -1.5],
        0.0,
        false,
    ));
    let expected_dense = prefactor
        .get(&Projector::new())
        .unwrap()
        .data()
        .to_dense()
        .unwrap();

    // 1. truncate on a (s_in, s_out) prefactor patch
    let mut truncated = prefactor.get(&Projector::new()).unwrap().clone();
    truncated
        .truncate(&0, tensor4all_treetn::TruncationOptions::default())
        .unwrap();
    assert_dense_tol(truncated.data(), &expected_dense, 1e-11);

    // 2. refine_to on a (s_in, s_out) prefactor patch
    let layout = vec![
        Projector::from_pairs([(s0[0].clone(), 0)]).unwrap(),
        Projector::from_pairs([(s0[0].clone(), 1)]).unwrap(),
    ];
    let refined = prefactor.refine_to(&layout).unwrap();
    assert_eq!(refined.len(), 2);
    assert_dense_tol(&refined.to_treetn().unwrap(), &expected_dense, 1e-11);

    // 3. add_truncated of a prefactor patch with itself
    let doubled = prefactor
        .add_truncated(
            &prefactor,
            &0,
            tensor4all_treetn::TruncationOptions::default(),
        )
        .unwrap();
    let expected_doubled = expected_dense.add(&expected_dense).unwrap();
    assert_dense_tol(
        doubled.get(&Projector::new()).unwrap().data(),
        &expected_doubled,
        1e-11,
    );
}
