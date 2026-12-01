//! Scalar-times-identity prefactor patches in `contract`, `contract_selected`,
//! `contract_on_lanes`, and `contract_selected_on_lanes` (#1410 Step 1).

use std::sync::atomic::Ordering;

use hataori_tenferro::TenferroLanes;
use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tensor4all_core::{
    DynIndex, IdxTensor, SvdTruncationPolicy, TensorContractionLike, TensorElement,
};
use tensor4all_treetn::contraction::{self, ContractionMethod, ContractionOptions};
use tensor4all_treetn::{SumEngine, TreeTN};

use super::*;
use crate::subdomain_tree_tn::SCALAR_PREFACTOR_FAST_PATHS;

fn partition(data: TreeTN<IdxTensor, usize>) -> PartitionedTreeTN {
    PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(data).unwrap()).unwrap()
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
) -> TreeTN<IdxTensor, usize> {
    let nodes = inputs.len();
    let bonds: Vec<_> = (1..nodes).map(|_| DynIndex::new_dyn(1)).collect();
    let tensors = (0..nodes)
        .map(|node| {
            let d = inputs[node].dim;
            let mut indices = vec![inputs[node].clone(), outputs[node].clone()];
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
    value: impl Fn(f64) -> T,
) {
    let nodes = node_scalars.len();
    let inputs: Vec<_> = (0..nodes).map(|_| DynIndex::new_dyn(2)).collect();
    // Same logical IDs at different prime levels must remain output legs.
    let outputs: Vec<_> = inputs.iter().map(DynIndex::prime).collect();
    let state = build_state_tree(&inputs, 2, &value);
    let prefactor = build_scalar_identity_tree(&inputs, &outputs, node_scalars, zero);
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
                let before = SCALAR_PREFACTOR_FAST_PATHS.load(Ordering::Relaxed);
                let result = if selected {
                    a.contract_selected(b, &0, truncating(method), &[Projector::new()])
                } else {
                    a.contract(b, &0, truncating(method))
                }
                .unwrap();
                let after = SCALAR_PREFACTOR_FAST_PATHS.load(Ordering::Relaxed);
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
    // f64
    check_scalar_prefactor_contract(&[2.5_f64, -1.5, 0.5], 0.0_f64, 1e-11, |x| x);
    // f32
    check_scalar_prefactor_contract(&[2.5_f32, -1.5, 0.5], 0.0_f32, 1e-5, |x| x as f32);
    // Complex64: complex scalar x complex patch
    check_scalar_prefactor_contract(
        &[
            Complex64::new(1.5, -0.5),
            Complex64::new(-2.0, 0.25),
            Complex64::new(0.5, 1.0),
        ],
        Complex64::new(0.0, 0.0),
        1e-11,
        |x| Complex64::new(x, 0.2 * x),
    );
    // Complex64: complex scalar x real-valued patch
    check_scalar_prefactor_contract(
        &[
            Complex64::new(0.0, 2.0),
            Complex64::new(1.0, -1.0),
            Complex64::new(0.5, 0.0),
        ],
        Complex64::new(0.0, 0.0),
        1e-11,
        |x| Complex64::new(x, 0.0),
    );
    // Complex64: real scalar x complex-valued patch
    check_scalar_prefactor_contract(
        &[
            Complex64::new(-3.0, 0.0),
            Complex64::new(0.5, 0.0),
            Complex64::new(2.0, 0.0),
        ],
        Complex64::new(0.0, 0.0),
        1e-11,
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
    ));
    let p2 = partition(build_scalar_identity_tree(
        &s1,
        &s2,
        &[-0.5_f64, 3.0, 1.0],
        0.0,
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

    let before = SCALAR_PREFACTOR_FAST_PATHS.load(Ordering::Relaxed);
    let p12 = p1
        .contract(&p2, &0, truncating(ContractionMethod::Zipup))
        .unwrap();
    let mid = SCALAR_PREFACTOR_FAST_PATHS.load(Ordering::Relaxed);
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
        .contract(&p12, &0, truncating(ContractionMethod::Zipup))
        .unwrap();
    let after = SCALAR_PREFACTOR_FAST_PATHS.load(Ordering::Relaxed);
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
    let before = SCALAR_PREFACTOR_FAST_PATHS.load(Ordering::Relaxed);
    let _ = state
        .contract(&non_id, &0, truncating(ContractionMethod::Zipup))
        .unwrap();
    let after = SCALAR_PREFACTOR_FAST_PATHS.load(Ordering::Relaxed);
    assert_eq!(
        after, before,
        "non-identity unit-bond patch must not take scalar-prefactor fast path"
    );

    // Nonunit (D > 1) pairs must stay bit-identical to direct TreeTN contraction.
    let product = BlockProduct::new(None, 1.0);
    let options = truncating(ContractionMethod::Zipup);
    let pairs = product
        .a
        .contract_pairs(&product.b, &0, &options, None)
        .unwrap();
    for (a, b, c) in pairs {
        assert!(a.max_bond_dim() > 1 && b.max_bond_dim() > 1);
        let expected = contraction::contract(a.data(), b.data(), &0, options.clone()).unwrap();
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
    ));
    let options = truncating(ContractionMethod::Zipup);
    let serial = state.contract(&prefactor, &0, options.clone()).unwrap();

    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let before = SCALAR_PREFACTOR_FAST_PATHS.load(Ordering::Relaxed);
    let on_lanes = state
        .contract_on_lanes(&prefactor, &0, options.clone(), None, &mut lanes)
        .unwrap();
    let mid = SCALAR_PREFACTOR_FAST_PATHS.load(Ordering::Relaxed);
    assert!(
        mid > before,
        "contract_on_lanes must use scalar-prefactor fast path"
    );

    let selected_on_lanes = state
        .contract_selected_on_lanes(
            &prefactor,
            &0,
            options,
            &[Projector::new()],
            None,
            &mut lanes,
        )
        .unwrap();
    let after = SCALAR_PREFACTOR_FAST_PATHS.load(Ordering::Relaxed);
    assert!(
        after > mid,
        "contract_selected_on_lanes must use scalar-prefactor fast path"
    );

    let expected = serial
        .get(&Projector::new())
        .unwrap()
        .data()
        .to_dense()
        .unwrap();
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
fn scalar_prefactor_add_and_mixed_sum_behavior() {
    // Prefactor patches are ordinary SubDomainTreeTN values, so `add` with a full
    // patch sharing the same site space works via standard TreeTN addition.
    let s0: Vec<_> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let s1: Vec<_> = s0.iter().map(DynIndex::prime).collect();
    let prefactor = partition(build_scalar_identity_tree(&s0, &s1, &[2.0_f64, 1.5], 0.0));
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

    // Mixed call: two contributions to the same output projector (one prefactor pair,
    // one D > 1 pair) are summed exactly and truncated once.
    let mid = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);
    let y = x.prime();
    let bond = DynIndex::new_dyn(2);
    let left_t0 = IdxTensor::from_dense(
        vec![mid.clone(), x.clone(), bond.clone()],
        vec![1.0_f64, 2.0, 3.0, 4.0, 2.0, 1.0, 4.0, 3.0],
    )
    .unwrap();
    let left_t1 = IdxTensor::from_dense(
        vec![bond.clone(), DynIndex::new_dyn(2)],
        vec![1.0_f64, 0.5, -0.5, 2.0],
    )
    .unwrap();
    let left_tree = TreeTN::from_tensors(vec![left_t0, left_t1], vec![0, 1]).unwrap();
    let left = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            left_tree.clone(),
            Projector::from_pairs([(mid.clone(), 0)]).unwrap(),
        )
        .unwrap(),
        SubDomainTreeTN::new(
            left_tree,
            Projector::from_pairs([(mid.clone(), 1)]).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap();

    // Right patch 0: scalar-times-identity on x -> y (masked at mid = 0).
    let unit = DynIndex::new_dyn(1);
    let r0_t0 = IdxTensor::from_dense(
        vec![mid.clone(), x.clone(), y.clone(), unit.clone()],
        vec![
            3.0_f64, 0.0, 0.0, 0.0, // y=0, x=0: mid=0 -> 3.0; y=0, x=1: 0
            0.0, 0.0, 3.0, 0.0, // y=1, x=0: 0; y=1, x=1: mid=0 -> 3.0
        ],
    )
    .unwrap();
    let r0_t1 = IdxTensor::from_dense(vec![unit], vec![1.0_f64]).unwrap();
    let r0 = SubDomainTreeTN::new(
        TreeTN::from_tensors(vec![r0_t0, r0_t1], vec![0, 1]).unwrap(),
        Projector::from_pairs([(mid.clone(), 0)]).unwrap(),
    )
    .unwrap();

    // Right patch 1: D = 2 full patch (masked at mid = 1).
    let r_bond = DynIndex::new_dyn(2);
    let r1_t0 = IdxTensor::from_dense(
        vec![mid.clone(), x, y, r_bond.clone()],
        (0..16).map(|i| (i as f64 + 1.0) / 5.0).collect(),
    )
    .unwrap();
    let r1_t1 = IdxTensor::from_dense(vec![r_bond], vec![1.0_f64, -1.0]).unwrap();
    let r1 = SubDomainTreeTN::new(
        TreeTN::from_tensors(vec![r1_t0, r1_t1], vec![0, 1]).unwrap(),
        Projector::from_pairs([(mid, 1)]).unwrap(),
    )
    .unwrap();
    let right = PartitionedTreeTN::from_subdomains(vec![r0, r1]).unwrap();

    let opts = PartitionedContractionOptions {
        sum_engine: SumEngine::Binary,
        ..truncating(ContractionMethod::Zipup).into()
    };
    let result = left.contract(&right, &0, opts).unwrap();
    let out = result.get(&Projector::new()).unwrap();
    // Truncated once to max_bond_dim = 1 after summing both contributions.
    assert_eq!(out.max_bond_dim(), 1);
}
