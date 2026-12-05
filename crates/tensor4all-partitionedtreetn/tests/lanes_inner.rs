//! Integration tests for `PartitionedTreeTN::inner_on_lanes` (#1575).

use std::sync::mpsc;
use std::time::Duration;

use hataori_tenferro::TenferroLanes;
use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tensor4all_core::{AnyScalar, DynIndex, IdxTensor, IdxTensorError};
use tensor4all_partitionedtreetn::{
    DerivationKind, DerivedRegion, DerivedTag, PartitionedTreeTN, PartitionedTreeTNError,
    Projector, SubDomainTreeTN,
};
use tensor4all_tensorbackend::with_default_backend;
use tensor4all_treetn::TreeTN;

fn make_lanes(count: usize) -> TenferroLanes {
    TenferroLanes::new((0..count).map(|_| CpuEngine::serial()).collect()).unwrap()
}

fn assert_scalar_bit_identical(left: &AnyScalar, right: &AnyScalar) {
    assert_eq!(left, right);
    assert_eq!(left.real().to_bits(), right.real().to_bits());
    assert_eq!(left.imag().to_bits(), right.imag().to_bits());
}

fn assert_scalar_close(expected: &AnyScalar, actual: &AnyScalar, tol: f64) {
    assert!(
        (expected.real() - actual.real()).abs() <= tol,
        "real part mismatch: expected {:?}, got {:?}",
        expected,
        actual
    );
    assert!(
        (expected.imag() - actual.imag()).abs() <= tol,
        "imag part mismatch: expected {:?}, got {:?}",
        expected,
        actual
    );
}

fn make_chain_tree_f64(
    s0: &DynIndex,
    s1: &DynIndex,
    bond: &DynIndex,
    t0: Vec<f64>,
    t1: Vec<f64>,
) -> TreeTN<IdxTensor, usize> {
    TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0.clone(), bond.clone()], t0).unwrap(),
            IdxTensor::from_dense(vec![bond.clone(), s1.clone()], t1).unwrap(),
        ],
        vec![0usize, 1usize],
    )
    .unwrap()
}

fn make_chain_tree_f32(
    s0: &DynIndex,
    s1: &DynIndex,
    bond: &DynIndex,
    t0: Vec<f32>,
    t1: Vec<f32>,
) -> TreeTN<IdxTensor, usize> {
    TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0.clone(), bond.clone()], t0).unwrap(),
            IdxTensor::from_dense(vec![bond.clone(), s1.clone()], t1).unwrap(),
        ],
        vec![0usize, 1usize],
    )
    .unwrap()
}

fn make_chain_tree_c64(
    s0: &DynIndex,
    s1: &DynIndex,
    bond: &DynIndex,
    t0: Vec<Complex64>,
    t1: Vec<Complex64>,
) -> TreeTN<IdxTensor, usize> {
    TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0.clone(), bond.clone()], t0).unwrap(),
            IdxTensor::from_dense(vec![bond.clone(), s1.clone()], t1).unwrap(),
        ],
        vec![0usize, 1usize],
    )
    .unwrap()
}

fn make_chain_tree_c32(
    s0: &DynIndex,
    s1: &DynIndex,
    bond: &DynIndex,
    t0: Vec<Complex32>,
    t1: Vec<Complex32>,
) -> TreeTN<IdxTensor, usize> {
    TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0.clone(), bond.clone()], t0).unwrap(),
            IdxTensor::from_dense(vec![bond.clone(), s1.clone()], t1).unwrap(),
        ],
        vec![0usize, 1usize],
    )
    .unwrap()
}

#[test]
fn inner_on_lanes_matches_serial_and_is_bit_identical_across_lane_counts_f64() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let b_l = DynIndex::new_dyn(2);
    let b_r = DynIndex::new_dyn(2);

    let t_l0 = make_chain_tree_f64(
        &s0,
        &s1,
        &b_l,
        vec![1.25, -0.5, 0.75, 2.0],
        vec![0.5, 1.5, -1.0, 0.25],
    );
    let t_l1 = make_chain_tree_f64(
        &s0,
        &s1,
        &b_l,
        vec![-0.75, 1.5, 0.25, -1.25],
        vec![1.0, -0.5, 0.75, 2.5],
    );
    let t_r0 = make_chain_tree_f64(
        &s0,
        &s1,
        &b_r,
        vec![0.5, 1.25, -1.5, 0.75],
        vec![2.0, -0.25, 0.5, 1.0],
    );
    let t_r1 = make_chain_tree_f64(
        &s0,
        &s1,
        &b_r,
        vec![1.75, -0.25, 0.5, 1.0],
        vec![-0.5, 1.25, 0.75, -1.5],
    );

    // Insert in non-canonical order to verify canonical summation order.
    let left = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(t_l1, Projector::from_pairs([(s0.clone(), 1)]).unwrap()).unwrap(),
        SubDomainTreeTN::new(t_l0, Projector::from_pairs([(s0.clone(), 0)]).unwrap()).unwrap(),
    ])
    .unwrap();
    let right = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(t_r0, Projector::from_pairs([(s0.clone(), 0)]).unwrap()).unwrap(),
        SubDomainTreeTN::new(t_r1, Projector::from_pairs([(s0.clone(), 1)]).unwrap()).unwrap(),
    ])
    .unwrap();

    let serial = left.inner(&right).unwrap();
    let mut lanes1 = make_lanes(1);
    let mut lanes2 = make_lanes(2);
    let mut lanes4 = make_lanes(4);

    let r1 = left.inner_on_lanes(&right, &mut lanes1).unwrap();
    let r2 = left.inner_on_lanes(&right, &mut lanes2).unwrap();
    let r4 = left.inner_on_lanes(&right, &mut lanes4).unwrap();

    assert_scalar_bit_identical(&r1, &r2);
    assert_scalar_bit_identical(&r1, &r4);
    assert_scalar_close(&serial, &r1, 1.0e-12);
}

#[test]
fn inner_on_lanes_overlapping_refinement_and_all_scalar_types() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let b_l = DynIndex::new_dyn(2);
    let b_r = DynIndex::new_dyn(2);

    // f64: left split on s0, right split on s1 -> forces common refinement.
    let l_f64 = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            make_chain_tree_f64(
                &s0,
                &s1,
                &b_l,
                vec![1.0, 2.0, -1.0, 0.5],
                vec![0.5, -1.5, 2.0, 1.0],
            ),
            Projector::from_pairs([(s0.clone(), 0)]).unwrap(),
        )
        .unwrap(),
        SubDomainTreeTN::new(
            make_chain_tree_f64(
                &s0,
                &s1,
                &b_l,
                vec![-0.5, 1.5, 0.25, 2.0],
                vec![1.25, 0.75, -0.5, 1.5],
            ),
            Projector::from_pairs([(s0.clone(), 1)]).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap();
    let r_f64 = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            make_chain_tree_f64(
                &s0,
                &s1,
                &b_r,
                vec![0.25, -1.0, 1.5, 0.75],
                vec![1.0, 0.5, -1.25, 2.0],
            ),
            Projector::from_pairs([(s1.clone(), 0)]).unwrap(),
        )
        .unwrap(),
        SubDomainTreeTN::new(
            make_chain_tree_f64(
                &s0,
                &s1,
                &b_r,
                vec![1.5, 0.5, -0.75, 1.25],
                vec![-1.0, 2.0, 0.5, -0.25],
            ),
            Projector::from_pairs([(s1.clone(), 1)]).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap();

    // f32
    let l_f32 = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            make_chain_tree_f32(
                &s0,
                &s1,
                &b_l,
                vec![1.0, 2.0, -1.0, 0.5],
                vec![0.5, -1.5, 2.0, 1.0],
            ),
            Projector::from_pairs([(s0.clone(), 0)]).unwrap(),
        )
        .unwrap(),
        SubDomainTreeTN::new(
            make_chain_tree_f32(
                &s0,
                &s1,
                &b_l,
                vec![-0.5, 1.5, 0.25, 2.0],
                vec![1.25, 0.75, -0.5, 1.5],
            ),
            Projector::from_pairs([(s0.clone(), 1)]).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap();
    let r_f32 = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            make_chain_tree_f32(
                &s0,
                &s1,
                &b_r,
                vec![0.25, -1.0, 1.5, 0.75],
                vec![1.0, 0.5, -1.25, 2.0],
            ),
            Projector::from_pairs([(s1.clone(), 0)]).unwrap(),
        )
        .unwrap(),
        SubDomainTreeTN::new(
            make_chain_tree_f32(
                &s0,
                &s1,
                &b_r,
                vec![1.5, 0.5, -0.75, 1.25],
                vec![-1.0, 2.0, 0.5, -0.25],
            ),
            Projector::from_pairs([(s1.clone(), 1)]).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap();

    // Complex64 (verifies conjugation / sesquilinearity)
    let c64 = Complex64::new;
    let l_c64 = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            make_chain_tree_c64(
                &s0,
                &s1,
                &b_l,
                vec![
                    c64(1.0, 0.5),
                    c64(-0.5, 1.0),
                    c64(0.25, -0.75),
                    c64(2.0, 0.25),
                ],
                vec![
                    c64(0.5, -0.25),
                    c64(1.0, 0.75),
                    c64(-1.0, 0.5),
                    c64(0.75, -1.0),
                ],
            ),
            Projector::from_pairs([(s0.clone(), 0)]).unwrap(),
        )
        .unwrap(),
        SubDomainTreeTN::new(
            make_chain_tree_c64(
                &s0,
                &s1,
                &b_l,
                vec![
                    c64(-0.5, 0.25),
                    c64(1.25, -0.5),
                    c64(0.75, 1.0),
                    c64(-1.0, -0.25),
                ],
                vec![
                    c64(1.5, 0.5),
                    c64(-0.75, 1.25),
                    c64(0.25, -0.5),
                    c64(1.0, 0.25),
                ],
            ),
            Projector::from_pairs([(s0.clone(), 1)]).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap();
    let r_c64 = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            make_chain_tree_c64(
                &s0,
                &s1,
                &b_r,
                vec![
                    c64(0.5, -1.0),
                    c64(1.0, 0.25),
                    c64(-0.75, 0.5),
                    c64(0.25, 1.5),
                ],
                vec![
                    c64(-0.25, 0.75),
                    c64(0.5, -0.5),
                    c64(1.25, 0.25),
                    c64(-1.0, 0.5),
                ],
            ),
            Projector::from_pairs([(s1.clone(), 0)]).unwrap(),
        )
        .unwrap(),
        SubDomainTreeTN::new(
            make_chain_tree_c64(
                &s0,
                &s1,
                &b_r,
                vec![
                    c64(1.25, 0.5),
                    c64(-0.5, -0.75),
                    c64(0.5, 1.0),
                    c64(1.0, -0.25),
                ],
                vec![
                    c64(0.75, -0.25),
                    c64(-1.0, 0.5),
                    c64(0.5, 1.25),
                    c64(0.25, -0.75),
                ],
            ),
            Projector::from_pairs([(s1.clone(), 1)]).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap();

    // Complex32
    let c32 = Complex32::new;
    let l_c32 = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            make_chain_tree_c32(
                &s0,
                &s1,
                &b_l,
                vec![
                    c32(1.0, 0.5),
                    c32(-0.5, 1.0),
                    c32(0.25, -0.75),
                    c32(2.0, 0.25),
                ],
                vec![
                    c32(0.5, -0.25),
                    c32(1.0, 0.75),
                    c32(-1.0, 0.5),
                    c32(0.75, -1.0),
                ],
            ),
            Projector::from_pairs([(s0.clone(), 0)]).unwrap(),
        )
        .unwrap(),
        SubDomainTreeTN::new(
            make_chain_tree_c32(
                &s0,
                &s1,
                &b_l,
                vec![
                    c32(-0.5, 0.25),
                    c32(1.25, -0.5),
                    c32(0.75, 1.0),
                    c32(-1.0, -0.25),
                ],
                vec![
                    c32(1.5, 0.5),
                    c32(-0.75, 1.25),
                    c32(0.25, -0.5),
                    c32(1.0, 0.25),
                ],
            ),
            Projector::from_pairs([(s0.clone(), 1)]).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap();
    let r_c32 = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            make_chain_tree_c32(
                &s0,
                &s1,
                &b_r,
                vec![
                    c32(0.5, -1.0),
                    c32(1.0, 0.25),
                    c32(-0.75, 0.5),
                    c32(0.25, 1.5),
                ],
                vec![
                    c32(-0.25, 0.75),
                    c32(0.5, -0.5),
                    c32(1.25, 0.25),
                    c32(-1.0, 0.5),
                ],
            ),
            Projector::from_pairs([(s1.clone(), 0)]).unwrap(),
        )
        .unwrap(),
        SubDomainTreeTN::new(
            make_chain_tree_c32(
                &s0,
                &s1,
                &b_r,
                vec![
                    c32(1.25, 0.5),
                    c32(-0.5, -0.75),
                    c32(0.5, 1.0),
                    c32(1.0, -0.25),
                ],
                vec![
                    c32(0.75, -0.25),
                    c32(-1.0, 0.5),
                    c32(0.5, 1.25),
                    c32(0.25, -0.75),
                ],
            ),
            Projector::from_pairs([(s1.clone(), 1)]).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap();

    let mut lanes1 = make_lanes(1);
    let mut lanes2 = make_lanes(2);
    let mut lanes4 = make_lanes(4);

    // f64
    let s_f64 = l_f64.inner(&r_f64).unwrap();
    let a1 = l_f64.inner_on_lanes(&r_f64, &mut lanes1).unwrap();
    let a2 = l_f64.inner_on_lanes(&r_f64, &mut lanes2).unwrap();
    let a4 = l_f64.inner_on_lanes(&r_f64, &mut lanes4).unwrap();
    assert_scalar_bit_identical(&a1, &a2);
    assert_scalar_bit_identical(&a1, &a4);
    assert_scalar_close(&s_f64, &a1, 1.0e-12);

    // f32
    let s_f32 = l_f32.inner(&r_f32).unwrap();
    let b1 = l_f32.inner_on_lanes(&r_f32, &mut lanes1).unwrap();
    let b2 = l_f32.inner_on_lanes(&r_f32, &mut lanes2).unwrap();
    let b4 = l_f32.inner_on_lanes(&r_f32, &mut lanes4).unwrap();
    assert_scalar_bit_identical(&b1, &b2);
    assert_scalar_bit_identical(&b1, &b4);
    assert_scalar_close(&s_f32, &b1, 1.0e-5);

    // Complex64 + sesquilinearity
    let s_c64 = l_c64.inner(&r_c64).unwrap();
    let c1 = l_c64.inner_on_lanes(&r_c64, &mut lanes1).unwrap();
    let c2 = l_c64.inner_on_lanes(&r_c64, &mut lanes2).unwrap();
    let c4 = l_c64.inner_on_lanes(&r_c64, &mut lanes4).unwrap();
    assert_scalar_bit_identical(&c1, &c2);
    assert_scalar_bit_identical(&c1, &c4);
    assert_scalar_close(&s_c64, &c1, 1.0e-12);
    let rev_c64 = r_c64.inner_on_lanes(&l_c64, &mut lanes2).unwrap();
    assert!((c1.real() - rev_c64.real()).abs() < 1.0e-12);
    assert!((c1.imag() + rev_c64.imag()).abs() < 1.0e-12);

    // Complex32 + sesquilinearity
    let s_c32 = l_c32.inner(&r_c32).unwrap();
    let d1 = l_c32.inner_on_lanes(&r_c32, &mut lanes1).unwrap();
    let d2 = l_c32.inner_on_lanes(&r_c32, &mut lanes2).unwrap();
    let d4 = l_c32.inner_on_lanes(&r_c32, &mut lanes4).unwrap();
    assert_scalar_bit_identical(&d1, &d2);
    assert_scalar_bit_identical(&d1, &d4);
    assert_scalar_close(&s_c32, &d1, 1.0e-5);
    let rev_c32 = r_c32.inner_on_lanes(&l_c32, &mut lanes2).unwrap();
    assert!((d1.real() - rev_c32.real()).abs() < 1.0e-5);
    assert!((d1.imag() + rev_c32.imag()).abs() < 1.0e-5);
}

#[test]
fn inner_on_lanes_disjoint_partitions_return_exact_zero() {
    let s0 = DynIndex::new_dyn(2);
    let t_real = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(vec![s0.clone()], vec![3.0_f64, 4.0]).unwrap()],
        vec![0usize],
    )
    .unwrap();
    let left_real = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(
            t_real.clone(),
            Projector::from_pairs([(s0.clone(), 0)]).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    let right_real = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(t_real, Projector::from_pairs([(s0.clone(), 1)]).unwrap()).unwrap(),
    )
    .unwrap();

    let mut lanes = make_lanes(2);
    let got_real = left_real.inner_on_lanes(&right_real, &mut lanes).unwrap();
    assert_scalar_bit_identical(&got_real, &AnyScalar::new_real(0.0));

    let t_complex = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(
            vec![s0.clone()],
            vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -4.0)],
        )
        .unwrap()],
        vec![0usize],
    )
    .unwrap();
    let left_complex = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(
            t_complex.clone(),
            Projector::from_pairs([(s0.clone(), 0)]).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    let right_complex = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(t_complex, Projector::from_pairs([(s0, 1)]).unwrap()).unwrap(),
    )
    .unwrap();
    let got_complex = left_complex
        .inner_on_lanes(&right_complex, &mut lanes)
        .unwrap();
    assert_scalar_bit_identical(&got_complex, &AnyScalar::new_complex(0.0, 0.0));
}

#[test]
fn inner_on_lanes_refuses_derived_regions_on_both_operands() {
    let s0 = DynIndex::new_dyn(2);
    let tree = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(vec![s0.clone()], vec![3.0_f64, 4.0]).unwrap()],
        vec![0usize],
    )
    .unwrap();
    let p0 = Projector::from_pairs([(s0.clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(s0, 1)]).unwrap();
    let base =
        PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(tree, p0.clone()).unwrap()).unwrap();
    let derived = base
        .clone()
        .with_derived_regions(vec![DerivedRegion {
            target: p1.clone(),
            sources: vec![p0],
            tag: DerivedTag(7),
            tag_name: "mirror".to_string(),
            kind: DerivationKind::Exact,
        }])
        .unwrap();

    for count in [1usize, 2, 4] {
        let mut lanes = make_lanes(count);
        let err_left = derived.inner_on_lanes(&base, &mut lanes).unwrap_err();
        assert!(
            matches!(
                err_left,
                PartitionedTreeTNError::DerivedRegion {
                    ref projector,
                    tag: DerivedTag(7),
                    ref tag_name,
                    kind: DerivationKind::Exact,
                } if projector == &p1 && tag_name == "mirror"
            ),
            "expected DerivedRegion on self, got {err_left:?}"
        );

        let err_right = base.inner_on_lanes(&derived, &mut lanes).unwrap_err();
        assert!(
            matches!(
                err_right,
                PartitionedTreeTNError::DerivedRegion {
                    ref projector,
                    tag: DerivedTag(7),
                    ref tag_name,
                    kind: DerivationKind::Exact,
                } if projector == &p1 && tag_name == "mirror"
            ),
            "expected DerivedRegion on other, got {err_right:?}"
        );
    }
}

#[test]
fn inner_on_lanes_validation_errors_match_serial() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let tree_f64 = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(vec![s0.clone()], vec![1.0_f64, 2.0]).unwrap()],
        vec![0usize],
    )
    .unwrap();
    let tree_f32 = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(vec![s0.clone()], vec![1.0_f32, 2.0]).unwrap()],
        vec![0usize],
    )
    .unwrap();
    let tree_other_site = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(vec![s1.clone()], vec![1.0_f64, 2.0]).unwrap()],
        vec![0usize],
    )
    .unwrap();

    let p_f64 = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(tree_f64, Projector::from_pairs([(s0.clone(), 0)]).unwrap()).unwrap(),
    )
    .unwrap();
    let p_f32 = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(tree_f32, Projector::from_pairs([(s0, 0)]).unwrap()).unwrap(),
    )
    .unwrap();
    let p_other_site = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(tree_other_site, Projector::from_pairs([(s1, 0)]).unwrap()).unwrap(),
    )
    .unwrap();
    let empty: PartitionedTreeTN<usize> = PartitionedTreeTN::new();

    let mut lanes = make_lanes(2);
    assert!(matches!(
        empty.inner_on_lanes(&p_f64, &mut lanes),
        Err(PartitionedTreeTNError::Empty)
    ));
    assert!(matches!(
        p_f64.inner_on_lanes(&empty, &mut lanes),
        Err(PartitionedTreeTNError::Empty)
    ));
    assert!(matches!(
        p_f64.inner_on_lanes(&p_f32, &mut lanes),
        Err(PartitionedTreeTNError::DTypeMismatch { .. })
    ));
    assert!(matches!(
        p_f64.inner_on_lanes(&p_other_site, &mut lanes),
        Err(PartitionedTreeTNError::SiteIndexMismatch)
    ));
}

#[test]
fn inner_on_lanes_never_enters_process_global_backend() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let b_l = DynIndex::new_dyn(2);
    let b_r = DynIndex::new_dyn(2);

    // f64 (overlapping layout -> exercises refine_to_on_lanes + inner_patchwise_on_lanes)
    let l_f64 = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            make_chain_tree_f64(
                &s0,
                &s1,
                &b_l,
                vec![1.0, 2.0, -1.0, 0.5],
                vec![0.5, -1.5, 2.0, 1.0],
            ),
            Projector::from_pairs([(s0.clone(), 0)]).unwrap(),
        )
        .unwrap(),
        SubDomainTreeTN::new(
            make_chain_tree_f64(
                &s0,
                &s1,
                &b_l,
                vec![-0.5, 1.5, 0.25, 2.0],
                vec![1.25, 0.75, -0.5, 1.5],
            ),
            Projector::from_pairs([(s0.clone(), 1)]).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap();
    let r_f64 = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            make_chain_tree_f64(
                &s0,
                &s1,
                &b_r,
                vec![0.25, -1.0, 1.5, 0.75],
                vec![1.0, 0.5, -1.25, 2.0],
            ),
            Projector::from_pairs([(s1.clone(), 0)]).unwrap(),
        )
        .unwrap(),
        SubDomainTreeTN::new(
            make_chain_tree_f64(
                &s0,
                &s1,
                &b_r,
                vec![1.5, 0.5, -0.75, 1.25],
                vec![-1.0, 2.0, 0.5, -0.25],
            ),
            Projector::from_pairs([(s1.clone(), 1)]).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap();

    // f32 (matching layout)
    let l_f32 = PartitionedTreeTN::from_subdomains(vec![SubDomainTreeTN::new(
        make_chain_tree_f32(
            &s0,
            &s1,
            &b_l,
            vec![1.0, 2.0, -1.0, 0.5],
            vec![0.5, -1.5, 2.0, 1.0],
        ),
        Projector::from_pairs([(s0.clone(), 0)]).unwrap(),
    )
    .unwrap()])
    .unwrap();
    let r_f32 = PartitionedTreeTN::from_subdomains(vec![SubDomainTreeTN::new(
        make_chain_tree_f32(
            &s0,
            &s1,
            &b_r,
            vec![0.25, -1.0, 1.5, 0.75],
            vec![1.0, 0.5, -1.25, 2.0],
        ),
        Projector::from_pairs([(s0.clone(), 0)]).unwrap(),
    )
    .unwrap()])
    .unwrap();

    // Complex64 (matching layout)
    let c64 = Complex64::new;
    let l_c64 = PartitionedTreeTN::from_subdomains(vec![SubDomainTreeTN::new(
        make_chain_tree_c64(
            &s0,
            &s1,
            &b_l,
            vec![
                c64(1.0, 0.5),
                c64(-0.5, 1.0),
                c64(0.25, -0.75),
                c64(2.0, 0.25),
            ],
            vec![
                c64(0.5, -0.25),
                c64(1.0, 0.75),
                c64(-1.0, 0.5),
                c64(0.75, -1.0),
            ],
        ),
        Projector::from_pairs([(s0.clone(), 0)]).unwrap(),
    )
    .unwrap()])
    .unwrap();
    let r_c64 = PartitionedTreeTN::from_subdomains(vec![SubDomainTreeTN::new(
        make_chain_tree_c64(
            &s0,
            &s1,
            &b_r,
            vec![
                c64(0.5, -1.0),
                c64(1.0, 0.25),
                c64(-0.75, 0.5),
                c64(0.25, 1.5),
            ],
            vec![
                c64(-0.25, 0.75),
                c64(0.5, -0.5),
                c64(1.25, 0.25),
                c64(-1.0, 0.5),
            ],
        ),
        Projector::from_pairs([(s0.clone(), 0)]).unwrap(),
    )
    .unwrap()])
    .unwrap();

    // Complex32 (matching layout)
    let c32 = Complex32::new;
    let l_c32 = PartitionedTreeTN::from_subdomains(vec![SubDomainTreeTN::new(
        make_chain_tree_c32(
            &s0,
            &s1,
            &b_l,
            vec![
                c32(1.0, 0.5),
                c32(-0.5, 1.0),
                c32(0.25, -0.75),
                c32(2.0, 0.25),
            ],
            vec![
                c32(0.5, -0.25),
                c32(1.0, 0.75),
                c32(-1.0, 0.5),
                c32(0.75, -1.0),
            ],
        ),
        Projector::from_pairs([(s0.clone(), 0)]).unwrap(),
    )
    .unwrap()])
    .unwrap();
    let r_c32 = PartitionedTreeTN::from_subdomains(vec![SubDomainTreeTN::new(
        make_chain_tree_c32(
            &s0,
            &s1,
            &b_r,
            vec![
                c32(0.5, -1.0),
                c32(1.0, 0.25),
                c32(-0.75, 0.5),
                c32(0.25, 1.5),
            ],
            vec![
                c32(-0.25, 0.75),
                c32(0.5, -0.5),
                c32(1.25, 0.25),
                c32(-1.0, 0.5),
            ],
        ),
        Projector::from_pairs([(s0.clone(), 0)]).unwrap(),
    )
    .unwrap()])
    .unwrap();

    let expected_f64 = l_f64.inner(&r_f64).unwrap();
    let expected_f32 = l_f32.inner(&r_f32).unwrap();
    let expected_c64 = l_c64.inner(&r_c64).unwrap();
    let expected_c32 = l_c32.inner(&r_c32).unwrap();

    let (locked_tx, locked_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let holder = std::thread::spawn(move || {
        with_default_backend(|_global| {
            let _ = locked_tx.send(());
            let _ = release_rx.recv();
        });
    });

    locked_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("timed out acquiring process-global default backend lock");

    let (done_tx, done_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let mut lanes = make_lanes(2);
        let got_f64 = l_f64.inner_on_lanes(&r_f64, &mut lanes).unwrap();
        let got_f32 = l_f32.inner_on_lanes(&r_f32, &mut lanes).unwrap();
        let got_c64 = l_c64.inner_on_lanes(&r_c64, &mut lanes).unwrap();
        let got_c32 = l_c32.inner_on_lanes(&r_c32, &mut lanes).unwrap();
        let _ = done_tx.send((got_f64, got_f32, got_c64, got_c32));
    });

    let result = done_rx.recv_timeout(Duration::from_secs(5));
    let _ = release_tx.send(());
    holder.join().expect("backend holder thread panicked");
    worker.join().expect("lanes worker thread panicked");

    let (got_f64, got_f32, got_c64, got_c32) =
        result.expect("inner_on_lanes blocked on the process-global backend");
    assert_scalar_close(&expected_f64, &got_f64, 1.0e-12);
    assert_scalar_close(&expected_f32, &got_f32, 1.0e-5);
    assert_scalar_close(&expected_c64, &got_c64, 1.0e-12);
    assert_scalar_close(&expected_c32, &got_c32, 1.0e-5);
}

#[test]
fn inner_on_lanes_in_lane_multi_patch_canonical_first_error_order() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let s2 = DynIndex::new_dyn(2);
    let b01_a = DynIndex::new_dyn(2);
    let b12_a = DynIndex::new_dyn(2);
    let b01_b = DynIndex::new_dyn(2);
    let b12_b = DynIndex::new_dyn(2);

    // Canonical patch 0 (s0 = 0): leaf node 2 holds a diagonal tensor, refused by explicit Session.
    let diag_leaf = IdxTensor::from_diag(
        vec![b12_a.clone(), s1.clone(), s2.clone()],
        vec![1.0_f64, 2.0],
    )
    .expect("diag leaf tensor");
    let tree0 = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(
                vec![s0.clone(), b01_a.clone()],
                vec![1.0_f64, 0.0, 2.0, 0.0],
            )
            .unwrap(),
            IdxTensor::from_dense(vec![b01_a, b12_a], vec![1.0_f64; 4]).unwrap(),
            diag_leaf,
        ],
        vec![0usize, 1, 2],
    )
    .unwrap();
    let patch0 =
        SubDomainTreeTN::new(tree0, Projector::from_pairs([(s0.clone(), 0)]).unwrap()).unwrap();

    // Canonical patch 1 (s0 = 1): leaf node 2 holds a grad-tracking tensor, refused with a distinct error.
    let grad_leaf = IdxTensor::from_dense(
        vec![b12_b.clone(), s1.clone(), s2.clone()],
        vec![1.0_f64; 8],
    )
    .unwrap()
    .enable_grad()
    .unwrap();
    let tree1 = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(
                vec![s0.clone(), b01_b.clone()],
                vec![0.0_f64, 1.0, 0.0, 2.0],
            )
            .unwrap(),
            IdxTensor::from_dense(vec![b01_b, b12_b], vec![1.0_f64; 4]).unwrap(),
            grad_leaf,
        ],
        vec![0usize, 1, 2],
    )
    .unwrap();
    let patch1 =
        SubDomainTreeTN::new(tree1, Projector::from_pairs([(s0.clone(), 1)]).unwrap()).unwrap();

    // Capture each single-patch error so we verify they are distinct.
    let p0_only = PartitionedTreeTN::from_subdomain(patch0.clone()).unwrap();
    let p1_only = PartitionedTreeTN::from_subdomain(patch1.clone()).unwrap();
    let mut probe_lanes = make_lanes(1);
    let err0 = format!(
        "{:?}",
        p0_only
            .inner_on_lanes(&p0_only, &mut probe_lanes)
            .unwrap_err()
    );
    let err1 = format!(
        "{:?}",
        p1_only
            .inner_on_lanes(&p1_only, &mut probe_lanes)
            .unwrap_err()
    );
    assert_ne!(
        err0, err1,
        "patch 0 and patch 1 must fail with distinct explicit-Session errors"
    );

    // Insert patches in non-canonical order (patch1 first, patch0 second).
    // Canonical patch 0 (s0 = 0) MUST win across 1, 2, and 4 lanes.
    let combined = PartitionedTreeTN::from_subdomains(vec![patch1, patch0]).unwrap();
    for count in [1usize, 2, 4] {
        let mut lanes = make_lanes(count);
        let got = format!(
            "{:?}",
            combined.inner_on_lanes(&combined, &mut lanes).unwrap_err()
        );
        assert_eq!(
            got, err0,
            "lane count {count}: canonical patch 0 error must win over patch 1"
        );
    }
}

fn assert_explicit_session_operation_refusal(err: PartitionedTreeTNError, expected_ops: &[&str]) {
    let PartitionedTreeTNError::TreeTN { source: tree_err } = err else {
        panic!("expected PartitionedTreeTNError::TreeTN, got {err:?}");
    };
    let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(&tree_err);
    let mut matched_op: Option<&'static str> = None;
    while let Some(source) = cur {
        if let Some(IdxTensorError::Operation { operation, .. }) =
            source.downcast_ref::<IdxTensorError>()
        {
            matched_op = Some(*operation);
            break;
        }
        cur = source.source();
    }
    let op = matched_op.unwrap_or_else(|| {
        panic!("expected IdxTensorError::Operation in source chain, got {tree_err:?}")
    });
    assert!(
        expected_ops.contains(&op),
        "expected operation in {expected_ops:?}, got {op:?}"
    );
}

#[test]
fn inner_on_lanes_refuses_grad_tracking_storage() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let b01 = DynIndex::new_dyn(2);
    let b01_dense = DynIndex::new_dyn(2);
    let grad_leaf = IdxTensor::from_dense(vec![b01.clone(), s1.clone()], vec![1.0_f64; 4])
        .unwrap()
        .enable_grad()
        .unwrap();
    let tree = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0.clone(), b01], vec![1.0_f64, 0.0, 2.0, 0.0]).unwrap(),
            grad_leaf,
        ],
        vec![0usize, 1],
    )
    .unwrap();
    let dense_tree =
        make_chain_tree_f64(&s0, &s1, &b01_dense, vec![1.0, 0.0, 2.0, 0.0], vec![1.0; 4]);
    let part = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(tree, Projector::from_pairs([(s0.clone(), 0)]).unwrap()).unwrap(),
    )
    .unwrap();
    let dense_part = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(dense_tree, Projector::from_pairs([(s0, 0)]).unwrap()).unwrap(),
    )
    .unwrap();

    let mut lanes = make_lanes(2);
    // Left operand grad-tracking -> refused at conj_on_session
    let err_left = part.inner_on_lanes(&dense_part, &mut lanes).unwrap_err();
    assert_explicit_session_operation_refusal(err_left, &["conj_on_session"]);
    // Right operand grad-tracking -> refused at contract_pair_on_session
    let err_right = dense_part.inner_on_lanes(&part, &mut lanes).unwrap_err();
    assert_explicit_session_operation_refusal(err_right, &["contract_pair_on_session"]);
}

#[test]
fn inner_on_lanes_refuses_left_diagonal_and_accepts_right() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let b01 = DynIndex::new_dyn(2);
    let b01_dense = DynIndex::new_dyn(2);
    let diag_leaf = IdxTensor::from_diag(vec![b01.clone(), s1.clone()], vec![1.0_f64, 2.0])
        .expect("diag leaf tensor");
    let tree = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0.clone(), b01], vec![1.0_f64, 0.0, 2.0, 0.0]).unwrap(),
            diag_leaf,
        ],
        vec![0usize, 1],
    )
    .unwrap();
    let dense_tree = make_chain_tree_f64(
        &s0,
        &s1,
        &b01_dense,
        vec![1.0, 0.0, 2.0, 0.0],
        vec![1.0, 0.0, 0.0, 2.0],
    );
    let part = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(tree, Projector::from_pairs([(s0.clone(), 0)]).unwrap()).unwrap(),
    )
    .unwrap();
    let dense_part = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(dense_tree, Projector::from_pairs([(s0, 0)]).unwrap()).unwrap(),
    )
    .unwrap();

    let mut lanes = make_lanes(2);
    // Left operand diagonal -> refused at conj_on_session.
    let err_left = part.inner_on_lanes(&dense_part, &mut lanes).unwrap_err();
    assert_explicit_session_operation_refusal(err_left, &["conj_on_session"]);
    // Right operand diagonal -> served by contract_pair_on_session's structured route.
    let actual = dense_part.inner_on_lanes(&part, &mut lanes).unwrap();
    let expected = dense_part.inner(&dense_part).unwrap();
    assert_scalar_close(&expected, &actual, 1.0e-12);
}

#[test]
fn inner_on_lanes_mixed_coarse_fine_prefactor_parity() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let b_l = DynIndex::new_dyn(2);
    let b_r = DynIndex::new_dyn(2);

    let base_l = make_chain_tree_f64(
        &s0,
        &s1,
        &b_l,
        vec![1.25, -0.5, 0.75, 2.0],
        vec![0.5, 1.5, -1.0, 0.25],
    );
    let base_r0 = make_chain_tree_f64(
        &s0,
        &s1,
        &b_r,
        vec![0.5, 1.25, -1.5, 0.75],
        vec![2.0, -0.25, 0.5, 1.0],
    );
    let base_r1 = make_chain_tree_f64(
        &s0,
        &s1,
        &b_r,
        vec![1.75, -0.25, 0.5, 1.0],
        vec![-0.5, 1.25, 0.75, -1.5],
    );

    // Identity prefactor (1.0): unprojected coarse left vs projected fine right.
    let left_id = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(
            base_l.scale(AnyScalar::new_real(1.0)).unwrap(),
            Projector::new(),
        )
        .unwrap(),
    )
    .unwrap();
    let right_id = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            base_r0.scale(AnyScalar::new_real(1.0)).unwrap(),
            Projector::from_pairs([(s0.clone(), 0)]).unwrap(),
        )
        .unwrap(),
        SubDomainTreeTN::new(
            base_r1.scale(AnyScalar::new_real(1.0)).unwrap(),
            Projector::from_pairs([(s0.clone(), 1)]).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap();

    // Non-identity prefactors (2.5 and -1.5) on the same mixed coarse/fine layout.
    let left_scaled = left_id.scale(AnyScalar::new_real(2.5)).unwrap();
    let right_scaled = right_id.scale(AnyScalar::new_real(-1.5)).unwrap();

    let mut lanes = make_lanes(2);
    let got_id = left_id.inner_on_lanes(&right_id, &mut lanes).unwrap();
    let exp_id = left_id.inner(&right_id).unwrap();
    assert_scalar_close(&exp_id, &got_id, 1.0e-12);

    let got_scaled = left_scaled
        .inner_on_lanes(&right_scaled, &mut lanes)
        .unwrap();
    let exp_scaled = left_scaled.inner(&right_scaled).unwrap();
    assert_scalar_close(&exp_scaled, &got_scaled, 1.0e-12);
    assert!(
        (got_scaled.real() - (2.5 * -1.5 * got_id.real())).abs() < 1.0e-12,
        "prefactor scaling mismatch: got {:?}, expected {}",
        got_scaled,
        2.5 * -1.5 * got_id.real()
    );
}

#[test]
fn inner_on_lanes_outer_product_node_without_site_indices() {
    let s0 = DynIndex::new_dyn(2);
    let b_l = DynIndex::new_dyn(2);
    let b_r = DynIndex::new_dyn(2);

    // Leaf node 1 has zero site indices (only the bond index), so at node 1
    // `env` and `other_tensor` share zero indices and must outer-product.
    let left_tree = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0.clone(), b_l.clone()], vec![1.0_f64, -2.0, 0.5, 1.5])
                .unwrap(),
            IdxTensor::from_dense(vec![b_l], vec![2.0_f64, -0.75]).unwrap(),
        ],
        vec![0usize, 1usize],
    )
    .unwrap();
    let right_tree = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(
                vec![s0.clone(), b_r.clone()],
                vec![0.25_f64, 1.0, -1.5, 0.5],
            )
            .unwrap(),
            IdxTensor::from_dense(vec![b_r], vec![-1.0_f64, 3.0]).unwrap(),
        ],
        vec![0usize, 1usize],
    )
    .unwrap();

    let left = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(left_tree, Projector::from_pairs([(s0.clone(), 0)]).unwrap()).unwrap(),
    )
    .unwrap();
    let right = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(right_tree, Projector::from_pairs([(s0, 0)]).unwrap()).unwrap(),
    )
    .unwrap();

    let mut lanes = make_lanes(2);
    let got = left.inner_on_lanes(&right, &mut lanes).unwrap();
    let expected = left.inner(&right).unwrap();
    assert_scalar_close(&expected, &got, 1.0e-12);
}

#[test]
fn inner_on_lanes_unit_bond_scalar_prefactor_operator_parity() {
    let s_in0 = DynIndex::new_dyn(2);
    let s_out0 = DynIndex::new_dyn(2);
    let s_in1 = DynIndex::new_dyn(2);
    let s_out1 = DynIndex::new_dyn(2);

    // Helper: unit-bond (bond_dim == 1) scalar-prefactor operator c_v * delta(s_in, s_out).
    let make_prefactor_op_f64 = |c0: f64, c1: f64| -> PartitionedTreeTN<usize> {
        let b = DynIndex::new_dyn(1);
        let t0 = IdxTensor::from_dense(
            vec![s_in0.clone(), s_out0.clone(), b.clone()],
            vec![c0, 0.0, 0.0, c0],
        )
        .unwrap();
        let t1 = IdxTensor::from_dense(
            vec![b, s_in1.clone(), s_out1.clone()],
            vec![c1, 0.0, 0.0, c1],
        )
        .unwrap();
        let tree = TreeTN::from_tensors(vec![t0, t1], vec![0usize, 1]).unwrap();
        PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(tree, Projector::new()).unwrap())
            .unwrap()
    };

    // Multi-patch explicit (bond_dim == 2) operator partition split on s_in0.
    let make_explicit_op_f64 = || -> PartitionedTreeTN<usize> {
        let b0 = DynIndex::new_dyn(2);
        let b1 = DynIndex::new_dyn(2);
        let tree0 = TreeTN::from_tensors(
            vec![
                IdxTensor::from_dense(
                    vec![s_in0.clone(), s_out0.clone(), b0.clone()],
                    vec![1.0, -0.5, 0.25, 1.5, 0.75, 0.5, -1.0, 0.25],
                )
                .unwrap(),
                IdxTensor::from_dense(
                    vec![b0, s_in1.clone(), s_out1.clone()],
                    vec![0.5, 1.0, -0.25, 0.75, 1.25, -0.5, 0.25, 2.0],
                )
                .unwrap(),
            ],
            vec![0usize, 1],
        )
        .unwrap();
        let tree1 = TreeTN::from_tensors(
            vec![
                IdxTensor::from_dense(
                    vec![s_in0.clone(), s_out0.clone(), b1.clone()],
                    vec![-0.25, 1.25, 0.5, -0.75, 1.5, -0.5, 0.25, 1.0],
                )
                .unwrap(),
                IdxTensor::from_dense(
                    vec![b1, s_in1.clone(), s_out1.clone()],
                    vec![1.0, -0.75, 0.5, 1.25, -0.25, 1.5, 0.75, -0.5],
                )
                .unwrap(),
            ],
            vec![0usize, 1],
        )
        .unwrap();
        PartitionedTreeTN::from_subdomains(vec![
            SubDomainTreeTN::new(tree0, Projector::from_pairs([(s_in0.clone(), 0)]).unwrap())
                .unwrap(),
            SubDomainTreeTN::new(tree1, Projector::from_pairs([(s_in0.clone(), 1)]).unwrap())
                .unwrap(),
        ])
        .unwrap()
    };

    let explicit_f64 = make_explicit_op_f64();
    let id_pref_f64 = make_prefactor_op_f64(1.0, 1.0);
    let nonid_pref_f64 = make_prefactor_op_f64(2.5, -1.5);

    for (pref, label) in [
        (&id_pref_f64, "identity"),
        (&nonid_pref_f64, "non-identity"),
    ] {
        let exp_lr = pref.inner(&explicit_f64).unwrap();
        let exp_rl = explicit_f64.inner(pref).unwrap();
        let mut r_lr = Vec::new();
        let mut r_rl = Vec::new();
        for count in [1usize, 2, 4] {
            let mut lanes = make_lanes(count);
            let got_lr = pref.inner_on_lanes(&explicit_f64, &mut lanes).unwrap();
            let got_rl = explicit_f64.inner_on_lanes(pref, &mut lanes).unwrap();
            assert_scalar_close(&exp_lr, &got_lr, 1.0e-12);
            assert_scalar_close(&exp_rl, &got_rl, 1.0e-12);
            r_lr.push(got_lr);
            r_rl.push(got_rl);
        }
        assert_scalar_bit_identical(&r_lr[0], &r_lr[1]);
        assert_scalar_bit_identical(&r_lr[0], &r_lr[2]);
        assert_scalar_bit_identical(&r_rl[0], &r_rl[1]);
        assert_scalar_bit_identical(&r_rl[0], &r_rl[2]);
        let _ = label;
    }

    // Complex64 unit-bond scalar-prefactor operator [2.5 + 1.25i, 1.0 - 0.5i] vs explicit.
    let c64 = Complex64::new;
    let b_c = DynIndex::new_dyn(1);
    let pref_c64 = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(
            TreeTN::from_tensors(
                vec![
                    IdxTensor::from_dense(
                        vec![s_in0.clone(), s_out0.clone(), b_c.clone()],
                        vec![c64(2.5, 1.25), c64(0.0, 0.0), c64(0.0, 0.0), c64(2.5, 1.25)],
                    )
                    .unwrap(),
                    IdxTensor::from_dense(
                        vec![b_c, s_in1.clone(), s_out1.clone()],
                        vec![c64(1.0, -0.5), c64(0.0, 0.0), c64(0.0, 0.0), c64(1.0, -0.5)],
                    )
                    .unwrap(),
                ],
                vec![0usize, 1],
            )
            .unwrap(),
            Projector::new(),
        )
        .unwrap(),
    )
    .unwrap();
    let bc0 = DynIndex::new_dyn(2);
    let explicit_c64 = PartitionedTreeTN::from_subdomains(vec![SubDomainTreeTN::new(
        TreeTN::from_tensors(
            vec![
                IdxTensor::from_dense(
                    vec![s_in0.clone(), s_out0.clone(), bc0.clone()],
                    vec![
                        c64(1.0, 0.5),
                        c64(-0.5, 0.25),
                        c64(0.25, -0.75),
                        c64(1.5, 0.5),
                        c64(0.75, -0.25),
                        c64(0.5, 1.0),
                        c64(-1.0, 0.25),
                        c64(0.25, -0.5),
                    ],
                )
                .unwrap(),
                IdxTensor::from_dense(
                    vec![bc0, s_in1.clone(), s_out1.clone()],
                    vec![
                        c64(0.5, -0.25),
                        c64(1.0, 0.5),
                        c64(-0.25, 0.75),
                        c64(0.75, -0.5),
                        c64(1.25, 0.25),
                        c64(-0.5, 1.0),
                        c64(0.25, -0.75),
                        c64(2.0, 0.5),
                    ],
                )
                .unwrap(),
            ],
            vec![0usize, 1],
        )
        .unwrap(),
        Projector::from_pairs([(s_in0.clone(), 0)]).unwrap(),
    )
    .unwrap()])
    .unwrap();

    let exp_c_lr = pref_c64.inner(&explicit_c64).unwrap();
    let exp_c_rl = explicit_c64.inner(&pref_c64).unwrap();
    for count in [1usize, 2, 4] {
        let mut lanes = make_lanes(count);
        let got_c_lr = pref_c64.inner_on_lanes(&explicit_c64, &mut lanes).unwrap();
        let got_c_rl = explicit_c64.inner_on_lanes(&pref_c64, &mut lanes).unwrap();
        assert_scalar_close(&exp_c_lr, &got_c_lr, 1.0e-12);
        assert_scalar_close(&exp_c_rl, &got_c_rl, 1.0e-12);
    }
}
