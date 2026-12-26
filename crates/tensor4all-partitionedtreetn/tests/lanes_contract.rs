//! Integration tests for fixed-layout `PartitionedTreeTN::contract_on_lanes`
//! and `PartitionedTreeTN::contract_selected_on_lanes` (#1495):
//!
//! - Bit-for-bit identity with serial `contract` / `contract_selected` on exact
//!   cases and across 1, 2, and 4 lanes (`f64` and `Complex64`), `Some(item_sites)`
//!   vs. `None`, reversed `item_sites` slice order, and reversed `DynIndex`
//!   allocation order.
//! - `wanted` filtering (subset, duplicates, missing key, empty slice) and
//!   derived coverage preservation / rejection.
//! - `SumEngine::{Binary, Balanced, Nary, NaryWithin}` on multi-pair output groups.
//! - Zero process-global backend entry (including Zipup, Fit with Complex64,
//!   automatic refinement, and multi-pair group sums) while holding the global
//!   backend lock.
//! - Validation errors (`InvalidItemSites`, `SiteIndexMismatch`, `InvalidOptions`,
//!   `InvalidCenter`, `Empty`, `OutsideCoverage`, same-ID distinct prime levels)
//!   and canonical first-error ordering across 1, 2, and 4 lanes.

use std::collections::HashSet;
use std::error::Error as _;
use std::sync::mpsc;
use std::time::Duration;

use hataori_tenferro::TenferroLanes;
use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tensor4all_core::{
    DynIndex, IdxTensor, IndexLike, Scalar, SvdTruncationPolicy, TagSet, TensorElement,
};
use tensor4all_partitionedtreetn::{
    GroupSum, PairwiseSumOrder, PartitionedContractionOptions, PartitionedTreeTN,
    PartitionedTreeTNError, Projector, SubDomainTreeTN,
};
use tensor4all_tensorbackend::explicit::Session;
use tensor4all_tensorbackend::with_default_backend;
use tensor4all_treetn::contraction::{ContractionMethod, ContractionOptions};
use tensor4all_treetn::{SumEngine, TreeTN, TreeTNOperationError};

fn make_lanes(count: usize) -> TenferroLanes {
    let engines = (0..count).map(|_| CpuEngine::serial()).collect();
    TenferroLanes::new(engines).expect("one serial CpuEngine per lane")
}

fn z(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        x
    }
}

trait TestScalar: Scalar + TensorElement + Copy + 'static {
    fn make(re: f64, im: f64) -> Self;
    /// `+0.0` and `-0.0` are the same value and differ only in their sign bit,
    /// so they are normalized. All other values are compared bitwise.
    fn assert_bits_eq(actual: &[Self], expected: &[Self], ctx: &str);
    fn max_abs_diff(actual: &[Self], expected: &[Self]) -> f64;
    fn max_abs(values: &[Self]) -> f64;
}

impl TestScalar for f64 {
    fn make(re: f64, _im: f64) -> Self {
        re
    }

    fn assert_bits_eq(actual: &[Self], expected: &[Self], ctx: &str) {
        assert_eq!(actual.len(), expected.len(), "len mismatch: {ctx}");
        for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                z(*a).to_bits(),
                z(*e).to_bits(),
                "bit mismatch at {i}: {ctx}"
            );
        }
    }

    fn max_abs_diff(actual: &[Self], expected: &[Self]) -> f64 {
        actual
            .iter()
            .zip(expected.iter())
            .map(|(a, e)| (a - e).abs())
            .fold(0.0_f64, f64::max)
    }

    fn max_abs(values: &[Self]) -> f64 {
        values.iter().map(|v| v.abs()).fold(0.0_f64, f64::max)
    }
}

impl TestScalar for Complex64 {
    fn make(re: f64, im: f64) -> Self {
        Complex64::new(re, im)
    }

    fn assert_bits_eq(actual: &[Self], expected: &[Self], ctx: &str) {
        assert_eq!(actual.len(), expected.len(), "len mismatch: {ctx}");
        for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                z(a.re).to_bits(),
                z(e.re).to_bits(),
                "real bit mismatch at {i}: {ctx}"
            );
            assert_eq!(
                z(a.im).to_bits(),
                z(e.im).to_bits(),
                "imag bit mismatch at {i}: {ctx}"
            );
        }
    }

    fn max_abs_diff(actual: &[Self], expected: &[Self]) -> f64 {
        actual
            .iter()
            .zip(expected.iter())
            .map(|(a, e)| (*a - *e).norm())
            .fold(0.0_f64, f64::max)
    }

    fn max_abs(values: &[Self]) -> f64 {
        values.iter().map(|v| v.norm()).fold(0.0_f64, f64::max)
    }
}

/// Assert two partitions are bit-for-bit identical in keys, coverage, link dims,
/// and every node tensor entry.
fn assert_partitions_bit_identical<T: TestScalar>(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
) {
    assert_eq!(actual.len(), expected.len(), "patch count mismatch");
    assert_eq!(actual.coverage(), expected.coverage(), "coverage mismatch");
    let actual_keys: HashSet<&Projector> = actual.projectors().collect();
    let expected_keys: HashSet<&Projector> = expected.projectors().collect();
    assert_eq!(actual_keys, expected_keys, "projector set mismatch");

    for (key, exp_patch) in expected.iter() {
        let act_patch = actual.get(key).expect("matching patch key");
        assert_eq!(
            act_patch.data().link_dims(),
            exp_patch.data().link_dims(),
            "link_dims mismatch at {key:?}"
        );
        let mut nodes = exp_patch.data().node_names();
        nodes.sort();
        for node in nodes {
            let act_idx = act_patch.data().node_index(&node).expect("actual node");
            let exp_idx = exp_patch.data().node_index(&node).expect("expected node");
            let act_t = act_patch.data().tensor(act_idx).expect("actual tensor");
            let exp_t = exp_patch.data().tensor(exp_idx).expect("expected tensor");
            let act_vals = act_t.to_vec::<T>().expect("actual values");
            let exp_vals = exp_t.to_vec::<T>().expect("expected values");
            T::assert_bits_eq(&act_vals, &exp_vals, &format!("patch {key:?} node {node}"));
        }
    }
}

/// Assert two partitions match in layout, coverage, and dense patch tensors
/// within `rtol`.
fn assert_partitions_close<T: TestScalar>(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
    rtol: f64,
) {
    assert_eq!(actual.len(), expected.len(), "patch count mismatch");
    assert_eq!(actual.coverage(), expected.coverage(), "coverage mismatch");
    let actual_keys: HashSet<&Projector> = actual.projectors().collect();
    let expected_keys: HashSet<&Projector> = expected.projectors().collect();
    assert_eq!(actual_keys, expected_keys, "projector set mismatch");

    for (key, exp_patch) in expected.iter() {
        let act_patch = actual.get(key).expect("matching patch key");
        let act_dense = act_patch
            .data()
            .to_dense()
            .expect("actual dense")
            .to_vec::<T>()
            .expect("actual dense values");
        let exp_dense = exp_patch
            .data()
            .to_dense()
            .expect("expected dense")
            .to_vec::<T>()
            .expect("expected dense values");
        let err = T::max_abs_diff(&act_dense, &exp_dense);
        let scale = T::max_abs(&exp_dense).max(1.0);
        assert!(
            err <= rtol * scale,
            "patch {key:?} mismatch: err={err:e} scale={scale:e} rtol={rtol:e}"
        );
    }
}

/// Build a 2-node TreeTN over `(s0, k0)` at node 0 and `(s1, k1)` at node 1 with
/// bond dimension `bond_dim`.
fn make_two_node_chain<T: TestScalar>(
    s0: &DynIndex,
    k0: &DynIndex,
    s1: &DynIndex,
    k1: &DynIndex,
    bond_dim: usize,
    seed: f64,
) -> TreeTN<IdxTensor, usize> {
    let bond = DynIndex::new_dyn(bond_dim);
    let n0 = s0.dim * k0.dim * bond_dim;
    let n1 = bond_dim * s1.dim * k1.dim;
    let data0: Vec<T> = (0..n0)
        .map(|i| {
            let x = (i as f64 + 1.0) * 0.31 + seed * 1.13;
            T::make((x).sin() + 0.5, (x * 0.7).cos() * 0.4)
        })
        .collect();
    let data1: Vec<T> = (0..n1)
        .map(|i| {
            let x = (i as f64 + 1.0) * 0.47 + seed * 0.79;
            T::make((x).cos() + 0.3, (x * 1.3).sin() * 0.5)
        })
        .collect();
    let t0 = IdxTensor::from_dense(vec![s0.clone(), k0.clone(), bond.clone()], data0).expect("t0");
    let t1 = IdxTensor::from_dense(vec![bond, s1.clone(), k1.clone()], data1).expect("t1");
    TreeTN::from_tensors(vec![t0, t1], vec![0usize, 1usize]).expect("two-node tree")
}

/// Build a pair of 2-node partitions `(left, right)` where:
/// - `left` has sites `(x, k0)` on node 0 and `(y, k1)` on node 1, partitioned
///   over `(x, k0)` (2x2 = 4 patches);
/// - `right` has sites `(k0, z)` on node 0 and `(k1, w)` on node 1, partitioned
///   over `(k0, z)` (2x2 = 4 patches);
///
/// Contracting `(k0, k1)` yields 4 output patches keyed by `(x, z)`, each
/// receiving 2 compatible pair contributions (`k0 = 0` and `k0 = 1`).
#[allow(clippy::type_complexity)]
fn make_contract_fixture<T: TestScalar>(
    bond_dim: usize,
) -> (
    PartitionedTreeTN<usize>,
    PartitionedTreeTN<usize>,
    DynIndex,
    DynIndex,
    DynIndex,
    DynIndex,
    DynIndex,
    DynIndex,
) {
    let x = DynIndex::new_dyn(2);
    let y = DynIndex::new_dyn(2);
    let k0 = DynIndex::new_dyn(2);
    let k1 = DynIndex::new_dyn(2);
    let z = DynIndex::new_dyn(2);
    let w = DynIndex::new_dyn(2);

    let mut left_patches = Vec::new();
    for ix in 0..2 {
        for ik in 0..2 {
            let tree =
                make_two_node_chain::<T>(&x, &k0, &y, &k1, bond_dim, (ix * 2 + ik) as f64 + 1.0);
            let proj = Projector::from_pairs([(x.clone(), ix), (k0.clone(), ik)]).expect("proj");
            left_patches.push(SubDomainTreeTN::new(tree, proj).expect("left subdomain"));
        }
    }
    let left = PartitionedTreeTN::from_subdomains(left_patches).expect("left partition");

    let mut right_patches = Vec::new();
    for ik in 0..2 {
        for iz in 0..2 {
            let tree =
                make_two_node_chain::<T>(&k0, &z, &k1, &w, bond_dim, (ik * 2 + iz) as f64 + 10.0);
            let proj = Projector::from_pairs([(k0.clone(), ik), (z.clone(), iz)]).expect("proj");
            right_patches.push(SubDomainTreeTN::new(tree, proj).expect("right subdomain"));
        }
    }
    let right = PartitionedTreeTN::from_subdomains(right_patches).expect("right partition");

    (left, right, x, y, k0, k1, z, w)
}

fn test_contract_on_lanes_parity_generic<T: TestScalar>() {
    // 1. Unit-bond single-contribution exact case: bit-for-bit identical to serial.
    let x = DynIndex::new_dyn(2);
    let k = DynIndex::new_dyn(2);
    let y = DynIndex::new_dyn(2);
    let m_left = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(
            vec![x.clone(), k.clone()],
            vec![
                T::make(1.0, 0.2),
                T::make(2.0, -0.3),
                T::make(3.0, 0.5),
                T::make(4.0, -0.1),
            ],
        )
        .expect("m_left")],
        vec![0usize],
    )
    .expect("left tree");
    let m_right = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(
            vec![k.clone(), y.clone()],
            vec![
                T::make(2.0, -0.4),
                T::make(-1.0, 0.7),
                T::make(0.5, 0.2),
                T::make(3.0, -0.5),
            ],
        )
        .expect("m_right")],
        vec![0usize],
    )
    .expect("right tree");
    let left_exact = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            m_left.clone(),
            Projector::from_pairs([(x.clone(), 0)]).expect("p0"),
        )
        .expect("s0"),
        SubDomainTreeTN::new(m_left, Projector::from_pairs([(x.clone(), 1)]).expect("p1"))
            .expect("s1"),
    ])
    .expect("left_exact");
    let right_exact = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            m_right.clone(),
            Projector::from_pairs([(y.clone(), 0)]).expect("q0"),
        )
        .expect("r0"),
        SubDomainTreeTN::new(
            m_right,
            Projector::from_pairs([(y.clone(), 1)]).expect("q1"),
        )
        .expect("r1"),
    ])
    .expect("right_exact");

    let serial_exact = left_exact
        .contract(&right_exact, &0, ContractionOptions::zipup())
        .expect("serial exact");
    for lane_count in [1usize, 2, 4] {
        for item_sites in [
            None,
            Some(&[][..]),
            Some(std::slice::from_ref(&x)),
            Some(std::slice::from_ref(&y)),
            Some(&[x.clone(), y.clone()][..]),
            Some(&[y.clone(), x.clone()][..]),
        ] {
            let mut lanes = make_lanes(lane_count);
            let actual = left_exact
                .contract_on_lanes(
                    &right_exact,
                    &0,
                    ContractionOptions::zipup(),
                    item_sites,
                    &mut lanes,
                )
                .expect("contract_on_lanes exact");
            assert_partitions_bit_identical::<T>(&actual, &serial_exact);
        }
    }

    // 2. Multi-node, multi-bond, multi-contribution Zipup + Fit:
    //    bit-identical across 1, 2, 4 lanes and item_sites variants; matches serial.
    let (left, right, x, _y, _k0, _k1, z, _w) = make_contract_fixture::<T>(2);

    for opts in [
        ContractionOptions::zipup().with_max_bond_dim(4),
        ContractionOptions::fit()
            .with_max_bond_dim(4)
            .with_nfullsweeps(2),
    ] {
        let serial = left
            .contract(&right, &0, opts.clone())
            .expect("serial multi-bond");

        let mut lanes1 = make_lanes(1);
        let lane1_ref = left
            .contract_on_lanes(&right, &0, opts.clone(), None, &mut lanes1)
            .expect("lane1 ref");
        assert_partitions_close::<T>(&lane1_ref, &serial, 1e-12);

        for lane_count in [1usize, 2, 4] {
            for item_sites in [
                None,
                Some(&[][..]),
                Some(std::slice::from_ref(&x)),
                Some(std::slice::from_ref(&z)),
                Some(&[x.clone(), z.clone()][..]),
                Some(&[z.clone(), x.clone()][..]),
            ] {
                let mut lanes = make_lanes(lane_count);
                let actual = left
                    .contract_on_lanes(&right, &0, opts.clone(), item_sites, &mut lanes)
                    .expect("contract_on_lanes multi-bond");
                assert_partitions_bit_identical::<T>(&actual, &lane1_ref);
            }
        }
    }
}

#[test]
fn lane_contract_matches_serial_and_is_lane_count_invariant_f64() {
    test_contract_on_lanes_parity_generic::<f64>();
}

#[test]
fn lane_contract_matches_serial_and_is_lane_count_invariant_c64() {
    test_contract_on_lanes_parity_generic::<Complex64>();
}

#[test]
fn lane_contract_selected_wanted_filter_coverage_and_empty_selection() {
    let (left, right, x, _y, _k0, _k1, z, _w) = make_contract_fixture::<Complex64>(2);
    let opts = ContractionOptions::zipup().with_max_bond_dim(4);

    let p00 = Projector::from_pairs([(x.clone(), 0), (z.clone(), 0)]).expect("p00");
    let p10 = Projector::from_pairs([(x.clone(), 1), (z.clone(), 0)]).expect("p10");
    let p11 = Projector::from_pairs([(x.clone(), 1), (z.clone(), 1)]).expect("p11");

    // Subset with duplicate entry in `wanted`.
    let wanted = vec![p11.clone(), p00.clone(), p11.clone()];
    let serial = left
        .contract_selected(&right, &0, opts.clone(), &wanted)
        .expect("serial selected");

    let mut lanes1 = make_lanes(1);
    let lane1_ref = left
        .contract_selected_on_lanes(&right, &0, opts.clone(), &wanted, None, &mut lanes1)
        .expect("lane1 selected");
    assert_eq!(lane1_ref.len(), 2);
    assert_partitions_close::<Complex64>(&lane1_ref, &serial, 1e-12);
    assert_eq!(lane1_ref.coverage(), serial.coverage());

    for lane_count in [1usize, 2, 4] {
        for item_sites in [
            None,
            Some(std::slice::from_ref(&x)),
            Some(&[z.clone(), x.clone()][..]),
        ] {
            let mut lanes = make_lanes(lane_count);
            let actual = left
                .contract_selected_on_lanes(
                    &right,
                    &0,
                    opts.clone(),
                    &wanted,
                    item_sites,
                    &mut lanes,
                )
                .expect("selected on lanes");
            assert_partitions_bit_identical::<Complex64>(&actual, &lane1_ref);
        }
    }

    // The session form plans, contracts and sums exactly as the lanes form.
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let on_session = left
        .contract_selected_on_session(&right, &0, opts.clone(), &wanted, &mut session)
        .expect("selected on session");
    assert_partitions_bit_identical::<Complex64>(&on_session, &lane1_ref);
    let empty_on_session = left
        .contract_selected_on_session(&right, &0, opts.clone(), &[], &mut session)
        .expect("empty wanted on session");
    assert!(empty_on_session.is_empty());
    assert_eq!(empty_on_session.coverage(), Some(&[][..]));

    // Empty `wanted` returns an empty partition with empty canonical coverage.
    let mut lanes = make_lanes(2);
    let empty_sel = left
        .contract_selected_on_lanes(&right, &0, opts.clone(), &[], None, &mut lanes)
        .expect("empty wanted");
    assert!(empty_sel.is_empty());
    assert_eq!(empty_sel.coverage(), Some(&[][..]));

    // `wanted` outside derived coverage returns OutsideCoverage.
    let x0 = Projector::from_pairs([(x.clone(), 0)]).expect("x=0");
    let left_partial = PartitionedTreeTN::from_subdomains(
        left.iter()
            .filter(|(p, _)| p.get(&x) == Some(0))
            .map(|(_, s)| s.clone())
            .collect(),
    )
    .expect("left_partial patches")
    .with_coverage(vec![x0])
    .expect("partial coverage");
    let err = left_partial
        .contract_selected_on_lanes(&right, &0, opts, &[p10], None, &mut lanes)
        .expect_err("wanted outside derived coverage must fail");
    assert!(
        matches!(err, PartitionedTreeTNError::OutsideCoverage { .. }),
        "expected OutsideCoverage, got {err:?}"
    );
}

#[test]
fn lane_contract_sum_engines_binary_balanced_nary_nary_within() {
    let (left, right, x, _y, _k0, _k1, z, _w) = make_contract_fixture::<f64>(2);
    let base_opts = ContractionOptions::zipup().with_max_bond_dim(4);

    let engines = [
        SumEngine::Binary,
        SumEngine::Balanced,
        SumEngine::Nary,
        SumEngine::NaryWithin { limit_bytes: 0 },
        SumEngine::NaryWithin {
            limit_bytes: SumEngine::DEFAULT_NARY_LIMIT_BYTES,
        },
    ];

    let mut lane_ref_binary = None;
    for engine in engines {
        let p_opts = PartitionedContractionOptions {
            contraction: base_opts.clone(),
            group_sum: GroupSum::Exact(engine),
            ..PartitionedContractionOptions::default()
        };
        let serial = left
            .contract(&right, &0, p_opts.clone())
            .expect("serial sum engine");

        let mut lanes1 = make_lanes(1);
        let lane1 = left
            .contract_on_lanes(&right, &0, p_opts.clone(), None, &mut lanes1)
            .expect("lane1 sum engine");
        assert_partitions_close::<f64>(&lane1, &serial, 1e-12);

        for lane_count in [2usize, 4] {
            let mut lanes = make_lanes(lane_count);
            let actual = left
                .contract_on_lanes(
                    &right,
                    &0,
                    p_opts.clone(),
                    Some(&[x.clone(), z.clone()]),
                    &mut lanes,
                )
                .expect("multi-lane sum engine");
            assert_partitions_bit_identical::<f64>(&actual, &lane1);
        }

        if let Some(ref binary_ref) = lane_ref_binary {
            assert_partitions_close::<f64>(&lane1, binary_ref, 1e-12);
        } else {
            lane_ref_binary = Some(lane1);
        }
    }
}

#[test]
fn lane_contract_never_enters_global_backend() {
    let (left, right, x, y, k0, k1, z, w) = make_contract_fixture::<Complex64>(2);

    // Also build a fixture that triggers automatic refinement (overlapping
    // non-identical output projectors: left fixes x, right fixes z on only one
    // of its patches).
    let ref_left = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            make_two_node_chain::<Complex64>(&x, &k0, &y, &k1, 2, 1.0),
            Projector::from_pairs([(x.clone(), 0)]).expect("x0"),
        )
        .expect("rl0"),
        SubDomainTreeTN::new(
            make_two_node_chain::<Complex64>(&x, &k0, &y, &k1, 2, 2.0),
            Projector::from_pairs([(x.clone(), 1)]).expect("x1"),
        )
        .expect("rl1"),
    ])
    .expect("ref_left");
    let ref_right = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            make_two_node_chain::<Complex64>(&k0, &z, &k1, &w, 2, 3.0),
            Projector::from_pairs([(k0.clone(), 0), (z.clone(), 0)]).expect("k0z0"),
        )
        .expect("rr0"),
        SubDomainTreeTN::new(
            make_two_node_chain::<Complex64>(&k0, &z, &k1, &w, 2, 4.0),
            Projector::from_pairs([(k0.clone(), 0), (z.clone(), 1)]).expect("k0z1"),
        )
        .expect("rr1"),
        SubDomainTreeTN::new(
            make_two_node_chain::<Complex64>(&k0, &z, &k1, &w, 2, 5.0),
            Projector::from_pairs([(k0.clone(), 1)]).expect("k01"),
        )
        .expect("rr2"),
    ])
    .expect("ref_right");

    let p00 = Projector::from_pairs([(x.clone(), 0), (z.clone(), 0)]).expect("p00");

    // Holding the process-global backend lock causes any route that enters it
    // to deadlock and time out.
    let (zipup_res, fit_res, nary_res, refined_res, selected_res) =
        with_default_backend(|_global| {
            let (tx, rx) = mpsc::channel();
            let handle = std::thread::spawn(move || {
                let mut lanes = make_lanes(2);
                let zipup_opts = PartitionedContractionOptions {
                    contraction: ContractionOptions::zipup().with_max_bond_dim(4),
                    group_sum: GroupSum::Exact(SumEngine::Binary),
                    ..PartitionedContractionOptions::default()
                };
                let zipup_res = left.contract_on_lanes(&right, &0, zipup_opts, None, &mut lanes);

                let fit_opts = PartitionedContractionOptions {
                    contraction: ContractionOptions::fit()
                        .with_max_bond_dim(4)
                        .with_nfullsweeps(2)
                        .with_convergence_tol(1e-10),
                    group_sum: GroupSum::Exact(SumEngine::Nary),
                    ..PartitionedContractionOptions::default()
                };
                let fit_res = left.contract_on_lanes(
                    &right,
                    &0,
                    fit_opts,
                    Some(std::slice::from_ref(&x)),
                    &mut lanes,
                );

                let nary_opts = PartitionedContractionOptions {
                    contraction: ContractionOptions::zipup().with_max_bond_dim(4),
                    group_sum: GroupSum::Exact(SumEngine::Nary),
                    ..PartitionedContractionOptions::default()
                };
                let nary_res = left.contract_on_lanes(&right, &0, nary_opts, None, &mut lanes);

                let refined_res = ref_left.contract_on_lanes(
                    &ref_right,
                    &0,
                    ContractionOptions::zipup().with_max_bond_dim(4),
                    None,
                    &mut lanes,
                );

                let mut lanes1 = make_lanes(1);
                let selected_res = left.contract_selected_on_lanes(
                    &right,
                    &0,
                    ContractionOptions::zipup().with_max_bond_dim(4),
                    &[p00],
                    Some(&[x, z]),
                    &mut lanes1,
                );

                let _ = tx.send((zipup_res, fit_res, nary_res, refined_res, selected_res));
            });
            let received = rx.recv_timeout(Duration::from_secs(30)).expect(
                "contract_on_lanes / contract_selected_on_lanes blocked on process-global backend",
            );
            handle.join().expect("worker thread panicked");
            received
        });

    assert_eq!(zipup_res.expect("zipup").len(), 4);
    assert_eq!(fit_res.expect("fit").len(), 4);
    assert_eq!(nary_res.expect("nary").len(), 4);
    assert_eq!(refined_res.expect("refined").len(), 4);
    assert_eq!(selected_res.expect("selected").len(), 1);
}

#[test]
fn lane_contract_preserves_derived_coverage_and_rejects_contracted_coverage() {
    let (left, right, x, _y, k0, _k1, z, _w) = make_contract_fixture::<f64>(1);
    let opts = ContractionOptions::zipup().with_max_bond_dim(4);
    let mut lanes = make_lanes(2);

    // Coverage constraining only output indices is intersected and preserved.
    let left_cov = PartitionedTreeTN::from_subdomains(
        left.iter()
            .filter(|(p, _)| p.get(&x) == Some(0))
            .map(|(_, s)| s.clone())
            .collect(),
    )
    .expect("left_cov patches")
    .with_coverage(vec![Projector::from_pairs([(x.clone(), 0)]).expect("x0")])
    .expect("left_cov");
    let right_cov = PartitionedTreeTN::from_subdomains(
        right
            .iter()
            .filter(|(p, _)| p.get(&z) == Some(1))
            .map(|(_, s)| s.clone())
            .collect(),
    )
    .expect("right_cov patches")
    .with_coverage(vec![Projector::from_pairs([(z.clone(), 1)]).expect("z1")])
    .expect("right_cov");
    let serial = left_cov
        .contract(&right_cov, &0, opts.clone())
        .expect("serial cov");
    let actual = left_cov
        .contract_on_lanes(&right_cov, &0, opts.clone(), None, &mut lanes)
        .expect("lanes cov");
    assert_partitions_bit_identical::<f64>(&actual, &serial);
    assert_eq!(
        actual.coverage(),
        Some(&[Projector::from_pairs([(x, 0), (z, 1)]).expect("x0z1")][..])
    );

    // Coverage constraining a contracted index is rejected under the conservative rule.
    let left_bad_cov = PartitionedTreeTN::from_subdomains(
        left.iter()
            .filter(|(p, _)| p.get(&k0) == Some(0))
            .map(|(_, s)| s.clone())
            .collect(),
    )
    .expect("left_bad_cov patches")
    .with_coverage(vec![Projector::from_pairs([(k0, 0)]).expect("k0=0")])
    .expect("left_bad_cov");
    let err = left_bad_cov
        .contract_on_lanes(&right, &0, opts, None, &mut lanes)
        .expect_err("coverage on contracted index must fail");
    assert!(
        matches!(err, PartitionedTreeTNError::OutsideCoverage { .. }),
        "expected OutsideCoverage, got {err:?}"
    );
}

#[test]
fn lane_contract_validation_invalid_item_sites_and_index_identity() {
    let (left, right, x, y, k0, _k1, _z, _w) = make_contract_fixture::<f64>(1);
    let opts = ContractionOptions::zipup().with_max_bond_dim(4);
    let mut lanes = make_lanes(2);

    // Unknown site index in item_sites -> InvalidItemSites.
    let unknown = DynIndex::new_dyn(2);
    let err = left
        .contract_on_lanes(
            &right,
            &0,
            opts.clone(),
            Some(std::slice::from_ref(&unknown)),
            &mut lanes,
        )
        .expect_err("unknown item_sites must fail");
    assert!(
        matches!(err, PartitionedTreeTNError::InvalidItemSites { ref index } if index == &unknown),
        "expected InvalidItemSites(unknown), got {err:?}"
    );

    // Contracted index in item_sites -> InvalidItemSites (not in output space).
    let err = left
        .contract_on_lanes(
            &right,
            &0,
            opts.clone(),
            Some(std::slice::from_ref(&k0)),
            &mut lanes,
        )
        .expect_err("contracted index in item_sites must fail");
    assert!(
        matches!(err, PartitionedTreeTNError::InvalidItemSites { ref index } if index == &k0),
        "expected InvalidItemSites(k0), got {err:?}"
    );

    // Output index that is not projected by output patches -> InvalidItemSites.
    let err = left
        .contract_on_lanes(
            &right,
            &0,
            opts.clone(),
            Some(std::slice::from_ref(&y)),
            &mut lanes,
        )
        .expect_err("unprojected output index in item_sites must fail");
    assert!(
        matches!(err, PartitionedTreeTNError::InvalidItemSites { ref index } if index == &y),
        "expected InvalidItemSites(y), got {err:?}"
    );

    // Same-ID index with a different tag is NOT equal to `x` (full `==` index equality).
    let x_tagged =
        DynIndex::new_with_size_and_tags(*x.id(), 2, TagSet::from_str("prime").expect("tag"));
    assert_ne!(x_tagged, x);
    let err = left
        .contract_on_lanes(
            &right,
            &0,
            opts.clone(),
            Some(std::slice::from_ref(&x_tagged)),
            &mut lanes,
        )
        .expect_err("same-ID different-tag index must be rejected");
    assert!(
        matches!(err, PartitionedTreeTNError::InvalidItemSites { ref index } if index == &x_tagged),
        "expected InvalidItemSites(x_tagged), got {err:?}"
    );

    // Invalid item_sites is rejected even when `wanted` is empty.
    let err = left
        .contract_selected_on_lanes(
            &right,
            &0,
            opts.clone(),
            &[],
            Some(std::slice::from_ref(&unknown)),
            &mut lanes,
        )
        .expect_err("invalid item_sites must fail even with empty wanted");
    assert!(
        matches!(err, PartitionedTreeTNError::InvalidItemSites { ref index } if index == &unknown),
        "expected InvalidItemSites(unknown), got {err:?}"
    );

    // Dimension mismatch on same-identity item_sites -> SiteIndexMismatch.
    let x_wrong_dim = DynIndex::new_with_size_and_tags(*x.id(), 3, x.tags.clone());
    assert_eq!(x_wrong_dim, x);
    let err = left
        .contract_on_lanes(
            &right,
            &0,
            opts.clone(),
            Some(std::slice::from_ref(&x_wrong_dim)),
            &mut lanes,
        )
        .expect_err("dim mismatch on item_sites must fail");
    assert!(
        matches!(err, PartitionedTreeTNError::SiteIndexMismatch),
        "expected SiteIndexMismatch, got {err:?}"
    );

    // Forbidden Naive method -> InvalidOptions.
    let err = left
        .contract_on_lanes(
            &right,
            &0,
            ContractionOptions::new(ContractionMethod::Naive),
            None,
            &mut lanes,
        )
        .expect_err("Naive contraction must be rejected");
    assert!(
        matches!(err, PartitionedTreeTNError::InvalidOptions { .. }),
        "expected InvalidOptions, got {err:?}"
    );

    // Invalid center -> InvalidCenter.
    let err = left
        .contract_on_lanes(&right, &99, opts.clone(), None, &mut lanes)
        .expect_err("unknown center must fail");
    assert!(
        matches!(err, PartitionedTreeTNError::InvalidCenter),
        "expected InvalidCenter, got {err:?}"
    );

    // Empty operand -> Empty.
    let empty: PartitionedTreeTN<usize> = PartitionedTreeTN::new();
    let err = empty
        .contract_on_lanes(&right, &0, opts, None, &mut lanes)
        .expect_err("empty operand must fail");
    assert!(
        matches!(err, PartitionedTreeTNError::Empty),
        "expected Empty, got {err:?}"
    );
}

#[test]
fn lane_contract_canonical_first_error_is_deterministic_across_lanes() {
    // Build 4 output groups keyed by x in {0, 1, 2, 3}, where each group has a
    // distinct number of contributing pairs (x=0 -> 1 pair, x=1 -> 2 pairs,
    // x=2 -> 3 pairs, x=3 -> 4 pairs). With group_sum_limit_bytes = 1, groups
    // x=1, x=2, x=3 ALL fail with GroupSumLimit carrying their distinct `terms`
    // count (2, 3, 4). Canonical first-error ordering MUST always report the
    // earliest failing group (x=1, terms=2) regardless of lane count!
    let x = DynIndex::new_dyn(4);
    let k = DynIndex::new_dyn(4);
    let y = DynIndex::new_dyn(2);
    let b_left = DynIndex::new_dyn(2);
    let b_right = DynIndex::new_dyn(2);

    let make_left_tree = |seed: f64| {
        let t0 = IdxTensor::from_dense(
            vec![x.clone(), k.clone(), b_left.clone()],
            (0..32).map(|i| (i as f64 + seed).sin()).collect::<Vec<_>>(),
        )
        .expect("lt0");
        let t1 = IdxTensor::from_dense(
            vec![b_left.clone(), y.clone()],
            (0..4).map(|i| (i as f64 + seed).cos()).collect::<Vec<_>>(),
        )
        .expect("lt1");
        TreeTN::from_tensors(vec![t0, t1], vec![0usize, 1usize]).expect("lt")
    };
    let z = DynIndex::new_dyn(2);
    let make_right_tree = |seed: f64| {
        let t0 = IdxTensor::from_dense(
            vec![k.clone(), b_right.clone()],
            (0..8).map(|i| (i as f64 + seed).sin()).collect::<Vec<_>>(),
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
        for ik in 0..=ix {
            let proj = Projector::from_pairs([(x.clone(), ix), (k.clone(), ik)]).expect("lp");
            left_patches.push(
                SubDomainTreeTN::new(make_left_tree((ix * 4 + ik) as f64 + 1.0), proj).expect("ls"),
            );
        }
    }
    let mut right_patches = Vec::new();
    for ik in 0..4usize {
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

    for lane_count in [1usize, 2, 4] {
        let mut lanes = make_lanes(lane_count);
        let err = left
            .contract_on_lanes(&right, &0, opts.clone(), None, &mut lanes)
            .expect_err("group_sum_limit_bytes=1 must fail");
        match err {
            PartitionedTreeTNError::GroupSumLimit {
                operation,
                terms,
                limit_bytes,
                ..
            } => {
                assert_eq!(operation, "contract");
                assert_eq!(limit_bytes, 1);
                assert_eq!(
                    terms, 2,
                    "lanes={lane_count}: expected canonical first failing group (x=1, terms=2), got terms={terms}"
                );
            }
            other => panic!("lanes={lane_count}: expected GroupSumLimit, got {other:?}"),
        }
    }

    // Verify Error::source() preservation on TreeTN-level configuration error (Src on session).
    let mut lanes = make_lanes(2);
    let src_err = left
        .contract_on_lanes(
            &right,
            &0,
            ContractionOptions::src().with_max_bond_dim(2),
            None,
            &mut lanes,
        )
        .expect_err("Src on lanes should return typed TreeTN error");
    assert!(
        matches!(src_err, PartitionedTreeTNError::TreeTN { .. }),
        "expected PartitionedTreeTNError::TreeTN, got {src_err:?}"
    );
    let source = src_err
        .source()
        .expect("PartitionedTreeTNError::TreeTN must preserve Error::source()");
    assert!(
        source.downcast_ref::<TreeTNOperationError>().is_some(),
        "expected TreeTNOperationError source, got {source:?}"
    );
}

#[test]
fn lane_contract_rejects_src_up_front_on_unit_bond_and_empty_wanted() {
    let (left, right, _x, _y, _k0, _k1, _z, _w) = make_contract_fixture::<f64>(1);
    let src_opts = ContractionOptions::src().with_max_bond_dim(2);
    let mut lanes = make_lanes(2);

    // Unit-bond operands must still reject ContractionMethod::Src up front
    // instead of silently succeeding through `contract_local_exact_on_session`.
    let unit_err = left
        .contract_on_lanes(&right, &0, src_opts.clone(), None, &mut lanes)
        .expect_err("unit-bond operands must reject Src on lanes");
    assert!(
        matches!(unit_err, PartitionedTreeTNError::TreeTN { .. }),
        "expected PartitionedTreeTNError::TreeTN on unit-bond Src, got {unit_err:?}"
    );
    assert!(
        unit_err
            .source()
            .and_then(|s| s.downcast_ref::<TreeTNOperationError>())
            .is_some(),
        "unit-bond Src error must preserve TreeTNOperationError source"
    );

    // Empty `wanted = &[]` must also reject ContractionMethod::Src up front.
    let empty_wanted_err = left
        .contract_selected_on_lanes(&right, &0, src_opts, &[], None, &mut lanes)
        .expect_err("empty wanted must still reject Src on lanes");
    assert!(
        matches!(empty_wanted_err, PartitionedTreeTNError::TreeTN { .. }),
        "expected PartitionedTreeTNError::TreeTN on empty-wanted Src, got {empty_wanted_err:?}"
    );
    assert!(
        empty_wanted_err
            .source()
            .and_then(|s| s.downcast_ref::<TreeTNOperationError>())
            .is_some(),
        "empty-wanted Src error must preserve TreeTNOperationError source"
    );
}

#[test]
fn lane_contract_preserves_canonical_pair_summation_order_vs_serial() {
    // 1-node TreeTN (0 edges, so post-sum truncation is a no-op) with 3
    // compatible pairs (k = 0, 1, 2) contributing to the same output projector
    // x = 0 with non-associative f64 payloads 1.0, 1e16, -1e16.
    // Canonical order: ((1.0 + 1e16) + (-1e16)) == 0.0.
    // Reversed order:  ((-1e16 + 1e16) + 1.0) == 1.0.
    let x = DynIndex::new_dyn(2);
    let k = DynIndex::new_dyn(3);
    let y = DynIndex::new_dyn(2);

    let contributions = [1.0_f64, 1.0e16_f64, -1.0e16_f64];
    let mut left_patches = Vec::new();
    for (ik, &val) in contributions.iter().enumerate() {
        let mut data = vec![0.0_f64; x.dim * k.dim];
        // Column-major (x, k): entry (x=0, k=ik) is at offset ik * x.dim.
        data[ik * x.dim] = val;
        let tree = TreeTN::from_tensors(
            vec![IdxTensor::from_dense(vec![x.clone(), k.clone()], data).expect("lt")],
            vec![0usize],
        )
        .expect("left tree");
        let proj = Projector::from_pairs([(x.clone(), 0), (k.clone(), ik)]).expect("lp");
        left_patches.push(SubDomainTreeTN::new(tree, proj).expect("ls"));
    }

    let mut right_patches = Vec::new();
    for ik in 0..3usize {
        let mut data = vec![0.0_f64; k.dim * y.dim];
        // Column-major (k, y): entry (k=ik, y=0) is at offset ik.
        data[ik] = 1.0_f64;
        let tree = TreeTN::from_tensors(
            vec![IdxTensor::from_dense(vec![k.clone(), y.clone()], data).expect("rt")],
            vec![0usize],
        )
        .expect("right tree");
        let proj = Projector::from_pairs([(k.clone(), ik), (y.clone(), 0)]).expect("rp");
        right_patches.push(SubDomainTreeTN::new(tree, proj).expect("rs"));
    }

    let left = PartitionedTreeTN::from_subdomains(left_patches).expect("left");
    let right = PartitionedTreeTN::from_subdomains(right_patches).expect("right");
    let opts = PartitionedContractionOptions {
        contraction: ContractionOptions::zipup(),
        group_sum: GroupSum::Exact(SumEngine::Binary),
        ..PartitionedContractionOptions::default()
    };

    let serial = left
        .contract(&right, &0, opts.clone())
        .expect("serial non-associative sum");
    let out_key = Projector::from_pairs([(x.clone(), 0), (y.clone(), 0)]).expect("out_key");
    let serial_val = serial
        .get(&out_key)
        .expect("serial output patch")
        .data()
        .to_dense()
        .expect("serial dense")
        .to_vec::<f64>()
        .expect("serial f64")[0];
    assert_eq!(
        serial_val.to_bits(),
        0.0_f64.to_bits(),
        "canonical order ((1.0 + 1e16) - 1e16) must equal 0.0, got {serial_val}"
    );

    for lane_count in [1usize, 2, 4] {
        for item_sites in [
            None,
            Some(&[][..]),
            Some(std::slice::from_ref(&x)),
            Some(&[y.clone(), x.clone()][..]),
        ] {
            let mut lanes = make_lanes(lane_count);
            let actual = left
                .contract_on_lanes(&right, &0, opts.clone(), item_sites, &mut lanes)
                .expect("contract_on_lanes non-associative sum");
            assert_partitions_bit_identical::<f64>(&actual, &serial);
        }
    }
}

#[test]
fn lane_contract_is_independent_of_dyn_index_allocation_order() {
    // Allocate indices in forward order (x, y, k0, k1, z, w) vs reverse order
    // (w, z, k1, k0, y, x) with identical deterministic payloads and verify
    // bit-identical output node tensors across 1, 2, and 4 lanes.
    let build_from_indices =
        |x: DynIndex, y: DynIndex, k0: DynIndex, k1: DynIndex, z: DynIndex, w: DynIndex| {
            let mut left_patches = Vec::new();
            for ix in 0..2 {
                for ik in 0..2 {
                    let tree = make_two_node_chain::<Complex64>(
                        &x,
                        &k0,
                        &y,
                        &k1,
                        2,
                        (ix * 2 + ik) as f64 + 1.0,
                    );
                    let proj =
                        Projector::from_pairs([(x.clone(), ix), (k0.clone(), ik)]).expect("lproj");
                    left_patches.push(SubDomainTreeTN::new(tree, proj).expect("lsub"));
                }
            }
            let mut right_patches = Vec::new();
            for ik in 0..2 {
                for iz in 0..2 {
                    let tree = make_two_node_chain::<Complex64>(
                        &k0,
                        &z,
                        &k1,
                        &w,
                        2,
                        (ik * 2 + iz) as f64 + 10.0,
                    );
                    let proj =
                        Projector::from_pairs([(k0.clone(), ik), (z.clone(), iz)]).expect("rproj");
                    right_patches.push(SubDomainTreeTN::new(tree, proj).expect("rsub"));
                }
            }
            (
                PartitionedTreeTN::from_subdomains(left_patches).expect("left"),
                PartitionedTreeTN::from_subdomains(right_patches).expect("right"),
                x,
                z,
            )
        };

    // Forward allocation order.
    let fx = DynIndex::new_dyn(2);
    let fy = DynIndex::new_dyn(2);
    let fk0 = DynIndex::new_dyn(2);
    let fk1 = DynIndex::new_dyn(2);
    let fz = DynIndex::new_dyn(2);
    let fw = DynIndex::new_dyn(2);
    let (f_left, f_right, fx, fz) = build_from_indices(fx, fy, fk0, fk1, fz, fw);

    // Reversed allocation order.
    let rw = DynIndex::new_dyn(2);
    let rz = DynIndex::new_dyn(2);
    let rk1 = DynIndex::new_dyn(2);
    let rk0 = DynIndex::new_dyn(2);
    let ry = DynIndex::new_dyn(2);
    let rx = DynIndex::new_dyn(2);
    let (r_left, r_right, rx, rz) = build_from_indices(rx, ry, rk0, rk1, rz, rw);

    let opts = ContractionOptions::zipup().with_max_bond_dim(4);
    let mut f_lanes = make_lanes(1);
    let f_ref = f_left
        .contract_on_lanes(&f_right, &0, opts.clone(), None, &mut f_lanes)
        .expect("forward ref");

    for lane_count in [1usize, 2, 4] {
        let mut r_lanes = make_lanes(lane_count);
        let r_res = r_left
            .contract_on_lanes(
                &r_right,
                &0,
                opts.clone(),
                Some(&[rz.clone(), rx.clone()]),
                &mut r_lanes,
            )
            .expect("reversed run");
        assert_eq!(r_res.len(), f_ref.len());
        for ix in 0..2usize {
            for iz in 0..2usize {
                let f_key =
                    Projector::from_pairs([(fx.clone(), ix), (fz.clone(), iz)]).expect("fkey");
                let r_key =
                    Projector::from_pairs([(rx.clone(), ix), (rz.clone(), iz)]).expect("rkey");
                let f_patch = f_ref.get(&f_key).expect("f_patch");
                let r_patch = r_res.get(&r_key).expect("r_patch");
                assert_eq!(r_patch.data().link_dims(), f_patch.data().link_dims());
                for node in [0usize, 1usize] {
                    let f_vals = f_patch
                        .data()
                        .tensor(f_patch.data().node_index(&node).expect("fn"))
                        .expect("ft")
                        .to_vec::<Complex64>()
                        .expect("fvals");
                    let r_vals = r_patch
                        .data()
                        .tensor(r_patch.data().node_index(&node).expect("rn"))
                        .expect("rt")
                        .to_vec::<Complex64>()
                        .expect("rvals");
                    Complex64::assert_bits_eq(
                        &r_vals,
                        &f_vals,
                        &format!("lanes={lane_count} (x={ix}, z={iz}) node={node}"),
                    );
                }
            }
        }
    }
}

#[test]
fn single_unit_bond_contribution_truncates_on_lanes_when_max_bond_dim_exceeded() {
    use tensor4all_core::SvdTruncationPolicy;

    let s0 = DynIndex::new_dyn(4);
    let s1 = DynIndex::new_dyn(4);
    let s0_out = s0.prime();
    let s1_out = s1.prime();
    let bond = DynIndex::new_dyn(4);
    let unit = DynIndex::new_dyn(1);

    let state = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(
                vec![s0.clone(), bond.clone()],
                (0..16).map(|i| ((i + 1) as f64).sin()).collect(),
            )
            .unwrap(),
            IdxTensor::from_dense(
                vec![bond, s1.clone()],
                (0..16).map(|i| ((i + 3) as f64).cos()).collect(),
            )
            .unwrap(),
        ],
        vec![0, 1],
    )
    .unwrap();

    let op_data: Vec<f64> = (0..16)
        .map(|i| if i % 5 == 0 { 1.0 } else { 0.1 * (i as f64) })
        .collect();
    let op = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0, s0_out, unit.clone()], op_data.clone()).unwrap(),
            IdxTensor::from_dense(vec![s1, s1_out, unit], op_data).unwrap(),
        ],
        vec![0, 1],
    )
    .unwrap();

    let left =
        PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(state).unwrap()).unwrap();
    let right =
        PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(op).unwrap()).unwrap();
    let key = Projector::new();
    let wanted = vec![key.clone()];
    let cap = 2;
    let options = ContractionOptions::zipup()
        .with_max_bond_dim(cap)
        .with_svd_policy(SvdTruncationPolicy::new(1e-12));

    let mut lanes = make_lanes(2);
    let res_serial = left.contract(&right, &0, options.clone()).unwrap();
    let serial_dense = res_serial.get(&key).unwrap().data().to_dense().unwrap();

    let res_lanes = left
        .contract_on_lanes(&right, &0, options.clone(), None, &mut lanes)
        .unwrap();
    let patch_lanes = res_lanes.get(&key).unwrap();
    assert!(
        patch_lanes.max_bond_dim() <= cap,
        "contract_on_lanes: expected max_bond_dim <= {cap}, got {}",
        patch_lanes.max_bond_dim()
    );
    let lanes_err = patch_lanes
        .data()
        .to_dense()
        .unwrap()
        .sub(&serial_dense)
        .unwrap()
        .maxabs()
        .unwrap();
    assert!(
        lanes_err < 1e-11,
        "contract_on_lanes vs serial dense error: {lanes_err:e}"
    );

    let res_selected_lanes = left
        .contract_selected_on_lanes(&right, &0, options, &wanted, None, &mut lanes)
        .unwrap();
    let patch_selected_lanes = res_selected_lanes.get(&key).unwrap();
    assert!(
        patch_selected_lanes.max_bond_dim() <= cap,
        "contract_selected_on_lanes: expected max_bond_dim <= {cap}, got {}",
        patch_selected_lanes.max_bond_dim()
    );
    let selected_err = patch_selected_lanes
        .data()
        .to_dense()
        .unwrap()
        .sub(&serial_dense)
        .unwrap()
        .maxabs()
        .unwrap();
    assert!(
        selected_err < 1e-11,
        "contract_selected_on_lanes vs serial dense error: {selected_err:e}"
    );

    // Already-bounded unit-bond contraction (cap == D_in) stays exact without SVD on lanes.
    let bounded_options = ContractionOptions::zipup()
        .with_max_bond_dim(4)
        .with_svd_policy(SvdTruncationPolicy::new(0.25));
    let res_bounded = left
        .contract_on_lanes(&right, &0, bounded_options, None, &mut lanes)
        .unwrap();
    let patch_bounded = res_bounded.get(&key).unwrap();
    assert_eq!(patch_bounded.max_bond_dim(), 4);
    assert!(patch_bounded.data().canonical_region().is_empty());
}

#[test]
fn single_unit_bond_implicit_identity_truncates_on_lanes_when_cap_exceeded() {
    use tensor4all_core::SvdTruncationPolicy;

    let s0 = DynIndex::new_dyn(4);
    let s1 = DynIndex::new_dyn(4);
    let s2 = DynIndex::new_dyn(4);
    let s3 = DynIndex::new_dyn(4);
    let s0_out = s0.prime();
    let s1_out = s1.prime();
    let b01 = DynIndex::new_dyn(4);
    let b12 = DynIndex::new_dyn(4);
    let b23 = DynIndex::new_dyn(4);
    let u01 = DynIndex::new_dyn(1);
    let u12 = DynIndex::new_dyn(1);
    let u23 = DynIndex::new_dyn(1);

    let state = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(
                vec![s0.clone(), b01.clone()],
                (0..16).map(|i| ((i + 1) as f64).sin()).collect(),
            )
            .unwrap(),
            IdxTensor::from_dense(
                vec![b01, s1.clone(), b12.clone()],
                (0..64).map(|i| ((i + 2) as f64).cos()).collect(),
            )
            .unwrap(),
            IdxTensor::from_dense(
                vec![b12, s2, b23.clone()],
                (0..64).map(|i| ((i + 5) as f64).sin()).collect(),
            )
            .unwrap(),
            IdxTensor::from_dense(
                vec![b23, s3],
                (0..16).map(|i| ((i + 7) as f64).cos()).collect(),
            )
            .unwrap(),
        ],
        vec![0, 1, 2, 3],
    )
    .unwrap();

    let op_data: Vec<f64> = (0..16)
        .map(|i| if i % 5 == 0 { 1.0 } else { 0.1 * (i as f64) })
        .collect();
    let op_tree = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0, s0_out.clone(), u01.clone()], op_data.clone()).unwrap(),
            IdxTensor::from_dense(vec![u01, s1, s1_out, u12.clone()], op_data).unwrap(),
            IdxTensor::from_dense(vec![u12, u23.clone()], vec![1.0]).unwrap(),
            IdxTensor::from_dense(vec![u23], vec![1.0]).unwrap(),
        ],
        vec![0, 1, 2, 3],
    )
    .unwrap();

    let left =
        PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(state).unwrap()).unwrap();
    let proj = Projector::from_pairs([(s0_out.clone(), 0)]).unwrap();
    let right_patch =
        SubDomainTreeTN::with_implicit_identity_nodes(op_tree, proj.clone(), [2usize, 3usize])
            .unwrap();
    let right = PartitionedTreeTN::from_subdomain(right_patch).unwrap();
    let key = proj;
    let cap = 2;
    let options = ContractionOptions::zipup()
        .with_max_bond_dim(cap)
        .with_svd_policy(SvdTruncationPolicy::new(1e-12));

    let mut lanes = make_lanes(2);
    let res_serial = left.contract(&right, &0, options.clone()).unwrap();
    let serial_dense = res_serial.get(&key).unwrap().data().to_dense().unwrap();

    let res = left
        .contract_on_lanes(&right, &0, options, None, &mut lanes)
        .unwrap();
    let patch = res.get(&key).unwrap();
    assert!(
        patch.data().canonical_region().is_empty(),
        "masked lanes output patch must have empty canonical_region after re-masking"
    );
    let node0 = patch
        .data()
        .tensor(patch.data().node_index(&0).unwrap())
        .unwrap();
    let node0_vals = node0.to_vec::<f64>().unwrap();
    let s0_axis = node0
        .indices()
        .iter()
        .position(|idx| idx == &s0_out)
        .unwrap();
    let s0_dim = node0.indices()[s0_axis].dim;
    let stride: usize = node0.indices()[..s0_axis].iter().map(|i| i.dim).product();
    for (flat, &val) in node0_vals.iter().enumerate() {
        let coord = (flat / stride) % s0_dim;
        if coord != 0 {
            assert_eq!(
                val, 0.0,
                "lanes off-projector entry at coord {coord} must be exact 0.0, got {val}"
            );
        }
    }
    let touched_edge = patch.data().edge_between(&0, &1).unwrap();
    let touched_dim = patch.data().bond_index(touched_edge).unwrap().dim;
    assert!(
        touched_dim <= cap,
        "touched edge (0,1) on lanes must be truncated to <= {cap}, got {touched_dim}"
    );
    let untouched_edge = patch.data().edge_between(&2, &3).unwrap();
    let untouched_dim = patch.data().bond_index(untouched_edge).unwrap().dim;
    assert_eq!(
        untouched_dim, 4,
        "untouched edge (2,3) on lanes must stay at 4, got {untouched_dim}"
    );
    let err = patch
        .data()
        .to_dense()
        .unwrap()
        .sub(&serial_dense)
        .unwrap()
        .maxabs()
        .unwrap();
    assert!(
        err < 1e-11,
        "implicit-identity lanes vs serial dense error: {err:e}"
    );
}

#[test]
fn lane_contract_approximate_group_sum_matches_serial() {
    let (left, right, x, _y, _k0, _k1, z, _w) = make_contract_fixture::<f64>(2);
    let policy = SvdTruncationPolicy::new(1e-8)
        .with_relative()
        .with_squared_values()
        .with_discarded_tail_sum();
    let base_contraction = ContractionOptions::zipup()
        .with_svd_policy(policy)
        .with_max_bond_dim(8);

    for group_sum in [
        GroupSum::Pairwise {
            order: PairwiseSumOrder::Sequential,
        },
        GroupSum::Pairwise {
            order: PairwiseSumOrder::Balanced,
        },
        GroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Sequential),
        GroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Balanced),
    ] {
        let opts = PartitionedContractionOptions {
            contraction: base_contraction.clone(),
            group_sum,
            ..PartitionedContractionOptions::default()
        };
        let serial = left.contract(&right, &0, opts.clone()).expect("serial");
        let mut lanes = make_lanes(2);
        let on_lanes = left
            .contract_on_lanes(&right, &0, opts.clone(), None, &mut lanes)
            .expect("contract_on_lanes");
        let serial_dense = serial.to_treetn().unwrap().to_dense().unwrap();
        let lanes_dense = on_lanes.to_treetn().unwrap().to_dense().unwrap();
        let rel = lanes_dense.distance(&serial_dense).unwrap() / serial_dense.norm().unwrap();
        assert!(
            rel < 1e-10,
            "group_sum={group_sum:?}: lanes vs serial relative error {rel}"
        );

        // Verify non-empty projector patches clear canonical_region and keep
        // off-projector slices exact 0.0 on lanes.
        for (proj, patch) in on_lanes.iter() {
            assert!(!proj.is_empty());
            assert!(
                patch.data().canonical_region().is_empty(),
                "group_sum={group_sum:?}: non-empty projector on lanes must clear canonical_region"
            );
            let dense = patch.data().to_dense().unwrap();
            let indices = dense.indices();
            let vals = dense.to_vec::<f64>().unwrap();
            for (proj_idx, &proj_coord) in proj.iter() {
                let axis = indices
                    .iter()
                    .position(|idx| idx == proj_idx)
                    .expect("projected index present in dense tensor");
                let stride: usize = indices[..axis].iter().map(|idx| idx.dim()).product();
                let dim = proj_idx.dim();
                for (flat, &val) in vals.iter().enumerate() {
                    let coord = (flat / stride) % dim;
                    if coord != proj_coord {
                        assert_eq!(
                            val, 0.0,
                            "group_sum={group_sum:?}: off-projector entry at coord {coord} != {proj_coord} must be exact 0.0, got {val}"
                        );
                    }
                }
            }
        }

        let wanted = vec![Projector::from_pairs([(x.clone(), 0), (z.clone(), 0)]).unwrap()];
        let selected_serial = left
            .contract_selected(&right, &0, opts.clone(), &wanted)
            .expect("serial selected");
        let selected_lanes = left
            .contract_selected_on_lanes(&right, &0, opts, &wanted, None, &mut lanes)
            .expect("lanes selected");
        let s_dense = selected_serial
            .get(&wanted[0])
            .unwrap()
            .data()
            .to_dense()
            .unwrap();
        let l_dense = selected_lanes
            .get(&wanted[0])
            .unwrap()
            .data()
            .to_dense()
            .unwrap();
        let s_rel = l_dense.distance(&s_dense).unwrap() / s_dense.norm().unwrap();
        assert!(
            s_rel < 1e-10,
            "group_sum={group_sum:?} (selected): lanes vs serial relative error {s_rel}"
        );
    }
}

#[test]
fn lane_contract_group_sum_limit_refuses_approximate_methods() {
    let (left, right, _x, _y, _k0, _k1, _z, _w) = make_contract_fixture::<f64>(2);

    for max_bond_dim in [None, Some(2)] {
        let mut contraction = ContractionOptions::zipup();
        if let Some(cap) = max_bond_dim {
            contraction = contraction.with_max_bond_dim(cap);
        }
        for group_sum in [
            GroupSum::Pairwise {
                order: PairwiseSumOrder::Balanced,
            },
            GroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Sequential),
        ] {
            let opts = PartitionedContractionOptions {
                contraction: contraction.clone(),
                group_sum,
                group_sum_limit_bytes: 1,
                ..PartitionedContractionOptions::default()
            };
            let mut lanes = make_lanes(2);
            let err = left
                .contract_on_lanes(&right, &0, opts, None, &mut lanes)
                .unwrap_err();
            assert!(
                matches!(err, PartitionedTreeTNError::GroupSumLimit { .. }),
                "expected GroupSumLimit on lanes for {group_sum:?} (max_bond_dim={max_bond_dim:?}), got {err:?}"
            );
        }
    }
}

#[test]
fn lane_contract_sixteen_contributions_approximate_matches_serial() {
    // 6-node chains, bond 3 -> contribution bond <= 9; 16 patches all sum into
    // one output patch. Use a binding max_bond_dim = 4 (< 9) so truncation is
    // genuinely exercised on every add.
    let n_nodes = 6;
    let bond_dim = 3;
    let cap = 4;
    let k = DynIndex::new_dyn(16);
    let left_sites: Vec<DynIndex> = (0..n_nodes - 1).map(|_| DynIndex::new_dyn(2)).collect();
    let right_sites: Vec<DynIndex> = (0..n_nodes - 1).map(|_| DynIndex::new_dyn(2)).collect();

    let vals = |len: usize, seed: usize| -> Vec<f64> {
        (0..len)
            .map(|i| ((seed * 31 + i) as f64 * 0.617).sin())
            .collect()
    };

    let make_chain = |sites: &[DynIndex], seed: usize| -> TreeTN<IdxTensor, usize> {
        let bonds: Vec<DynIndex> = (0..n_nodes - 1)
            .map(|_| DynIndex::new_dyn(bond_dim))
            .collect();
        let mut tensors = Vec::with_capacity(n_nodes);
        let mut nodes = Vec::with_capacity(n_nodes);
        tensors.push(
            IdxTensor::from_dense(
                vec![k.clone(), bonds[0].clone()],
                vals(k.dim() * bond_dim, seed),
            )
            .unwrap(),
        );
        nodes.push(0);
        for i in 1..n_nodes - 1 {
            let len = bond_dim * sites[i - 1].dim() * bond_dim;
            tensors.push(
                IdxTensor::from_dense(
                    vec![bonds[i - 1].clone(), sites[i - 1].clone(), bonds[i].clone()],
                    vals(len, seed + i * 13),
                )
                .unwrap(),
            );
            nodes.push(i);
        }
        let last = n_nodes - 1;
        let len = bond_dim * sites[last - 1].dim();
        tensors.push(
            IdxTensor::from_dense(
                vec![bonds[last - 1].clone(), sites[last - 1].clone()],
                vals(len, seed + last * 13),
            )
            .unwrap(),
        );
        nodes.push(last);
        TreeTN::from_tensors(tensors, nodes).unwrap()
    };

    let split = |tree: &TreeTN<IdxTensor, usize>| -> PartitionedTreeTN<usize> {
        PartitionedTreeTN::from_subdomains(
            (0..k.dim())
                .map(|ik| {
                    let proj = Projector::from_pairs([(k.clone(), ik)]).unwrap();
                    SubDomainTreeTN::new(tree.clone(), proj).unwrap()
                })
                .collect(),
        )
        .unwrap()
    };

    let left = split(&make_chain(&left_sites, 1));
    let right = split(&make_chain(&right_sites, 100));

    let base_contraction = ContractionOptions::zipup().with_max_bond_dim(cap);
    for group_sum in [
        GroupSum::Pairwise {
            order: PairwiseSumOrder::Sequential,
        },
        GroupSum::Pairwise {
            order: PairwiseSumOrder::Balanced,
        },
        GroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Sequential),
        GroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Balanced),
    ] {
        let opts = PartitionedContractionOptions {
            contraction: base_contraction.clone(),
            group_sum,
            ..PartitionedContractionOptions::default()
        };
        let serial = left.contract(&right, &1, opts.clone()).expect("serial");
        let mut lanes = make_lanes(2);
        let on_lanes = left
            .contract_on_lanes(&right, &1, opts.clone(), None, &mut lanes)
            .expect("lanes");
        assert_eq!(on_lanes.len(), 1);
        let max_bond = on_lanes.iter().next().unwrap().1.max_bond_dim();
        assert!(
            max_bond <= cap,
            "16-contribution {group_sum:?} on lanes exceeded cap {cap}: {max_bond}"
        );
        let s_dense = serial.to_treetn().unwrap().to_dense().unwrap();
        let l_dense = on_lanes.to_treetn().unwrap().to_dense().unwrap();
        let rel = l_dense.distance(&s_dense).unwrap() / s_dense.norm().unwrap();
        assert!(
            rel < 1e-10,
            "16-contribution {group_sum:?}: lanes vs serial relative error {rel}"
        );

        let wanted = vec![Projector::new()];
        let selected_serial = left
            .contract_selected(&right, &1, opts.clone(), &wanted)
            .expect("serial selected");
        let selected_lanes = left
            .contract_selected_on_lanes(&right, &1, opts, &wanted, None, &mut lanes)
            .expect("lanes selected");
        assert_eq!(selected_lanes.len(), 1);
        let sel_max_bond = selected_lanes.iter().next().unwrap().1.max_bond_dim();
        assert!(
            sel_max_bond <= cap,
            "16-contribution selected {group_sum:?} on lanes exceeded cap {cap}: {sel_max_bond}"
        );
        let ss_dense = selected_serial.to_treetn().unwrap().to_dense().unwrap();
        let sl_dense = selected_lanes.to_treetn().unwrap().to_dense().unwrap();
        let sel_rel = sl_dense.distance(&ss_dense).unwrap() / ss_dense.norm().unwrap();
        assert!(
            sel_rel < 1e-10,
            "16-contribution selected {group_sum:?}: lanes vs serial relative error {sel_rel}"
        );
    }
}
