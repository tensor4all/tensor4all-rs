//! Tests for `partitioned_linsolve_on_lanes` (#1495):
//! - `PatchLocal` parity with serial `partitioned_linsolve` (values, result fields,
//!   coverage preservation, absent operator blocks, unsupported init patches) and
//!   bit-for-bit determinism across 1, 2, and 4 lanes.
//! - `PatchLocal` zero-global-engine-entry verification (holding the process-global
//!   backend while running multi-lane solves).
//! - `PatchLocal` canonical output ordering and canonical first-error determinism
//!   independent of lane count and `DynIndex` allocation order.
//! - `GlobalKrylov` serial fallback bit-for-bit agreement with serial
//!   `partitioned_linsolve`.

use std::collections::HashMap;
use std::error::Error;
use std::sync::mpsc;
use std::time::Duration;

use hataori_tenferro::TenferroLanes;
use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tensor4all_core::krylov::{CgOptions, KrylovError};
use tensor4all_core::{AnyScalar, DynIndex, IdxTensor, TensorVectorSpace};
use tensor4all_partitionedtreetn::{
    partitioned_linsolve, partitioned_linsolve_on_lanes, LinsolveRoute, PartitionedLinsolveResult,
    PartitionedTreeTN, PartitionedTreeTNError, Projector, SubDomainTreeTN,
};
use tensor4all_tensorbackend::with_default_backend;
use tensor4all_treetn::{IndexMapping, LinsolveOptions, LocalSolver, ResidualEnrichment, TreeTN};

fn make_lanes(count: usize) -> TenferroLanes {
    let engines = (0..count).map(|_| CpuEngine::serial()).collect();
    TenferroLanes::new(engines).expect("one serial CpuEngine per lane")
}

fn make_state_patch(
    s0: &DynIndex,
    s1: &DynIndex,
    p: usize,
    vals: &[Complex64],
) -> SubDomainTreeTN<usize> {
    let mut v0 = vec![Complex64::new(0.0, 0.0); s0.dim];
    v0[p] = Complex64::new(1.0, 0.0);
    let bond = DynIndex::new_dyn(1);
    let t0 = IdxTensor::from_dense(vec![s0.clone(), bond.clone()], v0).unwrap();
    let t1 = IdxTensor::from_dense(vec![bond.clone(), s1.clone()], vals.to_vec()).unwrap();
    let mut tree = TreeTN::<IdxTensor, usize>::new();
    let n0 = tree.add_tensor(0, t0).unwrap();
    let n1 = tree.add_tensor(1, t1).unwrap();
    tree.connect(n0, &bond, n1, &bond).unwrap();
    let proj = Projector::from_pairs([(s0.clone(), p)]).unwrap();
    SubDomainTreeTN::new(tree, proj).unwrap()
}

fn make_op_block(
    s0_out: &DynIndex,
    s0_in: &DynIndex,
    s1_out: &DynIndex,
    s1_in: &DynIndex,
    p_out: usize,
    p_in: usize,
    m1: &[Complex64; 4],
) -> SubDomainTreeTN<usize> {
    let mut m0 = vec![Complex64::new(0.0, 0.0); s0_out.dim * s0_in.dim];
    m0[p_out + s0_out.dim * p_in] = Complex64::new(1.0, 0.0);
    let bond = DynIndex::new_dyn(1);
    let t0 = IdxTensor::from_dense(vec![s0_out.clone(), s0_in.clone(), bond.clone()], m0).unwrap();
    let t1 = IdxTensor::from_dense(
        vec![bond.clone(), s1_out.clone(), s1_in.clone()],
        m1.to_vec(),
    )
    .unwrap();
    let mut tree = TreeTN::<IdxTensor, usize>::new();
    let n0 = tree.add_tensor(0, t0).unwrap();
    let n1 = tree.add_tensor(1, t1).unwrap();
    tree.connect(n0, &bond, n1, &bond).unwrap();
    let proj = Projector::from_pairs([(s0_out.clone(), p_out), (s0_in.clone(), p_in)]).unwrap();
    SubDomainTreeTN::new(tree, proj).unwrap()
}

fn mat_vec2(m: &[Complex64; 4], v: &[Complex64; 2]) -> [Complex64; 2] {
    [m[0] * v[0] + m[2] * v[1], m[1] * v[0] + m[3] * v[1]]
}

#[allow(clippy::type_complexity)]
fn make_mappings(
    s0: &DynIndex,
    s1: &DynIndex,
    s0_in: &DynIndex,
    s0_out: &DynIndex,
    s1_in: &DynIndex,
    s1_out: &DynIndex,
) -> (
    HashMap<usize, IndexMapping<DynIndex>>,
    HashMap<usize, IndexMapping<DynIndex>>,
) {
    let mut in_map = HashMap::new();
    in_map.insert(
        0usize,
        IndexMapping {
            true_index: s0.clone(),
            internal_index: s0_in.clone(),
        },
    );
    in_map.insert(
        1usize,
        IndexMapping {
            true_index: s1.clone(),
            internal_index: s1_in.clone(),
        },
    );
    let mut out_map = HashMap::new();
    out_map.insert(
        0usize,
        IndexMapping {
            true_index: s0.clone(),
            internal_index: s0_out.clone(),
        },
    );
    out_map.insert(
        1usize,
        IndexMapping {
            true_index: s1.clone(),
            internal_index: s1_out.clone(),
        },
    );
    (in_map, out_map)
}

fn assert_results_bit_identical(
    actual: &PartitionedLinsolveResult<usize>,
    expected: &PartitionedLinsolveResult<usize>,
    node_count: usize,
) {
    assert_eq!(actual.route, expected.route);
    assert_eq!(actual.converged, expected.converged);
    assert_eq!(actual.residual.to_bits(), expected.residual.to_bits());
    assert_eq!(actual.krylov_iterations, expected.krylov_iterations);
    assert_eq!(actual.sweeps, expected.sweeps);
    assert_eq!(actual.patch_residuals.len(), expected.patch_residuals.len());
    for ((ap, ar), (ep, er)) in actual
        .patch_residuals
        .iter()
        .zip(expected.patch_residuals.iter())
    {
        assert_eq!(ap, ep);
        assert_eq!(ar.to_bits(), er.to_bits());
    }
    assert_eq!(actual.solution.coverage(), expected.solution.coverage());
    assert_eq!(actual.solution.len(), expected.solution.len());
    let actual_keys: Vec<Projector> = actual.solution.iter().map(|(p, _)| p.clone()).collect();
    let expected_keys: Vec<Projector> = expected.solution.iter().map(|(p, _)| p.clone()).collect();
    assert_eq!(actual_keys, expected_keys);

    for key in &expected_keys {
        let ap = actual.solution.get(key).unwrap();
        let ep = expected.solution.get(key).unwrap();
        assert_eq!(ap.data().link_dims(), ep.data().link_dims());
        for node in 0..node_count {
            let a_idx = ap.data().node_index(&node).unwrap();
            let e_idx = ep.data().node_index(&node).unwrap();
            let a_vals = ap
                .data()
                .tensor(a_idx)
                .unwrap()
                .to_vec::<Complex64>()
                .unwrap();
            let e_vals = ep
                .data()
                .tensor(e_idx)
                .unwrap()
                .to_vec::<Complex64>()
                .unwrap();
            assert_eq!(a_vals.len(), e_vals.len());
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

#[test]
fn patch_local_lanes_match_serial_preserve_coverage_and_are_lane_count_invariant() {
    let s0 = DynIndex::new_dyn(4);
    let s1 = DynIndex::new_dyn(2);
    let s0_in = DynIndex::new_dyn(4);
    let s0_out = DynIndex::new_dyn(4);
    let s1_in = DynIndex::new_dyn(2);
    let s1_out = DynIndex::new_dyn(2);
    let (in_map, out_map) = make_mappings(&s0, &s1, &s0_in, &s0_out, &s1_in, &s1_out);

    let p0 = Projector::from_pairs([(s0.clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(s0.clone(), 1)]).unwrap();
    let p2 = Projector::from_pairs([(s0.clone(), 2)]).unwrap();
    let p3 = Projector::from_pairs([(s0.clone(), 3)]).unwrap();

    let x0 = [Complex64::new(1.2, -0.4), Complex64::new(-0.3, 0.8)];
    let x1 = [Complex64::new(-0.5, 0.6), Complex64::new(0.9, 0.2)];
    let x2 = [Complex64::new(0.4, 0.3), Complex64::new(-0.7, -0.5)];
    let x_exact = PartitionedTreeTN::from_subdomains(vec![
        make_state_patch(&s0, &s1, 0, &x0),
        make_state_patch(&s0, &s1, 1, &x1),
        make_state_patch(&s0, &s1, 2, &x2),
    ])
    .unwrap();

    let m00 = [
        Complex64::new(0.2, 0.05),
        Complex64::new(-0.04, 0.06),
        Complex64::new(0.03, -0.02),
        Complex64::new(0.15, -0.05),
    ];
    let m11 = [
        Complex64::new(0.18, -0.03),
        Complex64::new(0.05, 0.02),
        Complex64::new(-0.02, 0.04),
        Complex64::new(0.22, 0.01),
    ];
    // Patch 2 has NO operator block (reduces to a0 * x_2 = b_2); patch 3 is unsupported.
    let op_diag = PartitionedTreeTN::from_subdomains(vec![
        make_op_block(&s0_out, &s0_in, &s1_out, &s1_in, 0, 0, &m00),
        make_op_block(&s0_out, &s0_in, &s1_out, &s1_in, 1, 1, &m11),
    ])
    .unwrap();

    let ax0 = mat_vec2(&m00, &x0);
    let ax1 = mat_vec2(&m11, &x1);
    let a0 = Complex64::new(1.5, -0.2);
    let a1 = Complex64::new(-1.0, 0.0);
    let rhs = PartitionedTreeTN::from_subdomains(vec![
        make_state_patch(
            &s0,
            &s1,
            0,
            &[a0 * x0[0] + a1 * ax0[0], a0 * x0[1] + a1 * ax0[1]],
        ),
        make_state_patch(
            &s0,
            &s1,
            1,
            &[a0 * x1[0] + a1 * ax1[0], a0 * x1[1] + a1 * ax1[1]],
        ),
        make_state_patch(&s0, &s1, 2, &[a0 * x2[0], a0 * x2[1]]),
    ])
    .unwrap()
    .with_coverage(vec![p0.clone(), p1.clone(), p2.clone()])
    .unwrap();

    let init = PartitionedTreeTN::from_subdomains(vec![
        make_state_patch(&s0, &s1, 0, &[Complex64::new(0.0, 0.0); 2]),
        make_state_patch(&s0, &s1, 3, &[Complex64::new(9.0, 1.0); 2]),
    ])
    .unwrap();

    let tol = 1e-9;
    let options = LinsolveOptions::default()
        .with_coefficients(
            AnyScalar::new_complex(a0.re, a0.im),
            AnyScalar::new_complex(a1.re, a1.im),
        )
        .with_nfullsweeps(6)
        .with_gmres_tol(1e-11)
        .with_convergence_tol(tol);

    let serial_res = partitioned_linsolve(
        &op_diag,
        &rhs,
        init.clone(),
        &0usize,
        options.clone(),
        Some(in_map.clone()),
        Some(out_map.clone()),
    )
    .unwrap();

    let mut lanes1 = make_lanes(1);
    let ref_lane1 = partitioned_linsolve_on_lanes(
        &mut lanes1,
        &op_diag,
        &rhs,
        init.clone(),
        &0usize,
        options.clone(),
        Some(in_map.clone()),
        Some(out_map.clone()),
    )
    .unwrap();

    assert_eq!(ref_lane1.route, LinsolveRoute::PatchLocal);
    assert_eq!(ref_lane1.krylov_iterations, 0);
    assert!(ref_lane1.converged);
    assert!(ref_lane1.residual <= 10.0 * tol);
    assert_eq!(ref_lane1.solution.coverage(), rhs.coverage());
    assert_eq!(serial_res.solution.coverage(), rhs.coverage());
    assert!(ref_lane1.solution.contains(&p0));
    assert!(ref_lane1.solution.contains(&p1));
    assert!(ref_lane1.solution.contains(&p2));
    assert!(!ref_lane1.solution.contains(&p3));

    // Patch metadata in canonical order: p0, p1, p2; patch 2 has 0 sweeps & 0.0 residual.
    assert_eq!(
        ref_lane1
            .patch_residuals
            .iter()
            .map(|(p, _)| p.clone())
            .collect::<Vec<_>>(),
        vec![p0.clone(), p1.clone(), p2.clone()]
    );
    assert_eq!(ref_lane1.sweeps[2], (p2.clone(), 0));
    assert_eq!(ref_lane1.patch_residuals[2], (p2, 0.0));

    let diff_vs_exact = ref_lane1
        .solution
        .axpby(
            AnyScalar::new_real(1.0),
            &x_exact,
            AnyScalar::new_real(-1.0),
        )
        .unwrap();
    assert_eq!(diff_vs_exact.len(), 3);
    assert_eq!(diff_vs_exact.coverage(), rhs.coverage());
    let err_vs_exact = diff_vs_exact
        .iter()
        .fold(0.0_f64, |acc, (_, p)| acc.hypot(p.norm().unwrap()));
    assert!(
        err_vs_exact <= 10.0 * tol,
        "err vs exact = {err_vs_exact:e}"
    );

    let diff_vs_serial = ref_lane1
        .solution
        .axpby(
            AnyScalar::new_real(1.0),
            &serial_res.solution,
            AnyScalar::new_real(-1.0),
        )
        .unwrap();
    assert_eq!(diff_vs_serial.len(), 3);
    assert_eq!(diff_vs_serial.coverage(), rhs.coverage());
    let err_vs_serial = diff_vs_serial
        .iter()
        .fold(0.0_f64, |acc, (_, p)| acc.hypot(p.norm().unwrap()));
    assert!(
        err_vs_serial <= 10.0 * tol,
        "err vs serial = {err_vs_serial:e}"
    );

    // 2 lanes and 4 lanes must match 1 lane bit for bit.
    for lane_count in [2usize, 4] {
        let mut lanes = make_lanes(lane_count);
        let res = partitioned_linsolve_on_lanes(
            &mut lanes,
            &op_diag,
            &rhs,
            init.clone(),
            &0usize,
            options.clone(),
            Some(in_map.clone()),
            Some(out_map.clone()),
        )
        .unwrap();
        assert_results_bit_identical(&res, &ref_lane1, 2);
    }
}

#[test]
fn patch_local_lanes_never_enter_global_backend() {
    let s0 = DynIndex::new_dyn(3);
    let s1 = DynIndex::new_dyn(2);
    let s0_in = DynIndex::new_dyn(3);
    let s0_out = DynIndex::new_dyn(3);
    let s1_in = DynIndex::new_dyn(2);
    let s1_out = DynIndex::new_dyn(2);
    let (in_map, out_map) = make_mappings(&s0, &s1, &s0_in, &s0_out, &s1_in, &s1_out);

    let m00 = [
        Complex64::new(0.2, 0.05),
        Complex64::new(-0.04, 0.06),
        Complex64::new(0.03, -0.02),
        Complex64::new(0.15, -0.05),
    ];
    let m11 = [
        Complex64::new(0.18, -0.03),
        Complex64::new(0.05, 0.02),
        Complex64::new(-0.02, 0.04),
        Complex64::new(0.22, 0.01),
    ];
    let op_diag = PartitionedTreeTN::from_subdomains(vec![
        make_op_block(&s0_out, &s0_in, &s1_out, &s1_in, 0, 0, &m00),
        make_op_block(&s0_out, &s0_in, &s1_out, &s1_in, 1, 1, &m11),
    ])
    .unwrap();
    let rhs = PartitionedTreeTN::from_subdomains(vec![
        make_state_patch(
            &s0,
            &s1,
            0,
            &[Complex64::new(1.0, 0.2), Complex64::new(-0.4, 0.5)],
        ),
        make_state_patch(
            &s0,
            &s1,
            1,
            &[Complex64::new(-0.3, 0.7), Complex64::new(0.8, -0.1)],
        ),
        make_state_patch(
            &s0,
            &s1,
            2,
            &[Complex64::new(0.6, -0.2), Complex64::new(0.2, 0.9)],
        ),
    ])
    .unwrap();
    let init = PartitionedTreeTN::from_subdomains(vec![make_state_patch(
        &s0,
        &s1,
        0,
        &[Complex64::new(0.1, 0.0), Complex64::new(0.2, 0.0)],
    )])
    .unwrap();

    let mals_opts = LinsolveOptions::default()
        .with_coefficients(AnyScalar::new_real(1.0), AnyScalar::new_real(-1.0))
        .with_nfullsweeps(4)
        .with_convergence_tol(1e-8);
    let als_opts = LinsolveOptions::default()
        .with_nsite(1)
        .with_coefficients(AnyScalar::new_real(1.0), AnyScalar::new_real(-1.0))
        .with_nfullsweeps(4)
        .with_convergence_tol(1e-8)
        .with_enrichment(
            ResidualEnrichment::default()
                .with_max_added(2)
                .with_cutoff(1e-10)
                .with_max_bond_dim(4),
        );

    let (mals_res, als_res) = with_default_backend(|_global| {
        let (tx, rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let mut lanes = make_lanes(2);
            let r1 = partitioned_linsolve_on_lanes(
                &mut lanes,
                &op_diag,
                &rhs,
                init.clone(),
                &0usize,
                mals_opts,
                Some(in_map.clone()),
                Some(out_map.clone()),
            )
            .unwrap();
            let r2 = partitioned_linsolve_on_lanes(
                &mut lanes,
                &op_diag,
                &rhs,
                init,
                &0usize,
                als_opts,
                Some(in_map),
                Some(out_map),
            )
            .unwrap();
            let _ = tx.send((r1, r2));
        });
        let out = rx
            .recv_timeout(Duration::from_secs(20))
            .expect("PatchLocal partitioned_linsolve_on_lanes blocked on global backend");
        worker.join().unwrap();
        out
    });

    assert_eq!(mals_res.route, LinsolveRoute::PatchLocal);
    assert!(mals_res.converged);
    assert!(mals_res.residual < 1e-7);
    assert_eq!(als_res.route, LinsolveRoute::PatchLocal);
    assert!(als_res.converged);
    assert!(als_res.residual < 1e-7);
}

#[test]
fn patch_local_first_error_is_canonical_across_lane_counts_and_index_allocation_orders() {
    // Build the same two-patch failing system under two reversed DynIndex allocation orders:
    // - Patch A (projected on node 0, coord 0): negative-definite operator with CG -> TreeTN(NonPositiveCurvature).
    // - Patch B (projected on node 0, coord 1): absent operator block with a0 = 0 -> InvalidOptions (fast failure!).
    // Regardless of lane count (1, 2, 4) or DynIndex allocation order, Patch A precedes Patch B in
    // canonical order, so TreeTN(NonPositiveCurvature) must be returned; swapping them must return InvalidOptions.
    for reversed_alloc in [false, true] {
        let (s0, s1) = if reversed_alloc {
            let s1 = DynIndex::new_dyn(2);
            let s0 = DynIndex::new_dyn(2);
            (s0, s1)
        } else {
            let s0 = DynIndex::new_dyn(2);
            let s1 = DynIndex::new_dyn(2);
            (s0, s1)
        };
        let (s0_in, s0_out, s1_in, s1_out) = (
            DynIndex::new_dyn(2),
            DynIndex::new_dyn(2),
            DynIndex::new_dyn(2),
            DynIndex::new_dyn(2),
        );
        let (in_map, out_map) = make_mappings(&s0, &s1, &s0_in, &s0_out, &s1_in, &s1_out);

        let neg_def = [
            Complex64::new(-2.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(-3.0, 0.0),
        ];
        let rhs = PartitionedTreeTN::from_subdomains(vec![
            make_state_patch(
                &s0,
                &s1,
                0,
                &[Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)],
            ),
            make_state_patch(
                &s0,
                &s1,
                1,
                &[Complex64::new(3.0, 0.0), Complex64::new(4.0, 0.0)],
            ),
        ])
        .unwrap();
        let init = PartitionedTreeTN::from_subdomains(vec![
            make_state_patch(&s0, &s1, 0, &[Complex64::new(0.0, 0.0); 2]),
            make_state_patch(&s0, &s1, 1, &[Complex64::new(0.0, 0.0); 2]),
        ])
        .unwrap();

        let cg_opts = LinsolveOptions::default()
            .with_coefficients(AnyScalar::new_real(0.0), AnyScalar::new_real(1.0))
            .with_nfullsweeps(2)
            .with_local_solver(LocalSolver::Cg(CgOptions::default()));

        // Case 1: patch 0 fails with CG NonPositiveCurvature (slow), patch 1 fails with InvalidOptions (fast).
        let op_first_cg = PartitionedTreeTN::from_subdomain(make_op_block(
            &s0_out, &s0_in, &s1_out, &s1_in, 0, 0, &neg_def,
        ))
        .unwrap();
        for lane_count in [1usize, 2, 4] {
            let mut lanes = make_lanes(lane_count);
            let err = partitioned_linsolve_on_lanes(
                &mut lanes,
                &op_first_cg,
                &rhs,
                init.clone(),
                &0usize,
                cg_opts.clone(),
                Some(in_map.clone()),
                Some(out_map.clone()),
            )
            .unwrap_err();
            assert!(
                matches!(err, PartitionedTreeTNError::TreeTN { .. }),
                "lane_count={lane_count}, reversed_alloc={reversed_alloc}: expected TreeTN error from canonical patch 0, got {err:?}"
            );
            // Verify Error::source() preserves KrylovError::NonPositiveCurvature across crate boundaries.
            let mut cursor: Option<&(dyn Error + 'static)> = Some(&err);
            let mut found_non_pos = false;
            while let Some(e) = cursor {
                if let Some(KrylovError::NonPositiveCurvature { .. }) =
                    e.downcast_ref::<KrylovError>()
                {
                    found_non_pos = true;
                    break;
                }
                cursor = e.source();
            }
            assert!(
                found_non_pos,
                "Error::source() chain lost KrylovError::NonPositiveCurvature"
            );
        }

        // Case 2: patch 0 has no operator block (InvalidOptions), patch 1 has negative-definite CG.
        let op_second_cg = PartitionedTreeTN::from_subdomain(make_op_block(
            &s0_out, &s0_in, &s1_out, &s1_in, 1, 1, &neg_def,
        ))
        .unwrap();
        for lane_count in [1usize, 2, 4] {
            let mut lanes = make_lanes(lane_count);
            let err = partitioned_linsolve_on_lanes(
                &mut lanes,
                &op_second_cg,
                &rhs,
                init.clone(),
                &0usize,
                cg_opts.clone(),
                Some(in_map.clone()),
                Some(out_map.clone()),
            )
            .unwrap_err();
            assert!(
                matches!(err, PartitionedTreeTNError::InvalidOptions { .. }),
                "lane_count={lane_count}, reversed_alloc={reversed_alloc}: expected InvalidOptions from canonical patch 0, got {err:?}"
            );
        }
    }
}

#[test]
fn global_krylov_fallback_agrees_bit_for_bit_with_serial() {
    let s0 = DynIndex::new_dyn(3);
    let s1 = DynIndex::new_dyn(2);
    let s0_in = DynIndex::new_dyn(3);
    let s0_out = DynIndex::new_dyn(3);
    let s1_in = DynIndex::new_dyn(2);
    let s1_out = DynIndex::new_dyn(2);
    let (in_map, out_map) = make_mappings(&s0, &s1, &s0_in, &s0_out, &s1_in, &s1_out);

    let m00 = [
        Complex64::new(0.2, 0.05),
        Complex64::new(-0.04, 0.06),
        Complex64::new(0.03, -0.02),
        Complex64::new(0.15, -0.05),
    ];
    let m11 = [
        Complex64::new(0.18, -0.03),
        Complex64::new(0.05, 0.02),
        Complex64::new(-0.02, 0.04),
        Complex64::new(0.22, 0.01),
    ];
    let m01 = [
        Complex64::new(0.12, -0.04),
        Complex64::new(0.03, 0.05),
        Complex64::new(-0.04, 0.01),
        Complex64::new(0.09, 0.02),
    ];
    let m10 = [
        Complex64::new(-0.08, 0.03),
        Complex64::new(0.04, -0.02),
        Complex64::new(0.05, 0.02),
        Complex64::new(-0.11, -0.03),
    ];

    let op_coupled = PartitionedTreeTN::from_subdomains(vec![
        make_op_block(&s0_out, &s0_in, &s1_out, &s1_in, 0, 0, &m00),
        make_op_block(&s0_out, &s0_in, &s1_out, &s1_in, 1, 1, &m11),
        make_op_block(&s0_out, &s0_in, &s1_out, &s1_in, 0, 1, &m01),
        make_op_block(&s0_out, &s0_in, &s1_out, &s1_in, 1, 0, &m10),
    ])
    .unwrap();

    let x0 = [Complex64::new(1.2, -0.4), Complex64::new(-0.3, 0.8)];
    let x1 = [Complex64::new(-0.5, 0.6), Complex64::new(0.9, 0.2)];
    let ax0 = [
        mat_vec2(&m00, &x0)[0] + mat_vec2(&m01, &x1)[0],
        mat_vec2(&m00, &x0)[1] + mat_vec2(&m01, &x1)[1],
    ];
    let ax1 = [
        mat_vec2(&m10, &x0)[0] + mat_vec2(&m11, &x1)[0],
        mat_vec2(&m10, &x0)[1] + mat_vec2(&m11, &x1)[1],
    ];
    let rhs = PartitionedTreeTN::from_subdomains(vec![
        make_state_patch(&s0, &s1, 0, &[x0[0] - ax0[0], x0[1] - ax0[1]]),
        make_state_patch(&s0, &s1, 1, &[x1[0] - ax1[0], x1[1] - ax1[1]]),
    ])
    .unwrap();
    let init = PartitionedTreeTN::from_subdomains(vec![
        make_state_patch(&s0, &s1, 0, &[Complex64::new(0.0, 0.0); 2]),
        make_state_patch(&s0, &s1, 1, &[Complex64::new(0.0, 0.0); 2]),
    ])
    .unwrap();

    let options = LinsolveOptions::default()
        .with_coefficients(AnyScalar::new_real(1.0), AnyScalar::new_real(-1.0))
        .with_nfullsweeps(6)
        .with_gmres_tol(1e-8)
        .with_gmres_restart_dim(15)
        .with_gmres_max_restarts(20)
        .with_convergence_tol(1e-8);

    let serial = partitioned_linsolve(
        &op_coupled,
        &rhs,
        init.clone(),
        &0usize,
        options.clone(),
        Some(in_map.clone()),
        Some(out_map.clone()),
    )
    .unwrap();
    assert_eq!(serial.route, LinsolveRoute::GlobalKrylov);
    assert!(serial.converged);

    for lane_count in [1usize, 2, 4] {
        let mut lanes = make_lanes(lane_count);
        let on_lanes = partitioned_linsolve_on_lanes(
            &mut lanes,
            &op_coupled,
            &rhs,
            init.clone(),
            &0usize,
            options.clone(),
            Some(in_map.clone()),
            Some(out_map.clone()),
        )
        .unwrap();
        assert_results_bit_identical(&on_lanes, &serial, 2);
    }
}

#[test]
fn partitioned_linsolve_on_lanes_validation_errors() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let empty: PartitionedTreeTN<usize> = PartitionedTreeTN::new();
    let non_empty = PartitionedTreeTN::from_subdomain(make_state_patch(
        &s0,
        &s1,
        0,
        &[Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
    ))
    .unwrap();
    let mut lanes = make_lanes(2);

    // Empty RHS -> Empty.
    let err = partitioned_linsolve_on_lanes(
        &mut lanes,
        &empty,
        &empty,
        empty.clone(),
        &0usize,
        LinsolveOptions::default(),
        None,
        None,
    )
    .unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::Empty));

    // Half-specified mappings -> InvalidOptions.
    let err = partitioned_linsolve_on_lanes(
        &mut lanes,
        &empty,
        &non_empty,
        non_empty.clone(),
        &0usize,
        LinsolveOptions::default(),
        Some(HashMap::new()),
        None,
    )
    .unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::InvalidOptions { .. }));

    // Absent operator block with gradient-tracked a0 fails in `scale_treetn_on_session`
    // and preserves `IdxTensorError` in the `Error::source()` chain.
    let tracked_a0 = AnyScalar::new_real(2.0).enable_grad().unwrap();
    let err = partitioned_linsolve_on_lanes(
        &mut lanes,
        &empty,
        &non_empty,
        non_empty.clone(),
        &0usize,
        LinsolveOptions::default().with_coefficients(tracked_a0, AnyScalar::new_real(1.0)),
        None,
        None,
    )
    .unwrap_err();
    let mut has_idx_tensor_source = false;
    let mut cur: Option<&(dyn std::error::Error + 'static)> = std::error::Error::source(&err);
    while let Some(src) = cur {
        if src
            .downcast_ref::<tensor4all_core::IdxTensorError>()
            .is_some()
        {
            has_idx_tensor_source = true;
            break;
        }
        cur = src.source();
    }
    assert!(
        has_idx_tensor_source,
        "expected IdxTensorError in Error::source() chain, got: {err:?}"
    );
}
