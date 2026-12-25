use std::collections::HashMap;

use num_complex::Complex64;
use tensor4all_core::{AnyScalar, DynIndex, IdxTensor, TensorVectorSpace};
use tensor4all_partitionedtreetn::{
    linsolve_route, partitioned_linsolve, LinsolveRoute, PartitionedTreeTN, PartitionedTreeTNError,
    Projector, SubDomainTreeTN,
};
use tensor4all_treetn::{
    square_linsolve, IndexMapping, LinsolveOptions, TreeTN, TruncationOptions,
};

/// Build a 2-site complex TreeTN on sites `(s0, s1)` with bond dimension 1
/// from a column-major dense array of length `s0.dim * s1.dim` where only
/// coordinate `p` on `s0` is nonzero (`vals` has length `s1.dim`).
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

/// Build a 2-site complex MPO block `A_{p_out, p_in}` acting on `(s0, s1)`
/// with a `2x2` complex matrix `m1` (column-major: `[m00, m10, m01, m11]`) on `s1`.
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

#[test]
fn routes_and_global_residual() {
    let s0 = DynIndex::new_dyn(3);
    let s1 = DynIndex::new_dyn(2);
    let s0_in = DynIndex::new_dyn(3);
    let s0_out = DynIndex::new_dyn(3);
    let s1_in = DynIndex::new_dyn(2);
    let s1_out = DynIndex::new_dyn(2);

    let p0 = Projector::from_pairs([(s0.clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(s0.clone(), 1)]).unwrap();
    let p2 = Projector::from_pairs([(s0.clone(), 2)]).unwrap();

    // Manufactured complex solution on patches 0 and 1 (patch 2 is unsupported).
    let x0 = [Complex64::new(1.2, -0.4), Complex64::new(-0.3, 0.8)];
    let x1 = [Complex64::new(-0.5, 0.6), Complex64::new(0.9, 0.2)];
    let x_exact = PartitionedTreeTN::from_subdomains(vec![
        make_state_patch(&s0, &s1, 0, &x0),
        make_state_patch(&s0, &s1, 1, &x1),
    ])
    .unwrap();

    // 1. TensorVectorSpace exact inner product and axpby_truncated.
    let y0 = [Complex64::new(0.4, 0.5), Complex64::new(0.7, -0.1)];
    let y_part =
        PartitionedTreeTN::from_subdomains(vec![make_state_patch(&s0, &s1, 0, &y0)]).unwrap();
    let expected_inner = x0[0].conj() * y0[0] + x0[1].conj() * y0[1];
    let got_inner = x_exact.inner_product(&y_part).unwrap();
    assert!((got_inner.real() - expected_inner.re).abs() < 1e-12);
    assert!((got_inner.imag() - expected_inner.im).abs() < 1e-12);

    let a_coef = AnyScalar::new_complex(2.0, -0.5);
    let b_coef = AnyScalar::new_complex(-1.0, 0.25);
    let comb = x_exact
        .axpby_truncated(
            a_coef,
            &y_part,
            b_coef,
            &0usize,
            TruncationOptions::default(),
        )
        .unwrap();
    let expected_p0 = [
        Complex64::new(2.0, -0.5) * x0[0] + Complex64::new(-1.0, 0.25) * y0[0],
        Complex64::new(2.0, -0.5) * x0[1] + Complex64::new(-1.0, 0.25) * y0[1],
    ];
    let expected_p1 = [
        Complex64::new(2.0, -0.5) * x1[0],
        Complex64::new(2.0, -0.5) * x1[1],
    ];
    let expected_comb = PartitionedTreeTN::from_subdomains(vec![
        make_state_patch(&s0, &s1, 0, &expected_p0),
        make_state_patch(&s0, &s1, 1, &expected_p1),
    ])
    .unwrap();
    let comb_diff = comb
        .axpby(
            AnyScalar::new_real(1.0),
            &expected_comb,
            AnyScalar::new_real(-1.0),
        )
        .unwrap();
    assert!(comb_diff.norm().unwrap() < 1e-12);

    // Operator blocks on s1 (small norms so I - A is well-conditioned).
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

    let mut input_mapping = HashMap::new();
    input_mapping.insert(
        0usize,
        IndexMapping {
            true_index: s0.clone(),
            internal_index: s0_in.clone(),
        },
    );
    input_mapping.insert(
        1usize,
        IndexMapping {
            true_index: s1.clone(),
            internal_index: s1_in.clone(),
        },
    );
    let mut output_mapping = HashMap::new();
    output_mapping.insert(
        0usize,
        IndexMapping {
            true_index: s0.clone(),
            internal_index: s0_out.clone(),
        },
    );
    output_mapping.insert(
        1usize,
        IndexMapping {
            true_index: s1.clone(),
            internal_index: s1_out.clone(),
        },
    );

    // Initial guess includes an unsupported patch p2 (no operator block, no rhs block).
    let init = PartitionedTreeTN::from_subdomains(vec![
        make_state_patch(&s0, &s1, 0, &[Complex64::new(0.0, 0.0); 2]),
        make_state_patch(&s0, &s1, 1, &[Complex64::new(0.0, 0.0); 2]),
        make_state_patch(
            &s0,
            &s1,
            2,
            &[Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)],
        ),
    ])
    .unwrap();

    let tolerance = 1e-8;
    let options = LinsolveOptions::default()
        .with_coefficients(AnyScalar::new_real(1.0), AnyScalar::new_real(-1.0))
        .with_nfullsweeps(6)
        .with_gmres_tol(tolerance)
        .with_gmres_restart_dim(15)
        .with_gmres_max_restarts(20)
        .with_convergence_tol(tolerance);

    // 2. Decoupled operator -> LinsolveRoute::PatchLocal.
    let op_diag = PartitionedTreeTN::from_subdomains(vec![
        make_op_block(&s0_out, &s0_in, &s1_out, &s1_in, 0, 0, &m00),
        make_op_block(&s0_out, &s0_in, &s1_out, &s1_in, 1, 1, &m11),
    ])
    .unwrap();
    let ax0_diag = mat_vec2(&m00, &x0);
    let ax1_diag = mat_vec2(&m11, &x1);
    let b_diag = PartitionedTreeTN::from_subdomains(vec![
        make_state_patch(&s0, &s1, 0, &[x0[0] - ax0_diag[0], x0[1] - ax0_diag[1]]),
        make_state_patch(&s0, &s1, 1, &[x1[0] - ax1_diag[0], x1[1] - ax1_diag[1]]),
    ])
    .unwrap();

    let local_res = partitioned_linsolve(
        &op_diag,
        &b_diag,
        init.clone(),
        &0usize,
        options.clone(),
        Some(input_mapping.clone()),
        Some(output_mapping.clone()),
    )
    .unwrap();
    assert_eq!(local_res.route, LinsolveRoute::PatchLocal);
    assert_eq!(local_res.krylov_iterations, 0);
    assert!(local_res.converged);
    assert!(local_res.residual.expect("residual computed") <= 10.0 * tolerance);
    assert!(local_res.solution.contains(&p0));
    assert!(local_res.solution.contains(&p1));
    assert!(!local_res.solution.contains(&p2));
    let local_err = local_res
        .solution
        .axpby(
            AnyScalar::new_real(1.0),
            &x_exact,
            AnyScalar::new_real(-1.0),
        )
        .unwrap()
        .norm()
        .unwrap();
    assert!(local_err <= 10.0 * tolerance);

    // Compare block-diagonal result directly against patch-by-patch `square_linsolve`.
    let ref_p0 = square_linsolve(
        op_diag
            .get(&Projector::from_pairs([(s0_out.clone(), 0), (s0_in.clone(), 0)]).unwrap())
            .unwrap()
            .data(),
        b_diag.get(&p0).unwrap().data(),
        init.get(&p0).unwrap().data().clone(),
        &0usize,
        options.clone(),
        Some(input_mapping.clone()),
        Some(output_mapping.clone()),
    )
    .unwrap();
    let ref_p1 = square_linsolve(
        op_diag
            .get(&Projector::from_pairs([(s0_out.clone(), 1), (s0_in.clone(), 1)]).unwrap())
            .unwrap()
            .data(),
        b_diag.get(&p1).unwrap().data(),
        init.get(&p1).unwrap().data().clone(),
        &0usize,
        options.clone(),
        Some(input_mapping.clone()),
        Some(output_mapping.clone()),
    )
    .unwrap();
    let patch_by_patch = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(ref_p0.solution, p0.clone()).unwrap(),
        SubDomainTreeTN::new(ref_p1.solution, p1.clone()).unwrap(),
    ])
    .unwrap();
    let vs_patch_by_patch = local_res
        .solution
        .axpby(
            AnyScalar::new_real(1.0),
            &patch_by_patch,
            AnyScalar::new_real(-1.0),
        )
        .unwrap()
        .norm()
        .unwrap();
    assert!(vs_patch_by_patch <= 10.0 * tolerance);

    // 2b. Unprojected operator block (`I_{s0} ⊗ m00`) on a 2-patch state must
    // not be silently dropped by exact-key lookup; it must match manufactured x.
    let mut id_s0 = vec![Complex64::new(0.0, 0.0); s0_out.dim * s0_in.dim];
    for i in 0..s0_out.dim {
        id_s0[i + s0_out.dim * i] = Complex64::new(1.0, 0.0);
    }
    let u_bond = DynIndex::new_dyn(1);
    let mut unproj_tree = TreeTN::<IdxTensor, usize>::new();
    let u0 = unproj_tree
        .add_tensor(
            0,
            IdxTensor::from_dense(vec![s0_out.clone(), s0_in.clone(), u_bond.clone()], id_s0)
                .unwrap(),
        )
        .unwrap();
    let u1 = unproj_tree
        .add_tensor(
            1,
            IdxTensor::from_dense(
                vec![u_bond.clone(), s1_out.clone(), s1_in.clone()],
                m00.to_vec(),
            )
            .unwrap(),
        )
        .unwrap();
    unproj_tree.connect(u0, &u_bond, u1, &u_bond).unwrap();
    let op_unproj = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(unproj_tree, Projector::new()).unwrap(),
    )
    .unwrap();
    let ax0_unproj = mat_vec2(&m00, &x0);
    let ax1_unproj = mat_vec2(&m00, &x1);
    let b_unproj = PartitionedTreeTN::from_subdomains(vec![
        make_state_patch(&s0, &s1, 0, &[x0[0] - ax0_unproj[0], x0[1] - ax0_unproj[1]]),
        make_state_patch(&s0, &s1, 1, &[x1[0] - ax1_unproj[0], x1[1] - ax1_unproj[1]]),
    ])
    .unwrap();
    let init_two_patches = PartitionedTreeTN::from_subdomains(vec![
        make_state_patch(&s0, &s1, 0, &[Complex64::new(0.0, 0.0); 2]),
        make_state_patch(&s0, &s1, 1, &[Complex64::new(0.0, 0.0); 2]),
    ])
    .unwrap();
    let unproj_res = partitioned_linsolve(
        &op_unproj,
        &b_unproj,
        init_two_patches,
        &0usize,
        options.clone(),
        Some(input_mapping.clone()),
        Some(output_mapping.clone()),
    )
    .unwrap();
    assert_eq!(unproj_res.route, LinsolveRoute::GlobalKrylov);
    assert_eq!(
        linsolve_route(
            &op_unproj,
            &b_unproj,
            Some(&input_mapping),
            Some(&output_mapping)
        )
        .unwrap(),
        unproj_res.route
    );
    assert!(unproj_res.converged);
    assert!(unproj_res.residual.expect("residual computed") <= 10.0 * tolerance);
    let unproj_err = unproj_res
        .solution
        .axpby(
            AnyScalar::new_real(1.0),
            &x_exact,
            AnyScalar::new_real(-1.0),
        )
        .unwrap()
        .norm()
        .unwrap();
    assert!(unproj_err <= 10.0 * tolerance);

    // 3. Coupled operator -> LinsolveRoute::GlobalKrylov with whole-system residual.
    let op_coupled = PartitionedTreeTN::from_subdomains(vec![
        make_op_block(&s0_out, &s0_in, &s1_out, &s1_in, 0, 0, &m00),
        make_op_block(&s0_out, &s0_in, &s1_out, &s1_in, 1, 1, &m11),
        make_op_block(&s0_out, &s0_in, &s1_out, &s1_in, 0, 1, &m01),
        make_op_block(&s0_out, &s0_in, &s1_out, &s1_in, 1, 0, &m10),
    ])
    .unwrap();
    let ax0_coup = [
        mat_vec2(&m00, &x0)[0] + mat_vec2(&m01, &x1)[0],
        mat_vec2(&m00, &x0)[1] + mat_vec2(&m01, &x1)[1],
    ];
    let ax1_coup = [
        mat_vec2(&m10, &x0)[0] + mat_vec2(&m11, &x1)[0],
        mat_vec2(&m10, &x0)[1] + mat_vec2(&m11, &x1)[1],
    ];
    let b_coupled = PartitionedTreeTN::from_subdomains(vec![
        make_state_patch(&s0, &s1, 0, &[x0[0] - ax0_coup[0], x0[1] - ax0_coup[1]]),
        make_state_patch(&s0, &s1, 1, &[x1[0] - ax1_coup[0], x1[1] - ax1_coup[1]]),
    ])
    .unwrap();

    let coupled_res = partitioned_linsolve(
        &op_coupled,
        &b_coupled,
        init.clone(),
        &0usize,
        options.clone(),
        Some(input_mapping.clone()),
        Some(output_mapping.clone()),
    )
    .unwrap();
    assert_eq!(coupled_res.route, LinsolveRoute::GlobalKrylov);
    assert!(coupled_res.krylov_iterations > 0);
    assert!(coupled_res.converged);
    assert!(coupled_res.residual.expect("residual computed") <= 10.0 * tolerance);
    assert!(coupled_res.solution.contains(&p0));
    assert!(coupled_res.solution.contains(&p1));
    assert!(!coupled_res.solution.contains(&p2));
    let coupled_err = coupled_res
        .solution
        .axpby(
            AnyScalar::new_real(1.0),
            &x_exact,
            AnyScalar::new_real(-1.0),
        )
        .unwrap()
        .norm()
        .unwrap();
    assert!(coupled_err <= 10.0 * tolerance);

    // 3b. GlobalKrylov ignores a valid RandomProbe (it always reports the full
    // relative residual) but rejects an invalid one, like the PatchLocal route,
    // on both the serial and the lanes entry point.
    use hataori_tenferro::TenferroLanes;
    use tensor4all_partitionedtreetn::partitioned_linsolve_on_lanes;
    use tensor4all_tensorbackend::CpuEngine;
    let full_options = options
        .clone()
        .with_residual_check(tensor4all_treetn::ResidualCheck::full(
            tensor4all_treetn::ApplyOptions::naive(),
        ));
    let full_res = partitioned_linsolve(
        &op_coupled,
        &b_coupled,
        init.clone(),
        &0usize,
        full_options.clone(),
        Some(input_mapping.clone()),
        Some(output_mapping.clone()),
    )
    .unwrap();
    assert_eq!(full_res.route, LinsolveRoute::GlobalKrylov);
    let full_residual = full_res.residual.expect("full residual computed");
    let probe_options =
        options
            .clone()
            .with_residual_check(tensor4all_treetn::ResidualCheck::random_probe(
                2, 8, 42, 1.0e-8,
            ));
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let serial_probe = partitioned_linsolve(
        &op_coupled,
        &b_coupled,
        init.clone(),
        &0usize,
        probe_options.clone(),
        Some(input_mapping.clone()),
        Some(output_mapping.clone()),
    )
    .unwrap();
    let lanes_probe = partitioned_linsolve_on_lanes(
        &mut lanes,
        &op_coupled,
        &b_coupled,
        init.clone(),
        &0usize,
        probe_options,
        Some(input_mapping.clone()),
        Some(output_mapping.clone()),
        None,
    )
    .unwrap();
    for (entry, probe) in [("serial", &serial_probe), ("lanes", &lanes_probe)] {
        assert_eq!(probe.route, LinsolveRoute::GlobalKrylov, "{entry}");
        assert!(probe.converged, "{entry}");
        assert!(probe.patch_residuals.is_empty(), "{entry}");
        assert!(probe.sweeps.is_empty(), "{entry}");
        assert_eq!(
            probe.residual.expect("full residual computed"),
            full_residual,
            "{entry}"
        );
    }
    for bad_check in [
        tensor4all_treetn::ResidualCheck::random_probe(0, 8, 42, 1.0e-8),
        tensor4all_treetn::ResidualCheck::random_probe(2, 0, 42, 1.0e-8),
        tensor4all_treetn::ResidualCheck::random_probe(2, 8, 42, f64::NAN),
        tensor4all_treetn::ResidualCheck::random_probe(2, 8, 42, f64::INFINITY),
    ] {
        let bad = options.clone().with_residual_check(bad_check.clone());
        let serial_err = partitioned_linsolve(
            &op_coupled,
            &b_coupled,
            init.clone(),
            &0usize,
            bad.clone(),
            Some(input_mapping.clone()),
            Some(output_mapping.clone()),
        )
        .unwrap_err();
        let lanes_err = partitioned_linsolve_on_lanes(
            &mut lanes,
            &op_coupled,
            &b_coupled,
            init.clone(),
            &0usize,
            bad,
            Some(input_mapping.clone()),
            Some(output_mapping.clone()),
            None,
        )
        .unwrap_err();
        let expected = bad_check.validate().unwrap_err();
        for (entry, err) in [("serial", serial_err), ("lanes", lanes_err)] {
            match err {
                PartitionedTreeTNError::InvalidResidualCheck { source, .. } => {
                    assert_probe_error_eq(&source, &expected);
                }
                other => panic!("{entry}: unexpected error for {bad_check:?}: {other:?}"),
            }
        }
    }

    // 4. Coverage parity across both routes: full-domain coverage is preserved on
    // `solution`, and partial coverage is rejected with `OutsideCoverage`.
    let full_cov = vec![p0.clone(), p1.clone(), p2.clone()];
    let partial_cov = vec![p0.clone(), p1.clone()];

    let b_diag_full = b_diag.clone().with_coverage(full_cov.clone()).unwrap();
    let local_full_res = partitioned_linsolve(
        &op_diag,
        &b_diag_full,
        b_diag_full.scale(AnyScalar::new_real(0.0)).unwrap(),
        &0usize,
        options.clone(),
        Some(input_mapping.clone()),
        Some(output_mapping.clone()),
    )
    .unwrap();
    assert_eq!(local_full_res.route, LinsolveRoute::PatchLocal);
    assert_eq!(local_full_res.solution.coverage(), b_diag_full.coverage());

    let b_coupled_full = b_coupled.clone().with_coverage(full_cov).unwrap();
    let coupled_full_res = partitioned_linsolve(
        &op_coupled,
        &b_coupled_full,
        b_coupled_full.scale(AnyScalar::new_real(0.0)).unwrap(),
        &0usize,
        options.clone(),
        Some(input_mapping.clone()),
        Some(output_mapping.clone()),
    )
    .unwrap();
    assert_eq!(coupled_full_res.route, LinsolveRoute::GlobalKrylov);
    assert_eq!(
        coupled_full_res.solution.coverage(),
        b_coupled_full.coverage()
    );

    let b_diag_partial = b_diag.with_coverage(partial_cov.clone()).unwrap();
    let err_local = partitioned_linsolve(
        &op_diag,
        &b_diag_partial,
        b_diag_partial.clone(),
        &0usize,
        options.clone(),
        Some(input_mapping.clone()),
        Some(output_mapping.clone()),
    )
    .unwrap_err();
    assert!(matches!(
        err_local,
        tensor4all_partitionedtreetn::PartitionedTreeTNError::OutsideCoverage { .. }
    ));

    let b_coupled_partial = b_coupled.with_coverage(partial_cov).unwrap();
    let err_coupled = partitioned_linsolve(
        &op_coupled,
        &b_coupled_partial,
        b_coupled_partial.clone(),
        &0usize,
        options,
        Some(input_mapping),
        Some(output_mapping),
    )
    .unwrap_err();
    assert!(matches!(
        err_coupled,
        tensor4all_partitionedtreetn::PartitionedTreeTNError::OutsideCoverage { .. }
    ));
}

#[test]
fn patch_local_honours_check_residual_false_and_truncated_residual() {
    use hataori_tenferro::TenferroLanes;
    use tensor4all_core::SvdTruncationPolicy;
    use tensor4all_partitionedtreetn::partitioned_linsolve_on_lanes;
    use tensor4all_tensorbackend::CpuEngine;
    use tensor4all_treetn::{apply_linear_operator, ApplyOptions, LinearOperator, ResidualCheck};

    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let s0_in = DynIndex::new_dyn(2);
    let s0_out = DynIndex::new_dyn(2);
    let s1_in = DynIndex::new_dyn(2);
    let s1_out = DynIndex::new_dyn(2);

    let mut input_mapping = HashMap::new();
    input_mapping.insert(
        0usize,
        IndexMapping {
            true_index: s0.clone(),
            internal_index: s0_in.clone(),
        },
    );
    input_mapping.insert(
        1usize,
        IndexMapping {
            true_index: s1.clone(),
            internal_index: s1_in.clone(),
        },
    );
    let mut output_mapping = HashMap::new();
    output_mapping.insert(
        0usize,
        IndexMapping {
            true_index: s0.clone(),
            internal_index: s0_out.clone(),
        },
    );
    output_mapping.insert(
        1usize,
        IndexMapping {
            true_index: s1.clone(),
            internal_index: s1_out.clone(),
        },
    );

    // Patch 0 has a diagonal operator block; patch 1 has no operator block
    // (solved in closed form as b_1 / a0).
    let m00 = [
        Complex64::new(0.2, 0.0),
        Complex64::new(0.05, 0.0),
        Complex64::new(0.03, 0.0),
        Complex64::new(0.15, 0.0),
    ];
    let x0 = [Complex64::new(1.5, 0.0), Complex64::new(-0.75, 0.0)];
    let x1 = [Complex64::new(0.5, 0.0), Complex64::new(2.0, 0.0)];
    let ax0 = mat_vec2(&m00, &x0);
    let p0 = Projector::from_pairs([(s0.clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(s0.clone(), 1)]).unwrap();

    let op = PartitionedTreeTN::from_subdomain(make_op_block(
        &s0_out, &s0_in, &s1_out, &s1_in, 0, 0, &m00,
    ))
    .unwrap();
    let rhs = PartitionedTreeTN::from_subdomains(vec![
        make_state_patch(&s0, &s1, 0, &[x0[0] - ax0[0], x0[1] - ax0[1]]),
        make_state_patch(&s0, &s1, 1, &x1),
    ])
    .unwrap();
    let x_exact = PartitionedTreeTN::from_subdomains(vec![
        make_state_patch(&s0, &s1, 0, &x0),
        make_state_patch(&s0, &s1, 1, &x1),
    ])
    .unwrap();
    let init = rhs.scale(AnyScalar::new_real(0.0)).unwrap();

    // 1. ResidualCheck::Off and convergence_tol = None: no residual computed
    //    on either serial or lanes path.
    let opts_no_res = LinsolveOptions::default()
        .with_coefficients(AnyScalar::new_real(1.0), AnyScalar::new_real(-1.0))
        .with_nfullsweeps(4)
        .with_residual_check(ResidualCheck::Off);

    let serial_no_res = partitioned_linsolve(
        &op,
        &rhs,
        init.clone(),
        &0usize,
        opts_no_res.clone(),
        Some(input_mapping.clone()),
        Some(output_mapping.clone()),
    )
    .unwrap();
    assert_eq!(serial_no_res.route, LinsolveRoute::PatchLocal);
    assert!(serial_no_res.residual.is_none());
    assert!(!serial_no_res.converged);
    assert_eq!(
        serial_no_res.patch_residuals,
        vec![(p0.clone(), None), (p1.clone(), Some(0.0))]
    );

    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let lanes_no_res = partitioned_linsolve_on_lanes(
        &mut lanes,
        &op,
        &rhs,
        init.clone(),
        &0usize,
        opts_no_res,
        Some(input_mapping.clone()),
        Some(output_mapping.clone()),
        None,
    )
    .unwrap();
    assert_eq!(lanes_no_res.route, LinsolveRoute::PatchLocal);
    assert!(lanes_no_res.residual.is_none());
    assert!(!lanes_no_res.converged);
    assert_eq!(
        lanes_no_res.patch_residuals,
        vec![(p0.clone(), None), (p1.clone(), Some(0.0))]
    );

    for res in [&serial_no_res, &lanes_no_res] {
        let err = res
            .solution
            .axpby(
                AnyScalar::new_real(1.0),
                &x_exact,
                AnyScalar::new_real(-1.0),
            )
            .unwrap()
            .norm()
            .unwrap();
        assert!(err < 1.0e-8, "err = {err:e}");
    }

    // 2. ResidualCheck::Full: default naive residual matches explicit naive,
    //    and truncated zipup/fit residuals satisfy the analytical bound
    //    |r_naive - r_trunc| <= |a1| * ||(A x)_naive - (A x)_trunc|| / ||b||.
    let a1_abs = 1.0_f64;
    let opts_default = LinsolveOptions::default()
        .with_coefficients(AnyScalar::new_real(1.0), AnyScalar::new_real(-1.0))
        .with_nfullsweeps(4);
    let opts_naive = opts_default
        .clone()
        .with_residual_check(ResidualCheck::full(ApplyOptions::naive()));
    let rtol = 1.0e-10;
    let zipup_apply = ApplyOptions::zipup().with_svd_policy(SvdTruncationPolicy::new(rtol));
    let fit_apply = ApplyOptions::fit().with_svd_policy(SvdTruncationPolicy::new(rtol));
    let opts_zipup = opts_default
        .clone()
        .with_residual_check(ResidualCheck::full(zipup_apply.clone()));
    let opts_fit = opts_default
        .clone()
        .with_residual_check(ResidualCheck::full(fit_apply.clone()));

    let res_default = partitioned_linsolve(
        &op,
        &rhs,
        init.clone(),
        &0usize,
        opts_default,
        Some(input_mapping.clone()),
        Some(output_mapping.clone()),
    )
    .unwrap();
    let res_naive = partitioned_linsolve(
        &op,
        &rhs,
        init.clone(),
        &0usize,
        opts_naive,
        Some(input_mapping.clone()),
        Some(output_mapping.clone()),
    )
    .unwrap();
    let r_default = res_default.residual.expect("default residual computed");
    let r_naive = res_naive.residual.expect("naive residual computed");
    assert_eq!(r_default.to_bits(), r_naive.to_bits());

    // Compute the analytical bound |a1| * ||(A x)_naive - (A x)_trunc|| / ||b||
    // on patch 0 (patch 1 has no operator block).
    let op_p0 = op.iter().next().unwrap().1.data();
    let lin_op =
        LinearOperator::new(op_p0.clone(), input_mapping.clone(), output_mapping.clone()).unwrap();
    let x_p0 = res_naive.solution.get(&p0).unwrap().data();
    let b_norm = rhs.norm().unwrap();
    let ax_naive = apply_linear_operator(&lin_op, x_p0, ApplyOptions::naive()).unwrap();

    let analytical_bound = |apply_opts: ApplyOptions<usize>| -> f64 {
        let ax_trunc = apply_linear_operator(&lin_op, x_p0, apply_opts).unwrap();
        let diff = ax_naive
            .axpby(
                AnyScalar::new_real(1.0),
                &ax_trunc,
                AnyScalar::new_real(-1.0),
            )
            .unwrap();
        a1_abs * diff.norm().unwrap() / b_norm
    };

    // Zipup works on both serial and lanes paths.
    let serial_zipup = partitioned_linsolve(
        &op,
        &rhs,
        init.clone(),
        &0usize,
        opts_zipup.clone(),
        Some(input_mapping.clone()),
        Some(output_mapping.clone()),
    )
    .unwrap();
    let lanes_zipup = partitioned_linsolve_on_lanes(
        &mut lanes,
        &op,
        &rhs,
        init.clone(),
        &0usize,
        opts_zipup,
        Some(input_mapping.clone()),
        Some(output_mapping.clone()),
        None,
    )
    .unwrap();
    let r_serial_zipup = serial_zipup.residual.expect("zipup serial residual");
    let r_lanes_zipup = lanes_zipup.residual.expect("zipup lanes residual");
    let zipup_bound =
        analytical_bound(ApplyOptions::zipup().with_svd_policy(SvdTruncationPolicy::new(rtol)));
    assert!(
        zipup_bound <= 1.0e-8,
        "zipup bound too large: {zipup_bound:e}"
    );
    assert!(
        (r_serial_zipup - r_naive).abs() <= zipup_bound + 1.0e-14,
        "serial zipup residual {r_serial_zipup:e} vs naive {r_naive:e} (bound {zipup_bound:e})"
    );
    assert!(
        (r_lanes_zipup - r_naive).abs() <= zipup_bound + 1.0e-14,
        "lanes zipup residual {r_lanes_zipup:e} vs naive {r_naive:e} (bound {zipup_bound:e})"
    );

    // 3. RandomProbe: an exact solution has a tiny probe ratio, the global
    //    residual is the maximum patch ratio, and the lanes path matches the
    //    serial path.
    let opts_probe = LinsolveOptions::default()
        .with_coefficients(AnyScalar::new_real(1.0), AnyScalar::new_real(-1.0))
        .with_nfullsweeps(4)
        .with_residual_check(ResidualCheck::random_probe(2, 8, 42, 1.0e-8));
    let serial_probe = partitioned_linsolve(
        &op,
        &rhs,
        init.clone(),
        &0usize,
        opts_probe.clone(),
        Some(input_mapping.clone()),
        Some(output_mapping.clone()),
    )
    .unwrap();
    let serial_probe_residual = serial_probe.residual.expect("probe residual computed");
    let expected_max = serial_probe
        .patch_residuals
        .iter()
        .filter_map(|(_, residual)| *residual)
        .fold(0.0_f64, f64::max);
    assert_eq!(serial_probe_residual.to_bits(), expected_max.to_bits());
    assert!(
        serial_probe_residual < 1.0e-8,
        "exact solution probe ratio = {serial_probe_residual:e}"
    );
    assert!(serial_probe.converged);
    assert_eq!(serial_probe.patch_residuals.len(), 2);
    assert!(serial_probe
        .patch_residuals
        .iter()
        .all(|(_, residual)| residual.is_some()));

    let lanes_probe = partitioned_linsolve_on_lanes(
        &mut lanes,
        &op,
        &rhs,
        init.clone(),
        &0usize,
        opts_probe,
        Some(input_mapping.clone()),
        Some(output_mapping.clone()),
        None,
    )
    .unwrap();
    assert_eq!(lanes_probe.route, LinsolveRoute::PatchLocal);
    assert_eq!(
        lanes_probe
            .residual
            .expect("lanes probe residual")
            .to_bits(),
        serial_probe_residual.to_bits()
    );
    assert_eq!(lanes_probe.converged, serial_probe.converged);
    assert_eq!(lanes_probe.patch_residuals, serial_probe.patch_residuals);

    // Fit also works on the serial path.
    let serial_fit = partitioned_linsolve(
        &op,
        &rhs,
        init,
        &0usize,
        opts_fit,
        Some(input_mapping),
        Some(output_mapping),
    )
    .unwrap();
    let r_serial_fit = serial_fit.residual.expect("fit serial residual");
    let fit_bound =
        analytical_bound(ApplyOptions::fit().with_svd_policy(SvdTruncationPolicy::new(rtol)));
    assert!(fit_bound <= 1.0e-8, "fit bound too large: {fit_bound:e}");
    assert!(
        (r_serial_fit - r_naive).abs() <= fit_bound + 1.0e-14,
        "serial fit residual {r_serial_fit:e} vs naive {r_naive:e} (bound {fit_bound:e})"
    );
}

/// Typed equality of residual-check errors; NaN `tol` is compared by bits.
fn assert_probe_error_eq(
    got: &tensor4all_treetn::ResidualCheckError,
    want: &tensor4all_treetn::ResidualCheckError,
) {
    use tensor4all_treetn::ResidualCheckError as E;
    match (got, want) {
        (E::InvalidTol { tol: g }, E::InvalidTol { tol: w }) if w.is_nan() => {
            assert_eq!(g.to_bits(), w.to_bits());
        }
        _ => assert_eq!(got, want),
    }
}

#[test]
fn partitioned_linsolve_rejects_invalid_random_probe_options_on_patch_local_route() {
    use hataori_tenferro::TenferroLanes;
    use tensor4all_partitionedtreetn::partitioned_linsolve_on_lanes;
    use tensor4all_tensorbackend::CpuEngine;
    use tensor4all_treetn::ResidualCheck;

    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let s0_in = DynIndex::new_dyn(2);
    let s0_out = DynIndex::new_dyn(2);
    let s1_in = DynIndex::new_dyn(2);
    let s1_out = DynIndex::new_dyn(2);

    let identity = [
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(1.0, 0.0),
    ];
    let op = PartitionedTreeTN::from_subdomain(make_op_block(
        &s0_out, &s0_in, &s1_out, &s1_in, 0, 0, &identity,
    ))
    .unwrap();
    let rhs = PartitionedTreeTN::from_subdomains(vec![make_state_patch(
        &s0,
        &s1,
        0,
        &[Complex64::new(1.0, 0.0), Complex64::new(0.5, 0.0)],
    )])
    .unwrap();
    let init = rhs.scale(AnyScalar::new_real(0.0)).unwrap();

    let mut input_mapping = HashMap::new();
    input_mapping.insert(
        0usize,
        IndexMapping {
            true_index: s0.clone(),
            internal_index: s0_in,
        },
    );
    input_mapping.insert(
        1usize,
        IndexMapping {
            true_index: s1.clone(),
            internal_index: s1_in,
        },
    );
    let mut output_mapping = HashMap::new();
    output_mapping.insert(
        0usize,
        IndexMapping {
            true_index: s0.clone(),
            internal_index: s0_out,
        },
    );
    output_mapping.insert(
        1usize,
        IndexMapping {
            true_index: s1.clone(),
            internal_index: s1_out,
        },
    );

    for check in [
        ResidualCheck::random_probe(0, 8, 42, 1.0e-8),
        ResidualCheck::random_probe(2, 0, 42, 1.0e-8),
        ResidualCheck::random_probe(2, 8, 42, f64::NAN),
        ResidualCheck::random_probe(2, 8, 42, f64::INFINITY),
    ] {
        let options = LinsolveOptions::default()
            .with_coefficients(AnyScalar::new_real(1.0), AnyScalar::new_real(1.0))
            .with_nfullsweeps(2)
            .with_residual_check(check.clone());

        let error = partitioned_linsolve(
            &op,
            &rhs,
            init.clone(),
            &0usize,
            options.clone(),
            Some(input_mapping.clone()),
            Some(output_mapping.clone()),
        )
        .expect_err("serial entry point must reject invalid probe options");
        let expected = check.validate().unwrap_err();
        match error {
            PartitionedTreeTNError::InvalidResidualCheck { source, operation } => {
                assert_eq!(operation, "partitioned_linsolve");
                assert_probe_error_eq(&source, &expected);
            }
            other => panic!("unexpected serial error for {check:?}: {other:?}"),
        }

        let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
        let error = partitioned_linsolve_on_lanes(
            &mut lanes,
            &op,
            &rhs,
            init.clone(),
            &0usize,
            options,
            Some(input_mapping.clone()),
            Some(output_mapping.clone()),
            None,
        )
        .expect_err("lanes entry point must reject invalid probe options");
        match error {
            PartitionedTreeTNError::InvalidResidualCheck { source, operation } => {
                assert_eq!(operation, "partitioned_linsolve_on_lanes");
                assert_probe_error_eq(&source, &expected);
            }
            other => panic!("unexpected lanes error for {check:?}: {other:?}"),
        }
    }
}
