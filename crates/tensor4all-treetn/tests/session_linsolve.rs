//! Tests for `square_linsolve_on_session` and
//! `relative_linear_system_residual_on_session`:
//! parity with serial `square_linsolve` / `relative_linear_system_residual`
//! across two-site MALS, one-site ALS (with and without residual enrichment),
//! single-node networks, all local Krylov solvers (GMRES, CG, BiCGSTAB),
//! identity-only closed form, and zero-global-engine-entry verification.

use std::collections::HashMap;
use std::sync::mpsc;
use std::time::Duration;

use num_complex::Complex64;
use tensor4all_core::krylov::{BiCgStabOptions, CgOptions};
use tensor4all_core::{AnyScalar, DynIndex, IdxTensor};
use tensor4all_tensorbackend::{explicit::Session, with_default_backend, CpuBackend};
use tensor4all_treetn::{
    relative_linear_system_residual, relative_linear_system_residual_on_session, square_linsolve,
    square_linsolve_on_session, ApplyOptions, GmresToleranceMode, IndexMapping, LinearOperator,
    LinsolveOptions, LocalSolver, ResidualEnrichment, TreeTN,
};

fn with_session<R>(f: impl FnOnce(&mut Session<'_>) -> R) -> R {
    let mut backend = CpuBackend::with_threads(1).expect("single-thread CPU backend");
    let mut session = Session::new(backend.engine_mut());
    f(&mut session)
}

#[allow(clippy::type_complexity)]
fn make_3site_hpd_problem() -> (
    TreeTN<IdxTensor, usize>,
    TreeTN<IdxTensor, usize>,
    TreeTN<IdxTensor, usize>,
    HashMap<usize, IndexMapping<DynIndex>>,
    HashMap<usize, IndexMapping<DynIndex>>,
) {
    let s: Vec<DynIndex> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let s_in: Vec<DynIndex> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let s_out: Vec<DynIndex> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();

    // HPD local 2x2 matrices at each site, coupled with bond dim 1 tensor product.
    let mats: [[Complex64; 4]; 3] = [
        [
            Complex64::new(2.0, 0.0),
            Complex64::new(0.2, -0.15),
            Complex64::new(0.2, 0.15),
            Complex64::new(2.5, 0.0),
        ],
        [
            Complex64::new(1.8, 0.0),
            Complex64::new(-0.1, 0.2),
            Complex64::new(-0.1, -0.2),
            Complex64::new(2.2, 0.0),
        ],
        [
            Complex64::new(2.4, 0.0),
            Complex64::new(0.15, 0.1),
            Complex64::new(0.15, -0.1),
            Complex64::new(1.9, 0.0),
        ],
    ];

    let op_b01 = DynIndex::new_dyn(1);
    let op_b12 = DynIndex::new_dyn(1);
    let mut op = TreeTN::<IdxTensor, usize>::new();
    let m0 = op
        .add_tensor(
            0,
            IdxTensor::from_dense(
                vec![s_out[0].clone(), s_in[0].clone(), op_b01.clone()],
                mats[0].to_vec(),
            )
            .unwrap(),
        )
        .unwrap();
    let m1 = op
        .add_tensor(
            1,
            IdxTensor::from_dense(
                vec![
                    op_b01.clone(),
                    s_out[1].clone(),
                    s_in[1].clone(),
                    op_b12.clone(),
                ],
                mats[1].to_vec(),
            )
            .unwrap(),
        )
        .unwrap();
    let m2 = op
        .add_tensor(
            2,
            IdxTensor::from_dense(
                vec![op_b12.clone(), s_out[2].clone(), s_in[2].clone()],
                mats[2].to_vec(),
            )
            .unwrap(),
        )
        .unwrap();
    op.connect(m0, &op_b01, m1, &op_b01).unwrap();
    op.connect(m1, &op_b12, m2, &op_b12).unwrap();

    // Rank-2 RHS chain.
    let rb01 = DynIndex::new_dyn(2);
    let rb12 = DynIndex::new_dyn(2);
    let mut rhs = TreeTN::<IdxTensor, usize>::new();
    let r0 = rhs
        .add_tensor(
            0,
            IdxTensor::from_dense(
                vec![s[0].clone(), rb01.clone()],
                vec![
                    Complex64::new(1.0, 0.2),
                    Complex64::new(-0.5, 0.4),
                    Complex64::new(0.3, -0.7),
                    Complex64::new(0.8, 0.1),
                ],
            )
            .unwrap(),
        )
        .unwrap();
    let r1 = rhs
        .add_tensor(
            1,
            IdxTensor::from_dense(
                vec![rb01.clone(), s[1].clone(), rb12.clone()],
                vec![
                    Complex64::new(0.9, -0.1),
                    Complex64::new(0.2, 0.5),
                    Complex64::new(-0.4, 0.3),
                    Complex64::new(0.6, -0.2),
                    Complex64::new(-0.3, 0.6),
                    Complex64::new(1.1, 0.0),
                    Complex64::new(0.4, -0.5),
                    Complex64::new(0.7, 0.2),
                ],
            )
            .unwrap(),
        )
        .unwrap();
    let r2 = rhs
        .add_tensor(
            2,
            IdxTensor::from_dense(
                vec![rb12.clone(), s[2].clone()],
                vec![
                    Complex64::new(0.5, -0.3),
                    Complex64::new(1.2, 0.4),
                    Complex64::new(-0.6, 0.2),
                    Complex64::new(0.3, 0.9),
                ],
            )
            .unwrap(),
        )
        .unwrap();
    rhs.connect(r0, &rb01, r1, &rb01).unwrap();
    rhs.connect(r1, &rb12, r2, &rb12).unwrap();

    // Rank-1 nonzero initial guess (forces rank growth under MALS and ALS+enrichment).
    let ib01 = DynIndex::new_dyn(1);
    let ib12 = DynIndex::new_dyn(1);
    let mut init = TreeTN::<IdxTensor, usize>::new();
    let i0 = init
        .add_tensor(
            0,
            IdxTensor::from_dense(
                vec![s[0].clone(), ib01.clone()],
                vec![Complex64::new(0.5, 0.0), Complex64::new(0.25, 0.1)],
            )
            .unwrap(),
        )
        .unwrap();
    let i1 = init
        .add_tensor(
            1,
            IdxTensor::from_dense(
                vec![ib01.clone(), s[1].clone(), ib12.clone()],
                vec![Complex64::new(0.4, -0.1), Complex64::new(0.6, 0.2)],
            )
            .unwrap(),
        )
        .unwrap();
    let i2 = init
        .add_tensor(
            2,
            IdxTensor::from_dense(
                vec![ib12.clone(), s[2].clone()],
                vec![Complex64::new(0.3, 0.2), Complex64::new(0.7, -0.1)],
            )
            .unwrap(),
        )
        .unwrap();
    init.connect(i0, &ib01, i1, &ib01).unwrap();
    init.connect(i1, &ib12, i2, &ib12).unwrap();

    let mut in_map = HashMap::new();
    let mut out_map = HashMap::new();
    for k in 0..3usize {
        in_map.insert(
            k,
            IndexMapping {
                true_index: s[k].clone(),
                internal_index: s_in[k].clone(),
            },
        );
        out_map.insert(
            k,
            IndexMapping {
                true_index: s[k].clone(),
                internal_index: s_out[k].clone(),
            },
        );
    }

    (op, rhs, init, in_map, out_map)
}

#[test]
fn square_linsolve_on_session_matches_serial_and_never_enters_global_backend() {
    let (op, rhs, init, in_map, out_map) = make_3site_hpd_problem();
    let tol = 1e-9;

    let mals_opts = LinsolveOptions::default()
        .with_coefficients(AnyScalar::new_real(0.5), AnyScalar::new_real(1.0))
        .with_nfullsweeps(5)
        .with_gmres_tol(1e-12)
        .with_convergence_tol(tol)
        .with_max_bond_dim(4);

    let als_enriched_opts = LinsolveOptions::default()
        .with_nsite(1)
        .with_coefficients(AnyScalar::new_real(0.5), AnyScalar::new_real(1.0))
        .with_nfullsweeps(6)
        .with_gmres_tol(1e-12)
        .with_convergence_tol(tol)
        .with_enrichment(
            ResidualEnrichment::default()
                .with_max_added(2)
                .with_cutoff(1e-12)
                .with_max_bond_dim(4),
        );

    let cg_opts = LinsolveOptions::default()
        .with_coefficients(AnyScalar::new_real(0.5), AnyScalar::new_real(1.0))
        .with_nfullsweeps(5)
        .with_convergence_tol(tol)
        .with_max_bond_dim(4)
        .with_local_solver(LocalSolver::Cg(CgOptions {
            max_iter: 40,
            rtol: 1e-12,
            ..Default::default()
        }));

    let bicg_opts = LinsolveOptions::default()
        .with_coefficients(AnyScalar::new_real(0.5), AnyScalar::new_real(1.0))
        .with_nfullsweeps(5)
        .with_convergence_tol(tol)
        .with_max_bond_dim(4)
        .with_local_solver(LocalSolver::BiCgStab(BiCgStabOptions {
            max_iter: 40,
            rtol: 1e-12,
            ..Default::default()
        }));

    let abs_gmres_opts = LinsolveOptions::default()
        .with_coefficients(AnyScalar::new_real(0.5), AnyScalar::new_real(1.0))
        .with_nfullsweeps(5)
        .with_gmres_tol(1e-12)
        .with_gmres_tolerance_mode(GmresToleranceMode::Absolute)
        .with_convergence_tol(tol)
        .with_max_bond_dim(4);

    let mut id_only_opts = LinsolveOptions::default()
        .with_coefficients(AnyScalar::new_real(2.5), AnyScalar::new_real(0.0))
        .with_convergence_tol(tol);
    id_only_opts.residual_check = tensor4all_treetn::ResidualCheck::default();

    // Serial references before locking the global backend.
    let ref_mals = square_linsolve(
        &op,
        &rhs,
        init.clone(),
        &0usize,
        mals_opts.clone(),
        Some(in_map.clone()),
        Some(out_map.clone()),
    )
    .unwrap();
    let linop = LinearOperator::new(op.clone(), in_map.clone(), out_map.clone()).unwrap();
    let ref_res_naive = relative_linear_system_residual(
        &linop,
        &ref_mals.solution,
        &rhs,
        0.5,
        1.0,
        ApplyOptions::naive(),
    )
    .unwrap();
    let ref_res_init =
        relative_linear_system_residual(&linop, &init, &rhs, 0.5, 1.0, ApplyOptions::naive())
            .unwrap();

    // Hold the process-global backend; every session solve & residual must complete without blocking.
    let (
        got_mals,
        got_als,
        got_cg,
        got_bicg,
        got_abs,
        got_id,
        got_res_naive,
        got_res_init,
        got_res_zipup,
    ) = with_default_backend(|_global| {
        let (tx, rx) = mpsc::channel();
        let op = op.clone();
        let rhs = rhs.clone();
        let init = init.clone();
        let in_map = in_map.clone();
        let out_map = out_map.clone();
        let linop = linop.clone();
        let worker = std::thread::spawn(move || {
            let out = with_session(|session| {
                let mals = square_linsolve_on_session(
                    &op,
                    &rhs,
                    init.clone(),
                    &0usize,
                    mals_opts,
                    Some(in_map.clone()),
                    Some(out_map.clone()),
                    session,
                )
                .unwrap();
                let als = square_linsolve_on_session(
                    &op,
                    &rhs,
                    init.clone(),
                    &0usize,
                    als_enriched_opts,
                    Some(in_map.clone()),
                    Some(out_map.clone()),
                    session,
                )
                .unwrap();
                let cg = square_linsolve_on_session(
                    &op,
                    &rhs,
                    init.clone(),
                    &0usize,
                    cg_opts,
                    Some(in_map.clone()),
                    Some(out_map.clone()),
                    session,
                )
                .unwrap();
                let bicg = square_linsolve_on_session(
                    &op,
                    &rhs,
                    init.clone(),
                    &0usize,
                    bicg_opts,
                    Some(in_map.clone()),
                    Some(out_map.clone()),
                    session,
                )
                .unwrap();
                let abs = square_linsolve_on_session(
                    &op,
                    &rhs,
                    init.clone(),
                    &0usize,
                    abs_gmres_opts,
                    Some(in_map.clone()),
                    Some(out_map.clone()),
                    session,
                )
                .unwrap();
                let id = square_linsolve_on_session(
                    &op,
                    &rhs,
                    init.clone(),
                    &0usize,
                    id_only_opts,
                    Some(in_map.clone()),
                    Some(out_map.clone()),
                    session,
                )
                .unwrap();
                let r_naive = relative_linear_system_residual_on_session(
                    &linop,
                    &mals.solution,
                    &rhs,
                    0.5,
                    1.0,
                    ApplyOptions::naive(),
                    session,
                )
                .unwrap();
                let r_init = relative_linear_system_residual_on_session(
                    &linop,
                    &init,
                    &rhs,
                    0.5,
                    1.0,
                    ApplyOptions::naive(),
                    session,
                )
                .unwrap();
                let r_zipup = relative_linear_system_residual_on_session(
                    &linop,
                    &init,
                    &rhs,
                    0.5,
                    1.0,
                    ApplyOptions::zipup(),
                    session,
                )
                .unwrap();
                (mals, als, cg, bicg, abs, id, r_naive, r_init, r_zipup)
            });
            let _ = tx.send(out);
        });
        let out = rx
            .recv_timeout(Duration::from_secs(20))
            .expect("session square_linsolve blocked on process-global backend");
        worker.join().unwrap();
        out
    });

    assert!(got_mals.converged);
    assert!(got_als.converged);
    assert!(got_cg.converged);
    assert!(got_bicg.converged);
    assert!(got_abs.converged);
    assert!(got_id.converged);
    assert_eq!(got_id.sweeps, 0);

    let ref_dense = ref_mals.solution.contract_to_tensor().unwrap();
    for (name, res) in [
        ("mals", &got_mals),
        ("als_enriched", &got_als),
        ("cg", &got_cg),
        ("bicg", &got_bicg),
        ("abs_gmres", &got_abs),
    ] {
        let got_dense = res.solution.contract_to_tensor().unwrap();
        let diff = got_dense.sub(&ref_dense).unwrap().maxabs().unwrap();
        assert!(
            diff < 1e-7,
            "{name} diverged from serial reference: {diff:e}"
        );
        assert!(res.residual.is_some_and(|r| r < tol));
    }

    assert!((got_res_naive - ref_res_naive).abs() < 1e-11);
    assert!((got_res_init - ref_res_init).abs() < 1e-11);
    assert!((got_res_zipup - ref_res_init).abs() < 1e-10);
}

#[test]
fn square_linsolve_on_session_single_node_works() {
    let s = DynIndex::new_dyn(2);
    let s_in = DynIndex::new_dyn(2);
    let s_out = DynIndex::new_dyn(2);

    let op = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(
            vec![s_out.clone(), s_in.clone()],
            vec![2.0_f64, 1.0, 0.0, 3.0],
        )
        .unwrap()],
        vec![0usize],
    )
    .unwrap();
    let rhs = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(vec![s.clone()], vec![4.0_f64, 9.0]).unwrap()],
        vec![0usize],
    )
    .unwrap();
    let init = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(vec![s.clone()], vec![0.0_f64, 0.0]).unwrap()],
        vec![0usize],
    )
    .unwrap();

    let mut in_map = HashMap::new();
    in_map.insert(
        0usize,
        IndexMapping {
            true_index: s.clone(),
            internal_index: s_in,
        },
    );
    let mut out_map = HashMap::new();
    out_map.insert(
        0usize,
        IndexMapping {
            true_index: s,
            internal_index: s_out,
        },
    );

    let opts = LinsolveOptions::default()
        .with_nsite(1)
        .with_coefficients(AnyScalar::new_real(0.0), AnyScalar::new_real(1.0))
        .with_nfullsweeps(2)
        .with_convergence_tol(1e-10);

    let res = with_session(|session| {
        square_linsolve_on_session(
            &op,
            &rhs,
            init,
            &0usize,
            opts,
            Some(in_map),
            Some(out_map),
            session,
        )
        .unwrap()
    });
    assert!(res.converged);
    // Column-major [[2, 0], [1, 3]] * x = [4, 9] => 2*x0 = 4 => x0 = 2; x0 + 3*x1 = 9 => x1 = 7/3.
    let vals = res
        .solution
        .contract_to_tensor()
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    assert!((vals[0] - 2.0).abs() < 1e-10);
    assert!((vals[1] - 7.0 / 3.0).abs() < 1e-10);
}

#[test]
fn scale_on_session_preserves_single_canonical_center_and_uses_min_node_fallback() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let bond = DynIndex::new_dyn(1);

    // Insert nodes in reverse order [1, 0] so node_names()[0] == 1 != min == 0.
    let t1 = IdxTensor::from_dense(vec![bond.clone(), s1.clone()], vec![1.0_f64, 2.0]).unwrap();
    let t0 = IdxTensor::from_dense(vec![s0.clone(), bond.clone()], vec![3.0_f64, 4.0]).unwrap();
    let mut tree = TreeTN::<IdxTensor, usize>::new();
    let n1 = tree.add_tensor(1, t1).unwrap();
    let n0 = tree.add_tensor(0, t0).unwrap();
    tree.connect(n1, &bond, n0, &bond).unwrap();
    assert_eq!(tree.node_names(), vec![1usize, 0usize]);

    // (a) Canonicalized to single center 1 (!= 0): scale_on_session scales only
    // node 1 (node 0 stays unchanged) and preserves canonical_region == {1}.
    let canonical = tree
        .clone()
        .canonicalize(
            [1usize],
            tensor4all_treetn::CanonicalizationOptions::default(),
        )
        .unwrap();
    assert_eq!(canonical.canonical_region().len(), 1);
    assert!(canonical.canonical_region().contains(&1usize));
    let before_0 = canonical
        .tensor(canonical.node_index(&0usize).unwrap())
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    let before_1 = canonical
        .tensor(canonical.node_index(&1usize).unwrap())
        .unwrap()
        .to_vec::<f64>()
        .unwrap();

    let scaled = with_session(|session| {
        canonical
            .scale_on_session(AnyScalar::new_real(3.5), session)
            .unwrap()
    });
    assert_eq!(scaled.canonical_region().len(), 1);
    assert!(scaled.canonical_region().contains(&1usize));
    let after_0 = scaled
        .tensor(scaled.node_index(&0usize).unwrap())
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    let after_1 = scaled
        .tensor(scaled.node_index(&1usize).unwrap())
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    assert_eq!(after_0, before_0);
    for (a, b) in after_1.iter().zip(before_1.iter()) {
        assert!((a - 3.5 * b).abs() < 1e-12);
    }

    // (b) Uncanonicalized: scale_mut_on_session scales minimum-named node 0
    // (!= node_names()[0] == 1) and clears canonical_region.
    let mut uncanonical = tree;
    assert!(uncanonical.canonical_region().is_empty());
    with_session(|session| {
        uncanonical
            .scale_mut_on_session(AnyScalar::new_real(-2.0), session)
            .unwrap();
    });
    assert!(uncanonical.canonical_region().is_empty());
    let u0 = uncanonical
        .tensor(uncanonical.node_index(&0usize).unwrap())
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    let u1 = uncanonical
        .tensor(uncanonical.node_index(&1usize).unwrap())
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    assert_eq!(u0, vec![-6.0, -8.0]);
    assert_eq!(u1, vec![1.0, 2.0]);
}

#[test]
fn square_linsolve_on_session_random_probe_matches_serial() {
    use tensor4all_treetn::ResidualCheck;

    let (op, rhs, init, in_map, out_map) = make_3site_hpd_problem();
    let options = LinsolveOptions::default()
        .with_nfullsweeps(4)
        .with_gmres_tol(1.0e-10)
        .with_gmres_restart_dim(20)
        .with_gmres_max_restarts(20)
        .with_residual_check(ResidualCheck::random_probe(2, 8, 42, 1.0e-8));

    let serial = square_linsolve(
        &op,
        &rhs,
        init.clone(),
        &0usize,
        options.clone(),
        Some(in_map.clone()),
        Some(out_map.clone()),
    )
    .unwrap();
    let on_session = with_session(|session| {
        square_linsolve_on_session(
            &op,
            &rhs,
            init,
            &0usize,
            options,
            Some(in_map),
            Some(out_map),
            session,
        )
    })
    .unwrap();

    let serial_residual = serial.residual.expect("serial probe residual");
    let session_residual = on_session.residual.expect("session probe residual");
    assert!(
        (serial_residual - session_residual).abs() < 1.0e-12,
        "serial = {serial_residual:e}, session = {session_residual:e}"
    );
    assert_eq!(serial.converged, on_session.converged);
    assert_eq!(serial.sweeps, on_session.sweeps);
}
