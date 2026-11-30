//! Explicit-session vector arithmetic (`scale_on_session`, `axpby_on_session`,
//! `direct_sum_on_session`, `conj_on_session`, `fuse_indices_on_session`) and
//! session-scoped local Krylov solvers (`gmres_on_session`,
//! `gmres_affine_on_session`, `gmres_affine_with_absolute_tolerance_on_session`,
//! `cg_on_session`, `bicgstab_on_session`).

use std::sync::mpsc;
use std::time::Duration;

use num_complex::{Complex32, Complex64};
use tensor4all_core::krylov::{
    bicgstab, bicgstab_on_session, cg, cg_on_session, gmres, gmres_affine, gmres_affine_on_session,
    gmres_affine_with_absolute_tolerance, gmres_affine_with_absolute_tolerance_on_session,
    gmres_on_session, BiCgStabOptions, CgOptions, GmresOptions, KrylovError,
};
use tensor4all_core::{
    axpby_on_session, conj_on_session, contract_pair_on_session, direct_sum, direct_sum_on_session,
    fuse_indices_on_session, scale_on_session, AnyScalar, DynIndex, IdxTensor, IdxTensorError,
    LinearizationOrder, PairwiseContractionOptions, TensorContractionLike, TensorLike,
    TensorVectorSpace,
};
use tensor4all_tensorbackend::{explicit::Session, with_default_backend, CpuBackend};

fn with_session<R>(f: impl FnOnce(&mut Session<'_>) -> R) -> R {
    let mut backend = CpuBackend::with_threads(1).expect("single-thread CPU backend");
    let mut session = Session::new(backend.engine_mut());
    f(&mut session)
}

#[test]
fn scale_on_session_matches_scale_across_dtypes() {
    let i = DynIndex::new_dyn(3);

    // f32 stays f32 with real scalar, becomes c32 with complex scalar.
    let t_f32 = IdxTensor::from_dense(vec![i.clone()], vec![1.0_f32, -2.0, 3.5]).unwrap();
    let s_real = AnyScalar::new_real(2.5);
    let s_cplx = AnyScalar::new_complex(1.0, -2.0);
    let (got_f32, got_c32) = with_session(|session| {
        let r = scale_on_session(session, &t_f32, s_real.clone()).unwrap();
        let c = scale_on_session(session, &t_f32, s_cplx.clone()).unwrap();
        (r, c)
    });
    assert!(got_f32.is_f32());
    assert_eq!(
        got_f32.to_vec::<f32>().unwrap(),
        t_f32
            .scale(s_real.clone())
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    );
    assert!(got_c32.is_c32());
    assert_eq!(
        got_c32.to_vec::<Complex32>().unwrap(),
        t_f32
            .scale(s_cplx.clone())
            .unwrap()
            .to_vec::<Complex32>()
            .unwrap()
    );

    // f64 and Complex64.
    let t_f64 = IdxTensor::from_dense(vec![i.clone()], vec![1.25_f64, -2.5, 4.0]).unwrap();
    let t_c64 = IdxTensor::from_dense(
        vec![i],
        vec![
            Complex64::new(1.0, 2.0),
            Complex64::new(-3.0, 0.5),
            Complex64::new(0.25, -1.5),
        ],
    )
    .unwrap();
    let (got_f64, got_c64) = with_session(|session| {
        let a = scale_on_session(session, &t_f64, s_real.clone()).unwrap();
        let b = scale_on_session(session, &t_c64, s_cplx.clone()).unwrap();
        (a, b)
    });
    assert_eq!(
        got_f64.to_vec::<f64>().unwrap(),
        t_f64.scale(s_real).unwrap().to_vec::<f64>().unwrap()
    );
    assert_eq!(
        got_c64.to_vec::<Complex64>().unwrap(),
        t_c64.scale(s_cplx).unwrap().to_vec::<Complex64>().unwrap()
    );
}

#[test]
fn axpby_on_session_aligns_indices_and_matches_axpby() {
    let i = DynIndex::new_dyn(2);
    let j = DynIndex::new_dyn(3);

    let lhs = IdxTensor::from_dense(
        vec![i.clone(), j.clone()],
        vec![
            Complex64::new(1.0, 0.5),
            Complex64::new(2.0, -0.5),
            Complex64::new(3.0, 0.25),
            Complex64::new(4.0, -0.25),
            Complex64::new(5.0, 1.0),
            Complex64::new(6.0, -1.0),
        ],
    )
    .unwrap();
    // Permuted axis order `[j, i]` on rhs.
    let rhs = IdxTensor::from_dense(
        vec![j.clone(), i.clone()],
        vec![
            Complex64::new(0.5, -1.0),
            Complex64::new(1.5, 0.25),
            Complex64::new(-2.0, 0.5),
            Complex64::new(0.25, 1.0),
            Complex64::new(3.0, -0.75),
            Complex64::new(-1.0, 2.0),
        ],
    )
    .unwrap();

    let a = AnyScalar::new_complex(1.5, -0.5);
    let b = AnyScalar::new_complex(-0.75, 0.25);
    let expected = lhs.axpby(a.clone(), &rhs, b.clone()).unwrap();
    let actual = with_session(|session| axpby_on_session(session, &lhs, a, &rhs, b).unwrap());

    assert_eq!(actual.indices(), expected.indices());
    let diff = actual.sub(&expected).unwrap().maxabs().unwrap();
    assert!(diff < 1e-13, "axpby_on_session diff = {diff:e}");

    // Mismatched index set is rejected cleanly.
    let k = DynIndex::new_dyn(2);
    let bad = IdxTensor::from_dense(vec![k, j], vec![1.0_f64; 6]).unwrap();
    let err = with_session(|session| {
        axpby_on_session(
            session,
            &lhs,
            AnyScalar::new_real(1.0),
            &bad,
            AnyScalar::new_real(1.0),
        )
    });
    assert!(matches!(err, Err(IdxTensorError::Operation { .. })));
}

#[test]
fn direct_sum_on_session_matches_direct_sum_with_mixed_dtypes() {
    let site = DynIndex::new_dyn(2);
    let b0 = DynIndex::new_dyn(2);
    let b1 = DynIndex::new_dyn(3);

    let t0 = IdxTensor::from_dense(vec![site.clone(), b0.clone()], vec![1.0_f32, 2.0, 3.0, 4.0])
        .unwrap();
    // Reversed index order and wider complex dtype on second operand.
    let t1 = IdxTensor::from_dense(
        vec![b1.clone(), site.clone()],
        vec![
            Complex64::new(5.0, 1.0),
            Complex64::new(6.0, -1.0),
            Complex64::new(7.0, 0.5),
            Complex64::new(8.0, -0.5),
            Complex64::new(9.0, 2.0),
            Complex64::new(10.0, -2.0),
        ],
    )
    .unwrap();

    let (expected, exp_inds) = direct_sum(&t0, &t1, &[(b0.clone(), b1.clone())]).unwrap();
    let (actual, act_inds) =
        with_session(|session| direct_sum_on_session(session, &t0, &t1, &[(b0, b1)]).unwrap());

    assert_eq!(act_inds.len(), 1);
    assert_eq!(act_inds[0].dim, exp_inds[0].dim);
    assert_eq!(actual.dims(), expected.dims());
    assert_eq!(
        actual.to_vec::<Complex64>().unwrap(),
        expected.to_vec::<Complex64>().unwrap()
    );
}

#[test]
fn conj_and_fuse_indices_on_session_match_global() {
    let i = DynIndex::new_dyn(2);
    let j = DynIndex::new_dyn(3);
    let k = DynIndex::new_dyn(2);
    let fused = DynIndex::new_dyn(6);
    let data: Vec<Complex64> = (0..12)
        .map(|n| Complex64::new(n as f64 + 0.5, -(n as f64) * 0.25))
        .collect();
    let tensor = IdxTensor::from_dense(vec![i.clone(), j.clone(), k.clone()], data).unwrap();

    let (conj_actual, fused_actual) = with_session(|session| {
        let c = conj_on_session(session, &tensor).unwrap();
        let f = fuse_indices_on_session(
            session,
            &tensor,
            &[i.clone(), j.clone()],
            fused.clone(),
            LinearizationOrder::ColumnMajor,
        )
        .unwrap();
        (c, f)
    });

    assert_eq!(
        conj_actual.to_vec::<Complex64>().unwrap(),
        tensor.conj().to_vec::<Complex64>().unwrap()
    );
    let fused_expected = tensor
        .fuse_indices(&[i, j], fused, LinearizationOrder::ColumnMajor)
        .unwrap();
    assert_eq!(fused_actual.indices(), fused_expected.indices());
    assert_eq!(
        fused_actual.to_vec::<Complex64>().unwrap(),
        fused_expected.to_vec::<Complex64>().unwrap()
    );
}

#[test]
fn session_krylov_solvers_match_global_and_never_enter_global_backend() {
    let i = DynIndex::new_dyn(3);
    let i_in = i.prime();

    // Hermitian positive-definite complex 3x3 matrix (column-major).
    let a_hpd = IdxTensor::from_dense(
        vec![i.clone(), i_in.clone()],
        vec![
            Complex64::new(4.0, 0.0),
            Complex64::new(0.5, -0.25),
            Complex64::new(0.1, 0.2),
            Complex64::new(0.5, 0.25),
            Complex64::new(3.5, 0.0),
            Complex64::new(-0.2, 0.3),
            Complex64::new(0.1, -0.2),
            Complex64::new(-0.2, -0.3),
            Complex64::new(5.0, 0.0),
        ],
    )
    .unwrap();
    // Non-Hermitian complex 3x3 matrix for GMRES & BiCGSTAB.
    let a_gen = IdxTensor::from_dense(
        vec![i.clone(), i_in.clone()],
        vec![
            Complex64::new(3.0, 0.5),
            Complex64::new(0.4, -0.1),
            Complex64::new(-0.2, 0.3),
            Complex64::new(-0.3, 0.6),
            Complex64::new(2.5, -0.4),
            Complex64::new(0.5, 0.2),
            Complex64::new(0.1, -0.2),
            Complex64::new(-0.4, 0.1),
            Complex64::new(4.0, 0.3),
        ],
    )
    .unwrap();
    let b = IdxTensor::from_dense(
        vec![i.clone()],
        vec![
            Complex64::new(1.0, -0.5),
            Complex64::new(-2.0, 1.25),
            Complex64::new(0.75, 0.5),
        ],
    )
    .unwrap();
    let x0 = IdxTensor::zeros::<Complex64>(vec![i.clone()]).unwrap();

    let gmres_opts = GmresOptions {
        max_iter: 10,
        rtol: 1e-12,
        max_restarts: 5,
        verbose: false,
        check_true_residual: true,
    };
    let cg_opts = CgOptions {
        max_iter: 20,
        rtol: 1e-12,
        atol: 0.0,
        hermitian_tol: 1e-10,
    };
    let bicg_opts = BiCgStabOptions {
        max_iter: 20,
        rtol: 1e-12,
        atol: 0.0,
    };

    // Global references (before locking the process-global backend).
    let apply_global = |mat: &IdxTensor| {
        let mat = mat.clone();
        let i = i.clone();
        let i_in = i_in.clone();
        move |x: &IdxTensor| {
            let x_in = x.replaceind(&i, &i_in)?;
            Ok(mat.contract_pair(&x_in)?)
        }
    };
    let ref_gmres = gmres(apply_global(&a_gen), &b, &x0, &gmres_opts).unwrap();
    let ref_gmres_aff = gmres_affine(
        apply_global(&a_gen),
        &b,
        &x0,
        AnyScalar::new_complex(1.5, -0.25),
        AnyScalar::new_complex(0.5, 0.2),
        &gmres_opts,
    )
    .unwrap();
    let ref_gmres_abs = gmres_affine_with_absolute_tolerance(
        apply_global(&a_gen),
        &b,
        &x0,
        AnyScalar::new_real(1.0),
        AnyScalar::new_real(0.5),
        &gmres_opts,
        1e-12,
    )
    .unwrap();
    let ref_cg = cg(apply_global(&a_hpd), &b, &x0, &cg_opts).unwrap();
    let ref_bicg = bicgstab(apply_global(&a_gen), &b, &x0, &bicg_opts).unwrap();

    // Hold the process-global backend; every session-scoped call must finish without blocking.
    let (got_gmres, got_gmres_aff, got_gmres_abs, got_cg, got_bicg, got_closed, got_err) =
        with_default_backend(|_global| {
            let (tx, rx) = mpsc::channel();
            let a_hpd = a_hpd.clone();
            let a_gen = a_gen.clone();
            let b = b.clone();
            let x0 = x0.clone();
            let i = i.clone();
            let i_in = i_in.clone();
            let gmres_opts = gmres_opts.clone();
            let cg_opts = cg_opts.clone();
            let bicg_opts = bicg_opts.clone();
            let worker = std::thread::spawn(move || {
                let res = with_session(|session| {
                    let apply_mat = |mat: &IdxTensor,
                                     session: &mut Session<'_>,
                                     x: &IdxTensor|
                     -> anyhow::Result<IdxTensor> {
                        let x_in = x.replaceind(&i, &i_in)?;
                        Ok(contract_pair_on_session(
                            session,
                            mat,
                            &x_in,
                            PairwiseContractionOptions::new(),
                        )?)
                    };
                    let g = gmres_on_session(
                        session,
                        |s, x| apply_mat(&a_gen, s, x),
                        &b,
                        &x0,
                        &gmres_opts,
                    )
                    .unwrap();
                    let ga = gmres_affine_on_session(
                        session,
                        |s, x| apply_mat(&a_gen, s, x),
                        &b,
                        &x0,
                        AnyScalar::new_complex(1.5, -0.25),
                        AnyScalar::new_complex(0.5, 0.2),
                        &gmres_opts,
                    )
                    .unwrap();
                    let gabs = gmres_affine_with_absolute_tolerance_on_session(
                        session,
                        |s, x| apply_mat(&a_gen, s, x),
                        &b,
                        &x0,
                        AnyScalar::new_real(1.0),
                        AnyScalar::new_real(0.5),
                        &gmres_opts,
                        1e-12,
                    )
                    .unwrap();
                    let c =
                        cg_on_session(session, |s, x| apply_mat(&a_hpd, s, x), &b, &x0, &cg_opts)
                            .unwrap();
                    let bc = bicgstab_on_session(
                        session,
                        |s, x| apply_mat(&a_gen, s, x),
                        &b,
                        &x0,
                        &bicg_opts,
                    )
                    .unwrap();
                    // Closed-form a1 = 0 path on session.
                    let closed = gmres_affine_on_session(
                        session,
                        |s, x| apply_mat(&a_gen, s, x),
                        &b,
                        &x0,
                        AnyScalar::new_real(2.0),
                        AnyScalar::new_real(0.0),
                        &gmres_opts,
                    )
                    .unwrap();
                    // Typed KrylovError classification preserved.
                    let err = gmres_affine_on_session(
                        session,
                        |s, x| apply_mat(&a_gen, s, x),
                        &b,
                        &x0,
                        AnyScalar::new_real(0.0),
                        AnyScalar::new_real(0.0),
                        &gmres_opts,
                    )
                    .unwrap_err();
                    (g, ga, gabs, c, bc, closed, err)
                });
                let _ = tx.send(res);
            });
            let out = rx
                .recv_timeout(Duration::from_secs(10))
                .expect("session Krylov blocked on process-global backend");
            worker.join().unwrap();
            out
        });

    assert!(got_gmres.converged);
    assert!(
        got_gmres
            .solution
            .sub(&ref_gmres.solution)
            .unwrap()
            .maxabs()
            .unwrap()
            < 1e-11
    );
    assert!(got_gmres_aff.converged);
    assert!(
        got_gmres_aff
            .solution
            .sub(&ref_gmres_aff.solution)
            .unwrap()
            .maxabs()
            .unwrap()
            < 1e-11
    );
    assert!(got_gmres_abs.converged);
    assert!(
        got_gmres_abs
            .solution
            .sub(&ref_gmres_abs.solution)
            .unwrap()
            .maxabs()
            .unwrap()
            < 1e-11
    );
    assert!(got_cg.converged);
    assert!(
        got_cg
            .solution
            .sub(&ref_cg.solution)
            .unwrap()
            .maxabs()
            .unwrap()
            < 1e-11
    );
    assert!(got_bicg.converged);
    assert!(
        got_bicg
            .solution
            .sub(&ref_bicg.solution)
            .unwrap()
            .maxabs()
            .unwrap()
            < 1e-11
    );
    assert!(got_closed.converged);
    assert_eq!(got_closed.iterations, 0);
    let expected_closed = b.scale(AnyScalar::new_real(0.5)).unwrap();
    assert!(
        got_closed
            .solution
            .sub(&expected_closed)
            .unwrap()
            .maxabs()
            .unwrap()
            < 1e-13
    );
    assert!(matches!(got_err, KrylovError::NoAffineCoefficient));
}
