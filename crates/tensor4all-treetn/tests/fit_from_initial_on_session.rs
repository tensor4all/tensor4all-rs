//! `contract_fit_from_initial_on_session`: the Fit contraction from a
//! caller-supplied starting state, run on a caller-owned `Session`.

use tenferro_cpu::CpuEngine;
use tensor4all_core::{
    AnyScalar, DynIndex, FactorizeAlg, IdxTensor, IndexLike, SvdTruncationPolicy,
};
use tensor4all_tensorbackend::explicit::Session;
use tensor4all_treetn::{
    contract_fit_from_initial, contract_fit_from_initial_on_session, low_rank_initializer_tree_tn,
    CanonicalForm, CanonicalizationOptions, FitOptions, TreeTN,
};

/// A chain whose node `k` carries `sites[k]` and fresh bonds of `bond_dim`.
pub(crate) fn chain(
    sites: &[Vec<DynIndex>],
    bond_dim: usize,
    offset: usize,
) -> TreeTN<IdxTensor, usize> {
    let n = sites.len();
    let bonds: Vec<DynIndex> = (0..n - 1).map(|_| DynIndex::new_dyn(bond_dim)).collect();
    let mut tensors = Vec::with_capacity(n);
    for (k, node_sites) in sites.iter().enumerate() {
        let mut indices = Vec::new();
        if k > 0 {
            indices.push(bonds[k - 1].clone());
        }
        indices.extend(node_sites.iter().cloned());
        if k + 1 < n {
            indices.push(bonds[k].clone());
        }
        let len: usize = indices.iter().map(IndexLike::dim).product();
        let data: Vec<f64> = (0..len)
            .map(|i| (((i + 3 * k + offset) as f64) * 0.37).sin())
            .collect();
        tensors.push(IdxTensor::from_dense(indices, data).unwrap());
    }
    TreeTN::from_tensors(tensors, (0..n).collect()).unwrap()
}

pub(crate) struct Pair {
    pub(crate) a: TreeTN<IdxTensor, usize>,
    pub(crate) b: TreeTN<IdxTensor, usize>,
    pub(crate) out_a: Vec<DynIndex>,
    pub(crate) contracted: Vec<DynIndex>,
    pub(crate) out_b: Vec<DynIndex>,
}

/// `A` carries an output site and a contracted site on each node, `B` the
/// contracted site and its own output site.
pub(crate) fn pair(n: usize) -> Pair {
    let out_a: Vec<DynIndex> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let contracted: Vec<DynIndex> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let out_b: Vec<DynIndex> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let a_sites: Vec<Vec<DynIndex>> = (0..n)
        .map(|k| vec![out_a[k].clone(), contracted[k].clone()])
        .collect();
    let b_sites: Vec<Vec<DynIndex>> = (0..n)
        .map(|k| vec![contracted[k].clone(), out_b[k].clone()])
        .collect();
    Pair {
        a: chain(&a_sites, 2, 0),
        b: chain(&b_sites, 2, 11),
        out_a,
        contracted,
        out_b,
    }
}

pub(crate) fn dense_distance(
    left: &TreeTN<IdxTensor, usize>,
    right: &TreeTN<IdxTensor, usize>,
) -> f64 {
    left.to_dense()
        .unwrap()
        .distance(&right.to_dense().unwrap())
        .unwrap()
}

pub(crate) fn with_session<R>(run: impl FnOnce(&mut Session<'_>) -> R) -> R {
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    run(&mut session)
}

#[test]
fn session_fit_from_initial_matches_global_and_exact_product() {
    let Pair { a, b, .. } = pair(3);
    let center = 1usize;
    let exact = a.contract_naive(&b).unwrap();
    let options = FitOptions::new(4)
        .with_svd_policy(SvdTruncationPolicy::new(1e-12))
        .with_convergence_tol(1e-14);
    let init = low_rank_initializer_tree_tn(&a, &b, 1, 7).unwrap();

    let global = contract_fit_from_initial(&a, &b, &center, options.clone(), init.clone()).unwrap();
    let on_session = with_session(|session| {
        contract_fit_from_initial_on_session(&a, &b, &center, options, init, session).unwrap()
    });

    let session_vs_global = dense_distance(&on_session, &global);
    assert!(
        session_vs_global < 1e-12,
        "session and global fits from one start differ: {session_vs_global:.3e}"
    );
    let residual = on_session.to_dense().unwrap().distance(&exact).unwrap();
    assert!(residual < 1e-10, "fit residual {residual:.3e}");
}

#[test]
fn session_fit_from_initial_with_zero_sweeps_returns_the_start() {
    let Pair { a, b, .. } = pair(3);
    let init = low_rank_initializer_tree_tn(&a, &b, 1, 3).unwrap();
    let out = with_session(|session| {
        contract_fit_from_initial_on_session(&a, &b, &2, FitOptions::new(0), init.clone(), session)
            .unwrap()
    });
    assert_eq!(dense_distance(&out, &init), 0.0);
    assert_eq!(out.canonical_region(), init.canonical_region());
    assert_eq!(out.canonical_form(), init.canonical_form());
}

#[test]
fn fit_from_initial_with_zero_sweeps_preserves_canonical_center_and_log_norm() {
    let Pair { a, b, .. } = pair(3);
    let init = low_rank_initializer_tree_tn(&a, &b, 2, 3)
        .unwrap()
        .scale(AnyScalar::new_real(20.0))
        .unwrap()
        .canonicalize([0usize], CanonicalizationOptions::forced())
        .unwrap();

    assert_eq!(init.canonical_region().iter().collect::<Vec<_>>(), vec![&0]);
    assert_eq!(init.canonical_form(), Some(CanonicalForm::Unitary));

    let expected_log_norm = init.to_dense().unwrap().norm().unwrap().ln();
    let root_node_log_norm = init
        .tensor(init.node_index(&2).unwrap())
        .unwrap()
        .norm()
        .unwrap()
        .ln();
    assert!(
        (expected_log_norm - root_node_log_norm).abs() > 1.0,
        "test setup must separate the true network norm from the non-center isometry norm"
    );

    let mut out_global =
        contract_fit_from_initial(&a, &b, &2, FitOptions::new(0), init.clone()).unwrap();
    assert_eq!(dense_distance(&out_global, &init), 0.0);
    assert_eq!(out_global.canonical_region(), init.canonical_region());
    assert_eq!(out_global.canonical_form(), Some(CanonicalForm::Unitary));
    let global_log_norm = out_global.log_norm().unwrap();
    assert!(
        (global_log_norm - expected_log_norm).abs() < 1e-12,
        "global zero-sweep log_norm {global_log_norm} != dense log_norm {expected_log_norm}"
    );

    with_session(|session| {
        let mut out_session = contract_fit_from_initial_on_session(
            &a,
            &b,
            &2,
            FitOptions::new(0),
            init.clone(),
            session,
        )
        .unwrap();
        assert_eq!(dense_distance(&out_session, &init), 0.0);
        assert_eq!(out_session.canonical_region(), init.canonical_region());
        assert_eq!(out_session.canonical_form(), Some(CanonicalForm::Unitary));
        let session_log_norm = out_session.log_norm_on_session(session).unwrap();
        assert!(
            (session_log_norm - expected_log_norm).abs() < 1e-12,
            "session zero-sweep log_norm_on_session {session_log_norm} != dense log_norm {expected_log_norm}"
        );
        let fallback_log_norm = out_session.log_norm().unwrap();
        assert!(
            (fallback_log_norm - expected_log_norm).abs() < 1e-12,
            "session zero-sweep log_norm {fallback_log_norm} != dense log_norm {expected_log_norm}"
        );

        let missing_center_err = contract_fit_from_initial_on_session(
            &a,
            &b,
            &99,
            FitOptions::new(0),
            init.clone(),
            session,
        )
        .unwrap_err()
        .to_string();
        assert!(
            missing_center_err.contains("99"),
            "unexpected error for missing center: {missing_center_err}"
        );
    });
}

#[test]
fn session_fit_from_initial_rsvd_matches_global() {
    let Pair { a, b, .. } = pair(3);
    let center = 0usize;
    let exact = a.contract_naive(&b).unwrap();
    // The exact product bond is 2 * 2 = 4; a cap of 8 keeps the result exact.
    let options = FitOptions::new(2)
        .with_max_bond_dim(8)
        .with_factorize_alg(FactorizeAlg::RSVD);
    let init = low_rank_initializer_tree_tn(&a, &b, 2, 5).unwrap();

    let global = contract_fit_from_initial(&a, &b, &center, options.clone(), init.clone()).unwrap();
    let on_session = with_session(|session| {
        contract_fit_from_initial_on_session(&a, &b, &center, options, init, session).unwrap()
    });

    let session_vs_global = dense_distance(&on_session, &global);
    assert!(
        session_vs_global < 1e-10,
        "session and global RSVD fits differ: {session_vs_global:.3e}"
    );
    let residual = on_session.to_dense().unwrap().distance(&exact).unwrap();
    assert!(residual < 1e-10, "RSVD fit residual {residual:.3e}");
}

#[test]
fn fit_from_initial_rejects_a_start_with_another_topology() {
    let Pair {
        a, b, out_a, out_b, ..
    } = pair(3);
    let two_nodes = chain(
        &[
            vec![out_a[0].clone(), out_b[0].clone()],
            vec![out_a[1].clone(), out_b[1].clone()],
        ],
        1,
        0,
    );
    let err = with_session(|session| {
        contract_fit_from_initial_on_session(&a, &b, &0, FitOptions::new(1), two_nodes, session)
            .unwrap_err()
            .to_string()
    });
    assert!(err.contains("same topology"), "unexpected error: {err}");
}

/// A start whose site index differs from the output only by its prime level
/// has the same id; both entries must still refuse it.
#[test]
fn fit_from_initial_rejects_a_start_with_other_site_indices() {
    let Pair {
        a,
        b,
        out_a,
        contracted,
        out_b,
    } = pair(3);
    let mut out_a_primed = out_a.clone();
    out_a_primed[0] = out_a[0].prime();
    let a_primed_sites: Vec<Vec<DynIndex>> = (0..3)
        .map(|k| vec![out_a_primed[k].clone(), contracted[k].clone()])
        .collect();
    let a_primed = chain(&a_primed_sites, 2, 0);
    let wrong_start = low_rank_initializer_tree_tn(&a_primed, &b, 1, 1).unwrap();

    let global_err = contract_fit_from_initial(&a, &b, &0, FitOptions::new(1), wrong_start.clone())
        .unwrap_err()
        .to_string();
    assert!(
        global_err.contains("site indices"),
        "unexpected error: {global_err}"
    );
    let session_err = with_session(|session| {
        contract_fit_from_initial_on_session(&a, &b, &0, FitOptions::new(1), wrong_start, session)
            .unwrap_err()
            .to_string()
    });
    assert!(
        session_err.contains("site indices"),
        "unexpected error: {session_err}"
    );

    // A start that also carries a contracted site is refused as well.
    let mut extra_sites: Vec<Vec<DynIndex>> = (0..3)
        .map(|k| vec![out_a[k].clone(), out_b[k].clone()])
        .collect();
    extra_sites[2].push(contracted[2].clone());
    let extra = chain(&extra_sites, 1, 0);
    let err = contract_fit_from_initial(&a, &b, &0, FitOptions::new(1), extra)
        .unwrap_err()
        .to_string();
    assert!(err.contains("site indices"), "unexpected error: {err}");
}
