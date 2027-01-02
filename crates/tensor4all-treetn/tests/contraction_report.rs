//! Tests for `contract_zipup_with_report*` and `contract_fit*_with_report*`
//! (#1937).
//!
//! Neither zip-up nor fit reports an upper bound on `||A B - result||_F`.
//! Zip-up reports neither bound (demonstrated by an exact `sqrt(2)`
//! counterexample). Fit reports a lower bound `error_lower_bound()` from the
//! last step of the last sweep, because its surroundings are orthonormal and
//! the result is not modified after that step.

use std::sync::Arc;

use num_complex::Complex64;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use tensor4all_core::{
    DynIndex, ExecutionContext, FactorizeAlg, IdxTensor, IndexLike, SvdTruncationPolicy,
    TensorElement,
};
use tensor4all_tensorbackend::{explicit::Session, CpuBackend, CpuExecutionContext, StorageScalar};
use tensor4all_treetn::{
    contract_fit, contract_fit_from_initial, contract_fit_from_initial_on_session,
    contract_fit_from_initial_with_report, contract_fit_from_initial_with_report_on_session,
    contract_fit_in, contract_fit_with_report, contract_fit_with_report_in,
    low_rank_initializer_tree_tn, FitOptions, TreeTN,
};

fn cpu_context() -> ExecutionContext {
    ExecutionContext::Cpu(Arc::new(CpuExecutionContext::from_backend(
        CpuBackend::with_threads(1).expect("CPU backend"),
    )))
}

fn hypot_all(values: &[f64]) -> f64 {
    values.iter().rev().copied().fold(0.0, f64::hypot)
}

fn tn_distance(tn: &TreeTN<IdxTensor, usize>, exact: &IdxTensor) -> f64 {
    tn.to_dense().unwrap().sub(exact).unwrap().norm().unwrap()
}

fn assert_tn_close(
    actual: &TreeTN<IdxTensor, usize>,
    expected: &TreeTN<IdxTensor, usize>,
    tol: f64,
    label: &str,
) {
    assert_eq!(actual.node_count(), expected.node_count(), "{label}");
    assert_eq!(actual.link_dims(), expected.link_dims(), "{label}");
    let diff = actual
        .to_dense()
        .unwrap()
        .sub(&expected.to_dense().unwrap())
        .unwrap()
        .norm()
        .unwrap();
    let scale = expected.to_dense().unwrap().norm().unwrap().max(1.0);
    assert!(
        diff <= tol * scale,
        "{label}: diff={diff:e}, scale={scale:e}"
    );
}

trait ScalarSample: TensorElement + StorageScalar {
    fn from_real(v: f64) -> Self;
    fn random(rng: &mut ChaCha8Rng) -> Self;
}

impl ScalarSample for f64 {
    fn from_real(v: f64) -> Self {
        v
    }

    fn random(rng: &mut ChaCha8Rng) -> Self {
        rng.random_range(-1.0..1.0)
    }
}

impl ScalarSample for Complex64 {
    fn from_real(v: f64) -> Self {
        Complex64::new(v, 0.0)
    }

    fn random(rng: &mut ChaCha8Rng) -> Self {
        Complex64::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0))
    }
}

/// Build a random pair `(A, B)` on a chain `0..length` sharing internal
/// contraction sites `k_i` and carrying free sites `s_i`, `t_i`.
fn random_chain_pair<T: ScalarSample>(
    length: usize,
    site_dim: usize,
    bond_dim: usize,
    seed: u64,
) -> (TreeTN<IdxTensor, usize>, TreeTN<IdxTensor, usize>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let shared: Vec<_> = (0..length).map(|_| DynIndex::new_dyn(site_dim)).collect();
    let bonds_a: Vec<_> = (0..length - 1)
        .map(|_| DynIndex::new_bond(bond_dim).unwrap())
        .collect();
    let bonds_b: Vec<_> = (0..length - 1)
        .map(|_| DynIndex::new_bond(bond_dim).unwrap())
        .collect();

    let mut tensors_a = Vec::with_capacity(length);
    let mut tensors_b = Vec::with_capacity(length);
    for i in 0..length {
        let out_a = DynIndex::new_dyn(site_dim);
        let out_b = DynIndex::new_dyn(site_dim);
        let mut inds_a = vec![out_a, shared[i].clone()];
        let mut inds_b = vec![shared[i].clone(), out_b];
        if i > 0 {
            inds_a.push(bonds_a[i - 1].clone());
            inds_b.push(bonds_b[i - 1].clone());
        }
        if i + 1 < length {
            inds_a.push(bonds_a[i].clone());
            inds_b.push(bonds_b[i].clone());
        }
        let len_a: usize = inds_a.iter().map(|idx| idx.dim()).product();
        let len_b: usize = inds_b.iter().map(|idx| idx.dim()).product();
        let data_a: Vec<T> = (0..len_a).map(|_| T::random(&mut rng)).collect();
        let data_b: Vec<T> = (0..len_b).map(|_| T::random(&mut rng)).collect();
        tensors_a.push(IdxTensor::from_dense(inds_a, data_a).unwrap());
        tensors_b.push(IdxTensor::from_dense(inds_b, data_b).unwrap());
    }
    let names: Vec<usize> = (0..length).collect();
    (
        TreeTN::from_tensors(tensors_a, names.clone()).unwrap(),
        TreeTN::from_tensors(tensors_b, names).unwrap(),
    )
}

/// Build a random pair `(A, B)` on a 3-leaf star with hub `0` and leaves `1, 2, 3`.
fn random_star_pair<T: ScalarSample>(
    site_dim: usize,
    bond_dim: usize,
    seed: u64,
) -> (TreeTN<IdxTensor, usize>, TreeTN<IdxTensor, usize>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let shared: Vec<_> = (0..4).map(|_| DynIndex::new_dyn(site_dim)).collect();
    let bonds_a: Vec<_> = (0..3)
        .map(|_| DynIndex::new_bond(bond_dim).unwrap())
        .collect();
    let bonds_b: Vec<_> = (0..3)
        .map(|_| DynIndex::new_bond(bond_dim).unwrap())
        .collect();

    let mut tensors_a = Vec::with_capacity(4);
    let mut tensors_b = Vec::with_capacity(4);
    // Hub 0
    let mut hub_a = vec![DynIndex::new_dyn(site_dim), shared[0].clone()];
    let mut hub_b = vec![shared[0].clone(), DynIndex::new_dyn(site_dim)];
    hub_a.extend(bonds_a.iter().cloned());
    hub_b.extend(bonds_b.iter().cloned());
    let len_ha: usize = hub_a.iter().map(|i| i.dim()).product();
    let len_hb: usize = hub_b.iter().map(|i| i.dim()).product();
    tensors_a.push(
        IdxTensor::from_dense(hub_a, (0..len_ha).map(|_| T::random(&mut rng)).collect()).unwrap(),
    );
    tensors_b.push(
        IdxTensor::from_dense(hub_b, (0..len_hb).map(|_| T::random(&mut rng)).collect()).unwrap(),
    );
    for leaf in 0..3 {
        let la = vec![
            DynIndex::new_dyn(site_dim),
            shared[leaf + 1].clone(),
            bonds_a[leaf].clone(),
        ];
        let lb = vec![
            shared[leaf + 1].clone(),
            DynIndex::new_dyn(site_dim),
            bonds_b[leaf].clone(),
        ];
        let len_la: usize = la.iter().map(|i| i.dim()).product();
        let len_lb: usize = lb.iter().map(|i| i.dim()).product();
        tensors_a.push(
            IdxTensor::from_dense(la, (0..len_la).map(|_| T::random(&mut rng)).collect()).unwrap(),
        );
        tensors_b.push(
            IdxTensor::from_dense(lb, (0..len_lb).map(|_| T::random(&mut rng)).collect()).unwrap(),
        );
    }
    let names = vec![0, 1, 2, 3];
    (
        TreeTN::from_tensors(tensors_a, names.clone()).unwrap(),
        TreeTN::from_tensors(tensors_b, names).unwrap(),
    )
}

#[test]
fn zipup_discarded_norm_is_neither_upper_nor_lower_bound() {
    // 3-site chain 0 -- 1 -- 2, center 2.
    // Node 0 contracts over shared site k0 with output s0 in {0, 1}:
    //   M[s0=0, a, b] = [[1, 0], [0, 1]] (singular value sqrt(2), right vec (|00> + |11>)/sqrt(2))
    //   M[s0=1, a, b] = [[2, 0], [0, -2]] (singular value 2*sqrt(2), right vec (|00> - |11>)/sqrt(2))
    // Nodes 1 and 2 form an isometry on each operand whose contraction W_R maps
    // |00> -> 1 and |11> -> 1, amplifying (|00> + |11>)/sqrt(2) by sqrt(2) and annihilating
    // (|00> - |11>)/sqrt(2).
    // Capping node 0 to rank 1 drops sqrt(2), while the true error is 2.0 > sqrt(2).
    let s0 = DynIndex::new_dyn(2);
    let k0 = DynIndex::new_dyn(2);
    let k1 = DynIndex::new_dyn(2);
    let s2 = DynIndex::new_dyn(1);
    let a01 = DynIndex::new_bond(2).unwrap();
    let b01 = DynIndex::new_bond(2).unwrap();
    let a12 = DynIndex::new_bond(1).unwrap();
    let b12 = DynIndex::new_bond(1).unwrap();

    // A[0][s0, k0, a01] column-major (shape [2, 2, 2]):
    let mut data_a0 = vec![0.0_f64; 8];
    data_a0[0] = 1.0; // s0=0, k0=0, a=0
    data_a0[6] = 1.0; // s0=0, k0=1, a=1
    data_a0[1] = 2.0; // s0=1, k0=0, a=0
    data_a0[7] = -2.0; // s0=1, k0=1, a=1
    let a0 = IdxTensor::from_dense(vec![s0, k0.clone(), a01.clone()], data_a0).unwrap();

    // B[0][k0, b01] = I
    let b0 = IdxTensor::from_dense(vec![k0, b01.clone()], vec![1.0, 0.0, 0.0, 1.0]).unwrap();

    // A[1][a01, k1, a12] = delta_{a01, k1}
    let a1 = IdxTensor::from_dense(vec![a01, k1.clone(), a12.clone()], vec![1.0, 0.0, 0.0, 1.0])
        .unwrap();
    // B[1][b01, k1, b12] = delta_{b01, k1}
    let b1 = IdxTensor::from_dense(vec![b01, k1, b12.clone()], vec![1.0, 0.0, 0.0, 1.0]).unwrap();

    let a2 = IdxTensor::from_dense(vec![a12, s2.clone()], vec![1.0]).unwrap();
    let b2 = IdxTensor::from_dense(vec![b12, s2], vec![1.0]).unwrap();

    let tn_a = TreeTN::from_tensors(vec![a0, a1, a2], vec![0usize, 1, 2]).unwrap();
    let tn_b = TreeTN::from_tensors(vec![b0, b1, b2], vec![0usize, 1, 2]).unwrap();
    let exact = tn_a.contract_naive(&tn_b).unwrap();

    let (got, report) = tn_a
        .contract_zipup_with_report(&tn_b, &2, None, Some(1))
        .unwrap();
    let plain = tn_a.contract_zipup(&tn_b, &2, None, Some(1)).unwrap();
    assert_tn_close(&got, &plain, 1e-13, "counterexample parity");

    let true_error = tn_distance(&got, &exact);
    let sum_discarded: f64 = report.steps.iter().map(|s| s.discarded_norm.total).sum();
    let rss_discarded = hypot_all(
        &report
            .steps
            .iter()
            .map(|s| s.discarded_norm.total)
            .collect::<Vec<_>>(),
    );
    assert!(
        (true_error - 2.0).abs() < 1e-12,
        "expected true error 2.0, got {true_error}"
    );
    assert!(
        (sum_discarded - 2.0_f64.sqrt()).abs() < 1e-12,
        "expected sum discarded sqrt(2), got {sum_discarded}"
    );
    assert!(
        true_error > sum_discarded * 1.3 && true_error > rss_discarded * 1.3,
        "true_error={true_error}, sum={sum_discarded}, rss={rss_discarded}"
    );
}

fn zipup_known_and_parity_generic<T: ScalarSample>() {
    // 2-site chain: contract_zipup_chain contracts the whole 2-site block at once.
    // Diagonal singular values [1.0, 0.5, 0.25, 1e-6].
    let weights = [1.0_f64, 0.5, 0.25, 1e-6];
    let dim = weights.len();
    let s0 = DynIndex::new_dyn(dim);
    let k0 = DynIndex::new_dyn(dim);
    let s1 = DynIndex::new_dyn(dim);
    let k1 = DynIndex::new_dyn(dim);
    let ba = DynIndex::new_bond(dim).unwrap();
    let bb = DynIndex::new_bond(dim).unwrap();

    let mut da0 = vec![T::zero(); dim * dim * dim];
    let mut db0 = vec![T::zero(); dim * dim];
    let mut da1 = vec![T::zero(); dim * dim * dim];
    let mut db1 = vec![T::zero(); dim * dim];
    for i in 0..dim {
        da0[i + dim * i + dim * dim * i] = T::from_real(1.0);
        db0[i + dim * i] = T::from_real(1.0);
        da1[i + dim * i + dim * dim * i] = T::from_real(weights[i]);
        db1[i + dim * i] = T::from_real(1.0);
    }
    let tn_a = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0, k0.clone(), ba.clone()], da0).unwrap(),
            IdxTensor::from_dense(vec![ba, s1, k1.clone()], da1).unwrap(),
        ],
        vec![0usize, 1],
    )
    .unwrap();
    let tn_b = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![k0, bb.clone()], db0).unwrap(),
            IdxTensor::from_dense(vec![bb, k1], db1).unwrap(),
        ],
        vec![0usize, 1],
    )
    .unwrap();

    let cases = [
        ("exact", None, None, 0.0, 0.0),
        (
            "policy_gram",
            Some(SvdTruncationPolicy::new(1e-3)),
            None,
            1e-6,
            0.0,
        ),
        (
            "cap_only",
            None,
            Some(2),
            hypot_all(&[0.25, 1e-6]),
            hypot_all(&[0.25, 1e-6]),
        ),
        (
            "both_gram",
            Some(SvdTruncationPolicy::new(1e-3)),
            Some(2),
            hypot_all(&[0.25, 1e-6]),
            0.25,
        ),
        (
            "cap_equals_rank",
            Some(SvdTruncationPolicy::new(1e-12)),
            Some(4),
            0.0,
            0.0,
        ),
    ];

    for (label, policy, cap, want_total, want_cap) in cases {
        let plain = tn_a.contract_zipup(&tn_b, &1, policy, cap).unwrap();
        let (reported, report) = tn_a
            .contract_zipup_with_report(&tn_b, &1, policy, cap)
            .unwrap();
        assert_tn_close(&reported, &plain, 1e-13, label);
        assert!(!report.steps.is_empty(), "{label}: expected steps");
        let first = &report.steps[0].discarded_norm;
        // Gram route computes sqrt(lambda_dropped), so accuracy is ~sqrt(eps) * norm.
        let tol = if label.contains("gram") { 1e-6 } else { 1e-12 };
        assert!(
            (first.total - want_total).abs() < tol,
            "{label}: total {} vs {want_total}",
            first.total
        );
        assert!(
            (first.by_max_bond_dim - want_cap).abs() < tol,
            "{label}: cap {} vs {want_cap}",
            first.by_max_bond_dim
        );
    }

    // ExecutionContext sibling parity.
    let context = cpu_context();
    let policy = Some(SvdTruncationPolicy::new(1e-3));
    let plain_in = tn_a
        .contract_zipup_with_in(
            &tn_b,
            &1,
            tensor4all_treetn::CanonicalForm::Unitary,
            policy,
            Some(2),
            &context,
        )
        .unwrap();
    let (reported_in, report_in) = tn_a
        .contract_zipup_with_report_in(&tn_b, &1, policy, Some(2), &context)
        .unwrap();
    assert_tn_close(&reported_in, &plain_in, 1e-13, "zipup_in parity");
    assert!(!report_in.steps.is_empty());
    assert!((report_in.steps[0].discarded_norm.by_max_bond_dim - 0.25).abs() < 1e-12);
}

#[test]
fn zipup_known_and_parity_f64() {
    zipup_known_and_parity_generic::<f64>();
}

#[test]
fn zipup_known_and_parity_c64() {
    zipup_known_and_parity_generic::<Complex64>();
}

fn zipup_tree_parity_generic<T: ScalarSample>() {
    let (a, b) = random_star_pair::<T>(2, 2, 42);
    let policy = Some(SvdTruncationPolicy::new(1e-2));
    let plain = a.contract_zipup(&b, &0, policy, Some(2)).unwrap();
    let (reported, report) = a
        .contract_zipup_with_report(&b, &0, policy, Some(2))
        .unwrap();
    assert_tn_close(&reported, &plain, 1e-12, "zipup star parity");
    assert_eq!(report.steps.len(), 3, "three leaf-to-hub edges");
}

#[test]
fn zipup_tree_parity_f64() {
    zipup_tree_parity_generic::<f64>();
}

#[test]
fn zipup_tree_parity_c64() {
    zipup_tree_parity_generic::<Complex64>();
}

fn fit_lower_bound_and_parity_chain_generic<T: ScalarSample>() {
    for seed in [1_u64, 7, 13, 19, 29, 41, 53, 1015] {
        let (a, b) = random_chain_pair::<T>(4, 2, 2, seed);
        let exact = a.contract_naive(&b).unwrap();
        let exact_norm = exact.norm().unwrap();
        let options = FitOptions::new(2)
            .with_svd_policy(SvdTruncationPolicy::new(1e-10))
            .with_max_bond_dim(2);

        let plain = contract_fit(&a, &b, &3, options.clone()).unwrap();
        let (reported, report) = contract_fit_with_report(&a, &b, &3, options.clone()).unwrap();
        assert_tn_close(&reported, &plain, 1e-11, "fit chain parity");
        let lower = report.error_lower_bound().expect("lower bound present");
        let true_error = tn_distance(&reported, &exact);
        assert!(
            lower <= true_error + 1e-11 * exact_norm,
            "seed {seed}: lower={lower:e} > true_error={true_error:e} (norm={exact_norm:e})"
        );

        let init = low_rank_initializer_tree_tn(&a, &b, 1, seed + 100).unwrap();
        let plain_init =
            contract_fit_from_initial(&a, &b, &3, options.clone(), init.clone()).unwrap();
        let (reported_init, report_init) =
            contract_fit_from_initial_with_report(&a, &b, &3, options.clone(), init.clone())
                .unwrap();
        assert_tn_close(
            &reported_init,
            &plain_init,
            1e-11,
            "fit from_initial parity",
        );
        let lower_init = report_init
            .error_lower_bound()
            .expect("lower bound present");
        let true_error_init = tn_distance(&reported_init, &exact);
        assert!(
            lower_init <= true_error_init + 1e-11 * exact_norm,
            "seed {seed} from_initial: lower={lower_init:e} > true_error={true_error_init:e}"
        );

        if seed == 1 {
            // ExecutionContext sibling parity.
            let context = cpu_context();
            let plain_in = contract_fit_in(&a, &b, &3, options.clone(), &context).unwrap();
            let (rep_in, report_in) =
                contract_fit_with_report_in(&a, &b, &3, options.clone(), &context).unwrap();
            assert_tn_close(&rep_in, &plain_in, 1e-11, "fit_in parity");
            assert!(
                report_in.error_lower_bound().unwrap()
                    <= tn_distance(&rep_in, &exact) + 1e-11 * exact_norm
            );

            // Session sibling parity.
            let mut backend = CpuBackend::with_threads(1).unwrap();
            let (plain_sess, rep_sess, report_sess) = {
                let mut session = Session::new(backend.engine_mut());
                let p = contract_fit_from_initial_on_session(
                    &a,
                    &b,
                    &3,
                    options.clone(),
                    init.clone(),
                    &mut session,
                )
                .unwrap();
                let (r, rep) = contract_fit_from_initial_with_report_on_session(
                    &a,
                    &b,
                    &3,
                    options.clone(),
                    init,
                    &mut session,
                )
                .unwrap();
                (p, r, rep)
            };
            assert_tn_close(
                &rep_sess,
                &plain_sess,
                1e-11,
                "fit_from_initial_on_session parity",
            );
            assert!(
                report_sess.error_lower_bound().unwrap()
                    <= tn_distance(&rep_sess, &exact) + 1e-11 * exact_norm
            );
        }
    }
}

#[test]
fn fit_lower_bound_and_parity_chain_f64() {
    fit_lower_bound_and_parity_chain_generic::<f64>();
}

#[test]
fn fit_lower_bound_and_parity_chain_c64() {
    fit_lower_bound_and_parity_chain_generic::<Complex64>();
}

fn fit_lower_bound_and_parity_star_generic<T: ScalarSample>() {
    for seed in [3_u64, 11, 23, 37] {
        let (a, b) = random_star_pair::<T>(2, 2, seed);
        let exact = a.contract_naive(&b).unwrap();
        let exact_norm = exact.norm().unwrap();
        let options = FitOptions::new(2)
            .with_svd_policy(SvdTruncationPolicy::new(1e-10))
            .with_max_bond_dim(2);
        let plain = contract_fit(&a, &b, &0, options.clone()).unwrap();
        let (reported, report) = contract_fit_with_report(&a, &b, &0, options.clone()).unwrap();
        assert_tn_close(&reported, &plain, 1e-11, "fit star parity");
        let lower = report.error_lower_bound().expect("lower bound present");
        let true_error = tn_distance(&reported, &exact);
        assert!(
            lower <= true_error + 1e-11 * exact_norm,
            "star seed {seed}: lower={lower:e} > true_error={true_error:e}"
        );
    }
}

#[test]
fn fit_lower_bound_and_parity_star_f64() {
    fit_lower_bound_and_parity_star_generic::<f64>();
}

#[test]
fn fit_lower_bound_and_parity_star_c64() {
    fit_lower_bound_and_parity_star_generic::<Complex64>();
}

#[test]
fn fit_zero_sweeps_and_non_svd_rejection() {
    let (a, b) = random_chain_pair::<f64>(3, 2, 2, 5);
    let (_, report) = contract_fit_with_report(&a, &b, &2, FitOptions::new(0)).unwrap();
    assert!(report.steps.is_empty());
    assert_eq!(report.error_lower_bound(), None);

    for alg in [FactorizeAlg::LU, FactorizeAlg::CI, FactorizeAlg::RSVD] {
        let options = FitOptions::new(1).with_factorize_alg(alg);
        assert!(
            contract_fit_with_report(&a, &b, &2, options).is_err(),
            "expected error for {alg:?}"
        );
    }

    // Zero cap share when rank only equals cap.
    let s0 = DynIndex::new_dyn(2);
    let k0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let k1 = DynIndex::new_dyn(2);
    let ba = DynIndex::new_bond(1).unwrap();
    let bb = DynIndex::new_bond(1).unwrap();
    let prod_a = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0, k0.clone(), ba.clone()], vec![1.0, 0.0, 0.0, 1.0])
                .unwrap(),
            IdxTensor::from_dense(vec![ba, s1, k1.clone()], vec![1.0, 0.0, 0.0, 1.0]).unwrap(),
        ],
        vec![0usize, 1],
    )
    .unwrap();
    let prod_b = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![k0, bb.clone()], vec![1.0, 0.0]).unwrap(),
            IdxTensor::from_dense(vec![bb, k1], vec![1.0, 0.0]).unwrap(),
        ],
        vec![0usize, 1],
    )
    .unwrap();
    let options = FitOptions::new(1)
        .with_svd_policy(SvdTruncationPolicy::new(1e-12))
        .with_max_bond_dim(1);
    let (_, report) = contract_fit_with_report(&prod_a, &prod_b, &1, options).unwrap();
    assert!(!report.steps.is_empty());
    assert!(
        report
            .steps
            .iter()
            .all(|s| s.discarded_norm.by_max_bond_dim == 0.0),
        "rank-1 state with cap 1 must have zero cap share"
    );
}
