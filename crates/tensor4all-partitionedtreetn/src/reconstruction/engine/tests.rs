use tensor4all_core::{DynIndex, IdxTensor, SvdTruncationPolicy};
use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
use tensor4all_treetn::{TreeTN, TruncationOptions};

use super::{truncate_toward_allowance, MergeExecution, MAX_TRUNCATION_ATTEMPTS};
use crate::{Projector, SubDomainTreeTN};

/// Build a 3-node (2-edge) chain whose two bonds have independent, exact
/// singular values `[sqrt(main^2 + sum(tail^2)), tail[0], tail[1], tail[2]]`.
///
/// Each nonzero entry lives at a distinct `(i, s1, j)` coordinate, so the
/// orthogonal tails on bond `(0, 1)` and bond `(1, 2)` do not interfere with
/// each other during a two-site sweep.
fn two_edge_independent_tails(main: f64, tail: [f64; 3]) -> SubDomainTreeTN<usize> {
    let dim = 4;
    let s0 = DynIndex::new_dyn(dim);
    let s1 = DynIndex::new_dyn(dim);
    let s2 = DynIndex::new_dyn(dim);
    let b01 = DynIndex::new_dyn(dim);
    let b12 = DynIndex::new_dyn(dim);

    let mut eye = vec![0.0_f64; dim * dim];
    for k in 0..dim {
        eye[k + k * dim] = 1.0;
    }

    // Column-major layout for indices [b01, s1, b12].
    let mut mid = vec![0.0_f64; dim * dim * dim];
    let idx = |i: usize, s: usize, j: usize| i + dim * (s + dim * j);
    mid[idx(0, 0, 0)] = main;
    for (k, &weight) in tail.iter().enumerate() {
        let slot = k + 1;
        mid[idx(slot, slot, 0)] = weight;
        mid[idx(0, slot, slot)] = weight;
    }

    let tree = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0, b01.clone()], eye.clone()).unwrap(),
            IdxTensor::from_dense(vec![b01, s1, b12.clone()], mid).unwrap(),
            IdxTensor::from_dense(vec![b12, s2], eye).unwrap(),
        ],
        vec![0usize, 1, 2],
    )
    .unwrap();
    SubDomainTreeTN::from_treetn(tree).unwrap()
}

/// Build a 10-node (9-edge) chain whose middle bond has singular values
/// `[main, small]` and all other bonds have dimension 1.
fn nine_edge_chain_with_one_small_sv(main: f64, small: f64) -> SubDomainTreeTN<usize> {
    let nodes = 10usize;
    let split_edge = 4usize;
    let sites: Vec<DynIndex> = (0..nodes).map(|_| DynIndex::new_dyn(2)).collect();
    let bonds: Vec<DynIndex> = (0..nodes - 1)
        .map(|edge| DynIndex::new_dyn(if edge == split_edge { 2 } else { 1 }))
        .collect();

    let mut tensors = Vec::with_capacity(nodes);
    for node in 0..nodes {
        let mut indices = vec![sites[node].clone()];
        if node > 0 {
            indices.push(bonds[node - 1].clone());
        }
        if node + 1 < nodes {
            indices.push(bonds[node].clone());
        }
        let len: usize = indices.iter().map(|ix| ix.dim).product();
        let data = if node == split_edge {
            // Indices: [site(2), left_bond(1), right_bond(2)] -> column-major [s, 0, r]
            // Diagonal in (site, right_bond): identity on the left of the rank-2 cut.
            vec![1.0, 0.0, 0.0, 1.0]
        } else if node == split_edge + 1 {
            // Indices: [site(2), left_bond(2), right_bond(1)] -> column-major [s, l, 0]
            // Diagonal weights [main, small] across (site, left_bond).
            vec![main, 0.0, 0.0, small]
        } else {
            // Normalized unit vector [1.0, 0.0] on each trivial site.
            let mut v = vec![0.0; len];
            v[0] = 1.0;
            v
        };
        tensors.push(IdxTensor::from_dense(indices, data).unwrap());
    }
    let tree = TreeTN::from_tensors(tensors, (0..nodes).collect()).unwrap();
    SubDomainTreeTN::from_treetn(tree).unwrap()
}

/// Build a 2-node, bond-dim-2 network with norm O(1e12) in a non-axis-aligned
/// basis, so QR/SVD roundoff is O(eps * 1e12) ~ 1e-4 — well above `allowance =
/// 1e-8` while `cutoff = (allowance / 2^k)^2` stays strictly positive across
/// every halving attempt.
fn high_norm_rotated_pair() -> SubDomainTreeTN<usize> {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let bond = DynIndex::new_dyn(2);
    let (c, s) = (1.0_f64.cos(), 1.0_f64.sin());
    let scale = 1.0e12;
    let t0 = IdxTensor::from_dense(
        vec![s0, bond.clone()],
        vec![scale * c, scale * s, -scale * s, scale * c],
    )
    .unwrap();
    let t1 =
        IdxTensor::from_dense(vec![bond, s1], vec![1.3 * c, 0.7 * s, -0.7 * s, 1.3 * c]).unwrap();
    let tree = TreeTN::from_tensors(vec![t0, t1], vec![0usize, 1]).unwrap();
    SubDomainTreeTN::from_treetn(tree).unwrap()
}

fn single_shot_residual(source: &SubDomainTreeTN<usize>, center: usize, local: f64) -> f64 {
    let policy = SvdTruncationPolicy::new(local * local)
        .with_absolute()
        .with_squared_values()
        .with_discarded_tail_sum();
    let options = TruncationOptions::default().with_svd_policy(policy);
    let mut candidate = source.clone();
    candidate.truncate(&center, options).unwrap();
    let candidate =
        SubDomainTreeTN::new(candidate.into_data(), source.projector().clone()).unwrap();
    MergeExecution::Legacy
        .difference_norm(source.data(), candidate.data())
        .unwrap()
}

/// When the initial `allowance / sqrt(edges)` per-edge cutoff overshoots
/// `allowance` (here because the two-site Euler-tour sweep visits each edge
/// twice and drops two `0.8 * local` singular values across the two passes),
/// `truncate_toward_allowance` halves `local`, retries, and returns a
/// genuinely compressed candidate whose residual fits `allowance`.
#[test]
fn sqrt_edges_overshoot_triggers_halving_retry_and_compresses() {
    let allowance = 1.0;
    let edges = 2usize;
    let local0 = allowance / (edges as f64).sqrt();
    let source = two_edge_independent_tails(10.0, [0.8 * local0, 0.8 * local0, 0.4 * local0]);
    assert_eq!(source.max_bond_dim(), 4);

    // Prove directly that a single shot at `allowance / sqrt(edges)` overshoots.
    let overshoot = single_shot_residual(&source, 1, local0);
    assert!(
        overshoot > allowance,
        "expected initial sqrt(edges) attempt to overshoot allowance {allowance}, got {overshoot}"
    );
    assert!(
        (overshoot - 1.2 * allowance).abs() < 1e-10,
        "expected overshoot near 1.2 * allowance, got {overshoot}"
    );

    // Legacy route: attempt 0 overshoots, attempt 1 (local0 * 0.5) drops only
    // the 0.4 * local0 singular value on each edge and fits with residual 0.4.
    let (legacy_out, legacy_res, legacy_attempts) = MergeExecution::Legacy
        .truncate_toward_allowance_with_attempts(&source, &1, allowance)
        .unwrap();
    assert_eq!(legacy_attempts, 2);
    assert!(legacy_res <= allowance);
    assert!((legacy_res - 0.4 * allowance).abs() < 1e-10);
    assert_eq!(legacy_out.max_bond_dim(), 3);
    let legacy_checked = MergeExecution::Legacy
        .difference_norm(source.data(), legacy_out.data())
        .unwrap();
    assert!(legacy_checked <= allowance);
    assert!((legacy_checked - legacy_res).abs() < 1e-12);

    // Public crate helper matches the Legacy route.
    let (helper_out, helper_res) = truncate_toward_allowance(&source, &1, allowance).unwrap();
    assert_eq!(helper_out.max_bond_dim(), 3);
    assert!(helper_res <= allowance);
    assert!((helper_res - legacy_res).abs() < 1e-12);

    // Explicit Session route follows the exact same retry path.
    let mut backend = CpuBackend::with_threads(1).unwrap();
    let mut session = Session::new(backend.engine_mut());
    let mut exec = MergeExecution::Session(&mut session);
    let (session_out, session_res, session_attempts) = exec
        .truncate_toward_allowance_with_attempts(&source, &1, allowance)
        .unwrap();
    assert_eq!(session_attempts, 2);
    assert!(session_res <= allowance);
    assert!((session_res - 0.4 * allowance).abs() < 1e-10);
    assert_eq!(session_out.max_bond_dim(), 3);
}

fn assert_node_tensors_identical(
    expected: &SubDomainTreeTN<usize>,
    actual: &SubDomainTreeTN<usize>,
    nodes: &[usize],
) {
    for &node in nodes {
        let lhs = expected
            .data()
            .tensor(expected.data().node_index(&node).unwrap())
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        let rhs = actual
            .data()
            .tensor(actual.data().node_index(&node).unwrap())
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_eq!(rhs, lhs);
    }
}

/// When every halving attempt still exceeds `allowance`, the bounded loop
/// stops at `MAX_TRUNCATION_ATTEMPTS` and returns the unmodified `source` with
/// zero residual.
#[test]
fn exhausted_retries_fall_back_to_unmodified_source() {
    let source = high_norm_rotated_pair();
    let allowance = 1.0e-8;
    assert_eq!(source.max_bond_dim(), 2);

    // Even at the tightest retry cutoff, single-shot truncation exceeds allowance.
    let tightest_local = allowance / (1usize << (MAX_TRUNCATION_ATTEMPTS - 1)) as f64;
    let tightest_res = single_shot_residual(&source, 0, tightest_local);
    assert!(
        tightest_res > allowance,
        "expected tightest retry cutoff to still exceed {allowance:e}, got {tightest_res:e}"
    );

    let (legacy_out, legacy_res, legacy_attempts) = MergeExecution::Legacy
        .truncate_toward_allowance_with_attempts(&source, &0, allowance)
        .unwrap();
    assert_eq!(legacy_attempts, MAX_TRUNCATION_ATTEMPTS);
    assert_eq!(legacy_res, 0.0);
    assert_eq!(legacy_out.max_bond_dim(), source.max_bond_dim());
    assert_node_tensors_identical(&source, &legacy_out, &[0, 1]);

    let mut backend = CpuBackend::with_threads(1).unwrap();
    let mut session = Session::new(backend.engine_mut());
    let mut exec = MergeExecution::Session(&mut session);
    let (session_out, session_res, session_attempts) = exec
        .truncate_toward_allowance_with_attempts(&source, &0, allowance)
        .unwrap();
    assert_eq!(session_attempts, MAX_TRUNCATION_ATTEMPTS);
    assert_eq!(session_res, 0.0);
    assert_eq!(session_out.max_bond_dim(), source.max_bond_dim());
    assert_node_tensors_identical(&source, &session_out, &[0, 1]);
}

/// On a 9-edge chain, `allowance / sqrt(9) = allowance / 3` compresses a
/// `0.2 * allowance` tail singular value on the first attempt, whereas the old
/// `allowance / (2 * 9) = allowance / 18` threshold would retain it.
#[test]
fn sqrt_edges_compresses_on_first_attempt_where_two_edges_would_not() {
    let allowance = 1.0;
    let edges = 9usize;
    let source = nine_edge_chain_with_one_small_sv(10.0, 0.2);
    assert_eq!(source.max_bond_dim(), 2);

    // The legacy `allowance / (2 * edges)` local cutoff is 1/18 < 0.2, so it drops nothing.
    let old_local = allowance / (2.0 * edges as f64);
    let old_policy = SvdTruncationPolicy::new(old_local * old_local)
        .with_absolute()
        .with_squared_values()
        .with_discarded_tail_sum();
    let mut old_candidate = source.clone();
    old_candidate
        .truncate(&4, TruncationOptions::default().with_svd_policy(old_policy))
        .unwrap();
    assert_eq!(old_candidate.max_bond_dim(), 2);

    // The new `allowance / sqrt(edges)` cutoff (1/3 > 0.2) compresses on attempt 1.
    let (out, residual, attempts) = MergeExecution::Legacy
        .truncate_toward_allowance_with_attempts(&source, &4, allowance)
        .unwrap();
    assert_eq!(attempts, 1);
    assert_eq!(out.max_bond_dim(), 1);
    assert!(residual <= allowance);
    assert!((residual - 0.2).abs() < 1e-10);
}

/// Zero/non-positive/non-finite allowances, trivial rank-1 chains, single-node
/// networks, and underflowing cutoffs all return safely without panicking or
/// running redundant sweeps.
#[test]
fn boundary_inputs_and_cutoff_underflow_behave_safely() {
    let source = high_norm_rotated_pair();

    for allowance in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let (out, res, attempts) = MergeExecution::Legacy
            .truncate_toward_allowance_with_attempts(&source, &0, allowance)
            .unwrap();
        assert_eq!(attempts, 0);
        assert_eq!(res, 0.0);
        assert_eq!(out.max_bond_dim(), source.max_bond_dim());
    }

    // Tiny allowance whose squared cutoff underflows to 0.0 runs at most one
    // attempt instead of repeating identical 0.0-cutoff sweeps.
    let (underflow_out, underflow_res, underflow_attempts) = MergeExecution::Legacy
        .truncate_toward_allowance_with_attempts(&source, &0, 1.0e-200)
        .unwrap();
    assert_eq!(underflow_attempts, 1);
    assert_eq!(underflow_res, 0.0);
    assert_eq!(underflow_out.max_bond_dim(), source.max_bond_dim());

    // Single-node network (edges == 0) returns untouched with 0 attempts.
    let site = DynIndex::new_dyn(2);
    let single = SubDomainTreeTN::new(
        TreeTN::from_tensors(
            vec![IdxTensor::from_dense(vec![site.clone()], vec![3.0, 4.0]).unwrap()],
            vec![0usize],
        )
        .unwrap(),
        Projector::new(),
    )
    .unwrap();
    let (single_out, single_res, single_attempts) = MergeExecution::Legacy
        .truncate_toward_allowance_with_attempts(&single, &0, 1.0)
        .unwrap();
    assert_eq!(single_attempts, 0);
    assert_eq!(single_res, 0.0);
    assert_eq!(single_out.node_count(), 1);
}
