//! Site-free node support for `TreeTNCachedEvaluator` raw message and center
//! kernels, checked against the generic contraction path forced via
//! `T4A_TREETN_DISABLE_RAW_MESSAGES`.

use super::*;
use tensor4all_core::TagSet;

const RAW_GENERIC_ABS_TOL: f64 = 1.0e-12;

struct RawMessagesDisabledGuard {
    previous: Option<std::ffi::OsString>,
    _lock: std::sync::RwLockWriteGuard<'static, ()>,
}

impl Drop for RawMessagesDisabledGuard {
    fn drop(&mut self) {
        match self.previous.take() {
            Some(value) => std::env::set_var("T4A_TREETN_DISABLE_RAW_MESSAGES", value),
            None => std::env::remove_var("T4A_TREETN_DISABLE_RAW_MESSAGES"),
        }
        OWNS_RAW_MESSAGES_ENV_LOCK.set(false);
    }
}

fn with_raw_messages_disabled<R>(run: impl FnOnce() -> R) -> R {
    let lock = RAW_MESSAGES_ENV_LOCK
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    OWNS_RAW_MESSAGES_ENV_LOCK.set(true);
    let previous = std::env::var_os("T4A_TREETN_DISABLE_RAW_MESSAGES");
    std::env::set_var("T4A_TREETN_DISABLE_RAW_MESSAGES", "1");
    let _guard = RawMessagesDisabledGuard {
        previous,
        _lock: lock,
    };
    run()
}

/// Deterministic O(1) values with distinct real and imaginary components so
/// neither real nor complex fixtures are degenerate or poorly conditioned.
fn fixture_values<T: CachedEvaluatorTestScalar>(len: usize, seed: usize) -> Vec<T> {
    (0..len)
        .map(|k| {
            let phase = (k + 1) as f64 * (0.37 + 0.13 * seed as f64);
            let re = 0.75 * phase.sin() + 0.25 * ((k % 5) as f64 - 2.0) * 0.2;
            let im = 0.65 * (phase * 1.3 + 0.4).cos() - 0.15 * ((k % 7) as f64 - 3.0) * 0.2;
            T::from_parts(re, im)
        })
        .collect()
}

fn make_tensor<T: CachedEvaluatorTestScalar>(indices: Vec<DynIndex>, seed: usize) -> IdxTensor {
    let len = indices.iter().map(DynIndex::dim).product();
    IdxTensor::from_dense(indices, fixture_values::<T>(len, seed)).unwrap()
}

fn enumerate_points(indices: &[DynIndex], max_points: usize) -> Vec<usize> {
    if indices.is_empty() {
        return Vec::new();
    }
    let capacity: usize = indices.iter().map(DynIndex::dim).product();
    let count = max_points.min(capacity);
    star_points(indices, count)
}

fn assert_any_scalars_within(actual: &[AnyScalar], expected: &[AnyScalar], label: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: length mismatch ({} vs {})",
        actual.len(),
        expected.len()
    );
    for (idx, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        let dr = (a.real() - e.real()).abs();
        let di = (a.imag() - e.imag()).abs();
        assert!(
            dr <= RAW_GENERIC_ABS_TOL && di <= RAW_GENERIC_ABS_TOL,
            "{label}: point {idx} differs (actual={a:?}, expected={e:?}, dr={dr:.3e}, di={di:.3e})"
        );
    }
}

fn assert_cached_matches_any(actual: &[CachedScalar], expected: &[AnyScalar], label: &str) {
    let lifted: Vec<AnyScalar> = actual.iter().copied().map(CachedScalar::into_any).collect();
    assert_any_scalars_within(&lifted, expected, label);
}

fn scalar_bits(value: &AnyScalar) -> (u64, u64) {
    (value.real().to_bits(), value.imag().to_bits())
}

// ============================================================================
// Fixture builders (generic over scalar type T)
// ============================================================================

/// Fixture (i): `a(site) - b(site) - e(site-free leaf)` with non-canonical
/// axis order on `b` and unequal bond/site dimensions.
fn site_free_leaf_fixture<T: CachedEvaluatorTestScalar>(
) -> (TreeTN<IdxTensor, &'static str>, Vec<DynIndex>) {
    let sa = DynIndex::new_dyn(2);
    let sb = DynIndex::new_dyn(3);
    let b_ab = DynIndex::new_dyn(2);
    let b_be = DynIndex::new_dyn(3);

    let ta = make_tensor::<T>(vec![sa.clone(), b_ab.clone()], 1);
    let tb = make_tensor::<T>(vec![b_be.clone(), sb.clone(), b_ab], 2);
    let te = make_tensor::<T>(vec![b_be], 3);
    let tree = TreeTN::from_tensors(vec![ta, tb, te], vec!["a", "b", "e"]).unwrap();
    (tree, vec![sa, sb])
}

/// Fixture (ii): two-node site-free chain `left - right` (scalar network).
fn two_node_site_free_chain_fixture<T: CachedEvaluatorTestScalar>(
) -> (TreeTN<IdxTensor, &'static str>, Vec<DynIndex>) {
    let bond = DynIndex::new_dyn(3);
    let left = make_tensor::<T>(vec![bond.clone()], 4);
    let right = make_tensor::<T>(vec![bond], 5);
    let tree = TreeTN::from_tensors(vec![left, right], vec!["left", "right"]).unwrap();
    (tree, Vec::new())
}

/// Three-node chain with a site-free interior node: `a(site) - m(site-free) - b(site)`.
fn site_free_interior_chain_fixture<T: CachedEvaluatorTestScalar>(
    bond_am: usize,
    bond_mb: usize,
    site_dim: usize,
) -> (TreeTN<IdxTensor, &'static str>, Vec<DynIndex>) {
    let sa = DynIndex::new_dyn(site_dim);
    let sb = DynIndex::new_dyn(site_dim);
    let b_am = DynIndex::new_dyn(bond_am);
    let b_mb = DynIndex::new_dyn(bond_mb);

    let ta = make_tensor::<T>(vec![sa.clone(), b_am.clone()], 6);
    // Reverse bond order on `m` to exercise non-canonical strides.
    let tm = make_tensor::<T>(vec![b_mb.clone(), b_am], 7);
    let tb = make_tensor::<T>(vec![b_mb, sb.clone()], 8);
    let tree = TreeTN::from_tensors(vec![ta, tm, tb], vec!["a", "m", "b"]).unwrap();
    (tree, vec![sa, sb])
}

/// Fixture (iii): degree-3 site-free hub `m` with three site-carrying leaves
/// `a`, `b`, `c` and unequal bond/site dimensions.
fn site_free_degree_three_hub_fixture<T: CachedEvaluatorTestScalar>(
    bonds: [usize; 3],
) -> (TreeTN<IdxTensor, &'static str>, Vec<DynIndex>) {
    let sa = DynIndex::new_dyn(2);
    let sb = DynIndex::new_dyn(3);
    let sc = DynIndex::new_dyn(2);
    let b0 = DynIndex::new_dyn(bonds[0]);
    let b1 = DynIndex::new_dyn(bonds[1]);
    let b2 = DynIndex::new_dyn(bonds[2]);

    // Permuted bond order on the hub so strides are non-canonical.
    let tm = make_tensor::<T>(vec![b2.clone(), b0.clone(), b1.clone()], 9);
    let ta = make_tensor::<T>(vec![b0, sa.clone()], 10);
    let tb = make_tensor::<T>(vec![sb.clone(), b1], 11);
    let tc = make_tensor::<T>(vec![b2, sc.clone()], 12);
    let tree = TreeTN::from_tensors(vec![tm, ta, tb, tc], vec!["m", "a", "b", "c"]).unwrap();
    (tree, vec![sa, sb, sc])
}

/// Degree-4 site-free hub `m` with four site-carrying leaves (exercises the
/// arbitrary-degree `try_compute_multi_branch_message_raw` kernel on a
/// site-free node).
fn site_free_degree_four_hub_fixture<T: CachedEvaluatorTestScalar>(
    bonds: [usize; 4],
) -> (TreeTN<IdxTensor, &'static str>, Vec<DynIndex>) {
    let sites: Vec<DynIndex> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let bond_indices: Vec<DynIndex> = bonds.iter().map(|&d| DynIndex::new_dyn(d)).collect();

    let tm = make_tensor::<T>(
        vec![
            bond_indices[2].clone(),
            bond_indices[0].clone(),
            bond_indices[3].clone(),
            bond_indices[1].clone(),
        ],
        13,
    );
    let mut tensors = vec![tm];
    for (k, (bond, site)) in bond_indices
        .into_iter()
        .zip(sites.iter().cloned())
        .enumerate()
    {
        tensors.push(make_tensor::<T>(vec![bond, site], 14 + k));
    }
    let tree = TreeTN::from_tensors(tensors, vec!["m", "a", "b", "c", "d"]).unwrap();
    (tree, sites)
}

/// Fixture (iv): site-free root `root` with two site-carrying children `c0`, `c1`.
fn site_free_root_with_children_fixture<T: CachedEvaluatorTestScalar>(
) -> (TreeTN<IdxTensor, &'static str>, Vec<DynIndex>) {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(3);
    let b0 = DynIndex::new_dyn(3);
    let b1 = DynIndex::new_dyn(2);

    let troot = make_tensor::<T>(vec![b0.clone(), b1.clone()], 20);
    let tc0 = make_tensor::<T>(vec![s0.clone(), b0], 21);
    let tc1 = make_tensor::<T>(vec![b1, s1.clone()], 22);
    let tree = TreeTN::from_tensors(vec![troot, tc0, tc1], vec!["root", "c0", "c1"]).unwrap();
    (tree, vec![s0, s1])
}

/// Fixture (v): mixed tree combining site-free leaves (`e`, `f`, `g2`),
/// a site-free chain (`g1`), a degree-3 site-free hub (`m`), and one-site nodes (`a`, `b`):
/// `g2 - g1 - a - m - b - f` with `m - e`.
fn mixed_site_free_tree_fixture<T: CachedEvaluatorTestScalar>(
) -> (TreeTN<IdxTensor, &'static str>, Vec<DynIndex>) {
    let sa = DynIndex::new_dyn(2);
    let sb = DynIndex::new_dyn(3);
    let b_am = DynIndex::new_dyn(2);
    let b_mb = DynIndex::new_dyn(3);
    let b_me = DynIndex::new_dyn(2);
    let b_bf = DynIndex::new_dyn(2);
    let b_ag1 = DynIndex::new_dyn(2);
    let b_g1g2 = DynIndex::new_dyn(3);

    let ta = make_tensor::<T>(vec![sa.clone(), b_am.clone(), b_ag1.clone()], 30);
    let tm = make_tensor::<T>(vec![b_me.clone(), b_am, b_mb.clone()], 31);
    let tb = make_tensor::<T>(vec![b_mb, sb.clone(), b_bf.clone()], 32);
    let te = make_tensor::<T>(vec![b_me], 33);
    let tf = make_tensor::<T>(vec![b_bf], 34);
    let tg1 = make_tensor::<T>(vec![b_ag1, b_g1g2.clone()], 35);
    let tg2 = make_tensor::<T>(vec![b_g1g2], 36);
    let tree = TreeTN::from_tensors(
        vec![ta, tm, tb, te, tf, tg1, tg2],
        vec!["a", "m", "b", "e", "f", "g1", "g2"],
    )
    .unwrap();
    (tree, vec![sa, sb])
}

/// Driver `quantics_tree` topology: site-free degree-3 junction `r` connected
/// to `x0 - x1 - x2`, `y0 - y1 - y2`, and `z`, each carrying one binary site.
fn quantics_tree_fixture<T: CachedEvaluatorTestScalar>(
) -> (TreeTN<IdxTensor, &'static str>, Vec<DynIndex>) {
    let sx0 = DynIndex::new_dyn(2);
    let sx1 = DynIndex::new_dyn(2);
    let sx2 = DynIndex::new_dyn(2);
    let sy0 = DynIndex::new_dyn(2);
    let sy1 = DynIndex::new_dyn(2);
    let sy2 = DynIndex::new_dyn(2);
    let sz = DynIndex::new_dyn(2);

    let b_rx0 = DynIndex::new_dyn(2);
    let b_x01 = DynIndex::new_dyn(3);
    let b_x12 = DynIndex::new_dyn(2);
    let b_ry0 = DynIndex::new_dyn(3);
    let b_y01 = DynIndex::new_dyn(2);
    let b_y12 = DynIndex::new_dyn(2);
    let b_rz = DynIndex::new_dyn(2);

    // Non-canonical axis order on the site-free junction `r`.
    let tr = make_tensor::<T>(vec![b_rz.clone(), b_rx0.clone(), b_ry0.clone()], 40);
    let tx0 = make_tensor::<T>(vec![b_rx0, sx0.clone(), b_x01.clone()], 41);
    let tx1 = make_tensor::<T>(vec![b_x01, sx1.clone(), b_x12.clone()], 42);
    let tx2 = make_tensor::<T>(vec![b_x12, sx2.clone()], 43);
    let ty0 = make_tensor::<T>(vec![b_ry0, sy0.clone(), b_y01.clone()], 44);
    let ty1 = make_tensor::<T>(vec![b_y01, sy1.clone(), b_y12.clone()], 45);
    let ty2 = make_tensor::<T>(vec![b_y12, sy2.clone()], 46);
    let tz = make_tensor::<T>(vec![b_rz, sz.clone()], 47);

    let tree = TreeTN::from_tensors(
        vec![tr, tx0, tx1, tx2, ty0, ty1, ty2, tz],
        vec!["r", "x0", "x1", "x2", "y0", "y1", "y2", "z"],
    )
    .unwrap();
    (tree, vec![sx0, sx1, sx2, sy0, sy1, sy2, sz])
}

// ============================================================================
// Core raw-vs-generic & no-fallback verification harness
// ============================================================================

/// Walks `plan.postorder` and asserts that EVERY non-center node's raw message
/// kernel returns `Some(...)` (no silent fallback to `compute_stacked_message`)
/// and agrees with the generic `compute_stacked_message` oracle within
/// `RAW_GENERIC_ABS_TOL`. Also verifies the raw center kernel directly.
fn assert_every_node_raw_kernel_taken<T, V>(
    tree: &TreeTN<IdxTensor, V>,
    indices: &[DynIndex],
    center: &V,
    points: ColMajorArrayRef<'_, usize>,
    label: &str,
) where
    T: CachedEvaluatorTestScalar,
    V: Clone + Eq + Hash + Ord + Debug + Send + Sync,
{
    let mut evaluator = TreeTNCachedEvaluator::new(
        tree,
        indices,
        CachedEvaluatorOptions {
            center: Some(center.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        evaluator.can_use_raw_messages(center).unwrap(),
        "{label}: can_use_raw_messages must accept center {center:?}"
    );

    let plan = RootedMessagePlan::new(tree, center).unwrap();
    let assignment_batches = evaluator
        .build_message_assignment_batches(&plan, points)
        .unwrap();

    let mut generic_messages = HashMap::<V, StackedMessage>::default();
    let mut raw_messages = HashMap::<V, StackedMessage>::default();
    let mut route = CachedEvaluationRoute::global();

    for node in &plan.postorder {
        let batch = assignment_batches.get(node).unwrap();
        let node_points = batch.first_points.as_slice();
        let children = plan.children.get(node).map(Vec::as_slice).unwrap_or(&[]);

        // Generic oracle using generic child messages.
        let expected_msg = evaluator
            .compute_stacked_message(
                node,
                points,
                node_points,
                &plan,
                &assignment_batches,
                &generic_messages,
                &mut route,
            )
            .unwrap();
        let expected_vals = tensor_values_any(expected_msg.tensor.as_ref().unwrap()).unwrap();

        // Raw kernel using raw child messages (so every layer is checked end-to-end).
        let raw_cached: Vec<CachedScalar> = if T::IS_COMPLEX {
            let values: Vec<Complex64> = match children.len() {
                0 => evaluator
                    .try_compute_leaf_message_complex_raw(node, points, node_points, &mut route)
                    .unwrap()
                    .unwrap_or_else(|| {
                        panic!("{label}: complex leaf raw kernel returned None for node {node:?}")
                    }),
                1 => evaluator
                    .try_compute_chain_message_complex_raw(
                        node,
                        points,
                        node_points,
                        &plan,
                        &assignment_batches,
                        &raw_messages,
                        &mut route,
                    )
                    .unwrap()
                    .unwrap_or_else(|| {
                        panic!("{label}: complex chain raw kernel returned None for node {node:?}")
                    }),
                2 => evaluator
                    .try_compute_branch_message_complex_raw(
                        node,
                        points,
                        node_points,
                        &plan,
                        &assignment_batches,
                        &raw_messages,
                        &mut route,
                    )
                    .unwrap()
                    .unwrap_or_else(|| {
                        panic!("{label}: complex branch raw kernel returned None for node {node:?}")
                    }),
                _ => evaluator
                    .try_compute_multi_branch_message_raw::<Complex64>(
                        node,
                        points,
                        node_points,
                        &plan,
                        &assignment_batches,
                        &raw_messages,
                        ScalarKind::C64,
                        |value| match value {
                            CachedScalar::C64(v) => Some(*v),
                            _ => None,
                        },
                        &mut route,
                    )
                    .unwrap()
                    .unwrap_or_else(|| {
                        panic!(
                            "{label}: complex multi-branch raw kernel returned None for node {node:?}"
                        )
                    }),
            };
            values.into_iter().map(CachedScalar::C64).collect()
        } else {
            let values: Vec<f64> = match children.len() {
                0 => evaluator
                    .try_compute_leaf_message_raw(node, points, node_points, &mut route)
                    .unwrap()
                    .unwrap_or_else(|| {
                        panic!("{label}: real leaf raw kernel returned None for node {node:?}")
                    }),
                1 => evaluator
                    .try_compute_chain_message_raw(
                        node,
                        points,
                        node_points,
                        &plan,
                        &assignment_batches,
                        &raw_messages,
                        &mut route,
                    )
                    .unwrap()
                    .unwrap_or_else(|| {
                        panic!("{label}: real chain raw kernel returned None for node {node:?}")
                    }),
                2 => evaluator
                    .try_compute_branch_message_raw(
                        node,
                        points,
                        node_points,
                        &plan,
                        &assignment_batches,
                        &raw_messages,
                        &mut route,
                    )
                    .unwrap()
                    .unwrap_or_else(|| {
                        panic!("{label}: real branch raw kernel returned None for node {node:?}")
                    }),
                _ => evaluator
                    .try_compute_multi_branch_message_raw::<f64>(
                        node,
                        points,
                        node_points,
                        &plan,
                        &assignment_batches,
                        &raw_messages,
                        ScalarKind::F64,
                        |value| match value {
                            CachedScalar::F64(v) => Some(*v),
                            _ => None,
                        },
                        &mut route,
                    )
                    .unwrap()
                    .unwrap_or_else(|| {
                        panic!(
                            "{label}: real multi-branch raw kernel returned None for node {node:?}"
                        )
                    }),
            };
            values.into_iter().map(CachedScalar::F64).collect()
        };

        assert_cached_matches_any(
            &raw_cached,
            &expected_vals,
            &format!("{label}: node {node:?} (children={})", children.len()),
        );

        let assignment_index = expected_msg.assignment_index.clone();
        generic_messages.insert(node.clone(), expected_msg);
        raw_messages.insert(
            node.clone(),
            StackedMessage {
                assignment_index,
                tensor: None,
                raw_values: Some(raw_cached),
            },
        );
    }

    // Verify raw center kernel directly on the raw environments.
    let neighbors = plan.children.get(center).cloned().unwrap_or_default();
    let mut component_batches = Vec::with_capacity(neighbors.len());
    let mut env_cache = HashMap::default();
    for neighbor in &neighbors {
        let batch = assignment_batches.get(neighbor).unwrap();
        component_batches.push(ComponentBatch {
            neighbor: neighbor.clone(),
            point_to_assignment: batch.point_to_assignment.clone(),
        });
        env_cache.insert(neighbor.clone(), raw_messages.remove(neighbor).unwrap());
    }
    if neighbors.len() == 1 {
        let raw_center = evaluator
            .try_contract_leaf_center_raw(center, points, &component_batches, &env_cache)
            .unwrap()
            .unwrap_or_else(|| {
                panic!("{label}: try_contract_leaf_center_raw returned None for center {center:?}")
            });
        assert_eq!(raw_center.len(), points.shape()[1]);
    } else {
        reset_raw_center_core_visits_for_test();
        let raw_center = evaluator
            .try_contract_internal_center_raw(
                center,
                points,
                &component_batches,
                &env_cache,
                Parallelism::Serial,
            )
            .unwrap()
            .unwrap_or_else(|| {
                panic!(
                    "{label}: try_contract_internal_center_raw returned None for center {center:?}"
                )
            });
        assert_eq!(raw_center.len(), points.shape()[1]);
        assert!(
            raw_center_core_visits_for_test() > 0,
            "{label}: raw internal center {center:?} did not visit core"
        );
    }
}

/// Evaluates `tree` at `points` for each center in `centers`, proving:
/// 1. `raw_messages == true` and every node's raw kernel returns `Some(...)`
///    (never silently falling back to `compute_stacked_message`);
/// 2. every environment returned by `build_environment_cache` stays raw
///    (`raw_values.is_some()` and `tensor.is_none()`);
/// 3. full evaluation (both unhinted and hinted cold/warm) matches the generic
///    path forced via `T4A_TREETN_DISABLE_RAW_MESSAGES` in the same test within
///    `RAW_GENERIC_ABS_TOL` (`1e-12`).
fn assert_fixture_raw_matches_generic<T, V>(
    tree: &TreeTN<IdxTensor, V>,
    indices: &[DynIndex],
    centers: &[V],
    points: ColMajorArrayRef<'_, usize>,
    label: &str,
) where
    T: CachedEvaluatorTestScalar,
    V: Clone + Eq + Hash + Ord + Debug + Send + Sync,
{
    for center in centers {
        let center_label = format!("{label} [dtype={}, center={center:?}]", T::DEBUG_DTYPE);

        // 1. Per-node and center raw kernel assertions (no silent fallback).
        assert_every_node_raw_kernel_taken::<T, V>(tree, indices, center, points, &center_label);

        // 2. Full evaluator raw run + environment cache check.
        let mut raw_eval = TreeTNCachedEvaluator::new(
            tree,
            indices,
            CachedEvaluatorOptions {
                center: Some(center.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        let raw_values = raw_eval.evaluate_batched(points).unwrap();
        assert!(
            raw_eval.raw_messages,
            "{center_label}: evaluator must take raw_messages route"
        );

        let (_, raw_envs) = raw_eval
            .build_environment_cache(center, points, &mut CachedEvaluationRoute::global())
            .unwrap();
        assert!(
            !raw_envs.is_empty(),
            "{center_label}: expected at least one neighbor environment"
        );
        for (neighbor, env) in &raw_envs {
            assert!(
                env.raw_values.is_some() && env.tensor.is_none(),
                "{center_label}: environment for neighbor {neighbor:?} fell back to tensor"
            );
        }

        // Hinted evaluation (cold edge-cut, then warm cached edge-cut).
        let mut hinted_eval =
            TreeTNCachedEvaluator::new(tree, indices, CachedEvaluatorOptions::<V>::default())
                .unwrap();
        let hinted_cold = hinted_eval
            .evaluate_batched_with_hint(points, EvaluationHint::around(center.clone()))
            .unwrap();
        assert!(
            hinted_eval.raw_messages,
            "{center_label}: hinted evaluator must take raw_messages route"
        );
        let hinted_warm = hinted_eval
            .evaluate_batched_with_hint(points, EvaluationHint::around(center.clone()))
            .unwrap();

        // 3. Generic run forced via T4A_TREETN_DISABLE_RAW_MESSAGES in the same test.
        let generic_values = with_raw_messages_disabled(|| {
            let mut generic_eval = TreeTNCachedEvaluator::new(
                tree,
                indices,
                CachedEvaluatorOptions {
                    center: Some(center.clone()),
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(
                !generic_eval.can_use_raw_messages(center).unwrap(),
                "{center_label}: T4A_TREETN_DISABLE_RAW_MESSAGES must force generic path"
            );
            let values = generic_eval.evaluate_batched(points).unwrap();
            assert!(
                !generic_eval.raw_messages,
                "{center_label}: generic evaluator must have raw_messages == false"
            );
            let (_, generic_envs) = generic_eval
                .build_environment_cache(center, points, &mut CachedEvaluationRoute::global())
                .unwrap();
            for (neighbor, env) in &generic_envs {
                assert!(
                    env.tensor.is_some() && env.raw_values.is_none(),
                    "{center_label}: generic environment for {neighbor:?} must materialize tensor"
                );
            }
            values
        });

        assert_any_scalars_within(&raw_values, &generic_values, &center_label);
        assert_any_scalars_within(
            &hinted_cold,
            &generic_values,
            &format!("{center_label} (hinted cold)"),
        );
        assert_any_scalars_within(
            &hinted_warm,
            &generic_values,
            &format!("{center_label} (hinted warm)"),
        );
    }
}

// ============================================================================
// Required fixture shapes (i)-(v), quantics_tree, multi-branch, and BLAS routes
// ============================================================================

fn run_five_fixtures_and_quantics_tree<T: CachedEvaluatorTestScalar>() {
    // (i) Site-free leaf: a(site) - b(site) - e(site-free)
    {
        let (tree, indices) = site_free_leaf_fixture::<T>();
        let values = enumerate_points(&indices, 6);
        let shape = [indices.len(), values.len() / indices.len()];
        let points = ColMajorArrayRef::new(&values, &shape).unwrap();
        assert_fixture_raw_matches_generic::<T, _>(
            &tree,
            &indices,
            &["a", "b", "e"],
            points,
            "fixture (i) site-free leaf",
        );
    }

    // (ii) Two-node site-free chain: left(site-free) - right(site-free)
    {
        let (tree, indices) = two_node_site_free_chain_fixture::<T>();
        let values: [usize; 0] = [];
        let shape = [0usize, 4usize];
        let points = ColMajorArrayRef::new(&values, &shape).unwrap();
        assert_fixture_raw_matches_generic::<T, _>(
            &tree,
            &indices,
            &["left", "right"],
            points,
            "fixture (ii) two-node site-free chain",
        );
    }

    // Site-free interior chain node: a(site) - m(site-free) - b(site)
    {
        let (tree, indices) = site_free_interior_chain_fixture::<T>(2, 3, 2);
        let values = enumerate_points(&indices, 4);
        let shape = [indices.len(), values.len() / indices.len()];
        let points = ColMajorArrayRef::new(&values, &shape).unwrap();
        assert_fixture_raw_matches_generic::<T, _>(
            &tree,
            &indices,
            &["a", "m", "b"],
            points,
            "site-free interior chain",
        );
    }

    // (iii) Degree-3 site-free hub: m(site-free) with leaves a, b, c
    {
        let (tree, indices) = site_free_degree_three_hub_fixture::<T>([2, 3, 4]);
        let values = enumerate_points(&indices, 12);
        let shape = [indices.len(), values.len() / indices.len()];
        let points = ColMajorArrayRef::new(&values, &shape).unwrap();
        assert_fixture_raw_matches_generic::<T, _>(
            &tree,
            &indices,
            &["m", "a", "b", "c"],
            points,
            "fixture (iii) degree-3 site-free hub",
        );
    }

    // (iv) Site-free root with site-carrying children: root(sf) - c0, c1
    {
        let (tree, indices) = site_free_root_with_children_fixture::<T>();
        let values = enumerate_points(&indices, 6);
        let shape = [indices.len(), values.len() / indices.len()];
        let points = ColMajorArrayRef::new(&values, &shape).unwrap();
        assert_fixture_raw_matches_generic::<T, _>(
            &tree,
            &indices,
            &["root", "c0", "c1"],
            points,
            "fixture (iv) site-free root with site-carrying children",
        );
    }

    // (v) Mixed tree with site-free leaf, chain, hub, and one-site nodes
    {
        let (tree, indices) = mixed_site_free_tree_fixture::<T>();
        let values = enumerate_points(&indices, 6);
        let shape = [indices.len(), values.len() / indices.len()];
        let points = ColMajorArrayRef::new(&values, &shape).unwrap();
        assert_fixture_raw_matches_generic::<T, _>(
            &tree,
            &indices,
            &["a", "m", "b", "e", "f", "g1", "g2"],
            points,
            "fixture (v) mixed site-free tree",
        );
    }

    // Driver quantics_tree shape (site-free degree-3 junction `r`)
    {
        let (tree, indices) = quantics_tree_fixture::<T>();
        let values = enumerate_points(&indices, 24);
        let shape = [indices.len(), values.len() / indices.len()];
        let points = ColMajorArrayRef::new(&values, &shape).unwrap();
        assert_fixture_raw_matches_generic::<T, _>(
            &tree,
            &indices,
            &["r", "x0", "x2", "y2", "z"],
            points,
            "driver quantics_tree shape",
        );
    }
}

#[test]
fn site_free_fixtures_and_quantics_tree_raw_matches_generic_f64() {
    run_five_fixtures_and_quantics_tree::<f64>();
}

#[test]
fn site_free_fixtures_and_quantics_tree_raw_matches_generic_c64() {
    run_five_fixtures_and_quantics_tree::<Complex64>();
}

fn run_site_free_degree_four_hub<T: CachedEvaluatorTestScalar>() {
    // Bonds [4, 5, 4, 6] with 16 points: scalar_work = 4*5*4*6*16 = 7680 >= 4096
    // exercises the grouped multi-branch route; 1 point exercises the flat route.
    let (tree, indices) = site_free_degree_four_hub_fixture::<T>([4, 5, 4, 6]);
    for point_count in [1usize, 16] {
        let values = enumerate_points(&indices, point_count);
        let shape = [indices.len(), point_count];
        let points = ColMajorArrayRef::new(&values, &shape).unwrap();
        assert_fixture_raw_matches_generic::<T, _>(
            &tree,
            &indices,
            &["m", "a"],
            points,
            &format!("degree-4 site-free hub ({point_count} points)"),
        );
    }
}

#[test]
fn site_free_degree_four_hub_raw_matches_generic_f64() {
    run_site_free_degree_four_hub::<f64>();
}

#[test]
fn site_free_degree_four_hub_raw_matches_generic_c64() {
    run_site_free_degree_four_hub::<Complex64>();
}

fn run_site_free_grouped_blas_routes<T: CachedEvaluatorTestScalar>() {
    // Chain grouped BLAS gate: point_count >= 8 and parent_dim * child_dim * point_count >= 4096.
    // With bond_am = 24, bond_mb = 24, site_dim = 10, 10 distinct child assignments -> 24*24*10 = 5760 >= 4096.
    {
        let (tree, indices) = site_free_interior_chain_fixture::<T>(24, 24, 10);
        let values = enumerate_points(&indices, 10);
        let shape = [indices.len(), 10];
        let points = ColMajorArrayRef::new(&values, &shape).unwrap();
        assert_fixture_raw_matches_generic::<T, _>(
            &tree,
            &indices,
            &["a", "b"],
            points,
            "site-free chain grouped BLAS route",
        );
    }

    // Branch grouped BLAS gate: parent_dim * child_dim_1 * child_dim_2 * point_count >= 4096.
    // With bonds [10, 10, 10] and 6 points -> 10*10*10*6 = 6000 >= 4096.
    {
        let (tree, indices) = site_free_degree_three_hub_fixture::<T>([10, 10, 10]);
        let values = enumerate_points(&indices, 6);
        let shape = [indices.len(), 6];
        let points = ColMajorArrayRef::new(&values, &shape).unwrap();
        assert_fixture_raw_matches_generic::<T, _>(
            &tree,
            &indices,
            &["a", "m"],
            points,
            "site-free branch grouped BLAS route",
        );
    }
}

#[test]
fn site_free_grouped_blas_chain_and_branch_match_generic_f64() {
    run_site_free_grouped_blas_routes::<f64>();
}

#[test]
fn site_free_grouped_blas_chain_and_branch_match_generic_c64() {
    run_site_free_grouped_blas_routes::<Complex64>();
}

/// A site-free leaf message is point-independent, yet when multiple points are
/// requested it must emit one column per requested point in the same stacked
/// column-major layout and order as a site-carrying leaf.
#[test]
fn site_free_leaf_emits_one_column_per_requested_point_f64_and_c64() {
    fn check<T: CachedEvaluatorTestScalar>() {
        let (tree, indices) = site_free_leaf_fixture::<T>();
        let evaluator = TreeTNCachedEvaluator::new(
            &tree,
            &indices,
            CachedEvaluatorOptions {
                center: Some("a"),
                ..Default::default()
            },
        )
        .unwrap();
        let values = enumerate_points(&indices, 4);
        let shape = [indices.len(), 4];
        let points = ColMajorArrayRef::new(&values, &shape).unwrap();
        let plan = RootedMessagePlan::new(&tree, &"a").unwrap();
        let assignment_batches = evaluator
            .build_message_assignment_batches(&plan, points)
            .unwrap();
        let requested_points = [0usize, 1, 2];
        let mut route = CachedEvaluationRoute::global();

        let expected_msg = evaluator
            .compute_stacked_message(
                &"e",
                points,
                &requested_points,
                &plan,
                &assignment_batches,
                &HashMap::default(),
                &mut route,
            )
            .unwrap();
        let expected = tensor_values_any(expected_msg.tensor.as_ref().unwrap()).unwrap();

        let actual: Vec<CachedScalar> = if T::IS_COMPLEX {
            evaluator
                .try_compute_leaf_message_complex_raw(&"e", points, &requested_points, &mut route)
                .unwrap()
                .expect("site-free complex leaf must be accepted")
                .into_iter()
                .map(CachedScalar::C64)
                .collect()
        } else {
            evaluator
                .try_compute_leaf_message_raw(&"e", points, &requested_points, &mut route)
                .unwrap()
                .expect("site-free real leaf must be accepted")
                .into_iter()
                .map(CachedScalar::F64)
                .collect()
        };

        assert_eq!(actual.len(), 3 * 3);
        assert_cached_matches_any(&actual, &expected, "multi-point site-free leaf");
    }

    check::<f64>();
    check::<Complex64>();
}

/// Index-identity regression: a site index on `b` sharing its ID with the bond
/// `k` to site-free leaf `e`, differing only by prime level or tags, must still
/// select the right bond and physical axes on the raw path.
#[test]
fn site_free_leaf_same_id_primed_and_tagged_site_matches_generic() {
    let make_primed = |k: &DynIndex| k.prime();
    let make_tagged = |k: &DynIndex| {
        DynIndex::new_with_tags(*k.id(), k.dim(), TagSet::from_tags(&["Site"]).unwrap())
    };

    for site_of in [make_primed as fn(&DynIndex) -> DynIndex, make_tagged] {
        let k = DynIndex::new_dyn(2);
        let site_k = site_of(&k);
        assert_eq!(site_k.id(), k.id());
        assert_ne!(site_k, k);
        let site_a = DynIndex::new_dyn(2);
        let bond_ab = DynIndex::new_dyn(2);

        let ta = make_tensor::<f64>(vec![site_a.clone(), bond_ab.clone()], 60);
        let tb = make_tensor::<f64>(vec![bond_ab, site_k.clone(), k.clone()], 61);
        let te = make_tensor::<f64>(vec![k], 62);
        let tree = TreeTN::from_tensors(vec![ta, tb, te], vec!["a", "b", "e"]).unwrap();
        let indices = vec![site_a, site_k];
        let values = enumerate_points(&indices, 4);
        let shape = [indices.len(), 4];
        let points = ColMajorArrayRef::new(&values, &shape).unwrap();

        assert_fixture_raw_matches_generic::<f64, _>(
            &tree,
            &indices,
            &["a", "b", "e"],
            points,
            "same-ID primed/tagged site with site-free leaf",
        );
    }
}

// ============================================================================
// Rejection parity: multi-site, f32/c32, mixed kinds, isolated site-free centre
// ============================================================================

#[test]
fn site_free_rejections_stay_on_generic_path() {
    // 1. Multi-site node alongside a site-free node (extended_quantics_tree style).
    {
        let sa = DynIndex::new_dyn(2);
        let sb0 = DynIndex::new_dyn(2);
        let sb1 = DynIndex::new_dyn(3);
        let b_ra = DynIndex::new_dyn(2);
        let b_rb = DynIndex::new_dyn(2);
        let tr = make_tensor::<f64>(vec![b_ra.clone(), b_rb.clone()], 70);
        let ta = make_tensor::<f64>(vec![b_ra, sa.clone()], 71);
        let tb = make_tensor::<f64>(vec![b_rb, sb0.clone(), sb1.clone()], 72);
        let tree = TreeTN::from_tensors(vec![tr, ta, tb], vec!["r", "a", "b"]).unwrap();
        let indices = vec![sa, sb0, sb1];
        let values = enumerate_points(&indices, 6);
        let shape = [indices.len(), 6];
        let points = ColMajorArrayRef::new(&values, &shape).unwrap();

        let mut evaluator = TreeTNCachedEvaluator::new(
            &tree,
            &indices,
            CachedEvaluatorOptions {
                center: Some("r"),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!evaluator.can_use_raw_messages(&"r").unwrap());
        let actual = evaluator.evaluate_batched(points).unwrap();
        assert!(!evaluator.raw_messages);
        let expected = tree.evaluate(&indices, points).unwrap();
        assert_any_scalars_within(&actual, &expected, "multi-site rejection");
    }

    // 2. f32 and c32 trees with site-free nodes stay on generic path.
    fn assert_low_precision_rejected<T: CachedEvaluatorTestScalar>() {
        let (tree, indices) = site_free_degree_three_hub_fixture::<T>([2, 2, 2]);
        let values = enumerate_points(&indices, 4);
        let shape = [indices.len(), 4];
        let points = ColMajorArrayRef::new(&values, &shape).unwrap();
        let mut evaluator = TreeTNCachedEvaluator::new(
            &tree,
            &indices,
            CachedEvaluatorOptions {
                center: Some("m"),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            !evaluator.can_use_raw_messages(&"m").unwrap(),
            "{} must stay off raw route",
            T::DEBUG_DTYPE
        );
        let actual = evaluator.evaluate_batched(points).unwrap();
        assert!(!evaluator.raw_messages);
        let expected = tree.evaluate(&indices, points).unwrap();
        assert_typed_results::<T>(&actual, &expected);
    }
    assert_low_precision_rejected::<f32>();
    assert_low_precision_rejected::<Complex32>();

    // 3. Mixed scalar kinds (f64 site-free leaf + Complex64 site-carrying node).
    {
        let sa = DynIndex::new_dyn(2);
        let bond = DynIndex::new_dyn(2);
        let ta = make_tensor::<Complex64>(vec![sa.clone(), bond.clone()], 73);
        let te = make_tensor::<f64>(vec![bond], 74);
        let tree = TreeTN::from_tensors(vec![ta, te], vec!["a", "e"]).unwrap();
        let indices = vec![sa];
        let values = [0usize, 1];
        let shape = [1usize, 2usize];
        let points = ColMajorArrayRef::new(&values, &shape).unwrap();
        let mut evaluator = TreeTNCachedEvaluator::new(
            &tree,
            &indices,
            CachedEvaluatorOptions {
                center: Some("a"),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!evaluator.can_use_raw_messages(&"a").unwrap());
        let actual = evaluator.evaluate_batched(points).unwrap();
        assert!(!evaluator.raw_messages);
        let expected = tree.evaluate(&indices, points).unwrap();
        assert_any_scalars_within(&actual, &expected, "mixed scalar kinds rejection");
    }

    // 4. Isolated site-free centre without neighbours stays off the raw route.
    fn assert_isolated_site_free_rejected<T: CachedEvaluatorTestScalar>() {
        let scalar = IdxTensor::from_dense(Vec::new(), vec![T::from_parts(3.25, -1.5)]).unwrap();
        let tree = TreeTN::from_tensors(vec![scalar], vec!["only"]).unwrap();
        let indices: Vec<DynIndex> = Vec::new();
        let values: [usize; 0] = [];
        let shape = [0usize, 3usize];
        let points = ColMajorArrayRef::new(&values, &shape).unwrap();
        let mut evaluator = TreeTNCachedEvaluator::new(
            &tree,
            &indices,
            CachedEvaluatorOptions {
                center: Some("only"),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            !evaluator.can_use_raw_messages(&"only").unwrap(),
            "isolated site-free centre ({}) must be rejected",
            T::DEBUG_DTYPE
        );
        let empty_envs = HashMap::default();
        assert!(evaluator
            .try_contract_leaf_center_raw(&"only", points, &[], &empty_envs)
            .unwrap()
            .is_none());
        assert!(evaluator
            .try_contract_internal_center_raw(
                &"only",
                points,
                &[],
                &empty_envs,
                Parallelism::Serial,
            )
            .unwrap()
            .is_none());
        let actual = evaluator.evaluate_batched(points).unwrap();
        assert!(!evaluator.raw_messages);
        let expected = vec![T::from_parts(3.25, -1.5).into_any_scalar(); 3];
        assert_any_scalars_within(&actual, &expected, "isolated site-free centre");
    }
    assert_isolated_site_free_rejected::<f64>();
    assert_isolated_site_free_rejected::<Complex64>();
}

// ============================================================================
// Tier-1 determinism at a fixed thread count (repeated runs & fresh threads)
// ============================================================================

fn assert_tier1_determinism<T: CachedEvaluatorTestScalar>() {
    let (tree, indices) = quantics_tree_fixture::<T>();
    let values = enumerate_points(&indices, 32);
    let shape = [indices.len(), 32];

    for center in ["r", "x2", "z"] {
        let eval_once = move |tree: &TreeTN<IdxTensor, &'static str>,
                              indices: &[DynIndex],
                              values: &[usize]| {
            let points = ColMajorArrayRef::new(values, &shape).unwrap();
            let mut evaluator = TreeTNCachedEvaluator::new(
                tree,
                indices,
                CachedEvaluatorOptions {
                    center: Some(center),
                    ..Default::default()
                },
            )
            .unwrap();
            let out = evaluator
                .evaluate_batched_typed_with_parallelism::<T>(
                    points,
                    EvaluationHint::default(),
                    Parallelism::Serial,
                )
                .unwrap();
            assert!(
                evaluator.raw_messages,
                "determinism fixture ({}, center={center}) must take raw path",
                T::DEBUG_DTYPE
            );
            out.into_iter()
                .map(|value| scalar_bits(&value.into_any_scalar()))
                .collect::<Vec<_>>()
        };

        let baseline = eval_once(&tree, &indices, &values);
        let repeated = eval_once(&tree, &indices, &values);
        assert_eq!(
            baseline,
            repeated,
            "repeated run on quantics_tree ({}, center={center}) must be bit-identical",
            T::DEBUG_DTYPE
        );

        let handles: Vec<_> = (0..4)
            .map(|_| {
                let tree = tree.clone();
                let indices = indices.clone();
                let values = values.clone();
                std::thread::spawn(move || eval_once(&tree, &indices, &values))
            })
            .collect();
        for (thread_idx, handle) in handles.into_iter().enumerate() {
            let thread_bits = handle.join().unwrap();
            assert_eq!(
                baseline, thread_bits,
                "fresh thread {thread_idx} on quantics_tree ({}, center={center}) must be bit-identical",
                T::DEBUG_DTYPE
            );
        }
    }
}

#[test]
fn site_free_quantics_tree_is_bit_identical_across_repeated_runs_and_fresh_threads_f64() {
    assert_tier1_determinism::<f64>();
}

#[test]
fn site_free_quantics_tree_is_bit_identical_across_repeated_runs_and_fresh_threads_c64() {
    assert_tier1_determinism::<Complex64>();
}
