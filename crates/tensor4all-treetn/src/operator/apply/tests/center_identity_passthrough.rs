//! Truncating zip-up pass-through for untouched subtrees hanging directly on
//! the contraction center (issue #1682).

use super::*;
use crate::treetn::contraction::zipup_identity_node_skips;
use crate::CanonicalForm;

/// Run the full (unskipped) zip-up reference and assert that it genuinely fires
/// zero identity-node skips so dense comparisons against it are independent of
/// the pass-through path.
fn apply_full_path_reference(
    operator: &LinearOperator<IdxTensor, String>,
    state: &TreeTN<IdxTensor, String>,
    center: &str,
    options: &ApplyOptions<String>,
) -> TreeTN<IdxTensor, String> {
    let before = zipup_identity_node_skips();
    let result = apply_without_identity_skip(operator, state, center, options);
    assert_eq!(
        zipup_identity_node_skips() - before,
        0,
        "full-path reference must not take the identity pass-through"
    );
    result
}

/// Assert that two results agree on the operator branch `a0-a1-a2`: same bond
/// dimensions along the branch and matching per-node tensors once fresh
/// internal bond IDs are aligned.
fn assert_operator_branch_matches(
    actual: &TreeTN<IdxTensor, String>,
    reference: &TreeTN<IdxTensor, String>,
) {
    let branch_edges = [("a0", "hub"), ("a0", "a1"), ("a1", "a2")];
    let mut bond_map: Vec<(DynIndex, DynIndex)> = Vec::new();
    for (u, v) in branch_edges {
        let actual_edge = actual.edge_between(&u.to_string(), &v.to_string()).unwrap();
        let ref_edge = reference
            .edge_between(&u.to_string(), &v.to_string())
            .unwrap();
        let actual_bond = actual.bond_index(actual_edge).unwrap().clone();
        let ref_bond = reference.bond_index(ref_edge).unwrap().clone();
        assert_eq!(
            actual_bond.dim(),
            ref_bond.dim(),
            "operator branch bond {u}-{v} dimension"
        );
        bond_map.push((actual_bond, ref_bond));
    }

    for name in ["a0", "a1", "a2"] {
        let node = name.to_string();
        let mut actual_tensor = actual
            .tensor(actual.node_index(&node).unwrap())
            .unwrap()
            .clone();
        let ref_tensor = reference
            .tensor(reference.node_index(&node).unwrap())
            .unwrap();
        for (actual_bond, ref_bond) in &bond_map {
            if actual_tensor.external_indices().contains(actual_bond) {
                actual_tensor = actual_tensor.replaceind(actual_bond, ref_bond).unwrap();
            }
        }
        let diff = actual_tensor.sub(ref_tensor).unwrap().maxabs().unwrap();
        assert!(
            diff <= 1.0e-12,
            "operator node {name} differs from the full path by {diff:e}"
        );
    }
}

/// The comment's counterexample in `contraction.rs` for case (b):
///
/// A four-node star `op -- hub -- leaf`, `hub -- site1` where the operator acts
/// only on `op`, `leaf` carries `diag(1e-8, 1e8)`, and `hub` carries
/// `diag(1, 1e-8)`. The exact amplitudes on `(s_leaf, s_site1)` are `(1e-8, 1)`.
///
/// With `center = "site1"`, `leaf` hangs on `hub` (which is cut at `rtol = 1e-6`),
/// not on `center`. If `leaf` were skipped, `hub` would see only `diag(1, 1e-8)`
/// and drop the second direction — losing the dominant amplitude `1.0`.
fn build_case_b_comment_counterexample(
) -> (TreeTN<IdxTensor, String>, LinearOperator<IdxTensor, String>) {
    let s_op = make_index(1);
    let s_hub = make_index(1);
    let s_leaf = make_index(2);
    let s_site1 = make_index(2);
    let bond_op_hub = make_index(1);
    let bond_leaf_hub = make_index(2);
    let bond_hub_site1 = make_index(2);

    let t_op = IdxTensor::from_dense(vec![s_op.clone(), bond_op_hub.clone()], vec![1.0]).unwrap();
    // Column-major over [s_hub, bond_op_hub, bond_leaf_hub, bond_hub_site1]
    // with dims [1, 1, 2, 2]: diag(1.0, 1e-8).
    let t_hub = IdxTensor::from_dense(
        vec![
            s_hub.clone(),
            bond_op_hub.clone(),
            bond_leaf_hub.clone(),
            bond_hub_site1.clone(),
        ],
        vec![1.0, 0.0, 0.0, 1.0e-8],
    )
    .unwrap();
    // Column-major over [s_leaf, bond_leaf_hub] with dims [2, 2]: diag(1e-8, 1e8).
    let t_leaf = IdxTensor::from_dense(
        vec![s_leaf.clone(), bond_leaf_hub.clone()],
        vec![1.0e-8, 0.0, 0.0, 1.0e8],
    )
    .unwrap();
    let t_site1 = IdxTensor::from_dense(
        vec![bond_hub_site1.clone(), s_site1.clone()],
        vec![1.0, 0.0, 0.0, 1.0],
    )
    .unwrap();

    let state = TreeTN::from_tensors(
        vec![t_op, t_hub, t_leaf, t_site1],
        vec![
            "op".to_string(),
            "hub".to_string(),
            "leaf".to_string(),
            "site1".to_string(),
        ],
    )
    .unwrap();

    let input_op = make_index(1);
    let output_op = make_index(1);
    let mpo = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(vec![input_op.clone(), output_op.clone()], vec![1.0]).unwrap()],
        vec!["op".to_string()],
    )
    .unwrap();
    let mut input_mapping = HashMap::new();
    input_mapping.insert(
        "op".to_string(),
        IndexMapping {
            true_index: s_op.clone(),
            internal_index: input_op,
        },
    );
    let mut output_mapping = HashMap::new();
    output_mapping.insert(
        "op".to_string(),
        IndexMapping {
            true_index: s_op,
            internal_index: output_op,
        },
    );

    (
        state,
        LinearOperator::new(mpo, input_mapping, output_mapping).unwrap(),
    )
}

#[test]
fn truncating_zipup_skips_untouched_branches_hanging_on_center_for_canonical_comb() {
    let (state, sites) = build_comb_state();
    // Canonicalize at the operator's leaf `a2`: untouched branches `b1 -> b0 -> hub`
    // and `d1 -> d0 -> hub` point towards the junction `hub`.
    let state = state
        .canonicalize(["a2".to_string()], Default::default())
        .unwrap();
    state.validate_ortho_consistency().unwrap();
    let operator = build_branch_operator(&sites);

    let options = ApplyOptions {
        center: Some("hub".to_string()),
        svd_policy: Some(SvdTruncationPolicy::new(1.0e-8)),
        max_bond_dim: None,
        ..ApplyOptions::zipup()
    };

    let skipped_before = zipup_identity_node_skips();
    let result = apply_linear_operator(&operator, &state, options.clone()).unwrap();
    let skipped = zipup_identity_node_skips() - skipped_before;

    assert_eq!(skipped, 4, "every untouched branch node is skipped");
    for name in ["b0", "b1", "d0", "d1"] {
        assert_node_passed_through(&result, &state, name);
    }

    // Input was canonicalized at the operator's leaf, so the skipped subtrees
    // already point towards `hub` and the canonical region is the junction.
    result.validate_ortho_consistency().unwrap();
    assert_eq!(
        result.canonical_region(),
        &["hub".to_string()].into_iter().collect()
    );
    assert_eq!(result.canonical_form(), Some(CanonicalForm::Unitary));

    let full_path = apply_full_path_reference(&operator, &state, "hub", &options);
    let deviation = dense_deviation(&result, &full_path);
    assert!(
        deviation <= 1.0e-12,
        "case (a) dense result deviates from the full path by {deviation:e}"
    );

    // Explicit session route takes the same center-subtree pass-through.
    let mut engine = tensor4all_tensorbackend::CpuEngine::serial();
    let mut session = tensor4all_tensorbackend::explicit::Session::new(&mut engine);
    let session_before = zipup_identity_node_skips();
    let session_result =
        apply_linear_operator_on_session(&operator, &state, options.clone(), &mut session).unwrap();
    assert_eq!(
        zipup_identity_node_skips() - session_before,
        4,
        "session zip-up skips the same untouched branch nodes"
    );
    assert_eq!(
        session_result.canonical_region(),
        &["hub".to_string()].into_iter().collect()
    );
    assert!(
        dense_deviation(&session_result, &full_path) <= 1.0e-12,
        "session case (a) result deviates from the full path"
    );

    // `max_bond_dim` does not block the center case: untouched bonds stay at
    // their input dimension (3) even when the cap is 2.
    let capped_options = ApplyOptions {
        center: Some("hub".to_string()),
        svd_policy: Some(SvdTruncationPolicy::new(1.0e-8)),
        max_bond_dim: Some(2),
        ..ApplyOptions::zipup()
    };
    let capped_before = zipup_identity_node_skips();
    let capped = apply_linear_operator(&operator, &state, capped_options).unwrap();
    assert_eq!(
        zipup_identity_node_skips() - capped_before,
        4,
        "max_bond_dim must not block untouched subtrees hanging on center"
    );
    for name in ["b0", "b1", "d0", "d1"] {
        assert_node_passed_through(&capped, &state, name);
    }
    for (left, right) in [("hub", "b0"), ("b0", "b1"), ("hub", "d0"), ("d0", "d1")] {
        let output_edge = capped
            .edge_between(&left.to_string(), &right.to_string())
            .unwrap();
        let input_edge = state
            .edge_between(&left.to_string(), &right.to_string())
            .unwrap();
        assert_eq!(
            capped.bond_index(output_edge).unwrap().dim(),
            state.bond_index(input_edge).unwrap().dim(),
            "untouched bond {left}-{right} keeps its input dimension under max_bond_dim"
        );
    }
    for (left, right) in [("hub", "b0"), ("hub", "d0")] {
        let output_edge = capped
            .edge_between(&left.to_string(), &right.to_string())
            .unwrap();
        assert_eq!(
            capped.bond_index(output_edge).unwrap().dim(),
            3,
            "untouched bond {left}-{right} stays above max_bond_dim = 2"
        );
    }
}

#[test]
fn truncating_zipup_skips_untouched_branches_hanging_on_center_for_non_canonical_comb() {
    let (state, sites) = build_comb_state();
    assert!(state.canonical_region().is_empty());
    let operator = build_branch_operator(&sites);

    let options = ApplyOptions {
        center: Some("hub".to_string()),
        svd_policy: Some(SvdTruncationPolicy::new(1.0e-8)),
        max_bond_dim: None,
        ..ApplyOptions::zipup()
    };

    let skipped_before = zipup_identity_node_skips();
    let result = apply_linear_operator(&operator, &state, options.clone()).unwrap();
    let skipped = zipup_identity_node_skips() - skipped_before;

    assert_eq!(skipped, 4, "every untouched branch node is skipped");
    for name in ["b0", "b1", "d0", "d1"] {
        assert_node_passed_through(&result, &state, name);
    }
    assert!(result.canonical_region().is_empty());
    assert_eq!(result.canonical_form(), None);
    assert!(result.ortho_towards.is_empty());
    result.validate_ortho_consistency().unwrap();

    let full_path = apply_full_path_reference(&operator, &state, "hub", &options);
    assert_operator_branch_matches(&result, &full_path);

    let deviation = dense_deviation(&result, &full_path);
    assert!(
        deviation <= 1.0e-12,
        "non-canonical case (a) dense result deviates from the full path by {deviation:e}"
    );
}

#[test]
fn truncating_zipup_does_not_skip_case_b_counterexample_under_cut_hub() {
    let (state, operator) = build_case_b_comment_counterexample();
    let options = ApplyOptions {
        center: Some("site1".to_string()),
        svd_policy: Some(SvdTruncationPolicy::new(1.0e-6)),
        max_bond_dim: None,
        ..ApplyOptions::zipup()
    };

    let skipped_before = zipup_identity_node_skips();
    let result = apply_linear_operator(&operator, &state, options.clone()).unwrap();
    let skipped = zipup_identity_node_skips() - skipped_before;

    assert_eq!(
        skipped, 0,
        "case (b): untouched leaf under a cut hub must not be skipped"
    );

    let reference = apply_full_path_reference(&operator, &state, "site1", &options);
    let deviation_to_reference = dense_deviation(&result, &reference);
    assert!(
        deviation_to_reference <= 1.0e-12,
        "case (b) result changed against the full path by {deviation_to_reference:e}"
    );

    // The exact amplitudes are (1e-8, 1.0). At rtol = 1e-6, the genuine cut at
    // `hub` drops 1e-8 and keeps 1.0. A wrongful skip of `leaf` would instead
    // cut against `hub` alone and drop the dominant amplitude 1.0.
    let mut dense = result.to_dense().unwrap().to_vec::<f64>().unwrap();
    assert_eq!(dense.len(), 4);
    dense.iter_mut().for_each(|v| *v = v.abs());
    dense.sort_by(f64::total_cmp);
    assert!(
        (dense[3] - 1.0).abs() <= 1.0e-12,
        "case (b) lost the dominant amplitude 1.0 (got {:e})",
        dense[3]
    );

    // Changing `ApplyOptions::center` to `hub` re-derives the marks: now both
    // `leaf` and `site1` hang directly on `center = hub` and are skipped.
    let hub_options = ApplyOptions {
        center: Some("hub".to_string()),
        ..options.clone()
    };
    let hub_before = zipup_identity_node_skips();
    let hub_result = apply_linear_operator(&operator, &state, hub_options).unwrap();
    assert_eq!(
        zipup_identity_node_skips() - hub_before,
        2,
        "moving center to hub skips both untouched leaves hanging directly on hub"
    );
    for name in ["leaf", "site1"] {
        assert_node_passed_through(&hub_result, &state, name);
    }
    let naive = apply_linear_operator(&operator, &state, ApplyOptions::naive()).unwrap();
    assert!(
        dense_deviation(&hub_result, &naive) <= 1.0e-12,
        "center = hub case (a) preserves all amplitudes exactly"
    );

    // Moving `ApplyOptions::center` back to `site1` must not retain stale marks.
    let back_before = zipup_identity_node_skips();
    let back_result = apply_linear_operator(&operator, &state, options).unwrap();
    assert_eq!(
        zipup_identity_node_skips() - back_before,
        0,
        "switching center back to site1 must re-derive empty marks"
    );
    assert!(
        dense_deviation(&back_result, &reference) <= 1.0e-12,
        "switching center back to site1 must reproduce case (b)"
    );
}

#[test]
fn non_unitary_zipup_forms_do_not_use_center_identity_passthrough() {
    let (state, sites) = build_comb_state();
    let operator = build_branch_operator(&sites);
    let (full_operator, identity_nodes) = extend_operator_to_full_space(&operator, &state).unwrap();
    let transformed = transform_state_to_input(&full_operator, &state).unwrap();

    for form in [CanonicalForm::LU, CanonicalForm::CI] {
        for max_bond_dim in [None, Some(2)] {
            let skipped_before = zipup_identity_node_skips();
            let _ = transformed
                .contract_zipup_impl(
                    full_operator.mpo(),
                    &"hub".to_string(),
                    form,
                    None,
                    max_bond_dim,
                    crate::treetn::contraction::ContractionTopology::PruneScalarSubtrees,
                    &identity_nodes,
                    &crate::treetn::contraction::GlobalLeaves,
                )
                .unwrap();
            assert_eq!(
                zipup_identity_node_skips() - skipped_before,
                0,
                "{form:?} with cap={max_bond_dim:?} must not trigger \
                 center-subtree identity pass-through"
            );
        }
    }
}

#[test]
fn site_free_gap_child_of_center_does_not_mark_its_identity_leaf_for_truncating_skip() {
    // Topology: `op -- hub`, `other -- hub`, `hub -- gap (site-free) -- leaf`.
    // `other` is an all-skippable untouched subtree hanging directly on `hub`,
    // so it IS skipped (1 skip). `gap` has no site indices, so `gap` itself is
    // not skippable and IS factorized at rtol = 1e-6; therefore `leaf` under
    // `gap` must NOT be marked as a center-hanging untouched subtree.
    let s_op = make_index(1);
    let s_hub = make_index(1);
    let s_other = make_index(2);
    let s_leaf = make_index(2);
    let bond_op_hub = make_index(1);
    let bond_other_hub = make_index(2);
    let bond_hub_gap = make_index(2);
    let bond_gap_leaf = make_index(2);

    let t_op = IdxTensor::from_dense(vec![s_op.clone(), bond_op_hub.clone()], vec![1.0]).unwrap();
    // hub: identity on bond_other_hub and bond_hub_gap (rank 2 each)
    let mut hub_data = vec![0.0; 4];
    hub_data[0] = 1.0; // (other=0, gap=0)
    hub_data[3] = 1.0; // (other=1, gap=1)
    let t_hub = IdxTensor::from_dense(
        vec![
            s_hub.clone(),
            bond_op_hub.clone(),
            bond_other_hub.clone(),
            bond_hub_gap.clone(),
        ],
        hub_data,
    )
    .unwrap();
    let t_other = IdxTensor::from_dense(
        vec![s_other.clone(), bond_other_hub.clone()],
        vec![1.0, 0.0, 0.0, 1.0],
    )
    .unwrap();
    // Site-free gap: diag(1.0, 1e-8) across [bond_hub_gap, bond_gap_leaf].
    let t_gap = IdxTensor::from_dense(
        vec![bond_hub_gap.clone(), bond_gap_leaf.clone()],
        vec![1.0, 0.0, 0.0, 1.0e-8],
    )
    .unwrap();
    // Identity leaf behind the site-free gap: diag(1e-8, 1e8).
    let t_leaf = IdxTensor::from_dense(
        vec![s_leaf.clone(), bond_gap_leaf.clone()],
        vec![1.0e-8, 0.0, 0.0, 1.0e8],
    )
    .unwrap();

    let state = TreeTN::from_tensors(
        vec![t_op, t_hub, t_other, t_gap, t_leaf],
        vec![
            "op".to_string(),
            "hub".to_string(),
            "other".to_string(),
            "gap".to_string(),
            "leaf".to_string(),
        ],
    )
    .unwrap();

    let input_op = make_index(1);
    let output_op = make_index(1);
    let mpo = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(vec![input_op.clone(), output_op.clone()], vec![1.0]).unwrap()],
        vec!["op".to_string()],
    )
    .unwrap();
    let mut input_mapping = HashMap::new();
    input_mapping.insert(
        "op".to_string(),
        IndexMapping {
            true_index: s_op.clone(),
            internal_index: input_op,
        },
    );
    let mut output_mapping = HashMap::new();
    output_mapping.insert(
        "op".to_string(),
        IndexMapping {
            true_index: s_op,
            internal_index: output_op,
        },
    );
    let operator = LinearOperator::new(mpo, input_mapping, output_mapping).unwrap();

    let options = ApplyOptions {
        center: Some("hub".to_string()),
        svd_policy: Some(SvdTruncationPolicy::new(1.0e-6)),
        max_bond_dim: None,
        ..ApplyOptions::zipup()
    };

    let skipped_before = zipup_identity_node_skips();
    let result = apply_linear_operator(&operator, &state, options.clone()).unwrap();
    assert_eq!(
        zipup_identity_node_skips() - skipped_before,
        1,
        "only `other` is skipped; `leaf` behind the site-free `gap` must not be skipped"
    );
    assert_node_passed_through(&result, &state, "other");

    let reference = apply_full_path_reference(&operator, &state, "hub", &options);
    let diff = dense_deviation(&result, &reference);
    assert!(
        diff <= 1.0e-12,
        "result behind site-free gap differs from full path by {diff:e}"
    );
}

#[test]
fn truncating_zipup_skips_single_child_untouched_subtree_under_leaf_center() {
    // 4-node star `site1 -- hub`, `hub -- b0`, `hub -- b1` (non-chain because
    // `hub` has degree 3). Operator acts only on the leaf `site1` and
    // `center = "site1"`, so `site1` has a single child `hub` whose entire
    // 3-node subtree `{hub, b0, b1}` is untouched. All three are skipped even
    // at nonzero threshold and `max_bond_dim = Some(2)` (below the input bond
    // dimension 3), and `site1` takes the zero-remainder root contraction path.
    let mut values = CombValues(0x1682_1eaf);
    let s_site1 = make_index(3);
    let s_hub = make_index(2);
    let s_b0 = make_index(3);
    let s_b1 = make_index(3);
    let b_s1_hub = make_index(3);
    let b_hub_b0 = make_index(3);
    let b_hub_b1 = make_index(3);

    let state = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s_site1.clone(), b_s1_hub.clone()], values.take(9)).unwrap(),
            IdxTensor::from_dense(
                vec![
                    b_s1_hub.clone(),
                    s_hub.clone(),
                    b_hub_b0.clone(),
                    b_hub_b1.clone(),
                ],
                values.take(54),
            )
            .unwrap(),
            IdxTensor::from_dense(vec![b_hub_b0.clone(), s_b0.clone()], values.take(9)).unwrap(),
            IdxTensor::from_dense(vec![b_hub_b1.clone(), s_b1.clone()], values.take(9)).unwrap(),
        ],
        vec![
            "site1".to_string(),
            "hub".to_string(),
            "b0".to_string(),
            "b1".to_string(),
        ],
    )
    .unwrap();
    let state = state
        .canonicalize(["site1".to_string()], Default::default())
        .unwrap();

    let in_s1 = make_index(3);
    let out_s1 = make_index(3);
    let mpo = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(
            vec![out_s1.clone(), in_s1.clone()],
            vec![0.5, 1.0, -0.25, -0.75, 1.5, 0.25, 0.75, -0.5, 1.25],
        )
        .unwrap()],
        vec!["site1".to_string()],
    )
    .unwrap();
    let mut input_mapping = HashMap::new();
    input_mapping.insert(
        "site1".to_string(),
        IndexMapping {
            true_index: s_site1.clone(),
            internal_index: in_s1,
        },
    );
    let mut output_mapping = HashMap::new();
    output_mapping.insert(
        "site1".to_string(),
        IndexMapping {
            true_index: s_site1,
            internal_index: out_s1,
        },
    );
    let operator = LinearOperator::new(mpo, input_mapping, output_mapping).unwrap();

    let options = ApplyOptions {
        center: Some("site1".to_string()),
        svd_policy: Some(SvdTruncationPolicy::new(1.0e-6)),
        max_bond_dim: Some(2),
        ..ApplyOptions::zipup()
    };

    let skipped_before = zipup_identity_node_skips();
    let result = apply_linear_operator(&operator, &state, options).unwrap();
    assert_eq!(
        zipup_identity_node_skips() - skipped_before,
        3,
        "all three untouched nodes under leaf center `site1` must be skipped"
    );
    for name in ["hub", "b0", "b1"] {
        assert_node_passed_through(&result, &state, name);
    }
    for (left, right) in [("site1", "hub"), ("hub", "b0"), ("hub", "b1")] {
        let edge = result
            .edge_between(&left.to_string(), &right.to_string())
            .unwrap();
        assert_eq!(
            result.bond_index(edge).unwrap().dim(),
            3,
            "untouched bond {left}-{right} keeps its dimension 3 under max_bond_dim = 2"
        );
    }
    result.validate_ortho_consistency().unwrap();
    assert_eq!(
        result.canonical_region(),
        &["site1".to_string()].into_iter().collect()
    );
    assert_eq!(result.canonical_form(), Some(CanonicalForm::Unitary));

    let exact = apply_linear_operator(&operator, &state, ApplyOptions::naive()).unwrap();
    let diff = dense_deviation(&result, &exact);
    assert!(
        diff <= 1.0e-12,
        "leaf-center single-child subtree pass-through deviates from exact naive apply by {diff:e}"
    );

    // Without a cap, the independent full-path reference (0 skips) agrees too.
    let uncapped_options = ApplyOptions {
        center: Some("site1".to_string()),
        svd_policy: Some(SvdTruncationPolicy::new(1.0e-6)),
        max_bond_dim: None,
        ..ApplyOptions::zipup()
    };
    let uncapped_before = zipup_identity_node_skips();
    let uncapped_result =
        apply_linear_operator(&operator, &state, uncapped_options.clone()).unwrap();
    assert_eq!(zipup_identity_node_skips() - uncapped_before, 3);
    let full_ref = apply_full_path_reference(&operator, &state, "site1", &uncapped_options);
    let ref_diff = dense_deviation(&uncapped_result, &full_ref);
    assert!(
        ref_diff <= 1.0e-12,
        "leaf-center single-child subtree pass-through deviates from full path by {ref_diff:e}"
    );
}

#[test]
fn truncating_zipup_with_center_inside_untouched_branch_and_on_untouched_leaf() {
    // Place `center` inside what is an untouched branch when rooted at `hub`,
    // under `CanonicalForm::Unitary`, `svd_policy = Some(1e-6)`, `max_bond_dim = Some(2)`:
    // 1. `center = "b0"` (interior untouched node): only its all-identity child
    //    `b1` hangs directly on `center` (1 skip); `hub`, `d0`, `d1` lie behind
    //    the operator-bearing child `hub` and are NOT skipped.
    // 2. `center = "b1"` (untouched leaf with one child `b0`): its sole child
    //    `b0` contains the operator branch via `hub`, so 0 skips fire.
    let (raw_state, sites) = build_comb_state();
    let operator = build_branch_operator(&sites);

    let b0_options = ApplyOptions {
        center: Some("b0".to_string()),
        svd_policy: Some(SvdTruncationPolicy::new(1.0e-6)),
        max_bond_dim: Some(2),
        ..ApplyOptions::zipup()
    };

    // Canonicalized comb (bond b0-b1 has dim 2 <= cap 2): 1 skip (`b1` only),
    // `b1` passes through unchanged, and dense matches the independent full path.
    let canonical_state = raw_state
        .clone()
        .canonicalize(["a2".to_string()], Default::default())
        .unwrap();
    let b0_before = zipup_identity_node_skips();
    let b0_canonical =
        apply_linear_operator(&operator, &canonical_state, b0_options.clone()).unwrap();
    assert_eq!(
        zipup_identity_node_skips() - b0_before,
        1,
        "center = b0 skips only its direct all-identity child b1"
    );
    assert_node_passed_through(&b0_canonical, &canonical_state, "b1");
    let b0_canonical_ref =
        apply_full_path_reference(&operator, &canonical_state, "b0", &b0_options);
    let b0_diff = dense_deviation(&b0_canonical, &b0_canonical_ref);
    assert!(
        b0_diff <= 1.0e-12,
        "center = b0 canonical dense result deviates from full path by {b0_diff:e}"
    );

    // Non-canonical comb (bond b0-b1 has input dim 3 > cap 2): `b1` is still
    // skipped and keeps its input bond dimension 3 above `max_bond_dim = Some(2)`.
    let b0_raw_before = zipup_identity_node_skips();
    let b0_raw = apply_linear_operator(&operator, &raw_state, b0_options).unwrap();
    assert_eq!(zipup_identity_node_skips() - b0_raw_before, 1);
    assert_node_passed_through(&b0_raw, &raw_state, "b1");
    let b0_b1_edge = b0_raw
        .edge_between(&"b0".to_string(), &"b1".to_string())
        .unwrap();
    assert_eq!(
        b0_raw.bond_index(b0_b1_edge).unwrap().dim(),
        3,
        "skipped bond b0-b1 keeps dim 3 above max_bond_dim = 2"
    );

    // `center = "b1"` (leaf of the untouched branch with one child `b0`): the
    // sole child subtree contains the operator, so 0 skips fire and the result
    // matches the full path.
    let b1_options = ApplyOptions {
        center: Some("b1".to_string()),
        svd_policy: Some(SvdTruncationPolicy::new(1.0e-6)),
        max_bond_dim: Some(2),
        ..ApplyOptions::zipup()
    };
    let b1_before = zipup_identity_node_skips();
    let b1_result = apply_linear_operator(&operator, &canonical_state, b1_options.clone()).unwrap();
    assert_eq!(
        zipup_identity_node_skips() - b1_before,
        0,
        "untouched leaf center b1 has no all-identity child subtree"
    );
    let b1_ref = apply_full_path_reference(&operator, &canonical_state, "b1", &b1_options);
    let b1_diff = dense_deviation(&b1_result, &b1_ref);
    assert!(
        b1_diff <= 1.0e-12,
        "untouched leaf center b1 deviates from full path by {b1_diff:e}"
    );
}

#[test]
fn truncating_zipup_skips_untouched_leaves_under_site_free_gap_center_with_cap() {
    // 4-node star `op -- gap_hub`, `gap_hub -- leaf_a`, `gap_hub -- leaf_b`:
    // `gap_hub` is a site-free gap node of the untouched region (0 site indices),
    // the operator acts only on `op`, and `leaf_a`/`leaf_b` carry rank-2 signal
    // embedded in dim-3 bonds (`diag(1.0, 0.5, 0.0)`).
    // With `center = gap_hub`, `svd_policy = Some(1e-6)`, `max_bond_dim = Some(2)`:
    // - both untouched leaves are skipped (2 skips) and keep bond dim 3 (> cap 2);
    // - the independent full path (0 skips) cuts both untouched bonds down to dim 2;
    // - both paths agree densely within 1e-12.
    let mut values = CombValues(0x1682_9a90);
    let s_op = make_index(2);
    let s_a = make_index(3);
    let s_b = make_index(3);
    let b_op_hub = make_index(2);
    let b_hub_a = make_index(3);
    let b_hub_b = make_index(3);

    let t_op = IdxTensor::from_dense(vec![s_op.clone(), b_op_hub.clone()], values.take(4)).unwrap();
    // Site-free gap hub over [b_op_hub, b_hub_a, b_hub_b] with dims [2, 3, 3].
    let t_gap_hub = IdxTensor::from_dense(
        vec![b_op_hub.clone(), b_hub_a.clone(), b_hub_b.clone()],
        values.take(18),
    )
    .unwrap();
    // Column-major 3x3 diagonal `diag(1.0, 0.5, 0.0)` over [site, bond]: stored
    // bond dim is 3 (above cap 2), while rank is 2 so the capped full path cuts
    // the bond to dim 2 without altering the dense tensor.
    let leaf_diag = vec![1.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0];
    let t_leaf_a =
        IdxTensor::from_dense(vec![s_a.clone(), b_hub_a.clone()], leaf_diag.clone()).unwrap();
    let t_leaf_b = IdxTensor::from_dense(vec![s_b.clone(), b_hub_b.clone()], leaf_diag).unwrap();

    let state = TreeTN::from_tensors(
        vec![t_op, t_gap_hub, t_leaf_a, t_leaf_b],
        vec![
            "op".to_string(),
            "gap_hub".to_string(),
            "leaf_a".to_string(),
            "leaf_b".to_string(),
        ],
    )
    .unwrap();
    assert_eq!(
        state.node_site_indices(&"gap_hub".to_string()),
        Some(Vec::new()),
        "gap_hub must be a site-free gap node"
    );

    let in_op = make_index(2);
    let out_op = make_index(2);
    let mpo = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(
            vec![out_op.clone(), in_op.clone()],
            vec![0.5, 1.0, -0.75, 1.5],
        )
        .unwrap()],
        vec!["op".to_string()],
    )
    .unwrap();
    let mut input_mapping = HashMap::new();
    input_mapping.insert(
        "op".to_string(),
        IndexMapping {
            true_index: s_op.clone(),
            internal_index: in_op,
        },
    );
    let mut output_mapping = HashMap::new();
    output_mapping.insert(
        "op".to_string(),
        IndexMapping {
            true_index: s_op,
            internal_index: out_op,
        },
    );
    let operator = LinearOperator::new(mpo, input_mapping, output_mapping).unwrap();

    let options = ApplyOptions {
        center: Some("gap_hub".to_string()),
        svd_policy: Some(SvdTruncationPolicy::new(1.0e-6)),
        max_bond_dim: Some(2),
        ..ApplyOptions::zipup()
    };

    let skipped_before = zipup_identity_node_skips();
    let result = apply_linear_operator(&operator, &state, options.clone()).unwrap();
    assert_eq!(
        zipup_identity_node_skips() - skipped_before,
        2,
        "both untouched leaves hanging directly on site-free gap center must be skipped"
    );
    for name in ["leaf_a", "leaf_b"] {
        assert_node_passed_through(&result, &state, name);
    }

    let full_path = apply_full_path_reference(&operator, &state, "gap_hub", &options);

    for leaf in ["leaf_a", "leaf_b"] {
        let out_edge = result
            .edge_between(&"gap_hub".to_string(), &leaf.to_string())
            .unwrap();
        let ref_edge = full_path
            .edge_between(&"gap_hub".to_string(), &leaf.to_string())
            .unwrap();
        assert_eq!(
            result.bond_index(out_edge).unwrap().dim(),
            3,
            "pass-through keeps untouched bond gap_hub-{leaf} at input dim 3 above max_bond_dim = 2"
        );
        assert_eq!(
            full_path.bond_index(ref_edge).unwrap().dim(),
            2,
            "full path cuts untouched bond gap_hub-{leaf} down to max_bond_dim = 2"
        );
    }
    let op_edge = result
        .edge_between(&"op".to_string(), &"gap_hub".to_string())
        .unwrap();
    assert!(
        result.bond_index(op_edge).unwrap().dim() <= 2,
        "operator bond op-gap_hub still respects max_bond_dim = 2"
    );

    let diff = dense_deviation(&result, &full_path);
    assert!(
        diff <= 1.0e-12,
        "site-free gap center pass-through deviates from full path by {diff:e}"
    );
}
