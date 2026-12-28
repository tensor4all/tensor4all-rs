use std::error::Error as _;

use super::*;

#[derive(Debug, thiserror::Error)]
#[error("foreign wrapper: {0}")]
struct ForeignWrapper(#[source] TreeTNOperationError);

#[test]
fn numbered_tag_selection_error_messages_are_stable() {
    let invalid_prefix = NumberedTagSelectionError::InvalidPrefix {
        tag_prefix: "k=1".to_string(),
    };
    assert_eq!(
        invalid_prefix.to_string(),
        "invalid numbered tag prefix k=1: prefix must not contain '='"
    );
    assert!(invalid_prefix.source().is_none());

    let range_overflow = NumberedTagSelectionError::RangeOverflow {
        start_index: usize::MAX,
        offset: 1,
    };
    assert_eq!(
        range_overflow.to_string(),
        format!(
            "numbered tag range overflows usize at offset 1 from start {}",
            usize::MAX
        )
    );
    assert!(range_overflow.source().is_none());

    let missing_tag = NumberedTagSelectionError::MissingTag {
        tag: "k=3".to_string(),
    };
    assert_eq!(missing_tag.to_string(), "no external index with tag k=3");
    assert!(missing_tag.source().is_none());

    let ambiguous_tag = NumberedTagSelectionError::AmbiguousTag {
        tag: "k=1".to_string(),
    };
    assert_eq!(
        ambiguous_tag.to_string(),
        "found more than one external index with tag k=1"
    );
    assert!(ambiguous_tag.source().is_none());
}

#[test]
fn linear_operator_binding_error_messages_are_stable() {
    let mismatch = LinearOperatorIndexBindingError::DimensionMismatch {
        role: "input",
        old_dim: 2,
        new_dim: 3,
    };
    assert_eq!(
        mismatch.to_string(),
        "input index shape mismatch: old dimension 2 vs new dimension 3"
    );
    assert!(mismatch.source().is_none());

    let duplicate = LinearOperatorIndexBindingError::DuplicateSourceIndex {
        role: "output",
        index: "i".to_string(),
    };
    assert_eq!(
        duplicate.to_string(),
        "duplicate output index binding for i"
    );
    assert!(duplicate.source().is_none());

    let missing = LinearOperatorIndexBindingError::MissingSourceIndex {
        role: "input",
        index: "j".to_string(),
    };
    assert_eq!(
        missing.to_string(),
        "input index j not found in operator mappings"
    );
    assert!(missing.source().is_none());
}

#[test]
fn linear_operator_apply_error_messages_and_conversions_are_stable() {
    let binding = LinearOperatorIndexBindingError::MissingSourceIndex {
        role: "input",
        index: "i".to_string(),
    };
    let bind_err = LinearOperatorIndexApplyError::from(binding.clone());
    assert_eq!(
        bind_err,
        LinearOperatorIndexApplyError::BindIndices(binding.clone())
    );
    assert_eq!(
        bind_err.to_string(),
        "failed to bind operator indices: input index i not found in operator mappings"
    );
    assert_eq!(
        bind_err
            .source()
            .and_then(|source| source.downcast_ref::<LinearOperatorIndexBindingError>()),
        Some(&binding)
    );

    let apply_failed = LinearOperatorIndexApplyError::ApplyFailed {
        message: "contraction failed".to_string(),
    };
    assert_eq!(
        apply_failed.to_string(),
        "failed to apply rebound linear operator: contraction failed"
    );
    assert!(apply_failed.source().is_none());

    let src_above = SrcErrorAboveLimit {
        relative_error: 0.25,
        limit: 1.0e-2,
        image_norm: 4.0,
        result_norm: 3.0,
    };
    let above_err = LinearOperatorIndexApplyError::from(src_above);
    assert_eq!(
        above_err,
        LinearOperatorIndexApplyError::SrcErrorAboveLimit(src_above)
    );
    assert_eq!(
        above_err.to_string(),
        "failed to apply rebound linear operator: SRC relative error 2.5e-1 is above the limit \
         1e-2 (image norm 4e0, result norm 3e0); use another seed, a larger min_rank, a smaller \
         rtol or a larger rank cap"
    );
    assert_eq!(
        above_err
            .source()
            .and_then(|source| source.downcast_ref::<SrcErrorAboveLimit>()),
        Some(&src_above)
    );

    let src_rounding = SrcSumBelowRounding {
        term_norm: 2.0,
        sum_norm: 1.0e-12,
        rounding_error: 1.0e-13,
        tolerance: 1.0e-20,
    };
    let rounding_err = LinearOperatorIndexApplyError::from(src_rounding);
    assert_eq!(
        rounding_err,
        LinearOperatorIndexApplyError::SrcSumBelowRounding(src_rounding)
    );
    assert_eq!(
        rounding_err.to_string(),
        "failed to apply rebound linear operator: the terms of the SRC sum cancel: rounding error \
         1e-13 is above the tolerance 1e-20 (norms of the terms 2e0, norm of the sum 1e-12); use \
         a larger rtol, or an atol of at least the rounding error"
    );
    assert_eq!(
        rounding_err
            .source()
            .and_then(|source| source.downcast_ref::<SrcSumBelowRounding>()),
        Some(&src_rounding)
    );

    let fallback = LinearOperatorIndexApplyError::from_application(
        TreeTNOperationError::invalid_configuration(anyhow::anyhow!("negative rtol"))
            .with_context("apply"),
    );
    assert_eq!(
        fallback,
        LinearOperatorIndexApplyError::ApplyFailed {
            message: "invalid TreeTN operation configuration: apply: apply: negative rtol"
                .to_string(),
        }
    );
    assert_eq!(
        fallback.to_string(),
        "failed to apply rebound linear operator: invalid TreeTN operation configuration: apply: \
         apply: negative rtol"
    );
}

#[test]
fn certified_apply_error_messages_and_sources_are_stable() {
    let invalid = CertifiedApplyError::InvalidOptions {
        reason: "error budget must be positive".to_string(),
    };
    assert_eq!(
        invalid.to_string(),
        "invalid certified-application options: error budget must be positive"
    );
    assert!(invalid.source().is_none());

    let topology = CertifiedApplyError::UnsupportedTopology {
        reason: "state is not a chain".to_string(),
    };
    assert_eq!(
        topology.to_string(),
        "certified application is unsupported here: state is not a chain"
    );
    assert!(topology.source().is_none());

    let memory = CertifiedApplyError::MemoryLimit {
        estimated_bytes: 6144,
        limit_bytes: 4096,
    };
    assert_eq!(
        memory.to_string(),
        "certified application needs an estimated 6144 bytes, above the memory limit of 4096 \
         bytes; raise the limit or apply the operator to finer patches"
    );
    assert!(memory.source().is_none());

    let unreachable = CertifiedApplyError::BudgetUnreachable {
        budget: 1.0e-12,
        step: 3,
        step_bound: 5.0e-12,
        share: 2.5e-13,
    };
    assert_eq!(
        unreachable.to_string(),
        "error budget 1e-12 cannot be certified: step 3 is bounded by 5e-12 at full rank, above \
         its share 2.5e-13"
    );
    assert!(unreachable.source().is_none());

    let binding = LinearOperatorIndexBindingError::DimensionMismatch {
        role: "output",
        old_dim: 2,
        new_dim: 4,
    };
    let bind_err = CertifiedApplyError::from(binding.clone());
    assert!(matches!(
        &bind_err,
        CertifiedApplyError::BindIndices(inner) if inner == &binding
    ));
    assert_eq!(
        bind_err.to_string(),
        "failed to bind operator indices: output index shape mismatch: old dimension 2 vs new \
         dimension 4"
    );
    assert_eq!(
        bind_err
            .source()
            .and_then(|source| source.downcast_ref::<LinearOperatorIndexBindingError>()),
        Some(&binding)
    );

    let op_err = CertifiedApplyError::Operation {
        source: TreeTNOperationError::invalid_graph(anyhow::anyhow!("missing node v1")),
    };
    assert!(matches!(
        &op_err,
        CertifiedApplyError::Operation {
            source: TreeTNOperationError::InvalidGraph { .. },
        }
    ));
    assert_eq!(
        op_err.to_string(),
        "certified application failed: invalid TreeTN graph: missing node v1"
    );
    let op_source = op_err
        .source()
        .and_then(|source| source.downcast_ref::<TreeTNOperationError>())
        .expect("Operation variant exposes TreeTNOperationError source");
    assert!(matches!(
        op_source,
        TreeTNOperationError::InvalidGraph { .. }
    ));
    assert_eq!(
        op_source.to_string(),
        "invalid TreeTN graph: missing node v1"
    );
}

#[test]
fn tagged_apply_error_messages_and_sources_are_stable() {
    let tag_err = NumberedTagSelectionError::MissingTag {
        tag: "x=2".to_string(),
    };
    let select_err = LinearOperatorTaggedApplyError::from(tag_err.clone());
    assert_eq!(
        select_err,
        LinearOperatorTaggedApplyError::SelectTaggedIndices(tag_err.clone())
    );
    assert_eq!(
        select_err.to_string(),
        "failed to select state indices by numbered tag: no external index with tag x=2"
    );
    assert_eq!(
        select_err
            .source()
            .and_then(|source| source.downcast_ref::<NumberedTagSelectionError>()),
        Some(&tag_err)
    );

    let count_mismatch = LinearOperatorTaggedApplyError::MappingCountMismatch {
        input_count: 2,
        output_count: 3,
    };
    assert_eq!(
        count_mismatch.to_string(),
        "operator has 2 input mappings but 3 output mappings"
    );
    assert!(count_mismatch.source().is_none());

    let missing_mapping = LinearOperatorTaggedApplyError::MissingNodeMapping {
        role: "input",
        tag: "k=3".to_string(),
        node: "\"site\"".to_string(),
    };
    assert_eq!(
        missing_mapping.to_string(),
        "state index tagged k=3 on state node \"site\" has no operator input mapping; operator \
         node names must match the state node names"
    );
    assert!(missing_mapping.source().is_none());

    let tag_count_mismatch = LinearOperatorTaggedApplyError::SelectedTagCountMismatch {
        role: "input",
        node: "\"site\"".to_string(),
        selected: 2,
        mappings: 1,
    };
    assert_eq!(
        tag_count_mismatch.to_string(),
        "state node \"site\" has 2 selected tag(s) but 1 operator input mapping(s)"
    );
    assert!(tag_count_mismatch.source().is_none());

    let inner_apply = LinearOperatorIndexApplyError::ApplyFailed {
        message: "apply failed".to_string(),
    };
    let apply_err = LinearOperatorTaggedApplyError::from(inner_apply.clone());
    assert_eq!(
        apply_err,
        LinearOperatorTaggedApplyError::ApplyToIndices(inner_apply.clone())
    );
    assert_eq!(
        apply_err.to_string(),
        "failed to apply operator to tagged indices: failed to apply rebound linear operator: \
         apply failed"
    );
    assert_eq!(
        apply_err
            .source()
            .and_then(|source| source.downcast_ref::<LinearOperatorIndexApplyError>()),
        Some(&inner_apply)
    );
}

#[test]
fn selected_index_contraction_error_messages_are_stable() {
    assert_eq!(
        SelectedIndexContractionError::DuplicateIndex {
            index: "i".to_string(),
        }
        .to_string(),
        "sum_over_indices: duplicate index i"
    );
    assert_eq!(
        SelectedIndexContractionError::IndexInMultipleSiteSpaces {
            index: "i".to_string(),
        }
        .to_string(),
        "sum_over_indices: index i appears in more than one site space"
    );
    assert_eq!(
        SelectedIndexContractionError::IndexNotFound {
            index: "j".to_string(),
        }
        .to_string(),
        "sum_over_indices: index j not found in external indices"
    );
    assert_eq!(
        SelectedIndexContractionError::BuildOnesTensor {
            node: "v0".to_string(),
            message: "shape mismatch".to_string(),
        }
        .to_string(),
        "sum_over_indices: failed to build ones tensor at node v0: shape mismatch"
    );
    assert_eq!(
        SelectedIndexContractionError::BuildWeightsTree {
            message: "invalid tree".to_string(),
        }
        .to_string(),
        "sum_over_indices: failed to build ones TreeTN: invalid tree"
    );
    assert_eq!(
        SelectedIndexContractionError::ZipupBlockEntriesLimitExceeded {
            node: "v2".to_string(),
            entries: 128,
            max_block_entries: 64,
            context: "contract: ".to_string(),
        }
        .to_string(),
        "contract: exact zip-up block at node v2 has 128 entries, above max_block_entries 64"
    );
    assert_eq!(
        SelectedIndexContractionError::ZipupBlockEntriesLimitExceeded {
            node: "v2".to_string(),
            entries: 128,
            max_block_entries: 64,
            context: String::new(),
        }
        .to_string(),
        "exact zip-up block at node v2 has 128 entries, above max_block_entries 64"
    );
    assert_eq!(
        SelectedIndexContractionError::ZipupBlockEntriesOverflow {
            node: "v3".to_string(),
            max_block_entries: 64,
            context: "contract: ".to_string(),
        }
        .to_string(),
        "contract: exact zip-up block at node v3 has an entry count that overflows usize \
         (max_block_entries 64)"
    );
    assert_eq!(
        SelectedIndexContractionError::ZipupBlockEntriesOverflow {
            node: "v3".to_string(),
            max_block_entries: 64,
            context: String::new(),
        }
        .to_string(),
        "exact zip-up block at node v3 has an entry count that overflows usize \
         (max_block_entries 64)"
    );
    assert_eq!(
        SelectedIndexContractionError::PartialContractFailed {
            message: "zipup failed".to_string(),
        }
        .to_string(),
        "selected-index contraction failed: zipup failed"
    );
}

#[test]
fn format_anyhow_error_preserves_context_chain() {
    let error = anyhow::anyhow!("root").context("outer context");

    assert_eq!(format_anyhow_error(error), "outer context: root");
}

#[test]
fn src_error_above_limit_keeps_its_payload_through_context() {
    let payload = SrcErrorAboveLimit {
        relative_error: 0.6,
        limit: 1.0e-3,
        image_norm: 5.0,
        result_norm: 4.0,
    };
    let text =
        "SRC relative error 6e-1 is above the limit 1e-3 (image norm 5e0, result norm 4e0); \
                use another seed, a larger min_rank, a smaller rtol or a larger rank cap";
    let inner = anyhow::Error::new(TreeTNOperationError::from(payload)).context("inner");
    let error = TreeTNOperationError::from(inner).with_context("outer");
    assert_eq!(error.to_string(), format!("outer: inner: {text}"));
    assert_eq!(
        error.source().unwrap().downcast_ref::<SrcErrorAboveLimit>(),
        Some(&payload)
    );
    // A typed context above the failure does not change its variant.
    let noted = anyhow::Error::new(TreeTNOperationError::from(payload)).context(
        TreeTNOperationError::invalid_graph(anyhow::anyhow!("a note")),
    );
    assert!(matches!(
        TreeTNOperationError::from(noted),
        TreeTNOperationError::SrcErrorAboveLimit { payload: kept, .. } if kept == payload
    ));

    let applied = LinearOperatorIndexApplyError::from_application(error);
    assert_eq!(
        applied,
        LinearOperatorIndexApplyError::SrcErrorAboveLimit(payload)
    );
    assert_eq!(
        applied.to_string(),
        format!("failed to apply rebound linear operator: {text}")
    );
}

#[test]
fn src_sum_below_rounding_keeps_its_payload_through_context() {
    let payload = SrcSumBelowRounding {
        term_norm: 2.0,
        sum_norm: 1.0e-12,
        rounding_error: 1.0e-13,
        tolerance: 1.0e-20,
    };
    let text =
        "the terms of the SRC sum cancel: rounding error 1e-13 is above the tolerance 1e-20 \
                (norms of the terms 2e0, norm of the sum 1e-12); use a larger rtol, or an atol of \
                at least the rounding error";
    let inner = anyhow::Error::new(TreeTNOperationError::from(payload)).context("inner");
    let error = TreeTNOperationError::from(inner).with_context("outer");
    assert_eq!(error.to_string(), format!("outer: inner: {text}"));
    assert_eq!(
        error
            .source()
            .unwrap()
            .downcast_ref::<SrcSumBelowRounding>(),
        Some(&payload)
    );
    let noted = anyhow::Error::new(TreeTNOperationError::from(payload)).context(
        TreeTNOperationError::invalid_graph(anyhow::anyhow!("a note")),
    );
    assert!(matches!(
        TreeTNOperationError::from(noted),
        TreeTNOperationError::SrcSumBelowRounding { payload: kept, .. } if kept == payload
    ));
    let applied = LinearOperatorIndexApplyError::from_application(error);
    assert_eq!(
        applied,
        LinearOperatorIndexApplyError::SrcSumBelowRounding(payload)
    );
}

#[test]
fn treetn_operation_error_chain_variants_display_context_and_reclassification() {
    // Plain anyhow errors without a TreeTNOperationError in the chain land in Operation.
    let plain = TreeTNOperationError::from(anyhow::anyhow!("root cause").context("stage"));
    assert!(matches!(&plain, TreeTNOperationError::Operation { .. }));
    assert_eq!(plain.to_string(), "TreeTN operation failed: stage");
    assert_eq!(
        format_anyhow_error(anyhow::Error::new(plain)),
        "TreeTN operation failed: stage: stage: root cause"
    );

    // InvalidConfiguration: helper, Display, with_context, From<anyhow::Error> (direct + noted + foreign).
    let cfg = TreeTNOperationError::invalid_configuration(anyhow::anyhow!("negative rtol"));
    assert!(matches!(
        &cfg,
        TreeTNOperationError::InvalidConfiguration { .. }
    ));
    assert_eq!(
        cfg.to_string(),
        "invalid TreeTN operation configuration: negative rtol"
    );
    assert_eq!(cfg.source().unwrap().to_string(), "negative rtol");
    let cfg_ctx =
        TreeTNOperationError::from(anyhow::Error::new(cfg).context("inner")).with_context("outer");
    assert!(matches!(
        &cfg_ctx,
        TreeTNOperationError::InvalidConfiguration { .. }
    ));
    assert_eq!(
        cfg_ctx.to_string(),
        "invalid TreeTN operation configuration: outer"
    );
    assert_eq!(
        format_anyhow_error(anyhow::Error::new(cfg_ctx)),
        "invalid TreeTN operation configuration: outer: outer: inner: negative rtol"
    );
    let cfg_noted = TreeTNOperationError::from(
        anyhow::Error::new(TreeTNOperationError::invalid_configuration(
            anyhow::anyhow!("bad tol"),
        ))
        .context(TreeTNOperationError::invalid_graph(anyhow::anyhow!("note"))),
    );
    assert!(matches!(
        &cfg_noted,
        TreeTNOperationError::InvalidConfiguration { .. }
    ));
    assert_eq!(
        cfg_noted.to_string(),
        "invalid TreeTN operation configuration: invalid TreeTN graph: note"
    );
    assert_eq!(
        format_anyhow_error(anyhow::Error::new(cfg_noted)),
        "invalid TreeTN operation configuration: invalid TreeTN graph: note: invalid TreeTN \
         graph: note: invalid TreeTN operation configuration: bad tol: bad tol"
    );

    // InvalidGraph: helper, Display, with_context, From<anyhow::Error> (direct + noted + foreign).
    let graph = TreeTNOperationError::invalid_graph(anyhow::anyhow!("cycle detected"));
    assert!(matches!(&graph, TreeTNOperationError::InvalidGraph { .. }));
    assert_eq!(graph.to_string(), "invalid TreeTN graph: cycle detected");
    assert_eq!(graph.source().unwrap().to_string(), "cycle detected");
    let graph_ctx = TreeTNOperationError::from(anyhow::Error::new(graph).context("inner"))
        .with_context("outer");
    assert!(matches!(
        &graph_ctx,
        TreeTNOperationError::InvalidGraph { .. }
    ));
    assert_eq!(graph_ctx.to_string(), "invalid TreeTN graph: outer");
    assert_eq!(
        format_anyhow_error(anyhow::Error::new(graph_ctx)),
        "invalid TreeTN graph: outer: outer: inner: cycle detected"
    );
    let graph_foreign = TreeTNOperationError::from(anyhow::Error::new(ForeignWrapper(
        TreeTNOperationError::invalid_graph(anyhow::anyhow!("unknown node")),
    )));
    assert!(matches!(
        &graph_foreign,
        TreeTNOperationError::InvalidGraph { .. }
    ));
    assert_eq!(
        graph_foreign.to_string(),
        "invalid TreeTN graph: foreign wrapper: invalid TreeTN graph: unknown node"
    );

    // IndexOutOfBounds: helper, Display, with_context, From<anyhow::Error> (direct + noted).
    let oob = TreeTNOperationError::index_out_of_bounds(anyhow::anyhow!("site 5 >= 4"));
    assert!(matches!(
        &oob,
        TreeTNOperationError::IndexOutOfBounds { .. }
    ));
    assert_eq!(oob.to_string(), "index out of bounds: site 5 >= 4");
    assert_eq!(oob.source().unwrap().to_string(), "site 5 >= 4");
    let oob_ctx =
        TreeTNOperationError::from(anyhow::Error::new(oob).context("inner")).with_context("outer");
    assert!(matches!(
        &oob_ctx,
        TreeTNOperationError::IndexOutOfBounds { .. }
    ));
    assert_eq!(oob_ctx.to_string(), "index out of bounds: outer");
    assert_eq!(
        format_anyhow_error(anyhow::Error::new(oob_ctx)),
        "index out of bounds: outer: outer: inner: site 5 >= 4"
    );
    let oob_noted = TreeTNOperationError::from(
        anyhow::Error::new(TreeTNOperationError::index_out_of_bounds(anyhow::anyhow!(
            "coord 9"
        )))
        .context(TreeTNOperationError::invalid_graph(anyhow::anyhow!("note"))),
    );
    assert!(matches!(
        &oob_noted,
        TreeTNOperationError::IndexOutOfBounds { .. }
    ));
    assert_eq!(
        oob_noted.to_string(),
        "index out of bounds: invalid TreeTN graph: note"
    );
    assert_eq!(
        format_anyhow_error(anyhow::Error::new(oob_noted)),
        "index out of bounds: invalid TreeTN graph: note: invalid TreeTN graph: note: index out \
         of bounds: coord 9: coord 9"
    );

    // Operation: with_context, From<anyhow::Error> (direct + noted), From<IdxTensorError>.
    let op = TreeTNOperationError::Operation {
        source: anyhow::anyhow!("backend failed"),
    };
    assert_eq!(op.to_string(), "TreeTN operation failed: backend failed");
    let op_ctx =
        TreeTNOperationError::from(anyhow::Error::new(op).context("inner")).with_context("outer");
    assert!(matches!(&op_ctx, TreeTNOperationError::Operation { .. }));
    assert_eq!(op_ctx.to_string(), "TreeTN operation failed: outer");
    assert_eq!(
        format_anyhow_error(anyhow::Error::new(op_ctx)),
        "TreeTN operation failed: outer: outer: inner: backend failed"
    );
    let op_noted = TreeTNOperationError::from(
        anyhow::Error::new(TreeTNOperationError::Operation {
            source: anyhow::anyhow!("svd failed"),
        })
        .context(TreeTNOperationError::invalid_graph(anyhow::anyhow!("note"))),
    );
    assert!(matches!(&op_noted, TreeTNOperationError::Operation { .. }));
    assert_eq!(
        op_noted.to_string(),
        "TreeTN operation failed: invalid TreeTN graph: note"
    );
    assert_eq!(
        format_anyhow_error(anyhow::Error::new(op_noted)),
        "TreeTN operation failed: invalid TreeTN graph: note: invalid TreeTN graph: note: TreeTN \
         operation failed: svd failed: svd failed"
    );

    let idx_err =
        TreeTNOperationError::from(tensor4all_core::IdxTensorError::PayloadScalarTypeMismatch);
    assert!(matches!(&idx_err, TreeTNOperationError::Operation { .. }));
    assert_eq!(
        idx_err.to_string(),
        "TreeTN operation failed: IdxTensor payload scalar type does not match the requested type"
    );
    assert!(matches!(
        idx_err
            .source()
            .and_then(|source| source.downcast_ref::<tensor4all_core::IdxTensorError>()),
        Some(tensor4all_core::IdxTensorError::PayloadScalarTypeMismatch)
    ));
}

#[test]
fn treetn_operation_error_payload_variants_preserve_variant_context_and_source() {
    // ScalarKindMismatch
    let mismatch = crate::EvaluatedScalarKindMismatch {
        stored: "c64",
        requested: "f64",
    };
    let mismatch_err = TreeTNOperationError::from(mismatch);
    assert!(matches!(
        &mismatch_err,
        TreeTNOperationError::ScalarKindMismatch { payload, context }
            if *payload == mismatch && context.is_empty()
    ));
    assert_eq!(
        mismatch_err.to_string(),
        "cannot decode a c64 TreeTN value as f64"
    );
    assert_eq!(
        mismatch_err
            .source()
            .and_then(|source| source.downcast_ref::<crate::EvaluatedScalarKindMismatch>()),
        Some(&mismatch)
    );
    let mismatch_ctx = TreeTNOperationError::from(
        anyhow::Error::new(mismatch_err)
            .context("inner")
            .context("middle"),
    )
    .with_context("outer");
    assert!(matches!(
        &mismatch_ctx,
        TreeTNOperationError::ScalarKindMismatch { payload, context }
            if *payload == mismatch && context == "outer: middle: inner: "
    ));
    assert_eq!(
        mismatch_ctx.to_string(),
        "outer: middle: inner: cannot decode a c64 TreeTN value as f64"
    );
    assert_eq!(
        mismatch_ctx
            .source()
            .and_then(|source| source.downcast_ref::<crate::EvaluatedScalarKindMismatch>()),
        Some(&mismatch)
    );
    let mismatch_wrapped = TreeTNOperationError::from(anyhow::Error::new(ForeignWrapper(
        TreeTNOperationError::from(mismatch).with_context("kept"),
    )));
    assert!(matches!(
        &mismatch_wrapped,
        TreeTNOperationError::ScalarKindMismatch { payload, context }
            if *payload == mismatch && context == "kept: "
    ));
    assert_eq!(
        mismatch_wrapped.to_string(),
        "kept: cannot decode a c64 TreeTN value as f64"
    );

    // InvalidCandidates
    let candidate = crate::CandidateInputError::MissingSite { site: 3 };
    let candidate_err = TreeTNOperationError::from(candidate.clone());
    assert!(matches!(
        &candidate_err,
        TreeTNOperationError::InvalidCandidates { payload, context }
            if payload == &candidate && context.is_empty()
    ));
    assert_eq!(
        candidate_err.to_string(),
        "site 3 is on neither side; the two sides together must list every index of the evaluator"
    );
    assert_eq!(
        candidate_err
            .source()
            .and_then(|source| source.downcast_ref::<crate::CandidateInputError>()),
        Some(&candidate)
    );
    let candidate_ctx =
        TreeTNOperationError::from(anyhow::Error::new(candidate_err).context("inner"))
            .with_context("outer");
    assert!(matches!(
        &candidate_ctx,
        TreeTNOperationError::InvalidCandidates { payload, context }
            if payload == &candidate && context == "outer: inner: "
    ));
    assert_eq!(
        candidate_ctx.to_string(),
        "outer: inner: site 3 is on neither side; the two sides together must list every index of \
         the evaluator"
    );
    let candidate_noted = TreeTNOperationError::from(
        anyhow::Error::new(TreeTNOperationError::from(candidate.clone()).with_context("kept"))
            .context(TreeTNOperationError::invalid_graph(anyhow::anyhow!("note"))),
    );
    assert!(matches!(
        &candidate_noted,
        TreeTNOperationError::InvalidCandidates { payload, context }
            if payload == &candidate && context == "kept: "
    ));

    // FitResidualCheckFailed
    let report = crate::FitResidualReport {
        estimate: 0.05,
        tol: 0.01,
        passed: false,
    };
    let fit_err = TreeTNOperationError::FitResidualCheckFailed {
        report,
        context: String::new(),
    };
    assert_eq!(
        fit_err.to_string(),
        "fit residual check failed: probe estimate 0.05 is at or above tol 0.01"
    );
    assert!(fit_err.source().is_none());
    let fit_ctx = TreeTNOperationError::from(anyhow::Error::new(fit_err).context("inner"))
        .with_context("outer");
    assert!(matches!(
        &fit_ctx,
        TreeTNOperationError::FitResidualCheckFailed {
            report: kept_report,
            context,
        } if *kept_report == report && context == "outer: inner: "
    ));
    assert_eq!(
        fit_ctx.to_string(),
        "outer: inner: fit residual check failed: probe estimate 0.05 is at or above tol 0.01"
    );
    let fit_noted = TreeTNOperationError::from(
        anyhow::Error::new(TreeTNOperationError::FitResidualCheckFailed {
            report,
            context: "kept: ".to_string(),
        })
        .context(TreeTNOperationError::invalid_graph(anyhow::anyhow!("note"))),
    );
    assert!(matches!(
        &fit_noted,
        TreeTNOperationError::FitResidualCheckFailed {
            report: kept_report,
            context,
        } if *kept_report == report && context == "kept: "
    ));

    // ZipupBlockEntriesLimitExceeded
    let zipup_limit = TreeTNOperationError::ZipupBlockEntriesLimitExceeded {
        node: "v2".to_string(),
        entries: 128,
        max_block_entries: 64,
        context: String::new(),
    };
    assert_eq!(
        zipup_limit.to_string(),
        "exact zip-up block at node v2 has 128 entries, above max_block_entries 64"
    );
    assert!(zipup_limit.source().is_none());
    let zipup_limit_ctx =
        TreeTNOperationError::from(anyhow::Error::new(zipup_limit).context("inner"))
            .with_context("outer");
    assert!(matches!(
        &zipup_limit_ctx,
        TreeTNOperationError::ZipupBlockEntriesLimitExceeded {
            node,
            entries: 128,
            max_block_entries: 64,
            context,
        } if node == "v2" && context == "outer: inner: "
    ));
    assert_eq!(
        zipup_limit_ctx.to_string(),
        "outer: inner: exact zip-up block at node v2 has 128 entries, above max_block_entries 64"
    );
    let zipup_limit_noted = TreeTNOperationError::from(
        anyhow::Error::new(TreeTNOperationError::ZipupBlockEntriesLimitExceeded {
            node: "v2".to_string(),
            entries: 128,
            max_block_entries: 64,
            context: "kept: ".to_string(),
        })
        .context(TreeTNOperationError::invalid_graph(anyhow::anyhow!("note"))),
    );
    assert!(matches!(
        &zipup_limit_noted,
        TreeTNOperationError::ZipupBlockEntriesLimitExceeded {
            node,
            entries: 128,
            max_block_entries: 64,
            context,
        } if node == "v2" && context == "kept: "
    ));

    // ZipupBlockEntriesOverflow
    let zipup_overflow = TreeTNOperationError::ZipupBlockEntriesOverflow {
        node: "v3".to_string(),
        max_block_entries: 64,
        context: String::new(),
    };
    assert_eq!(
        zipup_overflow.to_string(),
        "exact zip-up block at node v3 has an entry count that overflows usize \
         (max_block_entries 64)"
    );
    assert!(zipup_overflow.source().is_none());
    let zipup_overflow_ctx =
        TreeTNOperationError::from(anyhow::Error::new(zipup_overflow).context("inner"))
            .with_context("outer");
    assert!(matches!(
        &zipup_overflow_ctx,
        TreeTNOperationError::ZipupBlockEntriesOverflow {
            node,
            max_block_entries: 64,
            context,
        } if node == "v3" && context == "outer: inner: "
    ));
    assert_eq!(
        zipup_overflow_ctx.to_string(),
        "outer: inner: exact zip-up block at node v3 has an entry count that overflows usize \
         (max_block_entries 64)"
    );
    let zipup_overflow_noted = TreeTNOperationError::from(
        anyhow::Error::new(TreeTNOperationError::ZipupBlockEntriesOverflow {
            node: "v3".to_string(),
            max_block_entries: 64,
            context: "kept: ".to_string(),
        })
        .context(TreeTNOperationError::invalid_graph(anyhow::anyhow!("note"))),
    );
    assert!(matches!(
        &zipup_overflow_noted,
        TreeTNOperationError::ZipupBlockEntriesOverflow {
            node,
            max_block_entries: 64,
            context,
        } if node == "v3" && context == "kept: "
    ));
}
