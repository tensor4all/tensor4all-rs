# Scalar-prefactor and implicit-identity patches in partitioned contraction

## Decisions
- Implemented Step 1 of #1410 with no new patch kind and no new public API surface:
  when a unit-bond `SubDomainTreeTN` operand in `contract`, `contract_selected`,
  `contract_on_lanes`, or `contract_selected_on_lanes` acts as a scalar multiple of
  the identity on the other operand, its per-node scalar factors are multiplied into
  one scalar and applied to a single tensor of the other operand via `TreeTN::scale_mut`
  (or `TreeTN::scale_mut_on_session` on lanes). On single-site nodes `s_in` is renamed to
  `s_out` in place (avoiding per-node bond transposes); on multi-site nodes `s_out` is
  placed in `contract_local_exact`'s surviving-site order so `node_site_indices` and
  `PatchOrderKey` match `contract_local_exact` for both operand orders.
- Contracting two scalar-prefactor operands scales one by the other's scalar,
  producing a unit-bond scalar-prefactor patch whose scalar is their product.
- Pairs where both operands are full patches with `max_bond_dim() > 1` bypass the
  fast paths completely and remain bit-identical to the existing contraction path.
- Implemented Step 2 of #1410 on `SubDomainTreeTN` with no new patch enum variant
  and no dropped nodes: every node and edge stays in `data` so `TreeTN` remains
  a connected tree and `ensure_same_topology` holds unchanged.
- Implicit-identity nodes store a 1-element site-free scalar `1` tensor with bond
  dimension 1, tracked via `Option<BTreeSet<V>>` on `SubDomainTreeTN` so fast
  paths never re-read or materialize implicit tensors.
- Public API surface is kept minimal: `SubDomainTreeTN::with_implicit_identity_nodes`,
  `SubDomainTreeTN::has_implicit_identity_nodes`, and
  `SubDomainTreeTN::is_implicit_identity`. `validate_invariants` verifies that
  every implicit-identity node exists in `data` and holds a 1-element site-free
  dense scalar `1` tensor with bond dimension 1.
- Fast-path contraction in `contract`, `contract_selected`, `contract_on_lanes`,
  and `contract_selected_on_lanes` dispatches on the presence of implicit-identity
  nodes (not `max_bond_dim() == 1`, supporting explicit subsets with bond dim > 1
  and disconnected explicit supports), freshening right-hand internal bond IDs
  to avoid self-contraction collisions and applying `options` truncation whenever
  both operands have `max_bond_dim() > 1`.
- Corrigendum and targeted truncation (2026-12-06, PR #1653): the
  implicit-identity contraction path contracts touched nodes exactly and does
  not consult `ContractionOptions::method`; the rustdocs on
  `SubDomainTreeTN::contract` and `PartitionedContractionOptions` were corrected
  to state this explicitly. Instead of a whole-tree `truncate_mut` sweep,
  contracting a full state with an implicit-identity operand now runs one QR
  pass over the minimal connected hull of the existing unitary canonical region
  and the touched region, followed by a two-site `LocalUpdateSweepPlan` /
  `apply_local_update_sweep` truncation sweep (`TruncateUpdater` /
  `SessionTruncateUpdater`) restricted strictly to the touched edges under
  `max_bond_dim` / `svd_policy`, leaving untouched nodes outside that hull
  byte-identical to the input state. PR #1653 covers skipping untouched nodes in
  truncation plus the rustdoc corrigendum, while in-contraction compression
  (bounding the product bond during touched-region contraction) stays open for
  a follow-up issue.

  Refs tensor4all/tensor4all-rs#1649
- On explicit-session lanes, a single shared `admits_on_session` helper checks
  all target node tensors and all explicit prefactor tensors, skipping implicit
  nodes and falling back cleanly to the exact session path when admission returns
  `false`.
- Total operations (`add`/`axpby` of two implicit-identity patches over the minimal
  connected Steiner subtree spanning the union of explicit supports, `truncate` on
  explicit connected components only, `refine_to`, `restrict`, `conj`, `scale`,
  and their `_on_lanes` variants) preserve implicit-identity metadata without
  materializing implicit nodes on lanes.
- Refused operations (`add`/`axpby` of an implicit-identity patch with a full
  patch, `to_dense`, `to_treetn`, `norm`, `norm_squared`, `patch_norms`,
  `patch_distances`, `inner`, `evaluate_batched`, and their `_on_lanes` variants)
  return `PartitionedTreeTNError::ImplicitIdentityUnsupported` without fabricating
  missing site dimensions.
- Two implicit-identity operands compose to an implicit-identity output whose
  implicit set is the intersection of the two operands' implicit sets.

## Verification conclusions and constraints
- Host-slice inspection via `IdxTensor::with_dense_host_slice` and
  `IdxTensor::from_dense_compact` avoid entering the process-global execution
  backend on explicit-session lane paths.
- Multi-node real partitions scaled by a complex scalar preserve the existing
  `DTypeMismatch` contract; all-implicit patches scaled or summed to a scalar
  `c != 1` promote node 0 to an explicit 0-site scalar `[c]` node so its factor
  is never dropped on subsequent contractions.
