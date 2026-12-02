# Scalar-prefactor patches in partitioned contraction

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
- Pairs where both operands have `max_bond_dim() > 1` bypass this path completely
  and remain bit-identical to the existing contraction path.
- Because scalar-prefactor patches remain ordinary `SubDomainTreeTN` values,
  `add`, `add_truncated`, `truncate`, and `refine_to` operate on them via standard
  `TreeTN` operations; this contract is documented in rustdoc.
- Rejected adding a dedicated prefactor patch enum variant or new public constructor
  for Step 1, following the maintainer decision in #1410. Implicit-identity few-site
  patches remain Step 2 in a separate follow-up PR.

## Verification conclusions and constraints
- Unit tests verify `f64`, `f32`, `Complex64`, `Complex32` (including complex-scalar
  with real-valued patch and real-scalar with complex-valued patch), both operand
  orders, `contract`, `contract_selected`, `contract_on_lanes`, and
  `contract_selected_on_lanes`, two-prefactor composition, non-identity unit-bond
  fallback, bit-identical `D > 1` pairs, mixed-sum single truncation, `add`,
  `add_truncated`, `truncate`, and `refine_to`.
- Host-slice inspection via `IdxTensor::with_dense_host_slice` avoids entering the
  process-global execution backend on explicit-session lane paths.
- Step 1 covers all-site scalar-times-identity patches only; few-site operators that
  are identity on most sites and non-identity on a subset are deferred to Step 2.
