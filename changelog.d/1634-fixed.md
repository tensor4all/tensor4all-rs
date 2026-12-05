- `tensor4all-treetn`: `apply_structured_delta_block` now pairs structured-delta
  legs with a neighbour by full index equality (ID, tags and prime level), as
  `replaceind` and contraction do, instead of by ID alone (#1632). A neighbour
  holding a same-ID leg with a different prime level or tags no longer absorbs the
  delta and silently drops it, and a same-ID prime pair `delta(s, s')` now renames
  `s` to `s'` in the tensor that holds `s` instead of falling through to the
  accumulated-factor branches.
