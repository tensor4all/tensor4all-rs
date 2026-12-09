- `tensor4all-partitionedtreetn`: multi-lane `*_on_lanes` dispatchers now
  schedule independent work items longest-processing-time-first (LPT) by
  descending operand `max_bond_dim` (with total logical tensor parameter count
  as fallback and canonical key as deterministic tie-breaker) to reduce
  straggler tails while keeping single-lane execution, canonical output
  assembly, and first-error ordering unchanged.
