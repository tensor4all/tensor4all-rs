- `tensor4all-treetn`: `apply_linear_operator_certified_to_indices_on_session` applies an
  operator with a certified error bound on a caller-owned session (#1608). The
  `apply_linear_operator_to_indices_on_session` entry now accepts Fit, and its
  Naive, Zip-up, Fit, and SRC methods handle partial operators with spectator
  sites, including gap nodes between operator nodes, multi-site spectator
  nodes and a two-node state with one spectator.
