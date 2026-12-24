- `tensor4all-treetn`: `ResidualCheck::RandomProbe` draws the same probe state
  for the same network and seed whatever its index ids (#1868). A node's site
  indices were ordered by their `Debug` text, whose first field is the random
  id, so a node with two or more site indices could give another estimate,
  and another `converged`, each time the same system was rebuilt. They now
  take the order of the node tensor's legs.
