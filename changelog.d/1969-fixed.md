- `tensor4all-treetn`: adaptive SRC (`SrcOptions::adaptive`) no longer stops an edge
  because one probe column was dropped as dependent, and its basis stays orthogonal
  if new probe columns are nearly dependent on each other (#1968). Before, the result
  could miss `rtol` by many orders of magnitude, or grow in norm. Where that happened,
  bonds and run time are now larger. Fixed-rank SRC is unchanged.
