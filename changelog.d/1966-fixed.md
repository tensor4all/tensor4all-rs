- `tensor4all-treetn`: fixed-rank SRC (`SrcOptions::fixed()`) limits each bond to
  the physical output dimension on both sides of its cut (#1965). It could return
  a larger, redundant bond next to a small output space, for example 12 next to a
  single two-level site. Adaptive SRC is unchanged.
