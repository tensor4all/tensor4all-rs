- `tensor4all-core`, `tensor4all-treetn`: session operations read contiguous
  dense host operands in place instead of copying them first, and adaptive SRC
  takes a range of cached probe columns in one operation instead of one per
  column (#1883). Results are unchanged.
