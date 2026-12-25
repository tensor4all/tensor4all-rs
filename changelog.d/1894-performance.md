- `tensor4all-treetn`: `TreeTN::truncate` takes the SVD of the bond matrix instead of
  the two-site block (#1892). Bond dimensions and errors are unchanged in the measured
  cases; the tensors differ by rounding. Truncating three comb trees with bonds up to
  595 is 1.6 to 1.7 times faster (release, 8 threads).
