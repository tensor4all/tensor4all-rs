- `tensor4all-treetn`: `truncate`, `truncate_in` and `truncate_on_session` no
  longer sweep edges that the recorded unitary gauge already covers (#1879). A
  network that is already canonical at the requested center goes straight to the
  SVD sweep, and another center needs only the path to it. Networks without a
  usable gauge are still swept in full. `TreeTN::adopt_into_in` now keeps the
  recorded gauge, and leaves the network unchanged when it fails.
