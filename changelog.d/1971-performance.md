- `tensor4all-treetn`: at a node with two or more children, `TreeTNCachedEvaluator`
  contracts the first child's message once per distinct (site value, message) pair of
  an internal batch instead of once per point (#1971). On a binary tree with bond
  dimension 128, `evaluate_batched_typed` takes 0.45 to 0.74 times as long with
  `max_batch_points` from 4096 up. Its default batches are too small to gain.
