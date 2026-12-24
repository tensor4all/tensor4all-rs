- `tensor4all-core`: `TensorConstructionLike::index_select` selects several
  positions along one index in one operation (#1883). The default selects and
  stacks one position at a time; override it where they can be copied together.
