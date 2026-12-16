- `tensor4all-core`: `TensorIndex` and `TensorVectorSpace` no longer declare `type Error`; it
  moves to their new common supertrait `TensorErrorType` (#1834), and `TensorVectorSpace` no
  longer requires `TensorIndex`. Breaking for downstream implementations in 0.3.0: move the
  `type Error = ...;` line into `impl TensorErrorType for X { type Error = ...; }`. `X::Error`
  is unchanged; `<X as TensorIndex>::Error` becomes `<X as TensorErrorType>::Error`. A
  Krylov-only vector type implements `TensorErrorType` and `TensorVectorSpace` without index
  operations.
