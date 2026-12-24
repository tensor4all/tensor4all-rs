- `tensor4all-treetn`: `SrcOptions::with_error_check` measures the error of an SRC
  result from its lost norm and returns `TreeTNOperationError::SrcErrorAboveLimit`
  when it is above a limit (#1875). `SrcErrorCheck::given` takes the norm of the
  exact product from the caller and costs almost nothing; `SrcErrorCheck::computed`
  needs one more contraction of the network. The check is off by default.
  `tensor4all-itensorlike` exports the same types.
