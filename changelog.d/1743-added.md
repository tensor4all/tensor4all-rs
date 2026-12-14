- `tensor4all-partitionedtreetn`: `PartitionedTreeTN::conj_on_session`, the
  `Session` counterpart of `conj_on_lanes`: patches run one after another on the
  caller-held `Session` (each tensor conjugated with
  `tensor4all_core::conj_on_session`, implicit-identity patches through the
  shared private path), so a lane item can conjugate on the session it was handed
  without entering the process-global backend. The result equals `conj`'s.
