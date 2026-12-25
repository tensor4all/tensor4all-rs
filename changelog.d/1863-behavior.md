- `tensor4all-treetn`: `contract_fit_from_initial` now refuses a start whose
  site indices on some node differ from the contraction's output site indices
  there, and brings the start to unitary canonical form at `center` before the
  sweeps (#1863). Before, it checked only the topology and accepted such a start
  without an error, and with `convergence_tol` set it failed on a start that
  was not already canonical at `center`. The canonicalization changes only the
  gauge of the start; with zero sweeps the start is still returned as given.
