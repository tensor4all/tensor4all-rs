- Update tenferro and Hataori to include the small-autodiff compiler latency fixes.
  The tenferro-backed full-pivot LU functions now factor rectangular input with
  `k = min(m, n)`, `P` of shape `m x m`, `L` of shape `m x k`, `U` of shape
  `k x n`, and `Q` of shape `n x n`, satisfying `P A Qᵀ = L U`. The capped
  colmat LU and full-pivot solve still require square input.
