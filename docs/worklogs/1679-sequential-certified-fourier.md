# Sequential certified Fourier application

## Decisions

- Apply the normalized multi-axis Fourier product as ordered one-axis operators
  to each leaf, retaining the state topology. The certified product scheduler
  (`schedule_merge_refine_certified_product`) owns each leaf's allowance and
  propagates per-factor error bounds through later passes instead of relying on
  an unchecked caller unitarity promise.
- Compute a certified upper bound $M_k \ge \|A_k\|_2$ once per constructed axis
  operator: check $\|A_k\|_F$ first (returning immediately if $\le 1$), and
  otherwise contract exact $A_k^H A_k - \alpha I$ with
  $\alpha = \|A_k\|_F^2 / N$ when within the defect memory budget (512 MiB or the
  caller limit), taking
  $\min(\|A_k\|_F, \sqrt{\alpha + \|A_k^H A_k - \alpha I\|_F})$ plus a
  `1e-11` floating-point roundoff margin, falling back to $\|A_k\|_F$ when
  larger.
- Propagate earlier pass errors through suffix weights
  $W_k = \prod_{j > k} M_j$. At each pass, divide the remaining leaf budget in
  final-output units equally across remaining passes, scale the local budget
  down by $W_k$ with conservative ULP rounding, and charge
  $\sum_k W_k e_k$ per leaf.
- Preserve `preimage.reference_scale()` when `SubsetOperatorOptions::unitary`
  is true (matching fused `patched_fourier_transform` tolerances), and scale by
  $\prod_k M_k$ when false. When per-axis defect bounding exceeds the 512 MiB
  budget or amplification makes a pass budget unreachable, fall back to the
  single fused operator rather than publishing a loose or unreachable sequential
  certificate.

- Pre-bind each per-axis factor operator's site indices once before the leaf
  loop in `prepare_certified_product_images_on_session`.
- Replace the forward sweep's two full dense SVDs (`full_rank` +
  `factorize`) in `certified_sweep` with a single `svd_with_rank` pass
  (`factorize_svd_with_rank_on_session`), keeping a fallback retry loop if a
  rounding retry would exceed `share`, and route compact structured-delta gap
  contractions in `SessionViewLeaves::site_block` through
  `apply_structured_delta_block` when no single-to-double precision promotion
  is needed.
- Analysis of the remaining `step_y` cost: after the first Fourier axis
  transform (`step_x`), intermediate bond dimensions grow before the second
  pass (`step_y`), and ~70–85% of `certified_sweep` time sits in the backward
  exact QR pass (`tenferro::Session::qr`, which materializes both `Q` and `R`).
  Eliminating the redundant second forward SVD reduced per-sweep forward SVD
  work (`R = 14`: `7.486s -> 7.292s`; `R = 20`: `9.288s -> 9.032s`); further
  large reductions in `step_y` would require R-only QR / rank-revealing QR
  support in the `tenferro` backend rather than TT-layer changes.

## Verification conclusions and constraints

- Unit and dense-reference regression tests verify exact unitarity, scaled
  unitaries ($3.5 U$), dense non-unitary operators with $\|A\|_2 > 1$, zero and
  contractive factors, defect-memory fallback, aggressively compressed Fourier
  operators (`k = 2, max_bond_dim = 1` and `k = 6, max_bond_dim = 3`) in 2D and
  3D with `MergePolicy::Exact` and `MergePolicy::Tolerance`, and fused fallback.
- Release-mode measurements (`cargo run --release --example patched_fourier_large --features partitioned`):
  - 2D interleaved `R = 10`, `certified(0.5)`: fused `287.670s` vs sequential
    `3.453s` (`83.3×` speedup, `frontend-only` sequential `3.469s`, peak RSS
    `0.1 GiB`), `sample_error = 2.556e-9 <= bound = 1.026e-6`, paired peak RSS
    `2.2 GiB`.
  - 2D interleaved `R = 14`, `certified(0.5)`: sequential `7.292s` (improved
    from `7.486s`), `sample_error = 8.444e-11 <= bound = 1.072e-6`, peak RSS
    `0.1 GiB`.
  - 2D interleaved `R = 20`, `certified(0.5)`: sequential `9.032s` (improved
    from `9.288s`), `sample_error = 1.420e-11 <= bound = 1.117e-6`, peak RSS
    `0.2 GiB`.
