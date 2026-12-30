# Scale-safe pivot and argmax ordering (#1986)

## Decisions

- **Share the magnitude comparison.** Backend, core, and TensorCI scans all rank candidate values by magnitude, so the scale-aware comparison lives on the common scalar traits and each caller uses the same exceptional-value rules.
- **Keep the ordinary path's ordering.** Matrix argmax keeps its historical squared-key scan and uses a stable rescan only when the winning key is non-finite or subnormal; first-pivot search keeps the historical square-root and strict-greater comparison and checks stable magnitudes only on exceptional ties.
- **Keep neighboring operations separate.** Matrix LU already has an abnormal-range fallback. Norm sums and epsilon checks aggregate or threshold values rather than choose a maximum, so they remain unchanged.
- **Route the other maximum sites through the shared helper.** Residual pivot selection, MatrixACA's U/V scans, and TensorCI max-site and error-magnitude conversions need the same finite-range behavior.

## Verification conclusions and constraints

- Post-rebase library tests preserve ordinary tie choices and select the larger finite value for overflow, underflow, and mixed-scale cases across f32, f64, c32, and c64.
- Controlled scan timing and every measured value are recorded in the [experiment evidence](../experiments/2026-12-30-1986-argmax-scale-safe.md). Three backend baseline controls were noisy; the stable c32 `opt_first_pivot` control showed a 5.28% candidate slowdown, beyond the 3% allowance. The final measurement was not followed by another tuning pass.
- Timing covers isolated ordinary-scale scans only. It does not establish end-to-end TensorCI throughput.
