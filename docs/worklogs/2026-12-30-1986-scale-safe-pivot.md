# Scale-safe pivot and argmax ordering (#1986)

## Decisions

- **Share the magnitude comparison.** Backend, core, and TensorCI scans all rank candidate values by magnitude, so the scale-aware comparison lives on the common scalar traits and each caller uses the same exceptional-value rules.
- **Keep the ordinary path's ordering.** Matrix argmax and core scans use squared keys only when both keys are finite and normal; exceptional pairs use stable magnitudes, with NaN candidates still unable to replace the current value. First-pivot search keeps its historical square-root and strict-greater ordinary loop, moving exceptional-scale scans to a cold helper.
- **Keep neighboring operations separate.** Matrix LU already has an abnormal-range fallback. Norm sums and epsilon checks aggregate or threshold values rather than choose a maximum, so they remain unchanged.
- **Route the other maximum sites through the shared helper.** Residual pivot selection, MatrixACA's U/V scans, and TensorCI max-site and error-magnitude conversions need the same finite-range behavior.

## Verification conclusions and constraints

- Post-review library tests preserve ordinary tie choices and select the larger finite value for overflow, underflow, mixed-scale, and unequal subnormal-key cases across f32, f64, c32, and c64. The optimizer stops after a sweep with no pivot replacement, and caches the best callback value.
- Controlled scan timing and every measured value are recorded in the [experiment evidence](../experiments/2026-12-30-1986-argmax-scale-safe.md). The pre-review c32 `opt_first_pivot` result was +5.28%; after the review fix, one run under the unchanged protocol measured +0.17% with a stable control. Three backend controls were noisy. No code was changed after the review-fix measurement.
- Timing covers isolated ordinary-scale scans only. It does not establish end-to-end TensorCI throughput.
