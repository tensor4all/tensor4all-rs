# Parallel level-zero merge-refine applications

## Decisions

- Run independent leaf applications on caller-owned serial CPU lanes and keep
  later merge-refine levels on one lane. Assemble outputs and errors in the same
  canonical order as the serial schedule.
- Preserve the certified product's conservative remainder accounting: each
  leaf is initially computed at its nominal share, then a leaf is reapplied if
  serial accounting narrows its share. A single lane delegates to the serial
  implementation.
- Bound simultaneous leaf applications with an optional caller-selected cap.
  The certified memory limit is per leaf; it does not bound retained tensors or
  aggregate workspace. Exact and measured application have no certified memory
  bound. The existing uniform scheduler uses the same cap for its leaf stage
  because it embeds the same options type; its later butterfly stages retain
  their existing scheduling.
- The shared schedule keeps preflight, budget planning, and the serial finish
  together; the lane entry and executor routing live in a separate module.
  The remaining growth in `schedule.rs` comes from joining those phases around
  one prepared state, so both execution routes use the same trajectory.

## Verification conclusions and constraints

- Regression tests cover bitwise tensor and report parity across 1, 2 and 4
  lanes for exact, measured and certified applications, including the sequential
  two-axis certified product, plus concurrency caps and resource errors.
- The [scaling experiment](../experiments/issue-1680/results.md) isolates the
  leaf phase on two small synthetic two-axis inputs; it is not an end-to-end
  Fermi-surface benchmark. Later levels remain serial.
