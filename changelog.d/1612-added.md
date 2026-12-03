- `tensor4all-tensorbackend`: `contract_structured(payloads, plan, exec)`, with `StructuredLayout`,
  `StructuredContractionPlan`, `CompactPayload` and `StructuredContractionError`, is the single
  structured (diagonal / copy-tensor) contraction (#1612). It validates every payload's shape against
  the plan and runs on the caller's engine. `tensor4all-core` runs its compact contractions through it;
  results are unchanged bit for bit.
