- `tensor4all-partitionedtreetn`: `GroupSum::ExactUpTo { max_terms, engine, beyond }`
  picks the sum of each output projector by its number of contributions (#1864).
  A group of at most `max_terms` is summed exactly, as under `GroupSum::Exact(engine)`,
  and a larger one with `beyond`, a new `ApproximateGroupSum` (`Pairwise` or
  `FitWithPairwiseSeed`). `GroupSum::exact_up_to(max_terms, beyond)` uses
  `SumEngine::Binary`. The existing variants and the default are unchanged; an exhaustive
  `match` on `GroupSum` needs an arm for the new variant.
