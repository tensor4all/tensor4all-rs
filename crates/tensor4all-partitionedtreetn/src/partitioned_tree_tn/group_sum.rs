//! Group sums chosen by the number of contributions (#1864).

use tensor4all_treetn::{PairwiseSumOrder, SumEngine};

use super::GroupSum;

/// An approximate group sum: the sum [`GroupSum::ExactUpTo`] uses for a group
/// with more than `max_terms` contributions.
///
/// Its variants sum as the [`GroupSum`] variants of the same name.
///
/// # Examples
///
/// ```
/// use tensor4all_partitionedtreetn::{ApproximateGroupSum, GroupSum, PairwiseSumOrder};
///
/// let fit = ApproximateGroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Balanced);
/// assert_eq!(
///     GroupSum::from(fit),
///     GroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Balanced)
/// );
/// let pairwise = ApproximateGroupSum::Pairwise {
///     order: PairwiseSumOrder::Sequential,
/// };
/// assert_eq!(
///     GroupSum::from(pairwise),
///     GroupSum::Pairwise {
///         order: PairwiseSumOrder::Sequential,
///     }
/// );
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApproximateGroupSum {
    /// As [`GroupSum::Pairwise`].
    Pairwise {
        /// Reduction order (`Sequential` or `Balanced`).
        order: PairwiseSumOrder,
    },
    /// As [`GroupSum::FitWithPairwiseSeed`].
    FitWithPairwiseSeed {
        /// Reduction order for the initial pairwise seed.
        order: PairwiseSumOrder,
        /// Number of full fit sweeps (default: `1` via
        /// [`Self::fit_with_pairwise_seed`]).
        sweeps: usize,
    },
}

impl ApproximateGroupSum {
    /// Pairwise seed in `order` followed by one variational fit sweep
    /// (`sweeps = 1`), as [`GroupSum::fit_with_pairwise_seed`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_partitionedtreetn::{ApproximateGroupSum, PairwiseSumOrder};
    ///
    /// assert_eq!(
    ///     ApproximateGroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Sequential),
    ///     ApproximateGroupSum::FitWithPairwiseSeed {
    ///         order: PairwiseSumOrder::Sequential,
    ///         sweeps: 1,
    ///     }
    /// );
    /// ```
    #[must_use]
    pub const fn fit_with_pairwise_seed(order: PairwiseSumOrder) -> Self {
        Self::FitWithPairwiseSeed { order, sweeps: 1 }
    }
}

impl From<ApproximateGroupSum> for GroupSum {
    fn from(approximate: ApproximateGroupSum) -> Self {
        match approximate {
            ApproximateGroupSum::Pairwise { order } => Self::Pairwise { order },
            ApproximateGroupSum::FitWithPairwiseSeed { order, sweeps } => {
                Self::FitWithPairwiseSeed { order, sweeps }
            }
        }
    }
}

/// The sum of one group: [`GroupSum`] resolved for the group's number of
/// contributions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GroupSumMethod {
    /// Exact sum with this engine, then one truncation.
    Exact(SumEngine),
    /// Approximate sum.
    Approximate(ApproximateGroupSum),
}

impl GroupSum {
    /// Exact sum with [`SumEngine::Binary`] for a group of at most
    /// `max_terms` contributions; `beyond` for a larger group.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_partitionedtreetn::{
    ///     ApproximateGroupSum, GroupSum, PairwiseSumOrder, SumEngine,
    /// };
    ///
    /// let beyond = ApproximateGroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Balanced);
    /// assert_eq!(
    ///     GroupSum::exact_up_to(4, beyond),
    ///     GroupSum::ExactUpTo {
    ///         max_terms: 4,
    ///         engine: SumEngine::Binary,
    ///         beyond,
    ///     }
    /// );
    /// ```
    #[must_use]
    pub const fn exact_up_to(max_terms: usize, beyond: ApproximateGroupSum) -> Self {
        Self::ExactUpTo {
            max_terms,
            engine: SumEngine::Binary,
            beyond,
        }
    }

    /// The sum of a group of `terms` contributions.
    pub(crate) fn method_for(self, terms: usize) -> GroupSumMethod {
        match self {
            Self::Exact(engine) => GroupSumMethod::Exact(engine),
            Self::Pairwise { order } => {
                GroupSumMethod::Approximate(ApproximateGroupSum::Pairwise { order })
            }
            Self::FitWithPairwiseSeed { order, sweeps } => {
                GroupSumMethod::Approximate(ApproximateGroupSum::FitWithPairwiseSeed {
                    order,
                    sweeps,
                })
            }
            Self::ExactUpTo {
                max_terms,
                engine,
                beyond,
            } => {
                if terms <= max_terms {
                    GroupSumMethod::Exact(engine)
                } else {
                    GroupSumMethod::Approximate(beyond)
                }
            }
        }
    }
}
