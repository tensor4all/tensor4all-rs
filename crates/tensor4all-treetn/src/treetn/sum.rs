//! Exact sums of many TreeTNs with a selectable construction method.
//!
//! [`TreeTN::exact_sum`] builds the exact sum of `N` networks as a chain of
//! binary adds (the default, and the method the summing routines of this
//! workspace use), as a balanced tree of binary adds, or as one N-ary direct
//! sum, which is much cheaper in time and is chosen explicitly with
//! [`SumEngine::Nary`] or [`SumEngine::NaryWithin`].
//!
//! [`TreeTN::pairwise_sum`] is the same pairwise reduction with the truncation
//! of the caller's choice after every add; its per-add cutoff bounds the
//! end-to-end error only through the number of adds.

use std::hash::Hash;

use tensor4all_core::{IndexLike, TensorLike};

use super::TreeTN;
use crate::error::TreeTNOperationError;
use crate::{FitOptions, FitSumResult, TruncationOptions};

/// How the exact sum of `N` tensor networks is built.
///
/// Every engine gives the same network, node tensor by node tensor, up to the
/// bond index IDs; they differ in cost.
///
/// | engine | method | time | peak memory |
/// |---|---|---|---|
/// | [`Binary`](Self::Binary) (default) | `((t0 + t1) + t2) + ...` with [`TreeTN::add`] | grows as `N^3` for terms of equal bond dimension: every add copies the partial sum | the partial sum and the next one |
/// | [`Balanced`](Self::Balanced) | the same adds on a balanced binary tree over the terms, `ceil(log2 N)` levels | one `N`-independent reduction level at a time, about `N^2` | one level of partial sums, at most `N/2` of them |
/// | [`Nary`](Self::Nary) | one [`TreeTN::add_many`] | grows as `N^2`: every element is written once | the built sum |
/// | [`NaryWithin`](Self::NaryWithin) | `Nary` when the [estimated size](ExactSum::estimated_nary_bytes) of the built sum is at most `limit_bytes`, else `Binary` | | |
///
/// Measured in tensor4all/tensor4all-rs#1107 at `R = 12` sites, bond `D = 10`,
/// `N = 64` summands, one core, before the `direct_sum` kernel of #1113: the
/// sequential add chain took 8.9 to 9.2 s, the balanced tree 0.64 to 0.66 s
/// (14x less), and the N-ary sum 0.008 to 0.011 s.
///
/// The default is `Binary`, the method the summing routines of the
/// workspace use. `Nary` is opt-in: it allocates the whole summed network at
/// once, without a size check, so it is chosen explicitly. `NaryWithin`
/// bounds that allocation and reports in [`ExactSum::used_nary`] which method
/// ran, so a slow call can be traced to the fallback.
///
/// The estimate counts the built network only. A truncation sweep run on the
/// sum afterwards needs a transient on top of it, measured in
/// tensor4all/tensor4all-rs#1107 at 0.65 to 3.8 times the built sum; leave
/// that margin in `limit_bytes` when the sum is truncated next.
///
/// Measured in tensor4all/tensor4all-rs#1107 (64 complex chains of 12 sites,
/// bond 10, one core), the add chain took 2.5 to 2.7 s and the N-ary sum
/// 0.02 to 0.04 s.
///
/// # Examples
///
/// ```
/// use tensor4all_treetn::SumEngine;
///
/// assert_eq!(SumEngine::default(), SumEngine::Binary);
/// let capped = SumEngine::NaryWithin { limit_bytes: SumEngine::DEFAULT_NARY_LIMIT_BYTES };
/// assert_eq!(capped, SumEngine::NaryWithin { limit_bytes: 256 * 1024 * 1024 });
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum SumEngine {
    /// A chain of binary adds, `((t0 + t1) + t2) + ...`.
    #[default]
    Binary,
    /// The same binary adds on a balanced tree over the terms,
    /// `ceil(log2 N)` levels deep.
    ///
    /// Same sum and more peak memory than [`Binary`](Self::Binary) at large
    /// `N`, because a level holds several partial sums at once, but far less
    /// time: the depth, not `N`, bounds how often a partial sum is copied.
    Balanced,
    /// One N-ary direct sum ([`TreeTN::add_many`]), whatever its size.
    Nary,
    /// One N-ary direct sum when its estimated size is at most
    /// `limit_bytes`, otherwise a chain of binary adds.
    NaryWithin {
        /// Largest estimated size, in bytes, of the built sum for which the
        /// N-ary method runs. [`SumEngine::DEFAULT_NARY_LIMIT_BYTES`] is a
        /// conservative choice.
        limit_bytes: usize,
    },
}

impl SumEngine {
    /// A conservative `limit_bytes` for [`SumEngine::NaryWithin`]: 256 MiB.
    ///
    /// It is the amount a library call may allocate for the built sum
    /// without being asked; raise it explicitly for larger sums.
    pub const DEFAULT_NARY_LIMIT_BYTES: usize = 256 * 1024 * 1024;
}

/// The result of [`TreeTN::exact_sum`]: the sum and how it was built.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_treetn::{SumEngine, TreeTN};
///
/// let s = DynIndex::new_dyn(2);
/// let term = TreeTN::<IdxTensor, usize>::from_tensors(
///     vec![IdxTensor::from_dense(vec![s], vec![1.0, 2.0]).unwrap()],
///     vec![0],
/// )
/// .unwrap();
/// let sum = TreeTN::exact_sum(&[&term, &term], SumEngine::Nary).unwrap();
/// assert!(sum.used_nary);
/// assert_eq!(sum.estimated_nary_bytes, 2 * 16);
/// ```
#[derive(Debug, Clone)]
pub struct ExactSum<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    /// The exact sum of the terms.
    pub network: TreeTN<T, V>,
    /// `true` when the N-ary method built the sum, `false` for the chain of
    /// binary adds.
    pub used_nary: bool,
    /// Estimated size in bytes of the N-ary sum, the quantity
    /// [`SumEngine::NaryWithin`] compares with its limit: for every node, the
    /// product of its site dimensions and of its summed bond dimensions, times
    /// 16 bytes (one `Complex64`, an upper bound for every supported scalar
    /// type). It saturates at `usize::MAX`.
    pub estimated_nary_bytes: usize,
}

impl<T, V> TreeTN<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    T::Index: Eq + Hash,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
{
    /// Estimate the size in bytes of the exact sum of `terms` without
    /// building it.
    ///
    /// This is the estimate [`TreeTN::exact_sum`] reports as
    /// [`ExactSum::estimated_nary_bytes`] and compares with the limit of
    /// [`SumEngine::NaryWithin`]: for every node, the product of its site
    /// dimensions and of its summed bond dimensions, times 16 bytes (one
    /// `Complex64`, an upper bound for every supported scalar type). Every
    /// engine builds a network of this size, so a caller can refuse a sum
    /// before any of it is allocated. The add chain of
    /// [`SumEngine::Binary`] holds two partial sums at its last add, and a
    /// truncation sweep afterwards needs a transient on top of the built sum
    /// (see [`SumEngine`]).
    ///
    /// # Arguments
    /// * `terms` - The networks to sum, as for [`TreeTN::exact_sum`].
    ///
    /// # Returns
    /// The estimated size in bytes, saturating at `usize::MAX`.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] when `terms` is empty, or when a term
    /// differs from `terms[0]` in topology, site space or scalar type.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_treetn::{SumEngine, TreeTN};
    ///
    /// let (s0, s1) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    /// let bond = DynIndex::new_dyn(1);
    /// let t0 = IdxTensor::from_dense(vec![s0, bond.clone()], vec![1.0, 2.0]).unwrap();
    /// let t1 = IdxTensor::from_dense(vec![bond, s1], vec![3.0, 4.0]).unwrap();
    /// let term = TreeTN::<IdxTensor, usize>::from_tensors(vec![t0, t1], vec![0, 1]).unwrap();
    /// let terms = [&term, &term, &term];
    ///
    /// // Summed bond 3: 2 x 3 elements at each of the two nodes, 16 bytes each.
    /// let estimate = TreeTN::estimate_exact_sum_bytes(&terms).unwrap();
    /// assert_eq!(estimate, 2 * 6 * 16);
    /// let sum = TreeTN::exact_sum(&terms, SumEngine::Binary).unwrap();
    /// assert_eq!(sum.estimated_nary_bytes, estimate);
    /// ```
    pub fn estimate_exact_sum_bytes(
        terms: &[&Self],
    ) -> std::result::Result<usize, TreeTNOperationError> {
        Self::ensure_summable(terms)?;
        estimate_nary_bytes(terms)
    }

    /// Sum `terms` exactly, building the sum with the method chosen by
    /// `engine`.
    ///
    /// # Arguments
    /// * `terms` - The networks to sum; at least one. All must share the
    ///   topology and the site index IDs of `terms[0]`, and one scalar type.
    /// * `engine` - How the sum is built; see [`SumEngine`] for the trade-off.
    ///   [`SumEngine::default`] is [`SumEngine::Binary`].
    ///
    /// # Returns
    /// The exact sum, which method built it, and the size estimate that
    /// method choice used. Nothing is truncated; a single term is returned as
    /// a clone.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] when `terms` is empty, when a term
    /// differs from `terms[0]` in topology, site space or scalar type, or when
    /// building a node tensor or the resulting network fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_treetn::{SumEngine, TreeTN};
    ///
    /// let (s0, s1) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    /// let bond = DynIndex::new_dyn(1);
    /// let t0 = IdxTensor::from_dense(vec![s0.clone(), bond.clone()], vec![1.0, 2.0]).unwrap();
    /// let t1 = IdxTensor::from_dense(vec![bond, s1.clone()], vec![3.0, 4.0]).unwrap();
    /// let term = TreeTN::<IdxTensor, usize>::from_tensors(vec![t0, t1], vec![0, 1]).unwrap();
    /// let terms = [&term, &term, &term];
    ///
    /// // Built sum: 2 x 3 at each of the two nodes, 16 bytes each.
    /// let binary = TreeTN::exact_sum(&terms, SumEngine::Binary).unwrap();
    /// let nary = TreeTN::exact_sum(&terms, SumEngine::Nary).unwrap();
    /// let capped = TreeTN::exact_sum(&terms, SumEngine::NaryWithin { limit_bytes: 100 }).unwrap();
    /// assert_eq!(nary.estimated_nary_bytes, 2 * 6 * 16);
    /// assert!(!binary.used_nary && nary.used_nary && !capped.used_nary);
    ///
    /// let expected = IdxTensor::from_dense(vec![s0, s1], vec![9.0, 18.0, 12.0, 24.0]).unwrap();
    /// for sum in [binary, nary, capped] {
    ///     assert_eq!(sum.network.link_dims(), vec![3]);
    ///     assert!(sum.network.to_dense().unwrap().distance(&expected).unwrap() < 1e-12);
    /// }
    /// ```
    pub fn exact_sum(
        terms: &[&Self],
        engine: SumEngine,
    ) -> std::result::Result<ExactSum<T, V>, TreeTNOperationError> {
        let estimated_nary_bytes = Self::estimate_exact_sum_bytes(terms)?;
        let used_nary = match engine {
            SumEngine::Binary | SumEngine::Balanced => false,
            SumEngine::Nary => true,
            SumEngine::NaryWithin { limit_bytes } => estimated_nary_bytes <= limit_bytes,
        };
        let network = if used_nary {
            Self::add_many(terms)?
        } else {
            let order = match engine {
                SumEngine::Balanced => PairwiseSumOrder::Balanced,
                _ => PairwiseSumOrder::Sequential,
            };
            reduce_in_order(terms, order, |left, right| left.add(right))?
        };
        Ok(ExactSum {
            network,
            used_nary,
            estimated_nary_bytes,
        })
    }
}

impl<V> TreeTN<tensor4all_core::IdxTensor, V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    /// Sum `terms` exactly on a caller-owned explicit
    /// [`Session`](tensor4all_tensorbackend::explicit::Session), building the
    /// sum with the method chosen by `engine`.
    ///
    /// Identical to [`Self::exact_sum`] except that every node addition and
    /// direct sum runs on `session` instead of entering the process-global
    /// execution backend.
    ///
    /// # Arguments
    ///
    /// * `terms` - The networks to sum; at least one. All must share the
    ///   topology, site indices, and scalar type of `terms[0]`.
    /// * `engine` - How the sum is built ([`SumEngine`]).
    /// * `session` - Caller-owned explicit execution session.
    ///
    /// # Returns
    ///
    /// The exact sum, whether the N-ary method ran, and the estimated byte size.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] when `terms` is empty, when a term
    /// differs from `terms[0]` in topology, site space, or scalar type, or when
    /// building a node tensor or the resulting network on `session` fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
    /// use tensor4all_treetn::{SumEngine, TreeTN};
    ///
    /// let (s0, s1) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    /// let bond = DynIndex::new_dyn(1);
    /// let t0 = IdxTensor::from_dense(vec![s0.clone(), bond.clone()], vec![1.0_f64, 2.0])?;
    /// let t1 = IdxTensor::from_dense(vec![bond, s1.clone()], vec![3.0_f64, 4.0])?;
    /// let term = TreeTN::<IdxTensor, usize>::from_tensors(vec![t0, t1], vec![0, 1])?;
    /// let mut backend = CpuBackend::with_threads(1)?;
    /// let mut session = Session::new(backend.engine_mut());
    /// let sum = TreeTN::exact_sum_on_session(&[&term, &term], SumEngine::Nary, &mut session)?;
    /// assert!(sum.used_nary);
    /// assert_eq!(sum.network.link_dims(), vec![2]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn exact_sum_on_session(
        terms: &[&Self],
        engine: SumEngine,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> std::result::Result<ExactSum<tensor4all_core::IdxTensor, V>, TreeTNOperationError> {
        let estimated_nary_bytes = Self::estimate_exact_sum_bytes(terms)?;
        let used_nary = match engine {
            SumEngine::Binary | SumEngine::Balanced => false,
            SumEngine::Nary => true,
            SumEngine::NaryWithin { limit_bytes } => estimated_nary_bytes <= limit_bytes,
        };
        let network = if used_nary {
            Self::add_many_on_session(terms, session)?
        } else {
            let order = match engine {
                SumEngine::Balanced => PairwiseSumOrder::Balanced,
                _ => PairwiseSumOrder::Sequential,
            };
            reduce_in_order(terms, order, |left, right| {
                left.add_on_session(right, session)
            })?
        };
        Ok(ExactSum {
            network,
            used_nary,
            estimated_nary_bytes,
        })
    }

    /// Sum `terms` pairwise in `order` on a caller-owned explicit
    /// [`Session`](tensor4all_tensorbackend::explicit::Session), with an
    /// optional truncation after every add.
    ///
    /// Identical to [`Self::pairwise_sum`] except that every pairwise addition
    /// and truncation sweep runs on `session` instead of entering the
    /// process-global execution backend.
    ///
    /// # Arguments
    ///
    /// * `terms` - The networks to sum; at least one. All must share the
    ///   topology, site indices, and scalar type of `terms[0]`.
    /// * `order` - [`PairwiseSumOrder::Sequential`] or
    ///   [`PairwiseSumOrder::Balanced`].
    /// * `per_add_cutoff` - Truncation after every add, or `None` for the exact
    ///   sum.
    /// * `session` - Caller-owned explicit execution session.
    ///
    /// # Returns
    ///
    /// The sum built in `order`. Nothing is truncated without `per_add_cutoff`,
    /// and a single term is returned as a clone.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] under the same validation and numerical
    /// failure conditions as [`Self::pairwise_sum`], or when an addition or
    /// truncation on `session` fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
    /// use tensor4all_treetn::{PairwiseSumOrder, PerAddCutoff, TreeTN};
    ///
    /// let s = DynIndex::new_dyn(2);
    /// let term = TreeTN::<IdxTensor, usize>::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![s], vec![1.0_f64, 2.0])?],
    ///     vec![0],
    /// )?;
    /// let mut backend = CpuBackend::with_threads(1)?;
    /// let mut session = Session::new(backend.engine_mut());
    /// let sum = TreeTN::pairwise_sum_on_session(
    ///     &[&term, &term, &term],
    ///     PairwiseSumOrder::Balanced,
    ///     Some(PerAddCutoff { center: &0, cutoff: 1e-12, max_bond_dim: None }),
    ///     &mut session,
    /// )?;
    /// assert_eq!(sum.to_dense()?.to_vec::<f64>()?, vec![3.0, 6.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn pairwise_sum_on_session(
        terms: &[&Self],
        order: PairwiseSumOrder,
        per_add_cutoff: Option<PerAddCutoff<'_, V>>,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> std::result::Result<Self, TreeTNOperationError> {
        pairwise_sum_with(
            terms,
            order,
            per_add_cutoff,
            session,
            |session, left, right| left.add_on_session(right, session),
            |session, sum, center, truncation| {
                sum.truncate_on_session([center], truncation, session)
            },
        )
    }

    /// Fit the sum against all original terms on a caller-owned explicit
    /// [`Session`](tensor4all_tensorbackend::explicit::Session), using a
    /// truncated pairwise reduction only to build the seed.
    ///
    /// Composes [`Self::pairwise_sum_on_session`] with
    /// [`crate::fit_sum_with_report_on_session`]. Identical to
    /// [`Self::fit_sum_with_pairwise_seed`] except that both the seed
    /// reduction and the variational fit sweeps run on `session` instead of
    /// entering the process-global execution backend.
    ///
    /// # Arguments
    ///
    /// * `terms` - Non-empty summands with the same named topology, full site
    ///   indices, and scalar kind, as required by [`Self::pairwise_sum_on_session`].
    /// * `order` - Sequential or balanced pairwise reduction for the seed.
    /// * `per_add` - Seed cutoff and optional seed bond cap, applied after
    ///   every add. Its `center` is also the root of the fit sweeps.
    /// * `options` - Independent fit truncation, bond cap, and sweep settings.
    /// * `session` - Caller-owned explicit execution session.
    ///
    /// # Returns
    ///
    /// The fitted network and each fit region's discarded norm in sweep order.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] under the same validation and numerical
    /// failure conditions as [`Self::fit_sum_with_pairwise_seed`], or when a
    /// session operation fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
    /// use tensor4all_treetn::{FitOptions, PairwiseSumOrder, PerAddCutoff, TreeTN};
    ///
    /// let term = TreeTN::<IdxTensor, usize>::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![DynIndex::new_dyn(2)], vec![1.0_f64, 2.0])?],
    ///     vec![0],
    /// )?;
    /// let mut backend = CpuBackend::with_threads(1)?;
    /// let mut session = Session::new(backend.engine_mut());
    /// let result = TreeTN::fit_sum_with_pairwise_seed_on_session(
    ///     &[term.clone(), term],
    ///     PairwiseSumOrder::Balanced,
    ///     PerAddCutoff { center: &0, cutoff: 1e-8, max_bond_dim: None },
    ///     FitOptions::new(1),
    ///     &mut session,
    /// )?;
    /// assert_eq!(result.network.to_dense()?.to_vec::<f64>()?, vec![2.0, 4.0]);
    /// assert!(result.truncations.is_empty());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn fit_sum_with_pairwise_seed_on_session(
        terms: &[Self],
        order: PairwiseSumOrder,
        per_add: PerAddCutoff<'_, V>,
        options: FitOptions,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> std::result::Result<FitSumResult<tensor4all_core::IdxTensor, V>, TreeTNOperationError>
    {
        super::fit::validate_fit_sum_options(&options)?;
        let refs: Vec<_> = terms.iter().collect();
        let center = per_add.center;
        let seed = Self::pairwise_sum_on_session(&refs, order, Some(per_add), session)?;
        super::fit::fit_sum_with_report_on_session(terms, &seed, center, options, session)
    }
}

impl<T, V> TreeTN<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    T::Index: Eq + Hash,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
{
    /// Sum `terms` pairwise in `order`, with an optional truncation after
    /// every add.
    ///
    /// One entry point covers both orders and both the exact and the truncating
    /// variants. With `per_add_cutoff = None` the result is exact and equals
    /// [`Self::exact_sum`] with [`SumEngine::Binary`] for
    /// [`PairwiseSumOrder::Sequential`], or with [`SumEngine::Balanced`] for
    /// [`PairwiseSumOrder::Balanced`].
    ///
    /// # Per-add cutoff, not an end-to-end bound
    ///
    /// `per_add_cutoff` is applied to **every** add, so its error accumulates
    /// over the reduction; it is not the end-to-end error the caller gets. With
    /// a relative squared discarded-weight cutoff `tau` and `R` sites, one
    /// truncation discards at most a relative error `2 (R - 1) sqrt(tau)` in the
    /// worst case (one two-site step per edge in each direction, each discarding
    /// at most `sqrt(tau)` of the current norm). Over the reduction, the
    /// relative error of the result is then bounded by
    /// `kappa ((1 + 2 (R - 1) sqrt(tau))^L - 1)`, first order
    /// `2 (R - 1) L kappa sqrt(tau)`, where `L` is the number of adds on the
    /// longest path (`N - 1` for [`PairwiseSumOrder::Sequential`],
    /// `ceil(log2 N)` for [`PairwiseSumOrder::Balanced`]) and `kappa >= 1` is the
    /// largest norm of a partial sum over the norm of the result. `kappa` is not
    /// known before the sum, so the bound is only quantitative once the caller
    /// bounds it.
    ///
    /// To reach an end-to-end relative error `eps` with the sequential chain,
    /// use `tau = eps / (2 (R - 1) (N - 1) kappa))^2`; for squared cutoffs of
    /// the same meaning as `eps` this is the `eps / ((N - 1)^2 kappa^2)` of
    /// tensor4all/tensor4all-rs#1107, first order. The balanced tree has the
    /// same bound with `L = ceil(log2 N)` in place of `N - 1`.
    ///
    /// # Arguments
    /// * `terms` - The networks to sum; at least one, as in
    ///   [`Self::exact_sum`]. `terms[0]` fixes the topology, the site indices
    ///   and the scalar type.
    /// * `order` - [`PairwiseSumOrder::Sequential`] or
    ///   [`PairwiseSumOrder::Balanced`].
    /// * `per_add_cutoff` - Truncation after every add, or `None` for the exact
    ///   sum.
    ///
    /// # Returns
    /// The sum built in `order`. Nothing is truncated without
    /// `per_add_cutoff`, and a single term is returned as a clone.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] when `terms` is empty, when a term
    /// differs from `terms[0]` in topology, site space or scalar type, when
    /// `per_add_cutoff` is invalid (a negative or non-finite cutoff, a zero
    /// bond cap, or a `center` that is not a node of `terms[0]`), or when an
    /// add or a truncation fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_treetn::{PairwiseSumOrder, PerAddCutoff, TreeTN};
    ///
    /// let s = DynIndex::new_dyn(2);
    /// let term = TreeTN::<IdxTensor, usize>::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![s], vec![1.0, 2.0]).unwrap()],
    ///     vec![0],
    /// )
    /// .unwrap();
    /// let terms = [&term, &term, &term];
    ///
    /// let chain = TreeTN::pairwise_sum(&terms, PairwiseSumOrder::Sequential, None).unwrap();
    /// let tree = TreeTN::pairwise_sum(&terms, PairwiseSumOrder::Balanced, None).unwrap();
    /// assert_eq!(chain.to_dense().unwrap().to_vec::<f64>().unwrap(), vec![3.0, 6.0]);
    /// assert!(tree.to_dense().unwrap().distance(&chain.to_dense().unwrap()).unwrap() < 1e-12);
    ///
    /// // Truncate after every add, with a per-add cutoff.
    /// let truncated = TreeTN::pairwise_sum(
    ///     &terms,
    ///     PairwiseSumOrder::Balanced,
    ///     Some(PerAddCutoff { center: &0, cutoff: 1e-12, max_bond_dim: None }),
    /// )
    /// .unwrap();
    /// assert!(truncated.to_dense().unwrap().distance(&chain.to_dense().unwrap()).unwrap() < 1e-10);
    /// ```
    pub fn pairwise_sum(
        terms: &[&Self],
        order: PairwiseSumOrder,
        per_add_cutoff: Option<PerAddCutoff<'_, V>>,
    ) -> std::result::Result<Self, TreeTNOperationError> {
        pairwise_sum_with(
            terms,
            order,
            per_add_cutoff,
            &mut (),
            |(), left, right| left.add(right),
            |(), sum, center, truncation| sum.truncate([center], truncation),
        )
    }

    /// Fit the sum against all original terms, using a truncated pairwise
    /// reduction only to build the seed.
    ///
    /// This composes [`Self::pairwise_sum`] with [`crate::fit_sum_with_report`];
    /// it does not fit the already-truncated seed as its target. It is opt-in
    /// and leaves the exact [`SumEngine`] contract unchanged.
    ///
    /// # Arguments
    /// * `terms` - Non-empty summands with the same named topology, full site
    ///   indices and scalar kind, as required by [`Self::pairwise_sum`].
    /// * `order` - Sequential or balanced pairwise reduction for the seed.
    /// * `per_add` - Seed cutoff and optional seed bond cap, applied after
    ///   every add. Its `center` is also the root of the fit sweeps.
    /// * `options` - Independent fit truncation, bond cap and sweep settings.
    ///   One sweep is a useful starting point. Supply `svd_policy` or a larger
    ///   `max_bond_dim` to let the fit grow beyond the seed's bond dimensions;
    ///   with neither it retains the seed's bond caps. Zero sweeps return the
    ///   validated seed. `initial_max_bond_dim` is unused: `per_add` caps it.
    ///
    /// # Accuracy
    /// Fitting can recover weight discarded while building the seed, but does
    /// not guarantee convergence. Regional diagnostics and the bound relative
    /// to the seed residual are documented in [`crate::fit_sum_with_report`].
    /// On the #1107 random family (`R = 12`, `N = 64`, `D = 10`, per-add
    /// cutoff `1e-8`, one SVD fit sweep with the same relative squared-tail
    /// cutoff), a regression requires the max-absolute error to be at most
    /// 10 times exact-then-truncate's error, using `epsilon * maxabs(sum)` as
    /// its roundoff floor. This is a tested family, not a bound for all inputs.
    ///
    /// # Cost and peak memory
    /// The seed costs `N - 1` truncated adds; then each full sweep performs
    /// `2 * (R - 1)` local fits, each contracting all `N` targets. For uniform
    /// chain bonds `D` and output bond `chi`, environments store
    /// `O(N R D chi)` elements, in addition to the targets, output and local
    /// workspaces. The exact engines instead build bonds `N D` and store
    /// `O(R d (N D)^2)` chain-core elements before truncating once. The
    /// pairwise seed may use smaller intermediate bonds, but the fit retains
    /// all target environments; neither lower time nor lower peak memory is
    /// guaranteed. Branching nodes depend on all incident bond dimensions.
    /// These are structural cost estimates; peak RSS of this reported fit has
    /// not been measured.
    ///
    /// # Returns
    /// The fitted network and each fit region's discarded norm in sweep order.
    /// Seed truncation losses are governed separately by [`Self::pairwise_sum`].
    ///
    /// # Errors
    /// Returns [`TreeTNOperationError`] for invalid terms, seed or fit options,
    /// an absent center, or a failure in seed construction, fitting or reporting.
    /// Fit options are validated before constructing the seed.
    ///
    /// # Examples
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_treetn::{FitOptions, PairwiseSumOrder, PerAddCutoff, TreeTN};
    /// let term = TreeTN::<IdxTensor, usize>::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![DynIndex::new_dyn(2)], vec![1.0, 2.0]).unwrap()], vec![0],
    /// ).unwrap();
    /// let result = TreeTN::fit_sum_with_pairwise_seed(
    ///     &[term.clone(), term], PairwiseSumOrder::Sequential,
    ///     PerAddCutoff { center: &0, cutoff: 1e-8, max_bond_dim: None },
    ///     FitOptions::new(1),
    /// ).unwrap();
    /// assert_eq!(result.network.to_dense().unwrap().to_vec::<f64>().unwrap(), vec![2.0, 4.0]);
    /// assert!(result.truncations.is_empty());
    /// ```
    pub fn fit_sum_with_pairwise_seed(
        terms: &[Self],
        order: PairwiseSumOrder,
        per_add: PerAddCutoff<'_, V>,
        options: FitOptions,
    ) -> std::result::Result<FitSumResult<T, V>, TreeTNOperationError> {
        super::fit::validate_fit_sum_options(&options)?;
        let refs: Vec<_> = terms.iter().collect();
        let center = per_add.center;
        let seed = Self::pairwise_sum(&refs, order, Some(per_add))?;
        super::fit::fit_sum_with_report(terms, &seed, center, options)
    }

    /// Fit the sum against all original terms, using a truncated pairwise
    /// reduction only to build the seed.
    ///
    /// Deprecated alias for [`Self::fit_sum_with_pairwise_seed`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::fit_sum_with_pairwise_seed`].
    #[deprecated(
        note = "pairwise reduction only builds the seed while the fit runs against all terms; use `TreeTN::fit_sum_with_pairwise_seed` instead"
    )]
    pub fn pairwise_sum_fit(
        terms: &[Self],
        order: PairwiseSumOrder,
        per_add: PerAddCutoff<'_, V>,
        options: FitOptions,
    ) -> std::result::Result<FitSumResult<T, V>, TreeTNOperationError> {
        Self::fit_sum_with_pairwise_seed(terms, order, per_add, options)
    }
}

/// Order in which [`TreeTN::pairwise_sum`] combines its terms.
///
/// Both orders build the same sum when nothing is truncated, node tensor by
/// node tensor, up to the bond index IDs.
///
/// # Examples
///
/// ```
/// use tensor4all_treetn::PairwiseSumOrder;
///
/// assert_eq!(PairwiseSumOrder::default(), PairwiseSumOrder::Sequential);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PairwiseSumOrder {
    /// `((t0 + t1) + t2) + ...`: one accumulator, `N - 1` adds, each add's
    /// result carried into the next one.
    #[default]
    Sequential,
    /// A balanced binary tree of adds, `ceil(log2 N)` levels, adjacent terms
    /// paired at each level and an odd term carried up unchanged.
    Balanced,
}

/// Truncation applied after every add of [`TreeTN::pairwise_sum`].
///
/// The cutoff is **per add**, not end-to-end; see
/// [`TreeTN::pairwise_sum`] for how the per-add bound accumulates over the
/// reduction and for the per-add value that reaches a given end-to-end error.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_treetn::{PairwiseSumOrder, PerAddCutoff, TreeTN};
///
/// let s = DynIndex::new_dyn(2);
/// let term = TreeTN::<IdxTensor, usize>::from_tensors(
///     vec![IdxTensor::from_dense(vec![s], vec![1.0, 2.0]).unwrap()],
///     vec![0],
/// )
/// .unwrap();
/// let per_add = PerAddCutoff { center: &0, cutoff: 1e-12, max_bond_dim: Some(4) };
/// let sum = TreeTN::pairwise_sum(&[&term, &term], PairwiseSumOrder::Balanced, Some(per_add)).unwrap();
/// assert_eq!(sum.to_dense().unwrap().to_vec::<f64>().unwrap(), vec![2.0, 4.0]);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct PerAddCutoff<'a, V> {
    /// Node every truncation sweep canonicalizes towards. It is not stored in
    /// the result.
    pub center: &'a V,
    /// Relative squared discarded-weight cutoff of one truncation, the
    /// [`TruncationRule::DiscardedTailSum`](tensor4all_core::TruncationRule)
    /// policy of [`TreeTN::truncate`]. It bounds one add, not the sum.
    pub cutoff: f64,
    /// Optional bond cap applied after every add. A cap changes the retained
    /// rank and therefore the cost, not the cutoff bound.
    pub max_bond_dim: Option<usize>,
}

impl<V> PerAddCutoff<'_, V> {
    fn validate(&self) -> std::result::Result<(), TreeTNOperationError> {
        tensor4all_core::validate_svd_truncation_options(self.max_bond_dim, Some(self.policy()))
            .map_err(|error| anyhow::anyhow!("pairwise_sum: {error}"))
            .map_err(TreeTNOperationError::from)
    }

    /// Relative squared discarded-tail budget of one truncation, the policy
    /// the bound in [`TreeTN::pairwise_sum`] is stated for.
    fn policy(&self) -> tensor4all_core::SvdTruncationPolicy {
        tensor4all_core::SvdTruncationPolicy::new(self.cutoff)
            .with_relative()
            .with_squared_values()
            .with_discarded_tail_sum()
    }

    fn truncation_options(&self) -> TruncationOptions {
        let options = TruncationOptions::default().with_svd_policy(self.policy());
        match self.max_bond_dim {
            Some(cap) => options.with_max_bond_dim(cap),
            None => options,
        }
    }
}

/// Shared validation and pairwise reduction driver for [`TreeTN::pairwise_sum`]
/// and [`TreeTN::pairwise_sum_on_session`].
fn pairwise_sum_with<T, V, C>(
    terms: &[&TreeTN<T, V>],
    order: PairwiseSumOrder,
    per_add_cutoff: Option<PerAddCutoff<'_, V>>,
    ctx: &mut C,
    mut add_fn: impl FnMut(
        &mut C,
        &TreeTN<T, V>,
        &TreeTN<T, V>,
    ) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError>,
    mut truncate_fn: impl FnMut(
        &mut C,
        TreeTN<T, V>,
        V,
        TruncationOptions,
    ) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError>,
) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    T::Index: Eq + Hash,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
{
    let first = TreeTN::ensure_summable(terms)?;
    let Some(per_add) = per_add_cutoff else {
        return reduce_in_order(terms, order, |left, right| add_fn(ctx, left, right));
    };
    per_add.validate()?;
    if first.node_index(per_add.center).is_none() {
        return Err(TreeTNOperationError::invalid_graph(anyhow::anyhow!(
            "pairwise_sum: center is not a node of the terms"
        )));
    }
    let truncation = per_add.truncation_options();
    reduce_in_order(terms, order, |left, right| {
        let sum = add_fn(ctx, left, right)?;
        truncate_fn(ctx, sum, per_add.center.clone(), truncation)
    })
}

/// Reduce `terms` pairwise in `order`, combining each pair with `combine`.
///
/// [`TreeTN::exact_sum`] and [`TreeTN::pairwise_sum`] share this reduction;
/// they differ only in `combine` (a plain add, or an add plus a truncation).
fn reduce_in_order<T, V>(
    terms: &[&TreeTN<T, V>],
    order: PairwiseSumOrder,
    mut combine: impl FnMut(
        &TreeTN<T, V>,
        &TreeTN<T, V>,
    ) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError>,
) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    T::Index: Eq + Hash,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
{
    let first = terms.first().ok_or_else(|| {
        TreeTNOperationError::invalid_configuration(anyhow::anyhow!(
            "pairwise_sum: at least one term is required"
        ))
    })?;
    match order {
        PairwiseSumOrder::Sequential => {
            let mut sum = (*first).clone();
            for term in &terms[1..] {
                sum = combine(&sum, term)?;
            }
            Ok(sum)
        }
        PairwiseSumOrder::Balanced => {
            let mut level: Vec<std::borrow::Cow<'_, TreeTN<T, V>>> = terms
                .iter()
                .map(|term| std::borrow::Cow::Borrowed(*term))
                .collect();
            while level.len() > 1 {
                let mut next = Vec::with_capacity(level.len().div_ceil(2));
                let mut pending = level.into_iter();
                while let Some(left) = pending.next() {
                    match pending.next() {
                        Some(right) => next.push(std::borrow::Cow::Owned(combine(&left, &right)?)),
                        None => next.push(left),
                    }
                }
                level = next;
            }
            level
                .pop()
                .map(std::borrow::Cow::into_owned)
                .ok_or_else(|| {
                    TreeTNOperationError::invalid_configuration(anyhow::anyhow!(
                        "pairwise_sum: at least one term is required"
                    ))
                })
        }
    }
}

/// Size in bytes, at 16 bytes per element, of the N-ary direct sum of
/// `terms`, laid out on `terms[0]`'s topology; saturating.
fn estimate_nary_bytes<T, V>(
    terms: &[&TreeTN<T, V>],
) -> std::result::Result<usize, TreeTNOperationError>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    const BYTES_PER_ELEMENT: usize = 16;
    let first = terms[0];
    let mut total = 0usize;
    for node in first.node_names() {
        let mut elements: usize = first
            .site_space(&node)
            .map(|sites| sites.iter().map(IndexLike::dim).product())
            .unwrap_or(1);
        for neighbor in first.site_index_network().neighbors(&node) {
            let mut bond = 0usize;
            for (term_position, term) in terms.iter().enumerate() {
                let dim = term
                    .edge_between(&node, &neighbor)
                    .and_then(|edge| term.bond_index(edge))
                    .map(IndexLike::dim)
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "exact_sum: no bond between {:?} and {:?} in term {term_position}",
                            node,
                            neighbor
                        )
                    })?;
                bond = bond.saturating_add(dim);
            }
            elements = elements.saturating_mul(bond);
        }
        total = total.saturating_add(elements.saturating_mul(BYTES_PER_ELEMENT));
    }
    Ok(total)
}

#[cfg(test)]
mod tests;
