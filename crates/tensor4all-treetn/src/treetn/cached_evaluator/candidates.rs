//! Candidate-matrix evaluation across one tree edge (#1481).

use super::*;
use tensor4all_core::MultiIndex;

/// One side of a candidate matrix: a set of sites and the candidates on them.
///
/// `sites` are positions in the evaluator's index list (the `indices` given to
/// [`TreeTNCachedEvaluator::new`]), in any order but each at most once.
/// Candidate `c` assigns `candidates[c][k]` to site `sites[k]`, so every
/// candidate has `sites.len()` values. This is the form TreeTCI holds for the
/// two sides of an edge (a subtree key and its `MultiIndex` candidates), so it
/// is passed without a copy.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_treetn::{
///     CachedEvaluatorOptions, CandidateEntries, CandidateSide, TreeTN, TreeTNCachedEvaluator,
/// };
///
/// // f(a, b) = u[a] * w[b]; the index list is [b, a], so `a` is site 1.
/// let a = DynIndex::new_dyn(2);
/// let b = DynIndex::new_dyn(2);
/// let bond = DynIndex::new_dyn(1);
/// let u = IdxTensor::from_dense(vec![a.clone(), bond.clone()], vec![1.0_f64, 2.0])?;
/// let w = IdxTensor::from_dense(vec![bond, b.clone()], vec![3.0_f64, 10.0])?;
/// let tree = TreeTN::from_tensors(vec![u, w], vec![0usize, 1])?;
/// let mut evaluator =
///     TreeTNCachedEvaluator::new(&tree, &[b, a], CachedEvaluatorOptions::default())?;
///
/// // Candidate values follow `sites`: the left side is site 1 (`a`).
/// let a_values = vec![vec![1]];
/// let b_values = vec![vec![0], vec![1]];
/// let left = CandidateSide { sites: &[1], candidates: &a_values };
/// let right = CandidateSide { sites: &[0], candidates: &b_values };
/// let values = evaluator.evaluate_candidates_typed::<f64>(left, right, CandidateEntries::All)?;
/// assert_eq!(values, vec![2.0 * 3.0, 2.0 * 10.0]);
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct CandidateSide<'a> {
    /// Positions in the evaluator's index list of the sites on this side.
    pub sites: &'a [usize],
    /// One multi-index per candidate, its values in `sites` order.
    pub candidates: &'a [MultiIndex],
}

/// Which entries of a candidate matrix to evaluate.
///
/// Non-exhaustive so later selections can be added without breaking callers.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_treetn::{
///     CachedEvaluatorOptions, CandidateEntries, CandidateSide, TreeTN, TreeTNCachedEvaluator,
/// };
///
/// // f(a, b) = u[a] * w[b] on two nodes.
/// let a = DynIndex::new_dyn(3);
/// let b = DynIndex::new_dyn(2);
/// let bond = DynIndex::new_dyn(1);
/// let u = IdxTensor::from_dense(vec![a.clone(), bond.clone()], vec![1.0_f64, 2.0, 3.0])?;
/// let w = IdxTensor::from_dense(vec![bond, b.clone()], vec![1.0_f64, 10.0])?;
/// let tree = TreeTN::from_tensors(vec![u, w], vec![0usize, 1])?;
/// let mut evaluator =
///     TreeTNCachedEvaluator::new(&tree, &[a, b], CachedEvaluatorOptions::default())?;
/// let a_values = vec![vec![0], vec![1], vec![2]];
/// let b_values = vec![vec![0], vec![1]];
/// let left = CandidateSide { sites: &[0], candidates: &a_values };
/// let right = CandidateSide { sites: &[1], candidates: &b_values };
///
/// // `All`: the 3 x 2 matrix, column-major, left fastest.
/// let all = evaluator.evaluate_candidates_typed::<f64>(left, right, CandidateEntries::All)?;
/// assert_eq!(all, vec![1.0, 2.0, 3.0, 10.0, 20.0, 30.0]);
///
/// // `Pairs`: a memo's misses, in the order given.
/// let misses = [(2, 1), (0, 0), (2, 1)];
/// let some =
///     evaluator.evaluate_candidates_typed::<f64>(left, right, CandidateEntries::Pairs(&misses))?;
/// assert_eq!(some, vec![30.0, 1.0, 30.0]);
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum CandidateEntries<'a> {
    /// The full `n_left x n_right` matrix, column-major with the left
    /// candidate varying fastest: entry `(i, j)` is at `i + n_left * j`.
    All,
    /// Only these `(left, right)` candidate pairs (a memo's misses, say), in
    /// the given order. Repeated pairs are allowed and answered each time.
    Pairs(&'a [(usize, usize)]),
}

/// Why a candidate-matrix request was rejected before any contraction.
///
/// Reported inside [`TreeTNOperationError::InvalidCandidates`] by
/// [`TreeTNCachedEvaluator::evaluate_candidates_typed`]. Each variant names
/// one failure and its remedy. `side` is `"left"` or `"right"`; `candidate`
/// is a position in that side's `candidates`.
///
/// # Examples
///
/// ```
/// use tensor4all_treetn::CandidateInputError;
///
/// let error = CandidateInputError::MissingSite { site: 3 };
/// assert!(error.to_string().contains("site 3"));
/// ```
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum CandidateInputError {
    /// A site position is not a position in the evaluator's index list.
    ///
    /// Remedy: pass positions `0..n_indices` into the index list given to
    /// [`TreeTNCachedEvaluator::new`], not site or node labels.
    #[error(
        "{side} site {site} is out of range for an evaluator of {n_indices} indices; \
         sites are positions in the evaluator's index list"
    )]
    SiteOutOfRange {
        /// `"left"` or `"right"`.
        side: &'static str,
        /// The offending position.
        site: usize,
        /// Length of the evaluator's index list.
        n_indices: usize,
    },
    /// A site is listed twice, on one side or on both.
    ///
    /// Remedy: give every site to exactly one side, once.
    #[error("site {site} is listed more than once; give every site to exactly one side, once")]
    DuplicateSite {
        /// The repeated position.
        site: usize,
    },
    /// A site of the evaluator is on neither side.
    ///
    /// Remedy: the two sides together must list every index of the evaluator.
    #[error(
        "site {site} is on neither side; the two sides together must list every index of \
         the evaluator"
    )]
    MissingSite {
        /// The first position missing from both sides.
        site: usize,
    },
    /// The two site sets cover the evaluator, but no tree edge separates them.
    ///
    /// Remedy: the left sites must be exactly the sites on one side of one
    /// edge of the tree (the sites of a subtree hanging from that edge).
    #[error(
        "no edge of the tree separates the left sites from the right sites; the left sites \
         must be exactly the sites on one side of one edge"
    )]
    NotAnEdgeSplit,
    /// A candidate does not have one value per site of its side.
    ///
    /// Remedy: give each candidate exactly `sites.len()` values, in `sites`
    /// order.
    #[error(
        "{side} candidate {candidate} has {len} values but its side has {expected} sites; \
         give one value per site, in sites order"
    )]
    CandidateLength {
        /// `"left"` or `"right"`.
        side: &'static str,
        /// Position of the candidate in its side.
        candidate: usize,
        /// Number of values it has.
        len: usize,
        /// Number of sites on its side.
        expected: usize,
    },
    /// A candidate value is at or above the dimension of its site.
    ///
    /// Remedy: values must lie in `0..dim` of the site's index.
    #[error(
        "{side} candidate {candidate} has value {value} at site {site} of dimension {dim}; \
         values must lie in 0..dim"
    )]
    CandidateValueOutOfRange {
        /// `"left"` or `"right"`.
        side: &'static str,
        /// Position of the candidate in its side.
        candidate: usize,
        /// Position of the site in the evaluator's index list.
        site: usize,
        /// The offending value.
        value: usize,
        /// Dimension of the site's index.
        dim: usize,
    },
    /// A requested pair names a candidate that does not exist.
    ///
    /// Remedy: pair indices are positions in the two sides' `candidates`,
    /// below `n_left` and `n_right`.
    #[error(
        "pair {pair} is ({left}, {right}) but the sides have {n_left} left and {n_right} right \
         candidates; pair indices are positions in the two candidate lists"
    )]
    PairOutOfRange {
        /// Position of the pair in the request.
        pair: usize,
        /// Its left candidate.
        left: usize,
        /// Its right candidate.
        right: usize,
        /// Number of left candidates.
        n_left: usize,
        /// Number of right candidates.
        n_right: usize,
    },
    /// The `n_left * n_right` entries cannot be held in one vector: their
    /// count or their size in bytes overflows the platform's limits.
    ///
    /// Remedy: request the matrix in pieces with
    /// [`CandidateEntries::Pairs`], or split a side into smaller candidate
    /// lists.
    #[error(
        "the candidate matrix of {n_left} x {n_right} entries is too large for one vector; \
         request it in pieces with CandidateEntries::Pairs or split a side"
    )]
    MatrixSizeOverflow {
        /// Number of left candidates.
        n_left: usize,
        /// Number of right candidates.
        n_right: usize,
    },
}

/// Target entries per GEMM block of [`CandidateEntries::All`]: the same bound
/// TreeTCI uses for the evaluator calls of one candidate matrix. A block holds
/// at least one right column, so it is `max(n_left, 65_536)` entries at most.
const CANDIDATE_BLOCK_ENTRIES: usize = 65_536;

/// Maximum assembled entries per block when re-cutting a candidate request
/// across an internal edge, keeping scratch memory bounded on large requests.
const CANDIDATE_RECUT_BLOCK_ENTRIES: usize = 4_096;

/// Sample cap when scoring candidate cut edges for very large requests.
const CANDIDATE_RECUT_SAMPLE_CAP: usize = 2_048;

/// Require a clear cost win before switching away from the caller's edge.
const CANDIDATE_RECUT_HYSTERESIS: f64 = 0.75;

/// Warm-cut fast path: reuse the last chosen cut without re-scoring when both
/// sides are 100% cached or one side is 100% cached and the other has only a
/// single distinct key (the minimum possible for a volatile side).
const CANDIDATE_WARM_OTHER_MAX_KEYS: usize = 1;

/// Upper bound on the ski-rental multiplier applied to cross-batch-volatile
/// directed edges when comparing one-time cache fill against recurring work.
const CANDIDATE_VOLATILE_WEIGHT_CAP: usize = 256;

/// Tracks which sites change across `evaluate_candidates_cached` calls so
/// multi-batch sweeps distinguish stable subtrees (cached once) from volatile
/// subtrees (recomputed on every batch).
#[derive(Clone, Debug)]
pub(super) struct CandidateSiteVolatility {
    prev_constant: Vec<Option<usize>>,
    volatile_sites: Vec<bool>,
    volatile_batches: usize,
    initialized: bool,
}

impl CandidateSiteVolatility {
    pub(super) fn new(n_indices: usize) -> Self {
        Self {
            prev_constant: vec![None; n_indices],
            volatile_sites: vec![false; n_indices],
            volatile_batches: 0,
            initialized: false,
        }
    }

    fn observe(
        &mut self,
        left: CandidateSide<'_>,
        left_selected: &[usize],
        right: CandidateSide<'_>,
        right_selected: &[usize],
    ) {
        let n_indices = self.prev_constant.len();
        let mut cur_constant = vec![None; n_indices];
        for (side, selected) in [(left, left_selected), (right, right_selected)] {
            if selected.is_empty() {
                continue;
            }
            let step = (selected.len() / 512).max(1);
            let first = &side.candidates[selected[0]];
            for (local_idx, &site) in side.sites.iter().enumerate() {
                let expected = first[local_idx];
                let mut constant = true;
                let mut pos = step;
                while pos < selected.len() {
                    if side.candidates[selected[pos]][local_idx] != expected {
                        constant = false;
                        break;
                    }
                    pos += step;
                }
                if constant
                    && selected
                        .last()
                        .is_some_and(|&last| side.candidates[last][local_idx] != expected)
                {
                    constant = false;
                }
                if constant {
                    cur_constant[site] = Some(expected);
                }
            }
        }
        if !self.initialized {
            self.prev_constant = cur_constant;
            self.initialized = true;
            return;
        }
        let mut changed = false;
        for ((prev_slot, volatile_slot), cur) in self
            .prev_constant
            .iter_mut()
            .zip(&mut self.volatile_sites)
            .zip(cur_constant)
        {
            if let Some(prev) = *prev_slot {
                if cur != Some(prev) {
                    *volatile_slot = true;
                    changed = true;
                }
            }
            *prev_slot = cur;
        }
        if changed {
            self.volatile_batches = self.volatile_batches.saturating_add(1);
        }
    }
}

/// Order of the edges that give one split: distance of the nearer end from the
/// root, then the two ends in node order, then the orientation.
type EdgeRank<V> = (usize, V, V, V);

/// The candidates a request names on each side, in first-use order, and for a
/// pair request each pair as `(left column, right column)` into them.
struct CandidateSelection {
    left: Vec<usize>,
    right: Vec<usize>,
    request: Option<Vec<(usize, usize)>>,
}

impl<'a, V> TreeTNCachedEvaluator<'a, V>
where
    V: Clone + Eq + Hash + Ord + Debug + Send + Sync,
{
    /// Evaluates entries of the candidate matrix of one tree edge from the
    /// directed messages of its two sides.
    ///
    /// The value of entry `(i, j)` is the network at the global point that
    /// takes `left.candidates[i]` on the left sites and
    /// `right.candidates[j]` on the right sites. It is computed as the
    /// product of two directed messages across the edge that separates the
    /// two site sets: one per distinct left candidate toward the right side,
    /// one per distinct right candidate toward the left side. No global point
    /// is assembled per entry, and no point key is built per entry. Values
    /// equal [`Self::evaluate_batched_typed`] at the assembled points to
    /// rounding (the summation order of the final product may differ).
    ///
    /// # Arguments
    ///
    /// * `left`, `right` - The two sides. Together their `sites` must list
    ///   every position of the evaluator's index list exactly once, and the
    ///   left sites must be exactly the sites on one side of one tree edge.
    ///   That edge is inferred from them. Where site-less nodes make several
    ///   edges give the same split, the edge nearest the root is used: the
    ///   root is the first node of the plan's sorted node order, an edge's
    ///   distance is that of its nearer end, and a tie goes to the edge whose
    ///   ends come first in node order. The choice does not change the values,
    ///   only which message caches serve them.
    /// * `entries` - [`CandidateEntries::All`] or [`CandidateEntries::Pairs`].
    ///
    /// # Returns
    ///
    /// For `All`, the `n_left * n_right` values column-major with the left
    /// candidate varying fastest (entry `(i, j)` at `i + n_left * j`). The
    /// product is formed in blocks of whole right columns, about 65 536
    /// entries each (at least one column, so at most `max(n_left, 65 536)`);
    /// besides the blocks, the scratch holds the messages of the named
    /// candidates, a few copies of `(n_left + n_right) x bond` values. The
    /// returned vector is the caller's full `n_left x n_right` matrix and is
    /// **not capped**: request a large matrix as slices of `Pairs` to bound
    /// it. For `Pairs`, one value per
    /// pair, in the given order. An empty side or an empty pair list gives an
    /// empty vector. Only the candidates a request names have their messages
    /// computed.
    ///
    /// # Caching
    ///
    /// The messages go through the evaluator's ordinary per-directed-edge
    /// message caches under the one shared
    /// [`CachedEvaluatorOptions::message_cache_max_bytes`] budget and its
    /// least-recently-used eviction, exactly as the messages of a hinted
    /// [`Self::evaluate_batched_typed`] call do; this method adds no cache of
    /// its own. Candidate messages are admitted like any other, so a large
    /// candidate request **can evict pivot messages** that later calls would
    /// have reused; keep requests chunked when that reuse matters. Messages
    /// are computed in internal batches of at most the evaluator's batch
    /// point limit ([`CachedEvaluatorOptions::max_batch_points`]).
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError::InvalidCandidates`] before any
    /// contraction when the request is malformed. Its
    /// [`CandidateInputError`] payload (non-exhaustive) names the case:
    ///
    /// - [`CandidateInputError::SiteOutOfRange`]: a site is not a position in
    ///   the evaluator's index list. Pass positions `0..n_indices` into the
    ///   list given to [`Self::new`], not node or index labels.
    /// - [`CandidateInputError::DuplicateSite`]: a site is listed twice, on one
    ///   side or on both. Give every site to exactly one side, once.
    /// - [`CandidateInputError::MissingSite`]: a site is on neither side. The
    ///   two sides together must list every index of the evaluator.
    /// - [`CandidateInputError::NotAnEdgeSplit`]: no edge separates the two
    ///   site sets. Make the left sites exactly the sites behind one edge (a
    ///   subtree's sites), the right sites the rest.
    /// - [`CandidateInputError::CandidateLength`]: a candidate does not have
    ///   one value per site of its side. Give `sites.len()` values, in `sites`
    ///   order.
    /// - [`CandidateInputError::CandidateValueOutOfRange`]: a value is at or
    ///   above its site's dimension. Keep values in `0..dim`.
    /// - [`CandidateInputError::PairOutOfRange`]: a pair names a candidate that
    ///   does not exist. Pair indices are positions in the two candidate
    ///   lists, below `n_left` and `n_right`.
    /// - [`CandidateInputError::MatrixSizeOverflow`]: an `All` matrix too large
    ///   for one vector. Request it in slices of `Pairs`, or split a side.
    ///
    /// An empty side or an empty pair list is not an error (see Returns).
    /// Returns [`TreeTNOperationError::ScalarKindMismatch`] when the tree's
    /// values cannot be decoded as `T`; request the element type the tree
    /// stores (the rule of [`Self::evaluate_batched_typed`]). Returns
    /// [`TreeTNOperationError::Operation`] when a contraction fails; its source
    /// chain names the failing stage.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_treetn::{
    ///     CachedEvaluatorOptions, CandidateEntries, CandidateSide, TreeTN,
    ///     TreeTNCachedEvaluator,
    /// };
    ///
    /// // f(a, b) = u[a] * w[b] on two nodes joined by a bond of dimension 1.
    /// let a = DynIndex::new_dyn(2);
    /// let b = DynIndex::new_dyn(2);
    /// let bond = DynIndex::new_dyn(1);
    /// let u = IdxTensor::from_dense(vec![a.clone(), bond.clone()], vec![1.0_f64, 2.0])?;
    /// let w = IdxTensor::from_dense(vec![bond, b.clone()], vec![3.0_f64, 10.0])?;
    /// let tree = TreeTN::from_tensors(vec![u, w], vec![0usize, 1])?;
    /// let mut evaluator =
    ///     TreeTNCachedEvaluator::new(&tree, &[a, b], CachedEvaluatorOptions::default())?;
    ///
    /// let left_candidates = vec![vec![0], vec![1]];
    /// let right_candidates = vec![vec![0], vec![1]];
    /// let left = CandidateSide { sites: &[0], candidates: &left_candidates };
    /// let right = CandidateSide { sites: &[1], candidates: &right_candidates };
    ///
    /// // Column-major, left fastest: (0,0), (1,0), (0,1), (1,1).
    /// let all = evaluator.evaluate_candidates_typed::<f64>(left, right, CandidateEntries::All)?;
    /// assert_eq!(all, vec![3.0, 6.0, 10.0, 20.0]);
    ///
    /// // Only the requested pairs, in the given order.
    /// let pairs = [(1, 1), (0, 0)];
    /// let some =
    ///     evaluator.evaluate_candidates_typed::<f64>(left, right, CandidateEntries::Pairs(&pairs))?;
    /// assert_eq!(some, vec![20.0, 3.0]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn evaluate_candidates_typed<T: TensorElement>(
        &mut self,
        left: CandidateSide<'_>,
        right: CandidateSide<'_>,
        entries: CandidateEntries<'_>,
    ) -> std::result::Result<Vec<T>, TreeTNOperationError> {
        self.evaluate_candidates_typed_with_parallelism(left, right, entries, Parallelism::Serial)
    }

    /// Evaluates candidate-matrix entries like
    /// [`Self::evaluate_candidates_typed`], on the parallelism the caller hands
    /// in.
    ///
    /// With [`Parallelism::Pool`], the products of
    /// [`CandidateEntries::Pairs`] are split into at most `budget` shards of
    /// whole entries that run on that pool; each entry is still summed in the
    /// serial order, so the result is bit-identical to [`Parallelism::Serial`].
    /// The block products of [`CandidateEntries::All`] and the message
    /// contractions run on the calling thread, as the message path of
    /// [`Self::evaluate_batched_typed_with_parallelism`] does. No global,
    /// thread-local or ambient pool is consulted.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::evaluate_candidates_typed`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_treetn::interpolation::Parallelism;
    /// use tensor4all_treetn::{
    ///     CachedEvaluatorOptions, CandidateEntries, CandidateSide, TreeTN,
    ///     TreeTNCachedEvaluator,
    /// };
    ///
    /// let a = DynIndex::new_dyn(2);
    /// let b = DynIndex::new_dyn(3);
    /// let bond = DynIndex::new_dyn(1);
    /// let u = IdxTensor::from_dense(vec![a.clone(), bond.clone()], vec![1.0_f64, 2.0])?;
    /// let w = IdxTensor::from_dense(vec![bond, b.clone()], vec![1.0_f64, 10.0, 100.0])?;
    /// let tree = TreeTN::from_tensors(vec![u, w], vec![0usize, 1])?;
    /// let mut evaluator =
    ///     TreeTNCachedEvaluator::new(&tree, &[a, b], CachedEvaluatorOptions::default())?;
    ///
    /// let left_candidates = vec![vec![0], vec![1]];
    /// let right_candidates = vec![vec![0], vec![1], vec![2]];
    /// let left = CandidateSide { sites: &[0], candidates: &left_candidates };
    /// let right = CandidateSide { sites: &[1], candidates: &right_candidates };
    /// let pairs = [(0, 2), (1, 0), (1, 2), (0, 1)];
    ///
    /// let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    /// let on_pool = evaluator.evaluate_candidates_typed_with_parallelism::<f64>(
    ///     left,
    ///     right,
    ///     CandidateEntries::Pairs(&pairs),
    ///     Parallelism::Pool { pool: &pool, budget: 2 },
    /// )?;
    /// assert_eq!(on_pool, vec![100.0, 2.0, 200.0, 10.0]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn evaluate_candidates_typed_with_parallelism<T: TensorElement>(
        &mut self,
        left: CandidateSide<'_>,
        right: CandidateSide<'_>,
        entries: CandidateEntries<'_>,
        parallelism: Parallelism<'_>,
    ) -> std::result::Result<Vec<T>, TreeTNOperationError> {
        let cached = self.evaluate_candidates_cached(
            left,
            right,
            entries,
            parallelism,
            CANDIDATE_BLOCK_ENTRIES,
        )?;
        cached_values_into_typed(cached).map_err(TreeTNOperationError::from)
    }

    /// The candidate evaluation in the evaluator's lightweight scalars, with
    /// the `All` block size as a parameter so tests can force several blocks.
    pub(super) fn evaluate_candidates_cached(
        &mut self,
        left: CandidateSide<'_>,
        right: CandidateSide<'_>,
        entries: CandidateEntries<'_>,
        parallelism: Parallelism<'_>,
        block_entries: usize,
    ) -> std::result::Result<Vec<CachedScalar>, TreeTNOperationError> {
        // Every call reports its own stats, a rejected one included.
        self.last_stats = CachedEvaluationStats::default();
        self.validate_candidate_sites(left.sites, right.sites)?;
        let (from, to) = self
            .candidate_edge(left.sites)?
            .ok_or(CandidateInputError::NotAnEdgeSplit)?;
        self.validate_candidates("left", left)?;
        self.validate_candidates("right", right)?;

        let (n_left, n_right) = (left.candidates.len(), right.candidates.len());
        let CandidateSelection {
            left: left_selected,
            right: right_selected,
            request,
        } = match entries {
            CandidateEntries::All => {
                checked_matrix_len(n_left, n_right)?;
                CandidateSelection {
                    left: (0..n_left).collect(),
                    right: (0..n_right).collect(),
                    request: None,
                }
            }
            CandidateEntries::Pairs(pairs) => select_pair_columns(pairs, n_left, n_right)?,
        };
        // Zero requested entries (an empty side, or no pairs) is a degenerate
        // but valid matrix: answered here, before the message path, so the
        // filler below only runs when both sides have a candidate.
        if left_selected.is_empty() || right_selected.is_empty() {
            return Ok(Vec::new());
        }
        self.candidate_volatility
            .observe(left, &left_selected, right, &right_selected);

        let kind = self.tree_scalar_kind()?;
        let mut route = CachedEvaluationRoute::global();
        let n_entries = request
            .as_deref()
            .map_or(left_selected.len() * right_selected.len(), |pairs| {
                pairs.len()
            });
        if let Some(values) = self.try_evaluate_candidates_via_recut(
            &from,
            &to,
            left,
            right,
            &left_selected,
            &right_selected,
            request.as_deref(),
            n_entries,
            kind,
            parallelism,
            &mut route,
        )? {
            #[cfg(test)]
            self.update_cache_storage_stats();
            return Ok(values);
        }
        self.last_candidate_cut = None;

        // The filler of each direction is the other side's first candidate in
        // the caller's order: deterministic, and valid by the checks above.
        // Both sides have a candidate here: a selection is never larger than
        // its side.
        let (left_filler, right_filler) = (&left.candidates[0], &right.candidates[0]);

        let bond_dim = self.candidate_bond_dim(&from, &to)?;
        let left_columns = self.candidate_messages(
            &from,
            &to,
            left,
            &left_selected,
            (right.sites, right_filler),
            &mut route,
        )?;
        let right_columns = self.candidate_messages(
            &to,
            &from,
            right,
            &right_selected,
            (left.sites, left_filler),
            &mut route,
        )?;
        let product = CandidateProduct {
            bond_dim,
            n_left: left_selected.len(),
            n_right: right_selected.len(),
            request: request.as_deref(),
            block_entries,
            parallelism,
        };
        let values = match kind {
            ScalarKind::F32 => product
                .assemble(
                    &left_columns,
                    &right_columns,
                    &mut route,
                    |value| match value {
                        CachedScalar::F32(value) => Some(*value),
                        _ => None,
                    },
                )?
                .into_iter()
                .map(CachedScalar::F32)
                .collect(),
            ScalarKind::F64 => product
                .assemble(&left_columns, &right_columns, &mut route, |value| {
                    value.as_real()
                })?
                .into_iter()
                .map(CachedScalar::F64)
                .collect(),
            ScalarKind::C32 => product
                .assemble(
                    &left_columns,
                    &right_columns,
                    &mut route,
                    |value| match value {
                        CachedScalar::F32(value) => Some(Complex32::new(*value, 0.0)),
                        CachedScalar::C32(value) => Some(*value),
                        _ => None,
                    },
                )?
                .into_iter()
                .map(CachedScalar::C32)
                .collect(),
            ScalarKind::C64 => product
                .assemble(&left_columns, &right_columns, &mut route, |value| {
                    Some(value.as_complex())
                })?
                .into_iter()
                .map(CachedScalar::C64)
                .collect(),
        };
        #[cfg(test)]
        self.update_cache_storage_stats();
        Ok(values)
    }

    /// Range, uniqueness and coverage of the two site lists.
    fn validate_candidate_sites(
        &self,
        left: &[usize],
        right: &[usize],
    ) -> std::result::Result<(), CandidateInputError> {
        let n_indices = self.layout().n_indices;
        let mut seen = vec![false; n_indices];
        for (side, sites) in [("left", left), ("right", right)] {
            for &site in sites {
                let slot = seen
                    .get_mut(site)
                    .ok_or(CandidateInputError::SiteOutOfRange {
                        side,
                        site,
                        n_indices,
                    })?;
                if *slot {
                    return Err(CandidateInputError::DuplicateSite { site });
                }
                *slot = true;
            }
        }
        match seen.iter().position(|&seen| !seen) {
            Some(site) => Err(CandidateInputError::MissingSite { site }),
            None => Ok(()),
        }
    }

    /// Length and value range of every candidate of one side.
    fn validate_candidates(
        &self,
        side: &'static str,
        candidates: CandidateSide<'_>,
    ) -> std::result::Result<(), CandidateInputError> {
        let indices = &self.plan.inner.indices;
        for (candidate, values) in candidates.candidates.iter().enumerate() {
            if values.len() != candidates.sites.len() {
                return Err(CandidateInputError::CandidateLength {
                    side,
                    candidate,
                    len: values.len(),
                    expected: candidates.sites.len(),
                });
            }
            for (&site, &value) in candidates.sites.iter().zip(values) {
                let dim = indices[site].dim();
                if value >= dim {
                    return Err(CandidateInputError::CandidateValueOutOfRange {
                        side,
                        candidate,
                        site,
                        value,
                        dim,
                    });
                }
            }
        }
        Ok(())
    }

    /// The directed edge `(from, to)` whose `from` side holds exactly
    /// `left_sites`; among several (site-less nodes), the one nearest the
    /// plan's root, as documented on [`Self::evaluate_candidates_typed`].
    ///
    /// `Ok(None)` means no edge separates the sites; an inconsistent plan is
    /// an internal error, not a caller's mistake.
    fn candidate_edge(&self, left_sites: &[usize]) -> Result<Option<(V, V)>> {
        let mut wanted = left_sites.to_vec();
        wanted.sort_unstable();
        let root = self
            .plan
            .inner
            .sorted_node_names
            .first()
            .ok_or_else(|| anyhow::anyhow!("TreeTNCachedEvaluator: the plan has no nodes"))?;
        let (parent, order) = rooted_tree(&self.plan.inner.neighbors, root)?;
        let mut depth = HashMap::<V, usize>::default();
        for node in order {
            let node_depth = match parent.get(&node).and_then(Option::as_ref) {
                Some(up) => depth.get(up).map_or(0, |d| d + 1),
                None => 0,
            };
            depth.insert(node, node_depth);
        }
        let mut best: Option<(EdgeRank<V>, (V, V))> = None;
        for ((from, to), component) in self.directed_component_layouts() {
            let mut sites = component.layout.input_positions.clone();
            sites.sort_unstable();
            if sites != wanted {
                continue;
            }
            let depth_of = |node: &V| {
                depth.get(node).copied().ok_or_else(|| {
                    anyhow::anyhow!("TreeTNCachedEvaluator: edge end {node:?} is not in the plan")
                })
            };
            let distance = depth_of(from)?.min(depth_of(to)?);
            let (near, far) = if from < to { (from, to) } else { (to, from) };
            // The orientation breaks the tie only when both sides are empty.
            let key = (distance, near.clone(), far.clone(), from.clone());
            if best.as_ref().is_none_or(|(best_key, _)| key < *best_key) {
                best = Some((key, (from.clone(), to.clone())));
            }
        }
        Ok(best.map(|(_, edge)| edge))
    }

    /// Promoted scalar kind of all node tensors: the kind of every value.
    fn tree_scalar_kind(&self) -> Result<ScalarKind> {
        let mut kind = None;
        for node in &self.plan.inner.sorted_node_names {
            let node_kind = tensor_scalar_kind(tensor_for_node(self.tree, node)?)?;
            kind = Some(kind.map_or(node_kind, |kind| promote_scalar_kind(kind, node_kind)));
        }
        kind.ok_or_else(|| anyhow::anyhow!("TreeTNCachedEvaluator: the tree has no nodes"))
    }

    fn candidate_bond_dim(&self, from: &V, to: &V) -> Result<usize> {
        let edge = self.tree.edge_between(from, to).ok_or_else(|| {
            anyhow::anyhow!("TreeTNCachedEvaluator: no edge between {from:?} and {to:?}")
        })?;
        let bond = self.tree.bond_index(edge).ok_or_else(|| {
            anyhow::anyhow!("TreeTNCachedEvaluator: missing bond index between {from:?} and {to:?}")
        })?;
        Ok(bond.dim())
    }

    /// The directed message `from -> to` of each selected candidate of `own`,
    /// bond-fastest, one column per entry of `selected`.
    ///
    /// Shim over the existing message path, which reads full points (#1481):
    /// each internal batch fills the other side's sites with `filler`, the
    /// sites and values of one valid candidate of that side.
    ///
    /// Invariant: the message `from -> to` and its cache key are functions of
    /// the sites behind `from` alone (the directed component's
    /// `input_positions`), so any valid filler gives the same value and the
    /// same key; `filler_changes_neither_message_nor_key` pins it. A dedicated
    /// entry point taking only the sending side's sites is a named follow-up.
    /// Fully cached batches build only this direction's keys.
    pub(super) fn candidate_messages(
        &mut self,
        from: &V,
        to: &V,
        own: CandidateSide<'_>,
        selected: &[usize],
        filler: (&[usize], &[usize]),
        route: &mut CachedEvaluationRoute<'_, '_>,
    ) -> Result<Vec<CachedScalar>> {
        let n_indices = self.layout().n_indices;
        let bond_dim = self.candidate_bond_dim(from, to)?;
        let plan = self.rooted_plan_for_center(to)?;
        self.raw_messages = self.can_use_raw_messages(to)?;
        let mut template = vec![0usize; n_indices];
        let (filler_sites, filler_values) = filler;
        for (&site, &value) in filler_sites.iter().zip(filler_values) {
            template[site] = value;
        }
        let directed = (from.clone(), to.clone());
        let chunk_len = self.batch_point_limit.max(1);
        let mut columns = Vec::with_capacity(bond_dim.saturating_mul(selected.len()));
        let mut data = Vec::with_capacity(n_indices * chunk_len.min(selected.len()));
        for chunk in selected.chunks(chunk_len) {
            data.clear();
            for &candidate in chunk {
                let start = data.len();
                data.extend_from_slice(&template);
                for (&site, &value) in own.sites.iter().zip(&own.candidates[candidate]) {
                    data[start + site] = value;
                }
            }
            let shape = [n_indices, chunk.len()];
            let values = ColMajorArrayRef::new(&data, &shape).map_err(anyhow::Error::from)?;
            // As in the hinted edge cut: a fully cached direction needs only
            // its own keys, not the assignments of every node.
            let warm = match self.message_caches.get(&directed) {
                Some(cache) if cache.key_count() > 0 => {
                    let batch = self.build_directed_assignment_batch(from, to, values)?;
                    batch
                        .keys
                        .iter()
                        .all(|key| cache.contains(key))
                        .then_some(batch)
                }
                _ => None,
            };
            let assignments = match warm {
                Some(batch) => HashMap::from_iter([(from.clone(), batch)]),
                None => self.build_message_assignment_batches(&plan, values)?,
            };
            let mut messages = HashMap::default();
            let message = self.get_or_compute_node_message(
                from,
                values,
                &plan,
                &assignments,
                &mut messages,
                route,
            )?;
            let batch = assignments.get(from).ok_or_else(|| {
                anyhow::anyhow!("TreeTNCachedEvaluator: missing candidate assignments for {from:?}")
            })?;
            let stacked = match message.raw_values {
                Some(values) => values,
                None => tensor_values_cached(message.tensor.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("TreeTNCachedEvaluator: candidate message has no values")
                })?)?,
            };
            ensure_typed_message_storage_shape(
                &stacked,
                message.assignment_index.dim(),
                bond_dim,
                "candidate message",
            )?;
            for &assignment in &batch.point_to_assignment {
                let start = assignment * bond_dim;
                columns.extend_from_slice(&stacked[start..start + bond_dim]);
            }
        }
        Ok(columns)
    }

    /// Evaluates a candidate request across a cheaper internal tree edge when
    /// the caller's edge would push far more work (or volatile, uncached work)
    /// through wider bonds than re-cutting elsewhere in the tree.
    ///
    /// Returns `Ok(None)` when the caller's edge `(from, to)` should be used
    /// directly (genuine two-sided candidate matrices or when `(from, to)` is
    /// already competitive).
    #[allow(clippy::too_many_arguments)]
    fn try_evaluate_candidates_via_recut(
        &mut self,
        from: &V,
        to: &V,
        left: CandidateSide<'_>,
        right: CandidateSide<'_>,
        left_selected: &[usize],
        right_selected: &[usize],
        request: Option<&[(usize, usize)]>,
        n_entries: usize,
        kind: ScalarKind,
        parallelism: Parallelism<'_>,
        route: &mut CachedEvaluationRoute<'_, '_>,
    ) -> Result<Option<Vec<CachedScalar>>> {
        if self.plan.inner.sorted_node_names.len() < 3 {
            return Ok(None);
        }
        let n_left = left_selected.len();
        let n_right = right_selected.len();
        // Genuine two-sided candidate matrices (many candidates on both sides
        // with large Cartesian compression) belong on the caller's split edge.
        if n_entries > 8usize.saturating_mul(n_left.saturating_add(n_right))
            && n_left.min(n_right) > 4
        {
            return Ok(None);
        }

        let n_indices = self.layout().n_indices;
        let same_undirected = |a: &V, b: &V, c: &V, d: &V| (a == c && b == d) || (a == d && b == c);

        // Assemble once when the whole request fits a single recut block so the
        // warm-cut probe, edge scoring, and evaluation all share the buffer.
        let mut assembled_all: Option<Vec<usize>> = None;

        // Warm-cut fast path: if the previous recut edge still has one side
        // completely cached and the other side tiny, reuse it without re-scoring.
        if n_entries <= CANDIDATE_RECUT_BLOCK_ENTRIES {
            if let Some((u, v)) = self.last_candidate_cut.clone() {
                if !same_undirected(&u, &v, from, to) {
                    let data = assemble_candidate_points(
                        n_indices,
                        left,
                        right,
                        left_selected,
                        right_selected,
                        request,
                        0..n_entries,
                    );
                    let shape = [n_indices, n_entries];
                    let values =
                        ColMajorArrayRef::new(&data, &shape).map_err(anyhow::Error::from)?;
                    let u_batch = self.build_directed_assignment_batch(&u, &v, values)?;
                    let v_batch = self.build_directed_assignment_batch(&v, &u, values)?;
                    let u_warm = self
                        .message_caches
                        .get(&(u.clone(), v.clone()))
                        .is_some_and(|cache| {
                            cache.key_count() > 0
                                && u_batch.keys.iter().all(|key| cache.contains(key))
                        });
                    let v_warm = self
                        .message_caches
                        .get(&(v.clone(), u.clone()))
                        .is_some_and(|cache| {
                            cache.key_count() > 0
                                && v_batch.keys.iter().all(|key| cache.contains(key))
                        });
                    let fast_reuse = (u_warm && v_warm)
                        || (u_warm && v_batch.keys.len() <= CANDIDATE_WARM_OTHER_MAX_KEYS)
                        || (v_warm && u_batch.keys.len() <= CANDIDATE_WARM_OTHER_MAX_KEYS);
                    if fast_reuse {
                        let out = self.evaluate_assembled_edge_cut(
                            &u,
                            &v,
                            values,
                            Some((u_batch, v_batch)),
                            kind,
                            parallelism,
                            route,
                        )?;
                        return Ok(Some(out));
                    }
                    assembled_all = Some(data);
                }
            }
        }

        // Build the sample points used by the edge-cut cost model.
        if n_entries <= CANDIDATE_RECUT_BLOCK_ENTRIES {
            let data = match assembled_all.take() {
                Some(data) => data,
                None => assemble_candidate_points(
                    n_indices,
                    left,
                    right,
                    left_selected,
                    right_selected,
                    request,
                    0..n_entries,
                ),
            };
            let shape = [n_indices, n_entries];
            let values = ColMajorArrayRef::new(&data, &shape).map_err(anyhow::Error::from)?;
            let Some((u, v)) = self.choose_candidate_cut_edge(from, to, values, n_entries)? else {
                return Ok(None);
            };
            self.last_candidate_cut = Some((u.clone(), v.clone()));
            let out = self.evaluate_candidates_via_edge_cut(
                &u,
                &v,
                left,
                right,
                left_selected,
                right_selected,
                request,
                n_entries,
                Some(data),
                kind,
                parallelism,
                route,
            )?;
            return Ok(Some(out));
        }

        // Strided sample across the full request, bounded by CANDIDATE_RECUT_SAMPLE_CAP.
        let step = n_entries.div_ceil(CANDIDATE_RECUT_SAMPLE_CAP);
        let sample_iter = (0..n_entries).step_by(step);
        let sample_len = sample_iter.len();
        let data = assemble_candidate_points(
            n_indices,
            left,
            right,
            left_selected,
            right_selected,
            request,
            sample_iter,
        );
        let shape = [n_indices, sample_len];
        let values = ColMajorArrayRef::new(&data, &shape).map_err(anyhow::Error::from)?;
        let Some((u, v)) = self.choose_candidate_cut_edge(from, to, values, n_entries)? else {
            return Ok(None);
        };
        self.last_candidate_cut = Some((u.clone(), v.clone()));
        let out = self.evaluate_candidates_via_edge_cut(
            &u,
            &v,
            left,
            right,
            left_selected,
            right_selected,
            request,
            n_entries,
            None,
            kind,
            parallelism,
            route,
        )?;
        Ok(Some(out))
    }

    /// Scores every tree edge as an edge cut for the sampled request points,
    /// combining uncached stable contraction work, cross-batch-volatile
    /// recurring contraction work, and dot-product assembly cost.
    ///
    /// Returns `Ok(Some((u, v)))` only when a different edge `{u, v} != {from, to}`
    /// clearly beats the caller's edge (or fits the cache budget when the caller
    /// edge exceeds it).
    fn choose_candidate_cut_edge(
        &self,
        from: &V,
        to: &V,
        sample_values: ColMajorArrayRef<'_, usize>,
        n_entries: usize,
    ) -> Result<Option<(V, V)>> {
        let sampled = centre_choice::sample_edges(
            self.tree,
            &self.plan.inner,
            sample_values,
            self.batch_point_limit,
        )?;
        let names = &self.plan.inner.sorted_node_names;
        let sample_len = sample_values.shape()[1].max(1);
        let scale = n_entries as f64 / sample_len as f64;
        let bond_product: Vec<f64> = sampled
            .neighbors
            .iter()
            .enumerate()
            .map(|(u, list)| {
                list.iter()
                    .map(|&p| sampled.edges[sampled.edge_of[&(u, p)]].bond)
                    .product()
            })
            .collect();

        let cache_budget = self.options.message_cache_max_bytes;
        let w_volatile = if cache_budget == 0 || self.candidate_volatility.volatile_batches == 0 {
            1.0
        } else {
            (1usize
                .saturating_add(8usize.saturating_mul(self.candidate_volatility.volatile_batches)))
            .min(CANDIDATE_VOLATILE_WEIGHT_CAP) as f64
        };
        let scalar_bytes = std::mem::size_of::<CachedScalar>() as f64;
        let volatile_sites = &self.candidate_volatility.volatile_sites;
        let directed_layouts = self.directed_component_layouts();

        // per_edge[e] = [stable_uncached_work, volatile_work, cache_bytes]
        let per_edge: Vec<[f64; 3]> = sampled
            .edges
            .iter()
            .map(|e| {
                let u_name = &names[e.from];
                let v_name = &names[e.to];
                let distinct = if sample_len == n_entries {
                    e.distinct
                } else if e.distinct >= 0.9 * sample_len as f64 {
                    (e.distinct * scale).min(n_entries as f64)
                } else {
                    e.distinct
                };
                let is_volatile = directed_layouts
                    .get(&(u_name.clone(), v_name.clone()))
                    .is_some_and(|layout| {
                        layout
                            .layout
                            .input_positions
                            .iter()
                            .any(|&site| volatile_sites.get(site).copied().unwrap_or(false))
                    });
                let bytes = distinct * e.bond * scalar_bytes;
                if is_volatile {
                    [0.0, distinct * bond_product[e.from], bytes]
                } else {
                    let cached = if cache_budget == 0 {
                        0.0
                    } else {
                        self.message_caches
                            .get(&(u_name.clone(), v_name.clone()))
                            .map_or(0.0, |cache| cache.key_count() as f64)
                    };
                    let uncached = (distinct - cached).max(0.0);
                    [uncached * bond_product[e.from], 0.0, bytes]
                }
            })
            .collect();

        let toward =
            centre_choice::sums_toward_each_node(&sampled.neighbors, &sampled.edge_of, &per_edge)?;

        let budget_f = cache_budget as f64;
        let n_entries_f = n_entries as f64;
        let is_caller = |u: usize, v: usize| {
            (&names[u] == from && &names[v] == to) || (&names[u] == to && &names[v] == from)
        };

        let mut caller_candidate: Option<(f64, bool)> = None;
        let mut best_fit: Option<(f64, usize, usize)> = None;
        let mut best_any: Option<(f64, usize, usize)> = None;

        for (u, list) in sampled.neighbors.iter().enumerate() {
            for &v in list {
                if u >= v {
                    continue;
                }
                let e_uv = sampled.edge_of[&(u, v)];
                let bond = sampled.edges[e_uv].bond;
                if bond == 0.0 {
                    continue;
                }
                let stable_work = toward[u][0] + per_edge[e_uv][0];
                let volatile_work = toward[u][1] + per_edge[e_uv][1];
                let bytes = toward[u][2] + per_edge[e_uv][2];
                let caller = is_caller(u, v);
                let assembly = centre_choice::weights::CENTRE * n_entries_f * bond
                    + if caller {
                        0.0
                    } else {
                        centre_choice::weights::KEY * n_entries_f * 2.0
                    };
                let cost = stable_work + w_volatile * volatile_work + assembly;
                let fits = cache_budget == 0 || bytes <= budget_f;
                if caller {
                    caller_candidate = Some((cost, fits));
                }
                if fits && best_fit.is_none_or(|(best_cost, _, _)| cost < best_cost) {
                    best_fit = Some((cost, u, v));
                }
                if best_any.is_none_or(|(best_cost, _, _)| cost < best_cost) {
                    best_any = Some((cost, u, v));
                }
            }
        }

        let Some((best_cost, best_u, best_v, best_fits)) = best_fit
            .map(|(c, u, v)| (c, u, v, true))
            .or_else(|| best_any.map(|(c, u, v)| (c, u, v, false)))
        else {
            return Ok(None);
        };
        if is_caller(best_u, best_v) {
            return Ok(None);
        }
        let Some((caller_cost, caller_fits)) = caller_candidate else {
            return Ok(Some((names[best_u].clone(), names[best_v].clone())));
        };
        if (best_fits && !caller_fits) || best_cost < CANDIDATE_RECUT_HYSTERESIS * caller_cost {
            Ok(Some((names[best_u].clone(), names[best_v].clone())))
        } else {
            Ok(None)
        }
    }

    /// Evaluates `n_entries` candidate entries across an arbitrary tree edge
    /// `(u, v)` in bounded entry blocks.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_candidates_via_edge_cut(
        &mut self,
        u: &V,
        v: &V,
        left: CandidateSide<'_>,
        right: CandidateSide<'_>,
        left_selected: &[usize],
        right_selected: &[usize],
        request: Option<&[(usize, usize)]>,
        n_entries: usize,
        assembled_all: Option<Vec<usize>>,
        kind: ScalarKind,
        parallelism: Parallelism<'_>,
        route: &mut CachedEvaluationRoute<'_, '_>,
    ) -> Result<Vec<CachedScalar>> {
        let n_indices = self.layout().n_indices;
        if let Some(data) = assembled_all {
            let shape = [n_indices, n_entries];
            let values = ColMajorArrayRef::new(&data, &shape).map_err(anyhow::Error::from)?;
            return self.evaluate_assembled_edge_cut(u, v, values, None, kind, parallelism, route);
        }
        let mut out = Vec::with_capacity(n_entries);
        for start in (0..n_entries).step_by(CANDIDATE_RECUT_BLOCK_ENTRIES) {
            let end = (start + CANDIDATE_RECUT_BLOCK_ENTRIES).min(n_entries);
            let data = assemble_candidate_points(
                n_indices,
                left,
                right,
                left_selected,
                right_selected,
                request,
                start..end,
            );
            let shape = [n_indices, end - start];
            let values = ColMajorArrayRef::new(&data, &shape).map_err(anyhow::Error::from)?;
            out.extend(self.evaluate_assembled_edge_cut(
                u,
                v,
                values,
                None,
                kind,
                parallelism,
                route,
            )?);
        }
        Ok(out)
    }

    /// Evaluates a block of assembled points across the edge `(u, v)` by
    /// resolving unique directed messages `u -> v` and `v -> u` and forming
    /// per-point dot products.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_assembled_edge_cut(
        &mut self,
        u: &V,
        v: &V,
        values: ColMajorArrayRef<'_, usize>,
        precomputed_batches: Option<(AssignmentBatch, AssignmentBatch)>,
        kind: ScalarKind,
        parallelism: Parallelism<'_>,
        route: &mut CachedEvaluationRoute<'_, '_>,
    ) -> Result<Vec<CachedScalar>> {
        let bond_dim = self.candidate_bond_dim(u, v)?;
        let (u_batch, v_batch) = match precomputed_batches {
            Some(batches) => batches,
            None => (
                self.build_directed_assignment_batch(u, v, values)?,
                self.build_directed_assignment_batch(v, u, values)?,
            ),
        };
        let u_columns =
            self.directed_edge_messages_for_points(u, v, values, &u_batch, bond_dim, route)?;
        let v_columns =
            self.directed_edge_messages_for_points(v, u, values, &v_batch, bond_dim, route)?;
        let n_points = values.shape()[1];
        let u_map = &u_batch.point_to_assignment;
        let v_map = &v_batch.point_to_assignment;
        let out = match kind {
            ScalarKind::F32 => dot_product_mapped_columns(
                &u_columns,
                &v_columns,
                u_map,
                v_map,
                bond_dim,
                n_points,
                parallelism,
                |value| match value {
                    CachedScalar::F32(value) => Some(*value),
                    _ => None,
                },
            )?
            .into_iter()
            .map(CachedScalar::F32)
            .collect(),
            ScalarKind::F64 => dot_product_mapped_columns(
                &u_columns,
                &v_columns,
                u_map,
                v_map,
                bond_dim,
                n_points,
                parallelism,
                |value| value.as_real(),
            )?
            .into_iter()
            .map(CachedScalar::F64)
            .collect(),
            ScalarKind::C32 => dot_product_mapped_columns(
                &u_columns,
                &v_columns,
                u_map,
                v_map,
                bond_dim,
                n_points,
                parallelism,
                |value| match value {
                    CachedScalar::F32(value) => Some(Complex32::new(*value, 0.0)),
                    CachedScalar::C32(value) => Some(*value),
                    _ => None,
                },
            )?
            .into_iter()
            .map(CachedScalar::C32)
            .collect(),
            ScalarKind::C64 => dot_product_mapped_columns(
                &u_columns,
                &v_columns,
                u_map,
                v_map,
                bond_dim,
                n_points,
                parallelism,
                |value| Some(value.as_complex()),
            )?
            .into_iter()
            .map(CachedScalar::C64)
            .collect(),
        };
        self.last_stats.batched_center_contract_count += 1;
        Ok(out)
    }

    /// Resolves one column per distinct assignment of `edge_batch` for directed
    /// edge `from -> to`, serving all cached keys in one pass and chunking only
    /// distinct cache misses by `batch_point_limit`.
    fn directed_edge_messages_for_points(
        &mut self,
        from: &V,
        to: &V,
        values: ColMajorArrayRef<'_, usize>,
        edge_batch: &AssignmentBatch,
        bond_dim: usize,
        route: &mut CachedEvaluationRoute<'_, '_>,
    ) -> Result<Vec<CachedScalar>> {
        let n_unique = edge_batch.keys.len();
        if n_unique == 0 {
            return Ok(Vec::new());
        }
        let directed = (from.clone(), to.clone());
        let total_scalars = bond_dim.checked_mul(n_unique).ok_or_else(|| {
            anyhow::anyhow!("TreeTNCachedEvaluator: recut message column buffer overflows usize")
        })?;
        let mut columns = vec![CachedScalar::F64(0.0); total_scalars];
        let mut missing_indices = Vec::new();
        let mut hit_count = 0usize;

        #[cfg(feature = "diagnostics")]
        let lookup_started = std::time::Instant::now();
        if self
            .message_caches
            .get(&directed)
            .is_some_and(|cache| cache.key_count() > 0)
        {
            let epoch = self.next_message_cache_epoch();
            let cache = self
                .message_caches
                .get_mut(&directed)
                .ok_or_else(|| anyhow::anyhow!("directed message cache disappeared"))?;
            Self::note_message_cache_use(&mut self.message_cache_order, &directed, cache, epoch);
            for (slot, key) in edge_batch.keys.iter().enumerate() {
                if let Some(pos) = cache.position(key) {
                    let dst = slot * bond_dim;
                    columns[dst..dst + bond_dim].copy_from_slice(cache.column(pos));
                    hit_count += 1;
                } else {
                    missing_indices.push(slot);
                }
            }
            if hit_count > 0 {
                cache.record_hits(hit_count);
            }
        } else {
            missing_indices.extend(0..n_unique);
        }

        if hit_count > 0 {
            self.last_stats.message_cache_hits += hit_count;
            self.last_stats.directed_message_count += hit_count;
        }
        if missing_indices.is_empty() {
            self.last_stats.batched_message_contract_count += 1;
            #[cfg(feature = "diagnostics")]
            {
                let (name, shape) = self.diagnostic_node(from)?;
                diagnostics::record_guard(
                    &name,
                    shape,
                    diagnostics::PhaseMeasurement {
                        elapsed: lookup_started.elapsed(),
                        hits: hit_count as u64,
                        misses: 0,
                        kernel: Default::default(),
                    },
                );
            }
            return Ok(columns);
        }

        let plan = self.rooted_plan_for_center(to)?;
        self.raw_messages = self.can_use_raw_messages(to)?;
        let n_indices = self.layout().n_indices;
        let chunk_len = self.batch_point_limit.max(1);
        let mut chunk_data = Vec::with_capacity(n_indices * chunk_len.min(missing_indices.len()));
        for chunk in missing_indices.chunks(chunk_len) {
            chunk_data.clear();
            for &slot in chunk {
                let point = edge_batch.first_points[slot];
                let start = point * n_indices;
                chunk_data.extend_from_slice(&values.data()[start..start + n_indices]);
            }
            let shape = [n_indices, chunk.len()];
            let chunk_values =
                ColMajorArrayRef::new(&chunk_data, &shape).map_err(anyhow::Error::from)?;
            let assignments = self.build_message_assignment_batches(&plan, chunk_values)?;
            let mut messages = HashMap::default();
            let message = self.get_or_compute_node_message(
                from,
                chunk_values,
                &plan,
                &assignments,
                &mut messages,
                route,
            )?;
            let batch = assignments.get(from).ok_or_else(|| {
                anyhow::anyhow!(
                    "TreeTNCachedEvaluator: missing recut assignments for {:?}",
                    from
                )
            })?;
            let stacked = match message.raw_values {
                Some(values) => values,
                None => tensor_values_cached(message.tensor.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("TreeTNCachedEvaluator: recut message has no values")
                })?)?,
            };
            ensure_typed_message_storage_shape(
                &stacked,
                message.assignment_index.dim(),
                bond_dim,
                "recut message",
            )?;
            ensure!(
                batch.point_to_assignment.len() == chunk.len(),
                "TreeTNCachedEvaluator: recut assignment count {} does not match chunk length {}",
                batch.point_to_assignment.len(),
                chunk.len()
            );
            for (local_point, &slot) in chunk.iter().enumerate() {
                let assignment = batch.point_to_assignment[local_point];
                let src = assignment * bond_dim;
                let dst = slot * bond_dim;
                columns[dst..dst + bond_dim].copy_from_slice(&stacked[src..src + bond_dim]);
            }
        }
        Ok(columns)
    }
}

/// Assembles global points for an arbitrary exact-size iterator of entry
/// positions in column-major layout (`[n_indices, entries.len()]`).
fn assemble_candidate_points(
    n_indices: usize,
    left: CandidateSide<'_>,
    right: CandidateSide<'_>,
    left_selected: &[usize],
    right_selected: &[usize],
    request: Option<&[(usize, usize)]>,
    entries: impl ExactSizeIterator<Item = usize>,
) -> Vec<usize> {
    let n_left = left_selected.len();
    let mut data = vec![0usize; n_indices * entries.len()];
    for (out_idx, entry) in entries.enumerate() {
        let (li, rj) = match request {
            Some(pairs) => pairs[entry],
            None => (entry % n_left, entry / n_left),
        };
        let base = out_idx * n_indices;
        for (&site, &val) in left.sites.iter().zip(&left.candidates[left_selected[li]]) {
            data[base + site] = val;
        }
        for (&site, &val) in right
            .sites
            .iter()
            .zip(&right.candidates[right_selected[rj]])
        {
            data[base + site] = val;
        }
    }
    data
}

/// Per-point dot products of two unique-column tables indexed by
/// `u_map[p]` and `v_map[p]`, sharded across `parallelism` on whole points.
#[allow(clippy::too_many_arguments)]
fn dot_product_mapped_columns<W>(
    u_columns: &[CachedScalar],
    v_columns: &[CachedScalar],
    u_map: &[usize],
    v_map: &[usize],
    bond_dim: usize,
    n_points: usize,
    parallelism: Parallelism<'_>,
    decode: impl Fn(&CachedScalar) -> Option<W>,
) -> Result<Vec<W>>
where
    W: Copy + Default + std::ops::AddAssign + std::ops::Mul<Output = W> + Send + Sync,
{
    ensure!(
        u_map.len() == n_points && v_map.len() == n_points,
        "recut assignment maps do not match point count {n_points}"
    );
    let decode_all = |columns: &[CachedScalar]| {
        columns
            .iter()
            .map(|value| {
                decode(value).ok_or_else(|| {
                    anyhow::anyhow!("recut message scalar kind does not match the tree")
                })
            })
            .collect::<Result<Vec<W>>>()
    };
    let (u_vals, v_vals) = (decode_all(u_columns)?, decode_all(v_columns)?);
    ensure!(
        bond_dim == 0 || (u_vals.len() % bond_dim == 0 && v_vals.len() % bond_dim == 0),
        "recut message columns are not multiples of bond dimension {bond_dim}"
    );
    let u_cols = u_vals.len().checked_div(bond_dim).unwrap_or(0);
    let v_cols = v_vals.len().checked_div(bond_dim).unwrap_or(0);
    ensure!(
        bond_dim == 0 || (u_map.iter().all(|&a| a < u_cols) && v_map.iter().all(|&a| a < v_cols)),
        "recut assignment index out of bounds"
    );
    run_point_shards(n_points, 1, parallelism, |first, end| {
        (first..end)
            .map(|point| {
                let u_start = u_map[point] * bond_dim;
                let v_start = v_map[point] * bond_dim;
                column_dot(
                    &u_vals[u_start..u_start + bond_dim],
                    &v_vals[v_start..v_start + bond_dim],
                    |value| Some(*value),
                )
            })
            .collect()
    })
}

/// The product of the two sides' message columns for one request.
struct CandidateProduct<'r, 'p> {
    bond_dim: usize,
    n_left: usize,
    n_right: usize,
    /// `None` for the whole matrix, else `(left column, right column)` per
    /// requested entry.
    request: Option<&'r [(usize, usize)]>,
    block_entries: usize,
    parallelism: Parallelism<'p>,
}

impl CandidateProduct<'_, '_> {
    /// Decodes both sides into the working type `W` and forms the requested
    /// entries: block GEMMs for the whole matrix, ordered dot products for
    /// pairs.
    fn assemble<W>(
        &self,
        left: &[CachedScalar],
        right: &[CachedScalar],
        route: &mut CachedEvaluationRoute<'_, '_>,
        decode: impl Fn(&CachedScalar) -> Option<W>,
    ) -> Result<Vec<W>>
    where
        W: BlasMul + Copy + Default + std::ops::AddAssign + std::ops::Mul<Output = W> + Send + Sync,
    {
        let decode_all = |columns: &[CachedScalar]| {
            columns
                .iter()
                .map(|value| {
                    decode(value).ok_or_else(|| {
                        anyhow::anyhow!("candidate message scalar kind does not match the tree")
                    })
                })
                .collect::<Result<Vec<W>>>()
        };
        let (left, right) = (decode_all(left)?, decode_all(right)?);
        let chi = self.bond_dim;
        ensure!(
            left.len() == chi * self.n_left && right.len() == chi * self.n_right,
            "candidate message columns do not match their candidate counts"
        );
        let Some(request) = self.request else {
            return self.all_entries(&left, &right, route);
        };
        run_point_shards(request.len(), 1, self.parallelism, |first, end| {
            request[first..end]
                .iter()
                .map(|&(i, j)| {
                    column_dot(
                        &left[i * chi..(i + 1) * chi],
                        &right[j * chi..(j + 1) * chi],
                        |value| Some(*value),
                    )
                })
                .collect()
        })
    }

    /// `Lᵀ R` in blocks of right columns, appended in column-major order.
    fn all_entries<W>(
        &self,
        left: &[W],
        right: &[W],
        route: &mut CachedEvaluationRoute<'_, '_>,
    ) -> Result<Vec<W>>
    where
        W: BlasMul + Copy + Default,
    {
        let (chi, n_left, n_right) = (self.bond_dim, self.n_left, self.n_right);
        // The caller checked this product with `checked_matrix_len`.
        let total = n_left * n_right;
        let mut transposed = vec![W::default(); n_left * chi];
        for i in 0..n_left {
            for k in 0..chi {
                transposed[i + n_left * k] = left[k + chi * i];
            }
        }
        let left = Matrix::from_col_major_vec(n_left, chi, transposed);
        let columns_per_block = (self.block_entries / n_left).max(1);
        let mut values = Vec::with_capacity(total);
        for start in (0..n_right).step_by(columns_per_block) {
            let end = (start + columns_per_block).min(n_right);
            let block = Matrix::from_col_major_vec(
                chi,
                end - start,
                right[start * chi..end * chi].to_vec(),
            );
            values.extend(route.mat_mul(&left, &block)?.into_col_major_vec());
        }
        Ok(values)
    }
}

/// Validates `pairs` and maps them onto the candidates they name.
fn select_pair_columns(
    pairs: &[(usize, usize)],
    n_left: usize,
    n_right: usize,
) -> std::result::Result<CandidateSelection, CandidateInputError> {
    let mut left_column = vec![usize::MAX; n_left];
    let mut right_column = vec![usize::MAX; n_right];
    let (mut left_selected, mut right_selected) = (Vec::new(), Vec::new());
    let mut request = Vec::with_capacity(pairs.len());
    for (pair, &(left, right)) in pairs.iter().enumerate() {
        if left >= n_left || right >= n_right {
            return Err(CandidateInputError::PairOutOfRange {
                pair,
                left,
                right,
                n_left,
                n_right,
            });
        }
        for (candidate, column, selected) in [
            (left, &mut left_column, &mut left_selected),
            (right, &mut right_column, &mut right_selected),
        ] {
            if column[candidate] == usize::MAX {
                column[candidate] = selected.len();
                selected.push(candidate);
            }
        }
        request.push((left_column[left], right_column[right]));
    }
    Ok(CandidateSelection {
        left: left_selected,
        right: right_selected,
        request: Some(request),
    })
}

/// `n_left * n_right`, or the overflow error of an `All` request when the
/// count, or its size in bytes at the largest scalar the result passes
/// through, exceeds what one vector can hold (`isize::MAX` bytes).
pub(super) fn checked_matrix_len(
    n_left: usize,
    n_right: usize,
) -> std::result::Result<usize, CandidateInputError> {
    let overflow = CandidateInputError::MatrixSizeOverflow { n_left, n_right };
    let len = n_left.checked_mul(n_right).ok_or(overflow.clone())?;
    let bytes = len
        .checked_mul(std::mem::size_of::<CachedScalar>().max(std::mem::size_of::<Complex64>()))
        .ok_or(overflow.clone())?;
    if bytes > isize::MAX as usize {
        return Err(overflow);
    }
    Ok(len)
}

/// The kind both operands of a product promote to.
fn promote_scalar_kind(a: ScalarKind, b: ScalarKind) -> ScalarKind {
    let complex = |kind| matches!(kind, ScalarKind::C32 | ScalarKind::C64);
    let double = |kind| matches!(kind, ScalarKind::F64 | ScalarKind::C64);
    match (complex(a) || complex(b), double(a) || double(b)) {
        (false, false) => ScalarKind::F32,
        (false, true) => ScalarKind::F64,
        (true, false) => ScalarKind::C32,
        (true, true) => ScalarKind::C64,
    }
}
