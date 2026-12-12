//! Structured target evaluation: candidate matrices instead of flat points (#1481).
//!
//! Every batch TreeTCI evaluates for an edge update or a materialized site
//! tensor with two or more factors is a candidate matrix: a set of left
//! candidates times a set of right candidates, the two sides together covering
//! every site once. A [`TreeTciBatchEvaluator`] receives those batches as a
//! [`CandidateRequest`], so a target built from tensor networks on the same
//! topology can contract each distinct side once and the matrix in one GEMM
//! (for example with
//! [`TreeTNCachedEvaluator::evaluate_candidates_typed`](tensor4all_treetn::TreeTNCachedEvaluator::evaluate_candidates_typed)).

use crate::batch::EVALUATION_CHUNK_POINTS;
use crate::GlobalIndexBatch;
pub use tensor4all_treetn::{CandidateEntries, CandidateSide};

/// A TreeTCI target that can also be evaluated as candidate matrices.
///
/// This is the structured counterpart of the `FnMut(GlobalIndexBatch)`
/// closures taken by [`crossinterpolate2`](crate::crossinterpolate2); TreeTCI
/// passes it to [`crossinterpolate2_with_evaluator`](crate::crossinterpolate2_with_evaluator),
/// [`TreeTciEvaluationMemo::optimize_with_evaluator`](crate::TreeTciEvaluationMemo::optimize_with_evaluator)
/// and [`TreeTciEvaluationMemo::to_treetn_with_evaluator`](crate::TreeTciEvaluationMemo::to_treetn_with_evaluator).
/// It follows TensorCrossInterpolation.jl's `BatchEvaluator`.
///
/// [`Self::evaluate_points`] is required and receives every batch that is not
/// a candidate matrix: the initial pivots, the global pivot search, and site
/// tensors with a single factor. [`Self::evaluate_candidates`] receives the
/// candidate matrices of edge updates and of site tensors with two or more
/// factors. Its default assembles the requested points and calls
/// [`Self::evaluate_points`] in calls of at most 65,536 points, exactly the
/// calls the flat closure entries make, so an implementation that only
/// provides [`Self::evaluate_points`] reproduces a flat run bit for bit.
///
/// With the memo off, a candidate matrix arrives as one
/// [`CandidateEntries::All`] request however large it is; the evaluator's own
/// scratch bound, not TreeTCI's 65,536-point chunk, governs its memory. With
/// the memo on, each chunk's distinct misses arrive as
/// [`CandidateEntries::Pairs`], in first-occurrence order, or as `All` when
/// every entry of a matrix that fits one chunk missed. A matrix whose entries
/// are all retained in the memo makes no call.
///
/// # Examples
///
/// ```
/// use tensor4all_treetci::{
///     crossinterpolate2_with_evaluator, CandidateRequest, DefaultProposer, GlobalIndexBatch,
///     TreeTciBatchEvaluator, TreeTciGraph, TreeTciOptions,
/// };
///
/// /// f(i, j) = (i + 1) * (j + 1), which has rank one.
/// struct Product;
/// impl TreeTciBatchEvaluator<f64> for Product {
///     type Error = anyhow::Error;
///     fn evaluate_points(&mut self, batch: GlobalIndexBatch<'_>) -> anyhow::Result<Vec<f64>> {
///         Ok((0..batch.n_points())
///             .map(|p| ((batch.get(0, p).unwrap() + 1) * (batch.get(1, p).unwrap() + 1)) as f64)
///             .collect())
///     }
///     fn evaluate_candidates(&mut self, request: CandidateRequest<'_>) -> anyhow::Result<Vec<f64>> {
///         // Each side holds one site here, so a candidate is one coordinate.
///         let value = |side: tensor4all_treetci::CandidateSide<'_>, c: usize| {
///             (side.candidates[c][0] + 1) as f64
///         };
///         Ok(request
///             .entries()
///             .map(|(i, j)| value(request.left, i) * value(request.right, j))
///             .collect())
///     }
/// }
///
/// let result = crossinterpolate2_with_evaluator::<f64, _, _, _>(
///     &mut Product, vec![3, 3], TreeTciGraph::linear_chain(2)?, vec![vec![0, 0]],
///     TreeTciOptions { seed: Some(0), ..Default::default() }, None, &DefaultProposer, &mut (),
/// )?;
/// assert_eq!(result.ranks.last().copied(), Some(1));
/// let dense = result.treetn.contract_to_tensor()?;
/// let expected: Vec<f64> = (0..9).map(|k| ((k % 3 + 1) * (k / 3 + 1)) as f64).collect();
/// let expected = tensor4all_core::IdxTensor::from_dense(dense.indices().to_vec(), expected)?;
/// assert!(dense.sub(&expected)?.maxabs()? < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait TreeTciBatchEvaluator<T> {
    /// The evaluator's error, recovered from the source chain of the
    /// returned [`TreeTciError`](crate::TreeTciError).
    type Error: Into<anyhow::Error>;

    /// Evaluate a flat batch of global points, one value per point in point
    /// order, exactly as the closures of the flat entries do.
    ///
    /// # Errors
    ///
    /// The implementation's own [`Self::Error`], for example a point the
    /// target cannot evaluate. TreeTCI stops and returns it as
    /// [`crate::TreeTciError::Operation`], with this error in the source chain.
    fn evaluate_points(&mut self, batch: GlobalIndexBatch<'_>) -> Result<Vec<T>, Self::Error>;

    /// Evaluate the requested entries of one candidate matrix.
    ///
    /// Returns [`CandidateRequest::n_entries`] values: for
    /// [`CandidateEntries::All`] the `n_left x n_right` matrix column-major
    /// with the left candidate fastest, for [`CandidateEntries::Pairs`] one
    /// value per pair in the given order. [`CandidateRequest::entry`] gives
    /// the `(left, right)` candidates of each returned value in both cases.
    /// The default is [`CandidateRequest::evaluate_as_points`] over
    /// [`Self::evaluate_points`].
    ///
    /// # Errors
    ///
    /// The implementation's own [`Self::Error`], which TreeTCI returns as
    /// [`crate::TreeTciError::Operation`] with this error in the source chain.
    /// A value count that differs from [`CandidateRequest::n_entries`] is
    /// refused as [`crate::TreeTciError::Operation`] with the same diagnostic
    /// as the flat path.
    fn evaluate_candidates(
        &mut self,
        request: CandidateRequest<'_>,
    ) -> Result<Vec<T>, Self::Error> {
        request.evaluate_as_points(|batch| self.evaluate_points(batch))
    }
}

/// One candidate matrix and the entries TreeTCI needs from it.
///
/// `left` and `right` are the two sides of the matrix; together they cover
/// every site exactly once. Their `sites` are TreeTCI site numbers in the
/// subtree key's order; they equal positions in a
/// [`TreeTNCachedEvaluator`](tensor4all_treetn::TreeTNCachedEvaluator)'s
/// index list only when that evaluator was built with its indices in TreeTCI
/// site order, and any site order is accepted on both sides. TreeTCI builds
/// the requests: a request is never empty, and its candidates were checked
/// against the sites' local dimensions.
///
/// # Examples
///
/// ```
/// use tensor4all_treetci::{
///     crossinterpolate2_with_evaluator, CandidateEntries, CandidateRequest, DefaultProposer,
///     GlobalIndexBatch, TreeTciBatchEvaluator, TreeTciGraph, TreeTciOptions,
/// };
///
/// /// A constant target that records the shape of every request.
/// #[derive(Default)]
/// struct Recording { seen: Vec<(usize, usize, usize, usize, bool)> }
/// impl TreeTciBatchEvaluator<f64> for Recording {
///     type Error = anyhow::Error;
///     fn evaluate_points(&mut self, batch: GlobalIndexBatch<'_>) -> anyhow::Result<Vec<f64>> {
///         Ok(vec![1.0; batch.n_points()])
///     }
///     fn evaluate_candidates(&mut self, request: CandidateRequest<'_>) -> anyhow::Result<Vec<f64>> {
///         self.seen.push((
///             request.left.sites.len() + request.right.sites.len(),
///             request.left.candidates.len(),
///             request.right.candidates.len(),
///             request.n_entries(),
///             matches!(request.entries, CandidateEntries::All),
///         ));
///         Ok(vec![1.0; request.n_entries()])
///     }
/// }
///
/// let mut target = Recording::default();
/// crossinterpolate2_with_evaluator::<f64, _, _, _>(
///     &mut target, vec![2, 2, 2], TreeTciGraph::linear_chain(3)?, vec![vec![0, 0, 0]],
///     TreeTciOptions { max_iter: 1, seed: Some(0), ..Default::default() }, None,
///     &DefaultProposer, &mut (),
/// )?;
/// // Without a memo every request is a whole matrix, its sides cover the
/// // three sites, and it asks for n_left * n_right values.
/// assert!(!target.seen.is_empty());
/// for &(sites, n_left, n_right, n_entries, all) in &target.seen {
///     assert_eq!(sites, 3);
///     assert!(all);
///     assert_eq!(n_entries, n_left * n_right);
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct CandidateRequest<'a> {
    /// The left side: the subtree whose candidates index the rows.
    pub left: CandidateSide<'a>,
    /// The right side: the subtree whose candidates index the columns.
    pub right: CandidateSide<'a>,
    /// Which entries to evaluate, and in which order to return them.
    pub entries: CandidateEntries<'a>,
    n_sites: usize,
}

impl<'a> CandidateRequest<'a> {
    /// Build a request; TreeTCI has validated the sides and the entries.
    pub(crate) fn new(
        n_sites: usize,
        left: CandidateSide<'a>,
        right: CandidateSide<'a>,
        entries: CandidateEntries<'a>,
    ) -> Self {
        debug_assert_eq!(left.sites.len() + right.sites.len(), n_sites);
        Self {
            left,
            right,
            entries,
            n_sites,
        }
    }

    /// Number of values the evaluator must return: `n_left * n_right` for
    /// [`CandidateEntries::All`], the number of pairs for
    /// [`CandidateEntries::Pairs`].
    ///
    /// # Examples
    ///
    /// See [`TreeTciBatchEvaluator`].
    pub fn n_entries(&self) -> usize {
        match self.entries {
            CandidateEntries::Pairs(pairs) => pairs.len(),
            _ => self.left.candidates.len() * self.right.candidates.len(),
        }
    }

    /// The `(left, right)` candidate positions of the `k`-th returned value,
    /// or `None` when `k >= self.n_entries()`.
    ///
    /// For [`CandidateEntries::All`] the left position runs fastest.
    ///
    /// # Examples
    ///
    /// See [`TreeTciBatchEvaluator`].
    pub fn entry(&self, k: usize) -> Option<(usize, usize)> {
        match self.entries {
            CandidateEntries::Pairs(pairs) => pairs.get(k).copied(),
            _ => {
                let n_left = self.left.candidates.len();
                (k < self.n_entries()).then(|| (k % n_left, k / n_left))
            }
        }
    }

    /// The `(left, right)` candidate positions of every returned value, in the
    /// order the evaluator returns them: [`CandidateRequest::entry`] for
    /// `k = 0..self.n_entries()`.
    ///
    /// # Examples
    ///
    /// See [`TreeTciBatchEvaluator`].
    pub fn entries(&self) -> impl ExactSizeIterator<Item = (usize, usize)> + '_ {
        let n_left = self.left.candidates.len();
        let pairs = match self.entries {
            CandidateEntries::Pairs(pairs) => Some(pairs),
            _ => None,
        };
        (0..self.n_entries()).map(move |k| match pairs {
            Some(pairs) => pairs[k],
            None => (k % n_left, k / n_left),
        })
    }

    /// Number of sites of a global point; the two sides cover them all.
    ///
    /// # Examples
    ///
    /// See [`CandidateRequest`].
    pub fn n_sites(&self) -> usize {
        self.n_sites
    }

    /// Evaluate the request as flat points: assemble the requested global
    /// points in [`Self::entry`] order and call `evaluate` on batches of at
    /// most 65,536 points, concatenating the results.
    ///
    /// This is the default of [`TreeTciBatchEvaluator::evaluate_candidates`],
    /// and a fallback for an implementation that serves only some requests
    /// structurally (a split its own tree has no edge for, say). The points
    /// and their grouping into calls are those of the flat entries.
    ///
    /// # Errors
    ///
    /// The first error `evaluate` returns, unchanged. The method adds no error
    /// of its own: TreeTCI validated the request when it built it, so no
    /// candidate index is out of bounds.
    ///
    /// # Examples
    ///
    /// See [`TreeTciBatchEvaluator`].
    pub fn evaluate_as_points<T, E>(
        &self,
        mut evaluate: impl FnMut(GlobalIndexBatch<'_>) -> Result<Vec<T>, E>,
    ) -> Result<Vec<T>, E> {
        let n_entries = self.n_entries();
        if n_entries == 0 || self.n_sites == 0 {
            return Ok(Vec::new());
        }
        let chunk = EVALUATION_CHUNK_POINTS.min(n_entries);
        // TreeTCI checked this product when it built the request.
        let mut buffer = vec![0usize; self.n_sites * chunk];
        let mut values = Vec::new();
        let mut entries = self.entries();
        let mut start = 0;
        while start < n_entries {
            let count = chunk.min(n_entries - start);
            let data = &mut buffer[..count * self.n_sites];
            for (point, (left, right)) in data.chunks_exact_mut(self.n_sites).zip(&mut entries) {
                for (side, candidate) in [(self.left, left), (self.right, right)] {
                    for (&site, &value) in side.sites.iter().zip(&side.candidates[candidate]) {
                        point[site] = value;
                    }
                }
            }
            let chunk_values = evaluate(GlobalIndexBatch::from_checked(data, self.n_sites, count))?;
            if count == n_entries {
                // Single call: hand over the evaluator's buffer without a copy.
                return Ok(chunk_values);
            }
            if values.is_empty() {
                values.reserve_exact(n_entries);
            }
            values.extend(chunk_values);
            start += count;
        }
        Ok(values)
    }
}

#[cfg(test)]
mod tests;
