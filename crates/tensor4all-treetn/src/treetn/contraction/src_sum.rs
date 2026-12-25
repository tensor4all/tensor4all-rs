//! Parts of SRC that act on a sum of products `sum_p A X_p` (#1867).
//!
//! All terms share the probes, so the sum of their sketches is a sketch of the
//! sum. The schedules in `src_chain` and `src_tree` keep the environments and
//! projections per term; this module adds the sketches and watches how much of
//! the terms cancels. A single product is the case of one term, for which
//! nothing here adds, measures or refuses anything.

use anyhow::{Context, Result};
use tensor4all_core::TensorLike;

use super::src_probe::SrcOps;
use crate::error::{SrcSumBelowRounding, TreeTNOperationError};

/// Distance between the environments that `term` stores, for `depth`
/// environments in a row, or `None` if it stores all of them.
///
/// The first `cached_terms` terms store everything. The others compute the
/// missing environments again for every site, so a stride `k` holds about
/// `depth / k` of them and computes each one about `k / 2` more times.
pub(super) fn kept_stride(term: usize, cached_terms: usize, depth: usize) -> Option<usize> {
    (term >= cached_terms).then(|| ((depth as f64).sqrt().round() as usize).max(1))
}

/// Norms met while tensors `W_p` of the terms were added.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct SumNorms {
    /// `sum_p ||W_p||`.
    pub(super) terms: f64,
    /// `||sum_p W_p||`.
    pub(super) sum: f64,
    /// Whether one of the `W_p` has single precision. The probes have double
    /// precision, so this only happens in a network of one node.
    pub(super) single_precision: bool,
}

impl SumNorms {
    /// The norms of this and `other` as one block of columns.
    pub(super) fn joined(self, other: Self) -> Self {
        Self {
            terms: self.terms.hypot(other.terms),
            sum: self.sum.hypot(other.sum),
            single_precision: self.single_precision || other.single_precision,
        }
    }

    /// Norm estimates from a sketch with `width` columns.
    pub(super) fn per_column(self, width: usize) -> Self {
        let scale = (width as f64).sqrt().recip();
        Self {
            terms: scale * self.terms,
            sum: scale * self.sum,
            ..self
        }
    }

    /// Bound of the rounding error in this sum of tensors of the given `side`.
    /// The factor is the one of the rank decision of the sketch QR.
    fn rounding_error(self, side: usize) -> f64 {
        32.0 * epsilon(self.single_precision) * side as f64 * self.terms
    }
}

/// One batch of sketch columns: the tensor, its batch index, and the norms of
/// the sum. The norms are zero for a single term, where nothing can cancel.
pub(super) type SketchBatch<T> = (T, <T as tensor4all_core::TensorIndex>::Index, SumNorms);

/// Add the sketch batches `term_sketch(0..terms)` in the order of the terms.
///
/// Only the sum and one sketch are alive at a time.
pub(super) fn sum_sketches<T: TensorLike>(
    terms: usize,
    ops: &dyn SrcOps<T>,
    mut term_sketch: impl FnMut(usize) -> Result<(T, T::Index)>,
) -> Result<SketchBatch<T>> {
    let (sum, batch) = term_sketch(0)?;
    let (sum, norms) = add_terms(sum, terms, ops, |term| {
        let (sketch, own_batch) = term_sketch(term)?;
        // Every term labels its columns with its own index.
        sketch
            .replaceind(&own_batch, &batch)
            .map_err(Into::<anyhow::Error>::into)
    })
    .context("contract_src: sum of the sketches failed")?;
    Ok((sum, batch, norms))
}

/// Add `term_tensor(1..terms)` to `sum`, the tensor of the first term.
fn add_terms<T: TensorLike>(
    mut sum: T,
    terms: usize,
    ops: &dyn SrcOps<T>,
    mut term_tensor: impl FnMut(usize) -> Result<T>,
) -> Result<(T, SumNorms)> {
    if terms == 1 {
        return Ok((sum, SumNorms::default()));
    }
    let mut norms = SumNorms {
        terms: ops.norm(&sum)?,
        sum: 0.0,
        single_precision: sum.is_single_precision(),
    };
    for term in 1..terms {
        let tensor = term_tensor(term)?;
        norms.terms += ops.norm(&tensor)?;
        norms.single_precision |= tensor.is_single_precision();
        sum = ops.add(&sum, &tensor)?;
    }
    norms.sum = ops.norm(&sum)?;
    Ok((sum, norms))
}

/// Add the center tensors of the terms and record their norms.
pub(super) fn sum_centers<T: TensorLike>(
    terms: usize,
    cancellation: &mut Cancellation,
    ops: &dyn SrcOps<T>,
    mut term_center: impl FnMut(usize) -> Result<T>,
) -> Result<T> {
    let first = term_center(0)?;
    let (sum, norms) = add_terms(first, terms, ops, term_center)
        .context("contract_src: sum of the center tensors failed")?;
    cancellation.record(1, norms);
    Ok(sum)
}

/// How much larger the terms are than their sum, and the rounding error that
/// follows from it.
///
/// The terms and the sum are compared at the same place and under the same
/// probes. A function that a few probes see much too large, such as a narrow
/// peak, therefore does not look like one that cancels.
#[derive(Debug)]
pub(super) struct Cancellation {
    terms: usize,
    /// Largest `sum_p ||W_p|| / ||sum_p W_p||`; infinite if a sum was zero.
    factor: f64,
    /// Largest `sum_p ||W_p||`.
    term_norm: f64,
    /// Largest side of a sketch.
    side: usize,
    single_precision: bool,
}

impl Cancellation {
    pub(super) fn new(terms: usize) -> Self {
        Self {
            terms,
            factor: 1.0,
            term_norm: 0.0,
            side: 1,
            single_precision: false,
        }
    }

    pub(super) fn is_sum(&self) -> bool {
        self.terms > 1
    }

    /// Record the sum of a sketch with this larger `side`, or of the centers.
    pub(super) fn record(&mut self, side: usize, norms: SumNorms) {
        if norms.terms > 0.0 {
            self.factor = self.factor.max(norms.terms / norms.sum);
        }
        self.term_norm = self.term_norm.max(norms.terms);
        self.side = self.side.max(side);
        self.single_precision |= norms.single_precision;
    }

    /// Terms that are orthogonal to each other satisfy
    /// `sum_p ||W_p|| <= sqrt(P) ||sum_p W_p||`. The factor 2 leaves room for
    /// the random sketches, so such terms never count as cancelling.
    fn cancels(&self, factor: f64) -> bool {
        self.terms > 1 && factor > 2.0 * (self.terms as f64).sqrt()
    }

    /// Whether growing the sketch of one edge further would only add rounding
    /// error: its terms cancel, and `error` is not above the rounding error
    /// that they leave in the sum. `norms` are the ones per column.
    pub(super) fn sketch_is_rounding(&self, side: usize, norms: SumNorms, error: f64) -> bool {
        self.cancels(norms.terms / norms.sum) && error <= norms.rounding_error(side)
    }

    /// How much larger the rounding error of the sum is than that of one
    /// double-precision tensor of its norm. It is 1 if the terms do not cancel.
    pub(super) fn factor(&self) -> f64 {
        if self.cancels(self.factor) {
            self.factor * epsilon(self.single_precision) / f64::EPSILON
        } else {
            1.0
        }
    }

    /// Refuse a sum of norm `sum_norm` whose terms cancel so much that rounding
    /// exceeds the tolerance `atol + rtol * sum_norm`.
    pub(super) fn verify(&self, sum_norm: f64, atol: f64, rtol: f64) -> Result<()> {
        if !self.cancels(self.factor) {
            return Ok(());
        }
        // A sum of zero says nothing about the terms, even if an earlier sketch
        // of it was only close to zero.
        let term_norm = if self.factor.is_finite() && sum_norm > 0.0 {
            self.factor * sum_norm
        } else {
            self.term_norm
        };
        let tolerance = atol + rtol * sum_norm;
        let norms = SumNorms {
            terms: term_norm,
            sum: sum_norm,
            single_precision: self.single_precision,
        };
        let rounding_error = norms.rounding_error(self.side);
        if rounding_error <= tolerance {
            return Ok(());
        }
        Err(TreeTNOperationError::from(SrcSumBelowRounding {
            term_norm,
            sum_norm,
            rounding_error,
            tolerance,
        })
        .into())
    }
}

fn epsilon(single_precision: bool) -> f64 {
    if single_precision {
        f64::from(f32::EPSILON)
    } else {
        f64::EPSILON
    }
}

#[cfg(test)]
mod tests;
