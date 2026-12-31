//! Post-hoc error estimation for tensor train approximations.
//!
//! After running [`crossinterpolate2`](crate::crossinterpolate2),
//! [`estimate_true_error`] can verify the approximation quality by
//! searching for multi-indices with large interpolation error via
//! [`floating_zone`] optimization.

use rand::Rng;
use tensor4all_core::{floating_zone_walk, MultiIndex, Scalar};
use tensor4all_simplett::{AbstractTensorTrain, SimpleTensorTrain, TTCache, TTScalar, Tensor3Ops};

use crate::error::{floating_zone_error, Result, TCIError};

/// Estimate the true interpolation error by searching for worst-case indices.
///
/// Launches [`floating_zone`] from `nsearch` random starting points (or
/// from explicit `initial_points`), returning all found (pivot, error)
/// pairs sorted by descending error.
///
/// This is useful as a post-hoc check: if the largest returned error is
/// below your tolerance, you can be more confident in the approximation.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorci::estimate_true_error;
/// use tensor4all_simplett::SimpleTensorTrain;
///
/// // Build a constant TT (value = 1.0) on a 4×4 grid
/// let tt = SimpleTensorTrain::<f64>::constant(&[4, 4], 1.0);
///
/// // Exact function differs from the constant
/// let f = |idx: &Vec<usize>| (idx[0] * idx[1]) as f64;
/// let mut rng = <rand_chacha::ChaCha8Rng as rand::SeedableRng>::seed_from_u64(0);
///
/// let errors = estimate_true_error(&tt, &f, 10, None, &mut rng).unwrap();
///
/// // Results are sorted by descending error
/// for w in errors.windows(2) {
///     assert!(w[0].1 >= w[1].1, "must be sorted descending");
/// }
///
/// // The worst-case error for |i*j - 1| on [0..4]x[0..4] is at (3,3): |9-1|=8
/// let (best_pivot, max_err) = &errors[0];
/// assert_eq!(*best_pivot, vec![3, 3]);
/// assert!((max_err - 8.0).abs() < 1e-10);
/// ```
///
/// # Arguments
///
/// * `tt` -- the tensor train approximation
/// * `f` -- the exact function
/// * `nsearch` -- number of random starting points (ignored when
///
///   `initial_points` is `Some`)
/// * `initial_points` -- explicit starting points for the search
/// * `rng` -- random number generator
///
/// # Returns
///
/// `Vec<(MultiIndex, f64)>` sorted by descending error, with duplicate
/// pivots removed.
///
/// # Errors
/// Returns [`TCIError::InvalidConfiguration`] for an invalid site dimension,
/// [`TCIError::InvalidPivot`] for an invalid starting point, or
/// [`TCIError::SimpleTensorTrain`] when tensor-train evaluation fails.
pub fn estimate_true_error<T, F, R>(
    tt: &SimpleTensorTrain<T>,
    f: &F,
    nsearch: usize,
    initial_points: Option<Vec<MultiIndex>>,
    rng: &mut R,
) -> Result<Vec<(MultiIndex, f64)>>
where
    T: Scalar + TTScalar,
    F: Fn(&MultiIndex) -> T,
    R: Rng + ?Sized,
{
    let site_dims: Vec<usize> = (0..tt.len())
        .map(|i| tt.site_tensor(i).site_dim())
        .collect();
    if site_dims.contains(&0) {
        return Err(TCIError::InvalidConfiguration {
            message: "tensor train contains a zero-dimensional site".to_string(),
        });
    }

    let points = if let Some(pts) = initial_points {
        pts
    } else {
        (0..nsearch)
            .map(|_| {
                site_dims
                    .iter()
                    .map(|&d| rng.random_range(0..d))
                    .collect::<MultiIndex>()
            })
            .collect()
    };

    let mut pivot_errors: Vec<(MultiIndex, f64)> = points
        .into_iter()
        .map(|init_p| floating_zone(tt, f, &site_dims, &init_p, f64::MAX))
        .collect::<Result<_>>()?;

    // Sort by descending error
    pivot_errors.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    dedup_pivots(&mut pivot_errors);

    Ok(pivot_errors)
}

/// Remove repeated pivots, keeping the first (highest-error) occurrence.
///
/// The input is ordered by descending error, so a plain [`Vec::dedup_by`]
/// would only collapse *adjacent* equal pivots: a pivot found from two starts
/// survives whenever another pivot with exactly the same error sorts between
/// the two copies. Deduplicating with a set keeps the contract independent of
/// the error values.
fn dedup_pivots(pivot_errors: &mut Vec<(MultiIndex, f64)>) {
    let mut seen = std::collections::HashSet::with_capacity(pivot_errors.len());
    pivot_errors.retain(|(pivot, _)| seen.insert(pivot.clone()));
}

/// Local search for the multi-index with the largest interpolation error.
///
/// Starting from `init_p`, sweeps through each site position, evaluating
/// all local indices while fixing the others, and picks the index with
/// the maximum error `|f(idx) - tt(idx)|`. Repeats until the error
/// stops increasing or `early_stop_tol` is exceeded.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorci::floating_zone;
/// use tensor4all_simplett::SimpleTensorTrain;
///
/// // Constant TT (value = 0.0) on a 4×4 grid
/// let tt = SimpleTensorTrain::<f64>::constant(&[4, 4], 0.0);
///
/// // f(i,j) = i * j, so TT error = |i*j|
/// let f = |idx: &Vec<usize>| (idx[0] * idx[1]) as f64;
/// let local_dims = vec![4, 4];
///
/// // Search from (2, 2) without early stopping
/// let (pivot, error) = floating_zone(&tt, &f, &local_dims, &vec![2, 2], f64::MAX).unwrap();
///
/// // Should find maximum error at (3, 3): |3*3 - 0| = 9
/// assert_eq!(pivot, vec![3, 3]);
/// assert!((error - 9.0).abs() < 1e-10);
/// ```
///
/// # Arguments
///
/// * `tt` -- the tensor train approximation
/// * `f` -- the exact function
/// * `local_dims` -- number of values each index can take
/// * `init_p` -- starting point; must fit `local_dims`. Randomized starts are
///   the caller's responsibility (`estimate_true_error` draws them from the
///   caller-owned RNG it is given)
/// * `early_stop_tol` -- stop early once the error exceeds this value
///
///   (use `f64::MAX` to search exhaustively)
///
/// # Returns
///
/// `(pivot, max_error)` -- the best multi-index found and its error.
///
/// # Errors
/// Returns [`TCIError::InvalidConfiguration`] for invalid dimensions,
/// [`TCIError::InvalidPivot`] for invalid coordinates, or
/// [`TCIError::SimpleTensorTrain`] when tensor-train evaluation fails.
pub fn floating_zone<T, F>(
    tt: &SimpleTensorTrain<T>,
    f: &F,
    local_dims: &[usize],
    init_p: &MultiIndex,
    early_stop_tol: f64,
) -> Result<(MultiIndex, f64)>
where
    T: Scalar + TTScalar,
    F: Fn(&MultiIndex) -> T,
{
    if local_dims.len() != tt.len() {
        return Err(TCIError::InvalidConfiguration {
            message: format!(
                "local_dims length {} does not match tensor train length {}",
                local_dims.len(),
                tt.len()
            ),
        });
    }
    if local_dims.contains(&0) {
        return Err(TCIError::InvalidConfiguration {
            message: "local_dims must contain only positive dimensions".to_string(),
        });
    }

    // The starting point is required: randomized starts are drawn by the
    // caller from a caller-owned RNG (`estimate_true_error` does this), so this
    // helper never consumes implicit entropy.
    if init_p.len() != local_dims.len() || init_p.iter().zip(local_dims).any(|(&i, &d)| i >= d) {
        return Err(TCIError::InvalidPivot {
            message: format!("initial pivot {init_p:?} does not fit local_dims {local_dims:?}"),
        });
    }

    let max_sweeps =
        local_dims
            .len()
            .checked_mul(10)
            .ok_or_else(|| TCIError::InvalidConfiguration {
                message: "local_dims sweep count overflowed usize".to_string(),
            })?;
    let mut tt_cache = TTCache::new(tt);
    let (pivot, error) = floating_zone_walk(
        local_dims,
        init_p,
        max_sweeps,
        early_stop_tol,
        |_scan_site: Option<usize>, points: &[MultiIndex]| {
            // Batch-evaluate the tensor train once per site scan; `f` is
            // evaluated pointwise (no batch API in this signature). The scan
            // site is unused here: this evaluator has no scan-structured fast
            // path to declare it to.
            let tt_values = tt_cache
                .evaluate_many(points, None)
                .map_err(TCIError::SimpleTensorTrain)?;
            let errors = points
                .iter()
                .zip(tt_values.iter())
                .map(|(point, &tt_value)| {
                    let diff = f(point) - tt_value;
                    diff.abs_val_from_sq(Scalar::abs_sq(diff))
                })
                .collect::<Vec<f64>>();
            Ok::<Vec<f64>, TCIError>(errors)
        },
    )
    .map_err(floating_zone_error)?;

    Ok((pivot, error))
}

#[cfg(test)]
mod tests;
