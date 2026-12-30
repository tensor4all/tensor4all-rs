//! Utility for optimizing the first pivot for tensor cross interpolation.
//!
//! A good initial pivot (where `|f|` is large) improves TCI convergence.
//! [`opt_first_pivot`] performs a greedy local search starting from a
//! user-supplied guess.

use tensor4all_core::{MultiIndex, Scalar};
use tensor4all_simplett::TTScalar;

/// Optimize the initial pivot by greedy coordinate-wise search.
///
/// Starting from `first_pivot`, sweeps through each dimension and replaces
/// the current index with whichever value maximizes `|f(pivot)|`. Repeats
/// until no improvement is found or `max_sweep` sweeps have been performed.
///
/// # Arguments
///
/// * `f` -- function to interpolate
/// * `local_dims` -- number of values each index can take
/// * `first_pivot` -- starting point for the search
/// * `max_sweep` -- maximum number of full sweeps (1000 is a safe default)
///
/// # Returns
///
/// The optimized pivot (multi-index with the largest `|f|` found).
///
/// # Examples
///
/// ```
/// use tensor4all_tensorci::opt_first_pivot;
///
/// let f = |idx: &Vec<usize>| (idx[0] as f64 + idx[1] as f64 + 1.0).powi(2);
/// let local_dims = vec![4, 4];
/// let start = vec![0, 0]; // f(0,0) = 1.0
///
/// let pivot = opt_first_pivot::<f64, _>(&f, &local_dims, &start, 1000);
/// // Should find the maximum: f(3,3) = 49.0
/// assert_eq!(pivot, vec![3, 3]);
/// ```
#[inline]
pub fn opt_first_pivot<T, F>(
    f: &F,
    local_dims: &[usize],
    first_pivot: &MultiIndex,
    max_sweep: usize,
) -> MultiIndex
where
    T: Scalar + TTScalar,
    F: Fn(&MultiIndex) -> T,
{
    let n = local_dims.len();
    let mut pivot = first_pivot.to_vec();
    let min_positive = T::min_positive();
    let min_abs = min_positive.sqrt();
    let mut best_value = f(&pivot);
    let mut best_sq = Scalar::abs_sq(best_value);
    let mut val_f = best_sq.sqrt();

    if !val_f.is_finite() || val_f < min_abs {
        return opt_first_pivot_cold(
            f,
            local_dims,
            pivot,
            ColdSearchState {
                best_value,
                best_sq,
                best_abs: Scalar::abs_val_from_sq(best_value, best_sq),
                max_sweep,
                start_sweep: 0,
                start_axis: 0,
                start_coordinate: 0,
                sweep_improved: false,
                pending: None,
            },
        );
    }

    for sweep in 0..max_sweep {
        let mut improved = false;
        for i in 0..n {
            for d in 0..local_dims[i] {
                let bak = pivot[i];
                pivot[i] = d;
                let value = f(&pivot);
                let value_sq = Scalar::abs_sq(value);
                let value_abs = value_sq.sqrt();
                if value_abs > val_f {
                    if !value_abs.is_finite() {
                        let stable_abs = Scalar::abs_val_from_sq(value, value_sq);
                        pivot[i] = bak;
                        return opt_first_pivot_cold(
                            f,
                            local_dims,
                            pivot,
                            ColdSearchState {
                                best_value,
                                best_sq,
                                best_abs: val_f,
                                max_sweep,
                                start_sweep: sweep,
                                start_axis: i,
                                start_coordinate: d + 1,
                                sweep_improved: improved,
                                pending: Some(PendingPivot {
                                    axis: i,
                                    coordinate: d,
                                    previous_coordinate: bak,
                                    value,
                                    value_sq,
                                    value_abs: stable_abs,
                                }),
                            },
                        );
                    }
                    val_f = value_abs;
                    best_value = value;
                    best_sq = value_sq;
                    pivot[i] = d;
                    improved = true;
                } else {
                    pivot[i] = bak;
                }
            }
        }
        if !improved {
            break;
        }
    }

    pivot
}

struct PendingPivot<T> {
    axis: usize,
    coordinate: usize,
    previous_coordinate: usize,
    value: T,
    value_sq: f64,
    value_abs: f64,
}

struct ColdSearchState<T> {
    best_value: T,
    best_sq: f64,
    best_abs: f64,
    max_sweep: usize,
    start_sweep: usize,
    start_axis: usize,
    start_coordinate: usize,
    sweep_improved: bool,
    pending: Option<PendingPivot<T>>,
}

#[cold]
#[inline(never)]
fn opt_first_pivot_cold<T, F>(
    f: &F,
    local_dims: &[usize],
    mut pivot: MultiIndex,
    mut state: ColdSearchState<T>,
) -> MultiIndex
where
    T: Scalar + TTScalar,
    F: Fn(&MultiIndex) -> T,
{
    for sweep in state.start_sweep..state.max_sweep {
        let first_axis = if sweep == state.start_sweep {
            state.start_axis
        } else {
            0
        };
        let mut improved = if sweep == state.start_sweep {
            state.sweep_improved
        } else {
            false
        };

        if sweep == state.start_sweep
            && let Some(candidate) = state.pending.take()
        {
            if candidate.value.abs_val_is_greater(
                candidate.value_sq,
                candidate.value_abs,
                state.best_value,
                state.best_sq,
                state.best_abs,
            ) {
                pivot[candidate.axis] = candidate.coordinate;
                state.best_value = candidate.value;
                state.best_sq = candidate.value_sq;
                state.best_abs = candidate.value_abs;
                improved = true;
            } else {
                pivot[candidate.axis] = candidate.previous_coordinate;
            }
        }

        for axis in first_axis..local_dims.len() {
            let first_coordinate = if sweep == state.start_sweep && axis == state.start_axis {
                state.start_coordinate
            } else {
                0
            };
            for coordinate in first_coordinate..local_dims[axis] {
                let previous_coordinate = pivot[axis];
                pivot[axis] = coordinate;
                let value = f(&pivot);
                let value_sq = Scalar::abs_sq(value);
                let value_abs = Scalar::abs_val_from_sq(value, value_sq);
                if value.abs_val_is_greater(
                    value_sq,
                    value_abs,
                    state.best_value,
                    state.best_sq,
                    state.best_abs,
                ) {
                    state.best_value = value;
                    state.best_sq = value_sq;
                    state.best_abs = value_abs;
                    improved = true;
                } else {
                    pivot[axis] = previous_coordinate;
                }
            }
        }

        if !improved {
            break;
        }
    }

    pivot
}

#[cfg(test)]
mod tests;
