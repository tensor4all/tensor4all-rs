//! MPO (Matrix Product Operator) implementation
//!
//! An MPO represents a high-dimensional operator as a product of
//! 4D tensors with shape (left_bond, site_dim_1, site_dim_2, right_bond).

use super::error::{MPOError, Result};
use super::types::{tensor4_zeros, LocalIndex, Tensor4, Tensor4Ops};
use crate::einsum_helper::{einsum_tensors, row_vector_times_matrix, tensor_to_col_major_vec};
use crate::error::{checked_link_right_site, checked_site_index, SimpleTensorTrainError};
use crate::traits::TTScalar;
use tenferro_tensor::TensorValue;
use tensor4all_core::legacy::einsum_native_tensor_reads;
use tensor4all_tensorbackend::{invariant_violated, NativeEinsumPlan, NativeTensorReadInput};

/// Convert a shared index-validation error into the MPO error type.
fn into_mpo_error(error: SimpleTensorTrainError) -> MPOError {
    match error {
        SimpleTensorTrainError::IndexOutOfBounds { site, index, max } => {
            MPOError::IndexOutOfBounds { site, index, max }
        }
        other => MPOError::InvalidOperation {
            message: other.to_string(),
        },
    }
}

/// Matrix Product Operator representation
/// An MPO represents a high-dimensional operator as a product of
/// lower-dimensional tensors:
/// O[i1, j1, i2, j2, ..., iL, jL] = A1[i1, j1] * A2[i2, j2] * ... * AL[iL, jL]
/// where each Ak[ik, jk] is a matrix of shape (rk-1, rk) with physical indices ik, jk.
#[derive(Debug, Clone)]
pub struct MPO<T: TTScalar> {
    /// The tensors that make up the MPO
    /// Each tensor has shape (left_bond, site_dim_1, site_dim_2, right_bond)
    tensors: Vec<Tensor4<T>>,
}

impl<T: TTScalar> MPO<T> {
    /// Create a new MPO from a list of 4D tensors
    ///
    /// Each tensor should have shape (left_bond, site_dim_1, site_dim_2, right_bond)
    /// where the right_bond of tensor i equals the left_bond of tensor i+1.
    /// # Errors
    ///
    /// Returns [`MPOError::BondDimensionMismatch`] when adjacent bond
    /// dimensions disagree, or [`MPOError::InvalidBoundary`] when the first or
    /// last tensor does not have a unit boundary bond.
    ///
    pub fn new(tensors: Vec<Tensor4<T>>) -> Result<Self> {
        // Validate dimensions
        for i in 0..tensors.len().saturating_sub(1) {
            if tensors[i].right_dim() != tensors[i + 1].left_dim() {
                return Err(MPOError::BondDimensionMismatch {
                    site: i,
                    left_right: tensors[i].right_dim(),
                    right_left: tensors[i + 1].left_dim(),
                });
            }
        }

        // First tensor should have left_dim = 1
        if !tensors.is_empty() && tensors[0].left_dim() != 1 {
            return Err(MPOError::InvalidBoundary);
        }

        // Last tensor should have right_dim = 1
        if let Some(last) = tensors.last()
            && last.right_dim() != 1
        {
            return Err(MPOError::InvalidBoundary);
        }

        Ok(Self { tensors })
    }

    /// Create an MPO from tensors without dimension validation
    /// (for internal use when dimensions are known to be correct)
    pub(crate) fn from_tensors_unchecked(tensors: Vec<Tensor4<T>>) -> Self {
        Self { tensors }
    }

    /// Create an MPO representing the zero operator
    ///
    /// # Errors
    ///
    /// Returns [`MPOError::InvalidOperation`] when a site tensor shape product
    /// overflows `usize`, allocation fails, or the backend rejects the shape.
    pub fn zeros(site_dims: &[(usize, usize)]) -> Result<Self> {
        let tensors: Vec<Tensor4<T>> = site_dims
            .iter()
            .map(|&(d1, d2)| tensor4_zeros(1, d1, d2, 1))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { tensors })
    }

    /// Create an MPO representing a constant operator
    ///
    /// Each element O[i1, j1, i2, j2, ..., iL, jL] = value
    ///
    /// # Errors
    ///
    /// Returns [`MPOError::InvalidOperation`] when a site tensor shape product
    /// overflows `usize`, allocation fails, or the backend rejects the shape.
    pub fn constant(site_dims: &[(usize, usize)], value: T) -> Result<Self> {
        if site_dims.is_empty() {
            return Ok(Self {
                tensors: Vec::new(),
            });
        }

        let n = site_dims.len();
        let mut tensors = Vec::with_capacity(n);

        // First tensor: all ones
        let (d1, d2) = site_dims[0];
        let mut first = tensor4_zeros(1, d1, d2, 1)?;
        for s1 in 0..d1 {
            for s2 in 0..d2 {
                first.set4(0, s1, s2, 0, T::one());
            }
        }
        tensors.push(first);

        // Middle tensors: all ones (only if n > 2)
        if n > 2 {
            for &(d1, d2) in &site_dims[1..n - 1] {
                let mut tensor = tensor4_zeros(1, d1, d2, 1)?;
                for s1 in 0..d1 {
                    for s2 in 0..d2 {
                        tensor.set4(0, s1, s2, 0, T::one());
                    }
                }
                tensors.push(tensor);
            }
        }

        // Last tensor: multiply by value
        if n > 1 {
            let (d1, d2) = site_dims[n - 1];
            let mut last = tensor4_zeros(1, d1, d2, 1)?;
            for s1 in 0..d1 {
                for s2 in 0..d2 {
                    last.set4(0, s1, s2, 0, value);
                }
            }
            tensors.push(last);
        } else {
            // Single site: multiply the first (and only) tensor by value
            let (d1, d2) = site_dims[0];
            for s1 in 0..d1 {
                for s2 in 0..d2 {
                    let current = *tensors[0].get4(0, s1, s2, 0);
                    tensors[0].set4(0, s1, s2, 0, current * value);
                }
            }
        }

        Ok(Self { tensors })
    }

    /// Create an identity MPO (only when site_dim_1 == site_dim_2 at each site)
    ///
    /// The identity operator: O[i1, j1, ...] = delta(i1, j1) * delta(i2, j2) * ...
    /// # Errors
    ///
    /// Returns [`MPOError::InvalidOperation`] when a site tensor shape product
    /// overflows `usize`, allocation fails, or the backend rejects the shape.
    ///
    pub fn identity(site_dims: &[usize]) -> Result<Self> {
        if site_dims.is_empty() {
            return Ok(Self {
                tensors: Vec::new(),
            });
        }

        let mut tensors = Vec::with_capacity(site_dims.len());

        for &d in site_dims {
            let mut tensor = tensor4_zeros(1, d, d, 1)?;
            for s in 0..d {
                tensor.set4(0, s, s, 0, T::one());
            }
            tensors.push(tensor);
        }

        Ok(Self { tensors })
    }

    /// Number of sites (tensors) in the MPO
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Check if the MPO is empty
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Get the site tensor at position i
    ///
    /// # Panics
    ///
    /// Panics when `i >= self.len()`.
    pub fn site_tensor(&self, i: usize) -> &Tensor4<T> {
        &self.tensors[i]
    }

    /// Get mutable reference to the site tensor at position i
    ///
    /// # Panics
    ///
    /// Panics when `i >= self.len()`.
    pub fn site_tensor_mut(&mut self, i: usize) -> &mut Tensor4<T> {
        &mut self.tensors[i]
    }

    /// Get all site tensors
    pub fn site_tensors(&self) -> &[Tensor4<T>] {
        &self.tensors
    }

    /// Get mutable access to the site tensors
    pub fn site_tensors_mut(&mut self) -> &mut [Tensor4<T>] {
        &mut self.tensors
    }

    /// Bond dimensions along the links between tensors
    /// Returns a vector of length L-1 where L is the number of sites
    pub fn link_dims(&self) -> Vec<usize> {
        if self.len() <= 1 {
            return Vec::new();
        }
        (1..self.len())
            .map(|i| self.tensors[i].left_dim())
            .collect()
    }

    /// Bond dimension at the link between tensor i and i+1
    ///
    /// # Errors
    ///
    /// Returns [`MPOError::IndexOutOfBounds`] when `i + 1 >= len()`, including
    /// the `i == usize::MAX` overflow case.
    pub fn link_dim(&self, i: usize) -> Result<usize> {
        let right = checked_link_right_site(i, self.len()).map_err(into_mpo_error)?;
        Ok(self.tensors[right].left_dim())
    }

    /// Site dimensions (physical dimensions) for each tensor
    /// Returns a vector of (site_dim_1, site_dim_2) tuples
    pub fn site_dims(&self) -> Vec<(usize, usize)> {
        self.tensors
            .iter()
            .map(|t| (t.site_dim_1(), t.site_dim_2()))
            .collect()
    }

    /// Site dimensions at position i
    ///
    /// # Errors
    ///
    /// Returns [`MPOError::IndexOutOfBounds`] when `i >= len()`.
    pub fn site_dim(&self, i: usize) -> Result<(usize, usize)> {
        let i = checked_site_index(i, self.len()).map_err(into_mpo_error)?;
        Ok((self.tensors[i].site_dim_1(), self.tensors[i].site_dim_2()))
    }

    /// Maximum bond dimension (rank) of the MPO
    pub fn rank(&self) -> usize {
        let lds = self.link_dims();
        if lds.is_empty() {
            1
        } else {
            *lds.iter().max().unwrap_or(&1)
        }
    }

    /// Evaluate the MPO at a given index set
    ///
    /// indices should have length 2*L where L is the number of sites
    /// alternating between site_dim_1 and site_dim_2 indices:
    /// [i1, j1, i2, j2, ..., iL, jL]
    /// # Errors
    ///
    /// Returns [`MPOError::InvalidOperation`] when `indices` does not have two
    /// entries per site, when an intermediate contraction fails, or when the
    /// final contraction is not scalar; [`MPOError::Empty`] for an empty MPO;
    /// and [`MPOError::IndexOutOfBounds`] for an out-of-range physical index.
    ///
    pub fn evaluate(&self, indices: &[LocalIndex]) -> Result<T> {
        if indices.len() != 2 * self.len() {
            return Err(MPOError::InvalidOperation {
                message: format!(
                    "Expected {} indices (2*{}), got {}",
                    2 * self.len(),
                    self.len(),
                    indices.len()
                ),
            });
        }

        if self.is_empty() {
            return Err(MPOError::Empty);
        }

        // Start with the first tensor slice
        let first = &self.tensors[0];
        let i1 = indices[0];
        let j1 = indices[1];
        if i1 >= first.site_dim_1() || j1 >= first.site_dim_2() {
            return Err(MPOError::IndexOutOfBounds {
                site: 0,
                index: i1.max(j1),
                max: first.site_dim_1().max(first.site_dim_2()),
            });
        }

        // Vector of size right_dim
        let mut current: Vec<T> = first.slice_site(i1, j1);

        // Contract with remaining tensors
        for site in 1..self.len() {
            let tensor = &self.tensors[site];
            let i_k = indices[2 * site];
            let j_k = indices[2 * site + 1];
            if i_k >= tensor.site_dim_1() || j_k >= tensor.site_dim_2() {
                return Err(MPOError::IndexOutOfBounds {
                    site,
                    index: i_k.max(j_k),
                    max: tensor.site_dim_1().max(tensor.site_dim_2()),
                });
            }

            let slice = tensor.slice_site(i_k, j_k);
            current =
                row_vector_times_matrix(&current, &slice, tensor.left_dim(), tensor.right_dim())
                    .map_err(|err| MPOError::InvalidOperation {
                        message: format!("Failed to evaluate MPO at site {site}: {err}"),
                    })?;
        }

        // Should have a single element
        if current.len() != 1 {
            return Err(MPOError::InvalidOperation {
                message: format!(
                    "Final contraction resulted in {} elements, expected 1",
                    current.len()
                ),
            });
        }

        Ok(current[0])
    }

    /// Sum over all indices of the MPO
    ///
    /// Returns the scalar sum of every matrix-product-operator entry. Use this
    /// for small validation checks or algorithms that need the total operator
    /// weight without materializing the full operator.
    ///
    /// # Errors
    ///
    /// Returns [`MPOError::InvalidOperation`] when a tenferro-backed reduction
    /// or read fails, when an internally constructed MPO is inconsistent, or
    /// when the first core has a leading bond other than one. The leading bond
    /// is validated in [`MPO::new`], but [`MPO::site_tensors_mut`] can replace
    /// the first core afterwards; the same malformed state is refused here
    /// instead of being silently projected onto the `l == 0` component.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_simplett::mpo::MPO;
    ///
    /// let mpo = MPO::<f64>::constant(&[(2, 2)], 3.0).unwrap();
    /// let sum = mpo.sum().unwrap();
    /// assert!((sum - 12.0).abs() < 1e-10);
    /// ```
    #[allow(clippy::needless_range_loop)]
    pub fn sum(&self) -> Result<T> {
        if self.is_empty() {
            return Ok(T::zero());
        }

        // The reduction seeds `current` from the `l == 0` component of the first
        // core, so a leading bond above one would be silently projected away.
        // `MPO::new` rejects that shape, but `site_tensors_mut` can reintroduce it.
        if self.tensors[0].left_dim() != 1 {
            return Err(MPOError::InvalidOperation {
                message: format!(
                    "Leading bond dimension is {}, expected 1",
                    self.tensors[0].left_dim()
                ),
            });
        }

        // Start with sum over first tensor
        let first = &self.tensors[0];
        let mut current =
            tensor_to_col_major_vec(&einsum_tensors("lstr->r", &[first.as_inner()]).map_err(
                |err| MPOError::InvalidOperation {
                    message: format!("Failed to sum first MPO site: {err}"),
                },
            )?)
            .map_err(|err| MPOError::InvalidOperation {
                message: format!("Failed to read first MPO sum: {err}"),
            })?;

        // Contract with sums of remaining tensors
        for site in 1..self.len() {
            let tensor = &self.tensors[site];
            let site_sum = tensor_to_col_major_vec(
                &einsum_tensors("lstr->lr", &[tensor.as_inner()]).map_err(|err| {
                    MPOError::InvalidOperation {
                        message: format!("Failed to sum MPO site {site}: {err}"),
                    }
                })?,
            )
            .map_err(|err| MPOError::InvalidOperation {
                message: format!("Failed to read MPO site {site} sum: {err}"),
            })?;
            current =
                row_vector_times_matrix(&current, &site_sum, tensor.left_dim(), tensor.right_dim())
                    .map_err(|err| MPOError::InvalidOperation {
                        message: format!("Failed to accumulate MPO sum at site {site}: {err}"),
                    })?;
        }

        if current.len() != 1 {
            return Err(MPOError::InvalidOperation {
                message: format!(
                    "Final MPO sum contraction resulted in {} elements, expected 1",
                    current.len()
                ),
            });
        }

        Ok(current[0])
    }

    /// Multiply the MPO by a scalar
    pub fn scale_mut(&mut self, factor: T) {
        if !self.tensors.is_empty() {
            let last = self.tensors.len() - 1;
            let tensor = &mut self.tensors[last];
            for l in 0..tensor.left_dim() {
                for s1 in 0..tensor.site_dim_1() {
                    for s2 in 0..tensor.site_dim_2() {
                        for r in 0..tensor.right_dim() {
                            let val = *tensor.get4(l, s1, s2, r);
                            tensor.set4(l, s1, s2, r, val * factor);
                        }
                    }
                }
            }
        }
    }

    /// Create a scaled copy of the MPO
    pub fn scale(&self, factor: T) -> Self {
        let mut result = self.clone();
        result.scale_mut(factor);
        result
    }

    /// Convert the MPO to a full tensor
    ///
    /// Returns a flat vector containing all tensor elements in column-major order,
    /// along with the shape (alternating site_dim_1, site_dim_2 dimensions).
    ///
    /// Warning: This can be very large for high-dimensional operators!
    ///
    /// # Errors
    /// Returns [`MPOError::InvalidOperation`] when the dense element count
    /// overflows or an evaluation fails.
    pub fn full_tensor(&self) -> Result<(Vec<T>, Vec<usize>)> {
        if self.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }

        let site_dims = self.site_dims();
        let shape: Vec<usize> = site_dims.iter().flat_map(|&(d1, d2)| [d1, d2]).collect();
        let total_size = shape.iter().try_fold(1usize, |acc, &dim| {
            acc.checked_mul(dim)
                .ok_or_else(|| MPOError::InvalidOperation {
                    message: "full tensor element count overflowed usize".to_string(),
                })
        })?;

        if total_size == 0 {
            return Ok((Vec::new(), shape));
        }

        // Physical strides fit the checked positive total_size; bond extents need separate checks.
        let first = &self.tensors[0];
        let mut bond_dim = first
            .left_dim()
            .checked_mul(first.right_dim())
            .ok_or_else(|| MPOError::InvalidOperation {
                message: "full tensor environment element count overflowed usize".to_string(),
            })?;
        let mut stride = first.site_dim_1() * first.site_dim_2();
        stride
            .checked_mul(bond_dim)
            .ok_or_else(|| MPOError::InvalidOperation {
                message: "full tensor environment element count overflowed usize".to_string(),
            })?;
        let backend_error = |message: String| MPOError::InvalidOperation { message };
        // Seed labr->lrab and fold (l,r) into the bond, retaining the previous
        // first-left-bond behavior for cores replaced through the mutable API.
        let first_read = NativeTensorReadInput::Borrowed(T::tensor_read(first.as_inner()));
        let mut environment =
            einsum_native_tensor_reads(&[(&first_read, &[0, 1, 2, 3])], &[0, 3, 1, 2])
                .map(TensorValue::from_tensor)
                .map_err(|error| backend_error(error.to_string()))?;
        // E[l,p] * A[l,a,b,r] -> E'[r,p,a,b]. Folding (p,a,b), with
        // a + d1*b at this site, preserves alternating axes and first-axis-fastest order.
        let plan = NativeEinsumPlan::new("lp,labr->rpab")
            .map_err(|error| backend_error(error.to_string()))?;
        for (site, tensor) in self.tensors.iter().enumerate().skip(1) {
            let left = tensor.left_dim();
            let right = tensor.right_dim();
            if left != bond_dim {
                return Err(MPOError::InvalidOperation {
                    message: format!(
                        "Failed to evaluate MPO at site {site}: bond dimension mismatch"
                    ),
                });
            }
            let dim = tensor.site_dim_1() * tensor.site_dim_2();
            let next_stride = stride * dim;
            next_stride
                .checked_mul(right)
                .ok_or_else(|| MPOError::InvalidOperation {
                    message: "full tensor environment element count overflowed usize".to_string(),
                })?;
            let prefix = environment
                .reshape_view([bond_dim, stride])
                .map_err(|error| backend_error(error.to_string()))?;
            let prefix_read = prefix.tensor_read().unwrap_or_else(|| {
                invariant_violated(
                    "preset-typed tensor view",
                    "a core tensor has no readable view",
                )
            });
            environment = tensor4all_core::legacy::native_einsum_plan_execute_reads(
                &plan,
                &[prefix_read, T::tensor_read(tensor.as_inner())],
            )
            .map(TensorValue::from_tensor)
            .map_err(|error| backend_error(error.to_string()))?;
            stride = next_stride;
            bond_dim = right;
        }
        if bond_dim != 1 {
            return Err(MPOError::InvalidOperation {
                message: format!("Final contraction resulted in {bond_dim} elements, expected 1"),
            });
        }

        let read = environment.tensor_read().unwrap_or_else(|| {
            invariant_violated(
                "preset-typed tensor view",
                "a core tensor has no readable view",
            )
        });
        let result = read
            .as_slice::<T>()
            .map_err(|error| backend_error(error.to_string()))?
            .to_vec();
        Ok((result, shape))
    }
}

#[cfg(test)]
mod tests;
