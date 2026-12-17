//! Compression algorithms for tensor trains

use crate::einsum_helper::{tensor_to_col_major_vec, typed_tensor_from_col_major_slice};
use crate::error::{Result, SimpleTensorTrainError};
use crate::tensor::{col_major_data_to_tensor, Tensor3};
use crate::tensortrain::SimpleTensorTrain;
use crate::traits::TTScalar;
use tenferro_tensor::TensorScalar;
use tensor4all_core::legacy::mat_mul;
use tensor4all_core::{
    compress_chain_cores_mut, compress_chain_lu_mut, ChainCompressionError, ChainCore,
    ChainLuFactorization, ChainLuOptions, ColMajorArrayRef, Scalar, SvdTruncationPolicy,
};
use tensor4all_tensorbackend::{explicit::Session, BackendLinalgScalar, Matrix};

/// Matrix decomposition method used during TT compression.
///
/// The method controls how each bond is factored during the right-to-left
/// truncation sweep.
///
/// # Examples
///
/// ```
/// use tensor4all_simplett::CompressionMethod;
///
/// let method = CompressionMethod::default();
/// assert_eq!(method, CompressionMethod::LU);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CompressionMethod {
    /// Rank-revealing LU decomposition (default).
    ///
    /// Fast and robust for most use cases.
    #[default]
    LU,
    /// Cross-interpolation (CI) decomposition.
    ///
    /// Can be faster than LU for very large bond dimensions because it
    /// avoids dense matrix operations.
    CI,
    /// Singular value decomposition (SVD).
    ///
    /// Gives the optimal low-rank approximation (Eckart--Young theorem)
    /// but is more expensive than LU or CI.
    SVD,
}

/// Configuration for tensor train compression.
///
/// Controls the accuracy-vs-cost trade-off when reducing bond dimensions
/// via [`SimpleTensorTrain::compress`] or [`SimpleTensorTrain::compressed`].
///
/// # Fields
///
/// | Field | Default | Meaning |
/// |-------|---------|---------|
/// | `method` | `LU` | Decomposition algorithm (see [`CompressionMethod`]) |
/// | `tolerance` | `1e-12` | Relative truncation threshold per bond |
/// | `max_bond_dim` | `None` | Hard upper bound on any bond dimension |
/// | `normalize_error` | `true` | Whether `tolerance` is relative (`true`) or absolute (`false`) |
///
/// # Choosing `tolerance`
///
/// - `1e-12` (default): near machine precision, almost lossless.
/// - `1e-8` to `1e-6`: good for most scientific applications.
/// - `1e-4` to `1e-2`: aggressive compression, useful for exploratory work.
///
/// Tighter tolerances produce larger bond dimensions and slower evaluation.
///
/// # Examples
///
/// ```
/// use tensor4all_simplett::{CompressionOptions, CompressionMethod};
///
/// // Default: LU with tolerance 1e-12
/// let opts = CompressionOptions::default();
/// assert_eq!(opts.method, CompressionMethod::LU);
/// assert!((opts.tolerance - 1e-12).abs() < 1e-15);
/// assert_eq!(opts.max_bond_dim, None);
///
/// // Custom: SVD with moderate tolerance and bond dim cap
/// let opts = CompressionOptions {
///     method: CompressionMethod::SVD,
///     tolerance: 1e-6,
///     max_bond_dim: Some(50),
///     ..Default::default()
/// };
/// assert_eq!(opts.method, CompressionMethod::SVD);
/// ```
#[derive(Debug, Clone)]
pub struct CompressionOptions {
    /// Decomposition method (LU, CI, or SVD).
    pub method: CompressionMethod,
    /// Finite nonnegative truncation tolerance per bond. Zero keeps LU/CI
    /// pivots above a `1e-14` relative floor and every SVD singular value.
    ///
    /// With `normalize_error` (the default), singular values (or pivots)
    /// smaller than `tolerance * sigma_max` of that bond are discarded, so the
    /// threshold is relative. With `normalize_error` disabled the same
    /// tolerance is applied as an absolute threshold. Smaller values preserve
    /// more accuracy but produce larger bond dimensions.
    pub tolerance: f64,
    /// Hard upper bound on any bond dimension.
    ///
    /// Even if the tolerance would allow a larger rank, the bond dimension
    /// is capped at this value, which must be positive. `None` (default)
    /// means no limit.
    pub max_bond_dim: Option<usize>,
    /// Whether [`tolerance`](Self::tolerance) is relative to the bond scale.
    ///
    /// `true` (the default) discards singular values (or pivots) below
    /// `tolerance * sigma_max` of that bond. `false` discards those below
    /// `tolerance` itself, which is what a caller with an absolute error
    /// budget wants: the bond-wise discarded weight then bounds the elementwise
    /// error contribution of that bond directly, independent of the tensor
    /// scale.
    pub normalize_error: bool,
}

impl Default for CompressionOptions {
    fn default() -> Self {
        Self {
            method: CompressionMethod::LU,
            tolerance: 1e-12,
            max_bond_dim: None,
            normalize_error: true,
        }
    }
}

/// Truncation error of one policy-driven SVD compression call.
///
/// Returned by [`SimpleTensorTrain::compress_svd_with_policy`],
/// [`SimpleTensorTrain::compress_svd_with_policy_and_session`] and
/// [`SimpleTensorTrain::compressed_svd_with_policy`]. Every value is computed
/// from the singular values that the truncating (right-to-left) sweep
/// discarded, never from inner products of the compressed and the original
/// train, which cancel catastrophically for small errors.
///
/// The truncating sweep factorizes bond `b` with every core left of it
/// left-orthogonal and every core right of it right-orthogonal, so the bond
/// errors are mutually orthogonal and
/// `‖F − F̃‖_F <= truncation_error = sqrt(Σ_b discarded_norms[b]²)`.
///
/// # Examples
///
/// ```
/// use tensor4all_simplett::{AbstractTensorTrain, SimpleTensorTrain, Tensor3};
/// use tensor4all_core::SvdTruncationPolicy;
///
/// // Two cores whose two-site matrix is diag(1, 0.08, 0.08, 0.001).
/// let s = [1.0, 0.08, 0.08, 0.001];
/// let a = Tensor3::from_fn([1, 4, 4], |[_, i, k]| if i == k { 1.0 } else { 0.0 })?;
/// let b = Tensor3::from_fn([4, 4, 1], |[k, j, _]| if k == j { s[k] } else { 0.0 })?;
/// let mut tt = SimpleTensorTrain::new(vec![a, b])?;
///
/// // Frobenius budget 0.1: discard a tail with sum(sigma^2) <= 0.1^2.
/// let policy = SvdTruncationPolicy::new(0.01)
///     .with_absolute()
///     .with_squared_values()
///     .with_discarded_tail_sum();
/// let report = tt.compress_svd_with_policy(policy, None)?;
/// assert_eq!(tt.rank(), 2);
/// let expected = (0.08_f64 * 0.08 + 0.001 * 0.001).sqrt();
/// assert!((report.truncation_error - expected).abs() <= 1e-12 * expected);
/// assert_eq!(report.discarded_norms.len(), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct SvdTruncationReport {
    /// `sqrt(Σ σ_i²)` over the singular values discarded at each bond;
    /// entry `b` is the bond between sites `b` and `b + 1`. Empty for a train
    /// with fewer than two sites.
    pub discarded_norms: Vec<f64>,
    /// Truncation error of the whole call, `sqrt(Σ_b discarded_norms[b]²)`.
    /// It bounds the Frobenius norm of the difference between the input and
    /// the compressed train.
    pub truncation_error: f64,
}

impl SvdTruncationReport {
    fn from_discarded_norms(discarded_norms: Vec<f64>) -> Self {
        let truncation_error = discarded_norms
            .iter()
            .map(|norm| norm * norm)
            .sum::<f64>()
            .sqrt();
        Self {
            discarded_norms,
            truncation_error,
        }
    }
}

impl<T: TTScalar> ChainCore<T> for Tensor3<T> {
    type Error = SimpleTensorTrainError;

    fn view(&self) -> Result<ColMajorArrayRef<'_, T>> {
        let data = self.as_inner().host_data().map_err(|error| {
            SimpleTensorTrainError::InvalidOperation {
                message: format!("simplett tensors must be host-backed: {error}"),
            }
        })?;
        ColMajorArrayRef::new(data, self.dims())
            .map_err(ChainCompressionError::from)
            .map_err(SimpleTensorTrainError::from)
    }

    fn from_col_major(shape: [usize; 3], data: Vec<T>) -> Result<Self> {
        col_major_data_to_tensor(shape, data)
    }
}

impl From<ChainCompressionError> for SimpleTensorTrainError {
    fn from(error: ChainCompressionError) -> Self {
        match error {
            ChainCompressionError::BondMismatch { site, .. } => Self::DimensionMismatch { site },
            ChainCompressionError::Factorization(source) => Self::MatrixCI(source),
            error => Self::InvalidOperation {
                message: error.to_string(),
            },
        }
    }
}

/// The permutation that sorts `singular_values` in nonincreasing order, or `None` when they
/// already are.
///
/// SVD prefix truncation assumes nonincreasing singular values, but a backend may return them out
/// of order (tensor4all/faer#82). The ordered case costs one pass and no allocation. The
/// `tensor4all-core` SVD wrappers keep the same check.
/// `value` reads one entry as `f64`.
pub(crate) fn descending_order<S: Copy>(
    singular_values: &[S],
    value: impl Fn(S) -> f64,
) -> Option<Vec<usize>> {
    if singular_values
        .windows(2)
        .all(|pair| value(pair[0]) >= value(pair[1]))
    {
        return None;
    }
    let mut order: Vec<usize> = (0..singular_values.len()).collect();
    order.sort_by(|&left, &right| {
        value(singular_values[right]).total_cmp(&value(singular_values[left]))
    });
    Some(order)
}

/// SVD-based factorization for TT compression with the scalar-tolerance rule
/// of [`CompressionOptions`].
fn factorize_svd_impl<T>(
    matrix: &Matrix<T>,
    tolerance: f64,
    normalize_error: bool,
    max_bond_dim: Option<usize>,
    left_orthogonal: bool,
    session: &mut Option<&mut Session<'_>>,
) -> Result<(Matrix<T>, Matrix<T>, usize)>
where
    T: TTScalar + Scalar + Default + Copy + BackendLinalgScalar + TensorScalar,
    f64: From<<T as TensorScalar>::Real>,
{
    let (left, right, rank, _) = factorize_svd_ranked(
        matrix,
        SvdRankRule::Tolerance {
            tolerance,
            normalize_error,
        },
        max_bond_dim,
        left_orthogonal,
        session,
    )?;
    Ok((left, right, rank))
}

/// How [`factorize_svd_ranked`] picks the retained rank from the sorted spectrum.
#[derive(Debug, Clone, Copy)]
enum SvdRankRule<'a> {
    /// Keep the prefix with `sigma >= threshold`, where the threshold is
    /// `tolerance * sigma_max` with `normalize_error` and `tolerance` otherwise.
    Tolerance {
        tolerance: f64,
        normalize_error: bool,
    },
    /// Keep [`SvdTruncationPolicy::retained_rank`] values.
    Policy(&'a SvdTruncationPolicy),
}

/// SVD-based factorization for TT compression.
///
/// Returns `(left, right, rank, discarded_norm)`, where `discarded_norm` is
/// `sqrt(sum of sigma_i^2)` over the singular values that were not kept.
fn factorize_svd_ranked<T>(
    matrix: &Matrix<T>,
    rule: SvdRankRule<'_>,
    max_bond_dim: Option<usize>,
    left_orthogonal: bool,
    session: &mut Option<&mut Session<'_>>,
) -> Result<(Matrix<T>, Matrix<T>, usize, f64)>
where
    T: TTScalar + Scalar + Default + Copy + BackendLinalgScalar + TensorScalar,
    f64: From<<T as TensorScalar>::Real>,
{
    let m = matrix.nrows();
    let n = matrix.ncols();

    if m == 0 || n == 0 {
        return Err(crate::error::SimpleTensorTrainError::InvalidOperation {
            message: "Cannot factorize empty matrix".to_string(),
        });
    }

    let a_tensor = typed_tensor_from_col_major_slice(matrix.as_col_major_slice(), &[m, n])
        .map_err(|err| SimpleTensorTrainError::InvalidOperation {
            message: format!("Failed to prepare SVD input matrix: {err}"),
        })?;

    let svd_result = match session {
        Some(session) => session.svd_backend(&a_tensor),
        None => tensor4all_core::legacy::svd_backend(&a_tensor),
    }
    .map_err(|e| crate::error::SimpleTensorTrainError::InvalidOperation {
        message: format!("SVD computation failed: {e:?}"),
    })?;

    let u = Matrix::from_col_major_vec(
        svd_result.u().shape()[0],
        svd_result.u().shape()[1],
        tensor_to_col_major_vec(svd_result.u()).map_err(|err| {
            SimpleTensorTrainError::InvalidOperation {
                message: format!("Failed to read SVD left singular vectors: {err}"),
            }
        })?,
    );
    let s_data: Vec<f64> = tensor_to_col_major_vec(svd_result.s())
        .map_err(|err| SimpleTensorTrainError::InvalidOperation {
            message: format!("Failed to read SVD singular values: {err}"),
        })?
        .into_iter()
        .map(f64::from)
        .collect();
    let vt = Matrix::from_col_major_vec(
        svd_result.vt().shape()[0],
        svd_result.vt().shape()[1],
        tensor_to_col_major_vec(svd_result.vt()).map_err(|err| {
            SimpleTensorTrainError::InvalidOperation {
                message: format!("Failed to read SVD right singular vectors: {err}"),
            }
        })?,
    );

    // The prefix truncation below needs nonincreasing singular values; the backend may return
    // them out of order (tensor4all/faer#82), so read them and their vectors through `order`.
    let order = descending_order(&s_data, |value| value);
    let s_data: Vec<f64> = match &order {
        Some(order) => order.iter().map(|&p| s_data[p]).collect(),
        None => s_data,
    };
    let col = |j: usize| order.as_ref().map_or(j, |order| order[j]);

    // Determine rank based on tolerance and max_bond_dim
    let min_dim = m.min(n);
    let s_max = if !s_data.is_empty() { s_data[0] } else { 0.0 };

    let rank = match rule {
        SvdRankRule::Tolerance {
            tolerance,
            normalize_error,
        } => {
            let threshold = if normalize_error {
                tolerance * s_max
            } else {
                tolerance
            };

            let mut rank = 0;
            for &singular_value in s_data.iter().take(min_dim) {
                if max_bond_dim.is_some_and(|cap| rank >= cap) {
                    break;
                }
                if singular_value < threshold {
                    break;
                }
                rank += 1;
            }
            rank
        }
        SvdRankRule::Policy(policy) => {
            let spectrum = &s_data[..s_data.len().min(min_dim)];
            let rank = policy.retained_rank(spectrum).min(spectrum.len());
            max_bond_dim.map_or(rank, |cap| rank.min(cap))
        }
    };
    let rank = rank.max(1);
    let discarded_norm = s_data
        .iter()
        .take(min_dim)
        .skip(rank)
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();

    // Build result matrices
    let mut left = Matrix::zeros(m, rank);
    let mut right = Matrix::zeros(rank, n);

    if left_orthogonal {
        // Left = U[:, :rank], Right = diag(S[:rank]) * Vt[:rank, :]
        for i in 0..m {
            for j in 0..rank {
                left[[i, j]] = u[[i, col(j)]];
            }
        }
        for i in 0..rank {
            let sv = T::from_f64(s_data[i]);
            for j in 0..n {
                right[[i, j]] = sv * vt[[col(i), j]];
            }
        }
    } else {
        // Left = U[:, :rank] * diag(S[:rank]), Right = Vt[:rank, :]
        for i in 0..m {
            for j in 0..rank {
                let sv = T::from_f64(s_data[j]);
                left[[i, j]] = u[[i, col(j)]] * sv;
            }
        }
        for i in 0..rank {
            for j in 0..n {
                right[[i, j]] = vt[[col(i), j]];
            }
        }
    }

    Ok((left, right, rank, discarded_norm))
}

fn validate_policy(policy: SvdTruncationPolicy, max_bond_dim: Option<usize>) -> Result<()> {
    tensor4all_core::validate_svd_truncation_options(max_bond_dim, Some(policy)).map_err(|error| {
        SimpleTensorTrainError::InvalidOperation {
            message: format!("compression requires a valid truncation policy: {error}"),
        }
    })
}

fn validate_truncation(tolerance: f64, max_bond_dim: Option<usize>) -> Result<()> {
    if !tolerance.is_finite() || tolerance < 0.0 || max_bond_dim == Some(0) {
        return Err(SimpleTensorTrainError::InvalidOperation {
            message: "compression requires a finite nonnegative tolerance and a positive cap"
                .into(),
        });
    }
    Ok(())
}

// Execution selection is outside the numerical kernels; the sweep is shared.
fn multiply_for_sweep<T: tensor4all_tensorbackend::BlasMul>(
    session: &mut Option<&mut Session<'_>>,
    a: &Matrix<T>,
    b: &Matrix<T>,
) -> std::result::Result<Matrix<T>, tensor4all_tensorbackend::MatrixMulError> {
    match session {
        Some(session) => session.mat_mul(a, b),
        None => mat_mul(a, b),
    }
}

impl<T: TTScalar + Scalar + Default> SimpleTensorTrain<T> {
    /// Compress the tensor train **in place**, reducing bond dimensions.
    ///
    /// The algorithm performs two sweeps:
    /// 1. **Left-to-right**: orthogonalize each bond without truncation.
    /// 2. **Right-to-left**: truncate each bond according to `options`.
    ///
    /// After compression, the tensor train approximates the original within
    /// the specified tolerance while using smaller bond dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`SimpleTensorTrainError::InvalidOperation`] for a negative or
    /// nonfinite tolerance or `max_bond_dim: Some(0)`, before changing any
    /// tensor. Otherwise returns
    /// [`SimpleTensorTrainError::DimensionMismatch`] for inconsistent
    /// adjacent bonds after caller mutation, or
    /// [`SimpleTensorTrainError::MatrixCI`] when the LU/CI
    /// factorization fails, or
    /// [`SimpleTensorTrainError::InvalidOperation`] when the SVD factorization,
    /// a matrix multiply, or a tensor allocation fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_simplett::{SimpleTensorTrain, AbstractTensorTrain, CompressionOptions};
    ///
    /// // Add two constant TTs to get bond dim 2, then compress back to 1
    /// let a = SimpleTensorTrain::<f64>::constant(&[2, 3, 4], 1.0);
    /// let b = SimpleTensorTrain::<f64>::constant(&[2, 3, 4], 2.0);
    /// let mut sum = a.add(&b).unwrap(); // bond dim = 2
    /// assert_eq!(sum.rank(), 2);
    ///
    /// sum.compress(&CompressionOptions::default()).unwrap();
    /// assert_eq!(sum.rank(), 1); // compressed back to optimal
    ///
    /// // Values are preserved: 1.0 + 2.0 = 3.0
    /// assert!((sum.evaluate(&[0, 0, 0]).unwrap() - 3.0).abs() < 1e-10);
    /// ```
    pub fn compress(&mut self, options: &CompressionOptions) -> Result<()>
    where
        T: tensor4all_core::MatrixLuciScalar + Copy + BackendLinalgScalar + TensorScalar,
        f64: From<<T as TensorScalar>::Real>,
    {
        validate_truncation(options.tolerance, options.max_bond_dim)?;
        let factorization = match options.method {
            CompressionMethod::LU => ChainLuFactorization::RrLu,
            CompressionMethod::CI => ChainLuFactorization::Luci,
            CompressionMethod::SVD => return self.compress_svd_impl(options, &mut None),
        };
        compress_chain_lu_mut(
            self.site_tensors_mut(),
            &ChainLuOptions {
                tolerance: options.tolerance,
                max_bond_dim: options.max_bond_dim,
                normalize_error: options.normalize_error,
                factorization,
            },
        )
    }

    /// Compress in place by SVD on a caller-held session.
    ///
    /// `tolerance` is a finite nonnegative threshold relative to the largest
    /// singular value at each bond; `1e-12` is a nearly lossless default.
    /// `max_bond_dim` optionally imposes a positive rank cap. All decompositions
    /// and products use `session`, with the same sweeps and retained ranks as
    /// [`Self::compress`] with [`CompressionMethod::SVD`]. The scalar bounds
    /// require tensor storage (`TensorScalar`) and backend SVD and matrix
    /// multiplication (`BackendLinalgScalar`); LU/CI pivoting is not required.
    ///
    /// # Errors
    /// Returns [`SimpleTensorTrainError::InvalidOperation`] for an invalid
    /// tolerance, a zero cap, invalid boundary bonds, or failed SVD, matrix
    /// multiplication or allocation. Returns
    /// [`SimpleTensorTrainError::DimensionMismatch`] for inconsistent adjacent
    /// bonds after caller mutation of the site tensors.
    ///
    /// # Examples
    /// ```
    /// use tensor4all_simplett::{SimpleTensorTrain, AbstractTensorTrain};
    /// use tensor4all_tensorbackend::{CpuBackend, explicit::Session};
    /// let mut backend = CpuBackend::with_threads(1)?;
    /// let mut session = Session::new(backend.engine_mut());
    /// // The sum of two constants is stored with bond dimension 2 but has rank 1.
    /// let mut tt = SimpleTensorTrain::<f64>::constant(&[2, 2, 2], 2.0)
    ///     .add(&SimpleTensorTrain::constant(&[2, 2, 2], 1.0))?;
    /// assert_eq!(tt.rank(), 2);
    /// tt.compress_svd_with_session(&mut session, 1e-12, None)?;
    /// assert_eq!(tt.rank(), 1);
    /// for index in [[0, 0, 0], [1, 0, 1], [1, 1, 1]] {
    ///     assert!((tt.evaluate(&index)? - 3.0).abs() < 1e-12);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn compress_svd_with_session(
        &mut self,
        session: &mut Session<'_>,
        tolerance: f64,
        max_bond_dim: Option<usize>,
    ) -> Result<()>
    where
        T: Copy + BackendLinalgScalar + TensorScalar,
        f64: From<<T as TensorScalar>::Real>,
    {
        validate_truncation(tolerance, max_bond_dim)?;
        self.compress_svd_impl(
            &CompressionOptions {
                method: CompressionMethod::SVD,
                tolerance,
                max_bond_dim,
                normalize_error: true,
            },
            &mut Some(session),
        )
    }

    fn compress_svd_impl(
        &mut self,
        options: &CompressionOptions,
        session: &mut Option<&mut Session<'_>>,
    ) -> Result<()>
    where
        T: BackendLinalgScalar,
        f64: From<<T as TensorScalar>::Real>,
    {
        if options.method != CompressionMethod::SVD {
            return Err(SimpleTensorTrainError::UnsupportedCompressionMethod {
                method: options.method,
            });
        }
        compress_chain_cores_mut(
            self.site_tensors_mut(),
            session,
            |session, matrix, left_orthogonal| {
                let (tolerance, normalize_error, max_bond_dim) = if left_orthogonal {
                    (0.0, true, None)
                } else {
                    (
                        options.tolerance,
                        options.normalize_error,
                        options.max_bond_dim,
                    )
                };
                let (left, right, _) = factorize_svd_impl(
                    &matrix,
                    tolerance,
                    normalize_error,
                    max_bond_dim,
                    left_orthogonal,
                    session,
                )?;
                Ok((left, right))
            },
            multiply_for_sweep,
        )
    }

    /// Compress in place by SVD, truncating each bond by `policy`, and report
    /// the truncation error.
    ///
    /// The sweeps are those of [`Self::compress`] with
    /// [`CompressionMethod::SVD`]: a lossless left-orthogonalizing pass, then a
    /// right-to-left pass that truncates each bond. At each bond the retained
    /// rank is [`SvdTruncationPolicy::retained_rank`] of that bond's singular
    /// values, capped by `max_bond_dim`, and at least 1.
    ///
    /// For a Frobenius budget `‖F − F̃‖_F <= δ_b` per bond use
    /// `SvdTruncationPolicy::new(δ_b²).with_absolute().with_squared_values()
    /// .with_discarded_tail_sum()`. With `.with_relative()` instead the
    /// reference is the bond's `Σ σ_i²`, the squared norm of the train in
    /// that gauge (after the truncations of the bonds to its right), so
    /// `threshold = ε²` bounds each bond's discarded norm by `ε ‖F̃‖_F`.
    ///
    /// The per-value relative rule keeps `σ_i / σ_max > threshold` (strict),
    /// while the scalar tolerance of [`Self::compress`] keeps
    /// `σ_i >= tolerance · σ_max`; they differ on ties and on exact zeros with
    /// a zero threshold. They can also differ at a value one ulp away from the
    /// boundary, because one rule divides `σ_i / σ_max` and the other compares
    /// `σ_i` with the product `tolerance · σ_max`. The scalar-tolerance entry
    /// points are unchanged.
    ///
    /// # Arguments
    ///
    /// * `policy` - truncation policy; its threshold must be finite and
    ///   nonnegative.
    /// * `max_bond_dim` - optional positive rank cap.
    ///
    /// # Returns
    ///
    /// The per-bond discarded norms and the total truncation error, see
    /// [`SvdTruncationReport`].
    ///
    /// # Errors
    ///
    /// Returns [`SimpleTensorTrainError::InvalidOperation`] for an invalid
    /// policy threshold or `max_bond_dim: Some(0)`, before changing any
    /// tensor, and otherwise the errors of [`Self::compress`] with
    /// [`CompressionMethod::SVD`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_simplett::{AbstractTensorTrain, SimpleTensorTrain};
    /// use tensor4all_core::SvdTruncationPolicy;
    ///
    /// // A sum of two constants has rank 1, so nothing is discarded.
    /// let mut tt = SimpleTensorTrain::<f64>::constant(&[2, 3, 2], 2.0)
    ///     .add(&SimpleTensorTrain::constant(&[2, 3, 2], 1.0))?;
    /// let policy = SvdTruncationPolicy::new(1e-20)
    ///     .with_squared_values()
    ///     .with_discarded_tail_sum();
    /// let report = tt.compress_svd_with_policy(policy, None)?;
    /// assert_eq!(tt.rank(), 1);
    /// assert_eq!(report.discarded_norms.len(), 2);
    /// assert!(report.truncation_error < 1e-12);
    /// assert!((tt.evaluate(&[1, 2, 0])? - 3.0).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn compress_svd_with_policy(
        &mut self,
        policy: SvdTruncationPolicy,
        max_bond_dim: Option<usize>,
    ) -> Result<SvdTruncationReport>
    where
        T: Copy + BackendLinalgScalar + TensorScalar,
        f64: From<<T as TensorScalar>::Real>,
    {
        validate_policy(policy, max_bond_dim)?;
        self.compress_svd_policy_impl(&policy, max_bond_dim, &mut None)
    }

    /// [`Self::compress_svd_with_policy`] with every decomposition and product
    /// on a caller-held `session`.
    ///
    /// # Errors
    ///
    /// Returns [`SimpleTensorTrainError::InvalidOperation`] for a nonfinite or
    /// negative policy threshold or `max_bond_dim: Some(0)`, before changing
    /// any tensor, and otherwise the errors of [`Self::compress`] with
    /// [`CompressionMethod::SVD`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_simplett::{AbstractTensorTrain, SimpleTensorTrain, Tensor3};
    /// use tensor4all_core::SvdTruncationPolicy;
    /// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
    ///
    /// let mut backend = CpuBackend::with_threads(1)?;
    /// let mut session = Session::new(backend.engine_mut());
    /// // Two-site matrix diag(1, 0.5, 0.01): a per-value relative 0.1 drops 0.01.
    /// let s = [1.0, 0.5, 0.01];
    /// let a = Tensor3::from_fn([1, 3, 3], |[_, i, k]| if i == k { 1.0 } else { 0.0 })?;
    /// let b = Tensor3::from_fn([3, 3, 1], |[k, j, _]| if k == j { s[k] } else { 0.0 })?;
    /// let mut tt = SimpleTensorTrain::new(vec![a, b])?;
    /// let report = tt.compress_svd_with_policy_and_session(
    ///     &mut session,
    ///     SvdTruncationPolicy::new(0.1),
    ///     None,
    /// )?;
    /// assert_eq!(tt.rank(), 2);
    /// assert!((report.truncation_error - 0.01).abs() <= 1e-12 * 0.01);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn compress_svd_with_policy_and_session(
        &mut self,
        session: &mut Session<'_>,
        policy: SvdTruncationPolicy,
        max_bond_dim: Option<usize>,
    ) -> Result<SvdTruncationReport>
    where
        T: Copy + BackendLinalgScalar + TensorScalar,
        f64: From<<T as TensorScalar>::Real>,
    {
        validate_policy(policy, max_bond_dim)?;
        self.compress_svd_policy_impl(&policy, max_bond_dim, &mut Some(session))
    }

    /// Return a copy compressed by [`Self::compress_svd_with_policy`],
    /// together with its truncation error.
    ///
    /// # Errors
    ///
    /// Returns [`SimpleTensorTrainError::InvalidOperation`] for a nonfinite or
    /// negative policy threshold or `max_bond_dim: Some(0)`, and otherwise the
    /// errors of [`Self::compress`] with [`CompressionMethod::SVD`]; `self` is
    /// never changed.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_simplett::{AbstractTensorTrain, SimpleTensorTrain};
    /// use tensor4all_core::SvdTruncationPolicy;
    ///
    /// let tt = SimpleTensorTrain::<f64>::constant(&[2, 2], 1.0)
    ///     .add(&SimpleTensorTrain::constant(&[2, 2], 1.0))?;
    /// let (compressed, report) =
    ///     tt.compressed_svd_with_policy(SvdTruncationPolicy::new(1e-12), Some(1))?;
    /// assert_eq!(tt.rank(), 2);
    /// assert_eq!(compressed.rank(), 1);
    /// assert!(report.truncation_error < 1e-12);
    /// assert!((compressed.evaluate(&[1, 0])? - 2.0).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn compressed_svd_with_policy(
        &self,
        policy: SvdTruncationPolicy,
        max_bond_dim: Option<usize>,
    ) -> Result<(Self, SvdTruncationReport)>
    where
        T: Copy + BackendLinalgScalar + TensorScalar,
        f64: From<<T as TensorScalar>::Real>,
    {
        let mut result = self.clone();
        let report = result.compress_svd_with_policy(policy, max_bond_dim)?;
        Ok((result, report))
    }

    fn compress_svd_policy_impl(
        &mut self,
        policy: &SvdTruncationPolicy,
        max_bond_dim: Option<usize>,
        session: &mut Option<&mut Session<'_>>,
    ) -> Result<SvdTruncationReport>
    where
        T: BackendLinalgScalar,
        f64: From<<T as TensorScalar>::Real>,
    {
        // The truncating sweep visits the bonds from the right end to the left.
        let mut discarded_norms =
            Vec::with_capacity(self.site_tensors_mut().len().saturating_sub(1));
        compress_chain_cores_mut(
            self.site_tensors_mut(),
            session,
            |session, matrix, left_orthogonal| {
                let (left, right, _, discarded_norm) = if left_orthogonal {
                    factorize_svd_ranked(
                        &matrix,
                        SvdRankRule::Tolerance {
                            tolerance: 0.0,
                            normalize_error: true,
                        },
                        None,
                        true,
                        session,
                    )?
                } else {
                    factorize_svd_ranked(
                        &matrix,
                        SvdRankRule::Policy(policy),
                        max_bond_dim,
                        false,
                        session,
                    )?
                };
                if !left_orthogonal {
                    discarded_norms.push(discarded_norm);
                }
                Ok((left, right))
            },
            multiply_for_sweep,
        )?;
        discarded_norms.reverse();
        Ok(SvdTruncationReport::from_discarded_norms(discarded_norms))
    }

    /// Return a compressed copy of the tensor train (non-mutating).
    ///
    /// Equivalent to cloning and calling [`compress`](Self::compress).
    ///
    /// # Errors
    ///
    /// Returns [`SimpleTensorTrainError::InvalidOperation`] for a negative or
    /// nonfinite tolerance or `max_bond_dim: Some(0)`, before changing any
    /// tensor. Otherwise returns
    /// [`SimpleTensorTrainError::DimensionMismatch`] for inconsistent
    /// adjacent bonds after caller mutation, or
    /// [`SimpleTensorTrainError::MatrixCI`] when the LU/CI
    /// factorization fails, or
    /// [`SimpleTensorTrainError::InvalidOperation`] when the SVD factorization,
    /// a matrix multiply, or a tensor allocation fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_simplett::{SimpleTensorTrain, AbstractTensorTrain, CompressionOptions};
    ///
    /// // A tensor train with redundant bond dimension can be compressed
    /// let tt = SimpleTensorTrain::<f64>::constant(&[2, 3, 2], 1.0);
    ///
    /// let opts = CompressionOptions::default();
    /// let compressed = tt.compressed(&opts).unwrap();
    ///
    /// // The compressed TT has the same number of sites
    /// assert_eq!(compressed.len(), tt.len());
    ///
    /// // Evaluations agree
    /// let val_orig = tt.evaluate(&[0, 1, 0]).unwrap();
    /// let val_comp = compressed.evaluate(&[0, 1, 0]).unwrap();
    /// assert!((val_orig - val_comp).abs() < 1e-10);
    /// ```
    pub fn compressed(&self, options: &CompressionOptions) -> Result<Self>
    where
        T: tensor4all_core::MatrixLuciScalar + Copy + BackendLinalgScalar + TensorScalar,
        f64: From<<T as TensorScalar>::Real>,
    {
        let mut result = self.clone();
        result.compress(options)?;
        Ok(result)
    }
}

#[cfg(test)]
pub(crate) mod tests;
