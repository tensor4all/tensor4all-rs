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
    ThresholdScale,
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

/// How one bond of the compression sweep turns singular values into a rank.
#[derive(Clone, Copy)]
enum RankRule {
    /// The historical per-value cutoff: keep every leading value with
    /// `σ ≥ tolerance * σ_max` (relative) or `σ ≥ tolerance` (absolute).
    Legacy {
        tolerance: f64,
        normalize_error: bool,
    },
    /// An explicit [`SvdTruncationPolicy`], resolved by
    /// [`tensor4all_core::svd::compute_retained_rank`] so a policy keeps the
    /// same rank here as at every other truncation site.
    Policy(SvdTruncationPolicy),
}

/// SVD-based factorization for TT compression.
///
/// Returns the two factors, the retained rank and `Σ σ_dropped²` of this bond.
fn factorize_svd_impl<T>(
    matrix: &Matrix<T>,
    rank_rule: RankRule,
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

    // Determine rank from the sweep's rule and max_bond_dim
    let min_dim = m.min(n);
    let s_max = if !s_data.is_empty() { s_data[0] } else { 0.0 };

    let mut rank = match rank_rule {
        RankRule::Legacy {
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
        RankRule::Policy(policy) => {
            let rank = tensor4all_core::svd::compute_retained_rank(s_data.as_slice(), &policy);
            max_bond_dim.map_or(rank, |cap| rank.min(cap))
        }
    };
    rank = rank.max(1).min(min_dim.min(s_data.len()).max(1));

    // The dropped values are what the caller's Frobenius budget is spent on.
    let discarded_squared_weight: f64 = s_data[rank..min_dim.min(s_data.len())]
        .iter()
        .map(|value| value * value)
        .sum();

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

    Ok((left, right, rank, discarded_squared_weight))
}

/// Discarded weight of an SVD compression, bond by bond.
///
/// A compression call reports `Σ σ_dropped²` for every bond, so a caller gets
/// `‖F − F̃‖_F ≤ √total` without inner products between the compressed and the
/// original train (which cancel catastrophically near machine precision). The
/// bond weights add in quadrature because the sweep left-orthogonalizes first
/// and then truncates right-to-left.
///
/// # Examples
///
/// ```
/// use tensor4all_core::SvdTruncationPolicy;
/// use tensor4all_simplett::{AbstractTensorTrain, SimpleTensorTrain};
/// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
///
/// let mut backend = CpuBackend::with_threads(1)?;
/// let mut session = Session::new(backend.engine_mut());
/// let mut tt = SimpleTensorTrain::<f64>::constant(&[2, 2], 1.0);
/// let policy = SvdTruncationPolicy::new(0.1)
///     .with_absolute()
///     .with_squared_values()
///     .with_discarded_tail_sum();
/// let report = tt.compress_svd_with_session_policy(&mut session, policy, None)?;
/// assert_eq!(report.per_bond.len(), 1);
/// assert_eq!(report.total, 0.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct SvdTruncationReport {
    /// `Σ σ_dropped²` at each bond, indexed by bond: entry `b` belongs to the
    /// bond between site `b` and site `b + 1`.
    pub per_bond: Vec<f64>,
    /// Sum of [`per_bond`](Self::per_bond).
    pub total: f64,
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
            CompressionMethod::SVD => {
                return self.compress_svd_impl(options, None, &mut None).map(|_| ())
            }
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
            None,
            &mut Some(session),
        )
        .map(|_| ())
    }

    /// Compress in place by SVD under an explicit truncation policy, reporting
    /// the weight the truncation discarded.
    ///
    /// Unlike [`Self::compress_svd_with_session`], which always applies today's
    /// per-value cutoff, this accepts a
    /// [`SvdTruncationPolicy`](tensor4all_core::SvdTruncationPolicy) from
    /// `tensor4all-core`: the measure ([`SingularValueMeasure`](tensor4all_core::SingularValueMeasure)),
    /// the scale ([`ThresholdScale`](tensor4all_core::ThresholdScale)) and the
    /// rule ([`TruncationRule`](tensor4all_core::TruncationRule)) are resolved by
    /// `tensor4all_core` exactly as at every other truncation site.
    /// `TruncationRule::DiscardedTailSum` with
    /// `SingularValueMeasure::SquaredValue` and `ThresholdScale::Absolute`
    /// bounds the squared Frobenius error of one bond by `policy.threshold`.
    ///
    /// The returned [`SvdTruncationReport`] holds the discarded weight of every
    /// bond, so `‖F − F̃‖_F ≤ √report.total` in exact arithmetic. The rank is
    /// additionally capped by `max_bond_dim`, which keeps `None` unrestricted.
    ///
    /// # Errors
    ///
    /// Returns [`SimpleTensorTrainError::InvalidOperation`] for a nonfinite or
    /// negative policy threshold, a zero cap, invalid boundary bonds, or a
    /// failed SVD, matrix multiplication or allocation. Returns
    /// [`SimpleTensorTrainError::DimensionMismatch`] for inconsistent adjacent
    /// bonds after caller mutation of the site tensors.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::SvdTruncationPolicy;
    /// use tensor4all_simplett::{AbstractTensorTrain, SimpleTensorTrain};
    /// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
    ///
    /// let mut backend = CpuBackend::with_threads(1)?;
    /// let mut session = Session::new(backend.engine_mut());
    /// let mut tt = SimpleTensorTrain::<f64>::constant(&[2, 2, 2], 2.0)
    ///     .add(&SimpleTensorTrain::constant(&[2, 2, 2], 1.0))?;
    /// assert_eq!(tt.rank(), 2);
    /// let report = tt.compress_svd_with_session_policy(
    ///     &mut session,
    ///     SvdTruncationPolicy::new(1e-12),
    ///     None,
    /// )?;
    /// assert_eq!(tt.rank(), 1);
    /// assert!(report.total < 1e-24);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn compress_svd_with_session_policy(
        &mut self,
        session: &mut Session<'_>,
        policy: SvdTruncationPolicy,
        max_bond_dim: Option<usize>,
    ) -> Result<SvdTruncationReport>
    where
        T: Copy + BackendLinalgScalar + TensorScalar,
        f64: From<<T as TensorScalar>::Real>,
    {
        tensor4all_core::validate_svd_truncation_options(max_bond_dim, Some(policy)).map_err(
            |error| SimpleTensorTrainError::InvalidOperation {
                message: error.to_string(),
            },
        )?;
        self.compress_svd_impl(
            &CompressionOptions {
                method: CompressionMethod::SVD,
                tolerance: policy.threshold,
                max_bond_dim,
                normalize_error: matches!(policy.scale, ThresholdScale::Relative),
            },
            Some(policy),
            &mut Some(session),
        )
    }

    fn compress_svd_impl(
        &mut self,
        options: &CompressionOptions,
        policy: Option<SvdTruncationPolicy>,
        session: &mut Option<&mut Session<'_>>,
    ) -> Result<SvdTruncationReport>
    where
        T: BackendLinalgScalar,
        f64: From<<T as TensorScalar>::Real>,
    {
        if options.method != CompressionMethod::SVD {
            return Err(SimpleTensorTrainError::UnsupportedCompressionMethod {
                method: options.method,
            });
        }
        let bonds = self.site_tensors_mut().len().saturating_sub(1);
        let mut discarded_steps = Vec::with_capacity(2 * bonds);
        compress_chain_cores_mut(
            self.site_tensors_mut(),
            session,
            |session, matrix, left_orthogonal| {
                let (rank_rule, max_bond_dim) = match (left_orthogonal, policy) {
                    // The forward pass only moves the gauge; it truncates nothing.
                    (true, _) => (
                        RankRule::Legacy {
                            tolerance: 0.0,
                            normalize_error: true,
                        },
                        None,
                    ),
                    (false, Some(policy)) => (RankRule::Policy(policy), options.max_bond_dim),
                    (false, None) => (
                        RankRule::Legacy {
                            tolerance: options.tolerance,
                            normalize_error: options.normalize_error,
                        },
                        options.max_bond_dim,
                    ),
                };
                let (left, right, _, discarded) =
                    factorize_svd_impl(&matrix, rank_rule, max_bond_dim, left_orthogonal, session)?;
                discarded_steps.push(discarded);
                Ok((left, right))
            },
            multiply_for_sweep,
        )?;

        // The sweep runs the bonds forward and then backward; only the backward
        // (truncating) pass discards weight, and it visits the bonds in reverse.
        let mut per_bond = vec![0.0; bonds];
        for (step, &discarded) in discarded_steps[bonds..].iter().enumerate() {
            per_bond[bonds - 1 - step] = discarded;
        }
        let total = per_bond.iter().sum();
        Ok(SvdTruncationReport { per_bond, total })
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
