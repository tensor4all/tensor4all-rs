//! Folded layout of a matrix-valued fit: the two matrix legs as open legs of
//! the end cores, `L` cores instead of `L + 2`.

use super::{
    check_physical_point, col_major_buffer, col_major_gemm, col_major_gemm_strided, MatrixShape,
    MatrixTCI2Result,
};
use crate::error::{Result, TCIError};
use crate::tensorci2::TCI2OptimizationResult;
use tensor4all_core::{MatrixLuciScalar, Scalar};
use tensor4all_simplett::error::{checked_link_right_site, checked_site_index};
use tensor4all_simplett::{
    tensor3_from_data, AbstractTensorTrain, SimpleTensorTrain, TTScalar, Tensor3, Tensor3Ops,
};
use tensor4all_tensorbackend::Matrix;

/// Matrix-valued fit with the matrix legs folded into the end cores.
///
/// A [`MatrixTCI2Result`] stores the fit on the chain `[rows, d_1, .., d_L,
/// cols]` with unit boundary bonds, `L + 2` cores. Folding contracts the row
/// core into the first physical core and the column core into the last one, so
/// the first core is `rows x d_1 x r_1`, the last `r_{L-1} x d_L x cols`, and
/// the interior cores are unchanged: `L` cores with the matrix indices as open
/// legs. For `L == 1` both ends fold into the single core `rows x d_1 x cols`.
/// The boundary bonds are no longer of unit size, so a folded train is not a
/// [`SimpleTensorTrain`], and this type deliberately does not implement
/// `AbstractTensorTrain` (its `sum` and `norm` assume unit boundary bonds, and
/// [`Self::evaluate`] returns a matrix, not a scalar). The inherent methods
/// mirror the trait's names instead.
///
/// A scalar fit folds to a 1 × 1 train: see [`TCI2OptimizationResult::to_folded`].
///
/// The cores are stored as [`Tensor3`] values, column-major `(left, site,
/// right)`; [`Self::site_tensors`] borrows them and [`Self::new`] builds a
/// train from cores directly. [`Self::from_tensor_train`] and
/// [`Self::to_tensor_train`] convert from and to the `L + 2` layout.
///
/// Folding represents **the same function**. It draws no new samples, does no
/// truncation and no recompression; the only arithmetic is one contraction
/// per end, done once by [`Self::from_tensor_train`] (which
/// [`MatrixTCI2Result::to_folded`] calls). Up to rounding in those two
/// contractions, [`Self::evaluate`] equals [`MatrixTCI2Result::evaluate`].
///
/// # Storage
///
/// With `r_0` the bond between the row core and the first physical core, the
/// leading end changes from `rows * r_0 + r_0 * d_1 * r_1` numbers to
/// `rows * d_1 * r_1`; the trailing end likewise. Folding **may grow** storage:
/// (for `L >= 2`) the leading end grows exactly when `rows * d_1 * r_1 > r_0 * (rows + d_1 * r_1)`,
/// and the trailing end when `d_L * r_{L-1} * cols > r_L * (cols + d_L * r_{L-1})`.
/// For example `rows = 8`, `d_1 = 2`, `r_0 = r_1 = 12` stores 192 numbers
/// instead of 12 * 8 + 12 * 2 * 12 = 384 (a shrink), while `r_0 = 2`, `r_1 = 12`
/// stores 192 instead of 16 + 48 = 64 (growth). In the measured fits (see
/// `docs/experiments/issue-1463`) the total changed by -0.3% to +4.0%; only
/// the corr 8x8 case grew. Compare
/// [`MatrixTCI2Result::retained_bytes`] with [`Self::retained_bytes`] for the
/// fit at hand. The `L + 2` layout stays the default everywhere; use the
/// folded one only when a caller asks for the matrix indices as open legs.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorci::{crossinterpolate2_matrix, MatrixShape, TCI2Options};
///
/// // F(x)[i, j] = (1 + i + 2 j) * (1 + x0 + x1), a non-symmetric 2 x 3 matrix.
/// let source = |points: &[Vec<usize>], out: &mut [f64]| {
///     for (p, x) in points.iter().enumerate() {
///         for j in 0..3 {
///             for i in 0..2 {
///                 out[p * 6 + i + 2 * j] = ((1 + i + 2 * j) * (1 + x[0] + x[1])) as f64;
///             }
///         }
///     }
/// };
/// let fit = crossinterpolate2_matrix::<f64, _>(
///     source,
///     MatrixShape { rows: 2, cols: 3 },
///     vec![3, 3],
///     vec![vec![1, 1, 1, 1]],
///     TCI2Options { tolerance: 1e-12, seed: Some(7), ..TCI2Options::default() },
/// )
/// .unwrap();
/// let folded = fit.to_folded().unwrap();
/// assert_eq!(folded.len(), 2); // L cores, not L + 2
/// assert_eq!(folded.shape(), MatrixShape { rows: 2, cols: 3 });
///
/// let m = folded.evaluate(&[2, 1]).unwrap();
/// let unfolded = fit.evaluate(&[2, 1]).unwrap();
/// for j in 0..3 {
///     for i in 0..2 {
///         assert!((m[[i, j]] - ((1 + i + 2 * j) * 4) as f64).abs() < 1e-9);
///         assert!((m[[i, j]] - unfolded[[i, j]]).abs() < 1e-9);
///     }
/// }
/// ```
#[derive(Debug, Clone)]
pub struct FoldedMatrixTT<T: Scalar + TTScalar> {
    shape: MatrixShape,
    cores: Vec<Tensor3<T>>,
}

impl<T: Scalar + TTScalar> FoldedMatrixTT<T> {
    /// Builds a folded train from its cores, validating them against `shape`.
    ///
    /// `site_tensors` are the `L` cores in chain order, each column-major
    /// `(left, site, right)`. The first `left` must equal `shape.rows`, the last
    /// `right` must equal `shape.cols`, and the `right` bond of every core must
    /// equal the `left` bond of the next. `L == 1` is allowed: the single core is
    /// `rows x d_1 x cols`.
    ///
    /// # Errors
    ///
    /// Returns [`TCIError::Empty`] when `site_tensors` is empty (`L == 0`) and
    /// [`TCIError::DimensionMismatch`] when the first `left` is not `rows`, the
    /// last `right` is not `cols`, or two adjacent bonds differ.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_simplett::tensor3_from_data;
    /// use tensor4all_tensorci::{FoldedMatrixTT, MatrixShape, TCIError};
    ///
    /// // M(x0, x1)[i, j] = (1 + i + x0) * (1 + j * x1), a rank-1 2 x 3 matrix function.
    /// let shape = MatrixShape { rows: 2, cols: 3 };
    /// let c0 = tensor3_from_data(vec![1.0, 2.0, 2.0, 3.0], 2, 2, 1).unwrap(); // [i, x0, 0]
    /// let c1 = tensor3_from_data(vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0], 1, 2, 3).unwrap(); // [0, x1, j]
    /// let folded = FoldedMatrixTT::new(vec![c0.clone(), c1], shape).unwrap();
    /// assert_eq!(folded.core_dims(), vec![[2, 2, 1], [1, 2, 3]]);
    ///
    /// let m = folded.evaluate(&[1, 1]).unwrap();
    /// for j in 0..3 {
    ///     for i in 0..2 {
    ///         assert_eq!(m[[i, j]], ((2 + i) * (1 + j)) as f64);
    ///     }
    /// }
    ///
    /// // The last core must end in `cols = 3`, not 1.
    /// assert!(matches!(
    ///     FoldedMatrixTT::new(vec![c0], shape),
    ///     Err(TCIError::DimensionMismatch { .. })
    /// ));
    /// assert!(matches!(
    ///     FoldedMatrixTT::<f64>::new(vec![], shape),
    ///     Err(TCIError::Empty)
    /// ));
    /// ```
    pub fn new(site_tensors: Vec<Tensor3<T>>, shape: MatrixShape) -> Result<Self> {
        let (Some(first), Some(last)) = (site_tensors.first(), site_tensors.last()) else {
            return Err(TCIError::Empty);
        };
        if first.left_dim() != shape.rows {
            return Err(TCIError::DimensionMismatch {
                message: format!(
                    "first core has left dimension {}, expected rows = {}",
                    first.left_dim(),
                    shape.rows
                ),
            });
        }
        if last.right_dim() != shape.cols {
            return Err(TCIError::DimensionMismatch {
                message: format!(
                    "last core has right dimension {}, expected cols = {}",
                    last.right_dim(),
                    shape.cols
                ),
            });
        }
        for (k, pair) in site_tensors.windows(2).enumerate() {
            if pair[0].right_dim() != pair[1].left_dim() {
                return Err(TCIError::DimensionMismatch {
                    message: format!(
                        "bond between cores {k} and {} differs: {} vs {}",
                        k + 1,
                        pair[0].right_dim(),
                        pair[1].left_dim()
                    ),
                });
            }
        }
        Ok(Self {
            shape,
            cores: site_tensors,
        })
    }

    /// Folds a unit-boundary chain `[rows, d_1, .., d_L, cols]` into `L` cores.
    ///
    /// `tt` is any [`SimpleTensorTrain`] with `L + 2` cores, `L >= 1`, whose
    /// first site has dimension `shape.rows` and last site dimension
    /// `shape.cols` (not only the chain of a fit). The row core is contracted
    /// into the first physical core and the column core into the last one, with
    /// plain column-major loops (no session, no einsum); interior cores are
    /// cloned unchanged. No truncation happens.
    ///
    /// Folding the chain of a [`MatrixTCI2Result`] this way gives exactly
    /// [`MatrixTCI2Result::to_folded`]. See [`Self::to_tensor_train`] for the
    /// inverse and its precise round-trip semantics.
    ///
    /// # Errors
    ///
    /// Returns [`TCIError::DimensionMismatch`] when `tt` has fewer than 3
    /// cores, its boundary bonds are not 1, its first or last site dimension
    /// differs from `shape.rows` or `shape.cols`, or a bond is inconsistent.
    /// Returns [`TCIError::InvalidOperation`] when a core is not host-backed and
    /// [`TCIError::SimpleTensorTrain`] when a folded core cannot be constructed.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_simplett::{tensor3_from_data, SimpleTensorTrain};
    /// use tensor4all_tensorci::{FoldedMatrixTT, MatrixShape, TCIError};
    ///
    /// // F(i, x, j) = (1 + i) * (1 + x) * (1 + j) on the chain [2, 2, 3].
    /// let shape = MatrixShape { rows: 2, cols: 3 };
    /// let row = tensor3_from_data(vec![1.0, 2.0], 1, 2, 1).unwrap();
    /// let mid = tensor3_from_data(vec![1.0, 2.0], 1, 2, 1).unwrap();
    /// let col = tensor3_from_data(vec![1.0, 2.0, 3.0], 1, 3, 1).unwrap();
    /// let tt = SimpleTensorTrain::new(vec![row, mid, col]).unwrap();
    ///
    /// let folded = FoldedMatrixTT::from_tensor_train(&tt, shape).unwrap();
    /// assert_eq!(folded.core_dims(), vec![[2, 2, 3]]); // L = 1: both ends fold into one core
    /// let m = folded.evaluate(&[1]).unwrap();
    /// for j in 0..3 {
    ///     for i in 0..2 {
    ///         assert_eq!(m[[i, j]], ((1 + i) * 2 * (1 + j)) as f64);
    ///     }
    /// }
    ///
    /// // The shape must match the chain's end sites.
    /// assert!(matches!(
    ///     FoldedMatrixTT::from_tensor_train(&tt, MatrixShape { rows: 3, cols: 2 }),
    ///     Err(TCIError::DimensionMismatch { .. })
    /// ));
    /// ```
    pub fn from_tensor_train(tt: &SimpleTensorTrain<T>, shape: MatrixShape) -> Result<Self> {
        let MatrixShape { rows, cols } = shape;
        let chain = tt.site_tensors();
        let n = chain.len();
        if n < 3 {
            return Err(TCIError::DimensionMismatch {
                message: format!(
                    "a folded train needs a chain [rows, d_1, .., d_L, cols] with L >= 1, got {n} cores"
                ),
            });
        }
        let (row_core, col_core) = (&chain[0], &chain[n - 1]);
        let interior = &chain[1..n - 1];
        if row_core.left_dim() != 1 || col_core.right_dim() != 1 {
            return Err(TCIError::DimensionMismatch {
                message: format!(
                    "boundary bonds must be 1, got {} and {}",
                    row_core.left_dim(),
                    col_core.right_dim()
                ),
            });
        }
        if row_core.site_dim() != rows || col_core.site_dim() != cols {
            return Err(TCIError::DimensionMismatch {
                message: format!(
                    "end site dimensions {} and {} differ from shape rows = {rows}, cols = {cols}",
                    row_core.site_dim(),
                    col_core.site_dim()
                ),
            });
        }
        if row_core.right_dim() != interior[0].left_dim()
            || interior[interior.len() - 1].right_dim() != col_core.left_dim()
        {
            return Err(TCIError::DimensionMismatch {
                message: "bond next to the row or column core is inconsistent".to_string(),
            });
        }

        // `row` is rows x r_0 and `col` is r_L x cols, both column-major.
        let row = col_major_buffer(row_core)?;
        let col = col_major_buffer(col_core)?;
        let last = interior.len() - 1;
        let mut cores = Vec::with_capacity(interior.len());
        for (k, core) in interior.iter().enumerate() {
            let [mut left, site, mut right] = *core.dims();
            let buf = col_major_buffer(core)?;
            let mut folded: Option<Vec<T>> = None;
            if k == 0 {
                // rows x r_0 times r_0 x (d_1 r_1): column-major (rows, d_1, r_1).
                folded = Some(col_major_gemm(row, rows, left, buf, site * right));
                left = rows;
            }
            if k == last {
                // (l d_L) x r_L times r_L x cols: column-major (l, d_L, cols).
                let current = folded.as_deref().unwrap_or(buf);
                folded = Some(col_major_gemm(current, left * site, right, col, cols));
                right = cols;
            }
            cores.push(match folded {
                Some(data) => tensor3_from_data(data, left, site, right)?,
                None => core.clone(),
            });
        }
        Self::new(cores, shape)
    }

    /// Unfolds to the unit-boundary chain `[rows, d_1, .., d_L, cols]` with
    /// `L + 2` cores.
    ///
    /// The row site becomes the identity core `1 x rows x rows` and the column
    /// site the identity core `cols x cols x 1`; the `L` folded cores follow
    /// unchanged (the first one read with `left = rows`, the last with
    /// `right = cols`). Nothing is contracted, so this is exact.
    ///
    /// Round trips: `from_tensor_train(&f.to_tensor_train()?, f.shape())` equals
    /// `f` core for core (the two end contractions multiply by an identity).
    /// The other direction, `to_tensor_train(from_tensor_train(tt))`, reproduces
    /// the same **function** as `tt` up to the rounding of the fold's two end
    /// contractions but not the same cores: the row and column cores of `tt`
    /// are absorbed and come back as identities.
    ///
    /// # Errors
    ///
    /// Returns [`TCIError::SimpleTensorTrain`] when a core cannot be
    /// constructed.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_simplett::{tensor3_from_data, AbstractTensorTrain};
    /// use tensor4all_tensorci::{FoldedMatrixTT, MatrixShape};
    ///
    /// // A single folded core 2 x 2 x 3: M(x)[i, j] = 1 + i + x + 3 j.
    /// let shape = MatrixShape { rows: 2, cols: 3 };
    /// let data: Vec<f64> = (0..3)
    ///     .flat_map(|j| (0..2).flat_map(move |x| (0..2).map(move |i| (1 + i + x + 3 * j) as f64)))
    ///     .collect();
    /// let core = tensor3_from_data(data, 2, 2, 3).unwrap();
    /// let folded = FoldedMatrixTT::new(vec![core], shape).unwrap();
    ///
    /// let tt = folded.to_tensor_train().unwrap();
    /// assert_eq!(tt.site_dims(), vec![2, 2, 3]); // [rows, d_1, cols]
    /// assert_eq!(tt.link_dims(), vec![2, 3]);
    /// for j in 0..3 {
    ///     for x in 0..2 {
    ///         for i in 0..2 {
    ///             assert_eq!(tt.evaluate(&[i, x, j]).unwrap(), (1 + i + x + 3 * j) as f64);
    ///         }
    ///     }
    /// }
    ///
    /// // Folding it back gives the same cores.
    /// let again = FoldedMatrixTT::from_tensor_train(&tt, shape).unwrap();
    /// assert_eq!(again.site_tensors(), folded.site_tensors());
    /// ```
    pub fn to_tensor_train(&self) -> Result<SimpleTensorTrain<T>> {
        let MatrixShape { rows, cols } = self.shape;
        let mut cores = Vec::with_capacity(self.cores.len() + 2);
        cores.push(tensor3_from_data(identity_data(rows), 1, rows, rows)?);
        cores.extend(self.cores.iter().cloned());
        cores.push(tensor3_from_data(identity_data(cols), cols, cols, 1)?);
        Ok(SimpleTensorTrain::new(cores)?)
    }

    /// Matrix shape of the represented function.
    pub fn shape(&self) -> MatrixShape {
        self.shape
    }

    /// Number of cores, equal to the number of physical sites `L`.
    pub fn len(&self) -> usize {
        self.cores.len()
    }

    /// Whether there are no cores. It is never true for a constructed value
    /// ([`Self::new`] and [`Self::from_tensor_train`] require `L >= 1`); the
    /// method exists for symmetry with [`Self::len`].
    pub fn is_empty(&self) -> bool {
        self.cores.is_empty()
    }

    /// Borrows the core at site `i`, column-major `(left, site, right)`.
    ///
    /// # Panics
    ///
    /// Panics when `i >= self.len()`, like slice indexing and
    /// `AbstractTensorTrain::site_tensor`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_simplett::{tensor3_from_data, Tensor3Ops};
    /// use tensor4all_tensorci::{FoldedMatrixTT, MatrixShape};
    ///
    /// let core = tensor3_from_data(vec![1.0, 2.0, 3.0, 4.0], 2, 1, 2).unwrap();
    /// let folded = FoldedMatrixTT::new(vec![core], MatrixShape { rows: 2, cols: 2 }).unwrap();
    /// let core = folded.site_tensor(0);
    /// assert_eq!((core.left_dim(), core.site_dim(), core.right_dim()), (2, 1, 2));
    /// assert_eq!(*core.get3(1, 0, 0), 2.0);
    /// ```
    pub fn site_tensor(&self, i: usize) -> &Tensor3<T> {
        &self.cores[i]
    }

    /// Borrows all `L` cores in chain order.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_simplett::tensor3_from_data;
    /// use tensor4all_tensorci::{FoldedMatrixTT, MatrixShape};
    ///
    /// let c0 = tensor3_from_data(vec![1.0, 2.0], 2, 1, 1).unwrap();
    /// let c1 = tensor3_from_data(vec![3.0, 4.0, 5.0], 1, 1, 3).unwrap();
    /// let folded = FoldedMatrixTT::new(vec![c0.clone(), c1.clone()], MatrixShape { rows: 2, cols: 3 }).unwrap();
    /// assert_eq!(folded.site_tensors(), &[c0, c1][..]);
    /// ```
    pub fn site_tensors(&self) -> &[Tensor3<T>] {
        &self.cores
    }

    /// Consumes the train and returns its `L` cores without cloning them.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_simplett::tensor3_from_data;
    /// use tensor4all_tensorci::{FoldedMatrixTT, MatrixShape};
    ///
    /// let shape = MatrixShape { rows: 2, cols: 1 };
    /// let core = tensor3_from_data(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3, 1).unwrap();
    /// let folded = FoldedMatrixTT::new(vec![core.clone()], shape).unwrap();
    /// let cores = folded.into_site_tensors();
    /// assert_eq!(cores, vec![core]);
    /// // The cores build the same train again.
    /// assert_eq!(FoldedMatrixTT::new(cores, shape).unwrap().site_dims(), vec![3]);
    /// ```
    pub fn into_site_tensors(self) -> Vec<Tensor3<T>> {
        self.cores
    }

    /// Local dimensions `d_1, .., d_L` of the physical sites.
    pub fn site_dims(&self) -> Vec<usize> {
        self.cores.iter().map(|c| c.site_dim()).collect()
    }

    /// Local dimension `d_{i+1}` of the site at position `i`.
    ///
    /// # Errors
    ///
    /// Returns [`TCIError::SimpleTensorTrain`] wrapping
    /// `SimpleTensorTrainError::IndexOutOfBounds` when `i >= self.len()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_simplett::tensor3_from_data;
    /// use tensor4all_tensorci::{FoldedMatrixTT, MatrixShape};
    ///
    /// let core = tensor3_from_data(vec![0.0; 2 * 5 * 3], 2, 5, 3).unwrap();
    /// let folded = FoldedMatrixTT::new(vec![core], MatrixShape { rows: 2, cols: 3 }).unwrap();
    /// assert_eq!(folded.site_dim(0).unwrap(), 5);
    /// assert!(folded.site_dim(1).is_err());
    /// ```
    pub fn site_dim(&self, i: usize) -> Result<usize> {
        let i = checked_site_index(i, self.len())?;
        Ok(self.cores[i].site_dim())
    }

    /// Internal bond dimensions `r_1, .., r_{L-1}` (length `L - 1`).
    ///
    /// The open legs `rows` and `cols` are not bonds and are not listed.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_simplett::tensor3_from_data;
    /// use tensor4all_tensorci::{FoldedMatrixTT, MatrixShape};
    ///
    /// let c0 = tensor3_from_data(vec![0.0; 2 * 2 * 3], 2, 2, 3).unwrap();
    /// let c1 = tensor3_from_data(vec![0.0; 3 * 2 * 4], 3, 2, 4).unwrap();
    /// let c2 = tensor3_from_data(vec![0.0; 4 * 2 * 5], 4, 2, 5).unwrap();
    /// let folded = FoldedMatrixTT::new(vec![c0, c1, c2], MatrixShape { rows: 2, cols: 5 }).unwrap();
    /// assert_eq!(folded.link_dims(), vec![3, 4]);
    /// assert_eq!(folded.link_dim(1).unwrap(), 4);
    /// assert_eq!(folded.rank(), 4);
    /// ```
    pub fn link_dims(&self) -> Vec<usize> {
        self.cores[1..].iter().map(|c| c.left_dim()).collect()
    }

    /// Bond dimension between the cores at positions `i` and `i + 1`.
    ///
    /// # Errors
    ///
    /// Returns [`TCIError::SimpleTensorTrain`] wrapping
    /// `SimpleTensorTrainError::IndexOutOfBounds` when `i + 1 >= self.len()`
    /// (including `i == usize::MAX`).
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_simplett::tensor3_from_data;
    /// use tensor4all_tensorci::{FoldedMatrixTT, MatrixShape};
    ///
    /// let c0 = tensor3_from_data(vec![0.0; 2 * 2 * 7], 2, 2, 7).unwrap();
    /// let c1 = tensor3_from_data(vec![0.0; 7 * 2 * 3], 7, 2, 3).unwrap();
    /// let folded = FoldedMatrixTT::new(vec![c0, c1], MatrixShape { rows: 2, cols: 3 }).unwrap();
    /// assert_eq!(folded.link_dim(0).unwrap(), 7);
    /// assert!(folded.link_dim(1).is_err());
    /// ```
    pub fn link_dim(&self, i: usize) -> Result<usize> {
        let right = checked_link_right_site(i, self.len())?;
        Ok(self.cores[right].left_dim())
    }

    /// Largest internal bond dimension, `1` when `L == 1` (no internal bond).
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_simplett::tensor3_from_data;
    /// use tensor4all_tensorci::{FoldedMatrixTT, MatrixShape};
    ///
    /// // L == 1: the only bonds are the open legs rows = 2 and cols = 9, not counted.
    /// let core = tensor3_from_data(vec![0.0; 2 * 4 * 9], 2, 4, 9).unwrap();
    /// let folded = FoldedMatrixTT::new(vec![core], MatrixShape { rows: 2, cols: 9 }).unwrap();
    /// assert_eq!(folded.rank(), 1);
    /// ```
    pub fn rank(&self) -> usize {
        self.link_dims().into_iter().max().unwrap_or(1)
    }

    /// Shape `[left, site, right]` of every core, in chain order.
    ///
    /// The first `left` is `rows` and the last `right` is `cols`.
    pub fn core_dims(&self) -> Vec<[usize; 3]> {
        self.cores.iter().map(|c| *c.dims()).collect()
    }

    /// Bytes of core data: the sum of core sizes times `size_of::<T>()`.
    ///
    /// Counts the numbers of the cores only (no `Vec` headers or allocator
    /// overhead). The matching figure for the `L + 2` layout is
    /// [`MatrixTCI2Result::retained_bytes`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorci::{crossinterpolate2_matrix, MatrixShape, TCI2Options};
    ///
    /// let fit = crossinterpolate2_matrix::<f64, _>(
    ///     |points: &[Vec<usize>], out: &mut [f64]| {
    ///         for (p, x) in points.iter().enumerate() {
    ///             out[p * 2] = 1.0 + x[0] as f64;
    ///             out[p * 2 + 1] = 2.0;
    ///         }
    ///     },
    ///     MatrixShape { rows: 2, cols: 1 },
    ///     vec![3],
    ///     vec![],
    ///     TCI2Options { seed: Some(1), ..TCI2Options::default() },
    /// )
    /// .unwrap();
    /// let folded = fit.to_folded().unwrap();
    /// let numbers: usize = folded.core_dims().iter().map(|[l, s, r]| l * s * r).sum();
    /// assert_eq!(folded.retained_bytes(), numbers * std::mem::size_of::<f64>());
    /// ```
    pub fn retained_bytes(&self) -> usize {
        self.cores.iter().map(|c| c.len()).sum::<usize>() * std::mem::size_of::<T>()
    }

    /// Evaluates the `rows x cols` matrix at the physical point `x`.
    ///
    /// Same contract as [`MatrixTCI2Result::evaluate`]: one whole-matrix pass of
    /// plain column-major loops, result column-major.
    ///
    /// # Errors
    ///
    /// Returns [`TCIError::DimensionMismatch`] when `x.len()` differs from
    /// `L` and [`TCIError::IndexOutOfBounds`] when a coordinate is outside its
    /// local dimension.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorci::{crossinterpolate2_matrix, MatrixShape, TCI2Options, TCIError};
    ///
    /// let fit = crossinterpolate2_matrix::<f64, _>(
    ///     |points: &[Vec<usize>], out: &mut [f64]| {
    ///         for (p, x) in points.iter().enumerate() {
    ///             out[p * 2] = 1.0 + x[0] as f64;
    ///             out[p * 2 + 1] = 2.0;
    ///         }
    ///     },
    ///     MatrixShape { rows: 2, cols: 1 },
    ///     vec![3],
    ///     vec![],
    ///     TCI2Options { seed: Some(1), ..TCI2Options::default() },
    /// )
    /// .unwrap();
    /// let folded = fit.to_folded().unwrap(); // L == 1: a single core, 2 x 3 x 1
    /// assert_eq!(folded.core_dims(), vec![[2, 3, 1]]);
    /// let m = folded.evaluate(&[2]).unwrap();
    /// assert!((m[[0, 0]] - 3.0).abs() < 1e-9);
    /// assert!((m[[1, 0]] - 2.0).abs() < 1e-9);
    /// assert!(matches!(folded.evaluate(&[3]), Err(TCIError::IndexOutOfBounds { .. })));
    /// assert!(matches!(folded.evaluate(&[0, 0]), Err(TCIError::DimensionMismatch { .. })));
    /// ```
    pub fn evaluate(&self, x: &[usize]) -> Result<Matrix<T>> {
        check_physical_point(&self.site_dims(), x)?;
        let MatrixShape { rows, cols } = self.shape;
        let last = self.cores.len() - 1;
        // Every core is read in place from its column-major buffer. The slab at
        // coordinate `xk` of a `left x site x right` core starts at `left * xk`
        // with column stride `left * site` (see `col_major_gemm_strided`), so no
        // slab is copied; the only allocations are the products themselves.
        let first = &self.cores[0];
        let first_buf = col_major_buffer(first)?;
        let [_, first_site, first_right] = *first.dims();
        if last == 0 {
            // L == 1: the single core is rows x d_1 x cols and its slab is the
            // answer, so the output is that slab's runs.
            let mut out = Vec::with_capacity(rows * cols);
            for b in 0..cols {
                let start = rows * (x[0] + first_site * b);
                out.extend_from_slice(&first_buf[start..start + rows]);
            }
            return Ok(Matrix::from_col_major_vec(rows, cols, out));
        }
        let mut width = first_right;
        let mut current: Option<Vec<T>> = None;
        for (core, &xk) in self.cores[1..].iter().zip(&x[1..]) {
            let [left, site, right] = *core.dims();
            let buf = col_major_buffer(core)?;
            let next = match &current {
                // `current` is still the first core's slab: rows x width at x[0].
                None => col_major_gemm_strided(
                    first_buf,
                    rows * x[0],
                    rows * first_site,
                    rows,
                    width,
                    buf,
                    left * xk,
                    left * site,
                    right,
                ),
                Some(current) => col_major_gemm_strided(
                    current,
                    0,
                    rows,
                    rows,
                    width,
                    buf,
                    left * xk,
                    left * site,
                    right,
                ),
            };
            current = Some(next);
            width = right;
        }
        // `last >= 1`, so the loop ran and `current` holds the `rows x cols` product.
        let out = current.unwrap_or_default();
        Ok(Matrix::from_col_major_vec(rows, cols, out))
    }
}

/// Column-major `n x n` identity.
fn identity_data<T: Scalar>(n: usize) -> Vec<T> {
    let mut data = vec![T::zero(); n * n];
    for i in 0..n {
        data[i + n * i] = T::one();
    }
    data
}

impl<T: Scalar + TTScalar + Default + MatrixLuciScalar> MatrixTCI2Result<T> {
    /// Bytes of core data of the `L + 2` layout: the sum of core sizes times
    /// `size_of::<T>()`, comparable with [`FoldedMatrixTT::retained_bytes`].
    ///
    /// Counts the numbers of the cores only. It is not the sampling cache:
    /// [`MatrixSamplingStats::retained_bytes`](super::MatrixSamplingStats::retained_bytes)
    /// measures the cached source points. Returns `0` when the site tensors are
    /// unavailable.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_simplett::{AbstractTensorTrain, Tensor3Ops};
    /// use tensor4all_tensorci::{crossinterpolate2_matrix, MatrixShape, TCI2Options};
    ///
    /// let fit = crossinterpolate2_matrix::<f64, _>(
    ///     |points: &[Vec<usize>], out: &mut [f64]| {
    ///         for (p, x) in points.iter().enumerate() {
    ///             out[p * 2] = 1.0 + x[0] as f64;
    ///             out[p * 2 + 1] = 2.0;
    ///         }
    ///     },
    ///     MatrixShape { rows: 2, cols: 1 },
    ///     vec![3],
    ///     vec![],
    ///     TCI2Options { seed: Some(1), ..TCI2Options::default() },
    /// )
    /// .unwrap();
    /// let tt = fit.to_tensor_train().unwrap();
    /// let numbers: usize = tt
    ///     .site_tensors()
    ///     .iter()
    ///     .map(|c| c.left_dim() * c.site_dim() * c.right_dim())
    ///     .sum();
    /// assert_eq!(fit.retained_bytes(), numbers * std::mem::size_of::<f64>());
    /// ```
    pub fn retained_bytes(&self) -> usize {
        let tci = &self.result.tci;
        if !tci.is_site_tensors_available() {
            return 0;
        }
        let numbers: usize = (0..tci.local_dims().len())
            .map(|k| {
                let core = tci.site_tensor(k);
                core.left_dim() * core.site_dim() * core.right_dim()
            })
            .sum();
        numbers * std::mem::size_of::<T>()
    }

    /// Folds the matrix legs into the end cores: `L` cores instead of `L + 2`.
    ///
    /// Explicit and non-default; see [`FoldedMatrixTT`] for what folding is, for
    /// the storage effect and for the guarantee that the same
    /// function is represented. Costs one contraction per end, done here once.
    ///
    /// Storage **may grow**: an end core pair `rows * r_0 + r_0 * d_1 * r_1`
    /// becomes `rows * d_1 * r_1`, which is larger when `r_0` is small against
    /// `rows` and `d_1 * r_1` (e.g. corr 8x8 in the issue-1463 pilot grew by
    /// 4.0%). Check [`MatrixTCI2Result::retained_bytes`] against
    /// [`FoldedMatrixTT::retained_bytes`] before keeping the folded result.
    ///
    /// This is [`FoldedMatrixTT::from_tensor_train`] applied to
    /// [`MatrixTCI2Result::to_tensor_train`].
    ///
    /// # Errors
    ///
    /// Returns [`TCIError::InvalidOperation`] when the site tensors are
    /// unavailable, [`TCIError::SimpleTensorTrain`] when the chain cannot be
    /// built or a folded core cannot be constructed, and
    /// [`TCIError::DimensionMismatch`] or [`TCIError::InvalidOperation`] from
    /// [`FoldedMatrixTT::from_tensor_train`] (not expected for a fit, whose
    /// chain matches its shape by construction).
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorci::{crossinterpolate2_matrix, MatrixShape, TCI2Options};
    ///
    /// let fit = crossinterpolate2_matrix::<f64, _>(
    ///     |points: &[Vec<usize>], out: &mut [f64]| {
    ///         for (p, x) in points.iter().enumerate() {
    ///             out[p * 2] = 1.0 + x[0] as f64;
    ///             out[p * 2 + 1] = 2.0;
    ///         }
    ///     },
    ///     MatrixShape { rows: 2, cols: 1 },
    ///     vec![3, 3],
    ///     vec![],
    ///     TCI2Options { seed: Some(1), ..TCI2Options::default() },
    /// )
    /// .unwrap();
    /// let folded = fit.to_folded().unwrap();
    /// assert_eq!(folded.len(), 2);
    /// let dims = folded.core_dims();
    /// assert_eq!(dims[0][0], 2); // rows is the open left leg
    /// assert_eq!(dims[1][2], 1); // cols is the open right leg
    /// ```
    pub fn to_folded(&self) -> Result<FoldedMatrixTT<T>> {
        if !self.result.tci.is_site_tensors_available() {
            return Err(TCIError::InvalidOperation {
                message: "site tensors are not available".to_string(),
            });
        }
        FoldedMatrixTT::from_tensor_train(&self.to_tensor_train()?, self.shape)
    }
}

impl<T: Scalar + TTScalar + Default + MatrixLuciScalar> TCI2OptimizationResult<T> {
    /// The scalar fit as a 1 × 1 folded matrix train.
    ///
    /// The cores of [`TensorCI2::to_tensor_train`](crate::TensorCI2::to_tensor_train)
    /// are used unchanged: the unit outer bonds are the open legs of a 1 × 1
    /// matrix. No contraction and no copy beyond `to_tensor_train`. Use this to
    /// handle scalar and matrix fits ([`MatrixTCI2Result::to_folded`])
    /// uniformly. Do not pass a scalar train to
    /// [`FoldedMatrixTT::from_tensor_train`]: that expects the `L + 2` chain
    /// with row and column end sites.
    ///
    /// # Errors
    ///
    /// Returns [`TCIError::SimpleTensorTrain`] when the cores of the scalar train
    /// do not form a valid tensor train, for example after
    /// [`TensorCI2::invalidate_site_tensors`](crate::TensorCI2::invalidate_site_tensors)
    /// left zero-size cores.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_simplett::AbstractTensorTrain;
    /// use tensor4all_tensorci::{crossinterpolate2, MatrixShape, TCI2Options};
    ///
    /// let f = |idx: &Vec<usize>| (idx[0] + idx[1] + 1) as f64;
    /// let fit = crossinterpolate2::<f64, _, fn(&[Vec<usize>]) -> Vec<f64>>(
    ///     f,
    ///     None,
    ///     vec![4, 4],
    ///     vec![vec![3, 3]],
    ///     TCI2Options { tolerance: 1e-10, seed: Some(42), ..TCI2Options::default() },
    /// )
    /// .unwrap();
    /// let folded = fit.to_folded().unwrap();
    /// assert_eq!(folded.shape(), MatrixShape { rows: 1, cols: 1 });
    /// assert_eq!(folded.len(), 2); // same cores as the scalar train
    ///
    /// let m = folded.evaluate(&[2, 3]).unwrap();
    /// assert!((m[[0, 0]] - 6.0).abs() < 1e-9); // f(2, 3) = 2 + 3 + 1
    /// assert!((m[[0, 0]] - fit.tci.to_tensor_train().unwrap().evaluate(&[2, 3]).unwrap()).abs() < 1e-12);
    /// ```
    pub fn to_folded(&self) -> Result<FoldedMatrixTT<T>> {
        let tt = self.tci.to_tensor_train()?;
        FoldedMatrixTT::new(tt.into_site_tensors(), MatrixShape { rows: 1, cols: 1 })
    }
}

#[cfg(test)]
mod tests;
