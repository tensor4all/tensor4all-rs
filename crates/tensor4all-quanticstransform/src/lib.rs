#![warn(missing_docs)]
//! Quantics transformation operators for tensor train methods.
//!
//! This crate provides LinearOperator constructors for various transformations
//! in Quantics representation. It is a Rust port of transformation functionality
//! from [Quantics.jl](https://github.com/tensor4all/Quantics.jl).
//!
//! # Overview
//!
//! All transformations return `LinearOperator` from tensor4all-treetn for
//! consistent operator application to tensor train states.
//! Operators use their own input and output indices. Before applying an
//! operator to an existing state, replace the state's site indices with the
//! operator input indices from `get_input_mapping()`. The result then carries
//! the operator output indices.
//!
//! Fourier and cosine constructors are available with any supported CPU
//! provider. Enable `partitioned` for patched Fourier transforms and the
//! patched uniform cosine transform of real `f64` states, and disable default features
//! and select a provider explicitly to build without SimpleTT.
//!
//! ## Available Transformations
//!
//! - **Fourier Transform**: Quantics Fourier Transform (QFT)
//! - **Cosine Transform**: Native real `f64` periodic symmetric Quantics Cosine Transform (QCT)
//!
//! The default `simplett-transforms` feature provides the following operators.
//!
//! - **Flip**: f(x) = g(2^R - x)
//! - **Shift**: maps basis states as `|x> -> |x + offset>`; as a matrix action,
//!   `(M g)[x] = g[x - offset]` with the selected boundary condition
//! - **Phase Rotation**: f(x) = exp(i*θ*x) * g(x)
//! - **Cumulative Sum**: y_i = Σ_{j<i} x_j
//! - **Affine Transform**: y = A*x + b with rational coefficients
//! - **Constraint Row Normalization**: primitive integer rows for equality or
//!   halfspace constraints before deriving transform operators
//!
//! # Conventions
//!
//! - Quantics bits are big-endian by site: site 0 stores the most significant
//!   bit unless a function documents a different output ordering.
//! - The QFT output uses bit-reversed frequency order. A site configuration
//!   `(b_0, ..., b_{R-1})` corresponds to frequency
//!   `b_{R-1} * 2^{R-1} + ... + b_0`.
//! - Multi-variable operators use interleaved quantics encoding. At each bit
//!   site, the local index is `bit_var0 + 2 * bit_var1 + ...`.
//! - Each constructor family has a layout helper that returns, per operator
//!   node, the [`AxisBit`]s its input and output legs carry
//!   ([`NodeAxisBits`]): [`quantics_fourier_layout`],
//!   [`quantics_fourier_layout_multiaxis`], [`big_endian_layout`],
//!   [`big_endian_layout_multivar`] and `affine_layout`. The constructor builds
//!   its nodes from the same helper. The layout describes the operator as
//!   constructed; after `rename_nodes`, `transpose` or an edit of the
//!   operator the caller carries the map.
//! - `AffineParams::a()` returns column-major coefficients:
//!   `[[1, 2], [3, 4]]` is stored as `[1, 3, 2, 4]`.
//! - Dense materialization is appropriate only for small reference checks and
//!   debugging. Production-size tensor-network workflows should use local
//!   operator application and scalable residual checks.
//!
//! # Errors
//!
//! Constructors return an error when dimensions are invalid, a bit count would
//! overflow an integer representation, an affine matrix/vector shape is
//! inconsistent, boundary-condition restrictions cannot be satisfied, or an
//! internal tensor-train/operator conversion fails.
//!
//! # Example
//!
//! ```
//! use tensor4all_quanticstransform::{quantics_fourier_operator, FourierOptions};
//!
//! let op = quantics_fourier_operator(3, FourierOptions::forward()).unwrap();
//! assert_eq!(op.mpo().link_dims(), vec![2, 2]);
//! ```

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

#[cfg(feature = "simplett-transforms")]
mod affine;
mod common;
mod cosine;
#[cfg(feature = "simplett-transforms")]
mod cumsum;
#[cfg(feature = "simplett-transforms")]
mod difference_kernel;
#[cfg(feature = "simplett-transforms")]
mod flip;
mod fourier;
mod layout;
mod multiaxis_fourier;
#[cfg(feature = "partitioned")]
mod patched_cosine;
#[cfg(feature = "partitioned")]
mod patched_fourier;
#[cfg(feature = "simplett-transforms")]
mod phase_rotation;
#[cfg(feature = "simplett-transforms")]
mod shift;

mod error;

#[cfg(feature = "simplett-transforms")]
pub use affine::{
    affine_operator, affine_operator_interleaved, affine_transform_matrix,
    affine_transform_tensors_unfused, AffineParams, LinearConstraintRow, UnfusedTensorInfo,
};
pub use common::QuanticsOperator;
#[cfg(feature = "simplett-transforms")]
pub use common::{
    identity_mpo, tensortrain_to_linear_operator, tensortrain_to_linear_operator_asymmetric,
    BoundaryCondition, CarryDirection,
};
pub use cosine::{quantics_cosine_operator, CosineOptions};
#[cfg(feature = "simplett-transforms")]
pub use cumsum::{cumsum_operator, triangle_operator, TriangleType};
#[cfg(feature = "simplett-transforms")]
pub use difference_kernel::{difference_kernel_mpo, difference_kernel_operator};
pub use error::QuanticsTransformError;
#[cfg(feature = "simplett-transforms")]
pub use flip::{flip_operator, flip_operator_multivar};
pub use fourier::{quantics_fourier_operator, FTCore, FourierOptions};
#[cfg(feature = "simplett-transforms")]
pub use phase_rotation::{phase_rotation_operator, phase_rotation_operator_multivar};
#[cfg(feature = "simplett-transforms")]
pub use shift::{shift_operator, shift_operator_multivar};

#[cfg(feature = "simplett-transforms")]
pub use layout::affine_layout;
pub use layout::{
    big_endian_layout, big_endian_layout_multivar, quantics_fourier_layout,
    quantics_fourier_layout_multiaxis, AxisBit, NodeAxisBits,
};
pub use multiaxis_fourier::{
    quantics_cosine_operator_multiaxis, quantics_fourier_operator_along_axis,
    quantics_fourier_operator_multiaxis,
};
#[cfg(feature = "partitioned")]
pub use patched_cosine::{
    patched_cosine_transform_uniform, patched_cosine_transform_uniform_on_lanes,
};
#[cfg(feature = "partitioned")]
pub use patched_fourier::{
    fourier_operator_error_bound, patched_fourier_transform, patched_fourier_transform_on_lanes,
    patched_fourier_transform_uniform, patched_fourier_transform_uniform_on_lanes,
    FourierOperatorErrorBound, PatchedFourierOptions,
};
#[cfg(feature = "partitioned")]
pub use tensor4all_partitionedtreetn::reconstruction::{
    AxisOrder, CoordinateGroup, CoverageContract, MergePolicy, MergeRefineLevelReport,
    MergeRefineOptions, MergeRefineReport, MergeRefineResult, OutputRegion,
    ReconstructionTolerance, UniformMergeRefineOptions,
};
#[cfg(feature = "partitioned")]
pub use tensor4all_partitionedtreetn::{PartitionedContractionOptions, SumEngine, TenferroLanes};
#[cfg(feature = "partitioned")]
pub use tensor4all_treetn::TruncationOptions;
