//! Commonly used types and functions for interpolative quantics tensor train
//! construction.
//!
//! ```rust
//! use tensor4all_interpolativeqtt::prelude::*;
//!
//! let context = tensor4all_tensorbackend::CpuExecutionContext::from_backend(
//!     tensor4all_tensorbackend::CpuBackend::with_threads(1).unwrap(),
//! );
//! let (tree, sites) = context
//!     .with_session(|exec| interpolate_single_scale(exec,
//!     |x| (-x * x).exp(),
//!     -2.0,
//!     2.0,
//!     5,
//!     12,
//!     &InterpolativeQttOptions::default(),
//! )).unwrap().unwrap();
//! let value = tree.evaluate_point(&sites, &[0, 0, 0, 0, 0]).unwrap().real();
//! let expected = (-4.0_f64).exp();
//! assert!((value - expected).abs() < 1e-10);
//! ```

pub use crate::{
    direct_product_core_tensors, estimate_interpolation_error, estimate_interpolation_error_nd,
    get_chebyshev_grid, interpolate_adaptive, interpolate_adaptive_nd,
    interpolate_adaptive_nd_vector, interpolate_adaptive_vector, interpolate_chebyshev_patches,
    interpolate_chebyshev_patches_vector, interpolate_multi_scale, interpolate_multi_scale_nd,
    interpolate_multi_scale_nd_vector, interpolate_multi_scale_vector, interpolate_single_scale,
    interpolate_single_scale_nd, interpolate_single_scale_nd_vector,
    interpolate_single_scale_sparse, interpolate_single_scale_sparse_nd,
    interpolate_single_scale_sparse_nd_vector, interpolate_single_scale_sparse_vector,
    interpolate_single_scale_vector, interpolation_tensor, invert_qtt, ChebyshevPatch,
    ChebyshevPatchOptions, ChebyshevPatches, ExtraValidation, InterpolativeQtt,
    InterpolativeQttOptions, InterpolativeScalar, LagrangePolynomials, VectorInterpolativeQtt,
};

#[cfg(feature = "parallel")]
pub use crate::{
    interpolate_chebyshev_patches_on_lanes, interpolate_chebyshev_patches_vector_on_lanes,
    interpolate_patched_nd_on_lanes, interpolate_patched_nd_vector_on_lanes,
};
pub use crate::{
    interpolate_patched_nd, interpolate_patched_nd_vector, InterpolativePatch,
    PatchedInterpolativeOptions,
};

#[cfg(any(feature = "hataori-mpi", feature = "hataori-mpi-rsmpi-rt"))]
pub use crate::interpolate_patched_nd_mpi;
