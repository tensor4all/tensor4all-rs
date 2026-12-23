#![warn(missing_docs)]
#![doc = include_str!("../README.md")]

pub mod contract;
pub mod error;
pub mod linsolve;
pub mod options;
pub mod prelude;
pub mod tensortrain;

pub use contract::{contract, contract_in};
pub use error::{Result, TensorTrainError};
pub use linsolve::linsolve;
pub use options::{
    CanonicalForm, ContractMethod, ContractOptions, FitInitializer, LinsolveOptions, LocalSolver,
    SrcErrorCheck, SrcImageNorm, SrcOptions, TruncateOptions, DEFAULT_FIT_INITIALIZER_SEED,
};
pub use tensor4all_core::krylov::{BiCgStabOptions, CgOptions};
pub use tensor4all_core::SvdOptions;
pub use tensortrain::TensorTrain;

/// Type alias for Matrix Product State (MPS).
///
/// In ITensors.jl, MPS and MPO share the same underlying type.
/// Here, both are aliases for [`TensorTrain`].
pub type MPS = TensorTrain;

/// Type alias for Matrix Product Operator (MPO).
///
/// In ITensors.jl, MPS and MPO share the same underlying type.
/// Here, both are aliases for [`TensorTrain`].
pub type MPO = TensorTrain;
