//! Error types for quantics transform operators.

use thiserror::Error;

/// Error returned by quantics transform operator construction.
///
/// This enum is non-exhaustive: include a wildcard arm when matching so that
/// enabling optional features or adding error variants remains additive.
///
/// # Examples
///
/// ```
/// use tensor4all_quanticstransform::QuanticsTransformError;
///
/// let err = QuanticsTransformError::from(anyhow::anyhow!("backend failed"));
/// assert!(err.to_string().contains("backend failed"));
/// ```
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum QuanticsTransformError {
    /// Invalid transform configuration or grid parameters.
    /// # Remedy
    /// Validate the transform parameters (axis range, boundary conditions,
    /// grid size) against the operator contract before constructing it.
    #[error("invalid quantics transform configuration: {message}")]
    InvalidConfiguration {
        /// Description of the invalid configuration.
        message: String,
    },
    /// Validation, resource limits, or execution failed in patched reconstruction.
    /// # Remedy
    /// Inspect `source` for the scheduler's configuration, coverage, or resource
    /// diagnostic and its repair guidance; preserve it when reporting failures.
    #[cfg(feature = "partitioned")]
    #[error("patched Fourier reconstruction failed: {source}")]
    Reconstruction {
        /// Typed scheduler error, including its repair guidance and source chain.
        #[from]
        source: tensor4all_partitionedtreetn::PartitionedTreeTNError,
    },
    /// An underlying tensor, operator, or backend operation failed.
    #[error("quantics transform operation failed: {source}")]
    Operation {
        /// Original diagnostic, preserving the full source chain.
        #[source]
        source: anyhow::Error,
    },
    /// The platform `sin` or `cos` missed the accuracy a certified Fourier
    /// error bound assumes, so no bound is given.
    ///
    /// The proof charges an absolute error of at most `4u = 2^-51` for each
    /// `cos` and `sin` value of a core's phase (assumption A2 of the Fourier
    /// error-bound note). Rust does not specify their accuracy, so every value
    /// used is checked exactly against the true function before a bound is
    /// returned.
    /// # Remedy
    /// Use a platform whose math library meets that accuracy, or do without
    /// the certified bound: the default `OperatorApplication::isometric()`
    /// and `OperatorApplication::Certified` do not need it.
    #[error(
        "certified Fourier error bound: the platform {function}({argument:e}) = {value:e} \
         is not provably within 4u = 2^-51 of the exact value; no bound is given"
    )]
    InaccurateTrigonometry {
        /// `"cos"` or `"sin"`.
        function: &'static str,
        /// The argument, as passed to the platform function.
        argument: f64,
        /// The value the platform function returned.
        value: f64,
    },
    /// A dense operator object would exceed the caller's element budget.
    /// # Remedy
    /// Raise the [`DenseElementBudget`](tensor4all_core::DenseElementBudget)
    /// passed to the constructor, or reduce the number of sites or variables.
    #[error("quantics transform dense materialization: {0}")]
    DenseBudget(#[from] tensor4all_core::DenseBudgetError),
}

impl From<anyhow::Error> for QuanticsTransformError {
    fn from(source: anyhow::Error) -> Self {
        Self::Operation { source }
    }
}

impl From<tensor4all_core::IdxTensorError> for QuanticsTransformError {
    fn from(source: tensor4all_core::IdxTensorError) -> Self {
        Self::Operation {
            source: anyhow::Error::new(source),
        }
    }
}

impl From<tensor4all_treetn::TreeTNOperationError> for QuanticsTransformError {
    fn from(source: tensor4all_treetn::TreeTNOperationError) -> Self {
        Self::Operation {
            source: anyhow::Error::new(source),
        }
    }
}

#[cfg(test)]
mod tests;
