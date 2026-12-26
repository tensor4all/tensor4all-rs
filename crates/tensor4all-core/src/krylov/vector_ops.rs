use super::{block_orthogonalize, krylov_workspace, KrylovError};
use crate::{
    axpby_on_session, inner_product_on_session, norm_on_session, permute_indices_on_session,
    scale_on_session, AnyScalar, IdxTensor, TensorVectorSpace,
};
use anyhow::Result;
use num_complex::Complex64;
use tensor4all_tensorbackend::explicit::Session;

/// Vector-space operations parameterized so Krylov solvers share one
/// implementation between the generic [`TensorVectorSpace`] route and the
/// explicit-session [`IdxTensor`] route.
pub(super) trait KrylovOps<T: Clone> {
    fn validate(&mut self, x: &T) -> Result<()>;
    fn norm(&mut self, x: &T) -> Result<f64>;
    fn inner_product(&mut self, lhs: &T, rhs: &T) -> Result<AnyScalar>;
    fn axpby(&mut self, x: &T, a: AnyScalar, y: &T, b: AnyScalar) -> Result<T>;
    fn scale(&mut self, x: &T, scalar: AnyScalar) -> Result<T>;
    fn sub(&mut self, lhs: &T, rhs: &T) -> Result<T>;
    fn maxabs(&mut self, x: &T) -> Result<f64>;
    fn is_all_finite(&mut self, x: &T) -> Result<bool>;
    fn is_single_precision(&self, x: &T) -> bool;
    /// Orthogonalize `w` against all of `basis` at once, as well as two passes of
    /// modified Gram-Schmidt do. `None` when the operands do not allow it.
    fn try_block_orthogonalize(
        &mut self,
        w: &T,
        basis: &[T],
    ) -> Result<Option<(T, Vec<Complex64>)>>;
}

/// Default route delegating directly to [`TensorVectorSpace`].
pub(super) struct DefaultKrylovOps;

impl<T: TensorVectorSpace> KrylovOps<T> for DefaultKrylovOps {
    fn validate(&mut self, x: &T) -> Result<()> {
        x.validate().map_err(anyhow::Error::from)
    }

    fn norm(&mut self, x: &T) -> Result<f64> {
        x.norm().map_err(anyhow::Error::from)
    }

    fn inner_product(&mut self, lhs: &T, rhs: &T) -> Result<AnyScalar> {
        lhs.inner_product(rhs).map_err(anyhow::Error::from)
    }

    fn axpby(&mut self, x: &T, a: AnyScalar, y: &T, b: AnyScalar) -> Result<T> {
        x.axpby(a, y, b).map_err(anyhow::Error::from)
    }

    fn scale(&mut self, x: &T, scalar: AnyScalar) -> Result<T> {
        x.scale(scalar).map_err(anyhow::Error::from)
    }

    fn sub(&mut self, lhs: &T, rhs: &T) -> Result<T> {
        lhs.sub(rhs).map_err(anyhow::Error::from)
    }

    fn maxabs(&mut self, x: &T) -> Result<f64> {
        x.maxabs().map_err(anyhow::Error::from)
    }

    fn is_all_finite(&mut self, x: &T) -> Result<bool> {
        x.is_all_finite().map_err(anyhow::Error::from)
    }

    fn is_single_precision(&self, x: &T) -> bool {
        x.is_single_precision()
    }

    fn try_block_orthogonalize(
        &mut self,
        w: &T,
        basis: &[T],
    ) -> Result<Option<(T, Vec<Complex64>)>> {
        block_orthogonalize(w, basis, "gmres")
    }
}

/// Explicit-session route for dense host [`IdxTensor`] operands; never enters
/// the process-global execution backend.
pub(super) struct SessionKrylovOps<'a, 'session> {
    session: &'a mut Session<'session>,
}

impl<'a, 'session> SessionKrylovOps<'a, 'session> {
    pub(super) fn new(session: &'a mut Session<'session>) -> Self {
        Self { session }
    }

    pub(super) fn session(&mut self) -> &mut Session<'session> {
        self.session
    }
}

impl KrylovOps<IdxTensor> for SessionKrylovOps<'_, '_> {
    fn validate(&mut self, x: &IdxTensor) -> Result<()> {
        x.validate().map_err(anyhow::Error::from)
    }

    fn norm(&mut self, x: &IdxTensor) -> Result<f64> {
        norm_on_session(self.session, x).map_err(anyhow::Error::from)
    }

    fn inner_product(&mut self, lhs: &IdxTensor, rhs: &IdxTensor) -> Result<AnyScalar> {
        inner_product_on_session(self.session, lhs, rhs).map_err(anyhow::Error::from)
    }

    fn axpby(
        &mut self,
        x: &IdxTensor,
        a: AnyScalar,
        y: &IdxTensor,
        b: AnyScalar,
    ) -> Result<IdxTensor> {
        axpby_on_session(self.session, x, a, y, b).map_err(anyhow::Error::from)
    }

    fn scale(&mut self, x: &IdxTensor, scalar: AnyScalar) -> Result<IdxTensor> {
        scale_on_session(self.session, x, scalar).map_err(anyhow::Error::from)
    }

    fn sub(&mut self, lhs: &IdxTensor, rhs: &IdxTensor) -> Result<IdxTensor> {
        axpby_on_session(
            self.session,
            lhs,
            AnyScalar::new_real(1.0),
            rhs,
            AnyScalar::new_real(-1.0),
        )
        .map_err(anyhow::Error::from)
    }

    fn maxabs(&mut self, x: &IdxTensor) -> Result<f64> {
        x.maxabs().map_err(anyhow::Error::from)
    }

    fn is_all_finite(&mut self, x: &IdxTensor) -> Result<bool> {
        x.is_all_finite().map_err(anyhow::Error::from)
    }

    fn is_single_precision(&self, x: &IdxTensor) -> bool {
        x.is_single_precision()
    }

    fn try_block_orthogonalize(
        &mut self,
        w: &IdxTensor,
        basis: &[IdxTensor],
    ) -> Result<Option<(IdxTensor, Vec<Complex64>)>> {
        let Some(first) = basis.first() else {
            return Ok(None);
        };
        // Permute only what the block path can take.
        if !w.is_block_host_dtype() || !basis.iter().all(IdxTensor::has_block_host_storage) {
            return Ok(None);
        }
        // The per-vector route reports an operand that cannot be aligned.
        let Ok(w) = permute_indices_on_session(self.session, w, first.indices()) else {
            return Ok(None);
        };
        let mut basis_refs = krylov_workspace(basis.len(), "gmres")?;
        basis_refs.extend(basis.iter());
        w.try_orthogonalize_cgs2_complex_host(&basis_refs)
            .map_err(anyhow::Error::from)
    }
}

// INVARIANT: callers supply a positive finite f64 norm; its binary exponent
// lies in [-1074, 1024], including subnormals and log2 rounding at f64::MAX.
pub(super) fn normalization_exponent(norm: f64) -> i32 {
    norm.log2().floor() as i32
}

// Each factor is a normal, finite power of two even in f32/Complex32.
const SCALE_CHUNK: i32 = 126;

pub(super) fn scale_pow2<T: Clone, Ops: KrylovOps<T>>(
    ops: &mut Ops,
    mut value: T,
    mut exponent: i32,
) -> Result<T> {
    while exponent != 0 {
        let chunk = exponent.clamp(-SCALE_CHUNK, SCALE_CHUNK);
        value = ops.scale(&value, AnyScalar::new_real(2.0_f64.powi(chunk)))?;
        exponent -= chunk;
    }
    Ok(value)
}

/// Number of `scale` calls that `scale_pow2` makes for `exponent`.
pub(super) fn scale_pow2_calls(exponent: i32) -> usize {
    (exponent.unsigned_abs() as usize).div_ceil(SCALE_CHUNK as usize)
}

pub(super) fn scale_real_pow2(mut value: f64, mut exponent: i32) -> f64 {
    while exponent != 0 {
        let chunk = exponent.clamp(-SCALE_CHUNK, SCALE_CHUNK);
        value *= 2.0_f64.powi(chunk);
        exponent -= chunk;
    }
    value
}

/// `value / norm` for a positive finite `norm`, without forming a reciprocal
/// that overflows: when `1 / norm` is not a normal `f32`, `value` is first
/// scaled by `2^-e` with `norm * 2^-e` in `[1, 2)`. Every factor is normal in
/// `f32` and `f64`. Returns the result and the number of `scale` calls, or an
/// error for a `norm` that is zero, negative or not finite.
#[cfg(test)]
pub(super) fn divide_by_norm<T: TensorVectorSpace>(value: &T, norm: f64) -> Result<(T, usize)> {
    divide_by_norm_with(&mut DefaultKrylovOps, value, norm)
}

pub(super) fn divide_by_norm_with<T: Clone, Ops: KrylovOps<T>>(
    ops: &mut Ops,
    value: &T,
    norm: f64,
) -> Result<(T, usize)> {
    if !(norm.is_finite() && norm > 0.0) {
        anyhow::bail!("normalization needs a positive finite norm, got {norm}");
    }
    let inverse = AnyScalar::new_real(1.0 / norm);
    if inverse.is_in_single_precision_range() {
        return Ok((ops.scale(value, inverse)?, 1));
    }
    let exponent = normalization_exponent(norm);
    let mantissa = scale_real_pow2(norm, -exponent);
    let calls = scale_pow2_calls(exponent) + 1;
    let scaled = scale_pow2(ops, value.clone(), -exponent)?;
    Ok((
        ops.scale(&scaled, AnyScalar::new_real(1.0 / mantissa))?,
        calls,
    ))
}

/// Largest `s` for which `scale_pow2(x, -s)` keeps a nonzero component, or
/// `None` for `x = 0`.
pub(super) fn largest_informative_exponent<T: Clone, Ops: KrylovOps<T>>(
    ops: &mut Ops,
    x: &T,
) -> Result<Option<i32>> {
    if ops.maxabs(x)? == 0.0 {
        return Ok(None);
    }
    // Every component is below 2^1024 and every nonzero entry is at least
    // 2^-1074, so 2^-(1024 + 1076) takes all of them to zero.
    let mut nonzero = 0;
    let mut zero = 1024 + 1076;
    while zero - nonzero > 1 {
        let middle = nonzero + (zero - nonzero) / 2;
        let scaled = scale_pow2(ops, x.clone(), -middle)?;
        if ops.maxabs(&scaled)? > 0.0 {
            nonzero = middle;
        } else {
            zero = middle;
        }
    }
    Ok(Some(nonzero))
}

/// The smallest `s` in `1..=limit` for which `A(x 2^-s)` has only finite
/// components, with that image, or `None` when no `s` in that range gives one.
pub(super) fn smallest_finite_scaling<T, Ops, F>(
    ops: &mut Ops,
    apply_a: &mut F,
    x: &T,
    limit: i32,
) -> Result<(Option<(i32, T)>, usize)>
where
    T: Clone,
    Ops: KrylovOps<T>,
    F: FnMut(&mut Ops, &T) -> Result<T>,
{
    let mut calls = 0;
    let mut probe = |ops: &mut Ops, exponent: i32| -> Result<Option<T>> {
        calls += 1;
        let scaled = scale_pow2(ops, x.clone(), -exponent)?;
        let image = apply_a(ops, &scaled)?;
        Ok(ops.is_all_finite(&image)?.then_some(image))
    };
    let mut non_finite = 0;
    let mut exponent = 1;
    let mut found = None;
    if limit < 1 {
        return Ok((None, 0));
    }
    // The last doubling step is clamped to `limit`, so every exponent up to
    // it is covered.
    loop {
        if let Some(image) = probe(ops, exponent)? {
            found = Some((exponent, image));
            break;
        }
        non_finite = exponent;
        if exponent >= limit {
            break;
        }
        exponent = (exponent * 2).min(limit);
    }
    if let Some((mut upper, mut image)) = found {
        while upper - non_finite > 1 {
            let middle = non_finite + (upper - non_finite) / 2;
            match probe(ops, middle)? {
                Some(finite) => {
                    upper = middle;
                    image = finite;
                }
                None => non_finite = middle,
            }
        }
        found = Some((upper, image));
    }
    Ok((found, calls))
}

/// `divisor * 2^exponent`, applied in power-of-two steps that move
/// monotonically from `divisor` toward the result, so a real divisor is
/// scaled exactly when the result is a normal number.
fn scale_scalar_pow2(divisor: &AnyScalar, mut exponent: i32) -> AnyScalar {
    let mut value = divisor.clone();
    while exponent != 0 {
        let chunk = exponent.clamp(-SCALE_CHUNK, SCALE_CHUNK);
        value = value * AnyScalar::new_real(2.0_f64.powi(chunk));
        exponent -= chunk;
    }
    value
}

/// `value * 2^exponent / divisor` for a finite nonzero `divisor`.
pub(super) fn scaled_quotient<T: Clone, Ops: KrylovOps<T>>(
    ops: &mut Ops,
    value: T,
    exponent: i32,
    divisor: &AnyScalar,
    solver: &'static str,
) -> Result<(T, usize)> {
    let divisor_exponent = normalization_exponent(divisor.real().abs().max(divisor.imag().abs()));
    let cancel = if exponent > 0 && divisor_exponent > 0 {
        exponent.min(divisor_exponent)
    } else if exponent < 0 && divisor_exponent < 0 {
        exponent.max(divisor_exponent)
    } else {
        0
    };
    let factors = scale_scalar_pow2(divisor, -cancel).reciprocal_factors()?;
    if ops.is_single_precision(&value) {
        if let Some(factor) = factors.iter().find(|f| !f.is_in_single_precision_range()) {
            return Err(KrylovError::InvalidOptions {
                solver,
                reason: format!(
                    "dividing single-precision entries by {divisor:?} needs the factor \
                     {factor:?}, outside the f32 range"
                ),
            }
            .into());
        }
    }
    let quotient = factors
        .iter()
        .try_fold(value, |value, factor| ops.scale(&value, factor.clone()))?;
    let rest = exponent - cancel;
    let scale_calls = factors.len() + scale_pow2_calls(rest);
    Ok((scale_pow2(ops, quotient, rest)?, scale_calls))
}

pub(super) fn true_residual<T, Ops, F>(ops: &mut Ops, apply_a: &mut F, b: &T, x: &T) -> Result<T>
where
    T: Clone,
    Ops: KrylovOps<T>,
    F: FnMut(&mut Ops, &T) -> Result<T>,
{
    let ax = apply_a(ops, x)?;
    ops.validate(&ax)?;
    ops.sub(b, &ax)
}

pub(super) fn finite_norm<T: Clone, Ops: KrylovOps<T>>(
    ops: &mut Ops,
    x: &T,
    solver: &'static str,
    iteration: usize,
    quantity: &'static str,
) -> Result<f64> {
    let norm = ops.norm(x)?;
    if !norm.is_finite() || norm < 0.0 {
        return Err(KrylovError::NumericalBreakdown {
            solver,
            iteration,
            quantity,
        }
        .into());
    }
    Ok(norm)
}
