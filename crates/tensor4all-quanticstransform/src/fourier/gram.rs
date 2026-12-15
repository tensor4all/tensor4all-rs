//! Certified Gram environments of a chain of cores (#1777 route B, #1798).
//!
//! For a chain `C_1..C_n` of cores `[left, 4, right]`, the left Gram
//! environment after `j` cores is `G_j = sum_(s,t) Pre(s,t)^H Pre(s,t)`, where
//! `Pre` is the operator of the first `j` cores with its right bond open. Its
//! diagonal `G_j[a,a] = ||Pre_a||_F^2` is what the bounds need. The recursion is
//! `G_(j+1) = T(G_j)` with `T(X) = sum_p C[.,p,.]^H X C[.,p,.]`; the right
//! environment is the same with the core read from the other side.
//!
//! Two enclosures of the diagonal are carried, and the smaller is used:
//!
//! - **Entrywise** (#1777): the computed `G` with a matrix `E >= |G - G_exact|`,
//!   `E' = |C|^T (E + sqrt(2) gamma_(l+2) |G|) |C| + sqrt(2) gamma_(4l+2) |C|^T |T|`.
//!   `E` propagates through `|C|`, `G` through `C` with cancellation, so on the
//!   diagonal their ratio grows by about `2.4x` per site with the default options.
//! - **Loewner** (#1798): a floating-point Hermitian matrix `X` with
//!   `G_exact <= X` in the Loewner order. `T` is completely positive, so
//!   `G <= X` gives `T(G) <= T(X)`. `T(X)` is computed in floating point with an
//!   entrywise rounding bound `R`; a Hermitian `D` with `|D| <= R` entrywise
//!   satisfies `D <= diag(r)`, `r_a = sum_b R[a,b]` (Gershgorin), so
//!   `X' = fl(T(X)) + diag(r)`, with the diagonal rounded upward, keeps the
//!   invariant. The rounding of each step is folded into `X` and then
//!   propagates through `T` itself, with cancellation, so the relative excess
//!   does not grow geometrically. The derivation is in
//!   `docs/design/fourier-mpo-error-bound.md`.
//!
//! The arithmetic follows assumption A1 of route A (correctly rounded
//! `+ - * /` and `sqrt` only).

use super::error_bound::{gamma, modulus_up, U};
use num_complex::Complex64;
use std::f64::consts::SQRT_2;
use tensor4all_core::ColMajorArray;

/// Entry `(a, p, b)` of a core `[left, 4, right]`.
pub(super) fn entry(core: &ColMajorArray<Complex64>, a: usize, p: usize, b: usize) -> Complex64 {
    let left = core.shape()[0];
    core.data()[a + left * (p + 4 * b)]
}

/// An upper bound on `a + b` for `b >= 0`, from IEEE operations only (A1).
///
/// Without underflow `|fl(a + b) - (a + b)| <= u |fl(a + b)| / (1 - u)`;
/// adding `4u |s|` and rounding once more stays above `a + b` for either sign
/// of `s = fl(a + b)`. A sum below `2^-1021` in modulus is exact or within
/// `2^-1074`, which the added `2^-1022` covers.
pub(super) fn add_up(a: f64, b: f64) -> f64 {
    let sum = a + b;
    let raised = sum + sum.abs() * (4.0 * U);
    if raised.abs() < 2.0 * f64::MIN_POSITIVE {
        raised + f64::MIN_POSITIVE
    } else {
        raised
    }
}

/// The computed environment `G` with an entrywise bound `E >= |G - G_exact|`.
struct Entrywise {
    value: Vec<Complex64>,
    error: Vec<f64>,
}

/// A Hermitian `X` (both triangles stored) with `G_exact <= X`.
struct Loewner {
    value: Vec<Complex64>,
}

/// A Gram environment of dimension `dim`, column-major, under both
/// enclosures.
pub(super) struct Gram {
    dim: usize,
    entrywise: Entrywise,
    loewner: Loewner,
}

impl Gram {
    /// The environment of an empty chain: the `1 x 1` identity, exact.
    pub(super) fn boundary() -> Self {
        Self {
            dim: 1,
            entrywise: Entrywise {
                value: vec![Complex64::new(1.0, 0.0)],
                error: vec![0.0],
            },
            loewner: Loewner {
                value: vec![Complex64::new(1.0, 0.0)],
            },
        }
    }

    /// Upper bounds on the exact diagonal, `||Pre_a||_F^2` or `||Suf_b||_F^2`:
    /// the smaller of the two enclosures.
    pub(super) fn diagonal(&self) -> Vec<f64> {
        (0..self.dim)
            .map(|a| self.entrywise_diagonal(a).min(self.loewner_diagonal(a)))
            .collect()
    }

    /// `Re G[a,a] + E[a,a]`, rounded up.
    pub(super) fn entrywise_diagonal(&self, a: usize) -> f64 {
        let index = a + self.dim * a;
        (self.entrywise.value[index].re.max(0.0) + self.entrywise.error[index]) * (1.0 + 2.0 * U)
    }

    /// `X[a,a]`, an exact float `>= G_exact[a,a] >= 0`.
    pub(super) fn loewner_diagonal(&self, a: usize) -> f64 {
        self.loewner.value[a + self.dim * a].re
    }

    /// One step of the recursion through `core`, from the side with bond
    /// `self.dim` (inner) to the side with bond `outer`. `at(inner, p, outer)`
    /// reads the core with the inner bond first.
    ///
    /// `G'[b,c] = sum_(x,p) conj(C[x,p,b]) T[x,p,c]` with
    /// `T[x,p,c] = sum_y G[x,y] C[y,p,c]`.
    pub(super) fn step(&self, outer: usize, at: impl Fn(usize, usize, usize) -> Complex64) -> Self {
        let inner = self.dim;
        // Core moduli, rounded up, are shared by both enclosures.
        let core_index = |x: usize, p: usize, c: usize| x + inner * (p + 4 * c);
        let mut core = vec![Complex64::new(0.0, 0.0); inner * 4 * outer];
        let mut core_abs = vec![0.0; inner * 4 * outer];
        for c in 0..outer {
            for p in 0..4 {
                for x in 0..inner {
                    let value = at(x, p, c);
                    core[core_index(x, p, c)] = value;
                    core_abs[core_index(x, p, c)] = modulus_up(value);
                }
            }
        }
        Self {
            dim: outer,
            entrywise: self.entrywise_step(outer, &core, &core_abs),
            loewner: self.loewner_step(outer, &core, &core_abs),
        }
    }

    /// `E' = |C|^T (E + sqrt(2) gamma_(l+2) |G|) |C| + sqrt(2) gamma_(4l+2) |C|^T |T|`.
    fn entrywise_step(&self, outer: usize, core: &[Complex64], core_abs: &[f64]) -> Entrywise {
        let inner = self.dim;
        let gram = &self.entrywise;
        let first = SQRT_2 * gamma(inner + 2);
        let second = SQRT_2 * gamma(4 * inner + 2);
        let index = |x: usize, p: usize, c: usize| x + inner * (p + 4 * c);
        let mut t = vec![Complex64::new(0.0, 0.0); inner * 4 * outer];
        let mut t_error = vec![0.0; inner * 4 * outer];
        for c in 0..outer {
            for p in 0..4 {
                for x in 0..inner {
                    let mut value = Complex64::new(0.0, 0.0);
                    let mut error = 0.0;
                    for y in 0..inner {
                        let g = gram.value[x + inner * y];
                        value += g * core[index(y, p, c)];
                        error += (gram.error[x + inner * y] + first * modulus_up(g))
                            * core_abs[index(y, p, c)];
                    }
                    t[index(x, p, c)] = value;
                    t_error[index(x, p, c)] = error;
                }
            }
        }
        let mut value = vec![Complex64::new(0.0, 0.0); outer * outer];
        let mut error = vec![0.0; outer * outer];
        for c in 0..outer {
            for b in 0..outer {
                let mut sum = Complex64::new(0.0, 0.0);
                let mut bound = 0.0;
                for p in 0..4 {
                    for x in 0..inner {
                        let tv = t[index(x, p, c)];
                        sum += core[index(x, p, b)].conj() * tv;
                        bound += core_abs[index(x, p, b)]
                            * (t_error[index(x, p, c)] + second * modulus_up(tv));
                    }
                }
                value[b + outer * c] = sum;
                error[b + outer * c] = bound * (1.0 + gamma(4 * inner + inner + 8));
            }
        }
        Entrywise { value, error }
    }

    /// `X' = fl(T(X))` made Hermitian, plus `diag(r)` rounded upward, where
    /// `r_b = sum_c R[b,c]` and
    /// `R = sqrt(2) gamma_(l+2) |C|^T |X| |C| + sqrt(2) gamma_(4l+2) |C|^T |fl(X C)|`
    /// bounds `|T(X) - fl(T(X))|` entrywise (Higham, *Accuracy and Stability
    /// of Numerical Algorithms*, 2nd ed., §3.6, for each complex inner
    /// product).
    fn loewner_step(&self, outer: usize, core: &[Complex64], core_abs: &[f64]) -> Loewner {
        let inner = self.dim;
        let x = &self.loewner.value;
        let first = SQRT_2 * gamma(inner + 2);
        let second = SQRT_2 * gamma(4 * inner + 2);
        let index = |y: usize, p: usize, c: usize| y + inner * (p + 4 * c);
        let x_abs: Vec<f64> = x.iter().map(|&z| modulus_up(z)).collect();
        // t = fl(X C), and |X| |C| for the first rounding term.
        let mut t = vec![Complex64::new(0.0, 0.0); inner * 4 * outer];
        let mut t_abs = vec![0.0; inner * 4 * outer];
        let mut magnitude = vec![0.0; inner * 4 * outer];
        for c in 0..outer {
            for p in 0..4 {
                for row in 0..inner {
                    let mut value = Complex64::new(0.0, 0.0);
                    let mut size = 0.0;
                    for y in 0..inner {
                        value += x[row + inner * y] * core[index(y, p, c)];
                        size += x_abs[row + inner * y] * core_abs[index(y, p, c)];
                    }
                    t[index(row, p, c)] = value;
                    t_abs[index(row, p, c)] = modulus_up(value);
                    magnitude[index(row, p, c)] = size;
                }
            }
        }
        // Upper triangle of fl(C^H t) and of R; the lower triangle mirrors it.
        let mut value = vec![Complex64::new(0.0, 0.0); outer * outer];
        let mut rounding = vec![0.0; outer * outer];
        for c in 0..outer {
            for b in 0..=c {
                let mut sum = Complex64::new(0.0, 0.0);
                let mut bound = 0.0;
                for p in 0..4 {
                    for row in 0..inner {
                        let i = index(row, p, c);
                        sum += core[index(row, p, b)].conj() * t[i];
                        bound +=
                            core_abs[index(row, p, b)] * (first * magnitude[i] + second * t_abs[i]);
                    }
                }
                value[b + outer * c] = sum;
                rounding[b + outer * c] = bound;
            }
        }
        // The rounding of R and of its row sums: nonnegative sums of fewer
        // than 5 l + outer + 8 terms, covered four times over; the absolute
        // 2^-1022 covers any underflow in fl(T(X)) and in R.
        let cover = 1.0 + gamma(4 * (5 * inner + outer + 8));
        for b in 0..outer {
            let row: f64 = (0..outer)
                .map(|c| {
                    if b <= c {
                        rounding[b + outer * c]
                    } else {
                        rounding[c + outer * b]
                    }
                })
                .sum();
            let diagonal = value[b + outer * b].re;
            value[b + outer * b] =
                Complex64::new(add_up(diagonal, row * cover + f64::MIN_POSITIVE), 0.0);
            for c in b + 1..outer {
                value[c + outer * b] = value[b + outer * c].conj();
            }
        }
        Loewner { value }
    }
}

/// `result[j]`: upper bounds on `||Pre_a||_F^2` for the prefix `chain[..j]`,
/// `j = 0..=chain.len()`.
pub(super) fn left_gram_diagonals(chain: &[ColMajorArray<Complex64>]) -> Vec<Vec<f64>> {
    left_grams(chain).iter().map(Gram::diagonal).collect()
}

/// `result[j]`: upper bounds on `||Suf_b||_F^2` for the suffix `chain[j..]`,
/// `j = 0..=chain.len()`.
pub(super) fn right_gram_diagonals(chain: &[ColMajorArray<Complex64>]) -> Vec<Vec<f64>> {
    right_grams(chain).iter().map(Gram::diagonal).collect()
}

/// The left environments themselves, `j = 0..=chain.len()`.
pub(super) fn left_grams(chain: &[ColMajorArray<Complex64>]) -> Vec<Gram> {
    let mut result = Vec::with_capacity(chain.len() + 1);
    let mut current = Gram::boundary();
    for core in chain {
        let next = current.step(core.shape()[2], |x, p, c| entry(core, x, p, c));
        result.push(std::mem::replace(&mut current, next));
    }
    result.push(current);
    result
}

/// The right environments themselves, `j = 0..=chain.len()`.
pub(super) fn right_grams(chain: &[ColMajorArray<Complex64>]) -> Vec<Gram> {
    let mut result = Vec::with_capacity(chain.len() + 1);
    let mut current = Gram::boundary();
    for core in chain.iter().rev() {
        let next = current.step(core.shape()[0], |y, p, b| entry(core, b, p, y));
        result.push(std::mem::replace(&mut current, next));
    }
    result.push(current);
    result.reverse();
    result
}

#[cfg(test)]
mod tests;
