# Certified error bound for the Fourier MPO (routes A and B)

Issues: [#1777](https://github.com/tensor4all/tensor4all-rs/issues/1777),
[#1798](https://github.com/tensor4all/tensor4all-rs/issues/1798) (range beyond
`R = 30`).

Status:

- **Route A** (the uncompressed interpolant) is derived in the first part of this
  note. It is implemented as `uncompressed_fourier_error_bound` in
  `crates/tensor4all-quanticstransform/src/fourier/error_bound.rs`.
- **Route B** (the two LU compression sweeps on top of route A) is derived under
  [Route B](#route-b-the-compressed-mpo). It is implemented as
  `certified_fourier_cores` in `.../fourier/compression_bound.rs`.
- **Range (#1798).** Two tightenings keep the bound informative beyond
  `R = 30`: [theorem 2](#theorem-2-telescoped-conversion-1798) converts route A
  to the operator norm site by site, and
  [lemma 8](#lemma-8-loewner-enclosure-of-the-gram-environments-1798) encloses
  the Gram environments in the Loewner order (`.../fourier/gram.rs`). Each
  keeps the #1777 bound as an alternative and uses the smaller, so no `eps`
  grows. See [Range of usefulness](#range-of-usefulness).
- **Wiring (opt-in).** The public `fourier_operator_error_bound` reports
  `max_i eta_i` (with `eta_i = 2 eps_i + eps_i^2`) and the separate value
  `prod_i (1 + eps_i) - 1`. `patched_fourier_transform` charges the proved
  defect only on the explicit path: with a finite, positive caller `defect`
  from `OperatorApplication::isometric_with_defect`, it builds every axis
  operator from `certified_fourier_cores_on_session` and charges
  `max(defect, max_i eta_i)`. `OperatorApplication::isometric()` keeps
  `defect = 0` and behaves as before the bound existed; its `error_bound` does
  not include the Fourier defect. NaN, negative and infinite defects are
  rejected as before.
- **Why not by default.** A first version charged the proved defect
  automatically. Every leaf is then charged at least `sqrt(defect) ||x_l||`
  against a budget of `share * rtol * ||x|| / L`, so with `L` leaves of equal
  norm and `P` passes it needs `sqrt(L) P sqrt(defect) <= share * rtol`. On a
  24-site product state with 12 bits per axis, `share = 0.5` and
  `rtol = 1e-4`, it rejected every split into 4 or more leaves, for one axis
  and for two, while the uncharged transform passed all 22 tested
  configurations (1 to 64 leaves, `rtol = 1e-4` and `1e-3`).
  That would have broken callers that work today, so the charge is opt-in
  (agreed in #1777). The tighter bound of #1798 (`eps = 5.6e-11` instead of
  `1.9e-10` at `R = 12`) moves the limit but does not remove it: at
  `rtol = 1e-4` the charged path now accepts 4 leaves on one 12-bit axis and
  still rejects 16 or more, and on two axes it rejects every split into 4 or
  more leaves.
- **Measured norm (#1797, opt-in).** `OperatorApplication::isometric_measured`
  with the proved defect measures `||A x||^2` per leaf and pass, so the leaf
  charge is `||A x - y||` for the constructed operator and the defect enters
  only as the `sqrt(1 + defect)` amplification between axis factors. On the
  same 22 configurations it passes all 22, each `error_bound` within about 1%
  of the uncharged transform's; the defect charge passed 13 with the bound of
  #1777.

**Where the bound is informative.** With the default options `eps` stays
within a factor 58–92 of the true `||A_c - F||_F` (computed in ball arithmetic)
from `R = 10` to `R = 70`, and it grows like `sqrt(N)`, as that norm does:
`eps = 6.6e-8` at `R = 30`, `1.1e-4` at `R = 50`, `3.9e-3` at `R = 60`. It
passes `1` near `R = 75`. Before #1798 it was informative only up to about
`R = 30` (`eps = 4.1e2` at `R = 50`). Against the dense operator norm
(`R <= 10`) the ratio is larger, because `||A_c - F||_2` is several times
smaller than the Frobenius norm: 730 at `R = 7`, 580 at `R = 10` with the default
options. When truncation removes something the sweep term dominates and the
ratio to the operator norm is 19–23 at `R = 7` and 45–70 at `R = 10`; it
depends on the truncation setting (at `R = 10`: 45 with `max_bond_dim = 4`, 57
with `max_bond_dim = 8`, 66–70 with tolerances) and does not grow
monotonically: with `max_bond_dim = 4` it is 10, 23, 36, 50 and 45 for
`R = 6..10`. `eps` excludes discretization error (see
[Goal and scope](#goal-and-scope)).

**Wiring requirement.** `FourierBoundCertificate::new` rebuilds the bulk core and
runs the checks below on that copy, not on cores built elsewhere. A bound is
valid for a set of cores only if those cores are the ones it analyzed.
`FourierBoundCertificate::check_raw_cores` compares raw cores against the
checked core bit for bit, and `certified_fourier_cores` calls it before
compressing. When `patched_fourier_transform` adopts the bound, it must use the
cores that `certified_fourier_cores_on_session` returns, never cores from a
separate construction. The same holds for any other caller.

## Goal and scope

For one axis with `R = n` bits and the given `FourierOptions`, let `A` be the
operator represented by the cores that `uncompressed_fourier_cores` stores. These
are the Chen–Lindsey interpolative cores of bond `K + 1`, normalized and **not
compressed**. Let `F` be the normalized DFT on `N = 2^n` points, which is unitary.
We compute a number `eps` such that

```text
||A - F||_2 <= eps.
```

Then `||A^H A - I||_2 <= 2 eps + eps^2`. This is the isometry defect that
`OperatorApplication::isometric_with_defect` charges.

`A` is the exact contraction of the stored floating-point cores. Rounding in a
later contraction or application of `A` is not part of `eps`. The reconstruction
bound of the caller accounts for it.

The bound covers:

- the interpolation error of the construction;
- every rounding error made while the cores are built, including the
  `1/sqrt(2)` normalization;
- the conversion from an entrywise bound to the operator 2-norm.

It does not cover compression. This is route B.

**Not covered: discretization.** `eps` compares the MPO with the DFT on the
same grid of `2^R` points. It says nothing about whether that grid resolves the
function being transformed. A small `R` gives a small `eps`, but the grid may
still be too coarse. The `R` needed depends on the function, and for a
Fermi-surface problem on the temperature.

For example, the Green's function of the partitioned-QFT benchmark is
`G(k) = 1 / (2 cos kx + 2 cos ky + i pi T)` (tensor4all-meta#184). Along one
axis its poles lie `asinh(pi T / 2) ≈ pi T / 2` from the real line. For the sum
over `kx` at `x = 0`, the relative discretization error, at the worst `ky`, is
therefore about `2 exp(-N pi T / 2)` with `N = 2^R`:

| `T` | `R` | estimate | measured (numpy, 401 values of `ky`) |
|---|---|---|---|
| 0.003 | 10 | 1.6e-2 | 1.6e-2 |
| 0.003 | 12 | 8.3e-9 | 8.3e-9 |
| 0.001 | 12 | 3.2e-3 | 3.2e-3 |

Pointwise resolution is a stricter criterion than this sum. By grid spacing
against the width `pi T`, tensor4all-meta#184 already records that `R = 12`
under-resolves `T = 0.003` and that `R >= 14` is needed.

## What is cited and what is ours

J. Chen and M. Lindsey, *Direct interpolative construction of the discrete
Fourier transform as a matrix product operator*, arXiv:2404.03182 (v1). Their
Theorem 4 bounds the **largest entry** of `F_MPO - F` for the unnormalized DFT, in
exact arithmetic. Its proof is an induction over sites:
`eps_{m+1} <= Lambda_K eps_m + E_K`.

The paper gives no operator-norm bound, no bound on `A^H A - I`, no rounding
analysis and no compression analysis.

This document keeps the site induction of Theorem 4 and its cores. Everything
else is ours:

1. Floating-point rounding of every core entry (lemma 2).
2. The interpolation remainder at the computed nodes and evaluation points
   (lemma 1). It uses the Hermite remainder instead of the paper's
   Bernstein-ellipse bound, because the stored nodes are not exactly the
   Chebyshev points.
3. Propagation constants computed from the stored cores (lemma 4). They replace
   `Lambda_K^(n-1)`.
4. The conversion to the operator norm through the Frobenius norm, which costs
   a factor `sqrt(N)` (theorem), and the telescoped conversion that uses the
   exact prefix structure instead (theorem 2, #1798).
5. Route B (lemmas 5–7) and the Loewner enclosure of its Gram environments
   (lemma 8, #1798).

None of this is in the cited paper.

## Notation

- Sites `j = 1..n`. Site `j` carries input bit `t_j` and output bit `s_j`. The
  input is `t / N = sum_j t_j 2^-j`, so site 1 holds the most significant bit.
  The output is `s = sum_j s_j 2^(j-1)`, so site 1 holds the least significant
  bit. This is the ordering of `quantics_fourier_layout`.
- `sigma = FourierOptions::sign` (either `-1` or `+1`), and
  `e(z) = exp(2 pi i sigma z)`.
- Unnormalized kernel: `Fu[s,t] = e(s t / N)`, and `F = Fu / sqrt(N)`.
- `x_j = 0.t_j t_(j+1) ... t_n` in binary, with `x_(n+1) = 0`. Then
  `x_j = (t_j + x_(j+1)) / 2`. Since `2^(j-1) t / N ≡ x_j (mod 1)`, we have
  `Fu[s,t] = prod_j e(s_j x_j)`.
- Left functions. For a prefix `(s_<=j, t_<=j)` and real `y`, let
  `K_0(y) = 1` and

  ```text
  K_j(y) = e(s_j (t_j + y)/2) · K_(j-1)((t_j + y)/2).
  ```

  By induction, `K_j(y) = c · e(omega y)` with `|c| = 1`, where
  `omega = sum_(m<=j) s_m 2^-(j-m+1)` lies in `[0, 1)`. Also
  `K_n(0) = Fu[s,t]`.
- `u = 2^-53` is the unit roundoff, and `gamma_k = k u / (1 - k u)`.

### The stored cores

- `chebyshev_grid` stores nodes `c_0 < ... < c_K`. They are computed with `cos`
  and are not exactly the Chebyshev–Lobatto points, which is all right: the proof
  treats the stored floats as **the** nodes. `P_alpha` is the exact Lagrange
  basis on these nodes. The bound checks that the nodes are strictly increasing,
  that `c_0 = 0` exactly, and that `c_K <= 1`.
- For bit `t` and column `beta`, the evaluation point is the stored float
  `xh[t,beta] = fl(t + c_beta) / 2`. Halving is exact, so
  `|xh[t,beta] - (t + c_beta)/2| <= u/2`, and the difference is zero when
  `t = 0`.
- The ideal bulk core is `C[alpha,beta](s,t) = P_alpha(xh[t,beta]) · e(s xh[t,beta])`.
  The unnormalized stored bulk core is `Ch`.
- The normalized stored core is `S = fl(fh · Ch)`, entry by entry, with
  `fh = fl(1 / fl(sqrt 2))`. Let `Ct = S / fh` (exact division, not computed).
  Then `|Ct - Ch| <= u |Ch|` entrywise.
- First core: `S_1(beta) = fl(fh · fl(sum_alpha Ch[alpha,beta]))`. Last core: the
  `beta = 0` column of `S`.
- `A = contraction(S_1, S, ..., S, S[:,0]) = fh^n · M`, where
  `M = contraction(Ct_1, Ct, ..., Ct, Ct[:,0])` with `Ct_1 = S_1 / fh`.

## Assumptions

- **(A1)** IEEE 754 binary64 with round to nearest. Every `+ - * /` and `sqrt`
  is correctly rounded, so `fl(a op b) = (a op b)(1 + d)` with `|d| <= u` while
  no underflow or overflow occurs. Rust does not contract `a*b + c` into an FMA.
  The explicit fused multiply-add `f64::mul_add` (used only by `TwoProduct` in
  route B) is correctly rounded as well: the Rust documentation states that its
  result "is guaranteed to be the rounded infinite-precision result. It is
  specified by IEEE 754 as fusedMultiplyAdd and guaranteed not to change"
  ([`f64::mul_add`](https://doc.rust-lang.org/std/primitive.f64.html#method.mul_add);
  `sqrt` carries the same guarantee). Nothing else is assumed: functions whose
  precision Rust leaves unspecified (`powi`, `powf`, `exp`, `ln`, `hypot`,
  `sin`, `cos`, `Complex::norm`, ...) never compute a bound quantity. A
  source-contract test (`the_bound_code_calls_only_correctly_rounded_functions`)
  fails if one appears in the bound code. Powers are handled under
  [Rounding](#rounding-of-the-bound-arithmetic), and `sin` and `cos` under A2.
- **(A2)** At the arguments used, the platform `sin` and `cos` return results
  with absolute error at most `mu = 4u = 2^-51` (two units in the last place
  of 1). They also return `cos(±0) = 1` and `sin(±0) = ±0` exactly. Rust does
  not specify the accuracy of `f64::sin` and `f64::cos`, so this is **checked,
  not assumed**: the certificate verifies every value it charges, exactly
  (see [Checks](#checks-a3)). On a platform whose library misses it, the
  certificate returns `QuanticsTransformError::InaccurateTrigonometry` and no
  bound. Correctly rounded and faithful (< 1 ulp) implementations pass. The
  nodes `c_alpha` are also computed with `cos`, but the proof does not need
  them to be accurate.
- **(A3)** The a posteriori checks listed under "Checks" pass. Otherwise the
  function returns an error instead of a bound.

## Lemma 1 (local consistency of one bulk column)

Fix a site `2 <= j <= n`, bits `(s, t) = (s_j, t_j)` and a column `beta`. Then

```text
| sum_alpha K_(j-1)(c_alpha) Ct[alpha,beta](s,t) - K_j(c_beta) | <= tau(s,t,beta)

tau(s,t,beta) = rho(s,t,beta) + E(t,beta) + 2 pi u [t = 1]
rho(s,t,beta) >= sum_alpha | Ct[alpha,beta](s,t) - C[alpha,beta](s,t) |
E(t,beta)     >= (2 pi)^(K+1) / (K+1)! · |W(xh[t,beta])|,   W(y) = prod_alpha (y - c_alpha)
```

**Proof.** Let `x = (t + c_beta)/2` (exact) and `xh = xh[t,beta]`. Write
`g(y) = e(s y) K_(j-1)(y)`. Then `K_j(c_beta) = g(x)`, and the left-hand side
splits into three parts:

1. `sum_alpha K_(j-1)(c_alpha) (Ct - C)[alpha,beta]`. Since
   `|K_(j-1)(c_alpha)| = 1`, its modulus is at most `rho`.
2. `e(s xh) [ (I K_(j-1))(xh) - K_(j-1)(xh) ]`, where `I` is interpolation on the
   stored nodes. `K_(j-1) = c e(omega y)` is entire, and
   `|K_(j-1)^(K+1)| = (2 pi omega)^(K+1) <= (2 pi)^(K+1)`. The remainder is
   `f[c_0, ..., c_K, y] W(y)`. The Hermite–Genocchi formula writes the divided
   difference as an integral of `f^(K+1)` over the simplex, whose volume is
   `1/(K+1)!`. This holds for complex-valued `f` too, so the modulus is at most
   `E(t,beta)`.
3. `g(xh) - g(x)`. `|g'| <= 2 pi (s + omega) < 4 pi` and `|xh - x| <= u/2`, so
   this is at most `2 pi u`. It is zero when `t = 0`.

The first two parts together equal `sum_alpha K_(j-1)(c_alpha) Ct[alpha,beta] - g(xh)`,
because `sum_alpha K_(j-1)(c_alpha) C[alpha,beta] = e(s xh) (I K_(j-1))(xh)`. ∎

**First core.** `K_0 ≡ 1` and `sum_alpha P_alpha ≡ 1`, so
`sum_alpha C[alpha,beta] = e(s xh)` and `K_1(c_beta) = e(s x)`. Hence

```text
| Ct_1(beta)(s,t) - K_1(c_beta) | <= tau1(s,t,beta)
tau1 = rho0(s,t,beta) + sqrt(2) gamma_K sum_alpha |Ch[alpha,beta]| + u |fl(sum_alpha Ch)| + pi u [t = 1]
```

Here `rho0` is `rho` without the normalization term of lemma 2. The second term
is the rounding of the sum. It is computed componentwise in real arithmetic, so
the complex error is at most `sqrt(2) gamma_K` times the sum of the moduli. The
third term is the normalization of the sum.

## Lemma 2 (rounding of one core entry)

The code computes:

- `p = lagrange_polynomial(c, w, alpha, xh)`;
- `et = (cos phi, sin phi)` with `phi = fl(2 pi_h xh) · sigma · s`, where
  `pi_h = fl(pi)`;
- `Ch = Complex(p, 0) * et`, and then `S = fl(fh Ch)`.

**Lagrange value.** The weights `w_alpha` take `2K` rounded operations (`K`
subtractions and `K` divisions). The formula `prod_m (xh - c_m) · w_alpha / (xh - c_alpha)`
takes at most `2K + 5` more. If no intermediate underflows or overflows, this
gives:

- `f = P_alpha(xh) (1 + theta)` with `|theta| <= gamma_(4K+5)`, so
  `|f - P_alpha(xh)| <= gamma' |f|`, where `gamma' = gamma_(4K+5) / (1 - gamma_(4K+5))`.
- A formula value whose product contains an exactly zero factor is exactly zero,
  as is `P_alpha(xh)`.
- When `xh = c_alpha` exactly, the code returns `1 = P_alpha(xh)`.
- When `|xh - c_alpha| < 1e-14` but `xh != c_alpha`, the code returns 1 instead
  of `f`. The bound then charges `|1 - f| + gamma' |f|`. This happens for even
  `K` (for example at `xh = 1/2`; the check found such entries for every even
  `K <= 120` and for no odd one).

Call the resulting bound `dp >= |p - P_alpha(xh)|`, and note that
`|P_alpha(xh)| <= |f| (1 + gamma')`.

**Phase.** If `s = 0`, then `phi = ±0`, `et = 1` exactly by (A2, checked), and
`Ch = p` exactly. If `s = 1`:

- `|phi - 2 pi sigma xh| <= u · 2 pi_h xh + 2 xh |pi_h - pi| <= 4 pi (1 + u) u <= 13 u`;
- `cos` and `sin` add at most `sqrt(2) mu <= 6u` in modulus.

So `|et - e(s xh)| <= 19u` and `|et| <= 1 + 6u`. The complex product with
`(p, 0)` rounds each component once: `|Ch - p et| <= u |p| |et|`.

**Entry bound.**

```text
|Ct - C| <= u |Ch| [normalize]  +  u |p| |et|  +  dp |et|  +  |P_alpha(xh)| · 19u [s = 1]
```

Summing it over `alpha` gives `rho`. `rho0` drops the first term. ∎

## Lemma 3 (error recursion)

For a fixed entry `(s,t)`, let `v_j` be the row vector over the bond after
contracting the first `j` cores of `M`. Let `err_j(beta) = v_j(beta) - K_j(c_beta)`
and `ell_j(beta) = sum_alpha K_(j-1)(c_alpha) Ct_j[alpha,beta] - K_j(c_beta)`. Then

```text
err_1 = ell_1,     err_j = err_(j-1) Ct_j + ell_j   (j >= 2).
```

This follows from `v_j = v_(j-1) Ct_j` and the definition of `ell_j`.

Since `c_0 = 0`, the last site gives `M[s,t] - Fu[s,t] = err_n(0)`. Unrolling,

```text
|M[s,t] - Fu[s,t]| <= tau_first H(n-1) + tau_bulk sum_(m=1)^(n-2) H(m) + tau_last
```

where:

- `tau_first = max tau1`;
- `tau_bulk = max_(s,t,beta) tau(s,t,beta)`;
- `tau_last = max_(s,t) tau(s,t,0)`;
- `H(0) = 1`, and for `m >= 1`,
  `H(m) = max over the 4^m bit choices of ||Ct_(c_1) ... Ct_(c_(m-1)) Ct_(c_m)[:,0]||_1`,
  using `|ell · y| <= ||ell||_inf ||y||_1`.

## Lemma 4 (computing H)

The stored bulk core is the same at every middle site, so `H` does not depend on
`n` and can be computed from the stored values:

- For `m <= p`, enumerate all products. Use `Ct = S / fh`, and enclose the
  rounding of the computed products: one complex matrix–vector step of length
  `K + 1` errs by at most `sqrt(2) gamma_(K+3) |S| |y|` (Higham, *Accuracy and
  Stability of Numerical Algorithms*, 2nd ed., §3.6). Sum this error over the
  steps.
- For `m > p`, use `||X y||_1 <= ||X||_1 ||y||_1` with the largest column sum
  `||X||_1`. Then `H(m) <= G(q)^k H(m - k q)` with `k = ceil((m - p)/q)`, where
  `G(q)` is the largest `||·||_1` over all products of `q` bulk cores, found by
  enumerating them.

The implementation enumerates `H(m)` for `m <= p = 7` and `G(q)` for the
largest `q <= 7` with `(K+1)^3 4^q <= 2^26` (`q = 5` for `K = 25`). For
`K = 25`, every enumerated value is `3.0118` (rounding enclosure included), the
Lebesgue sum of a single interpolation at the evaluation points. Products do
not grow beyond one interpolation, because a product of cores evaluates a single
interpolant at a composed point plus small aliasing terms. Beyond `p`, the
bound grows only by `G(q) ≈ 3.01` per `q` sites (`H ≤ 27.3` at `n = 14`,
`≤ 746` at `n = 30`), far below `Lambda_K^(n-1)` (`3.07^29 ≈ 1e14` at `n = 30`).

## Theorem

Let `delta` bound the right-hand side of lemma 3, and let
`kappa = 2u / (1 - u) >= |fh sqrt(2) - 1|`. Then

```text
||A - F||_2 <= eps := (1 + kappa)^n sqrt(N) delta + n kappa / (1 - n kappa).
```

**Proof.** `A - F = fh^n (M - Fu) + (fh^n - N^(-1/2)) Fu`. Next,
`||M - Fu||_2 <= ||M - Fu||_Frobenius <= N delta` and `||Fu||_2 = sqrt(N)`.
Finally, `fh^n = N^(-1/2) (fh sqrt 2)^n` and `(1+kappa)^n - 1 <= n kappa / (1 - n kappa)`. ∎

The code evaluates the slightly larger `(sqrt(N) delta + n kappa) / (1 - n kappa)`,
using `(1 + kappa)^n <= 1 / (1 - n kappa)`.

Converting through the Frobenius norm costs `sqrt(N)`. Bounding row and column
sums instead gives the same factor. Every local error is also multiplied by a
propagation constant `H(m)`, which grows by `G(q) ≈ 3.01` per `q = 5` sites
beyond `p`. Together they make this bound grow by about
`sqrt(2) · 3.01^(1/5) ≈ 1.8x` per bit at large `n`, while the observed error
grows roughly linearly in `n`. Theorem 2 removes the `H(m)` factor.

## Theorem 2 (telescoped conversion; #1798)

The theorem above takes the entrywise bound of lemma 3 to the operator norm as
a whole. Theorem 2 instead converts each site's local error on its own, using
the exact structure of the prefix in front of it.

**The local error as an operator.** Fix a site `j`, a column `beta` and the
bits `(s_j, t_j)`. Write `S = sum_(m<j) s_m 2^(m-1)` for the output prefix and
`T` for the input prefix `t_<j`, read as an integer with `t_1` most
significant. From the definition of `K`,

```text
K_(j-1)(y)[S,T] = e(S T / 2^(j-1)) · e(omega_S y),    omega_S = S / 2^(j-1) in [0, 1).
```

The first factor is an entry of `D_(j-1) = [e(S T / 2^(j-1))]`, the
unnormalized DFT on `2^(j-1)` points up to a permutation of its columns, so
`||D_(j-1)||_2 = 2^((j-1)/2)`. Let `ell_j[beta]` be the operator on the first
`j` bits whose entries are the `ell_j(beta)` of lemma 3. With
`x = (t_j + c_beta)/2` and `K_j(c_beta) = e(s_j x) K_(j-1)(x)`,

```text
ell_j[beta](s_j, t_j) = diag_S(g_S) · D_(j-1),
g_S = sum_alpha e(omega_S c_alpha) Ct[alpha,beta](s_j,t_j) - e(s_j x) e(omega_S x).
```

`g_S` is the left-hand side of lemma 1 for `K_(j-1) = e(omega_S y)`, so
`|g_S| <= tau(s_j, t_j, beta)` for every `S`. Over the bits `(s_j, t_j)`,
`ell_j[beta]` is the 2 x 2 block matrix `Gamma (I_2 ⊗ D_(j-1))`; after a
permutation, `Gamma` is block diagonal with one 2 x 2 block
`[g_S(s, t, beta)]_(s,t)` per `S`. Hence

```text
||ell_j[beta]||_2 <= 2^((j-1)/2) T_(j,beta),    T_(j,beta) = sqrt( sum_(s,t) tau(s,t,beta)^2 ).
```

For `j = 1` the prefix is empty and `tau1` replaces `tau`. For `j = n` only
`beta = 0` occurs.

**Telescoping.** Unrolling lemma 3 for whole operators gives

```text
M - Fu = sum_(j=1)^n sum_beta ell_j[beta] ⊗ Suf_(j,beta),
```

where `Suf_(j,beta)` is the operator of the stored cores
`Ct_(j+1) ... Ct_(n-1) Ct_n[:,0]` with open left bond `beta`, and
`Suf_(n,0) = 1`. The Kronecker product is over the prefix and suffix bits, up
to a permutation of rows and columns. Then

```text
||M - Fu||_2 <= sum_j 2^((j-1)/2) sum_beta T_(j,beta) ||Suf_(j,beta)||_F.
```

`||Suf_(j,beta)||_F^2 = fh^(-2(n-j)) Gs_j[beta,beta]`, where `Gs_j` is the right
Gram environment of the stored normalized cores `S` after site `j` (as in lemma
7), enclosed by [lemma 8](#lemma-8-loewner-enclosure-of-the-gram-environments-1798).
Since `fh^n 2^((j-1)/2) fh^(-(n-j)) = fh (fh sqrt 2)^(j-1) <= fh (1 + kappa)^(j-1)`,
the decomposition of the theorem gives

```text
||A - F||_2 <= eps_tel := ( fh sum_j sum_beta T_(j,beta) sqrt(Gs_j[beta,beta]) + n kappa ) / (1 - n kappa). ∎
```

`uncompressed_fourier_error_bound` returns `min(eps, eps_tel)`. Both are
proved, and with the default options `eps_tel` is the smaller one from `n = 2`.

**What it removes, and what remains.** Each local error is charged
`2^((j-1)/2)` for its prefix, exactly, and the Frobenius norm of its suffix,
about `2^(n-j)` at the scale where the prefix costs `2^((j-1)/2)`. At the
normalized scale the term of site `j` is about `2^((n-j)/2)` times the local
error, so the sum is dominated by the first sites and grows like `sqrt(N)`:
`1.41x` per bit instead of `1.8x`, and without the `H(m)` constants. The
remaining `sqrt(N)` comes from the Frobenius norm of the suffix; see
[Not covered](#not-covered-and-possible-tightening) for what replacing it
would need.

## Checks (A3)

The function rebuilds the cores with the same code and returns an error unless
all of the following hold:

- The nodes are strictly increasing, `c_0 = 0` and `c_K <= 1`.
- Every weight is finite.
- For every evaluation point, the computed `prod_m (xh - c_m)` is either a
  normal number, or zero with an exactly zero factor.
  - Every factor has modulus at most 1, so the partial products do not increase
    in modulus, and a normal final product means no intermediate underflowed.
  - Partial weights do not decrease in modulus, so a finite weight is never
    subnormal.
  - Multiplying by `|w| >= 1` and dividing by a factor of modulus at most 1 cannot
    underflow. Overflow shows up as a non-finite entry.
  - Subtraction with a subnormal result is exact.
- Every stored core entry equals `Complex(p, 0) * et` recomputed through the
  shared helpers. The comparison is on the bit patterns of both components, so
  `+0` and `-0` count as different. This ties the proof to the code that builds
  the cores.
- (A2) For every evaluation point, the phase of angle zero is exactly 1, and
  each component of the other phase is within `mu = 2^-51` of the true `cos` or
  `sin` of its argument `phi`, the rounded value the code passes to the
  platform function. This is decided exactly, without floating-point
  functions:
  - `phi`, the returned value `v` and `mu` are dyadic rationals. The check
    compares, as big integers over one common denominator,
    `|v - T_61(phi)| + |phi|^62 / 62!` with `mu`, where `T_61` is the Taylor
    polynomial of degree 61. Every derivative of `sin` and `cos` has modulus
    at most 1, so the Lagrange remainder bounds `|f(phi) - T_61(phi)|`, and a
    pass proves `|v - f(phi)| <= mu`. For `|phi| <= 2 pi (1 + 4u)` the
    remainder is below `10^-35`.
  - A value that does not pass returns `InaccurateTrigonometry`; the bound is
    never weakened to accept it.
  - `K = 25` uses 52 such arguments per sign. The check takes about 1 ms per
    certificate in an optimized build.
- `n kappa < 1`.

### Rounding of the bound arithmetic

Every bound quantity is a sum or product of nonnegative numbers, with fewer than
`10^4` roundings in any chain. A final factor of `1 + 2^-30` covers the rounding
of the bound arithmetic itself. Integer powers are not counted in that chain;
each is enclosed on its own:

- **Powers of two** (`2^(n/2)` in `sqrt(N)`, and `2^(-n/2)` in route B) are
  built exactly from their bit pattern, which is exact for exponents in
  `[-1074, 1023]`. With `n <= 1024` the exponent is at most 512 in modulus.
- **Other integer powers** (`G(q)^k`, the powers of `1/fh` in the propagation
  constants, and `fh^(-2j)` in lemma 7) use binary powering in which every
  product is rounded upward explicitly: `mul_up(a, b) = fl(fl(a b)(1 + 4u))`,
  plus `2^-1022` when the result is below `2^-1021`. Under A1 it is at least
  `a b`, including when a product underflows. A product of upper bounds is
  therefore an upper bound, so the computed power is never below the exact
  power, and the `1 + 2^-30` factor is not needed for it. The overestimate is
  below a factor `(1 + 7u)^k`, a relative `8e-13` at `k = 1024`.
- **Squares** are a single multiplication, `x * x`, counted in the chain.
- An overflow gives `+inf`, which the final finiteness check turns into
  `InvalidConfiguration`.

The unit tests compare both helpers with the exact powers as big integers,
including exponents up to 4096, subnormal results and overflow. Compared with
the `f64::powi` the code used before, the bound changes by a relative `3e-15`
at `n = 10` and `8e-15` at `n = 20`. No number quoted in this note changes.

The checks above exclude underflow up to `p`. They do not cover the last two
multiplications: `p * cos` or `p * sin` when the core entry is formed, and the
product with `fh` when it is normalized. If either underflows, it adds an
absolute error of at most `2^-1075` per component, beyond the relative error
`u` that the lemmas charge. Summed over every entry of every column, that is
below `10^-300`, far inside the margin that the factor `1 + 2^-30` leaves on any
`eps` this note produces (at least `10^-13 · 2^-30 ≈ 10^-22`).

## Numbers (K = 25)

From the Rust implementation (`fourier::error_bound` unit tests). The local
term is `tau_bulk = 4.29e-14`; rounding dominates it, and the interpolation term
is only `E = 1.25e-21`. The two signs give identical numbers. "Theorem" is the
entrywise bound of #1777, "theorem 2" the telescoped one; `eps` is the smaller.
`||A - F||_F` for `n >= 12` is computed in ball arithmetic (320 bits) against a
Chen–Lindsey interpolant of order 60, whose own error is far below the digits
shown.

| n | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 20 | 30 | 50 |
|---|---|---|---|---|---|---|---|---|---|---|
| theorem | 4.1e-13 | 1.9e-12 | 5.8e-12 | 1.6e-11 | 5.9e-11 | 1.7e-10 | 5.6e-10 | 1.7e-8 | 5.0e-6 | 4.2e-1 |
| theorem 2 | 2.5e-13 | 1.2e-12 | 3.2e-12 | 7.3e-12 | 1.6e-11 | 3.2e-11 | 6.5e-11 | 5.3e-10 | 1.7e-8 | 1.7e-5 |
| observed `||A - F||_2` | 7.2e-16 | 1.6e-15 | 2.6e-15 | 3.5e-15 | 4.0e-15 | | | | | |
| `eps` / observed | 3.5e2 | 7.4e2 | 1.2e3 | 2.1e3 | 3.9e3 | | | | | |
| `||A - F||_F` | 7.6e-16 | 3.6e-15 | 9.4e-15 | 2.3e-14 | 5.5e-14 | 1.3e-13 | | 3.0e-12 | 1.3e-10 | 2.2e-7 |
| `eps` / `||A - F||_F` | 3.3e2 | 3.3e2 | 3.4e2 | 3.2e2 | 2.8e2 | 2.6e2 | | 1.8e2 | 1.3e2 | 81 |

In the same ball-arithmetic check, for five option sets (both signs, a pivot
tolerance of `1e-6`, a rank cap of 4, and `k = 12`) and `R = 2..70`, 85 cases,
route A was never below `||A_u - F||_F` (smallest ratio 5.1) and the route B
`eps` was never below `||A_c - F||_F` (smallest ratio 1.9, with the tolerance
`1e-6` at `R = 6`).

"Observed" is the largest singular value of `dense(A) - F`, computed in double
precision. Two other sources of rounding are of the same order as the observed
value, so the ratio is only good to within a small factor:

- The DFT reference is accurate to a few ulps per entry, because `s t` is first
  reduced modulo `N` in integers.
- The dense contraction has its own rounding. The tests report it as the spread
  between left-to-right and right-to-left contraction: `2.2e-14` in Frobenius
  norm at `n = 10`.

The hold check therefore uses the stricter
`||dense(A) - F||_F + spread <= eps`. `n = 9, 10` run in the heavy test.

When interpolation dominates, the bound is much tighter. At `K = 12` the ratio is
`6.1e2` at `n = 7`, and at `K = 6` it is `1.8e2`. The large ratio at `K = 25` is
the `sqrt(N)` conversion applied to worst-case rounding.

## Route B: the compressed MPO

The production cores come from three steps:

```text
raw  --(forward and backward LU sweeps)-->  P  --(normalize)-->  A_c
raw  --(normalize)-->  A_u                                    (route A)
```

`raw` are the unnormalized stored cores of route A (`Ch`), and `P` the
unnormalized compressed cores. Let `Mu = contraction(raw)` and
`Mc = contraction(P)`. Then

```text
||A_c - F||_2 <= ||A_c - fh^n Mc||_2  +  fh^n ||Mc - Mu||_2  +  ||fh^n Mu - A_u||_2  +  ||A_u - F||_2
                 (normalization of P)    (sweeps)               (normalization of raw)   (route A: eps_A)
```

The bound does not depend on how the pivots were chosen or on any pivot
threshold. It is computed from the cores that the sweeps actually produced, so
`FourierOptions::tolerance` and `max_bond_dim` only change its size. A
truncation that drops a large pivot gives a large, honest bound.

### Lemma 5 (one local change)

Let a chain of cores `C_1..C_n` (each `[left, 4, right]`, physical index
`(out, in)`) represent the operator `Op(C)`. Suppose a step replaces cores `j`
and `j+1`, and the two-site block over the bond between them changes by
`Delta_ab` (a `4 x 4` block for each outer bond pair `(a, b)`). Then

```text
Op(new) - Op(old) = - sum_(a,b) Pre_a ⊗ Delta_ab ⊗ Suf_b
||Op(new) - Op(old)||_2 <= sum_(a,b) ||Pre_a||_F ||Delta_ab||_F ||Suf_b||_F
```

Here `Pre_a` is the operator of the cores before `j` with open right bond `a`,
and `Suf_b` is the operator of the cores after `j + 1` with open left bond `b`.

**Proof.** The first identity holds because the contraction is multilinear. The
norm of a Kronecker product is the product of the norms. Use `||X||_2 <= ||X||_F`
on each factor and the triangle inequality over `(a, b)`. ∎

`||Pre_a||_F^2` is the diagonal of the left Gram environment
`G_j = sum_(s,t) Pre(s,t)^H Pre(s,t)`, computed by the transfer recursion
`G_(j+1) = sum_p C[.,p,.]^H G_j C[.,p,.]`. `||Suf_b||_F^2` is the diagonal of the
right Gram environment, computed the same way.

The full Gram quadratic form
`sum G_pre[a,a'] <Delta_ab, Delta_a'b'> G_suf[b,b']` is tighter, by about 10x in
the prototype. It is not used: its rounding enclosure would need the
off-diagonal Gram entries, which suffer cancellation.

### Lemma 6 (the sweeps)

`compress_chain_lu_observed` reports every step of both sweeps, with the two cores
before and after the step. The steps form a path from `raw` to `P`, so

```text
||Mc - Mu||_2 <= sum_steps sum_(a,b) ||Pre_a||_F ||Delta_ab||_F ||Suf_b||_F
```

Here `Delta_ab = old_left · old_right - new_left · new_right` over the bond, and
`Pre`/`Suf` are taken from the chain as it is at that step:

- forward step at bond `j`: the prefix is the forward-swept cores `F_1..F_(j-1)`,
  the suffix is `raw_(j+2..n)`;
- backward step at bond `j`: the prefix is `F_1..F_(j-1)`, the suffix is
  `P_(j+2..n)`.

Only the endpoints `raw` and `P` matter for the bound. It does not depend on
whether a later run would make the same intermediate choices.

### Lemma 7 (normalization)

Let the stored cores be `S_j = fl(fh C_j)` for a chain `C`. Then `S_j = fh Ct_j`
with `|Ct_j - C_j| <= u |C_j|` entrywise. Telescoping site by site, with the
prefix in `Ct` and the suffix in `C`, gives

```text
||Op(S) - fh^n Op(C)||_2 <= fh^n sum_j sum_(a,b) ||Pre^Ct_a||_F · u ||C_j,ab||_F · ||Suf^C_b||_F
```

The Gram environment of `Ct = S / fh` is that of `S`, multiplied by
`fh^(-2 · length)`. This lemma is applied to `C = raw` and to `C = P`.

### Rounding of the bound itself

- **Delta.** Each entry of `Delta` is computed as one real dot product per
  component, over both bonds, with the compensated `Dot2` of Ogita, Rump and
  Oishi (*Accurate sum and dot product*, SIAM J. Sci. Comput. 26 (2005),
  Algorithm 5.3 and Proposition 5.5). Its error is at most
  `u |value| + gamma_m^2 sum |x_i y_i|`, so the enclosure is second order in
  `u`.

  A plain evaluation would err by up to `sqrt(2) gamma_(m+2)` times the sum of the
  moduli, about `4e-15` per entry. That is as large as the true change, and it
  made the sweep term about 5x larger in a first implementation.
- **Gram environments.** Two enclosures are carried, and each diagonal bound is
  the smaller of the two.
  - *Entrywise (#1777).* The recursion computes `T = G C` (length `l`), then
    `C^H T` (length `4l`). An entrywise error matrix `E` is carried along:

    ```text
    E' = |C|^T (E + sqrt(2) gamma_(l+2) |G|) |C| + sqrt(2) gamma_(4l+2) |C|^T |T|
    ```

    The diagonal bound is `Re G[a,a] + E[a,a]`. The error matrix propagates
    through `|C|`, while the Gram values propagate through `C` with
    cancellation, so the relative enclosure on the diagonal grows by about
    `2.4x` per site:

    | R (default options) | 20 | 30 | 35 | 38 | 40 | 45 | 50 |
    |---|---|---|---|---|---|---|---|
    | largest `E[a,a] / G[a,a]` | 1.6e-7 | 3.1e-4 | 1.6e-2 | 0.34 | 2.1 | 2.1e2 | 4.0e4 |

    Before #1798 this was the only enclosure, and beyond `R ≈ 35` it dominated
    the whole bound.
  - *Loewner (#1798).* [Lemma 8](#lemma-8-loewner-enclosure-of-the-gram-environments-1798)
    below. Its relative excess does not grow geometrically.
- All remaining arithmetic is on nonnegative numbers and is covered by the
  safety factor of route A. The scale `2^(-n/2)` is an exact power of two and
  `fh^(-2j)` an upward-rounded power, as in
  [Rounding](#rounding-of-the-bound-arithmetic). `TwoProduct` in `Dot2` relies
  on the correctly rounded `mul_add` of A1.
- **Underflow.** The Gram recursion and the normalization of `P` can underflow
  in the same way as the last two products of route A. Each such event adds at
  most `2^-1075` absolute error per operation. That is covered by the same
  margin, and for `Dot2` by an explicit absolute term of `10^-290` per summand.
- **Binding.** Route A is evaluated on the certificate's rebuilt core.
  `certified_fourier_cores` checks the raw cores it compresses against that core,
  bit for bit, so both routes describe the same cores.

### Lemma 8 (Loewner enclosure of the Gram environments; #1798)

Let `T(X) = sum_p C_p^H X C_p`, with `C_p = C[.,p,.]` the `l x l'` bond matrix
of physical index `p`, so that `G_(j+1) = T(G_j)` (the right environments use
`C_p X C_p^H`; everything below carries over). Suppose `G_j <= X` in the
Loewner order, for a Hermitian matrix `X` of floats. The code computes
`t_p = fl(X C_p)` and `Y = fl(sum_p C_p^H t_p)`, keeps the upper triangle of
`Y`, mirrors it and takes the real part of its diagonal. Let

```text
R = sqrt(2) gamma_(l+2) |C|^T |X| |C|  +  sqrt(2) gamma_(4l+2) |C|^T |t|      (upper triangle, mirrored)
r_a = sum_b R[a,b]
X' = Y + diag(r), each diagonal entry rounded upward.
```

Then `G_(j+1) <= X'`.

**Proof.** `T` is completely positive, so it preserves the Loewner order:
`G_(j+1) = T(G_j) <= T(X)`. `T(X)` is Hermitian with a real diagonal. Let
`D = T(X) - Y`. Each entry of `Y` is a complex inner product of length `l`
followed by one of length `4l`, so `|D[a,b]| <= R[a,b]` (Higham, *Accuracy and
Stability of Numerical Algorithms*, 2nd ed., §3.6; the second stage also
carries the first stage's error through `|C|`). Mirroring and dropping the
imaginary part of the diagonal keep this bound, because `T(X)` is Hermitian.
For any vector `v`,
`v^H D v <= sum_(a,b) |v_a| |v_b| R[a,b] <= sum_a |v_a|^2 r_a`, using
`2 |v_a| |v_b| <= |v_a|^2 + |v_b|^2` and the symmetry of `R` (Gershgorin). So
`D <= diag(r)`, and `T(X) = Y + D <= Y + diag(r) <= X'`. ∎

`G_0 = X_0 = [1]` is exact, so by induction `||Pre_a||_F^2 = G_j[a,a] <= X_j[a,a]`.

**Rounding of the enclosure itself.** `R` and `r` are sums of nonnegative
terms, fewer than `5l + l' + 8` in any chain. The code multiplies `r` by
`1 + gamma_(4(5l + l' + 8))`, four times what that chain needs, and adds
`2^-1022`, which covers any underflow in `fl(T(X))` and in `R` (each underflow
loses at most `2^-1075`, and there are fewer than `2^40` of them). The diagonal
sum is rounded upward with `add_up(a, b) = fl(s + 4u |s|)`, `s = fl(a + b)`,
plus `2^-1022` when the result is below `2^-1021`. Without underflow
`|s - (a + b)| <= u |s| / (1 - u)`, and adding `4u |s|` and rounding once more
stays above `a + b` for either sign of `s`; a sum in the subnormal range is
exact. The unit tests compare `add_up` with exact sums.

**Why it does not drift.** The rounding of each step enters `X` as a diagonal
term of relative size about `l gamma_(4l)` times the step's own cancellation,
and from then on propagates through `T` itself, with the same cancellation as
`G`. Both grow, asymptotically, with the spectral radius of `T` (a positive
map), so their ratio does not grow geometrically. The entrywise `E` propagates
through `E -> |C|^T E |C|`, whose spectral radius is about `2.4` times larger
per site.

**Checks.** Unit tests compare both enclosures with the exact environments of
the stored cores, computed with big integers (the cores are dyadic rationals):
24 sites at `k = 6`, 4 sites at the default `k = 25`, and random cancelling
cores of mixed scale. At `n = 59` with the default options the Loewner bound
exceeds the computed Gram diagonal of the uncompressed chain by a relative
`1e-8` at most, where the entrywise bound is above `1e3`. An independent check
in ball arithmetic (320 bits) compared every Gram diagonal bound that the
reported numbers use against the exact diagonal: the left environments of the
compressed chains and the right environments of the uncompressed chains, for
five option sets and `R = 2..70`, 68,387 entries, none below. On the
compressed chains a few diagonal entries are overestimated by up to a factor
`2.85`. All of them, and every other entry overestimated by more than a
relative `1e-3`, have at most `5e-22` of the weight of the largest diagonal
entry at their site, so the absolute excess, set by the largest entries, is
still tiny.

### Numbers (K = 25)

From the Rust implementation (`fourier::compression_bound` unit tests). The
"sweeps" column is `fh^n` times the lemma 6 sum. "Change" is the dense
`||A_c - A_u||_2`.

Route A here is the smaller of the two route A bounds (theorem 2 for every row).

| case | `eps` | route A | sweeps | normalization | observed `||A_c - F||_2` | eps/observed | sweeps/change |
|---|---|---|---|---|---|---|---|
| R=7, tol 1e-14 | 5.48e-12 | 4.9e-12 | 5.2e-13 | 1.0e-13 | 7.5e-15 | 7.3e2 | 66 |
| R=8, tol 1e-14 | 8.46e-12 | 7.3e-12 | 9.7e-13 | 1.7e-13 | 7.9e-15 | 1.1e3 | 124 |
| R=10, tol 1e-14 | 2.23e-11 | 1.6e-11 | 6.2e-12 | 4.6e-13 | 3.8e-14 | 5.8e2 | 158 |
| R=12, tol 1e-14 | 5.64e-11 | 3.2e-11 | 2.3e-11 | 1.2e-12 | | | |
| R=14, tol 1e-14 | 1.61e-10 | 6.5e-11 | 9.3e-11 | 2.8e-12 | | | |
| R=20, tol 1e-14 | 1.43e-9 | 5.3e-10 | 8.7e-10 | 3.4e-11 | | | |
| R=7, tol 1e-6 | 3.25e-5 | 4.9e-12 | 3.3e-5 | 1.0e-13 | 1.7e-6 | 19 | 19 |
| R=7, cap 4 | 2.11e-1 | 4.9e-12 | 2.1e-1 | 1.0e-13 | 9.0e-3 | 23 | 23 |

Before #1798 the first six rows read `eps` = 1.03e-11, 1.69e-11, 6.52e-11,
1.91e-10, 6.56e-10 and 1.80e-8, with route A at 9.6e-12, 1.6e-11, 5.9e-11,
1.7e-10, 5.6e-10 and 1.7e-8; the sweep and normalization terms are unchanged
at these sizes. With the default options the sweep term now exceeds route A
from about `R = 14`.

When truncation actually removes something, the sweep term dominates.
`eps / ||A_c - F||_2` measured against dense `F`:

| truncation | R = 7 | R = 10 |
|---|---|---|
| tolerance `1e-6` | 19 | 70 |
| tolerance `1e-10` | (nothing removed) | 66 |
| `max_bond_dim = 8` | (nothing removed) | 57 |
| `max_bond_dim = 4` | 23 | 45 |

So the ratio is 19–23 at `R = 7` and 45–70 at `R = 10`. It tends to grow with
`R`, but not monotonically: with `max_bond_dim = 4` it is 10, 23, 36, 50 and 45
for `R = 6..10`.

### Range of usefulness

With the default options, before and after #1798. "Reference" is
`||A_c - F||_F` in ball arithmetic (320 bits, against a Chen–Lindsey
interpolant of order 60; the ball radius is at most `4e-6` of the value, at
`R = 70`); it bounds `||A_c - F||_2` from above, so `eps / reference`
understates how far `eps` is above the operator norm.

| R | 30 | 35 | 40 | 45 | 50 | 60 | 70 | 80 | 100 |
|---|---|---|---|---|---|---|---|---|---|
| `eps` before | 5.1e-6 | 1.0e-4 | 6.8e-3 | 1.5 | 4.1e2 | 3.1e7 | 2.4e12 | 1.8e17 | 1.1e27 |
| `eps` after | 6.6e-8 | 4.1e-7 | 2.4e-6 | 1.7e-5 | 1.1e-4 | 3.9e-3 | 1.5e-1 | 5.4 | 7.3e3 |
| route A after | 1.7e-8 | 9.6e-8 | 5.4e-7 | 3.1e-6 | 1.7e-5 | 5.6e-4 | 1.8e-2 | 5.7e-1 | 5.8e2 |
| sweeps + normalization after | 4.9e-8 | 3.2e-7 | 1.9e-6 | 1.4e-5 | 9.4e-5 | 3.3e-3 | 1.3e-1 | 4.8 | 6.7e3 |
| reference `||A_c - F||_F` | 8.7e-10 | 5.5e-9 | 3.0e-8 | 2.1e-7 | 1.4e-6 | 4.6e-5 | 1.6e-3 | | |
| `eps` after / reference | 76 | 75 | 82 | 81 | 80 | 84 | 92 | | |

- **`eps` now grows like the true error.** Both grow by about `sqrt(2)` per
  bit: the Frobenius norm of `A_c - F` because rounding errors of similar size
  sit in every entry, and `eps` because theorem 2 and lemmas 5–7 measure one
  side of each local change in the Frobenius norm. Their ratio stays between
  58 and 92 from `R = 10` to `R = 70`.
- **Where it stops being informative.** `eps` passes `1e-3` near `R = 56` and
  `1` near `R = 75`. A defect of `2 eps` is charged per factor, so for the
  isometric application the useful range is about `R <= 50`, where
  `sqrt(defect) <= 1.5e-2`.
- **The sweep term now dominates** from about `R = 14`, by a factor that grows
  from 1.4 at `R = 14` to about 5 at `R = 50`. It is bounded with the diagonal of the Gram environments only; see
  [Not covered](#not-covered-and-possible-tightening).
- **Overflow.** The raw (unnormalized) Gram environments grow by about `4` per
  site. Once their entries pass about `1e154`, the squared modulus used for
  their rounding bounds overflows, and `certified_fourier_cores` refuses: from
  `R = 260`, against `R = 254` before #1798 (the earlier version of this note
  said 299). `eps` is `1.7e28` at `R = 259`, the largest size that is
  certified (`6.7e26` at `R = 250`).

The conclusion that Level 0 can use the compressed MPO (bond 13–14), at a few
times the uncompressed `eps` and without bond 26, now holds up to about
`R = 50` (within a factor 6.5 of route A).

That range only describes where `eps` is informative. It does not say that a
given `R` is enough: whether the grid resolves the function is a separate
question (see [Goal and scope](#goal-and-scope)). At low temperature, the
small-`R` end of the range may be under-resolved.

## Not covered, and possible tightening

The candidates listed in #1798, and what became of them:

- **The Gram enclosure at large `R` — done (lemma 8).** Of the three
  candidates, the third (bound the environments without passing through
  `|C|`) is lemma 8.
  - *Double-double environments* were not pursued. They lower the starting
    size of `E` from about `u` to about `u^2`, but `E` still grows by `2.4x` per
    site relative to `G`, so the limit would only move from `R ≈ 38` to about
    `R ≈ 80`, at several times the arithmetic.
  - *Restarting from a re-orthogonalized gauge* was not pursued. The gauge
    change is itself computed with rounding and would need its own lemma 5
    term; lemma 8 makes it unnecessary.
- **The `sqrt(N)` factor in route A — partly done (theorem 2).** Telescoping in
  the operator norm with the exact prefix removes the `H(m)` growth, but not
  `sqrt(N)`: the suffix is still measured in the Frobenius norm.
  - *An operator-norm suffix* would make route A grow linearly in `n`. The
    natural candidate is the ideal suffix `P_beta(x_(j+1)) · prod_(m>j) e(s_m x_m)`,
    with `x_(j+1) = 0.t_(j+1)...t_n`, whose stacked operator norm is at most
    `2^((n-j)/2) max_y (sum_beta |P_beta(y)|^2)^(1/2)` (a diagonal between two
    scaled twisted DFTs). The stored suffix differs from it, and that
    difference has to be bounded too. Its local error is the interpolation
    remainder of `y -> P_alpha((t + y)/2) e(s (t + y)/2)`, a degree-`K`
    polynomial times `e^(i pi y)`. The remainder's leading part is about
    `pi / (K 2^K) ≈ 4e-9` per site at `K = 25`, not the `1e-21` of lemma 1.
    It enters only at second order (a local error times a suffix difference),
    which stays small up to about `R = 100` by this estimate. The bound would
    also need a certified maximum of the Lebesgue-type function over `[0, 1]`
    and certified derivative bounds of the Lagrange basis. **Not implemented:**
    with the default options the sweep term, not route A, sets `eps` from
    `R ≈ 14`, so this would not lower `eps` until the sweep term is tightened
    as well. This is an estimate, not a derivation.
  - *Route A by the lemma 5 technique* (per-site Gram environments of the
    ideal suffix) meets the same obstacle: the ideal suffix is not stored.
- **The sweep and normalization terms (lemmas 5–7)** measure both the prefix
  and the suffix of every local change in the Frobenius norm, so they grow like
  `sqrt(N)` as well and now set `eps`.
  - *The full Gram quadratic form*,
    `sum G_pre[a,a'] <Delta_ab, Delta_a'b'> G_suf[b,b']`, was about 10x
    tighter in the #1777 prototype. It was not used because the entrywise
    enclosure would have needed off-diagonal Gram entries, which cancel.
    With lemma 8 it becomes possible: `G_pre <= X_pre` and `G_suf <= X_suf`
    (both positive semidefinite) give
    `G_pre ⊗ G_suf <= X_pre ⊗ X_suf`, so the quadratic form computed with
    `X` is an upper bound, up to its own rounding. Not done here: it
    changes the constant, not the `sqrt(N)` growth.
- **Products of core norms do not work.** `||MPO||_2 <= prod_j ||W_j||_2`, where
  `W_j` is a core reshaped as `(left, out) x (right, in)`, gives `2.9^n` for the
  Chen–Lindsey gauge (`||W|| = 2.94` at `K = 25`). This is why the Frobenius
  environments above are used instead.
