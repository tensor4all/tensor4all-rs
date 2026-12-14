# Certified error bound for the uncompressed Fourier MPO (route A)

Issue: [#1777](https://github.com/tensor4all/tensor4all-rs/issues/1777).
Status: route A is derived here and implemented as
`uncompressed_fourier_error_bound` in
`crates/tensor4all-quanticstransform/src/fourier/error_bound.rs`. It is not yet
called by `patched_fourier_transform`. Route B (the two LU compression sweeps) is
still open.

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
   a factor `sqrt(N)` (theorem).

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
- **(A2)** At the arguments used, the platform `sin` and `cos` return results
  with absolute error at most `mu = 4u` (two units in the last place of 1). They
  also return `cos(±0) = 1` and `sin(±0) = ±0` exactly. This is an assumption on
  libm and is not checked by the code. Correctly rounded and faithful (< 1 ulp)
  implementations satisfy it. The nodes `c_alpha` are also computed with `cos`,
  but the proof does not need them to be accurate.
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

**Phase.** If `s = 0`, then `phi = ±0`, `et = 1` exactly by (A2), and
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
sums instead gives the same factor. For this reason `eps` grows like `sqrt(N)`
while the observed error grows roughly linearly in `n`.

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
- Every stored core entry equals, bit for bit, `Complex(p, 0) * et` recomputed
  through the shared helpers. This ties the proof to the code that builds the
  cores.
- `cos(±0) = 1` and `sin(±0) = ±0` exactly.
- `n kappa < 1`.

Every bound quantity is a sum or product of nonnegative numbers, with fewer than
`10^4` roundings in any chain. A final factor of `1 + 2^-30` covers the rounding
of the bound arithmetic itself.

## Numbers (K = 25)

From the Rust implementation (`fourier::error_bound` unit tests). The local
term is `tau_bulk = 4.29e-14`; rounding dominates it, and the interpolation term
is only `E = 1.25e-21`. The two signs give identical numbers.

| n | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 20 | 30 |
|---|---|---|---|---|---|---|---|---|---|
| `eps` | 4.1e-13 | 1.9e-12 | 5.8e-12 | 1.6e-11 | 5.9e-11 | 1.7e-10 | 5.6e-10 | 1.7e-8 | 5.0e-6 |
| observed `||A - F||_2` | 7.2e-16 | 1.6e-15 | 2.6e-15 | 3.5e-15 | 4.0e-15 | | | | |
| ratio | 5.7e2 | 1.1e3 | 2.2e3 | 4.4e3 | 1.5e4 | | | | |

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

## Not covered, and possible tightening

- **Compression (route B).** The production `quantics_fourier_operator`
  compresses with two LU sweeps. `eps` here does **not** apply to it.
- **The `sqrt(N)` factor.** It could probably be removed for the rounding part.
  The idea is to telescope in the operator norm, using the Kronecker structure:
  the exact prefix is a scaled unitary twisted DFT of norm `2^((j-1)/2)`, and the
  exact tail has norm about `2^((n-j)/2)`. This is not derived here.
