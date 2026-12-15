//! The Gram enclosures against exact environments: the stored cores are
//! dyadic rationals, so `G_exact` is computed exactly with big integers.

use super::*;
use crate::fourier::trig_check::dyadic;
use crate::fourier::{uncompressed_fourier_cores, FourierOptions};
use num_bigint::{BigInt, Sign};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::cmp::Ordering;

fn zero() -> BigInt {
    BigInt::from(0)
}

/// `m 2^e` versus `n 2^f`.
fn compare(a: &(BigInt, i64), b: &(BigInt, i64)) -> Ordering {
    let low = a.1.min(b.1);
    let left = &a.0 << ((a.1 - low) as usize);
    let right = &b.0 << ((b.1 - low) as usize);
    left.cmp(&right)
}

/// A complex matrix of dyadic rationals `(re + i im) 2^exponent`.
struct ExactMatrix {
    re: Vec<BigInt>,
    im: Vec<BigInt>,
    exponent: i64,
}

/// The components of `core` as integers over one common exponent.
fn exact_core(core: &ColMajorArray<Complex64>) -> ExactMatrix {
    let parts: Vec<_> = core
        .data()
        .iter()
        .map(|z| (dyadic(z.re), dyadic(z.im)))
        .collect();
    let exponent = parts
        .iter()
        .flat_map(|(re, im)| [re, im])
        .filter(|(m, _)| m.sign() != Sign::NoSign)
        .map(|(_, e)| *e)
        .min()
        .unwrap_or(0);
    let lift = |(m, e): &(BigInt, i64)| -> BigInt {
        if m.sign() == Sign::NoSign {
            zero()
        } else {
            m << ((e - exponent) as usize)
        }
    };
    ExactMatrix {
        re: parts.iter().map(|(re, _)| lift(re)).collect(),
        im: parts.iter().map(|(_, im)| lift(im)).collect(),
        exponent,
    }
}

/// Exact left Gram diagonals, `j = 0..=chain.len()`, as `(m, e)` pairs.
fn exact_left_diagonals(chain: &[ColMajorArray<Complex64>]) -> Vec<Vec<(BigInt, i64)>> {
    let mut gram = ExactMatrix {
        re: vec![BigInt::from(1)],
        im: vec![zero()],
        exponent: 0,
    };
    let mut dim = 1;
    let mut result = vec![vec![(BigInt::from(1), 0)]];
    for core in chain {
        let c = exact_core(core);
        let (inner, outer) = (core.shape()[0], core.shape()[2]);
        assert_eq!(inner, dim);
        let at = |x: usize, p: usize, b: usize| x + inner * (p + 4 * b);
        // t[x,p,c] = sum_y G[x,y] C[y,p,c]
        let mut t_re = vec![zero(); inner * 4 * outer];
        let mut t_im = vec![zero(); inner * 4 * outer];
        for col in 0..outer {
            for p in 0..4 {
                for x in 0..inner {
                    let (mut re, mut im) = (zero(), zero());
                    for y in 0..inner {
                        let (gr, gi) = (&gram.re[x + inner * y], &gram.im[x + inner * y]);
                        let (cr, ci) = (&c.re[at(y, p, col)], &c.im[at(y, p, col)]);
                        re += gr * cr - gi * ci;
                        im += gr * ci + gi * cr;
                    }
                    t_re[at(x, p, col)] = re;
                    t_im[at(x, p, col)] = im;
                }
            }
        }
        let mut re = vec![zero(); outer * outer];
        let mut im = vec![zero(); outer * outer];
        for col in 0..outer {
            for b in 0..outer {
                let (mut sr, mut si) = (zero(), zero());
                for p in 0..4 {
                    for x in 0..inner {
                        // conj(C[x,p,b]) t[x,p,col]
                        let (cr, ci) = (&c.re[at(x, p, b)], &c.im[at(x, p, b)]);
                        let (tr, ti) = (&t_re[at(x, p, col)], &t_im[at(x, p, col)]);
                        sr += cr * tr + ci * ti;
                        si += cr * ti - ci * tr;
                    }
                }
                re[b + outer * col] = sr;
                im[b + outer * col] = si;
            }
        }
        gram = ExactMatrix {
            re,
            im,
            exponent: gram.exponent + 2 * c.exponent,
        };
        dim = outer;
        result.push(
            (0..dim)
                .map(|a| {
                    assert_eq!(gram.im[a + dim * a].sign(), Sign::NoSign);
                    (gram.re[a + dim * a].clone(), gram.exponent)
                })
                .collect(),
        );
    }
    result
}

/// Each enclosure is at least the exact diagonal; the Loewner one is also
/// within a relative `tight` of it.
fn assert_encloses(chain: &[ColMajorArray<Complex64>], tight: f64) {
    let exact = exact_left_diagonals(chain);
    let grams = left_grams(chain);
    for (j, (gram, exact)) in grams.iter().zip(&exact).enumerate() {
        for (a, exact) in exact.iter().enumerate() {
            assert_ne!(exact.0.sign(), Sign::Minus);
            let loewner = gram.loewner_diagonal(a);
            let entrywise = gram.entrywise_diagonal(a);
            for (name, bound) in [("loewner", loewner), ("entrywise", entrywise)] {
                assert_ne!(
                    compare(&dyadic(bound), exact),
                    Ordering::Less,
                    "{name} below the exact diagonal at j={j}, a={a}"
                );
            }
            // bound <= exact (1 + tight), with tight >= 2^-40 written as a
            // shift of the exact value.
            let shift = (-tight.log2()).floor() as usize;
            let slack = (&exact.0 + (&exact.0 >> shift), exact.1);
            assert_ne!(
                compare(&dyadic(loewner), &slack),
                Ordering::Greater,
                "loewner not within {tight:e} at j={j}, a={a}"
            );
        }
    }
}

#[test]
fn loewner_gram_encloses_the_exact_environments_small_order() {
    // k = 6: bond 7, so 24 sites stay cheap in exact arithmetic. The entrywise
    // enclosure is exact-bound too, but loosens along the chain.
    let options = FourierOptions {
        k: 6,
        ..FourierOptions::forward()
    };
    let mut chain = uncompressed_fourier_cores(24, &options).unwrap();
    // Gram of the normalized stored cores, as route A uses them.
    assert_encloses(&chain, 1e-9);
    // Raw (unnormalized) cores, as the sweeps use them.
    for core in &mut chain {
        for z in core.data_mut() {
            *z *= 2.0_f64.sqrt();
        }
    }
    assert_encloses(&chain, 1e-9);
}

#[test]
fn loewner_gram_encloses_the_exact_environments_default_order() {
    // The default k = 25 (bond 26) on a short chain.
    let chain = uncompressed_fourier_cores(4, &FourierOptions::forward()).unwrap();
    assert_encloses(&chain, 1e-9);
}

#[test]
fn loewner_gram_encloses_random_cancelling_cores() {
    // Random complex cores of mixed scale whose Gram entries cancel; the
    // enclosure must still bound the exact diagonal.
    let mut rng = ChaCha8Rng::seed_from_u64(1798);
    let dims = [1, 3, 5, 4, 6, 2, 5, 1];
    let chain: Vec<_> = dims
        .windows(2)
        .map(|pair| {
            let (left, right) = (pair[0], pair[1]);
            let data = (0..left * 4 * right)
                .map(|_| {
                    let scale = 2.0_f64.powi(rng.random_range(-30..4));
                    Complex64::new(
                        scale * (rng.random::<f64>() - 0.5),
                        scale * (rng.random::<f64>() - 0.5),
                    )
                })
                .collect();
            ColMajorArray::new(data, vec![left, 4, right]).unwrap()
        })
        .collect();
    assert_encloses(&chain, 1e-9);
}

#[test]
fn loewner_gram_stays_tight_on_long_default_chains() {
    // Regression guard for #1798: with the default options the entrywise
    // enclosure exceeds the Gram value by a factor 2.4 per site, the Loewner
    // one does not grow geometrically. Not a proof; the exact tests above are.
    let chain = uncompressed_fourier_cores(60, &FourierOptions::forward()).unwrap();
    let grams = left_grams(&chain);
    let last = &grams[59];
    let worst_loewner = (0..26)
        .map(|a| last.loewner_diagonal(a) / last.entrywise.value[a + 26 * a].re - 1.0)
        .fold(0.0, f64::max);
    let worst_entrywise = (0..26)
        .map(|a| last.entrywise.error[a + 26 * a] / last.entrywise.value[a + 26 * a].re)
        .fold(0.0, f64::max);
    eprintln!("R=59 prefix: loewner excess {worst_loewner:.2e}, entrywise {worst_entrywise:.2e}");
    assert!(worst_loewner < 1e-8, "{worst_loewner:e}");
    assert!(worst_entrywise > 1e3, "{worst_entrywise:e}");
}

#[test]
fn add_up_is_an_upper_bound() {
    let mut rng = ChaCha8Rng::seed_from_u64(17);
    let mut cases = vec![
        (1.0, 2.0),
        (-1.0, 1.0),
        (-1.0, 1e-300),
        (f64::MIN_POSITIVE, f64::MIN_POSITIVE / 3.0),
        (-f64::MIN_POSITIVE, 5e-324),
        (1.0, f64::EPSILON / 3.0),
        (-3.0, 1.0 + f64::EPSILON),
    ];
    for _ in 0..2000 {
        let a = rng.random::<f64>() - 0.5;
        let b = rng.random::<f64>() * 2.0_f64.powi(rng.random_range(-80..4));
        cases.push((a * 2.0_f64.powi(rng.random_range(-1060..20)), b));
    }
    for (a, b) in cases {
        let (ma, ea) = dyadic(a);
        let (mb, eb) = dyadic(b);
        let low = ea.min(eb);
        let exact = (
            (ma << ((ea - low) as usize)) + (mb << ((eb - low) as usize)),
            low,
        );
        let bound = add_up(a, b);
        assert_ne!(
            compare(&dyadic(bound), &exact),
            Ordering::Less,
            "add_up({a:e}, {b:e}) = {bound:e}"
        );
        if (a + b).abs() > 1e-300 {
            assert!(bound <= (a + b) + 8.0 * U * (a + b).abs(), "{a:e} {b:e}");
        }
    }
}
