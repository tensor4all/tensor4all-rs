use super::*;
use std::f64::consts::PI;

// Reference errors below were computed independently with 120-digit decimal
// arithmetic: |0.5403023058681398 - cos 1| = 4.76e-17,
// |0.8414709848078965 - sin 1| = 1.78e-18, |-1 - cos(fl(pi))| = 7.499e-33 and
// |1.2246467991473532e-16 - sin(fl(pi))| = 2.995e-33.

#[test]
fn the_check_is_exact_well_below_the_assumed_error() {
    for (function, argument, value, error) in [
        (Trig::Cos, 1.0, 0.540_302_305_868_139_8, 4.760_954_6e-17),
        (Trig::Sin, 1.0, 0.841_470_984_807_896_5, 1.776_845_1e-18),
        (Trig::Cos, PI, -1.0, 7.498_798_9e-33),
        (Trig::Sin, PI, 1.224_646_799_147_353_2e-16, 2.994_769_8e-33),
    ] {
        assert!(
            provably_within(function, argument, value, error * (1.0 + 1e-6)),
            "{function:?}({argument})"
        );
        assert!(
            !provably_within(function, argument, value, error * (1.0 - 1e-6)),
            "{function:?}({argument})"
        );
    }
}

#[test]
fn the_bound_itself_is_inclusive() {
    // cos 0 = 1 and sin 0 = 0 exactly, so the error is exactly the offset.
    let above_one = 1.0 + MU;
    assert!(provably_within(Trig::Cos, 0.0, above_one, MU));
    assert!(!provably_within(
        Trig::Cos,
        0.0,
        above_one + f64::EPSILON,
        MU
    ));
    assert!(provably_within(Trig::Sin, -0.0, MU, MU));
    assert!(!provably_within(Trig::Sin, 0.0, MU.next_up(), MU));
    assert!(provably_within(Trig::Sin, 0.0, -MU, MU));
}

#[test]
fn a_value_off_by_more_than_mu_is_refused_with_a_typed_error() {
    let argument = 2.0 * PI * 0.3;
    let exact = Complex64::new(argument.cos(), argument.sin());
    check_phase(argument, exact).unwrap();
    for (phase, name) in [
        (Complex64::new(exact.re + 4.0 * MU, exact.im), "cos"),
        (Complex64::new(exact.re, exact.im - 4.0 * MU), "sin"),
    ] {
        let error = check_phase(argument, phase).unwrap_err();
        assert!(
            matches!(
                &error,
                QuanticsTransformError::InaccurateTrigonometry { function, argument: a, .. }
                    if *function == name && *a == argument
            ),
            "{error}"
        );
    }
}

#[test]
fn the_platform_meets_a2_on_the_phase_arguments() {
    // The arguments the Fourier cores use: 2 pi s x with x in [0, 1].
    for i in 0..=64 {
        for sign in [-1.0, 1.0] {
            let argument = 2.0 * PI * sign * (i as f64 / 64.0);
            check_phase(argument, Complex64::new(argument.cos(), argument.sin())).unwrap();
        }
    }
}

#[test]
fn what_cannot_be_decided_is_refused() {
    // Far outside the range the cores use the remainder decides nothing.
    let large = 1.0e6_f64;
    assert!(!provably_within(Trig::Cos, large, large.cos(), MU));
    for bad in [f64::NAN, f64::INFINITY] {
        assert!(!provably_within(Trig::Cos, bad, 1.0, MU));
        assert!(!provably_within(Trig::Cos, 0.0, bad, MU));
        assert!(!provably_within(Trig::Cos, 0.0, 1.0, bad));
    }
    assert!(!provably_within(Trig::Cos, 0.0, 1.0, -1.0));
}

#[test]
fn dyadic_is_exact_and_zero_has_no_exponent() {
    let pair = |m: i64, e: i64| (BigInt::from(m), e);
    assert_eq!(dyadic(0.0), pair(0, 0));
    assert_eq!(dyadic(-0.0), pair(0, 0));
    assert_eq!(dyadic(1.5), pair(3 << 51, -52));
    assert_eq!(dyadic(-0.25), pair(-(1 << 52), -54));
    assert_eq!(dyadic(f64::from_bits(1)), pair(1, -1074));
    assert_eq!(dyadic(2.0_f64.powi(60)), pair(1 << 52, 8));
}
