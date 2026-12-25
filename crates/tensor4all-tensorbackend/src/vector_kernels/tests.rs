use super::*;
use num_complex::ComplexFloat;
use num_traits::ToPrimitive;

fn check<T: HostVectorScalar + ComplexFloat>(make: impl Fn(f64, f64) -> T, epsilon: f64) {
    let column = |len: usize, s: f64| -> Vec<T> {
        let entry = |i: usize| make((i as f64 + s).sin(), (i as f64 * s).cos());
        (0..len).map(entry).collect()
    };
    let magnitude = |x: T| -> f64 { ToPrimitive::to_f64(&x.abs()).unwrap() };
    let coefficient = make(0.4, -1.1);
    for len in (0..70).chain([1023, 1024]) {
        let (a, b) = (column(len, 0.3), column(len, 1.7));
        let expected = a
            .iter()
            .zip(&b)
            .fold(T::zero(), |sum, (&x, &y)| sum + x.conj() * y);
        let actual = T::dot_conj(&a, &b).unwrap();
        assert!(magnitude(actual - expected) <= 8.0 * (len as f64 + 1.0) * epsilon);

        let mut y = b.clone();
        T::add_scaled(&mut y, coefficient, &a).unwrap();
        for i in 0..len {
            let expected = b[i] + coefficient * a[i];
            assert!(magnitude(y[i] - expected) <= 16.0 * epsilon);
        }
    }

    let (long, short) = (column(3, 0.3), column(2, 1.7));
    let mismatch = VectorLengthMismatch { left: 3, right: 2 };
    assert_eq!(T::dot_conj(&long, &short).err(), Some(mismatch));
    let mut y = long.clone();
    assert_eq!(T::add_scaled(&mut y, coefficient, &short), Err(mismatch));
    assert!(y == long);
}

#[test]
fn kernels_match_scalar_loops_and_reject_different_lengths() {
    let single = f64::from(f32::EPSILON);
    check(|re, _| re as f32, single);
    check(|re, _| re, f64::EPSILON);
    check(|re, im| Complex32::new(re as f32, im as f32), single);
    check(Complex64::new, f64::EPSILON);
}
