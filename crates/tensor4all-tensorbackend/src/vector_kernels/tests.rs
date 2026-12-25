use super::*;

#[test]
fn kernels_match_scalar_loops_at_every_remainder_length() {
    let value = |i: usize, s: f64| Complex64::new((i as f64 + s).sin(), (i as f64 * s).cos());
    for len in (0..70).chain([1023, 1024]) {
        let a: Vec<Complex64> = (0..len).map(|i| value(i, 0.3)).collect();
        let b: Vec<Complex64> = (0..len).map(|i| value(i, 1.7)).collect();
        let c = Complex64::new(0.4, -1.1);
        let expected: Complex64 = a.iter().zip(&b).map(|(x, y)| x.conj() * y).sum();
        assert!((Complex64::dot_conj(&a, &b) - expected).norm() < 1.0e-12);
        let mut y = b.clone();
        Complex64::add_scaled(&mut y, c, &a);
        for i in 0..len {
            assert!((y[i] - (b[i] + c * a[i])).norm() < 1.0e-14);
        }
        let (re, im): (Vec<f64>, Vec<f64>) = a.iter().map(|z| (z.re, z.im)).unzip();
        let expected: f64 = re.iter().zip(&im).map(|(x, y)| x * y).sum();
        assert!((f64::dot_conj(&re, &im) - expected).abs() < 1.0e-12);
        let mut y = im.clone();
        f64::add_scaled(&mut y, c.re, &re);
        for i in 0..len {
            assert!((y[i] - (im[i] + c.re * re[i])).abs() < 1.0e-14);
        }
    }
}
