use super::*;

fn check<T: BlockScalar>(make: impl Fn(f64, f64) -> T, epsilon: f64) {
    for len in [
        LIBRARY_KERNEL_MIN_LEN - 1,
        LIBRARY_KERNEL_MIN_LEN,
        BLOCK_TILE_LEN,
        BLOCK_TILE_LEN + 1,
        2 * BLOCK_TILE_LEN + 37,
    ] {
        let column = |seed: f64| -> Vec<T> {
            let entry = |i: usize| (i as f64 * seed + seed).sin() / (len as f64).sqrt();
            (0..len).map(|i| make(entry(i), entry(3 * i + 1))).collect()
        };
        let columns: Vec<Vec<T>> = (1..=6).map(|j| column(0.7 * f64::from(j))).collect();
        let basis: Vec<&[T]> = columns.iter().map(Vec::as_slice).collect();
        let vector = column(5.3);
        let close = |a: &[T], b: &[T]| {
            assert_eq!(a.len(), b.len());
            for (a, b) in a.iter().zip(b) {
                let difference = (a.to_complex64() - b.to_complex64()).norm();
                assert!(difference <= 64.0 * epsilon, "len={len}: {difference:e}");
            }
        };

        let coefficients = inner_products_tiled(&basis, &vector);
        close(
            &library_inner_products(&basis, &vector).unwrap(),
            &coefficients,
        );
        let mut expected = vector.clone();
        axpy_many_in_place_tiled::<T, true>(&mut expected, &basis, &coefficients);
        let mut actual = vector.clone();
        library_subtract(&mut actual, &basis, &coefficients).unwrap();
        close(&actual, &expected);
    }
}

#[test]
fn library_kernels_match_the_portable_loops_across_tiles() {
    check(|re, _| re as f32, f64::from(f32::EPSILON));
    check(|re, _| re, f64::EPSILON);
    check(
        |re, im| Complex32::new(re as f32, im as f32),
        f64::from(f32::EPSILON),
    );
    check(Complex64::new, f64::EPSILON);
}
