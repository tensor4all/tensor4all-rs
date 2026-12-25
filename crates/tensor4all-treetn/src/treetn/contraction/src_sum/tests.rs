use super::*;

fn norms(terms: f64, sum: f64) -> SumNorms {
    SumNorms {
        terms,
        sum,
        single_precision: false,
    }
}

#[test]
fn stored_environments_follow_the_square_root_of_the_depth() {
    assert_eq!(kept_stride(0, 1, 26), None);
    assert_eq!(kept_stride(1, 1, 26), Some(5));
    assert_eq!(kept_stride(0, 0, 0), Some(1));
}

#[test]
fn norms_of_batches_add_in_quadrature() {
    let joined = norms(3.0, 6.0).joined(norms(4.0, 8.0));
    assert_eq!(joined, norms(5.0, 10.0));
    assert_eq!(joined.per_column(25), norms(1.0, 2.0));
}

#[test]
fn orthogonal_terms_do_not_count_as_cancelling() {
    // P orthogonal terms of norm 1 have a sum of norm sqrt(P).
    for terms in [2, 8, 64] {
        let mut cancellation = Cancellation::new(terms);
        let sum = (terms as f64).sqrt();
        // The probes may see everything a thousand times too large.
        cancellation.record(1000, norms(1.0e3 * terms as f64, 1.0e3 * sum));
        assert_eq!(cancellation.factor(), 1.0);
        cancellation.verify(sum, 0.0, 0.0).unwrap();
    }
}

#[test]
fn a_cancelling_sum_is_refused_below_its_rounding_error() {
    let mut cancellation = Cancellation::new(2);
    let sum = 1.0e-6;
    let seen = norms(2.0, sum);
    let rounding = 32.0 * f64::EPSILON * 100.0 * 2.0;
    // An edge stops only when its error is at the rounding level.
    assert!(!cancellation.sketch_is_rounding(100, seen, 2.0 * rounding));
    assert!(cancellation.sketch_is_rounding(100, seen, 0.5 * rounding));
    cancellation.record(100, seen);
    cancellation.record(1, norms(1.0, 1.0));
    assert_eq!(cancellation.factor(), 2.0 / sum);

    cancellation.verify(sum, 0.0, 1.1 * rounding / sum).unwrap();
    cancellation.verify(sum, 1.1 * rounding, 0.0).unwrap();
    let error = cancellation
        .verify(sum, 0.0, 0.9 * rounding / sum)
        .unwrap_err();
    let error = TreeTNOperationError::from(error);
    let TreeTNOperationError::SrcSumBelowRounding { payload, .. } = error else {
        panic!("{error:?}");
    };
    assert!((payload.term_norm - 2.0).abs() < 1.0e-12);
    assert_eq!(payload.sum_norm, sum);
    assert!((payload.rounding_error / rounding - 1.0).abs() < 1.0e-12);
}

#[test]
fn a_sum_that_is_exactly_zero_is_refused_without_an_absolute_tolerance() {
    let mut cancellation = Cancellation::new(2);
    cancellation.record(10, norms(2.0, 0.0));
    assert_eq!(cancellation.factor(), f64::INFINITY);
    cancellation.verify(0.0, 0.0, 1.0e-3).unwrap_err();
    cancellation.verify(0.0, 1.0e-12, 0.0).unwrap();
    // An earlier sketch of the sum was only close to zero.
    let mut cancellation = Cancellation::new(2);
    cancellation.record(10, norms(2.0, 1.0e-16));
    cancellation.record(1, norms(0.0, 0.0));
    cancellation.verify(0.0, 0.0, 1.0e-3).unwrap_err();
    cancellation.verify(0.0, 1.0e-12, 0.0).unwrap();
    // Terms that are all zero do not cancel.
    let mut cancellation = Cancellation::new(2);
    cancellation.record(10, norms(0.0, 0.0));
    cancellation.verify(0.0, 0.0, 0.0).unwrap();
}

#[test]
fn one_term_never_cancels() {
    let mut cancellation = Cancellation::new(1);
    cancellation.record(10, SumNorms::default());
    assert!(!cancellation.sketch_is_rounding(10, SumNorms::default(), 0.0));
    cancellation.verify(0.0, 0.0, 0.0).unwrap();
}

#[test]
fn single_precision_raises_the_rounding_error() {
    let double = norms(2.0, 1.0e-3);
    let single = SumNorms {
        single_precision: true,
        ..double
    };
    // One part in single precision is enough.
    assert!(double.joined(single).per_column(4).single_precision);
    let cancellation = |norms| {
        let mut cancellation = Cancellation::new(2);
        cancellation.record(1, norms);
        cancellation
    };
    let (double, single) = (cancellation(double), cancellation(single));
    double.verify(1.0e-3, 0.0, 1.0e-6).unwrap();
    single.verify(1.0e-3, 0.0, 1.0e-6).unwrap_err();
    let ratio = f64::from(f32::EPSILON) / f64::EPSILON;
    assert_eq!(single.factor(), ratio * double.factor());
}
