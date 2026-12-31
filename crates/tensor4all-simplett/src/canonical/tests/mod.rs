use super::*;
use num_complex::Complex64;

// Generic test functions for f64 and Complex64

fn test_site_tensor_train_creation_generic<T: TTScalar + Scalar + Default>() {
    let tt = SimpleTensorTrain::<T>::constant(&[2, 3, 2], T::from_f64(1.0));
    let stt = SiteTensorTrain::from_tensor_train(&tt, 1).unwrap();

    assert_eq!(stt.len(), 3);
    assert_eq!(stt.center(), 1);
}

fn test_site_tensor_train_preserves_values_generic<T: TTScalar + Scalar + Default>() {
    let tt = SimpleTensorTrain::<T>::constant(&[2, 3, 2], T::from_f64(2.0));
    let stt = SiteTensorTrain::from_tensor_train(&tt, 1).unwrap();

    // Check that evaluation is preserved
    let original_sum = tt.sum().unwrap();
    let stt_sum = stt.sum().unwrap();
    assert!(
        (original_sum - stt_sum).abs_sq().sqrt() < 1e-10,
        "Sum mismatch"
    );
}

fn test_move_center_generic<T: TTScalar + Scalar + Default>() {
    let tt = SimpleTensorTrain::<T>::constant(&[2, 3, 4, 2], T::from_f64(1.0));
    let mut stt = SiteTensorTrain::from_tensor_train(&tt, 0).unwrap();

    assert_eq!(stt.center(), 0);

    stt.move_center_right().unwrap();
    assert_eq!(stt.center(), 1);

    stt.move_center_right().unwrap();
    assert_eq!(stt.center(), 2);

    stt.move_center_left().unwrap();
    assert_eq!(stt.center(), 1);
}

fn test_set_center_generic<T: TTScalar + Scalar + Default>() {
    let tt = SimpleTensorTrain::<T>::constant(&[2, 3, 4, 2], T::from_f64(1.0));
    let mut stt = SiteTensorTrain::from_tensor_train(&tt, 0).unwrap();

    stt.set_center(3).unwrap();
    assert_eq!(stt.center(), 3);

    stt.set_center(1).unwrap();
    assert_eq!(stt.center(), 1);

    // Sum should still be preserved
    let original_sum = tt.sum().unwrap();
    let stt_sum = stt.sum().unwrap();
    assert!(
        (original_sum - stt_sum).abs_sq().sqrt() < 1e-10,
        "Sum mismatch after moving center"
    );
}

fn test_to_tensor_train_generic<T: TTScalar + Scalar + Default>() {
    let tt = SimpleTensorTrain::<T>::constant(&[2, 3, 2], T::from_f64(3.0));
    let stt = SiteTensorTrain::from_tensor_train(&tt, 1).unwrap();
    let tt_back = stt.to_tensor_train();

    let original_sum = tt.sum().unwrap();
    let converted_sum = tt_back.sum().unwrap();
    assert!(
        (original_sum - converted_sum).abs_sq().sqrt() < 1e-10,
        "Sum mismatch after round-trip"
    );
}

fn test_center_canonicalize_function_generic<T: TTScalar + Scalar + Default>() {
    let tt = SimpleTensorTrain::<T>::constant(&[2, 3, 2], T::from_f64(1.0));
    let mut tensors: Vec<Tensor3<T>> = tt.site_tensors().to_vec();

    let original_sum = tt.sum().unwrap();

    center_canonicalize(&mut tensors, 1).unwrap();

    // Reconstruct and verify sum
    let tt_new = SimpleTensorTrain::from_tensors_unchecked(tensors);
    let new_sum = tt_new.sum().unwrap();
    assert!(
        (original_sum - new_sum).abs_sq().sqrt() < 1e-10,
        "Sum mismatch"
    );
}

fn test_evaluate_matches_original_generic<T: TTScalar + Scalar + Default>() {
    let mut t0: Tensor3<T> = tensor3_zeros(1, 2, 2).unwrap();
    t0.set3(0, 0, 0, T::from_f64(1.0));
    t0.set3(0, 0, 1, T::from_f64(0.5));
    t0.set3(0, 1, 0, T::from_f64(2.0));
    t0.set3(0, 1, 1, T::from_f64(1.0));

    let mut t1: Tensor3<T> = tensor3_zeros(2, 3, 1).unwrap();
    for l in 0..2 {
        for s in 0..3 {
            t1.set3(l, s, 0, T::from_f64((l + s + 1) as f64));
        }
    }

    let tt = SimpleTensorTrain::new(vec![t0, t1]).unwrap();
    let stt = SiteTensorTrain::from_tensor_train(&tt, 0).unwrap();

    // Check multiple evaluations
    for i in 0..2 {
        for j in 0..3 {
            let original = tt.evaluate(&[i, j]).unwrap();
            let canonical = stt.evaluate(&[i, j]).unwrap();
            assert!(
                (original - canonical).abs_sq().sqrt() < 1e-10,
                "Evaluation mismatch at [{}, {}]",
                i,
                j
            );
        }
    }
}

#[test]
fn test_site_tensor_train_from_tensor_train_reports_qr_failure() {
    let mut left = tensor3_zeros(1, 2, 1).unwrap();
    left.set3(0, 0, 0, f64::NAN);
    left.set3(0, 1, 0, 1.0);
    let right = tensor3_zeros(1, 2, 1).unwrap();
    let tt = SimpleTensorTrain::new(vec![left, right]).unwrap();

    let err = SiteTensorTrain::from_tensor_train(&tt, 1).unwrap_err();

    assert!(err.to_string().contains("QR decomposition failed"));
}

#[test]
fn test_center_canonicalize_reports_qr_failure() {
    let mut left = tensor3_zeros(1, 2, 1).unwrap();
    left.set3(0, 0, 0, f64::NAN);
    left.set3(0, 1, 0, 1.0);
    let right = tensor3_zeros(1, 2, 1).unwrap();
    let mut tensors = vec![left, right];

    let err = center_canonicalize(&mut tensors, 1).unwrap_err();

    assert!(err.to_string().contains("QR decomposition failed"));
}

// f64 tests
#[test]
fn test_site_tensor_train_creation_f64() {
    test_site_tensor_train_creation_generic::<f64>();
}

#[test]
fn test_site_tensor_train_preserves_values_f64() {
    test_site_tensor_train_preserves_values_generic::<f64>();
}

#[test]
fn test_move_center_f64() {
    test_move_center_generic::<f64>();
}

#[test]
fn test_set_center_f64() {
    test_set_center_generic::<f64>();
}

#[test]
fn test_to_tensor_train_f64() {
    test_to_tensor_train_generic::<f64>();
}

#[test]
fn test_center_canonicalize_function_f64() {
    test_center_canonicalize_function_generic::<f64>();
}

#[test]
fn test_evaluate_matches_original_f64() {
    test_evaluate_matches_original_generic::<f64>();
}

// Complex64 tests
#[test]
fn test_site_tensor_train_creation_c64() {
    test_site_tensor_train_creation_generic::<Complex64>();
}

#[test]
fn test_site_tensor_train_preserves_values_c64() {
    test_site_tensor_train_preserves_values_generic::<Complex64>();
}

#[test]
fn test_move_center_c64() {
    test_move_center_generic::<Complex64>();
}

#[test]
fn test_set_center_c64() {
    test_set_center_generic::<Complex64>();
}

#[test]
fn test_to_tensor_train_c64() {
    test_to_tensor_train_generic::<Complex64>();
}

#[test]
fn test_center_canonicalize_function_c64() {
    test_center_canonicalize_function_generic::<Complex64>();
}

#[test]
fn test_evaluate_matches_original_c64() {
    test_evaluate_matches_original_generic::<Complex64>();
}

fn asymmetric_tt_generic<T, F>(make: F) -> SimpleTensorTrain<T>
where
    T: TTScalar + Scalar + Default,
    F: Fn(usize, usize, usize, usize) -> T,
{
    let site_dims = [2, 3, 4];
    let bond_dims = [1, 2, 3, 1];
    let mut tensors = Vec::with_capacity(site_dims.len());
    for (site, &site_dim) in site_dims.iter().enumerate() {
        let left_dim = bond_dims[site];
        let right_dim = bond_dims[site + 1];
        let mut tensor = tensor3_zeros(left_dim, site_dim, right_dim).unwrap();
        for l in 0..left_dim {
            for s in 0..site_dim {
                for r in 0..right_dim {
                    tensor.set3(l, s, r, make(site, l, s, r));
                }
            }
        }
        tensors.push(tensor);
    }
    SimpleTensorTrain::new(tensors).unwrap()
}

fn assert_tt_close<T, A, B>(a: &A, b: &B, tol: f64)
where
    T: TTScalar + Scalar + std::fmt::Debug,
    A: AbstractTensorTrain<T>,
    B: AbstractTensorTrain<T>,
{
    let dims = a.site_dims();
    assert_eq!(dims, b.site_dims());
    let total: usize = dims.iter().product();
    for flat in 0..total {
        let mut multi = vec![0usize; dims.len()];
        let mut rem = flat;
        for (d, m) in dims.iter().zip(multi.iter_mut()).rev() {
            *m = rem % d;
            rem /= d;
        }
        let va = a.evaluate(&multi).unwrap();
        let vb = b.evaluate(&multi).unwrap();
        assert!(
            (va - vb).abs_sq().sqrt() < tol,
            "evaluation mismatch at {multi:?}: {va:?} vs {vb:?}"
        );
    }
}

fn test_canonical_asymmetric_generic<T, F>(make: F)
where
    T: TTScalar + Scalar + Default + std::fmt::Debug,
    F: Fn(usize, usize, usize, usize) -> T,
{
    let tt = asymmetric_tt_generic(make);

    let mut stt = SiteTensorTrain::from_tensor_train(&tt, 1).unwrap();
    assert_eq!(stt.center(), 1);
    assert_tt_close(&tt, &stt, 1e-10);

    stt.move_center_right().unwrap();
    assert_eq!(stt.center(), 2);
    assert_tt_close(&tt, &stt, 1e-10);

    stt.set_center(0).unwrap();
    assert_tt_close(&tt, &stt, 1e-10);
    assert_tt_close(&tt, &stt.to_tensor_train(), 1e-10);

    let mut tensors = tt.site_tensors().to_vec();
    center_canonicalize(&mut tensors, 1).unwrap();
    let tt_canonical = SimpleTensorTrain::from_tensors_unchecked(tensors);
    assert_tt_close(&tt, &tt_canonical, 1e-10);
}

#[test]
fn test_canonical_asymmetric_f64() {
    test_canonical_asymmetric_generic::<f64, _>(|site, l, s, r| {
        0.25 * (site + 1) as f64 + 0.1 * l as f64 - 0.05 * s as f64 + 0.03 * r as f64
    });
}

#[test]
fn test_canonical_asymmetric_c64() {
    test_canonical_asymmetric_generic::<Complex64, _>(|site, l, s, r| {
        let re = 0.25 * (site + 1) as f64 + 0.1 * l as f64 - 0.05 * s as f64;
        let im = 0.03 * r as f64 + 0.07 * (site + 1) as f64 - 0.02 * s as f64;
        Complex64::new(re, im)
    });
}

#[test]
fn test_site_tensor_train_set_two_site_tensors_rejects_one_site_train() {
    // `new` accepts n == 1 and `canonicalize` returns `Ok` for it, so the
    // rejection message must not compute `len() - 2` on a one-site train.
    let t: Tensor3<f64> = tensor3_zeros(1, 2, 1).unwrap();
    let mut stt = SiteTensorTrain::<f64>::new(vec![t.clone()], 0).unwrap();
    assert!(matches!(
        stt.set_two_site_tensors(0, t.clone(), t),
        Err(SimpleTensorTrainError::InvalidOperation { .. })
    ));
}
