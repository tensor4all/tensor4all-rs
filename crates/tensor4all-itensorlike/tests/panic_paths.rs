use std::error::Error;
use tensor4all_core::{DynIndex, IdxTensor, IdxTensorError};
use tensor4all_itensorlike::{CanonicalForm, TensorTrain, TensorTrainError};
use tensor4all_treetn::{TreeTN, TreeTNOperationError};

fn site_tensor(size: usize, data: Vec<f64>) -> IdxTensor {
    let site = DynIndex::new_dyn(size);
    IdxTensor::from_dense(vec![site], data).unwrap()
}

fn three_site_train_centered_at_1() -> TensorTrain {
    let s0 = DynIndex::new_dyn(2);
    let l01 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let l12 = DynIndex::new_dyn(2);
    let s2 = DynIndex::new_dyn(2);
    let t0 = IdxTensor::from_dense(vec![s0, l01.clone()], vec![1.0, 0.0, 0.0, 1.0]).unwrap();
    let t1 = IdxTensor::from_dense(
        vec![l01, s1, l12.clone()],
        vec![1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
    )
    .unwrap();
    let t2 = IdxTensor::from_dense(vec![l12, s2], vec![1.0, 0.0, 0.0, 1.0]).unwrap();
    TensorTrain::with_ortho(vec![t0, t1, t2], 0, 2, Some(CanonicalForm::Unitary)).unwrap()
}

#[test]
fn tensor_accessors_report_invalid_sites() {
    let mut tt = TensorTrain::default();

    let err = tt.tensor(0).unwrap_err();
    assert!(matches!(
        err,
        TensorTrainError::SiteOutOfBounds { site: 0, length: 0 }
    ));

    let scalar = IdxTensor::from_dense(vec![], vec![1.0]).unwrap();
    let err = tt.set_tensor(0, scalar).unwrap_err();
    assert!(matches!(
        err,
        TensorTrainError::SiteOutOfBounds { site: 0, length: 0 }
    ));
}

#[test]
fn inner_reports_length_mismatch() {
    let left = TensorTrain::new(vec![site_tensor(2, vec![1.0, 2.0])]).unwrap();
    let right = TensorTrain::default();

    let err = left.inner(&right).unwrap_err();
    assert!(err.to_string().contains("same length"));
}

#[test]
fn from_treetn_rejects_disconnected_topology() {
    let mut tree = TreeTN::<IdxTensor, usize>::new();
    tree.add_tensor(0, site_tensor(2, vec![1.0, 2.0])).unwrap();
    tree.add_tensor(1, site_tensor(2, vec![3.0, 4.0])).unwrap();

    let error = TensorTrain::from_treetn(tree).unwrap_err();
    assert!(matches!(error, TensorTrainError::TreeTn { .. }));
    assert!(error.to_string().contains("linear-chain"));
    let source = error.source().expect("TreeTn error keeps its source");
    assert!(source.downcast_ref::<TreeTNOperationError>().is_some());
}

#[test]
fn dense_maxabs_preserves_typed_tensor_error_source() {
    let tt = TensorTrain::new(vec![IdxTensor::scalar(f64::NAN).unwrap()]).unwrap();
    let error = tt.dense_maxabs().unwrap_err();

    assert!(matches!(
        error,
        TensorTrainError::IdxTensor {
            source: IdxTensorError::NaNInput {
                operation: "maxabs"
            }
        }
    ));
    let source = error.source().expect("IdxTensor error keeps its source");
    assert!(source.downcast_ref::<IdxTensorError>().is_some());
}

#[test]
fn sim_link_indices_reports_success_without_panic_wrapper() {
    let tt = TensorTrain::new(vec![site_tensor(2, vec![1.0, 2.0])]).unwrap();
    let simmed = tt.sim_link_indices().unwrap();

    assert_eq!(simmed.len(), 1);
    assert_eq!(
        simmed.tensor(0).unwrap().to_vec::<f64>().unwrap(),
        vec![1.0, 2.0]
    );
}

#[test]
fn set_llim_and_rlim_reject_i32_extremes_without_panicking() {
    let mut tt = three_site_train_centered_at_1();
    assert_eq!(tt.ortho_center(), Some(1));
    assert_eq!(tt.llim(), 0);
    assert_eq!(tt.rlim(), 2);

    for bad_llim in [i32::MAX, i32::MAX - 1, i32::MIN] {
        let err = tt.set_llim(bad_llim).unwrap_err();
        assert!(matches!(
            err,
            TensorTrainError::InvalidOrthogonalityLimits {
                llim,
                rlim: 2,
                length: 3,
                ..
            } if llim == bad_llim
        ));
        assert_eq!(tt.ortho_center(), Some(1));
        assert_eq!(tt.llim(), 0);
        assert_eq!(tt.rlim(), 2);
    }

    for bad_rlim in [i32::MAX, i32::MAX - 1, i32::MIN] {
        let err = tt.set_rlim(bad_rlim).unwrap_err();
        assert!(matches!(
            err,
            TensorTrainError::InvalidOrthogonalityLimits {
                llim: 0,
                rlim,
                length: 3,
                ..
            } if rlim == bad_rlim
        ));
        assert_eq!(tt.ortho_center(), Some(1));
        assert_eq!(tt.llim(), 0);
        assert_eq!(tt.rlim(), 2);
    }
}

#[test]
fn set_llim_and_rlim_reject_out_of_range_and_preserve_canonical_region() {
    let mut tt = three_site_train_centered_at_1();
    assert_eq!(tt.ortho_center(), Some(1));
    assert_eq!(tt.llim(), 0);
    assert_eq!(tt.rlim(), 2);

    // Out-of-range positive and negative left limits (valid for len=3, rlim=2: -1, 0, 1).
    for bad_llim in [-2, -10, 2, 3, 10] {
        let err = tt.set_llim(bad_llim).unwrap_err();
        assert!(matches!(
            err,
            TensorTrainError::InvalidOrthogonalityLimits {
                llim,
                rlim: 2,
                length: 3,
                ..
            } if llim == bad_llim
        ));
        assert_eq!(tt.ortho_center(), Some(1));
        assert_eq!(tt.llim(), 0);
        assert_eq!(tt.rlim(), 2);
    }

    // Out-of-range positive and negative right limits (valid for len=3, llim=0: 1..=4).
    for bad_rlim in [-2, -1, 0, 5, 10] {
        let err = tt.set_rlim(bad_rlim).unwrap_err();
        assert!(matches!(
            err,
            TensorTrainError::InvalidOrthogonalityLimits {
                llim: 0,
                rlim,
                length: 3,
                ..
            } if rlim == bad_rlim
        ));
        assert_eq!(tt.ortho_center(), Some(1));
        assert_eq!(tt.llim(), 0);
        assert_eq!(tt.rlim(), 2);
    }
}

#[test]
fn with_ortho_rejects_overflowing_and_out_of_range_limits() {
    for (bad_llim, bad_rlim) in [
        (i32::MAX, 1),
        (i32::MAX - 1, 1),
        (i32::MIN, 1),
        (-1, i32::MAX),
        (-1, i32::MIN),
        (-2, 0),
        (1, 2),
        (-1, 3),
        (0, 0),
    ] {
        let err = TensorTrain::with_ortho(
            vec![site_tensor(2, vec![1.0, 2.0])],
            bad_llim,
            bad_rlim,
            None,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                TensorTrainError::InvalidOrthogonalityLimits {
                    llim,
                    rlim,
                    length: 1,
                    ..
                } if llim == bad_llim && rlim == bad_rlim
            ),
            "unexpected error for ({bad_llim}, {bad_rlim}): {err}"
        );
    }

    // Empty train accepts (-1, 1) (no center) and rejects out-of-range limits.
    let empty = TensorTrain::with_ortho(vec![], -1, 1, None).unwrap();
    assert_eq!(empty.llim(), -1);
    assert_eq!(empty.rlim(), 1);
    assert_eq!(empty.ortho_center(), None);

    let err = TensorTrain::with_ortho(vec![], 0, 1, None).unwrap_err();
    assert!(matches!(
        err,
        TensorTrainError::InvalidOrthogonalityLimits {
            llim: 0,
            rlim: 1,
            length: 0,
            ..
        }
    ));
}
