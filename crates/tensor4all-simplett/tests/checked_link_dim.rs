//! Regression tests: `link_dim` / `site_dim` return an error, never panic,
//! for positions that are not part of the train.

use tensor4all_simplett::mpo::MPO;
use tensor4all_simplett::{AbstractTensorTrain, SimpleTensorTrain, TTCache};

fn expect_out_of_bounds<V: std::fmt::Debug>(
    result: Result<V, tensor4all_simplett::SimpleTensorTrainError>,
    i: usize,
    len: usize,
) {
    // `max` is the train length (an exclusive bound), for sites and links alike.
    match result {
        Err(tensor4all_simplett::SimpleTensorTrainError::IndexOutOfBounds { site, index, max }) => {
            assert_eq!((site, index, max), (i, i, len))
        }
        other => panic!("expected IndexOutOfBounds for {i}, got {other:?}"),
    }
}

#[test]
fn simple_tensor_train_link_dim_and_site_dim() {
    let tt = SimpleTensorTrain::<f64>::constant(&[2, 3], 1.0);
    assert_eq!(tt.link_dim(0).unwrap(), 1);
    assert_eq!(tt.site_dim(0).unwrap(), 2);
    assert_eq!(tt.site_dim(1).unwrap(), 3);

    // i == len - 1 is a valid site but not a valid link.
    expect_out_of_bounds(tt.link_dim(1), 1, 2);
    // i > len - 1
    expect_out_of_bounds(tt.link_dim(5), 5, 2);
    expect_out_of_bounds(tt.site_dim(2), 2, 2);
    // i == usize::MAX must not overflow or wrap to link 0.
    expect_out_of_bounds(tt.link_dim(usize::MAX), usize::MAX, 2);
    expect_out_of_bounds(tt.site_dim(usize::MAX), usize::MAX, 2);
}

#[test]
fn empty_and_single_site_trains_have_no_links() {
    let empty = SimpleTensorTrain::<f64>::new(Vec::new()).unwrap();
    assert!(empty.is_empty());
    expect_out_of_bounds(empty.link_dim(0), 0, 0);
    expect_out_of_bounds(empty.site_dim(0), 0, 0);
    expect_out_of_bounds(empty.link_dim(usize::MAX), usize::MAX, 0);

    let single = SimpleTensorTrain::<f64>::constant(&[4], 1.0);
    assert_eq!(single.site_dim(0).unwrap(), 4);
    expect_out_of_bounds(single.link_dim(0), 0, 1);
}

#[test]
fn tt_cache_link_dim() {
    let tt = SimpleTensorTrain::<f64>::constant(&[2, 2], 1.0);
    let cache = TTCache::new(&tt);
    assert_eq!(cache.link_dim(0).unwrap(), 1);
    expect_out_of_bounds(cache.link_dim(1), 1, 2);
    expect_out_of_bounds(cache.link_dim(3), 3, 2);
    expect_out_of_bounds(cache.link_dim(usize::MAX), usize::MAX, 2);

    let empty = TTCache::new(&SimpleTensorTrain::<f64>::new(Vec::new()).unwrap());
    expect_out_of_bounds(empty.link_dim(0), 0, 0);
}

#[test]
fn mpo_link_dim_and_site_dim() {
    use tensor4all_simplett::mpo::MPOError;

    fn expect_mpo_out_of_bounds<V: std::fmt::Debug>(
        result: Result<V, MPOError>,
        i: usize,
        len: usize,
    ) {
        // `max` is the MPO length (an exclusive bound), for sites and links alike.
        match result {
            Err(MPOError::IndexOutOfBounds { site, index, max }) => {
                assert_eq!((site, index, max), (i, i, len))
            }
            other => panic!("expected IndexOutOfBounds for {i}, got {other:?}"),
        }
    }

    let mpo = MPO::<f64>::constant(&[(2, 3), (4, 5)], 1.0).unwrap();
    assert_eq!(mpo.link_dim(0).unwrap(), 1);
    assert_eq!(mpo.site_dim(1).unwrap(), (4, 5));
    expect_mpo_out_of_bounds(mpo.link_dim(1), 1, 2);
    expect_mpo_out_of_bounds(mpo.link_dim(7), 7, 2);
    expect_mpo_out_of_bounds(mpo.link_dim(usize::MAX), usize::MAX, 2);
    expect_mpo_out_of_bounds(mpo.site_dim(2), 2, 2);
    expect_mpo_out_of_bounds(mpo.site_dim(usize::MAX), usize::MAX, 2);

    let empty = MPO::<f64>::new(Vec::new()).unwrap();
    expect_mpo_out_of_bounds(empty.link_dim(0), 0, 0);
    expect_mpo_out_of_bounds(empty.site_dim(0), 0, 0);
}
