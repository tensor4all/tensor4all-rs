use std::sync::mpsc;
use std::time::Duration;

use hataori_tenferro::TenferroLanes;
use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tensor4all_core::{AnyScalar, ColMajorArrayRef, DynIndex, IdxTensor, IndexLike};
use tensor4all_partitionedtreetn::{
    PartitionedTreeTN, PartitionedTreeTNError, Projector, SubDomainTreeTN,
};
use tensor4all_tensorbackend::with_default_backend;
use tensor4all_treetn::TreeTN;

fn make_lanes(count: usize) -> TenferroLanes {
    TenferroLanes::new((0..count).map(|_| CpuEngine::serial()).collect())
        .expect("construct TenferroLanes")
}

fn make_chain_patch_f64(
    s0: &DynIndex,
    s1: &DynIndex,
    s2: &DynIndex,
    bond_dim: usize,
    coord: usize,
    scale: f64,
) -> SubDomainTreeTN<usize> {
    let b01 = DynIndex::new_dyn(bond_dim);
    let b12 = DynIndex::new_dyn(bond_dim);
    let d0 = s0.dim();
    let d1 = s1.dim();
    let d2 = s2.dim();

    let v0: Vec<f64> = (0..(d0 * bond_dim))
        .map(|i| scale * ((i as f64 + 1.0) * 0.37 + (coord as f64) * 0.13).sin())
        .collect();
    let v1: Vec<f64> = (0..(bond_dim * d1 * bond_dim))
        .map(|i| ((i as f64 + 2.0) * 0.29 - (coord as f64) * 0.17).cos())
        .collect();
    let v2: Vec<f64> = (0..(bond_dim * d2))
        .map(|i| ((i as f64 + 3.0) * 0.41 + (coord as f64) * 0.11).sin())
        .collect();

    let tree = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0.clone(), b01.clone()], v0).unwrap(),
            IdxTensor::from_dense(vec![b01, s1.clone(), b12.clone()], v1).unwrap(),
            IdxTensor::from_dense(vec![b12, s2.clone()], v2).unwrap(),
        ],
        vec![0usize, 1, 2],
    )
    .unwrap();
    let projector = Projector::from_pairs([(s0.clone(), coord)]).unwrap();
    SubDomainTreeTN::new(tree, projector).unwrap()
}

fn make_chain_patch_c64(
    s0: &DynIndex,
    s1: &DynIndex,
    s2: &DynIndex,
    bond_dim: usize,
    coord: usize,
    scale: f64,
) -> SubDomainTreeTN<usize> {
    let b01 = DynIndex::new_dyn(bond_dim);
    let b12 = DynIndex::new_dyn(bond_dim);
    let d0 = s0.dim();
    let d1 = s1.dim();
    let d2 = s2.dim();

    let v0: Vec<Complex64> = (0..(d0 * bond_dim))
        .map(|i| {
            let re = scale * ((i as f64 + 1.0) * 0.37 + (coord as f64) * 0.13).sin();
            let im = scale * ((i as f64 + 1.5) * 0.23 - (coord as f64) * 0.19).cos();
            Complex64::new(re, im)
        })
        .collect();
    let v1: Vec<Complex64> = (0..(bond_dim * d1 * bond_dim))
        .map(|i| {
            let re = ((i as f64 + 2.0) * 0.29 - (coord as f64) * 0.17).cos();
            let im = ((i as f64 + 2.5) * 0.31 + (coord as f64) * 0.07).sin();
            Complex64::new(re, im)
        })
        .collect();
    let v2: Vec<Complex64> = (0..(bond_dim * d2))
        .map(|i| {
            let re = ((i as f64 + 3.0) * 0.41 + (coord as f64) * 0.11).sin();
            let im = ((i as f64 + 3.5) * 0.19 - (coord as f64) * 0.23).cos();
            Complex64::new(re, im)
        })
        .collect();

    let tree = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0.clone(), b01.clone()], v0).unwrap(),
            IdxTensor::from_dense(vec![b01, s1.clone(), b12.clone()], v1).unwrap(),
            IdxTensor::from_dense(vec![b12, s2.clone()], v2).unwrap(),
        ],
        vec![0usize, 1, 2],
    )
    .unwrap();
    let projector = Projector::from_pairs([(s0.clone(), coord)]).unwrap();
    SubDomainTreeTN::new(tree, projector).unwrap()
}

fn make_patch_f32(
    s0: &DynIndex,
    s1: &DynIndex,
    coord: usize,
    scale: f32,
) -> SubDomainTreeTN<usize> {
    let b01 = DynIndex::new_dyn(2);
    let v0: Vec<f32> = (0..(s0.dim() * 2))
        .map(|i| scale * ((i as f32 + 1.0) * 0.25 + (coord as f32) * 0.5))
        .collect();
    let v1: Vec<f32> = (0..(2 * s1.dim()))
        .map(|i| (i as f32 + 1.0) * 0.5 - (coord as f32) * 0.25)
        .collect();
    let tree = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0.clone(), b01.clone()], v0).unwrap(),
            IdxTensor::from_dense(vec![b01, s1.clone()], v1).unwrap(),
        ],
        vec![0usize, 1],
    )
    .unwrap();
    SubDomainTreeTN::new(tree, Projector::from_pairs([(s0.clone(), coord)]).unwrap()).unwrap()
}

fn make_patch_c32(
    s0: &DynIndex,
    s1: &DynIndex,
    coord: usize,
    scale: f32,
) -> SubDomainTreeTN<usize> {
    let b01 = DynIndex::new_dyn(2);
    let v0: Vec<Complex32> = (0..(s0.dim() * 2))
        .map(|i| {
            Complex32::new(
                scale * ((i as f32 + 1.0) * 0.25 + (coord as f32) * 0.5),
                scale * ((i as f32 + 2.0) * 0.125 - (coord as f32) * 0.25),
            )
        })
        .collect();
    let v1: Vec<Complex32> = (0..(2 * s1.dim()))
        .map(|i| {
            Complex32::new(
                (i as f32 + 1.0) * 0.5 - (coord as f32) * 0.25,
                (i as f32 + 1.0) * 0.25 + (coord as f32) * 0.125,
            )
        })
        .collect();
    let tree = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0.clone(), b01.clone()], v0).unwrap(),
            IdxTensor::from_dense(vec![b01, s1.clone()], v1).unwrap(),
        ],
        vec![0usize, 1],
    )
    .unwrap();
    SubDomainTreeTN::new(tree, Projector::from_pairs([(s0.clone(), coord)]).unwrap()).unwrap()
}

fn assert_real_scalars_bit_identical(left: &[AnyScalar], right: &[AnyScalar]) {
    assert_eq!(left.len(), right.len());
    for (l, r) in left.iter().zip(right.iter()) {
        assert!(l.is_real());
        assert!(r.is_real());
        assert_eq!(l.real().to_bits(), r.real().to_bits());
    }
}

fn assert_complex_scalars_bit_identical(left: &[AnyScalar], right: &[AnyScalar]) {
    assert_eq!(left.len(), right.len());
    for (l, r) in left.iter().zip(right.iter()) {
        assert!(l.is_complex());
        assert!(r.is_complex());
        let lc = l.as_c64().unwrap();
        let rc = r.as_c64().unwrap();
        assert_eq!(
            (lc.re.to_bits(), lc.im.to_bits()),
            (rc.re.to_bits(), rc.im.to_bits())
        );
    }
}

fn assert_real_scalars_close(left: &[AnyScalar], right: &[AnyScalar], tol: f64) {
    assert_eq!(left.len(), right.len());
    for (l, r) in left.iter().zip(right.iter()) {
        assert!(l.is_real());
        assert!(r.is_real());
        assert!(
            (l.real() - r.real()).abs() <= tol,
            "real mismatch: left={}, right={}, tol={tol}",
            l.real(),
            r.real()
        );
    }
}

fn assert_complex_scalars_close(left: &[AnyScalar], right: &[AnyScalar], tol: f64) {
    assert_eq!(left.len(), right.len());
    for (l, r) in left.iter().zip(right.iter()) {
        assert!(l.is_complex());
        assert!(r.is_complex());
        let lc = l.as_c64().unwrap();
        let rc = r.as_c64().unwrap();
        assert!(
            (lc - rc).norm() <= tol,
            "complex mismatch: left={lc}, right={rc}, tol={tol}"
        );
    }
}

#[test]
fn bit_identical_across_serial_and_lanes_f64_uneven_cost() {
    let s0 = DynIndex::new_dyn(5);
    let s1 = DynIndex::new_dyn(3);
    let s2 = DynIndex::new_dyn(2);

    // Uneven bond dims (8, 1, 6, 2), non-canonical insertion order, and coord=4 absent-zero.
    let partition = PartitionedTreeTN::from_subdomains(vec![
        make_chain_patch_f64(&s0, &s1, &s2, 2, 3, 1.5),
        make_chain_patch_f64(&s0, &s1, &s2, 8, 0, 2.0),
        make_chain_patch_f64(&s0, &s1, &s2, 6, 2, 0.75),
        make_chain_patch_f64(&s0, &s1, &s2, 1, 1, 1.25),
    ])
    .unwrap();

    // Multiple points per patch plus points on absent-zero coord=4, in permuted index order [s2, s0, s1].
    let indices = [s2.clone(), s0.clone(), s1.clone()];
    let points: Vec<usize> = vec![
        0, 0, 0, // patch 0
        1, 3, 2, // patch 3
        0, 4, 1, // absent-zero
        1, 0, 2, // patch 0
        0, 2, 1, // patch 2
        1, 1, 0, // patch 1
        0, 2, 2, // patch 2
        1, 4, 0, // absent-zero
    ];
    let shape = [3usize, 8];
    let batch = ColMajorArrayRef::new(&points, &shape).unwrap();

    let serial = partition.evaluate_batched(&indices, batch).unwrap();
    assert_eq!(serial[2].real().to_bits(), 0.0_f64.to_bits());
    assert_eq!(serial[7].real().to_bits(), 0.0_f64.to_bits());

    let mut lane1 = make_lanes(1);
    let res1 = partition
        .evaluate_batched_on_lanes(&indices, batch, &mut lane1)
        .unwrap();
    // Serial `evaluate_batched` uses `TreeTNEvaluator` while `_on_lanes` uses
    // `TreeTNCachedEvaluator::evaluate_batched_typed_on_session`, so multi-node
    // contractions agree to machine precision while absent zeros and all lane
    // counts (1, 2, 4) are bit-identical.
    assert_real_scalars_close(&serial, &res1, 1e-13);
    assert_eq!(res1[2].real().to_bits(), 0.0_f64.to_bits());
    assert_eq!(res1[7].real().to_bits(), 0.0_f64.to_bits());

    for lane_count in [2usize, 4] {
        let mut lanes = make_lanes(lane_count);
        let res = partition
            .evaluate_batched_on_lanes(&indices, batch, &mut lanes)
            .unwrap();
        assert_real_scalars_bit_identical(&res1, &res);
    }
}

#[test]
fn bit_identical_across_serial_and_lanes_c64_uneven_cost() {
    let s0 = DynIndex::new_dyn(5);
    let s1 = DynIndex::new_dyn(3);
    let s2 = DynIndex::new_dyn(2);

    let partition = PartitionedTreeTN::from_subdomains(vec![
        make_chain_patch_c64(&s0, &s1, &s2, 5, 2, 1.3),
        make_chain_patch_c64(&s0, &s1, &s2, 7, 0, 2.1),
        make_chain_patch_c64(&s0, &s1, &s2, 2, 3, 0.8),
        make_chain_patch_c64(&s0, &s1, &s2, 1, 1, 1.6),
    ])
    .unwrap();

    let indices = [s1.clone(), s2.clone(), s0.clone()];
    let points: Vec<usize> = vec![
        0, 1, 0, // patch 0
        2, 0, 4, // absent-zero
        1, 1, 2, // patch 2
        2, 1, 3, // patch 3
        0, 0, 1, // patch 1
        1, 0, 0, // patch 0
    ];
    let shape = [3usize, 6];
    let batch = ColMajorArrayRef::new(&points, &shape).unwrap();

    let serial = partition.evaluate_batched(&indices, batch).unwrap();
    let z_absent = serial[1].as_c64().unwrap();
    assert_eq!(
        (z_absent.re.to_bits(), z_absent.im.to_bits()),
        (0.0_f64.to_bits(), 0.0_f64.to_bits())
    );

    let mut lane1 = make_lanes(1);
    let res1 = partition
        .evaluate_batched_on_lanes(&indices, batch, &mut lane1)
        .unwrap();
    assert_complex_scalars_close(&serial, &res1, 1e-13);
    let z_absent_lanes = res1[1].as_c64().unwrap();
    assert_eq!(
        (z_absent_lanes.re.to_bits(), z_absent_lanes.im.to_bits()),
        (0.0_f64.to_bits(), 0.0_f64.to_bits())
    );

    for lane_count in [2usize, 4] {
        let mut lanes = make_lanes(lane_count);
        let res = partition
            .evaluate_batched_on_lanes(&indices, batch, &mut lanes)
            .unwrap();
        assert_complex_scalars_bit_identical(&res1, &res);
    }
}

#[test]
fn bit_identical_across_serial_and_lanes_f32_and_c32() {
    let s0 = DynIndex::new_dyn(4);
    let s1 = DynIndex::new_dyn(3);
    let indices = [s0.clone(), s1.clone()];
    let points: Vec<usize> = vec![
        0, 0, // patch 0
        2, 1, // patch 2
        3, 2, // absent-zero
        0, 2, // patch 0
        1, 0, // patch 1
    ];
    let shape = [2usize, 5];
    let batch = ColMajorArrayRef::new(&points, &shape).unwrap();

    let part_f32 = PartitionedTreeTN::from_subdomains(vec![
        make_patch_f32(&s0, &s1, 2, 0.75),
        make_patch_f32(&s0, &s1, 0, 1.5),
        make_patch_f32(&s0, &s1, 1, 2.25),
    ])
    .unwrap();
    let serial_f32 = part_f32.evaluate_batched(&indices, batch).unwrap();
    for lane_count in [1usize, 2, 4] {
        let mut lanes = make_lanes(lane_count);
        let res = part_f32
            .evaluate_batched_on_lanes(&indices, batch, &mut lanes)
            .unwrap();
        assert_real_scalars_bit_identical(&serial_f32, &res);
    }

    let part_c32 = PartitionedTreeTN::from_subdomains(vec![
        make_patch_c32(&s0, &s1, 1, 1.25),
        make_patch_c32(&s0, &s1, 0, 0.5),
        make_patch_c32(&s0, &s1, 2, 2.0),
    ])
    .unwrap();
    let serial_c32 = part_c32.evaluate_batched(&indices, batch).unwrap();
    for lane_count in [1usize, 2, 4] {
        let mut lanes = make_lanes(lane_count);
        let res = part_c32
            .evaluate_batched_on_lanes(&indices, batch, &mut lanes)
            .unwrap();
        assert_complex_scalars_bit_identical(&serial_c32, &res);
    }
}

#[test]
fn empty_point_batch_absent_zero_coverage_and_empty_partition() {
    let s0 = DynIndex::new_dyn(3);
    let s1 = DynIndex::new_dyn(2);
    let cov = vec![
        Projector::from_pairs([(s0.clone(), 0)]).unwrap(),
        Projector::from_pairs([(s0.clone(), 1)]).unwrap(),
    ];
    let partition = PartitionedTreeTN::from_subdomains(vec![make_patch_f32(&s0, &s1, 0, 1.0)])
        .unwrap()
        .with_coverage(cov)
        .unwrap();

    let mut lanes = make_lanes(2);
    let indices = [s0.clone(), s1.clone()];

    // Empty point batch.
    let empty_pts: [usize; 0] = [];
    let empty_shape = [2usize, 0];
    let empty_batch = ColMajorArrayRef::new(&empty_pts, &empty_shape).unwrap();
    let res_empty = partition
        .evaluate_batched_on_lanes(&indices, empty_batch, &mut lanes)
        .unwrap();
    assert!(res_empty.is_empty());

    // All points land on absent-zero patch (s0 = 1) inside coverage.
    let zero_pts = [1usize, 0, 1, 1];
    let zero_shape = [2usize, 2];
    let zero_batch = ColMajorArrayRef::new(&zero_pts, &zero_shape).unwrap();
    let serial_zero = partition.evaluate_batched(&indices, zero_batch).unwrap();
    let lanes_zero = partition
        .evaluate_batched_on_lanes(&indices, zero_batch, &mut lanes)
        .unwrap();
    assert_real_scalars_bit_identical(&serial_zero, &lanes_zero);

    // Empty partition returns real zeros.
    let empty_part: PartitionedTreeTN<usize> = PartitionedTreeTN::new();
    let serial_empty_part = empty_part.evaluate_batched(&indices, zero_batch).unwrap();
    let lanes_empty_part = empty_part
        .evaluate_batched_on_lanes(&indices, zero_batch, &mut lanes)
        .unwrap();
    assert_real_scalars_bit_identical(&serial_empty_part, &lanes_empty_part);
}

#[test]
fn preserves_validation_and_canonical_error_order() {
    let s0 = DynIndex::new_dyn(3);
    let s1 = DynIndex::new_dyn(2);
    let cov = vec![Projector::from_pairs([(s0.clone(), 0)]).unwrap()];
    let partition = PartitionedTreeTN::from_subdomains(vec![make_patch_f32(&s0, &s1, 0, 1.0)])
        .unwrap()
        .with_coverage(cov)
        .unwrap();
    let mut lanes = make_lanes(2);

    // 1D values -> InvalidOptions.
    let vals_1d = [0usize, 0];
    let shape_1d = [2usize];
    let batch_1d = ColMajorArrayRef::new(&vals_1d, &shape_1d).unwrap();
    assert!(matches!(
        partition.evaluate_batched_on_lanes(&[s0.clone(), s1.clone()], batch_1d, &mut lanes),
        Err(PartitionedTreeTNError::InvalidOptions { .. })
    ));

    // Row count mismatch -> InvalidOptions.
    let vals_rows = [0usize];
    let shape_rows = [1usize, 1];
    let batch_rows = ColMajorArrayRef::new(&vals_rows, &shape_rows).unwrap();
    assert!(matches!(
        partition.evaluate_batched_on_lanes(&[s0.clone(), s1.clone()], batch_rows, &mut lanes),
        Err(PartitionedTreeTNError::InvalidOptions { .. })
    ));

    // Duplicate index -> InvalidOptions.
    let vals_dup = [0usize, 0];
    let shape_dup = [2usize, 1];
    let batch_dup = ColMajorArrayRef::new(&vals_dup, &shape_dup).unwrap();
    assert!(matches!(
        partition.evaluate_batched_on_lanes(&[s0.clone(), s0.clone()], batch_dup, &mut lanes),
        Err(PartitionedTreeTNError::InvalidOptions { .. })
    ));

    // Out-of-bounds coordinate -> InvalidOptions.
    let vals_oob = [3usize, 0];
    let batch_oob = ColMajorArrayRef::new(&vals_oob, &shape_dup).unwrap();
    assert!(matches!(
        partition.evaluate_batched_on_lanes(&[s0.clone(), s1.clone()], batch_oob, &mut lanes),
        Err(PartitionedTreeTNError::InvalidOptions { .. })
    ));

    // Wrong site index -> SiteIndexMismatch.
    let s_other = DynIndex::new_dyn(2);
    let vals_ok = [0usize, 0];
    let batch_ok = ColMajorArrayRef::new(&vals_ok, &shape_dup).unwrap();
    assert!(matches!(
        partition.evaluate_batched_on_lanes(&[s0.clone(), s_other], batch_ok, &mut lanes),
        Err(PartitionedTreeTNError::SiteIndexMismatch)
    ));

    // OutsideCoverage: first offending point wins, matching serial.
    let vals_out = [0usize, 0, 1, 1, 2, 0];
    let shape_out = [2usize, 3];
    let batch_out = ColMajorArrayRef::new(&vals_out, &shape_out).unwrap();
    let serial_err = partition
        .evaluate_batched(&[s0.clone(), s1.clone()], batch_out)
        .unwrap_err();
    let lanes_err = partition
        .evaluate_batched_on_lanes(&[s0.clone(), s1.clone()], batch_out, &mut lanes)
        .unwrap_err();
    match (serial_err, lanes_err) {
        (
            PartitionedTreeTNError::OutsideCoverage { projector: sp },
            PartitionedTreeTNError::OutsideCoverage { projector: lp },
        ) => assert_eq!(sp, lp),
        (se, le) => panic!("expected OutsideCoverage, got serial={se:?}, lanes={le:?}"),
    }
}

#[test]
fn evaluate_batched_on_lanes_never_enters_default_backend() {
    let s0 = DynIndex::new_dyn(4);
    let s1 = DynIndex::new_dyn(3);
    let s2 = DynIndex::new_dyn(2);

    let part_f64 = PartitionedTreeTN::from_subdomains(vec![
        make_chain_patch_f64(&s0, &s1, &s2, 3, 0, 1.0),
        make_chain_patch_f64(&s0, &s1, &s2, 1, 1, 2.0),
        make_chain_patch_f64(&s0, &s1, &s2, 2, 2, 0.5),
    ])
    .unwrap();
    let part_c64 = PartitionedTreeTN::from_subdomains(vec![
        make_chain_patch_c64(&s0, &s1, &s2, 2, 0, 0.8),
        make_chain_patch_c64(&s0, &s1, &s2, 3, 1, 1.2),
        make_chain_patch_c64(&s0, &s1, &s2, 1, 2, 0.4),
    ])
    .unwrap();

    let indices = [s0.clone(), s1.clone(), s2.clone()];
    let points = vec![
        0, 0, 0, // patch 0
        1, 2, 1, // patch 1
        2, 1, 0, // patch 2
        3, 0, 1, // absent-zero
    ];
    let shape = [3usize, 4];
    let batch = ColMajorArrayRef::new(&points, &shape).unwrap();

    let expected_f64 = part_f64.evaluate_batched(&indices, batch).unwrap();
    let expected_c64 = part_c64.evaluate_batched(&indices, batch).unwrap();

    let (locked_tx, locked_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let holder = std::thread::spawn(move || {
        with_default_backend(|_global| {
            let _ = locked_tx.send(());
            let _ = release_rx.recv();
        });
    });

    locked_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("timed out acquiring process-global default backend lock");

    let (done_tx, done_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let mut lanes = make_lanes(2);
        let batch = ColMajorArrayRef::new(&points, &shape).unwrap();
        let got_f64 = part_f64
            .evaluate_batched_on_lanes(&indices, batch, &mut lanes)
            .unwrap();
        let got_c64 = part_c64
            .evaluate_batched_on_lanes(&indices, batch, &mut lanes)
            .unwrap();
        let _ = done_tx.send((got_f64, got_c64));
    });

    let result = done_rx.recv_timeout(Duration::from_secs(5));
    let _ = release_tx.send(());
    holder.join().expect("backend holder thread panicked");
    worker.join().expect("lanes worker thread panicked");

    let (got_f64, got_c64) =
        result.expect("evaluate_batched_on_lanes blocked on the process-global backend");
    assert_real_scalars_close(&expected_f64, &got_f64, 1e-13);
    assert_complex_scalars_close(&expected_c64, &got_c64, 1e-13);
}
