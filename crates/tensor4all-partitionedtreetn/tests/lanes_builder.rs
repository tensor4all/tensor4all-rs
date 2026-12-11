//! Tests for `PartitionedTreeTN::try_from_projectors_on_lanes` (#1575, #1495, #1500):
//! bit-for-bit parity with serial `try_from_projectors` across 1, 2, and 4 lanes
//! for f64, Complex64, f32, and Complex32, empty/all-None layouts, duplicate/overlap
//! rejection before build, deterministic layout-order first-error propagation,
//! `from_subdomains` validation parity, and zero global-backend entry.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use hataori_tenferro::TenferroLanes;
use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tensor4all_core::{AnyScalar, DynIndex, IdxTensor};
use tensor4all_partitionedtreetn::{PartitionedTreeTN, PartitionedTreeTNError, Projector};
use tensor4all_tensorbackend::explicit::Session;
use tensor4all_tensorbackend::with_default_backend;
use tensor4all_treetn::TreeTN;

fn make_lanes(count: usize) -> TenferroLanes {
    let engines = (0..count).map(|_| CpuEngine::serial()).collect();
    TenferroLanes::new(engines).expect("one serial CpuEngine per lane")
}

fn make_f64_chain(
    k: &DynIndex,
    s: &DynIndex,
    x: &DynIndex,
    bond_dim: usize,
    seed: f64,
) -> TreeTN<IdxTensor, usize> {
    let b01 = DynIndex::new_dyn(bond_dim);
    let b12 = DynIndex::new_dyn(bond_dim);

    let mut d0 = Vec::with_capacity(k.dim * bond_dim);
    for b in 0..bond_dim {
        for ik in 0..k.dim {
            d0.push(seed + 0.13 * (ik as f64) + 0.37 * (b as f64));
        }
    }

    let mut d1 = Vec::with_capacity(bond_dim * s.dim * bond_dim);
    for br in 0..bond_dim {
        for is in 0..s.dim {
            for bl in 0..bond_dim {
                d1.push(
                    0.5 + 0.07 * seed + 0.29 * (is as f64) + 0.17 * (bl as f64)
                        - 0.23 * (br as f64),
                );
            }
        }
    }

    let mut d2 = Vec::with_capacity(bond_dim * x.dim);
    for ix in 0..x.dim {
        for b in 0..bond_dim {
            d2.push(0.3 * seed - 0.41 * (ix as f64) + 0.31 * (b as f64));
        }
    }

    let t0 = IdxTensor::from_dense(vec![k.clone(), b01.clone()], d0).unwrap();
    let t1 = IdxTensor::from_dense(vec![b01, s.clone(), b12.clone()], d1).unwrap();
    let t2 = IdxTensor::from_dense(vec![b12, x.clone()], d2).unwrap();
    TreeTN::from_tensors(vec![t0, t1, t2], vec![0usize, 1, 2]).unwrap()
}

fn make_c64_chain(
    k: &DynIndex,
    s: &DynIndex,
    x: &DynIndex,
    bond_dim: usize,
    seed: f64,
) -> TreeTN<IdxTensor, usize> {
    let b01 = DynIndex::new_dyn(bond_dim);
    let b12 = DynIndex::new_dyn(bond_dim);

    let mut d0 = Vec::with_capacity(k.dim * bond_dim);
    for b in 0..bond_dim {
        for ik in 0..k.dim {
            let re = seed + 0.13 * (ik as f64) + 0.37 * (b as f64);
            let im = -0.21 * seed + 0.19 * (ik as f64) - 0.11 * (b as f64);
            d0.push(Complex64::new(re, im));
        }
    }

    let mut d1 = Vec::with_capacity(bond_dim * s.dim * bond_dim);
    for br in 0..bond_dim {
        for is in 0..s.dim {
            for bl in 0..bond_dim {
                let re = 0.5 + 0.07 * seed + 0.29 * (is as f64) + 0.17 * (bl as f64)
                    - 0.23 * (br as f64);
                let im = 0.11 * (is as f64) - 0.05 * (bl as f64) + 0.13 * (br as f64);
                d1.push(Complex64::new(re, im));
            }
        }
    }

    let mut d2 = Vec::with_capacity(bond_dim * x.dim);
    for ix in 0..x.dim {
        for b in 0..bond_dim {
            let re = 0.3 * seed - 0.41 * (ix as f64) + 0.31 * (b as f64);
            let im = 0.27 * (ix as f64) + 0.09 * (b as f64) - 0.15 * seed;
            d2.push(Complex64::new(re, im));
        }
    }

    let t0 = IdxTensor::from_dense(vec![k.clone(), b01.clone()], d0).unwrap();
    let t1 = IdxTensor::from_dense(vec![b01, s.clone(), b12.clone()], d1).unwrap();
    let t2 = IdxTensor::from_dense(vec![b12, x.clone()], d2).unwrap();
    TreeTN::from_tensors(vec![t0, t1, t2], vec![0usize, 1, 2]).unwrap()
}

fn make_f32_chain(
    k: &DynIndex,
    s: &DynIndex,
    x: &DynIndex,
    bond_dim: usize,
    seed: f32,
) -> TreeTN<IdxTensor, usize> {
    let b01 = DynIndex::new_dyn(bond_dim);
    let b12 = DynIndex::new_dyn(bond_dim);

    let mut d0 = Vec::with_capacity(k.dim * bond_dim);
    for b in 0..bond_dim {
        for ik in 0..k.dim {
            d0.push(seed + 0.13 * (ik as f32) + 0.37 * (b as f32));
        }
    }

    let mut d1 = Vec::with_capacity(bond_dim * s.dim * bond_dim);
    for br in 0..bond_dim {
        for is in 0..s.dim {
            for bl in 0..bond_dim {
                d1.push(
                    0.5 + 0.07 * seed + 0.29 * (is as f32) + 0.17 * (bl as f32)
                        - 0.23 * (br as f32),
                );
            }
        }
    }

    let mut d2 = Vec::with_capacity(bond_dim * x.dim);
    for ix in 0..x.dim {
        for b in 0..bond_dim {
            d2.push(0.3 * seed - 0.41 * (ix as f32) + 0.31 * (b as f32));
        }
    }

    let t0 = IdxTensor::from_dense(vec![k.clone(), b01.clone()], d0).unwrap();
    let t1 = IdxTensor::from_dense(vec![b01, s.clone(), b12.clone()], d1).unwrap();
    let t2 = IdxTensor::from_dense(vec![b12, x.clone()], d2).unwrap();
    TreeTN::from_tensors(vec![t0, t1, t2], vec![0usize, 1, 2]).unwrap()
}

fn make_c32_chain(
    k: &DynIndex,
    s: &DynIndex,
    x: &DynIndex,
    bond_dim: usize,
    seed: f32,
) -> TreeTN<IdxTensor, usize> {
    let b01 = DynIndex::new_dyn(bond_dim);
    let b12 = DynIndex::new_dyn(bond_dim);

    let mut d0 = Vec::with_capacity(k.dim * bond_dim);
    for b in 0..bond_dim {
        for ik in 0..k.dim {
            let re = seed + 0.13 * (ik as f32) + 0.37 * (b as f32);
            let im = -0.21 * seed + 0.19 * (ik as f32) - 0.11 * (b as f32);
            d0.push(Complex32::new(re, im));
        }
    }

    let mut d1 = Vec::with_capacity(bond_dim * s.dim * bond_dim);
    for br in 0..bond_dim {
        for is in 0..s.dim {
            for bl in 0..bond_dim {
                let re = 0.5 + 0.07 * seed + 0.29 * (is as f32) + 0.17 * (bl as f32)
                    - 0.23 * (br as f32);
                let im = 0.11 * (is as f32) - 0.05 * (bl as f32) + 0.13 * (br as f32);
                d1.push(Complex32::new(re, im));
            }
        }
    }

    let mut d2 = Vec::with_capacity(bond_dim * x.dim);
    for ix in 0..x.dim {
        for b in 0..bond_dim {
            let re = 0.3 * seed - 0.41 * (ix as f32) + 0.31 * (b as f32);
            let im = 0.27 * (ix as f32) + 0.09 * (b as f32) - 0.15 * seed;
            d2.push(Complex32::new(re, im));
        }
    }

    let t0 = IdxTensor::from_dense(vec![k.clone(), b01.clone()], d0).unwrap();
    let t1 = IdxTensor::from_dense(vec![b01, s.clone(), b12.clone()], d1).unwrap();
    let t2 = IdxTensor::from_dense(vec![b12, x.clone()], d2).unwrap();
    TreeTN::from_tensors(vec![t0, t1, t2], vec![0usize, 1, 2]).unwrap()
}

fn assert_partitions_bit_identical_f64(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
) {
    assert_eq!(actual.coverage(), expected.coverage());
    assert_eq!(actual.len(), expected.len());
    let expected_keys: Vec<Projector> = expected.projectors().cloned().collect();
    let actual_keys: Vec<Projector> = actual.projectors().cloned().collect();
    assert_eq!(actual_keys, expected_keys);

    for key in &expected_keys {
        let a_patch = actual.get(key).unwrap();
        let e_patch = expected.get(key).unwrap();
        assert_eq!(a_patch.data().link_dims(), e_patch.data().link_dims());
        let mut nodes = e_patch.data().node_names();
        nodes.sort();
        for node in nodes {
            let a_vals = a_patch
                .data()
                .tensor(a_patch.data().node_index(&node).unwrap())
                .unwrap()
                .to_vec::<f64>()
                .unwrap();
            let e_vals = e_patch
                .data()
                .tensor(e_patch.data().node_index(&node).unwrap())
                .unwrap()
                .to_vec::<f64>()
                .unwrap();
            assert_eq!(a_vals.len(), e_vals.len());
            for (av, ev) in a_vals.iter().zip(e_vals.iter()) {
                assert_eq!(av.to_bits(), ev.to_bits());
            }
        }
    }
}

fn assert_partitions_bit_identical_c64(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
) {
    assert_eq!(actual.coverage(), expected.coverage());
    assert_eq!(actual.len(), expected.len());
    let expected_keys: Vec<Projector> = expected.projectors().cloned().collect();
    let actual_keys: Vec<Projector> = actual.projectors().cloned().collect();
    assert_eq!(actual_keys, expected_keys);

    for key in &expected_keys {
        let a_patch = actual.get(key).unwrap();
        let e_patch = expected.get(key).unwrap();
        assert_eq!(a_patch.data().link_dims(), e_patch.data().link_dims());
        let mut nodes = e_patch.data().node_names();
        nodes.sort();
        for node in nodes {
            let a_vals = a_patch
                .data()
                .tensor(a_patch.data().node_index(&node).unwrap())
                .unwrap()
                .to_vec::<Complex64>()
                .unwrap();
            let e_vals = e_patch
                .data()
                .tensor(e_patch.data().node_index(&node).unwrap())
                .unwrap()
                .to_vec::<Complex64>()
                .unwrap();
            assert_eq!(a_vals.len(), e_vals.len());
            for (av, ev) in a_vals.iter().zip(e_vals.iter()) {
                assert_eq!(av.re.to_bits(), ev.re.to_bits());
                assert_eq!(av.im.to_bits(), ev.im.to_bits());
            }
        }
    }
}

fn assert_partitions_bit_identical_f32(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
) {
    assert_eq!(actual.coverage(), expected.coverage());
    assert_eq!(actual.len(), expected.len());
    let expected_keys: Vec<Projector> = expected.projectors().cloned().collect();
    let actual_keys: Vec<Projector> = actual.projectors().cloned().collect();
    assert_eq!(actual_keys, expected_keys);

    for key in &expected_keys {
        let a_patch = actual.get(key).unwrap();
        let e_patch = expected.get(key).unwrap();
        assert_eq!(a_patch.data().link_dims(), e_patch.data().link_dims());
        let mut nodes = e_patch.data().node_names();
        nodes.sort();
        for node in nodes {
            let a_vals = a_patch
                .data()
                .tensor(a_patch.data().node_index(&node).unwrap())
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            let e_vals = e_patch
                .data()
                .tensor(e_patch.data().node_index(&node).unwrap())
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            assert_eq!(a_vals.len(), e_vals.len());
            for (av, ev) in a_vals.iter().zip(e_vals.iter()) {
                assert_eq!(av.to_bits(), ev.to_bits());
            }
        }
    }
}

fn assert_partitions_bit_identical_c32(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
) {
    assert_eq!(actual.coverage(), expected.coverage());
    assert_eq!(actual.len(), expected.len());
    let expected_keys: Vec<Projector> = expected.projectors().cloned().collect();
    let actual_keys: Vec<Projector> = actual.projectors().cloned().collect();
    assert_eq!(actual_keys, expected_keys);

    for key in &expected_keys {
        let a_patch = actual.get(key).unwrap();
        let e_patch = expected.get(key).unwrap();
        assert_eq!(a_patch.data().link_dims(), e_patch.data().link_dims());
        let mut nodes = e_patch.data().node_names();
        nodes.sort();
        for node in nodes {
            let a_vals = a_patch
                .data()
                .tensor(a_patch.data().node_index(&node).unwrap())
                .unwrap()
                .to_vec::<Complex32>()
                .unwrap();
            let e_vals = e_patch
                .data()
                .tensor(e_patch.data().node_index(&node).unwrap())
                .unwrap()
                .to_vec::<Complex32>()
                .unwrap();
            assert_eq!(a_vals.len(), e_vals.len());
            for (av, ev) in a_vals.iter().zip(e_vals.iter()) {
                assert_eq!(av.re.to_bits(), ev.re.to_bits());
                assert_eq!(av.im.to_bits(), ev.im.to_bits());
            }
        }
    }
}

#[test]
fn try_from_projectors_on_lanes_bit_identical_all_dtypes_and_uneven_costs() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(3);
    let x = DynIndex::new_dyn(2);

    // Non-canonical layout order with uneven bond dimensions and two absent (None) patches.
    let layout: Vec<Projector> = vec![
        Projector::from_pairs([(k.clone(), 1), (s.clone(), 2)]).unwrap(),
        Projector::from_pairs([(k.clone(), 0), (s.clone(), 1)]).unwrap(),
        Projector::from_pairs([(k.clone(), 1), (s.clone(), 0)]).unwrap(),
        Projector::from_pairs([(k.clone(), 0), (s.clone(), 0)]).unwrap(),
        Projector::from_pairs([(k.clone(), 1), (s.clone(), 1)]).unwrap(),
        Projector::from_pairs([(k.clone(), 0), (s.clone(), 2)]).unwrap(),
    ];

    let spec_for = |p: &Projector| -> Option<(usize, f64)> {
        match (p.get(&k), p.get(&s)) {
            (Some(0), Some(1)) | (Some(1), Some(0)) => None,
            (Some(1), Some(2)) => Some((5, 6.0)),
            (Some(0), Some(0)) => Some((2, 1.0)),
            (Some(1), Some(1)) => Some((4, 5.0)),
            (Some(0), Some(2)) => Some((1, 3.0)),
            _ => unreachable!("unexpected projector"),
        }
    };

    // f64
    let serial_f64 = PartitionedTreeTN::try_from_projectors(&layout, |p| {
        Ok(spec_for(p).map(|(bd, seed)| make_f64_chain(&k, &s, &x, bd, seed)))
    })
    .unwrap();
    assert_eq!(serial_f64.len(), 4);

    // Complex64
    let serial_c64 = PartitionedTreeTN::try_from_projectors(&layout, |p| {
        Ok(spec_for(p).map(|(bd, seed)| make_c64_chain(&k, &s, &x, bd, seed)))
    })
    .unwrap();
    assert_eq!(serial_c64.len(), 4);

    // f32
    let serial_f32 = PartitionedTreeTN::try_from_projectors(&layout, |p| {
        Ok(spec_for(p).map(|(bd, seed)| make_f32_chain(&k, &s, &x, bd, seed as f32)))
    })
    .unwrap();
    assert_eq!(serial_f32.len(), 4);

    // Complex32
    let serial_c32 = PartitionedTreeTN::try_from_projectors(&layout, |p| {
        Ok(spec_for(p).map(|(bd, seed)| make_c32_chain(&k, &s, &x, bd, seed as f32)))
    })
    .unwrap();
    assert_eq!(serial_c32.len(), 4);

    for lane_count in [1usize, 2, 4] {
        let mut lanes = make_lanes(lane_count);

        let par_f64 = PartitionedTreeTN::try_from_projectors_on_lanes(
            &layout,
            |p, _session| Ok(spec_for(p).map(|(bd, seed)| make_f64_chain(&k, &s, &x, bd, seed))),
            &mut lanes,
        )
        .unwrap();
        assert_partitions_bit_identical_f64(&par_f64, &serial_f64);

        let par_c64 = PartitionedTreeTN::try_from_projectors_on_lanes(
            &layout,
            |p, _session| Ok(spec_for(p).map(|(bd, seed)| make_c64_chain(&k, &s, &x, bd, seed))),
            &mut lanes,
        )
        .unwrap();
        assert_partitions_bit_identical_c64(&par_c64, &serial_c64);

        let par_f32 = PartitionedTreeTN::try_from_projectors_on_lanes(
            &layout,
            |p, _session| {
                Ok(spec_for(p).map(|(bd, seed)| make_f32_chain(&k, &s, &x, bd, seed as f32)))
            },
            &mut lanes,
        )
        .unwrap();
        assert_partitions_bit_identical_f32(&par_f32, &serial_f32);

        let par_c32 = PartitionedTreeTN::try_from_projectors_on_lanes(
            &layout,
            |p, _session| {
                Ok(spec_for(p).map(|(bd, seed)| make_c32_chain(&k, &s, &x, bd, seed as f32)))
            },
            &mut lanes,
        )
        .unwrap();
        assert_partitions_bit_identical_c32(&par_c32, &serial_c32);
    }

    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let on_session = PartitionedTreeTN::try_from_projectors_on_session(
        &layout,
        |p, _session| Ok(spec_for(p).map(|(bd, seed)| make_f64_chain(&k, &s, &x, bd, seed))),
        &mut session,
    )
    .unwrap();
    assert_partitions_bit_identical_f64(&on_session, &serial_f64);
}

#[test]
fn try_from_projectors_on_lanes_empty_and_all_none() {
    let site = DynIndex::new_dyn(2);
    let p0 = Projector::from_pairs([(site.clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(site, 1)]).unwrap();

    for lane_count in [1usize, 2, 4] {
        let mut lanes = make_lanes(lane_count);

        let called = AtomicUsize::new(0);
        let empty: PartitionedTreeTN<usize> = PartitionedTreeTN::try_from_projectors_on_lanes(
            &[],
            |_, _| {
                called.fetch_add(1, Ordering::Relaxed);
                Ok(None)
            },
            &mut lanes,
        )
        .unwrap();
        assert!(empty.is_empty());
        assert_eq!(called.load(Ordering::Relaxed), 0);

        let none_called = AtomicUsize::new(0);
        let all_none: PartitionedTreeTN<usize> = PartitionedTreeTN::try_from_projectors_on_lanes(
            &[p0.clone(), p1.clone()],
            |_, _| {
                none_called.fetch_add(1, Ordering::Relaxed);
                Ok(None)
            },
            &mut lanes,
        )
        .unwrap();
        assert!(all_none.is_empty());
        assert_eq!(none_called.load(Ordering::Relaxed), 2);
    }
}

#[test]
fn try_from_projectors_on_lanes_rejects_duplicates_and_overlaps_before_build() {
    let site_a = DynIndex::new_dyn(2);
    let site_b = DynIndex::new_dyn(2);
    let p0 = Projector::from_pairs([(site_a.clone(), 0)]).unwrap();
    let p0_b0 = Projector::from_pairs([(site_a, 0), (site_b, 0)]).unwrap();

    for lane_count in [1usize, 2, 4] {
        let mut lanes = make_lanes(lane_count);

        let dup_calls = AtomicUsize::new(0);
        let dup_err = PartitionedTreeTN::<usize>::try_from_projectors_on_lanes(
            &[p0.clone(), p0.clone()],
            |_, _| {
                dup_calls.fetch_add(1, Ordering::Relaxed);
                Ok(None)
            },
            &mut lanes,
        )
        .unwrap_err();
        assert!(matches!(
            dup_err,
            PartitionedTreeTNError::OverlappingProjectors
        ));
        assert_eq!(dup_calls.load(Ordering::Relaxed), 0);

        let overlap_calls = AtomicUsize::new(0);
        let overlap_err = PartitionedTreeTN::<usize>::try_from_projectors_on_lanes(
            &[p0.clone(), p0_b0.clone()],
            |_, _| {
                overlap_calls.fetch_add(1, Ordering::Relaxed);
                Ok(None)
            },
            &mut lanes,
        )
        .unwrap_err();
        assert!(matches!(
            overlap_err,
            PartitionedTreeTNError::OverlappingProjectors
        ));
        assert_eq!(overlap_calls.load(Ordering::Relaxed), 0);
    }
}

#[test]
fn try_from_projectors_on_lanes_preserves_canonical_first_error_order() {
    let site = DynIndex::new_dyn(4);
    let layout: Vec<Projector> = (0..4)
        .map(|val| Projector::from_pairs([(site.clone(), val)]).unwrap())
        .collect();

    // Entry 1 returns SiteIndexMismatch, entry 3 returns Empty.
    // On >= 2 lanes, entry 1 waits until entry 3 has already failed chronologically,
    // verifying that layout-order entry 1 still wins.
    let serial_err =
        PartitionedTreeTN::<usize>::try_from_projectors(&layout, |p| match p.get(&site) {
            Some(1) => Err(PartitionedTreeTNError::SiteIndexMismatch),
            Some(3) => Err(PartitionedTreeTNError::Empty),
            _ => Ok(None),
        })
        .unwrap_err();
    assert!(matches!(
        serial_err,
        PartitionedTreeTNError::SiteIndexMismatch
    ));

    for lane_count in [1usize, 2, 4] {
        let mut lanes = make_lanes(lane_count);
        let entry3_failed = Arc::new(AtomicBool::new(false));
        let err = PartitionedTreeTN::<usize>::try_from_projectors_on_lanes(
            &layout,
            |p, _session| match p.get(&site) {
                Some(1) => {
                    if lane_count > 1 {
                        let deadline = Instant::now() + Duration::from_millis(200);
                        while !entry3_failed.load(Ordering::Acquire) && Instant::now() < deadline {
                            std::thread::yield_now();
                        }
                    }
                    Err(PartitionedTreeTNError::SiteIndexMismatch)
                }
                Some(3) => {
                    entry3_failed.store(true, Ordering::Release);
                    Err(PartitionedTreeTNError::Empty)
                }
                _ => Ok(None),
            },
            &mut lanes,
        )
        .unwrap_err();
        assert!(
            matches!(err, PartitionedTreeTNError::SiteIndexMismatch),
            "lane_count={lane_count}: expected entry 1 SiteIndexMismatch, got {err:?}"
        );
    }
}

#[test]
fn try_from_projectors_on_lanes_preserves_from_subdomains_validation() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);
    let p0 = Projector::from_pairs([(k.clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(k.clone(), 1)]).unwrap();
    let mut lanes = make_lanes(2);

    // SiteIndexMismatch
    let other_x = DynIndex::new_dyn(2);
    let site_err = PartitionedTreeTN::try_from_projectors_on_lanes(
        &[p0.clone(), p1.clone()],
        |p, _| {
            if p == &p0 {
                Ok(Some(make_c64_chain(&k, &s, &x, 2, 1.0)))
            } else {
                Ok(Some(make_c64_chain(&k, &s, &other_x, 2, 2.0)))
            }
        },
        &mut lanes,
    )
    .unwrap_err();
    assert!(matches!(
        site_err,
        PartitionedTreeTNError::SiteIndexMismatch
    ));

    // DTypeMismatch
    let dtype_err = PartitionedTreeTN::try_from_projectors_on_lanes(
        &[p0.clone(), p1.clone()],
        |p, _| {
            if p == &p0 {
                Ok(Some(make_c64_chain(&k, &s, &x, 2, 1.0)))
            } else {
                Ok(Some(make_f64_chain(&k, &s, &x, 2, 2.0)))
            }
        },
        &mut lanes,
    )
    .unwrap_err();
    assert!(matches!(
        dtype_err,
        PartitionedTreeTNError::DTypeMismatch { .. }
    ));

    // TopologyMismatch
    let topo_err = PartitionedTreeTN::try_from_projectors_on_lanes(
        &[p0.clone(), p1.clone()],
        |p, _| {
            if p == &p0 {
                Ok(Some(make_c64_chain(&k, &s, &x, 2, 1.0)))
            } else {
                let t = IdxTensor::from_dense(
                    vec![k.clone(), s.clone(), x.clone()],
                    vec![Complex64::new(1.0, 0.0); 8],
                )
                .unwrap();
                Ok(Some(TreeTN::from_tensors(vec![t], vec![0usize]).unwrap()))
            }
        },
        &mut lanes,
    )
    .unwrap_err();
    assert!(matches!(topo_err, PartitionedTreeTNError::TopologyMismatch));

    // ProjectorIndexNotFound (from SubDomainTreeTN::new_on_session)
    let missing_site = DynIndex::new_dyn(2);
    let p_missing = Projector::from_pairs([(missing_site, 0)]).unwrap();
    let proj_err = PartitionedTreeTN::try_from_projectors_on_lanes(
        &[p_missing],
        |_, _| Ok(Some(make_c64_chain(&k, &s, &x, 2, 1.0))),
        &mut lanes,
    )
    .unwrap_err();
    assert!(matches!(
        proj_err,
        PartitionedTreeTNError::ProjectorIndexNotFound { .. }
    ));
}

#[test]
fn try_from_projectors_on_lanes_never_enters_global_backend() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(3);
    let x = DynIndex::new_dyn(2);
    let layout: Vec<Projector> = vec![
        Projector::from_pairs([(k.clone(), 0), (s.clone(), 0)]).unwrap(),
        Projector::from_pairs([(k.clone(), 0), (s.clone(), 1)]).unwrap(),
        Projector::from_pairs([(k.clone(), 1), (s.clone(), 0)]).unwrap(),
        Projector::from_pairs([(k.clone(), 1), (s.clone(), 2)]).unwrap(),
    ];

    let scale = AnyScalar::new_real(1.5);
    let serial = PartitionedTreeTN::try_from_projectors(&layout, |p| {
        let ik = p.get(&k).unwrap();
        let is = p.get(&s).unwrap();
        if ik == 0 && is == 1 {
            Ok(None)
        } else {
            let mut tree = make_c64_chain(&k, &s, &x, 2 + ik, (ik * 3 + is) as f64);
            tree.scale_mut(scale.clone())
                .map_err(PartitionedTreeTNError::from)?;
            Ok(Some(tree))
        }
    })
    .unwrap();

    // Hold the process-global default backend lock on a background thread across
    // the entire `try_from_projectors_on_lanes` call on a worker thread bounded
    // by a 5s watchdog; any hidden global-backend entry inside lanes fails fast
    // instead of hanging.
    for lane_count in [1usize, 2, 4] {
        let (locked_tx, locked_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let holder = std::thread::spawn(move || {
            with_default_backend(|_global| {
                let _ = locked_tx.send(());
                let _ = release_rx.recv();
            });
        });

        locked_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("timed out acquiring process-global default backend lock");

        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let worker_layout = layout.clone();
        let worker_k = k.clone();
        let worker_s = s.clone();
        let worker_x = x.clone();
        let worker_scale = scale.clone();
        let worker = std::thread::spawn(move || {
            let mut lanes = make_lanes(lane_count);
            let actual = PartitionedTreeTN::try_from_projectors_on_lanes(
                &worker_layout,
                |p, session| {
                    let ik = p.get(&worker_k).unwrap();
                    let is = p.get(&worker_s).unwrap();
                    if ik == 0 && is == 1 {
                        Ok(None)
                    } else {
                        let mut tree = make_c64_chain(
                            &worker_k,
                            &worker_s,
                            &worker_x,
                            2 + ik,
                            (ik * 3 + is) as f64,
                        );
                        tree.scale_mut_on_session(worker_scale.clone(), session)
                            .map_err(PartitionedTreeTNError::from)?;
                        Ok(Some(tree))
                    }
                },
                &mut lanes,
            )
            .unwrap();
            let _ = done_tx.send(actual);
        });

        let recv_result = done_rx.recv_timeout(Duration::from_secs(5));
        let _ = release_tx.send(());
        holder
            .join()
            .expect("default-backend holder thread panicked");
        let actual = recv_result.expect(
            "timed out waiting for try_from_projectors_on_lanes while process-global default backend was held",
        );
        worker.join().expect("lane worker thread panicked");
        assert_partitions_bit_identical_c64(&actual, &serial);
    }
}
