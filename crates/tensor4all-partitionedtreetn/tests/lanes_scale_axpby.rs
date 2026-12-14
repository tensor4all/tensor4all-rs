//! Tests for `PartitionedTreeTN::scale_on_lanes` and
//! `PartitionedTreeTN::axpby_truncated_on_lanes` (#1495, #1498, #1575).

use std::collections::HashSet;
use std::sync::mpsc;
use std::time::Duration;

use hataori_tenferro::TenferroLanes;
use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tensor4all_core::{AnyScalar, DynIndex, IdxTensor};
use tensor4all_partitionedtreetn::{
    DerivationKind, DerivedRegion, DerivedTag, PartitionedTreeTN, PartitionedTreeTNError,
    Projector, SubDomainTreeTN,
};
use tensor4all_tensorbackend::explicit::Session;
use tensor4all_tensorbackend::with_default_backend;
use tensor4all_treetn::{TreeTN, TruncationOptions};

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
    assert_eq!(actual.coverage(), expected.coverage(), "coverage mismatch");
    assert_eq!(actual.len(), expected.len(), "patch count mismatch");
    let expected_keys: HashSet<Projector> = expected.projectors().cloned().collect();
    let actual_keys: HashSet<Projector> = actual.projectors().cloned().collect();
    assert_eq!(actual_keys, expected_keys, "projector keys mismatch");
    for key in &expected_keys {
        let a_patch = actual.get(key).unwrap();
        let e_patch = expected.get(key).unwrap();
        assert_eq!(a_patch.data().link_dims(), e_patch.data().link_dims());
        for node in 0..3usize {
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
    assert_eq!(actual.coverage(), expected.coverage(), "coverage mismatch");
    assert_eq!(actual.len(), expected.len(), "patch count mismatch");
    let expected_keys: HashSet<Projector> = expected.projectors().cloned().collect();
    let actual_keys: HashSet<Projector> = actual.projectors().cloned().collect();
    assert_eq!(actual_keys, expected_keys, "projector keys mismatch");
    for key in &expected_keys {
        let a_patch = actual.get(key).unwrap();
        let e_patch = expected.get(key).unwrap();
        assert_eq!(a_patch.data().link_dims(), e_patch.data().link_dims());
        for node in 0..3usize {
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
    assert_eq!(actual.coverage(), expected.coverage(), "coverage mismatch");
    assert_eq!(actual.len(), expected.len(), "patch count mismatch");
    let expected_keys: HashSet<Projector> = expected.projectors().cloned().collect();
    let actual_keys: HashSet<Projector> = actual.projectors().cloned().collect();
    assert_eq!(actual_keys, expected_keys, "projector keys mismatch");
    for key in &expected_keys {
        let a_patch = actual.get(key).unwrap();
        let e_patch = expected.get(key).unwrap();
        assert_eq!(a_patch.data().link_dims(), e_patch.data().link_dims());
        for node in 0..3usize {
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
    assert_eq!(actual.coverage(), expected.coverage(), "coverage mismatch");
    assert_eq!(actual.len(), expected.len(), "patch count mismatch");
    let expected_keys: HashSet<Projector> = expected.projectors().cloned().collect();
    let actual_keys: HashSet<Projector> = actual.projectors().cloned().collect();
    assert_eq!(actual_keys, expected_keys, "projector keys mismatch");
    for key in &expected_keys {
        let a_patch = actual.get(key).unwrap();
        let e_patch = expected.get(key).unwrap();
        assert_eq!(a_patch.data().link_dims(), e_patch.data().link_dims());
        for node in 0..3usize {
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

fn assert_partitions_close_to_serial_c64(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
    rtol: f64,
) {
    assert_eq!(actual.coverage(), expected.coverage(), "coverage mismatch");
    assert_eq!(actual.len(), expected.len(), "patch count mismatch");
    let expected_keys: HashSet<Projector> = expected.projectors().cloned().collect();
    let actual_keys: HashSet<Projector> = actual.projectors().cloned().collect();
    assert_eq!(actual_keys, expected_keys, "projector keys mismatch");
    for key in &expected_keys {
        let a_patch = actual.get(key).unwrap();
        let e_patch = expected.get(key).unwrap();
        assert_eq!(a_patch.data().link_dims(), e_patch.data().link_dims());
        let a_dense = a_patch
            .data()
            .contract_to_tensor()
            .unwrap()
            .to_vec::<Complex64>()
            .unwrap();
        let e_dense = e_patch
            .data()
            .contract_to_tensor()
            .unwrap()
            .to_vec::<Complex64>()
            .unwrap();
        let diff_norm: f64 = a_dense
            .iter()
            .zip(e_dense.iter())
            .map(|(a, e)| (a - e).norm_sqr())
            .sum::<f64>()
            .sqrt();
        let ref_norm: f64 = e_dense.iter().map(|e| e.norm_sqr()).sum::<f64>().sqrt();
        assert!(
            diff_norm <= rtol * ref_norm.max(1.0),
            "patch {key:?} relative difference {diff_norm:e} / {ref_norm:e} exceeds {rtol:e}"
        );
    }
}

fn assert_partitions_close_to_serial_f64(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
    rtol: f64,
) {
    assert_eq!(actual.coverage(), expected.coverage(), "coverage mismatch");
    assert_eq!(actual.len(), expected.len(), "patch count mismatch");
    let expected_keys: HashSet<Projector> = expected.projectors().cloned().collect();
    let actual_keys: HashSet<Projector> = actual.projectors().cloned().collect();
    assert_eq!(actual_keys, expected_keys, "projector keys mismatch");
    for key in &expected_keys {
        let a_patch = actual.get(key).unwrap();
        let e_patch = expected.get(key).unwrap();
        assert_eq!(a_patch.data().link_dims(), e_patch.data().link_dims());
        let a_dense = a_patch
            .data()
            .contract_to_tensor()
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        let e_dense = e_patch
            .data()
            .contract_to_tensor()
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        let diff_norm: f64 = a_dense
            .iter()
            .zip(e_dense.iter())
            .map(|(a, e)| (a - e) * (a - e))
            .sum::<f64>()
            .sqrt();
        let ref_norm: f64 = e_dense.iter().map(|e| e * e).sum::<f64>().sqrt();
        assert!(
            diff_norm <= rtol * ref_norm.max(1.0),
            "patch {key:?} relative difference {diff_norm:e} / {ref_norm:e} exceeds {rtol:e}"
        );
    }
}

#[test]
fn scale_on_lanes_bit_identical_all_dtypes_and_edge_cases() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);
    let p00 = Projector::from_pairs([(k.clone(), 0), (s.clone(), 0)]).unwrap();
    let p01 = Projector::from_pairs([(k.clone(), 0), (s.clone(), 1)]).unwrap();
    let p10 = Projector::from_pairs([(k.clone(), 1), (s.clone(), 0)]).unwrap();

    // f64 + coverage preservation + real, zero, and complex scalars.
    let part_f64 = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(make_f64_chain(&k, &s, &x, 1, 1.0), p00.clone()).unwrap(),
        SubDomainTreeTN::new(make_f64_chain(&k, &s, &x, 3, 2.0), p01.clone()).unwrap(),
        SubDomainTreeTN::new(make_f64_chain(&k, &s, &x, 2, 3.0), p10.clone()).unwrap(),
    ])
    .unwrap()
    .with_coverage(vec![p00.clone(), p01.clone(), p10.clone()])
    .unwrap();

    let real_scalar = AnyScalar::new_real(-2.25);
    let zero_scalar = AnyScalar::new_real(0.0);
    let complex_scalar = AnyScalar::new_complex(1.5, -0.75);

    let serial_f64 = part_f64.scale(real_scalar.clone()).unwrap();
    let serial_f64_zero = part_f64.scale(zero_scalar.clone()).unwrap();

    // 1-node f64 partition scaled by Complex64 scalar promotes cleanly to Complex64.
    let one_node_f64 = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            TreeTN::from_tensors(
                vec![IdxTensor::from_dense(
                    vec![k.clone(), s.clone()],
                    vec![1.0_f64, 2.0, 3.0, 4.0],
                )
                .unwrap()],
                vec![0usize],
            )
            .unwrap(),
            p00.clone(),
        )
        .unwrap(),
        SubDomainTreeTN::new(
            TreeTN::from_tensors(
                vec![IdxTensor::from_dense(
                    vec![k.clone(), s.clone()],
                    vec![5.0_f64, 6.0, 7.0, 8.0],
                )
                .unwrap()],
                vec![0usize],
            )
            .unwrap(),
            p01.clone(),
        )
        .unwrap(),
    ])
    .unwrap();
    let serial_f64_to_c64 = one_node_f64.scale(complex_scalar.clone()).unwrap();
    // Multi-node f64 partition scaled by Complex64 rejects with DTypeMismatch (same as serial).
    assert!(matches!(
        part_f64.scale(complex_scalar.clone()),
        Err(PartitionedTreeTNError::DTypeMismatch { .. })
    ));

    // Complex64
    let part_c64 = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(make_c64_chain(&k, &s, &x, 1, 1.0), p00.clone()).unwrap(),
        SubDomainTreeTN::new(make_c64_chain(&k, &s, &x, 3, 2.0), p01.clone()).unwrap(),
    ])
    .unwrap();
    let serial_c64 = part_c64.scale(complex_scalar.clone()).unwrap();

    // f32
    let part_f32 = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(make_f32_chain(&k, &s, &x, 1, 1.0), p00.clone()).unwrap(),
        SubDomainTreeTN::new(make_f32_chain(&k, &s, &x, 2, 2.0), p01.clone()).unwrap(),
    ])
    .unwrap();
    let serial_f32 = part_f32.scale(real_scalar.clone()).unwrap();

    // Complex32
    let part_c32 = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(make_c32_chain(&k, &s, &x, 1, 1.0), p00.clone()).unwrap(),
        SubDomainTreeTN::new(make_c32_chain(&k, &s, &x, 2, 2.0), p01.clone()).unwrap(),
    ])
    .unwrap();
    let serial_c32 = part_c32.scale(complex_scalar.clone()).unwrap();
    let mut lanes1_c32 = make_lanes(1);
    let ref_c32 = part_c32
        .scale_on_lanes(complex_scalar.clone(), &mut lanes1_c32)
        .unwrap();
    for key in [&p00, &p01] {
        let a_patch = ref_c32.get(key).unwrap();
        let e_patch = serial_c32.get(key).unwrap();
        for node in 0..3usize {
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
            for (av, ev) in a_vals.iter().zip(e_vals.iter()) {
                assert!(av.re.to_bits().abs_diff(ev.re.to_bits()) <= 1);
                assert!(av.im.to_bits().abs_diff(ev.im.to_bits()) <= 1);
            }
        }
    }

    // Empty partition
    let empty: PartitionedTreeTN<usize> = PartitionedTreeTN::new();

    for lane_count in [1usize, 2, 4] {
        let mut lanes = make_lanes(lane_count);

        let res_f64 = part_f64
            .scale_on_lanes(real_scalar.clone(), &mut lanes)
            .unwrap();
        assert_partitions_bit_identical_f64(&res_f64, &serial_f64);

        let res_f64_zero = part_f64
            .scale_on_lanes(zero_scalar.clone(), &mut lanes)
            .unwrap();
        assert_partitions_bit_identical_f64(&res_f64_zero, &serial_f64_zero);

        let res_f64_c64 = one_node_f64
            .scale_on_lanes(complex_scalar.clone(), &mut lanes)
            .unwrap();
        for key in [&p00, &p01] {
            let a_vals = res_f64_c64
                .get(key)
                .unwrap()
                .data()
                .tensor(res_f64_c64.get(key).unwrap().data().node_index(&0).unwrap())
                .unwrap()
                .to_vec::<Complex64>()
                .unwrap();
            let e_vals = serial_f64_to_c64
                .get(key)
                .unwrap()
                .data()
                .tensor(
                    serial_f64_to_c64
                        .get(key)
                        .unwrap()
                        .data()
                        .node_index(&0)
                        .unwrap(),
                )
                .unwrap()
                .to_vec::<Complex64>()
                .unwrap();
            assert_eq!(a_vals.len(), e_vals.len());
            for (av, ev) in a_vals.iter().zip(e_vals.iter()) {
                assert_eq!(av.re.to_bits(), ev.re.to_bits());
                assert_eq!(av.im.to_bits(), ev.im.to_bits());
            }
        }
        assert!(matches!(
            part_f64.scale_on_lanes(complex_scalar.clone(), &mut lanes),
            Err(PartitionedTreeTNError::DTypeMismatch { .. })
        ));

        let res_c64 = part_c64
            .scale_on_lanes(complex_scalar.clone(), &mut lanes)
            .unwrap();
        assert_partitions_bit_identical_c64(&res_c64, &serial_c64);

        let res_f32 = part_f32
            .scale_on_lanes(real_scalar.clone(), &mut lanes)
            .unwrap();
        assert_partitions_bit_identical_f32(&res_f32, &serial_f32);

        let res_c32 = part_c32
            .scale_on_lanes(complex_scalar.clone(), &mut lanes)
            .unwrap();
        assert_partitions_bit_identical_c32(&res_c32, &ref_c32);

        let res_empty = empty
            .scale_on_lanes(real_scalar.clone(), &mut lanes)
            .unwrap();
        assert!(res_empty.is_empty());
        assert_eq!(res_empty.coverage(), empty.coverage());
    }
}

#[test]
fn axpby_truncated_on_lanes_parity_and_lane_invariance() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);

    let p00 = Projector::from_pairs([(k.clone(), 0), (s.clone(), 0)]).unwrap();
    let p01 = Projector::from_pairs([(k.clone(), 0), (s.clone(), 1)]).unwrap();
    let p10 = Projector::from_pairs([(k.clone(), 1), (s.clone(), 0)]).unwrap();
    let p11 = Projector::from_pairs([(k.clone(), 1), (s.clone(), 1)]).unwrap();

    let trunc_opts = TruncationOptions::default().with_max_bond_dim(2);
    let groupings = vec![
        None,
        Some(vec![]),
        Some(vec![k.clone()]),
        Some(vec![s.clone()]),
        Some(vec![k.clone(), s.clone()]),
    ];

    // 1. Complex64 uneven-cost patches + one-sided patches.
    let left_c64 = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(make_c64_chain(&k, &s, &x, 1, 1.0), p00.clone()).unwrap(),
        SubDomainTreeTN::new(make_c64_chain(&k, &s, &x, 3, 2.0), p01.clone()).unwrap(),
        SubDomainTreeTN::new(make_c64_chain(&k, &s, &x, 3, 3.0), p10.clone()).unwrap(),
    ])
    .unwrap();
    let right_c64 = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(make_c64_chain(&k, &s, &x, 1, 4.0), p00.clone()).unwrap(),
        SubDomainTreeTN::new(make_c64_chain(&k, &s, &x, 3, 5.0), p01.clone()).unwrap(),
        SubDomainTreeTN::new(make_c64_chain(&k, &s, &x, 3, 6.0), p11.clone()).unwrap(),
    ])
    .unwrap();

    let a_c64 = AnyScalar::new_complex(1.5, -0.25);
    let b_c64 = AnyScalar::new_complex(-0.75, 0.5);
    let serial_c64 = left_c64
        .axpby_truncated(a_c64.clone(), &right_c64, b_c64.clone(), &0, trunc_opts)
        .unwrap();

    let mut lanes_ref = make_lanes(1);
    let ref_c64 = left_c64
        .axpby_truncated_on_lanes(
            a_c64.clone(),
            &right_c64,
            b_c64.clone(),
            &0,
            trunc_opts,
            None,
            &mut lanes_ref,
        )
        .unwrap();
    assert_partitions_close_to_serial_c64(&ref_c64, &serial_c64, 1e-12);
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let on_session_c64 = left_c64
        .axpby_truncated_on_session(
            a_c64.clone(),
            &right_c64,
            b_c64.clone(),
            &0,
            trunc_opts,
            &mut session,
        )
        .unwrap();
    assert_partitions_bit_identical_c64(&on_session_c64, &ref_c64);

    // 2. f64 with real scalars, zero coefficients, and complex scalars.
    let left_f64 = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(make_f64_chain(&k, &s, &x, 3, 1.0), p00.clone()).unwrap(),
        SubDomainTreeTN::new(make_f64_chain(&k, &s, &x, 2, 2.0), p10.clone()).unwrap(),
    ])
    .unwrap();
    let right_f64 = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(make_f64_chain(&k, &s, &x, 3, 4.0), p00.clone()).unwrap(),
        SubDomainTreeTN::new(make_f64_chain(&k, &s, &x, 2, 5.0), p11.clone()).unwrap(),
    ])
    .unwrap();

    let a_real = AnyScalar::new_real(2.0);
    let b_real = AnyScalar::new_real(-0.5);
    let zero = AnyScalar::new_real(0.0);

    let serial_f64 = left_f64
        .axpby_truncated(a_real.clone(), &right_f64, b_real.clone(), &0, trunc_opts)
        .unwrap();
    let serial_f64_a0 = left_f64
        .axpby_truncated(zero.clone(), &right_f64, b_real.clone(), &0, trunc_opts)
        .unwrap();
    let serial_f64_b0 = left_f64
        .axpby_truncated(a_real.clone(), &right_f64, zero.clone(), &0, trunc_opts)
        .unwrap();
    // 1-node f64 partitions with complex scalars promote cleanly to Complex64.
    let one_left_f64 = PartitionedTreeTN::from_subdomains(vec![SubDomainTreeTN::new(
        TreeTN::from_tensors(
            vec![
                IdxTensor::from_dense(vec![k.clone(), s.clone()], vec![1.0_f64, 2.0, 3.0, 4.0])
                    .unwrap(),
            ],
            vec![0usize],
        )
        .unwrap(),
        p00.clone(),
    )
    .unwrap()])
    .unwrap();
    let one_right_f64 = PartitionedTreeTN::from_subdomains(vec![SubDomainTreeTN::new(
        TreeTN::from_tensors(
            vec![
                IdxTensor::from_dense(vec![k.clone(), s.clone()], vec![5.0_f64, 6.0, 7.0, 8.0])
                    .unwrap(),
            ],
            vec![0usize],
        )
        .unwrap(),
        p00.clone(),
    )
    .unwrap()])
    .unwrap();
    let serial_f64_complex_scalar = one_left_f64
        .axpby_truncated(a_c64.clone(), &one_right_f64, b_c64.clone(), &0, trunc_opts)
        .unwrap();

    let ref_f64 = left_f64
        .axpby_truncated_on_lanes(
            a_real.clone(),
            &right_f64,
            b_real.clone(),
            &0,
            trunc_opts,
            None,
            &mut lanes_ref,
        )
        .unwrap();
    assert_partitions_close_to_serial_f64(&ref_f64, &serial_f64, 1e-12);

    let ref_f64_a0 = left_f64
        .axpby_truncated_on_lanes(
            zero.clone(),
            &right_f64,
            b_real.clone(),
            &0,
            trunc_opts,
            None,
            &mut lanes_ref,
        )
        .unwrap();
    assert_partitions_close_to_serial_f64(&ref_f64_a0, &serial_f64_a0, 1e-12);

    let ref_f64_b0 = left_f64
        .axpby_truncated_on_lanes(
            a_real.clone(),
            &right_f64,
            zero.clone(),
            &0,
            trunc_opts,
            None,
            &mut lanes_ref,
        )
        .unwrap();
    assert_partitions_close_to_serial_f64(&ref_f64_b0, &serial_f64_b0, 1e-12);

    let ref_f64_complex = one_left_f64
        .axpby_truncated_on_lanes(
            a_c64.clone(),
            &one_right_f64,
            b_c64.clone(),
            &0,
            trunc_opts,
            None,
            &mut lanes_ref,
        )
        .unwrap();
    assert_partitions_close_to_serial_c64(&ref_f64_complex, &serial_f64_complex_scalar, 1e-12);

    // 3. f32 and Complex32
    let left_f32 = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(make_f32_chain(&k, &s, &x, 3, 1.0), p00.clone()).unwrap(),
        SubDomainTreeTN::new(make_f32_chain(&k, &s, &x, 2, 2.0), p01.clone()).unwrap(),
    ])
    .unwrap();
    let right_f32 = PartitionedTreeTN::from_subdomains(vec![SubDomainTreeTN::new(
        make_f32_chain(&k, &s, &x, 3, 3.0),
        p00.clone(),
    )
    .unwrap()])
    .unwrap();
    let ref_f32 = left_f32
        .axpby_truncated_on_lanes(
            a_real.clone(),
            &right_f32,
            b_real.clone(),
            &0,
            trunc_opts,
            None,
            &mut lanes_ref,
        )
        .unwrap();

    let left_c32 = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(make_c32_chain(&k, &s, &x, 3, 1.0), p00.clone()).unwrap(),
        SubDomainTreeTN::new(make_c32_chain(&k, &s, &x, 2, 2.0), p01.clone()).unwrap(),
    ])
    .unwrap();
    let right_c32 = PartitionedTreeTN::from_subdomains(vec![SubDomainTreeTN::new(
        make_c32_chain(&k, &s, &x, 3, 3.0),
        p00.clone(),
    )
    .unwrap()])
    .unwrap();
    let ref_c32 = left_c32
        .axpby_truncated_on_lanes(
            a_c64.clone(),
            &right_c32,
            b_c64.clone(),
            &0,
            trunc_opts,
            None,
            &mut lanes_ref,
        )
        .unwrap();

    for lane_count in [1usize, 2, 4] {
        let mut lanes = make_lanes(lane_count);
        for item_sites in &groupings {
            let res_c64 = left_c64
                .axpby_truncated_on_lanes(
                    a_c64.clone(),
                    &right_c64,
                    b_c64.clone(),
                    &0,
                    trunc_opts,
                    item_sites.as_deref(),
                    &mut lanes,
                )
                .unwrap();
            assert_partitions_bit_identical_c64(&res_c64, &ref_c64);

            let res_f64 = left_f64
                .axpby_truncated_on_lanes(
                    a_real.clone(),
                    &right_f64,
                    b_real.clone(),
                    &0,
                    trunc_opts,
                    item_sites.as_deref(),
                    &mut lanes,
                )
                .unwrap();
            assert_partitions_bit_identical_f64(&res_f64, &ref_f64);

            let res_f32 = left_f32
                .axpby_truncated_on_lanes(
                    a_real.clone(),
                    &right_f32,
                    b_real.clone(),
                    &0,
                    trunc_opts,
                    item_sites.as_deref(),
                    &mut lanes,
                )
                .unwrap();
            assert_partitions_bit_identical_f32(&res_f32, &ref_f32);

            let res_c32 = left_c32
                .axpby_truncated_on_lanes(
                    a_c64.clone(),
                    &right_c32,
                    b_c64.clone(),
                    &0,
                    trunc_opts,
                    item_sites.as_deref(),
                    &mut lanes,
                )
                .unwrap();
            assert_partitions_bit_identical_c32(&res_c32, &ref_c32);
        }
    }
}

#[test]
fn axpby_truncated_on_lanes_mismatched_layouts_and_coverage_clipping() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);

    let pk0 = Projector::from_pairs([(k.clone(), 0)]).unwrap();
    let p00 = Projector::from_pairs([(k.clone(), 0), (s.clone(), 0)]).unwrap();
    let p10 = Projector::from_pairs([(k.clone(), 1), (s.clone(), 0)]).unwrap();

    // Left has one coarse patch {k=0}; right has fine patches {k=0, s=0} and {k=1, s=0}.
    let left = PartitionedTreeTN::from_subdomains(vec![SubDomainTreeTN::new(
        make_c64_chain(&k, &s, &x, 3, 1.5),
        pk0.clone(),
    )
    .unwrap()])
    .unwrap()
    .with_coverage(vec![pk0])
    .unwrap();

    let right = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(make_c64_chain(&k, &s, &x, 3, 2.5), p00.clone()).unwrap(),
        SubDomainTreeTN::new(make_c64_chain(&k, &s, &x, 2, 3.5), p10.clone()).unwrap(),
    ])
    .unwrap()
    .with_coverage(vec![p00.clone(), p10])
    .unwrap();

    let a = AnyScalar::new_complex(1.25, -0.5);
    let b = AnyScalar::new_complex(-0.75, 0.25);
    let trunc_opts = TruncationOptions::default().with_max_bond_dim(2);

    let serial = left
        .axpby_truncated(a.clone(), &right, b.clone(), &0, trunc_opts)
        .unwrap();
    assert_eq!(serial.coverage(), Some(&[p00][..]));

    let mut lanes1 = make_lanes(1);
    let ref_lane = left
        .axpby_truncated_on_lanes(
            a.clone(),
            &right,
            b.clone(),
            &0,
            trunc_opts,
            Some(std::slice::from_ref(&k)),
            &mut lanes1,
        )
        .unwrap();
    assert_partitions_close_to_serial_c64(&ref_lane, &serial, 1e-12);

    for lane_count in [2usize, 4] {
        let mut lanes = make_lanes(lane_count);
        let res = left
            .axpby_truncated_on_lanes(
                a.clone(),
                &right,
                b.clone(),
                &0,
                trunc_opts,
                None,
                &mut lanes,
            )
            .unwrap();
        assert_partitions_bit_identical_c64(&res, &ref_lane);
    }
}

#[test]
fn axpby_truncated_on_lanes_validation_errors() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);
    let foreign = DynIndex::new_dyn(2);

    let p00 = Projector::from_pairs([(k.clone(), 0), (s.clone(), 0)]).unwrap();
    let part = PartitionedTreeTN::from_subdomains(vec![SubDomainTreeTN::new(
        make_c64_chain(&k, &s, &x, 2, 1.0),
        p00,
    )
    .unwrap()])
    .unwrap();
    let empty: PartitionedTreeTN<usize> = PartitionedTreeTN::new();

    let a = AnyScalar::new_real(1.0);
    let b = AnyScalar::new_real(1.0);
    let valid_opts = TruncationOptions::default().with_max_bond_dim(2);
    let invalid_opts = TruncationOptions::default().with_max_bond_dim(0);
    let mut lanes = make_lanes(2);

    // Invalid truncation options rejected first.
    let err = part
        .axpby_truncated_on_lanes(
            a.clone(),
            &part,
            b.clone(),
            &0,
            invalid_opts,
            None,
            &mut lanes,
        )
        .unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::InvalidOptions { .. }));

    // Empty operand rejected.
    let err = empty
        .axpby_truncated_on_lanes(
            a.clone(),
            &part,
            b.clone(),
            &0,
            valid_opts,
            None,
            &mut lanes,
        )
        .unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::Empty));

    let err = part
        .axpby_truncated_on_lanes(
            a.clone(),
            &empty,
            b.clone(),
            &0,
            valid_opts,
            None,
            &mut lanes,
        )
        .unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::Empty));

    // Invalid item_sites rejected.
    let err = part
        .axpby_truncated_on_lanes(
            a,
            &part,
            b,
            &0,
            valid_opts,
            Some(std::slice::from_ref(&foreign)),
            &mut lanes,
        )
        .unwrap_err();
    assert!(matches!(
        err,
        PartitionedTreeTNError::InvalidItemSites { ref index } if index == &foreign
    ));
}

#[test]
fn scale_and_axpby_truncated_on_lanes_never_enter_global_backend() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);

    let pk0 = Projector::from_pairs([(k.clone(), 0)]).unwrap();
    let p00 = Projector::from_pairs([(k.clone(), 0), (s.clone(), 0)]).unwrap();
    let p01 = Projector::from_pairs([(k.clone(), 0), (s.clone(), 1)]).unwrap();
    let p10 = Projector::from_pairs([(k.clone(), 1), (s.clone(), 0)]).unwrap();

    // Matching-layout pair
    let left = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(make_c64_chain(&k, &s, &x, 3, 1.0), p00.clone()).unwrap(),
        SubDomainTreeTN::new(make_c64_chain(&k, &s, &x, 3, 2.0), p01.clone()).unwrap(),
        SubDomainTreeTN::new(make_c64_chain(&k, &s, &x, 2, 3.0), p10.clone()).unwrap(),
    ])
    .unwrap();
    let right = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(make_c64_chain(&k, &s, &x, 3, 4.0), p00.clone()).unwrap(),
        SubDomainTreeTN::new(make_c64_chain(&k, &s, &x, 3, 5.0), p01.clone()).unwrap(),
    ])
    .unwrap();

    // Mismatched-layout pair requiring common refinement + projection on lanes
    let coarse_left = PartitionedTreeTN::from_subdomains(vec![SubDomainTreeTN::new(
        make_c64_chain(&k, &s, &x, 3, 1.5),
        pk0.clone(),
    )
    .unwrap()])
    .unwrap()
    .with_coverage(vec![pk0])
    .unwrap();
    let fine_right = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(make_c64_chain(&k, &s, &x, 3, 2.5), p00.clone()).unwrap(),
        SubDomainTreeTN::new(make_c64_chain(&k, &s, &x, 2, 3.5), p10.clone()).unwrap(),
    ])
    .unwrap()
    .with_coverage(vec![p00, p10])
    .unwrap();

    let (held_tx, held_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let holder = std::thread::spawn(move || {
        with_default_backend(|_global| {
            held_tx.send(()).unwrap();
            let _ = release_rx.recv();
        });
    });
    held_rx.recv().unwrap();

    let (done_tx, done_rx) = mpsc::channel();
    let k_worker = k.clone();
    let worker = std::thread::spawn(move || {
        let mut lanes = make_lanes(2);
        let trunc_opts = TruncationOptions::default().with_max_bond_dim(2);

        let scaled = left
            .scale_on_lanes(AnyScalar::new_complex(1.5, -0.5), &mut lanes)
            .unwrap();
        let axpby_match = left
            .axpby_truncated_on_lanes(
                AnyScalar::new_real(2.0),
                &right,
                AnyScalar::new_real(-1.0),
                &0,
                trunc_opts,
                Some(std::slice::from_ref(&k_worker)),
                &mut lanes,
            )
            .unwrap();
        let axpby_refine = coarse_left
            .axpby_truncated_on_lanes(
                AnyScalar::new_complex(1.0, 0.5),
                &fine_right,
                AnyScalar::new_complex(-0.5, 0.25),
                &0,
                trunc_opts,
                None,
                &mut lanes,
            )
            .unwrap();
        done_tx
            .send((scaled.len(), axpby_match.len(), axpby_refine.len()))
            .unwrap();
    });

    let result = done_rx.recv_timeout(Duration::from_secs(5));
    let _ = release_tx.send(());
    holder.join().unwrap();
    let (scaled_len, match_len, refine_len) =
        result.expect("scale_on_lanes or axpby_truncated_on_lanes blocked on global backend");
    worker.join().unwrap();

    assert_eq!(scaled_len, 3);
    assert_eq!(match_len, 3);
    assert_eq!(refine_len, 1);
}

#[test]
fn scale_and_axpby_truncated_on_lanes_canonical_first_error_order() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);

    let p00 = Projector::from_pairs([(k.clone(), 0), (s.clone(), 0)]).unwrap();
    let p10 = Projector::from_pairs([(k.clone(), 1), (s.clone(), 0)]).unwrap();

    // AD-tracked 3-node f64 chain: SubDomainTreeTN::new accepts it, but
    // scale_on_session rejects AD-tracked tensors with TreeTN error.
    let make_ad_chain = |seed: f64| {
        let mut chain = make_f64_chain(&k, &s, &x, 2, seed);
        let n0 = chain.node_index(&0).unwrap();
        let t0 = chain.tensor(n0).unwrap().clone().enable_grad().unwrap();
        chain.replace_tensor(n0, t0).unwrap();
        chain
    };

    // Case 1: p00 -> TreeTN (AD-tracked), p10 -> DTypeMismatch (3-node f64 * complex).
    let ad_first = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(make_ad_chain(1.0), p00.clone()).unwrap(),
        SubDomainTreeTN::new(make_f64_chain(&k, &s, &x, 2, 2.0), p10.clone()).unwrap(),
    ])
    .unwrap();

    // Case 2: swapped — p00 -> DTypeMismatch, p10 -> TreeTN (AD-tracked).
    let dtype_first = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(make_f64_chain(&k, &s, &x, 2, 1.0), p00.clone()).unwrap(),
        SubDomainTreeTN::new(make_ad_chain(2.0), p10.clone()).unwrap(),
    ])
    .unwrap();

    // Plain partner for axpby_truncated_on_lanes.
    let partner = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(make_f64_chain(&k, &s, &x, 2, 3.0), p00).unwrap(),
        SubDomainTreeTN::new(make_f64_chain(&k, &s, &x, 2, 4.0), p10).unwrap(),
    ])
    .unwrap();

    let complex_scalar = AnyScalar::new_complex(1.5, -0.5);
    let real_scalar = AnyScalar::new_real(1.0);
    let trunc_opts = TruncationOptions::default().with_max_bond_dim(2);

    for lane_count in [1usize, 2, 4] {
        let mut lanes = make_lanes(lane_count);

        let err_scale_ad = ad_first
            .scale_on_lanes(complex_scalar.clone(), &mut lanes)
            .unwrap_err();
        assert!(
            matches!(err_scale_ad, PartitionedTreeTNError::TreeTN { .. }),
            "expected TreeTN from p00 on {lane_count} lanes, got {err_scale_ad:?}"
        );

        let err_scale_dtype = dtype_first
            .scale_on_lanes(complex_scalar.clone(), &mut lanes)
            .unwrap_err();
        assert!(
            matches!(
                err_scale_dtype,
                PartitionedTreeTNError::DTypeMismatch { .. }
            ),
            "expected DTypeMismatch from p00 on {lane_count} lanes, got {err_scale_dtype:?}"
        );

        let err_axpby_ad = ad_first
            .axpby_truncated_on_lanes(
                complex_scalar.clone(),
                &partner,
                real_scalar.clone(),
                &0,
                trunc_opts,
                None,
                &mut lanes,
            )
            .unwrap_err();
        assert!(
            matches!(err_axpby_ad, PartitionedTreeTNError::TreeTN { .. }),
            "expected TreeTN from p00 on {lane_count} lanes, got {err_axpby_ad:?}"
        );

        let err_axpby_dtype = dtype_first
            .axpby_truncated_on_lanes(
                complex_scalar.clone(),
                &partner,
                real_scalar.clone(),
                &0,
                trunc_opts,
                None,
                &mut lanes,
            )
            .unwrap_err();
        assert!(
            matches!(
                err_axpby_dtype,
                PartitionedTreeTNError::DTypeMismatch { .. }
            ),
            "expected DTypeMismatch from p00 on {lane_count} lanes, got {err_axpby_dtype:?}"
        );
    }
}

#[test]
fn axpby_truncated_on_lanes_rejects_center_dtype_topology_and_unprojected_item_sites() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);
    let p00 = Projector::from_pairs([(k.clone(), 0), (s.clone(), 0)]).unwrap();
    let make = |tree| {
        PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(tree, p00.clone()).unwrap()).unwrap()
    };
    let real = make(make_f64_chain(&k, &s, &x, 2, 1.0));
    let cplx = make(make_c64_chain(&k, &s, &x, 2, 1.0));
    let a = AnyScalar::new_real(1.0);
    let opts = TruncationOptions::default().with_max_bond_dim(2);
    let mut lanes = make_lanes(2);

    // Center that is not a node of the shared topology.
    let err = real
        .axpby_truncated_on_lanes(a.clone(), &real, a.clone(), &99, opts, None, &mut lanes)
        .unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::InvalidCenter));

    // Operand dtypes differ (f64 vs Complex64).
    let err = real
        .axpby_truncated_on_lanes(a.clone(), &cplx, a.clone(), &0, opts, None, &mut lanes)
        .unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::DTypeMismatch { .. }));

    // Different tree structure (single node instead of a 3-node chain).
    let single = make(
        TreeTN::from_tensors(
            vec![
                IdxTensor::from_dense(vec![k.clone(), s.clone(), x.clone()], vec![1.0_f64; 8])
                    .unwrap(),
            ],
            vec![0usize],
        )
        .unwrap(),
    );
    assert!(real
        .axpby_truncated_on_lanes(a.clone(), &single, a.clone(), &0, opts, None, &mut lanes)
        .is_err());

    // Item site that is projected in one patch but not in the other.
    let only_k = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(
            make_f64_chain(&k, &s, &x, 2, 2.0),
            Projector::from_pairs([(k.clone(), 1)]).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    let err = real
        .axpby_truncated_on_lanes(
            a.clone(),
            &only_k,
            a,
            &0,
            opts,
            Some(std::slice::from_ref(&s)),
            &mut lanes,
        )
        .unwrap_err();
    assert!(matches!(
        err,
        PartitionedTreeTNError::InvalidItemSites { .. }
    ));
}

#[test]
fn axpby_truncated_on_lanes_rejects_derived_regions_on_either_operand() {
    let site = DynIndex::new_dyn(4);
    let p0 = Projector::from_pairs([(site.clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(site.clone(), 1)]).unwrap();
    let tree = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(vec![site.clone()], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap()],
        vec![0usize],
    )
    .unwrap();
    let plain =
        PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(tree, p0.clone()).unwrap()).unwrap();
    let derived = plain
        .clone()
        .with_derived_regions(vec![DerivedRegion {
            target: p1,
            sources: vec![p0],
            tag: DerivedTag(1),
            tag_name: "derived".to_string(),
            kind: DerivationKind::Exact,
        }])
        .unwrap();
    let a = AnyScalar::new_real(1.0);
    let opts = TruncationOptions::default();
    let mut lanes = make_lanes(2);
    for (lhs, rhs) in [(&derived, &plain), (&plain, &derived)] {
        let err = lhs
            .axpby_truncated_on_lanes(a.clone(), rhs, a.clone(), &0, opts, None, &mut lanes)
            .unwrap_err();
        assert!(matches!(err, PartitionedTreeTNError::DerivedRegion { .. }));
    }
}

#[test]
fn axpby_truncated_on_lanes_reports_scale_errors_for_complex_scalar_on_real_chain() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);
    let p00 = Projector::from_pairs([(k.clone(), 0), (s.clone(), 0)]).unwrap();
    let p10 = Projector::from_pairs([(k.clone(), 1), (s.clone(), 0)]).unwrap();
    let part = |proj: &Projector, seed: f64| {
        PartitionedTreeTN::from_subdomain(
            SubDomainTreeTN::new(make_f64_chain(&k, &s, &x, 2, seed), proj.clone()).unwrap(),
        )
        .unwrap()
    };
    let (left, right) = (part(&p00, 1.0), part(&p00, 2.0));
    let right_disjoint = part(&p10, 3.0);

    let real = AnyScalar::new_real(1.0);
    let cplx = AnyScalar::new_complex(0.5, 0.5);
    let opts = TruncationOptions::default().with_max_bond_dim(2);
    let mut lanes = make_lanes(2);
    let mut run = |l: &PartitionedTreeTN<usize>,
                   a: &AnyScalar,
                   r: &PartitionedTreeTN<usize>,
                   b: &AnyScalar| {
        l.axpby_truncated_on_lanes(a.clone(), r, b.clone(), &0, opts, None, &mut lanes)
    };

    // Both patches present: complex `a`, then complex `b`.
    for (a, b) in [(&cplx, &real), (&real, &cplx)] {
        let err = run(&left, a, &right, b).unwrap_err();
        assert!(matches!(err, PartitionedTreeTNError::DTypeMismatch { .. }));
    }
    // Left-only and right-only patches (disjoint supports).
    let err = run(&left, &cplx, &right_disjoint, &real).unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::DTypeMismatch { .. }));
    let err = run(&left, &real, &right_disjoint, &cplx).unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::DTypeMismatch { .. }));
}

#[test]
fn axpby_truncated_on_lanes_keeps_unclipped_patches_when_coverage_already_matches() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);
    let p00 = Projector::from_pairs([(k.clone(), 0), (s.clone(), 0)]).unwrap();
    let part = |seed: f64| {
        PartitionedTreeTN::from_subdomain(
            SubDomainTreeTN::new(make_f64_chain(&k, &s, &x, 2, seed), p00.clone()).unwrap(),
        )
        .unwrap()
        .with_coverage(vec![p00.clone()])
        .unwrap()
    };
    let (left, right) = (part(1.0), part(2.0));
    let a = AnyScalar::new_real(1.5);
    let b = AnyScalar::new_real(-0.5);
    let opts = TruncationOptions::default().with_max_bond_dim(2);
    let mut lanes = make_lanes(2);
    let res = left
        .axpby_truncated_on_lanes(a, &right, b, &0, opts, None, &mut lanes)
        .unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res.coverage(), Some(&[p00][..]));
}
