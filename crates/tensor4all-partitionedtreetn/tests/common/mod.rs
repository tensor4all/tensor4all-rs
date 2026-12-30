//! Shared fixtures and bitwise assertions for the `*_on_lanes` integration tests.
//!
//! Ordered and unordered projector checks are deliberately separate: the
//! ordered check compares the canonical projector sequence, while the unordered
//! check compares the projector set. Call sites choose the property they mean.
#![allow(dead_code)]

use std::collections::HashSet;

use hataori_tenferro::TenferroLanes;
use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tensor4all_core::{DynIndex, IdxTensor, IndexLike, TensorElement};
use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
use tensor4all_treetn::TreeTN;

pub(crate) fn make_lanes(count: usize) -> TenferroLanes {
    let engines = (0..count).map(|_| CpuEngine::serial()).collect();
    TenferroLanes::new(engines).expect("one serial CpuEngine per lane")
}

pub(crate) fn make_f64_chain(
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

pub(crate) fn make_c64_chain(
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

pub(crate) fn make_f32_chain(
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

pub(crate) fn make_c32_chain(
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

pub(crate) fn make_chain_patch_f64(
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

pub(crate) fn make_chain_patch_c64(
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

trait BitwiseScalar: TensorElement + Copy {
    fn assert_bits_eq(actual: &[Self], expected: &[Self], ctx: &str);
}

impl BitwiseScalar for f64 {
    fn assert_bits_eq(actual: &[Self], expected: &[Self], ctx: &str) {
        assert_eq!(actual.len(), expected.len(), "len mismatch: {ctx}");
        for (i, (av, ev)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(av.to_bits(), ev.to_bits(), "bit mismatch at {i}: {ctx}");
        }
    }
}

impl BitwiseScalar for f32 {
    fn assert_bits_eq(actual: &[Self], expected: &[Self], ctx: &str) {
        assert_eq!(actual.len(), expected.len(), "len mismatch: {ctx}");
        for (i, (av, ev)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(av.to_bits(), ev.to_bits(), "bit mismatch at {i}: {ctx}");
        }
    }
}

impl BitwiseScalar for Complex64 {
    fn assert_bits_eq(actual: &[Self], expected: &[Self], ctx: &str) {
        assert_eq!(actual.len(), expected.len(), "len mismatch: {ctx}");
        for (i, (av, ev)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                av.re.to_bits(),
                ev.re.to_bits(),
                "real bit mismatch at {i}: {ctx}"
            );
            assert_eq!(
                av.im.to_bits(),
                ev.im.to_bits(),
                "imag bit mismatch at {i}: {ctx}"
            );
        }
    }
}

impl BitwiseScalar for Complex32 {
    fn assert_bits_eq(actual: &[Self], expected: &[Self], ctx: &str) {
        assert_eq!(actual.len(), expected.len(), "len mismatch: {ctx}");
        for (i, (av, ev)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                av.re.to_bits(),
                ev.re.to_bits(),
                "real bit mismatch at {i}: {ctx}"
            );
            assert_eq!(
                av.im.to_bits(),
                ev.im.to_bits(),
                "imag bit mismatch at {i}: {ctx}"
            );
        }
    }
}

/// Compare projector keys as an ordered sequence.
pub(crate) fn assert_projector_keys_ordered(actual: &[Projector], expected: &[Projector]) {
    assert_eq!(actual, expected, "projector key order mismatch");
}

/// Compare projector keys as a set, ignoring order.
pub(crate) fn assert_projector_keys_unordered(actual: &[Projector], expected: &[Projector]) {
    let actual_keys: HashSet<&Projector> = actual.iter().collect();
    let expected_keys: HashSet<&Projector> = expected.iter().collect();
    assert_eq!(actual_keys, expected_keys, "projector key set mismatch");
}

fn assert_partitions_bit_identical_ordered<T: BitwiseScalar>(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
) {
    assert_eq!(actual.coverage(), expected.coverage(), "coverage mismatch");
    assert_eq!(actual.len(), expected.len(), "patch count mismatch");
    let expected_keys: Vec<Projector> = expected.projectors().cloned().collect();
    let actual_keys: Vec<Projector> = actual.projectors().cloned().collect();
    assert_projector_keys_ordered(&actual_keys, &expected_keys);

    for key in &expected_keys {
        let a_patch = actual.get(key).expect("missing actual patch");
        let e_patch = expected.get(key).expect("missing expected patch");
        assert_eq!(
            a_patch.data().link_dims(),
            e_patch.data().link_dims(),
            "link_dims mismatch for {key:?}"
        );
        let mut nodes = e_patch.data().node_names();
        nodes.sort();
        for node in nodes {
            let a_idx = a_patch.data().node_index(&node).unwrap();
            let e_idx = e_patch.data().node_index(&node).unwrap();
            let a_vals = a_patch.data().tensor(a_idx).unwrap().to_vec::<T>().unwrap();
            let e_vals = e_patch.data().tensor(e_idx).unwrap().to_vec::<T>().unwrap();
            T::assert_bits_eq(&a_vals, &e_vals, &format!("patch {key:?} node {node}"));
        }
    }
}

fn assert_partitions_bit_identical_unordered<T: BitwiseScalar>(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
) {
    assert_eq!(actual.coverage(), expected.coverage(), "coverage mismatch");
    assert_eq!(actual.len(), expected.len(), "patch count mismatch");
    let expected_keys: Vec<Projector> = expected.projectors().cloned().collect();
    let actual_keys: Vec<Projector> = actual.projectors().cloned().collect();
    assert_projector_keys_unordered(&actual_keys, &expected_keys);

    for key in &expected_keys {
        let a_patch = actual.get(key).unwrap();
        let e_patch = expected.get(key).unwrap();
        assert_eq!(a_patch.data().link_dims(), e_patch.data().link_dims());
        for node in 0..3usize {
            let a_idx = a_patch.data().node_index(&node).unwrap();
            let e_idx = e_patch.data().node_index(&node).unwrap();
            let a_vals = a_patch.data().tensor(a_idx).unwrap().to_vec::<T>().unwrap();
            let e_vals = e_patch.data().tensor(e_idx).unwrap().to_vec::<T>().unwrap();
            T::assert_bits_eq(&a_vals, &e_vals, &format!("patch {key:?} node {node}"));
        }
    }
}

pub(crate) fn assert_partitions_bit_identical_ordered_f64(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
) {
    assert_partitions_bit_identical_ordered::<f64>(actual, expected);
}

pub(crate) fn assert_partitions_bit_identical_ordered_c64(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
) {
    assert_partitions_bit_identical_ordered::<Complex64>(actual, expected);
}

pub(crate) fn assert_partitions_bit_identical_ordered_f32(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
) {
    assert_partitions_bit_identical_ordered::<f32>(actual, expected);
}

pub(crate) fn assert_partitions_bit_identical_ordered_c32(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
) {
    assert_partitions_bit_identical_ordered::<Complex32>(actual, expected);
}

pub(crate) fn assert_partitions_bit_identical_unordered_f64(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
) {
    assert_partitions_bit_identical_unordered::<f64>(actual, expected);
}

pub(crate) fn assert_partitions_bit_identical_unordered_c64(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
) {
    assert_partitions_bit_identical_unordered::<Complex64>(actual, expected);
}

pub(crate) fn assert_partitions_bit_identical_unordered_f32(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
) {
    assert_partitions_bit_identical_unordered::<f32>(actual, expected);
}

pub(crate) fn assert_partitions_bit_identical_unordered_c32(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
) {
    assert_partitions_bit_identical_unordered::<Complex32>(actual, expected);
}

#[test]
fn ordered_projector_check_detects_reordering() {
    let site = DynIndex::new_dyn(2);
    let p0 = Projector::from_pairs([(site.clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(site, 1)]).unwrap();
    let expected = [p0.clone(), p1.clone()];
    let reordered = [p1, p0];

    // The unordered check ignores the order.
    assert_projector_keys_unordered(&reordered, &expected);

    // The ordered check rejects it.
    let caught = std::panic::catch_unwind(|| {
        assert_projector_keys_ordered(&reordered, &expected);
    });
    assert!(
        caught.is_err(),
        "ordered projector check must reject reordered keys"
    );
}
