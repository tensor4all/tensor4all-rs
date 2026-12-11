use hataori_tenferro::TenferroLanes;
use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tensor4all_core::{AnyScalar, DynIndex, IdxTensor, TensorIndex};
use tensor4all_partitionedtreetn::{
    truncate_adaptive, truncate_adaptive_on_lanes, BudgetAllocation, PartitionedTreeTN,
    PartitionedTreeTNError, Projector, SubDomainTreeTN,
};
use tensor4all_treetn::{contraction::ContractionOptions, TreeTN, TruncationOptions};

fn assert_c64_slice_close(actual: &[Complex64], expected: &[Complex64], tol: f64) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "length mismatch: actual {}, expected {}",
        actual.len(),
        expected.len()
    );
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (a - e).norm();
        assert!(
            diff <= tol,
            "entry {idx} mismatch: actual {a:?}, expected {e:?}, |diff| = {diff:e} > {tol:e}"
        );
    }
}

fn assert_f64_slice_close(actual: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "length mismatch: actual {}, expected {}",
        actual.len(),
        expected.len()
    );
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (a - e).abs();
        assert!(
            diff <= tol,
            "entry {idx} mismatch: actual {a}, expected {e}, |diff| = {diff:e} > {tol:e}"
        );
    }
}

/// Build a 3-node chain `0 - 1 - 2` with site indices:
/// - node 0: `s0` (dim 2)
/// - node 1: `s1a` (dim 2), `s1b` (dim 3)
/// - node 2: `s2` (dim 2)
///
/// Nodes are inserted in non-sorted order `[2, 0, 1]` to verify that `to_dense`
/// uses sorted node-name order `[s0, s1a, s1b, s2]` rather than insertion order.
fn build_complex_three_node_chain(
    s0: &DynIndex,
    s1a: &DynIndex,
    s1b: &DynIndex,
    s2: &DynIndex,
    scale: Complex64,
    phase: Complex64,
) -> TreeTN<IdxTensor, usize> {
    let b01 = DynIndex::new_dyn(2);
    let b12 = DynIndex::new_dyn(2);

    // Node 0: [s0(2), b01(2)]
    let t0_data: Vec<Complex64> = (0..4)
        .map(|k| scale * Complex64::new((k + 1) as f64, 0.25 * (k as f64)))
        .collect();
    let t0 = IdxTensor::from_dense(vec![s0.clone(), b01.clone()], t0_data).unwrap();

    // Node 1: [b01(2), s1a(2), s1b(3), b12(2)]
    let t1_data: Vec<Complex64> = (0..24)
        .map(|k| phase * Complex64::new(0.5 + 0.1 * (k as f64), -0.2 * ((k % 5) as f64)))
        .collect();
    let t1 = IdxTensor::from_dense(
        vec![b01.clone(), s1a.clone(), s1b.clone(), b12.clone()],
        t1_data,
    )
    .unwrap();

    // Node 2: [b12(2), s2(2)]
    let t2_data: Vec<Complex64> = (0..4)
        .map(|k| Complex64::new(1.0 + 0.3 * (k as f64), 0.4 * ((k + 1) as f64)))
        .collect();
    let t2 = IdxTensor::from_dense(vec![b12.clone(), s2.clone()], t2_data).unwrap();

    // Insert in non-sorted node-name order [2, 0, 1].
    TreeTN::from_tensors(vec![t2, t0, t1], vec![2usize, 0usize, 1usize]).unwrap()
}

#[test]
fn dense_partition_scatter_preserves_axis_order() {
    let s0 = DynIndex::new_dyn(2);
    let s1a = DynIndex::new_dyn(2);
    let s1b = DynIndex::new_dyn(3);
    let s2 = DynIndex::new_dyn(2);

    let expected_axes = vec![s0.clone(), s1a.clone(), s1b.clone(), s2.clone()];

    // Patch A fixes non-leading index `s1b = 0` (free: s0, s1a, s2).
    let tree_a = build_complex_three_node_chain(
        &s0,
        &s1a,
        &s1b,
        &s2,
        Complex64::new(1.0, 0.5),
        Complex64::new(0.8, -0.3),
    );
    let proj_a = Projector::from_pairs([(s1b.clone(), 0)]).unwrap();
    let patch_a = SubDomainTreeTN::new(tree_a.clone(), proj_a).unwrap();

    // Patch B fixes two non-leading indices `s1b = 2` and `s2 = 1` (free: s0, s1a).
    let tree_b = build_complex_three_node_chain(
        &s0,
        &s1a,
        &s1b,
        &s2,
        Complex64::new(-0.7, 1.2),
        Complex64::new(0.4, 0.9),
    );
    let proj_b = Projector::from_pairs([(s1b.clone(), 2), (s2.clone(), 1)]).unwrap();
    let patch_b = SubDomainTreeTN::new(tree_b.clone(), proj_b).unwrap();

    // Leave `s1b = 1` and `(s1b = 2, s2 = 0)` uncovered: they must be implicit zeros.
    let partition =
        PartitionedTreeTN::from_subdomains(vec![patch_b.clone(), patch_a.clone()]).unwrap();

    // Build expected column-major entries independently from the raw trees.
    let raw_a = tree_a.to_dense().unwrap();
    let raw_b = tree_b.to_dense().unwrap();
    assert_eq!(raw_a.external_indices(), expected_axes);
    assert_eq!(raw_b.external_indices(), expected_axes);
    let raw_a_vec = raw_a.to_vec::<Complex64>().unwrap();
    let raw_b_vec = raw_b.to_vec::<Complex64>().unwrap();

    let total_len = 2 * 2 * 3 * 2;
    let mut expected_column_major_entries = vec![Complex64::new(0.0, 0.0); total_len];
    let mut expected_patch_entries = Vec::with_capacity(2 * 2 * 2);

    // Column-major linear index for [s0(2), s1a(2), s1b(3), s2(2)]:
    // idx = i0 + 2 * (i1a + 2 * (i1b + 3 * i2))
    for i2 in 0..2 {
        for i1b in 0..3 {
            for i1a in 0..2 {
                for i0 in 0..2 {
                    let linear = i0 + 2 * (i1a + 2 * (i1b + 3 * i2));
                    if i1b == 0 {
                        expected_column_major_entries[linear] = raw_a_vec[linear];
                        expected_patch_entries.push(raw_a_vec[linear]);
                    } else if i1b == 2 && i2 == 1 {
                        expected_column_major_entries[linear] = raw_b_vec[linear];
                    }
                }
            }
        }
    }

    let dense = partition.to_dense::<Complex64>().unwrap();
    let axes = dense.external_indices();
    let entries = dense.to_vec::<Complex64>().unwrap();

    let one_patch = patch_a.to_dense::<Complex64>().unwrap();
    let one_patch_dense = one_patch.to_vec::<Complex64>().unwrap();

    assert_eq!(axes, expected_axes);
    assert_c64_slice_close(&entries, &expected_column_major_entries, 1e-12);
    assert_eq!(
        one_patch.external_indices(),
        vec![s0.clone(), s1a.clone(), s2.clone()]
    );
    assert_c64_slice_close(&one_patch_dense, &expected_patch_entries, 1e-12);

    // Also verify agreement with `to_treetn()?.to_dense()` and sliced `data().to_dense()`.
    let via_treetn = partition.to_treetn().unwrap().to_dense().unwrap();
    assert_eq!(via_treetn.external_indices(), expected_axes);
    assert_c64_slice_close(&entries, &via_treetn.to_vec::<Complex64>().unwrap(), 1e-12);

    let sliced_a = patch_a
        .data()
        .to_dense()
        .unwrap()
        .select_indices(std::slice::from_ref(&s1b), &[0])
        .unwrap();
    assert_eq!(sliced_a.external_indices(), one_patch.external_indices());
    assert_c64_slice_close(
        &one_patch_dense,
        &sliced_a.to_vec::<Complex64>().unwrap(),
        1e-12,
    );
}

#[test]
fn partition_to_dense_avoids_summed_bond_blowup() {
    // 16 disjoint patches over 4 binary projected indices, each with bond dim 4
    // between two free-site nodes. `to_treetn()` would sum bonds to 16 * 4 = 64,
    // while `to_dense()` contracts each patch at bond dim 4 into its 2x2 subdomain.
    let p0 = DynIndex::new_dyn(2);
    let p1 = DynIndex::new_dyn(2);
    let p2 = DynIndex::new_dyn(2);
    let p3 = DynIndex::new_dyn(2);
    let f0 = DynIndex::new_dyn(2);
    let f1 = DynIndex::new_dyn(2);

    let chi = 4usize;
    let mut patches = Vec::with_capacity(16);
    let mut expected = vec![0.0_f64; 1 << 6];

    for patch_idx in 0..16usize {
        let v0 = patch_idx & 1;
        let v1 = (patch_idx >> 1) & 1;
        let v2 = (patch_idx >> 2) & 1;
        let v3 = (patch_idx >> 3) & 1;

        let b0 = DynIndex::new_dyn(chi);
        let b1 = DynIndex::new_dyn(chi);

        // Node 0: [p0, p1, b0]
        let t0 = IdxTensor::from_dense(
            vec![p0.clone(), p1.clone(), b0.clone()],
            (0..4 * chi)
                .map(|k| ((patch_idx + k + 1) as f64) * 0.05)
                .collect(),
        )
        .unwrap();
        // Node 1: [b0, p2, p3, f0, b1]
        let t1 = IdxTensor::from_dense(
            vec![b0.clone(), p2.clone(), p3.clone(), f0.clone(), b1.clone()],
            (0..chi * 8 * chi)
                .map(|k| (((patch_idx * 7 + k) % 13) as f64 - 6.0) * 0.1)
                .collect(),
        )
        .unwrap();
        // Node 2: [b1, f1]
        let t2 = IdxTensor::from_dense(
            vec![b1.clone(), f1.clone()],
            (0..chi * 2)
                .map(|k| 1.0 + 0.1 * ((patch_idx + k) as f64))
                .collect(),
        )
        .unwrap();

        let tree = TreeTN::from_tensors(vec![t0, t1, t2], vec![0usize, 1usize, 2usize]).unwrap();
        let proj = Projector::from_pairs([
            (p0.clone(), v0),
            (p1.clone(), v1),
            (p2.clone(), v2),
            (p3.clone(), v3),
        ])
        .unwrap();
        let patch = SubDomainTreeTN::new(tree, proj).unwrap();

        // Compute the expected 2x2 block independently from the local node tensors
        // (without calling `SubDomainTreeTN::to_dense`).
        let mut t0_slice = vec![0.0_f64; chi];
        for (b0_i, slot) in t0_slice.iter_mut().enumerate() {
            let idx0 = v0 + 2 * (v1 + 2 * b0_i);
            *slot = ((patch_idx + idx0 + 1) as f64) * 0.05;
        }
        let mut t1_slice = vec![0.0_f64; 2 * chi];
        for b1_i in 0..chi {
            for i_f0 in 0..2 {
                let mut sum = 0.0;
                for (b0_i, &t0_val) in t0_slice.iter().enumerate() {
                    let idx1 = b0_i + chi * (v2 + 2 * (v3 + 2 * (i_f0 + 2 * b1_i)));
                    let val1 = (((patch_idx * 7 + idx1) % 13) as f64 - 6.0) * 0.1;
                    sum += t0_val * val1;
                }
                t1_slice[i_f0 + 2 * b1_i] = sum;
            }
        }
        let mut expected_block = Vec::with_capacity(4);
        for i_f1 in 0..2 {
            for i_f0 in 0..2 {
                let mut val = 0.0;
                for b1_i in 0..chi {
                    let idx2 = b1_i + chi * i_f1;
                    let val2 = 1.0 + 0.1 * ((patch_idx + idx2) as f64);
                    val += t1_slice[i_f0 + 2 * b1_i] * val2;
                }
                expected_block.push(val);
                let linear = v0 + 2 * (v1 + 2 * (v2 + 2 * (v3 + 2 * (i_f0 + 2 * i_f1))));
                expected[linear] = val;
            }
        }
        let block = patch.to_dense::<f64>().unwrap().to_vec::<f64>().unwrap();
        assert_eq!(block.len(), 4);
        assert_f64_slice_close(&block, &expected_block, 1e-11);
        patches.push(patch);
    }

    let partition = PartitionedTreeTN::from_subdomains(patches).unwrap();
    // Baseline check: `to_treetn()` (exact direct sum) forms bond width `16 * chi`,
    // which `to_dense()` avoids by contracting each patch independently into its subdomain.
    let summed = partition.to_treetn().unwrap();
    let summed_max_bond = summed.link_dims().into_iter().max().unwrap_or(1);
    assert_eq!(summed_max_bond, 16 * chi);

    let dense = partition.to_dense::<f64>().unwrap();
    assert_eq!(dense.external_indices(), vec![p0, p1, p2, p3, f0, f1]);
    assert_f64_slice_close(&dense.to_vec::<f64>().unwrap(), &expected, 1e-11);
}

#[test]
fn dense_partition_scatter_handles_differing_patch_leg_orders() {
    // Two patches on the same site-index network whose node-1 tensor stores its
    // two free site legs in opposite orders: `[s1a, s1b]` vs `[s1b, s1a]`.
    let s0 = DynIndex::new_dyn(2);
    let s1a = DynIndex::new_dyn(2);
    let s1b = DynIndex::new_dyn(3);

    let b_a = DynIndex::new_dyn(1);
    let t0_a = IdxTensor::from_dense(vec![s0.clone(), b_a.clone()], vec![1.0_f64, 0.0]).unwrap();
    let t1_a = IdxTensor::from_dense(
        vec![b_a, s1a.clone(), s1b.clone()],
        vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0],
    )
    .unwrap();
    let tree_a = TreeTN::from_tensors(vec![t0_a, t1_a], vec![0usize, 1usize]).unwrap();
    let patch_a =
        SubDomainTreeTN::new(tree_a, Projector::from_pairs([(s0.clone(), 0)]).unwrap()).unwrap();

    let b_b = DynIndex::new_dyn(1);
    let t0_b = IdxTensor::from_dense(vec![s0.clone(), b_b.clone()], vec![0.0_f64, 1.0]).unwrap();
    // Swapped leg order on node 1: `[s1b, s1a]` instead of `[s1a, s1b]`.
    let t1_b = IdxTensor::from_dense(
        vec![b_b, s1b.clone(), s1a.clone()],
        vec![10.0_f64, 20.0, 30.0, 40.0, 50.0, 60.0],
    )
    .unwrap();
    let tree_b = TreeTN::from_tensors(vec![t0_b, t1_b], vec![0usize, 1usize]).unwrap();
    let patch_b =
        SubDomainTreeTN::new(tree_b, Projector::from_pairs([(s0.clone(), 1)]).unwrap()).unwrap();

    let partition = PartitionedTreeTN::from_subdomains(vec![patch_a, patch_b]).unwrap();
    let dense = partition.to_dense::<f64>().unwrap();
    let via_treetn = partition.to_treetn().unwrap().to_dense().unwrap();

    assert_eq!(dense.external_indices(), via_treetn.external_indices());
    assert_f64_slice_close(
        &dense.to_vec::<f64>().unwrap(),
        &via_treetn.to_vec::<f64>().unwrap(),
        1e-12,
    );
}

/// Simple deterministic PRNG (xorshift64*) for reproducible random partition tests.
struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn next_f64(&mut self) -> f64 {
        let bits = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        2.0 * bits - 1.0
    }
}

fn build_random_f64_three_node_chain(
    rng: &mut XorShift64,
    s0: &DynIndex,
    s1a: &DynIndex,
    s1b: &DynIndex,
    s2: &DynIndex,
    chi: usize,
) -> TreeTN<IdxTensor, usize> {
    let b01 = DynIndex::new_dyn(chi);
    let b12 = DynIndex::new_dyn(chi);

    let t0_data: Vec<f64> = (0..s0.dim * chi).map(|_| rng.next_f64()).collect();
    let t0 = IdxTensor::from_dense(vec![s0.clone(), b01.clone()], t0_data).unwrap();

    let t1_data: Vec<f64> = (0..chi * s1a.dim * s1b.dim * chi)
        .map(|_| rng.next_f64())
        .collect();
    let t1 = IdxTensor::from_dense(
        vec![b01.clone(), s1a.clone(), s1b.clone(), b12.clone()],
        t1_data,
    )
    .unwrap();

    let t2_data: Vec<f64> = (0..chi * s2.dim).map(|_| rng.next_f64()).collect();
    let t2 = IdxTensor::from_dense(vec![b12.clone(), s2.clone()], t2_data).unwrap();

    // Insert nodes in non-sorted order [2, 0, 1] to verify fixed sorted-node-name order.
    TreeTN::from_tensors(vec![t2, t0, t1], vec![2usize, 0usize, 1usize]).unwrap()
}

fn assert_patch_matches_sliced_data_f64(
    patch: &SubDomainTreeTN<usize>,
    proj_pairs: &[(DynIndex, usize)],
    tol: f64,
) {
    let actual = patch.to_dense::<f64>().unwrap();
    let full = patch.data().to_dense().unwrap();
    let expected = if proj_pairs.is_empty() {
        full
    } else {
        let indices: Vec<DynIndex> = proj_pairs.iter().map(|(idx, _)| idx.clone()).collect();
        let values: Vec<usize> = proj_pairs.iter().map(|(_, val)| *val).collect();
        full.select_indices(&indices, &values).unwrap()
    };
    assert_eq!(actual.external_indices(), expected.external_indices());
    assert_f64_slice_close(
        &actual.to_vec::<f64>().unwrap(),
        &expected.to_vec::<f64>().unwrap(),
        tol,
    );
}

#[test]
fn subdomain_to_dense_matches_sliced_data_to_dense_across_projections() {
    let s0 = DynIndex::new_dyn(2);
    let s1a = DynIndex::new_dyn(2);
    let s1b = DynIndex::new_dyn(3);
    let s2 = DynIndex::new_dyn(2);
    let mut rng = XorShift64::new(0x51a0_1519_0001);

    let cases: Vec<Vec<(DynIndex, usize)>> = vec![
        // No projected sites.
        vec![],
        // Single leading, middle, and trailing projected sites.
        vec![(s0.clone(), 1)],
        vec![(s1b.clone(), 2)],
        vec![(s2.clone(), 0)],
        // Multiple projected sites spanning nodes.
        vec![(s0.clone(), 0), (s1b.clone(), 1)],
        vec![(s1a.clone(), 1), (s1b.clone(), 0), (s2.clone(), 1)],
        // All sites projected -> rank-0 tensor.
        vec![
            (s0.clone(), 1),
            (s1a.clone(), 0),
            (s1b.clone(), 2),
            (s2.clone(), 1),
        ],
    ];

    for pairs in cases {
        let tree = build_random_f64_three_node_chain(&mut rng, &s0, &s1a, &s1b, &s2, 2);
        let projector = Projector::from_pairs(pairs.clone()).unwrap();
        let patch = SubDomainTreeTN::new(tree, projector).unwrap();
        assert_patch_matches_sliced_data_f64(&patch, &pairs, 1e-12);
        if pairs.len() == 4 {
            let dense = patch.to_dense::<f64>().unwrap();
            assert!(dense.external_indices().is_empty());
            assert!(dense.dims().is_empty());
            assert_eq!(dense.to_vec::<f64>().unwrap().len(), 1);
        }
    }

    // All-projected complex multi-node patch -> rank-0 Complex64 tensor.
    let c_tree = build_complex_three_node_chain(
        &s0,
        &s1a,
        &s1b,
        &s2,
        Complex64::new(0.7, -0.4),
        Complex64::new(-0.3, 1.1),
    );
    let all_pairs = [
        (s0.clone(), 0),
        (s1a.clone(), 1),
        (s1b.clone(), 1),
        (s2.clone(), 0),
    ];
    let c_patch =
        SubDomainTreeTN::new(c_tree, Projector::from_pairs(all_pairs.clone()).unwrap()).unwrap();
    let c_dense = c_patch.to_dense::<Complex64>().unwrap();
    assert!(c_dense.external_indices().is_empty());
    assert!(c_dense.dims().is_empty());
    let c_sliced = c_patch
        .data()
        .to_dense()
        .unwrap()
        .select_indices(&[s0, s1a, s1b, s2], &[0, 1, 1, 0])
        .unwrap();
    assert_c64_slice_close(
        &c_dense.to_vec::<Complex64>().unwrap(),
        &c_sliced.to_vec::<Complex64>().unwrap(),
        1e-12,
    );
}

#[test]
fn random_partitions_with_multiple_projected_sites_match_to_treetn_to_dense() {
    let s0 = DynIndex::new_dyn(2);
    let s1a = DynIndex::new_dyn(2);
    let s1b = DynIndex::new_dyn(3);
    let s2 = DynIndex::new_dyn(2);
    let expected_axes = vec![s0.clone(), s1a.clone(), s1b.clone(), s2.clone()];

    // Several disjoint partition shapes combining 1, 2, 3, and 4 projected sites
    // (including uncovered coordinates that must materialize as zeros).
    let partition_specs: Vec<Vec<Vec<(DynIndex, usize)>>> = vec![
        // Disjoint branches on s1b with varying extra projected sites.
        vec![
            vec![(s1b.clone(), 0), (s0.clone(), 0)],
            vec![(s1b.clone(), 0), (s0.clone(), 1), (s2.clone(), 1)],
            vec![(s1b.clone(), 1), (s1a.clone(), 1), (s2.clone(), 0)],
            vec![
                (s1b.clone(), 2),
                (s0.clone(), 1),
                (s1a.clone(), 0),
                (s2.clone(), 1),
            ],
        ],
        // Mixed-depth disjoint tree splitting s0 first, then s1a/s1b/s2.
        vec![
            vec![(s0.clone(), 0), (s1a.clone(), 0), (s1b.clone(), 0)],
            vec![(s0.clone(), 0), (s1a.clone(), 0), (s1b.clone(), 2)],
            vec![(s0.clone(), 0), (s1a.clone(), 1), (s2.clone(), 0)],
            vec![(s0.clone(), 1), (s1b.clone(), 1), (s2.clone(), 1)],
        ],
        // Full cover of (s0, s2) with two projected sites per patch.
        vec![
            vec![(s0.clone(), 0), (s2.clone(), 0)],
            vec![(s0.clone(), 0), (s2.clone(), 1)],
            vec![(s0.clone(), 1), (s2.clone(), 0)],
            vec![(s0.clone(), 1), (s2.clone(), 1)],
        ],
    ];

    for (seed_offset, spec) in partition_specs.into_iter().enumerate() {
        let mut rng = XorShift64::new(0x1519_cafe_0001 + seed_offset as u64);
        let mut patches = Vec::with_capacity(spec.len());
        for pairs in spec {
            let tree = build_random_f64_three_node_chain(&mut rng, &s0, &s1a, &s1b, &s2, 2);
            let patch =
                SubDomainTreeTN::new(tree, Projector::from_pairs(pairs.clone()).unwrap()).unwrap();
            assert_patch_matches_sliced_data_f64(&patch, &pairs, 1e-12);
            patches.push(patch);
        }

        let partition = PartitionedTreeTN::from_subdomains(patches).unwrap();
        let dense = partition.to_dense::<f64>().unwrap();
        let via_treetn = partition.to_treetn().unwrap().to_dense().unwrap();

        assert_eq!(dense.external_indices(), expected_axes);
        assert_eq!(via_treetn.external_indices(), expected_axes);
        assert_f64_slice_close(
            &dense.to_vec::<f64>().unwrap(),
            &via_treetn.to_vec::<f64>().unwrap(),
            1e-11,
        );
    }
}

#[test]
fn empty_partition_without_metadata_returns_rank_0_zero() {
    let empty_new = PartitionedTreeTN::<usize>::new();
    let d_f64 = empty_new.to_dense::<f64>().unwrap();
    assert!(d_f64.external_indices().is_empty());
    assert!(d_f64.dims().is_empty());
    assert_eq!(d_f64.to_vec::<f64>().unwrap(), vec![0.0]);

    let d_c64 = empty_new.to_dense::<Complex64>().unwrap();
    assert!(d_c64.external_indices().is_empty());
    assert!(d_c64.dims().is_empty());
    assert_eq!(
        d_c64.to_vec::<Complex64>().unwrap(),
        vec![Complex64::new(0.0, 0.0)]
    );

    let empty_from_vec = PartitionedTreeTN::<usize>::from_subdomains(Vec::new()).unwrap();
    let d_vec = empty_from_vec.to_dense::<f64>().unwrap();
    assert!(d_vec.external_indices().is_empty());
    assert!(d_vec.dims().is_empty());
    assert_eq!(d_vec.to_vec::<f64>().unwrap(), vec![0.0]);
}

#[test]
fn empty_partition_from_truncate_adaptive_preserves_site_indices_and_shape() {
    let s0 = DynIndex::new_dyn(2);
    let s1a = DynIndex::new_dyn(2);
    let s1b = DynIndex::new_dyn(3);
    let s2 = DynIndex::new_dyn(2);
    let expected_axes = vec![s0.clone(), s1a.clone(), s1b.clone(), s2.clone()];
    let total_len = 2 * 2 * 3 * 2;

    let tree = build_complex_three_node_chain(
        &s0,
        &s1a,
        &s1b,
        &s2,
        Complex64::new(1.0, 0.0),
        Complex64::new(1.0, 0.0),
    );
    let patch =
        SubDomainTreeTN::new(tree, Projector::from_pairs([(s1b.clone(), 0)]).unwrap()).unwrap();
    let partition = PartitionedTreeTN::from_subdomain(patch).unwrap();

    assert_eq!(partition.external_indices(), expected_axes);

    // Volume allocation with cutoff = 1.0 drops all patches, producing an empty
    // partition that still knows its full site-index layout.
    let emptied =
        truncate_adaptive(&partition, &0usize, 1.0, BudgetAllocation::Volume, None).unwrap();
    assert!(emptied.is_empty());
    assert_eq!(emptied.external_indices(), expected_axes);

    let dense_c64 = emptied.to_dense::<Complex64>().unwrap();
    assert_eq!(dense_c64.external_indices(), expected_axes);
    assert_eq!(dense_c64.dims(), vec![2, 2, 3, 2]);
    assert_eq!(
        dense_c64.to_vec::<Complex64>().unwrap(),
        vec![Complex64::new(0.0, 0.0); total_len]
    );

    let dense_f64 = emptied.to_dense::<f64>().unwrap();
    assert_eq!(dense_f64.external_indices(), expected_axes);
    assert_eq!(dense_f64.dims(), vec![2, 2, 3, 2]);
    assert_eq!(dense_f64.to_vec::<f64>().unwrap(), vec![0.0_f64; total_len]);

    // Lanes counterpart also preserves site-index metadata when all patches drop.
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let emptied_lanes = truncate_adaptive_on_lanes(
        &mut lanes,
        &partition,
        &0usize,
        1.0,
        BudgetAllocation::Volume,
        None,
        None,
    )
    .unwrap();
    assert!(emptied_lanes.is_empty());
    let dense_lanes = emptied_lanes.to_dense::<f64>().unwrap();
    assert_eq!(dense_lanes.external_indices(), expected_axes);
    assert_eq!(
        dense_lanes.to_vec::<f64>().unwrap(),
        vec![0.0_f64; total_len]
    );
}

#[test]
fn empty_partial_restriction_has_no_full_site_layout() {
    let site = DynIndex::new_dyn(2);
    let tree = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(vec![site.clone()], vec![1.0_f64, 2.0]).unwrap()],
        vec![0usize],
    )
    .unwrap();
    let patch =
        SubDomainTreeTN::new(tree, Projector::from_pairs([(site.clone(), 0)]).unwrap()).unwrap();
    let partition = PartitionedTreeTN::from_subdomain(patch).unwrap();
    let selection = [Projector::from_pairs([(site, 1)]).unwrap()];
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();

    let serial = partition.restrict(&selection).unwrap();
    let parallel = partition.restrict_on_lanes(&selection, &mut lanes).unwrap();
    for restricted in [serial, parallel] {
        assert!(restricted.is_empty());
        assert!(matches!(
            restricted.to_dense::<f64>(),
            Err(PartitionedTreeTNError::OutsideCoverage { .. })
        ));
        let dense = restricted.clear_coverage().to_dense::<f64>().unwrap();
        assert!(dense.external_indices().is_empty());
        assert!(dense.dims().is_empty());
        assert_eq!(dense.to_vec::<f64>().unwrap(), vec![0.0]);
    }
}

#[test]
fn metadata_preserving_operations_keep_the_truncated_partition_layout() {
    let s0 = DynIndex::new_dyn(2);
    let s1a = DynIndex::new_dyn(2);
    let s1b = DynIndex::new_dyn(3);
    let s2 = DynIndex::new_dyn(2);
    let expected_axes = vec![s0.clone(), s1a.clone(), s1b.clone(), s2.clone()];
    let total_len = 2 * 2 * 3 * 2;

    let tree = build_complex_three_node_chain(
        &s0,
        &s1a,
        &s1b,
        &s2,
        Complex64::new(1.0, -0.5),
        Complex64::new(0.5, 0.25),
    );
    let patch =
        SubDomainTreeTN::new(tree, Projector::from_pairs([(s1b.clone(), 0)]).unwrap()).unwrap();
    let partition = PartitionedTreeTN::from_subdomain(patch).unwrap();

    let full_zero =
        truncate_adaptive(&partition, &0usize, 1.0, BudgetAllocation::Volume, None).unwrap();
    assert!(full_zero.is_empty());

    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let whole = [Projector::new()];
    for restricted in [
        full_zero.restrict(&whole).unwrap(),
        full_zero.restrict_on_lanes(&whole, &mut lanes).unwrap(),
    ] {
        let dense = restricted.to_dense::<f64>().unwrap();
        assert_eq!(dense.external_indices(), expected_axes);
        assert_eq!(dense.to_vec::<f64>().unwrap(), vec![0.0_f64; total_len]);
    }

    // `scale`, `scale_on_lanes`, and `replaceind` preserve/update recorded metadata.
    let scaled = full_zero.scale(AnyScalar::new_real(3.0)).unwrap();
    assert_eq!(
        scaled.to_dense::<f64>().unwrap().external_indices(),
        expected_axes
    );

    let scaled_lanes = full_zero
        .scale_on_lanes(AnyScalar::new_real(3.0), &mut lanes)
        .unwrap();
    assert_eq!(
        scaled_lanes.to_dense::<f64>().unwrap().external_indices(),
        expected_axes
    );

    let s2_new = DynIndex::new_dyn(2);
    let renamed = full_zero.replaceind(&s2, &s2_new).unwrap();
    let renamed_dense = renamed.to_dense::<f64>().unwrap();
    assert_eq!(renamed_dense.external_indices(), vec![s0, s1a, s1b, s2_new]);
    assert_eq!(
        renamed_dense.to_vec::<f64>().unwrap(),
        vec![0.0_f64; total_len]
    );
}

#[test]
fn insert_and_append_validate_and_adopt_site_indices_metadata() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(3);
    let other_s0 = DynIndex::new_dyn(2);
    let other_s1 = DynIndex::new_dyn(3);

    let make_patch = |a: &DynIndex, b: &DynIndex, coord: usize| {
        let t = IdxTensor::from_dense(vec![a.clone(), b.clone()], vec![1.0_f64; a.dim * b.dim])
            .unwrap();
        let tree = TreeTN::from_tensors(vec![t], vec![0usize]).unwrap();
        SubDomainTreeTN::new(tree, Projector::from_pairs([(a.clone(), coord)]).unwrap()).unwrap()
    };

    let patch_a0 = make_patch(&s0, &s1, 0);
    let patch_a1 = make_patch(&s0, &s1, 1);
    let patch_other = make_patch(&other_s0, &other_s1, 0);

    let base = PartitionedTreeTN::from_subdomain(patch_a0).unwrap();
    let mut emptied =
        truncate_adaptive(&base, &0usize, 1.0, BudgetAllocation::Volume, None).unwrap();
    assert!(emptied.is_empty());

    // Inserting a patch over different site indices into an emptied partition must fail.
    assert!(matches!(
        emptied.insert(patch_other.clone()),
        Err(PartitionedTreeTNError::SiteIndexMismatch)
    ));
    assert!(emptied.is_empty());

    let permuted = make_patch(&s1, &s0, 0);
    assert!(matches!(
        emptied.insert(permuted),
        Err(PartitionedTreeTNError::SiteIndexMismatch)
    ));
    assert!(emptied.is_empty());

    // Inserting a compatible patch succeeds and keeps the expected site indices.
    emptied.insert(patch_a1).unwrap();
    assert_eq!(emptied.len(), 1);
    assert_eq!(
        emptied.to_dense::<f64>().unwrap().external_indices(),
        vec![s0.clone(), s1.clone()]
    );

    // Appending an empty-with-metadata partition into `PartitionedTreeTN::new()` adopts its metadata.
    let emptied_again =
        truncate_adaptive(&base, &0usize, 1.0, BudgetAllocation::Volume, None).unwrap();
    let mut fresh = PartitionedTreeTN::<usize>::new();
    fresh.append(emptied_again).unwrap();
    fresh.append(PartitionedTreeTN::new()).unwrap();
    assert!(fresh.is_empty());
    let fresh_dense = fresh.to_dense::<f64>().unwrap();
    assert_eq!(fresh_dense.external_indices(), vec![s0.clone(), s1.clone()]);
    assert_eq!(fresh_dense.to_vec::<f64>().unwrap(), vec![0.0_f64; 6]);

    // Appending a mismatched empty-with-metadata partition must fail.
    let other_base = PartitionedTreeTN::from_subdomain(patch_other).unwrap();
    let other_emptied =
        truncate_adaptive(&other_base, &0usize, 1.0, BudgetAllocation::Volume, None).unwrap();
    assert!(matches!(
        fresh.append(other_emptied),
        Err(PartitionedTreeTNError::SiteIndexMismatch)
    ));
}

#[test]
fn canonical_patch_order_matches_between_non_empty_and_emptied_to_dense() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(3);

    // Two patches on the same single node with opposite leg orders `[s0, s1]` vs `[s1, s0]`.
    let t_a = IdxTensor::from_dense(vec![s0.clone(), s1.clone()], vec![1.0_f64; 6]).unwrap();
    let patch_a = SubDomainTreeTN::new(
        TreeTN::from_tensors(vec![t_a], vec![0usize]).unwrap(),
        Projector::from_pairs([(s0.clone(), 0)]).unwrap(),
    )
    .unwrap();

    let t_b = IdxTensor::from_dense(vec![s1.clone(), s0.clone()], vec![1.0_f64; 6]).unwrap();
    let patch_b = SubDomainTreeTN::new(
        TreeTN::from_tensors(vec![t_b], vec![0usize]).unwrap(),
        Projector::from_pairs([(s0.clone(), 1)]).unwrap(),
    )
    .unwrap();

    // Insert in non-canonical order `[patch_b, patch_a]`.
    let partition = PartitionedTreeTN::from_subdomains(vec![patch_b, patch_a]).unwrap();
    let non_empty_axes = partition.to_dense::<f64>().unwrap().external_indices();
    let emptied =
        truncate_adaptive(&partition, &0usize, 1.0, BudgetAllocation::Volume, None).unwrap();
    assert!(emptied.is_empty());
    assert_eq!(
        emptied.to_dense::<f64>().unwrap().external_indices(),
        non_empty_axes
    );
}

#[test]
fn map_preserves_only_the_mapped_site_layout_when_patches_drop() {
    let old_site = DynIndex::new_dyn(2);
    let new_site = DynIndex::new_dyn(3);
    let make_patch = |site: &DynIndex| {
        let tensor = IdxTensor::from_dense(vec![site.clone()], vec![1.0_f64; site.dim]).unwrap();
        let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).unwrap();
        SubDomainTreeTN::from_treetn(tree)
    };
    let original = PartitionedTreeTN::from_subdomain(make_patch(&old_site).unwrap()).unwrap();
    let emptied =
        truncate_adaptive(&original, &0usize, 1.0, BudgetAllocation::Volume, None).unwrap();
    assert!(emptied.is_empty());
    assert_eq!(emptied.external_indices(), vec![old_site]);

    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    for mapped in [
        original.try_map_patches(|_| make_patch(&new_site)).unwrap(),
        original
            .try_map_patches_on_lanes(|_, _| make_patch(&new_site), &mut lanes)
            .unwrap(),
    ] {
        assert_eq!(mapped.external_indices(), vec![new_site.clone()]);
        let truncated =
            truncate_adaptive(&mapped, &0usize, 1.0, BudgetAllocation::Volume, None).unwrap();
        assert!(truncated.is_empty());
        let dense = truncated.to_dense::<f64>().unwrap();
        assert_eq!(dense.external_indices(), vec![new_site.clone()]);
        assert_eq!(dense.dims(), vec![3]);
        assert_eq!(dense.to_vec::<f64>().unwrap(), vec![0.0; 3]);
    }

    for mapped_empty in [
        emptied.try_map_patches(|_| unreachable!()).unwrap(),
        emptied
            .try_map_patches_on_lanes(|_, _| unreachable!(), &mut lanes)
            .unwrap(),
    ] {
        assert!(mapped_empty.is_empty());
        let dense = mapped_empty.to_dense::<f64>().unwrap();
        assert!(dense.external_indices().is_empty());
        assert!(dense.dims().is_empty());
    }
}

#[test]
fn contraction_records_its_output_layout_only_when_a_patch_exists() {
    let open = DynIndex::new_dyn(3);
    let shared = DynIndex::new_dyn(2);
    let make_partition = |sites: Vec<DynIndex>, values: Vec<f64>| {
        let tensor = IdxTensor::from_dense(sites, values).unwrap();
        let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).unwrap();
        PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(tree).unwrap()).unwrap()
    };
    let left = make_partition(vec![open.clone(), shared.clone()], vec![1.0; 6]);
    let right = make_partition(vec![shared], vec![1.0; 2]);
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let options = ContractionOptions::default;
    let whole = [Projector::new()];
    for contracted in [
        left.contract(&right, &0, options()).unwrap(),
        left.contract_on_lanes(&right, &0, options(), None, &mut lanes)
            .unwrap(),
        left.contract_selected(&right, &0, options(), &whole)
            .unwrap(),
        left.contract_selected_on_lanes(&right, &0, options(), &whole, None, &mut lanes)
            .unwrap(),
    ] {
        assert_eq!(contracted.external_indices(), vec![open.clone()]);
        let truncated =
            truncate_adaptive(&contracted, &0, 1.0, BudgetAllocation::Volume, None).unwrap();
        assert!(truncated.is_empty());
        let dense = truncated.to_dense::<f64>().unwrap();
        assert_eq!(dense.external_indices(), vec![open.clone()]);
        assert_eq!(dense.dims(), vec![3]);
    }
    for contracted in [
        left.contract_selected(&right, &0, options(), &[]).unwrap(),
        left.contract_selected_on_lanes(&right, &0, options(), &[], None, &mut lanes)
            .unwrap(),
    ] {
        assert!(contracted.is_empty());
        let dense = contracted.clear_coverage().to_dense::<f64>().unwrap();
        assert!(dense.external_indices().is_empty());
        assert!(dense.dims().is_empty());
    }
}

#[test]
fn empty_partition_metadata_preserved_across_algebra_and_norm_truncation() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(3);
    let expected_axes = vec![s0.clone(), s1.clone()];

    let t = IdxTensor::from_dense(vec![s0.clone(), s1.clone()], vec![1.0_f64; 6]).unwrap();
    let patch = SubDomainTreeTN::new(
        TreeTN::from_tensors(vec![t], vec![0usize]).unwrap(),
        Projector::from_pairs([(s0.clone(), 0)]).unwrap(),
    )
    .unwrap();
    let base = PartitionedTreeTN::from_subdomain(patch).unwrap();
    let emptied = truncate_adaptive(&base, &0usize, 1.0, BudgetAllocation::Volume, None).unwrap();

    // `add`, `add_truncated`, `axpby_truncated`, and their lanes counterparts preserve
    // site-index metadata on their outputs (verified by emptying each result).
    let added = base.add(&base).unwrap();
    let added_empty =
        truncate_adaptive(&added, &0usize, 1.0, BudgetAllocation::Volume, None).unwrap();
    assert_eq!(
        added_empty.to_dense::<f64>().unwrap().external_indices(),
        expected_axes
    );

    let added_trunc = base
        .add_truncated(&base, &0usize, TruncationOptions::default())
        .unwrap();
    let added_trunc_empty =
        truncate_adaptive(&added_trunc, &0usize, 1.0, BudgetAllocation::Volume, None).unwrap();
    assert_eq!(
        added_trunc_empty
            .to_dense::<f64>()
            .unwrap()
            .external_indices(),
        expected_axes
    );

    let axpby = base
        .axpby_truncated(
            AnyScalar::new_real(2.0),
            &base,
            AnyScalar::new_real(3.0),
            &0usize,
            TruncationOptions::default(),
        )
        .unwrap();
    let axpby_empty =
        truncate_adaptive(&axpby, &0usize, 1.0, BudgetAllocation::Volume, None).unwrap();
    assert_eq!(
        axpby_empty.to_dense::<f64>().unwrap().external_indices(),
        expected_axes
    );

    // Lanes counterparts preserve metadata too.
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let added_lanes = base.add_on_lanes(&base, None, &mut lanes).unwrap();
    let added_lanes_empty =
        truncate_adaptive(&added_lanes, &0usize, 1.0, BudgetAllocation::Volume, None).unwrap();
    assert_eq!(
        added_lanes_empty
            .to_dense::<f64>()
            .unwrap()
            .external_indices(),
        expected_axes
    );
    let axpby_lanes = base
        .axpby_truncated_on_lanes(
            AnyScalar::new_real(2.0),
            &base,
            AnyScalar::new_real(3.0),
            &0usize,
            TruncationOptions::default(),
            None,
            &mut lanes,
        )
        .unwrap();
    let axpby_lanes_empty =
        truncate_adaptive(&axpby_lanes, &0usize, 1.0, BudgetAllocation::Volume, None).unwrap();
    assert_eq!(
        axpby_lanes_empty
            .to_dense::<f64>()
            .unwrap()
            .external_indices(),
        expected_axes
    );

    // `BudgetAllocation::Norm` on an empty-with-metadata partition preserves metadata.
    let norm_empty =
        truncate_adaptive(&emptied, &0usize, 0.1, BudgetAllocation::Norm, None).unwrap();
    assert_eq!(
        norm_empty.to_dense::<f64>().unwrap().external_indices(),
        expected_axes
    );
    let norm_empty_lanes = truncate_adaptive_on_lanes(
        &mut lanes,
        &emptied,
        &0usize,
        0.1,
        BudgetAllocation::Norm,
        None,
        None,
    )
    .unwrap();
    assert_eq!(
        norm_empty_lanes
            .to_dense::<f64>()
            .unwrap()
            .external_indices(),
        expected_axes
    );
}
