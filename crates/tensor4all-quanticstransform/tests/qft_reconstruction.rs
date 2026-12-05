#![cfg(feature = "partitioned")]

//! Subset QFT integration for orthogonal-target reconstruction.
//!
//! These tests bind a real `tensor4all_quanticstransform` Fourier operator to an
//! ordered subset of site indices and check the documented bit-significance and
//! bit-reversal conventions against a dense oracle.

use std::collections::{HashMap, HashSet};

use num_complex::Complex64;
use tensor4all_core::{AnyScalar, DynIndex, IdxTensor};
use tensor4all_partitionedtreetn::{
    reconstruction::*, PartitionedTreeTN, PartitionedTreeTNError, Projector, SubDomainTreeTN,
    TreeTN,
};
use tensor4all_quanticstransform::{quantics_fourier_operator, FourierOptions};
use tensor4all_tensorbackend::{explicit::Session, CpuEngine};
use tensor4all_treetn::{
    apply_linear_operator_to_indices, apply_linear_operator_to_indices_on_session,
    bind_linear_operator_indices, compose_exclusive_linear_operators, ApplyOptions, IndexMapping,
    LinearOperator, RestructureOptions, SiteIndexNetwork,
};

const TOL: f64 = 1e-8;

fn reconstruct_exact(target: &ReconstructionTarget) -> ReconstructedTreeTN {
    reconstruct(
        target,
        &0,
        ReconstructionTolerance {
            rtol: 1e-12,
            atol: 0.0,
        },
        &ReconstructionOptions {
            target_bond_dim: Some(1),
            max_regions: 256,
            ..Default::default()
        },
    )
    .expect("reconstruction failed")
}

fn single_term_partition(target: &ReconstructionTarget) -> PartitionedTreeTN {
    reconstruct_exact(target)
        .into_partition()
        .expect("single-term regions expected")
}

/// Build a chain MPS over `sites`, with `values` stored most-significant site
/// first: `values[x]`, `x = sum_j x_j 2^(R-1-j)` and site `j` carries `x_j`.
fn mps(sites: &[DynIndex], values: &[Complex64]) -> TreeTN<IdxTensor, usize> {
    let r = sites.len();
    assert_eq!(values.len(), 1usize << r);
    let bonds: Vec<DynIndex> = (1..r).map(|i| DynIndex::new_dyn(1usize << i)).collect();
    let mut tensors = Vec::with_capacity(r);
    for (i, site) in sites.iter().enumerate() {
        let left_dim = 1usize << i;
        let has_right = i + 1 < r;
        let right_dim = if has_right { 1usize << (i + 1) } else { 1 };
        let mut indices = Vec::new();
        if i > 0 {
            indices.push(bonds[i - 1].clone());
        }
        indices.push(site.clone());
        if has_right {
            indices.push(bonds[i].clone());
        }
        // Payloads are column-major over `indices`.
        let mut data = vec![Complex64::new(0.0, 0.0); left_dim * 2 * right_dim];
        for left in 0..left_dim {
            for bit in 0..2 {
                if has_right {
                    let right = left * 2 + bit;
                    let offset = if i > 0 {
                        left + left_dim * (bit + 2 * right)
                    } else {
                        bit + 2 * right
                    };
                    data[offset] = Complex64::new(1.0, 0.0);
                } else {
                    let offset = if i > 0 { left + left_dim * bit } else { bit };
                    data[offset] = values[left * 2 + bit];
                }
            }
        }
        tensors.push(IdxTensor::from_dense(indices, data).expect("tensor"));
    }
    TreeTN::from_tensors(tensors, (0..r).collect()).expect("chain")
}

fn target_of(tree: TreeTN<IdxTensor, usize>) -> ReconstructionTarget {
    ReconstructionTarget::from_partition(
        &PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(tree).expect("subdomain"))
            .expect("partition"),
        &mut CpuEngine::serial(),
    )
    .expect("target")
}

/// Regroup `tree`'s sites onto the given nodes, chained in the supplied order.
///
/// Every site must appear exactly once. Regrouping is exact, so the dense value
/// of the returned chain equals the dense value of `tree`.
fn regroup(
    tree: &TreeTN<IdxTensor, usize>,
    groups: &[(usize, Vec<DynIndex>)],
) -> TreeTN<IdxTensor, usize> {
    let mut target: SiteIndexNetwork<usize, DynIndex> = SiteIndexNetwork::new();
    for (node, sites) in groups {
        target
            .add_node(*node, sites.iter().cloned().collect::<HashSet<_>>())
            .expect("target node");
    }
    for pair in groups.windows(2) {
        target
            .add_edge(&pair[0].0, &pair[1].0)
            .expect("target edge");
    }
    tree.restructure_to(&target, &RestructureOptions::default())
        .expect("regroup")
}

fn dense_of(partition: &PartitionedTreeTN) -> (Vec<DynIndex>, Vec<Complex64>) {
    let dense = partition
        .to_treetn()
        .expect("treetn")
        .to_dense()
        .expect("dense");
    (
        dense.indices().to_vec(),
        dense.to_vec::<Complex64>().expect("vector"),
    )
}

fn max_error(left: &[Complex64], right: &[Complex64]) -> f64 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .map(|(a, b)| (*a - *b).norm())
        .fold(0.0_f64, f64::max)
}

/// L2 norm of the difference of two equally shaped dense values.
fn l2_error(left: &[Complex64], right: &[Complex64]) -> f64 {
    assert_eq!(left.len(), right.len());
    let residual: Vec<Complex64> = left.iter().zip(right).map(|(a, b)| *a - *b).collect();
    norm_of(&residual)
}

/// Dense oracle for a subset DFT with the documented conventions: selected bits
/// are ordered most significant first, and the frequency bit `t` lands on
/// selected position `t` (bit-reversed output placement).
fn dft_oracle(
    indices: &[DynIndex],
    sites: &[DynIndex],
    selected: &[DynIndex],
    values: &[Complex64],
) -> Vec<Complex64> {
    let total = indices.len();
    assert_eq!(total, sites.len());
    let k_bits = selected.len();
    let n = 1usize << k_bits;
    let scale = 1.0 / (n as f64).sqrt();
    let site_of = |index: &DynIndex| {
        sites
            .iter()
            .position(|candidate| candidate == index)
            .unwrap_or_else(|| panic!("index {index:?} absent from dense result"))
    };
    // `values` is stored most-significant site first; dense storage is
    // column-major, so dense position `p` is the p-th index and varies fastest.
    let site_bit = |x: usize, index: &DynIndex| {
        let j = site_of(index);
        (x >> (total - 1 - j)) & 1
    };

    let mut expected = vec![Complex64::new(0.0, 0.0); 1usize << total];
    for (x, value) in values.iter().enumerate() {
        let mut selected_input = 0usize;
        for site in selected {
            selected_input = (selected_input << 1) | site_bit(x, site);
        }
        for k in 0..n {
            let angle = -2.0 * std::f64::consts::PI * (k * selected_input) as f64 / n as f64;
            let mut output_storage = 0usize;
            for (position, index) in indices.iter().enumerate() {
                let bit = match selected.iter().position(|site| site == index) {
                    Some(t) => (k >> t) & 1,
                    None => site_bit(x, index),
                };
                output_storage |= bit << position;
            }
            expected[output_storage] += value * Complex64::from_polar(scale, angle);
        }
    }
    expected
}

/// Reorder a most-significant-site-first input vector into the dense index order
/// of `indices`, so the result can be compared index-aligned.
fn values_in_index_order(
    indices: &[DynIndex],
    sites: &[DynIndex],
    values: &[Complex64],
) -> Vec<Complex64> {
    let total = indices.len();
    let mut out = vec![Complex64::new(0.0, 0.0); 1usize << total];
    for (storage, value) in out.iter_mut().enumerate() {
        let mut source = 0usize;
        for (position, index) in indices.iter().enumerate() {
            let site = sites
                .iter()
                .position(|candidate| candidate == index)
                .unwrap_or_else(|| panic!("unexpected index {index:?}"));
            let bit = (storage >> position) & 1;
            source |= bit << (total - 1 - site);
        }
        *value = values[source];
    }
    out
}

/// A one-site operator `M` written as a one-node MPO. `data` is column-major
/// over `[input, output]`, matching the crate's payload convention.
fn one_site_matrix(site: &DynIndex, data: [f64; 4]) -> LinearOperator<IdxTensor, usize> {
    let internal_input = DynIndex::new_dyn(2);
    let internal_output = DynIndex::new_dyn(2);
    let mpo = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(
            vec![internal_input.clone(), internal_output.clone()],
            data.to_vec(),
        )
        .expect("mpo tensor")],
        vec![0usize],
    )
    .expect("mpo");
    let mut input_mapping = HashMap::new();
    input_mapping.insert(
        0usize,
        IndexMapping {
            true_index: site.clone(),
            internal_index: internal_input,
        },
    );
    let mut output_mapping = HashMap::new();
    output_mapping.insert(
        0usize,
        IndexMapping {
            true_index: site.clone(),
            internal_index: internal_output,
        },
    );
    LinearOperator::new(mpo, input_mapping, output_mapping)
}

/// Split `tree` into two disjoint patches that fix `site` to 0 and 1.
fn partitioned_target(tree: &TreeTN<IdxTensor, usize>, site: &DynIndex) -> ReconstructionTarget {
    let patch = |value| {
        SubDomainTreeTN::new(
            tree.clone(),
            Projector::from_pairs([(site.clone(), value)]).expect("projector"),
        )
        .expect("patch")
    };
    ReconstructionTarget::from_partition(
        &PartitionedTreeTN::from_subdomains(vec![patch(0), patch(1)]).expect("partition"),
        &mut CpuEngine::serial(),
    )
    .expect("target")
}

/// Apply `operator` to the whole `tree` for an independent dense reference.
fn applied_dense(
    operator: &LinearOperator<IdxTensor, usize>,
    tree: &TreeTN<IdxTensor, usize>,
    selection: &[DynIndex],
) -> (Vec<DynIndex>, Vec<Complex64>) {
    let mut nodes = operator.mpo().node_names();
    nodes.sort();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    for (node, index) in nodes.iter().zip(selection) {
        inputs.push((
            operator
                .get_input_mapping(node)
                .expect("input mapping")
                .true_index
                .clone(),
            index.clone(),
        ));
        outputs.push((
            operator
                .get_output_mapping(node)
                .expect("output mapping")
                .true_index
                .clone(),
            index.clone(),
        ));
    }
    let result =
        apply_linear_operator_to_indices(operator, tree, &inputs, &outputs, ApplyOptions::naive())
            .expect("reference apply");
    let dense = result.to_dense().expect("dense");
    (
        dense.indices().to_vec(),
        dense.to_vec::<Complex64>().expect("vector"),
    )
}

fn norm_of(values: &[Complex64]) -> f64 {
    values
        .iter()
        .map(|value| value.norm_sqr())
        .sum::<f64>()
        .sqrt()
}

/// Reorder a column-major dense vector from one index order to another.
fn reorder(values: &[Complex64], from: &[DynIndex], to: &[DynIndex]) -> Vec<Complex64> {
    let n = to.len();
    assert_eq!(from.len(), n);
    let mut out = vec![Complex64::new(0.0, 0.0); 1usize << n];
    for (storage, slot) in out.iter_mut().enumerate() {
        let mut source = 0usize;
        for (position, index) in to.iter().enumerate() {
            let q = from
                .iter()
                .position(|candidate| candidate == index)
                .unwrap_or_else(|| panic!("index {index:?} absent from reference"));
            source |= ((storage >> position) & 1) << q;
        }
        *slot = values[source];
    }
    out
}

#[test]
fn qft_subset_matches_dense_dft_convention() {
    for r in [2usize, 3] {
        let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
        let values: Vec<Complex64> = (0..1usize << r)
            .map(|m| Complex64::new(m as f64 + 1.0, 0.5 * m as f64))
            .collect();
        let preimage = target_of(mps(&sites, &values));

        let operator =
            quantics_fourier_operator(r, FourierOptions::default()).expect("fourier operator");
        let target = ReconstructionTarget::from_subset_operator(
            &preimage,
            &0,
            &operator,
            &sites,
            &SubsetOperatorOptions { unitary: true },
        )
        .expect("subset transform");

        let (indices, dense) = dense_of(&single_term_partition(&target));
        let expected = dft_oracle(&indices, &sites, &sites, &values);
        let error = max_error(&dense, &expected);
        assert!(error < TOL, "r = {r}: max error {error:e}");
    }
}

#[test]
fn qft_subset_supports_noncontiguous_selection_with_spectators() {
    let r = 4;
    let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<Complex64> = (0..1usize << r)
        .map(|m| Complex64::new(m as f64 - 1.0, 0.25 * m as f64))
        .collect();
    let tree = mps(&sites, &values);
    let preimage = target_of(tree.clone());

    // Transform sites 0 and 2 only; sites 1 and 3 are spectators.
    let operator = quantics_fourier_operator(2, FourierOptions::default()).expect("fourier");
    let selected = [sites[0].clone(), sites[2].clone()];
    let target = ReconstructionTarget::from_subset_operator(
        &preimage,
        &0,
        &operator,
        &selected,
        &SubsetOperatorOptions { unitary: true },
    )
    .expect("subset transform");

    let partition = single_term_partition(&target);
    let (indices, dense) = dense_of(&partition);
    let expected = dft_oracle(&indices, &sites, &selected, &values);
    let error = max_error(&dense, &expected);
    assert!(error < TOL, "max error {error:e}");

    // Spectators keep identity, dimension, and node assignment.
    let transformed = partition.to_treetn().expect("treetn");
    let mut transformed_nodes = transformed.node_names();
    let mut original_nodes = tree.node_names();
    transformed_nodes.sort();
    original_nodes.sort();
    assert_eq!(transformed_nodes, original_nodes);
    for node in tree.node_names() {
        assert_eq!(transformed.site_space(&node), tree.site_space(&node));
    }
}

#[test]
fn qft_forward_then_inverse_restores_the_target() {
    let r = 3;
    let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<Complex64> = (0..1usize << r)
        .map(|m| Complex64::new((m as f64 * 0.7).sin() + 1.0, (m as f64).cos()))
        .collect();
    let preimage = target_of(mps(&sites, &values));

    let forward = quantics_fourier_operator(r, FourierOptions::forward()).expect("forward");
    let inverse = quantics_fourier_operator(r, FourierOptions::inverse()).expect("inverse");
    // A second Fourier operator reads its input most significant bit first, so
    // the inverse takes the reversed operator-node-to-site selection to undo the
    // forward transform's bit-reversed output placement.
    let reverse: Vec<DynIndex> = sites.iter().rev().cloned().collect();
    let transformed = ReconstructionTarget::from_subset_operator(
        &preimage,
        &0,
        &forward,
        &sites,
        &SubsetOperatorOptions { unitary: true },
    )
    .expect("forward target");
    let restored = ReconstructionTarget::from_subset_operator(
        &transformed,
        &0,
        &inverse,
        &reverse,
        &SubsetOperatorOptions { unitary: true },
    )
    .expect("inverse target");

    // The forward-then-inverse round trip restores the original tensor on the
    // original full indices; it does not return a bit-reversed tensor.
    let (indices, dense) = dense_of(&single_term_partition(&restored));
    let expected = values_in_index_order(&indices, &sites, &values);
    let error = max_error(&dense, &expected);
    assert!(error < TOL, "max error {error:e}");
}

#[test]
fn subset_operator_default_scales_by_the_frobenius_norm() {
    let site = DynIndex::new_dyn(2);
    let state = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(vec![site.clone()], vec![3.0, 4.0]).expect("state")],
        vec![0usize],
    )
    .expect("tree");
    let preimage = target_of(state);
    assert!((preimage.reference_scale() - 5.0).abs() < 1e-12);

    // A 2x2 identity has Frobenius norm sqrt(2), not amplification 1.
    let identity = one_site_matrix(&site, [1.0, 0.0, 0.0, 1.0]);
    let scaled = ReconstructionTarget::from_subset_operator(
        &preimage,
        &0,
        &identity,
        std::slice::from_ref(&site),
        &SubsetOperatorOptions::default(),
    )
    .expect("default scale");
    assert!(
        (scaled.reference_scale() - 5.0 * 2.0_f64.sqrt()).abs() < 1e-12,
        "default scale {}",
        scaled.reference_scale()
    );

    let unitary = ReconstructionTarget::from_subset_operator(
        &preimage,
        &0,
        &identity,
        &[site],
        &SubsetOperatorOptions { unitary: true },
    )
    .expect("unitary scale");
    assert!((unitary.reference_scale() - 5.0).abs() < 1e-12);
}

#[test]
fn subset_operator_scale_propagates_through_successive_applications() {
    let sites: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<Complex64> = vec![
        Complex64::new(1.0, 0.0),
        Complex64::new(2.0, 0.0),
        Complex64::new(3.0, 0.0),
        Complex64::new(4.0, 0.0),
    ];
    let preimage = target_of(mps(&sites, &values));
    let input_scale = preimage.reference_scale();
    assert!((input_scale - 30.0_f64.sqrt()).abs() < 1e-12);

    let scaling = one_site_matrix(&sites[0], [0.1, 0.0, 0.0, 0.1]);
    let first = ReconstructionTarget::from_subset_operator(
        &preimage,
        &0,
        &scaling,
        &[sites[0].clone()],
        &SubsetOperatorOptions::default(),
    )
    .expect("first");
    let factor = 0.1 * 2.0_f64.sqrt();
    assert!((first.reference_scale() - factor * input_scale).abs() < 1e-12);

    let second = ReconstructionTarget::from_subset_operator(
        &first,
        &0,
        &scaling,
        &[sites[0].clone()],
        &SubsetOperatorOptions::default(),
    )
    .expect("second");
    assert!(
        (second.reference_scale() - factor * factor * input_scale).abs() < 1e-12,
        "propagated scale {}",
        second.reference_scale()
    );

    // A unitary application contributes exactly a factor of one.
    let identity = one_site_matrix(&sites[0], [1.0, 0.0, 0.0, 1.0]);
    let third = ReconstructionTarget::from_subset_operator(
        &second,
        &0,
        &identity,
        &[sites[0].clone()],
        &SubsetOperatorOptions { unitary: true },
    )
    .expect("unitary");
    assert!((third.reference_scale() - second.reference_scale()).abs() < 1e-12);
}

#[test]
fn subset_operator_scale_is_not_measured_under_destructive_interference() {
    let sites: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    // The two `s0` branches are exact negatives, so an operator that adds them
    // produces the zero function even though every image is nonzero.
    let values: Vec<Complex64> = (0..4)
        .map(|m| {
            let sign = if m < 2 { 1.0 } else { -1.0 };
            Complex64::new(sign * (m % 2 + 1) as f64, 0.0)
        })
        .collect();
    let tree = mps(&sites, &values);
    let preimage = partitioned_target(&tree, &sites[0]);
    let input_scale = preimage.reference_scale();
    assert!((input_scale - 10.0_f64.sqrt()).abs() < 1e-12);

    // M = [[1, 1], [0, 0]] with Frobenius norm sqrt(2).
    let operator = one_site_matrix(&sites[0], [1.0, 1.0, 0.0, 0.0]);
    let target = ReconstructionTarget::from_subset_operator(
        &preimage,
        &0,
        &operator,
        &[sites[0].clone()],
        &SubsetOperatorOptions::default(),
    )
    .expect("subset transform");
    assert!(
        (target.reference_scale() - 2.0_f64.sqrt() * input_scale).abs() < 1e-12,
        "scale {}",
        target.reference_scale()
    );

    // The true output is the zero function: the scale is the operator-based
    // upper bound, not a measured output norm.
    let (_, applied) = applied_dense(&operator, &tree, &[sites[0].clone()]);
    assert!(
        norm_of(&applied) < 1e-12,
        "applied norm {}",
        norm_of(&applied)
    );

    // Preparation stores the two images independently. Whether their roundoff
    // residual cancels exactly depends on the platform's SVD: on Linux the
    // zip-up images merge into the zero function and no term or region stays,
    // while on macOS (Accelerate) both terms stay (#1279). Either way nothing
    // is charged and the output is the zero function to roundoff.
    let output = reconstruct(
        &target,
        &0,
        ReconstructionTolerance {
            rtol: 0.0,
            atol: 0.0,
        },
        &ReconstructionOptions {
            target_bond_dim: None,
            ..Default::default()
        },
    )
    .expect("reconstruction");
    let report = output.report();
    assert_eq!(report.error_bound, 0.0);
    assert_eq!(report.reference_scale, target.reference_scale());
    assert!(report.term_count <= 2, "term count {}", report.term_count);
    let mut sum = tree.scale(AnyScalar::new_real(0.0)).expect("zero");
    for (_, terms) in output.regions() {
        for term in terms {
            sum = sum.add(term.data()).expect("sum");
        }
    }
    let dense = sum
        .to_dense()
        .expect("dense")
        .to_vec::<Complex64>()
        .expect("vector");
    assert!(
        norm_of(&dense) <= 1e-12 * report.reference_scale,
        "output norm {}",
        norm_of(&dense)
    );
}

#[test]
fn qft_subset_rejects_invalid_selections() {
    let r = 2;
    let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    let values = vec![Complex64::new(1.0, 0.0); 4];
    let preimage = target_of(mps(&sites, &values));
    let operator = quantics_fourier_operator(2, FourierOptions::default()).expect("fourier");

    // Wrong selection length.
    assert!(ReconstructionTarget::from_subset_operator(
        &preimage,
        &0,
        &operator,
        &[sites[0].clone()],
        &SubsetOperatorOptions::default(),
    )
    .is_err());

    // Repeated index.
    assert!(ReconstructionTarget::from_subset_operator(
        &preimage,
        &0,
        &operator,
        &[sites[0].clone(), sites[0].clone()],
        &SubsetOperatorOptions::default(),
    )
    .is_err());

    // Absent index.
    assert!(ReconstructionTarget::from_subset_operator(
        &preimage,
        &0,
        &operator,
        &[sites[0].clone(), DynIndex::new_dyn(2)],
        &SubsetOperatorOptions::default(),
    )
    .is_err());
}

#[test]
fn qft_subset_supports_two_selected_indices_on_one_node() {
    let a = DynIndex::new_dyn(2);
    let b = DynIndex::new_dyn(2);
    let c = DynIndex::new_dyn(2);
    let sites = [a.clone(), b.clone(), c.clone()];
    let values: Vec<Complex64> = (0..8)
        .map(|m| Complex64::new((m as f64 * 0.4).sin() + 1.0, 0.3 * m as f64))
        .collect();
    // One node owns bits `a` and `b`; the operator's two nodes are fused into it.
    let tree = regroup(
        &mps(&sites, &values),
        &[
            (0usize, vec![a.clone(), b.clone()]),
            (1usize, vec![c.clone()]),
        ],
    );
    let preimage = target_of(tree);

    let operator = quantics_fourier_operator(2, FourierOptions::default()).expect("fourier");
    let target = ReconstructionTarget::from_subset_operator(
        &preimage,
        &0,
        &operator,
        &[a.clone(), b.clone()],
        &SubsetOperatorOptions { unitary: true },
    )
    .expect("merged subset transform");

    let (indices, dense) = dense_of(&single_term_partition(&target));
    let expected = dft_oracle(&indices, &sites, &[a, b], &values);
    let error = max_error(&dense, &expected);
    assert!(error < TOL, "max error {error:e}");
}

#[test]
fn qft_subset_merges_selected_indices_that_share_a_spectator_node() {
    let a = DynIndex::new_dyn(2);
    let b = DynIndex::new_dyn(2);
    let spectator = DynIndex::new_dyn(2);
    let c = DynIndex::new_dyn(2);
    let sites = [a.clone(), b.clone(), spectator.clone(), c.clone()];
    let values: Vec<Complex64> = (0..16)
        .map(|m| Complex64::new(m as f64 - 2.0, (m as f64 * 0.7).cos()))
        .collect();
    let tree = regroup(
        &mps(&sites, &values),
        &[
            (0usize, vec![a.clone(), b.clone(), spectator.clone()]),
            (1usize, vec![c.clone()]),
        ],
    );
    let preimage = target_of(tree);

    let operator = quantics_fourier_operator(2, FourierOptions::default()).expect("fourier");
    let target = ReconstructionTarget::from_subset_operator(
        &preimage,
        &0,
        &operator,
        &[a.clone(), b.clone()],
        &SubsetOperatorOptions { unitary: true },
    )
    .expect("merged subset transform");

    let partition = single_term_partition(&target);
    let (indices, dense) = dense_of(&partition);
    let expected = dft_oracle(&indices, &sites, &[a, b], &values);
    let error = max_error(&dense, &expected);
    assert!(error < TOL, "max error {error:e}");

    // The spectator keeps its identity, dimension, and node assignment.
    let transformed = partition.to_treetn().expect("treetn");
    assert_eq!(transformed.node_count(), 2);
    assert!(transformed
        .site_space(&0)
        .is_some_and(|space| space.contains(&spectator)));
    assert!(transformed
        .site_space(&1)
        .is_some_and(|space| space.contains(&c)));
}

#[test]
fn qft_subset_rejects_selected_indices_on_a_disconnected_operator_group() {
    // Node 0 owns `a` and `c`, which are the operator's first and third nodes;
    // the group is threaded through another owner's node, so it cannot be fused.
    let a = DynIndex::new_dyn(2);
    let b = DynIndex::new_dyn(2);
    let c = DynIndex::new_dyn(2);
    let d = DynIndex::new_dyn(2);
    let bond = DynIndex::new_dyn(2);
    let left = IdxTensor::from_dense(
        vec![a.clone(), c.clone(), bond.clone()],
        vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0],
    )
    .expect("tensor");
    let right =
        IdxTensor::from_dense(vec![bond, b.clone(), d.clone()], vec![1.0; 8]).expect("tensor");
    let tree = TreeTN::from_tensors(vec![left, right], vec![0usize, 1]).expect("tree");
    let preimage = target_of(tree);

    let operator = quantics_fourier_operator(4, FourierOptions::default()).expect("fourier");
    let error = ReconstructionTarget::from_subset_operator(
        &preimage,
        &0,
        &operator,
        &[a, b, c, d],
        &SubsetOperatorOptions::default(),
    )
    .expect_err("a disconnected operator group cannot be fused");
    assert!(
        error.to_string().contains("connected group"),
        "unexpected error: {error}"
    );
}

#[test]
fn qft_subset_multi_patch_matches_dense_reference() {
    let r = 3;
    let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<Complex64> = (0..1usize << r)
        .map(|m| Complex64::new((m as f64 * 0.3).cos(), (m as f64 * 0.9).sin()))
        .collect();
    let tree = mps(&sites, &values);
    let preimage = partitioned_target(&tree, &sites[0]);

    let operator = quantics_fourier_operator(r, FourierOptions::default()).expect("fourier");
    let target = ReconstructionTarget::from_subset_operator(
        &preimage,
        &0,
        &operator,
        &sites,
        &SubsetOperatorOptions { unitary: true },
    )
    .expect("subset transform");
    let (reference_indices, reference) = applied_dense(&operator, &tree, &sites);
    assert!(
        (target.reference_scale() / norm_of(&reference) - 1.0).abs() < 1e-10,
        "reference norm {} vs dense {}",
        target.reference_scale(),
        norm_of(&reference)
    );

    let (indices, dense) = dense_of(&single_term_partition(&target));
    let expected = reorder(&reference, &reference_indices, &indices);
    let error = max_error(&dense, &expected);
    assert!(error < TOL, "max error {error:e}");
}

// ---------------------------------------------------------------------------
// Level-coupled merge-refine schedule
// ---------------------------------------------------------------------------

/// The projector fixing `sites` to the most-significant-first coordinate `leaf`.
fn input_leaf_projector(sites: &[DynIndex], leaf: usize) -> Projector {
    let pairs = sites
        .iter()
        .enumerate()
        .map(|(position, site)| (site.clone(), (leaf >> (sites.len() - 1 - position)) & 1));
    Projector::from_pairs(pairs).expect("projector")
}

/// Build the `2^depth` dyadic input leaves of `sites` as an immutable target.
fn dyadic_input_leaves(
    tree: &TreeTN<IdxTensor, usize>,
    sites: &[DynIndex],
) -> ReconstructionTarget {
    let full = SubDomainTreeTN::from_treetn(tree.clone()).expect("subdomain");
    let leaves = (0..1usize << sites.len())
        .map(|leaf| input_leaf_projector(sites, leaf))
        .map(|projector| {
            full.project(&projector)
                .expect("project")
                .expect("a dyadic leaf of a generic state is nonzero")
        })
        .collect::<Vec<_>>();
    ReconstructionTarget::from_partition(
        &PartitionedTreeTN::from_subdomains(leaves).expect("partition"),
        &mut CpuEngine::serial(),
    )
    .expect("target")
}

/// Bit `index` of a column-major dense `storage` position.
fn dense_bit(indices: &[DynIndex], storage: usize, index: &DynIndex) -> usize {
    let position = indices
        .iter()
        .position(|candidate| candidate == index)
        .unwrap_or_else(|| panic!("index {index:?} absent from the dense result"));
    (storage >> position) & 1
}

/// Zero every dense coordinate that `projector` does not select.
fn mask_by_projector(
    values: &[Complex64],
    indices: &[DynIndex],
    projector: &Projector,
) -> Vec<Complex64> {
    values
        .iter()
        .enumerate()
        .map(|(storage, value)| {
            let selected = projector
                .iter()
                .all(|(index, coordinate)| dense_bit(indices, storage, index) == *coordinate);
            if selected {
                *value
            } else {
                Complex64::new(0.0, 0.0)
            }
        })
        .collect()
}

/// Zero every most-significant-site-first input coordinate that `projector` does
/// not select.
fn mask_input_leaves(
    values: &[Complex64],
    sites: &[DynIndex],
    projector: &Projector,
) -> Vec<Complex64> {
    values
        .iter()
        .enumerate()
        .map(|(x, value)| {
            let selected = projector.iter().all(|(index, coordinate)| {
                let position = sites
                    .iter()
                    .position(|candidate| candidate == index)
                    .unwrap_or_else(|| panic!("site {index:?} absent from the input"));
                ((x >> (sites.len() - 1 - position)) & 1) == *coordinate
            });
            if selected {
                *value
            } else {
                Complex64::new(0.0, 0.0)
            }
        })
        .collect()
}

fn schedule_exact(
    preimage: &ReconstructionTarget,
    operator: &LinearOperator<IdxTensor, usize>,
    selection: &[DynIndex],
    output_depth: Option<usize>,
    max_work_items: usize,
) -> MergeRefineResult<usize> {
    schedule_merge_refine(
        preimage,
        &0,
        operator,
        selection,
        &SubsetOperatorOptions { unitary: true },
        ReconstructionTolerance {
            rtol: 1e-12,
            atol: 0.0,
        },
        &MergeRefineOptions {
            output_depth,
            max_work_items,
            ..Default::default()
        },
        &mut CpuEngine::serial(),
    )
    .expect("schedule")
}

#[test]
fn merge_refine_schedule_matches_every_intermediate_against_dense_oracles() {
    for r in [2usize, 3] {
        let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
        let values: Vec<Complex64> = (0..1usize << r)
            .map(|m| Complex64::new((m as f64 * 0.8).sin() + 1.0, (m as f64 * 0.5).cos()))
            .collect();
        let tree = mps(&sites, &values);
        let preimage = dyadic_input_leaves(&tree, &sites);
        let operator = quantics_fourier_operator(r, FourierOptions::default()).expect("fourier");
        let leaves = 1usize << r;

        for depth in 0..=r {
            let result = schedule_exact(&preimage, &operator, &sites, Some(depth), 4 * leaves);
            let report = result.report();
            assert_eq!(report.level_count, depth);
            assert_eq!(report.applied_operator_count, leaves);
            assert_eq!(report.additions, leaves * depth);
            assert_eq!(report.peak_work_items, leaves);
            assert_eq!(report.work_items_per_level, vec![leaves; depth + 1]);
            assert_eq!(report.error_bound, 0.0);

            // Every retained work item is one intermediate `P_B F P_A w`.
            let mut canonical: Option<Vec<DynIndex>> = None;
            let mut items = 0usize;
            for (input, output, term) in result.items() {
                items += 1;
                let dense = term.data().to_dense().expect("dense");
                let term_indices = dense.indices().to_vec();
                let term_values = dense.to_vec::<Complex64>().expect("vector");
                let indices = canonical.get_or_insert_with(|| term_indices.clone());
                let aligned = reorder(&term_values, &term_indices, indices);

                let masked_input = mask_input_leaves(&values, &sites, input);
                let expected = dft_oracle(indices, &sites, &sites, &masked_input);
                let expected = mask_by_projector(&expected, indices, output);
                let error = max_error(&aligned, &expected);
                assert!(error < TOL, "r = {r} depth = {depth}: max error {error:e}");
            }
            // Only the executed final level is retained.
            assert_eq!(items, leaves);

            if depth == r {
                // The fully refined trajectory is the strict partition of the
                // normalized DFT, one region per output coordinate.
                assert_eq!(report.region_count, leaves);
                assert_eq!(report.term_count, leaves);
                let partition = result.into_partition().expect("fully refined partition");
                let (indices, dense) = dense_of(&partition);
                let expected = dft_oracle(&indices, &sites, &sites, &values);
                let error = max_error(&dense, &expected);
                assert!(error < TOL, "r = {r}: max error {error:e}");
            } else if depth > 0 {
                // A partially refined level keeps one term per input region, so
                // the regions are a superposition and not a strict partition.
                assert_eq!(report.term_count, leaves);
                assert_eq!(report.region_count, 1usize << depth);
                assert!(result.into_partition().is_err());
            }
        }
    }
}

#[test]
fn merge_refine_schedule_refines_one_selected_coordinate_of_several() {
    // Only the first two sites are selected; the third is a spectator.
    let sites: Vec<DynIndex> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<Complex64> = (0..8)
        .map(|m| Complex64::new(m as f64 - 2.0, 0.5 * m as f64))
        .collect();
    let tree = mps(&sites, &values);
    let selected = [sites[0].clone(), sites[1].clone()];
    let preimage = dyadic_input_leaves(&tree, &selected);
    let operator = quantics_fourier_operator(2, FourierOptions::default()).expect("fourier");

    let result = schedule_exact(&preimage, &operator, &selected, None, 32);
    let report = result.report();
    assert_eq!(report.applied_operator_count, 4);
    assert_eq!(report.additions, 8);
    assert_eq!(report.work_items_per_level, vec![4, 4, 4]);
    assert_eq!(report.region_count, 4);

    // Every item is `P_B F P_A w` on the selected pair, with the spectator kept.
    let mut canonical: Option<Vec<DynIndex>> = None;
    for (input, output, term) in result.items() {
        let dense = term.data().to_dense().expect("dense");
        let term_indices = dense.indices().to_vec();
        let term_values = dense.to_vec::<Complex64>().expect("vector");
        let indices = canonical.get_or_insert_with(|| term_indices.clone());
        let aligned = reorder(&term_values, &term_indices, indices);

        let masked_input = mask_input_leaves(&values, &sites, input);
        let expected = dft_oracle(indices, &sites, &selected, &masked_input);
        let expected = mask_by_projector(&expected, indices, output);
        let error = max_error(&aligned, &expected);
        assert!(error < TOL, "max error {error:e}");
    }

    // Spectators keep their identity, dimension, and node assignment.
    let partition = result.into_partition().expect("partition");
    let transformed = partition.to_treetn().expect("treetn");
    assert_eq!(transformed.node_count(), 3);
    for node in tree.node_names() {
        assert_eq!(transformed.site_space(&node), tree.site_space(&node));
    }
}

#[test]
fn merge_refine_schedule_rejects_invalid_geometry() {
    let sites: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<Complex64> = (0..4)
        .map(|m| Complex64::new(m as f64 + 1.0, 0.0))
        .collect();
    let tree = mps(&sites, &values);
    let preimage = dyadic_input_leaves(&tree, &sites);
    let operator = quantics_fourier_operator(2, FourierOptions::default()).expect("fourier");

    // A selected index of dimension three is not dyadic.
    let ternary = DynIndex::new_dyn(3);
    let error = schedule_merge_refine(
        &preimage,
        &0,
        &operator,
        &[ternary],
        &SubsetOperatorOptions { unitary: true },
        ReconstructionTolerance::default(),
        &MergeRefineOptions::default(),
        &mut CpuEngine::serial(),
    )
    .expect_err("non-binary selection");
    assert!(error.to_string().contains("binary selected indices"));

    // The output depth cannot exceed the selection depth.
    let error = schedule_merge_refine(
        &preimage,
        &0,
        &operator,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        ReconstructionTolerance::default(),
        &MergeRefineOptions {
            output_depth: Some(3),
            max_work_items: 16,
            ..Default::default()
        },
        &mut CpuEngine::serial(),
    )
    .expect_err("output depth beyond the selection");
    assert!(error.to_string().contains("output_depth"));

    // The work limit must cover the input leaves.
    let error = schedule_merge_refine(
        &preimage,
        &0,
        &operator,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        ReconstructionTolerance::default(),
        &MergeRefineOptions {
            output_depth: None,
            max_work_items: 3,
            ..Default::default()
        },
        &mut CpuEngine::serial(),
    )
    .expect_err("work limit below the leaf count");
    assert!(error.to_string().contains("max_work_items"));

    assert_eq!(MergePolicy::default(), MergePolicy::Exact);

    // A preimage that misses one dyadic leaf is not a coverage contract.
    let full = SubDomainTreeTN::from_treetn(tree.clone()).expect("subdomain");
    let partial = full
        .project(&input_leaf_projector(&sites, 0))
        .expect("project")
        .expect("nonzero leaf");
    let incomplete = ReconstructionTarget::from_partition(
        &PartitionedTreeTN::from_subdomains(vec![partial]).expect("partition"),
        &mut CpuEngine::serial(),
    )
    .expect("target");
    let error = schedule_merge_refine(
        &incomplete,
        &0,
        &operator,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        ReconstructionTolerance::default(),
        &MergeRefineOptions::default(),
        &mut CpuEngine::serial(),
    )
    .expect_err("missing input leaf");
    assert!(error
        .to_string()
        .contains("cover every selected-coordinate"));

    // A patch that leaves *all* selected indices free is the whole input domain:
    // a valid one-leaf dyadic tree, so the schedule returns the complete transform
    // as a single item.
    let unrestricted = ReconstructionTarget::from_partition(
        &PartitionedTreeTN::from_subdomains(vec![full.clone()]).expect("partition"),
        &mut CpuEngine::serial(),
    )
    .expect("target");
    let result = schedule_merge_refine(
        &unrestricted,
        &0,
        &operator,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        ReconstructionTolerance {
            rtol: 1e-12,
            atol: 0.0,
        },
        &MergeRefineOptions::default(),
        &mut CpuEngine::serial(),
    )
    .expect("the whole domain is one leaf");
    assert_eq!(result.report().applied_operator_count, 1);
    assert_eq!(result.report().additions, 0);
    let (indices, dense) = dense_of_regions(&result);
    let expected = dft_oracle(&indices, &sites, &sites, &values);
    assert!(max_error(&dense, &expected) < TOL);

    // A prefix that skips a significant selected index is not a dyadic leaf.
    let skipped = SubDomainTreeTN::new(
        tree.clone(),
        Projector::from_pairs([(sites[1].clone(), 1)]).expect("projector"),
    )
    .expect("patch");
    let skipped = ReconstructionTarget::from_partition(
        &PartitionedTreeTN::from_subdomains(vec![skipped]).expect("partition"),
        &mut CpuEngine::serial(),
    )
    .expect("target");
    let error = schedule_merge_refine(
        &skipped,
        &0,
        &operator,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        ReconstructionTolerance::default(),
        &MergeRefineOptions::default(),
        &mut CpuEngine::serial(),
    )
    .expect_err("a non-contiguous prefix is not a dyadic leaf");
    assert!(error.to_string().contains("contiguous prefix"));
}

#[test]
fn merge_refine_schedule_checks_selected_coverage_in_each_spectator_cell() {
    let selected = DynIndex::new_dyn(2);
    let spectator = DynIndex::new_dyn(2);
    let values: Vec<Complex64> = (0..4)
        .map(|m| Complex64::new(m as f64 + 1.0, 0.0))
        .collect();
    let tree = mps(&[selected.clone(), spectator.clone()], &values);
    let full = SubDomainTreeTN::from_treetn(tree).expect("subdomain");
    let leaf = |selected_value: usize, spectator_value: usize| {
        let projector = Projector::from_pairs([
            (selected.clone(), selected_value),
            (spectator.clone(), spectator_value),
        ])
        .expect("projector");
        full.project(&projector)
            .expect("project")
            .expect("nonzero leaf")
    };
    // The two input leaves disagree on the spectator coordinate.
    let input =
        PartitionedTreeTN::from_subdomains(vec![leaf(0, 0), leaf(1, 1)]).expect("partition");
    let preimage =
        ReconstructionTarget::from_partition(&input, &mut CpuEngine::serial()).expect("target");
    let operator = one_site_matrix(&selected, [1.0, 0.0, 0.0, 1.0]);

    let error = schedule_merge_refine(
        &preimage,
        &0,
        &operator,
        std::slice::from_ref(&selected),
        &SubsetOperatorOptions { unitary: true },
        ReconstructionTolerance::default(),
        &MergeRefineOptions::default(),
        &mut CpuEngine::serial(),
    )
    .expect_err("each spectator cell is missing a selected leaf");
    assert!(error
        .to_string()
        .contains("cover every selected-coordinate"));
    let result = schedule_merge_refine(
        &preimage,
        &0,
        &operator,
        &[selected],
        &SubsetOperatorOptions { unitary: true },
        ReconstructionTolerance::default(),
        &MergeRefineOptions {
            coverage: CoverageContract::ZeroForMissingLeaves,
            ..Default::default()
        },
        &mut CpuEngine::serial(),
    )
    .unwrap();
    let (indices, values) = dense_of_regions(&result);
    let actual = IdxTensor::from_dense(indices, values).unwrap();
    let expected = input.to_treetn().unwrap().to_dense().unwrap();
    assert!(actual.sub(&expected).unwrap().maxabs().unwrap() < 1e-12);
    assert_eq!(result.report().error_bound, 0.0);
}

#[test]
fn merge_refine_schedule_keeps_shared_spectator_constraints() {
    let selected = DynIndex::new_dyn(2);
    let spectator = DynIndex::new_dyn(2);
    let values: Vec<Complex64> = (0..4)
        .map(|m| Complex64::new(1.0 + m as f64, 0.5 * m as f64))
        .collect();
    let tree = mps(&[selected.clone(), spectator.clone()], &values);
    let full = SubDomainTreeTN::from_treetn(tree).expect("subdomain");
    let leaf = |selected_value: usize| {
        let projector =
            Projector::from_pairs([(selected.clone(), selected_value), (spectator.clone(), 1)])
                .expect("projector");
        full.project(&projector)
            .expect("project")
            .expect("nonzero leaf")
    };
    let preimage = ReconstructionTarget::from_partition(
        &PartitionedTreeTN::from_subdomains(vec![leaf(0), leaf(1)]).expect("partition"),
        &mut CpuEngine::serial(),
    )
    .expect("target");
    let operator = one_site_matrix(&selected, [1.0, 0.0, 0.0, 1.0]);

    let result = schedule_exact(&preimage, &operator, &[selected], None, 8);
    let report = result.report();
    assert_eq!(report.applied_operator_count, 2);
    assert_eq!(report.additions, 2);
    assert_eq!(report.region_count, 2);
    // Each region keeps the shared spectator constraint.
    let partition = result.into_partition().expect("partition");
    for patch in partition.values() {
        assert_eq!(patch.projector().get(&spectator), Some(1));
    }
    // The identity is exact on the retained spectator-constrained leaves:
    // `values` is most-significant-selected-first, so the spectator bit is the
    // least significant one and only `values[1]` and `values[3]` survive.
    let expected: f64 = values
        .iter()
        .skip(1)
        .step_by(2)
        .map(|value| value.norm_sqr())
        .sum::<f64>()
        .sqrt();
    assert!((partition.norm().expect("norm") - expected).abs() < 1e-12);
}

#[test]
fn merge_refine_schedule_handles_exact_cancellation() {
    // The two input leaves are exact negatives under a rank-deficient operator
    // that adds them, so every transformed image and every merged sum is zero.
    let site = DynIndex::new_dyn(2);
    let values = vec![Complex64::new(1.0, 0.0), Complex64::new(-1.0, 0.0)];
    let tree = mps(std::slice::from_ref(&site), &values);
    let preimage = dyadic_input_leaves(&tree, std::slice::from_ref(&site));
    let operator = one_site_matrix(&site, [1.0, 1.0, 0.0, 0.0]);

    let result = schedule_exact(&preimage, &operator, &[site], None, 8);
    assert_eq!(result.report().applied_operator_count, 2);
    assert_eq!(result.report().additions, 2);
    for (_, _, term) in result.items() {
        assert!(term.norm().expect("norm") < 1e-12);
    }
    let partition = result.into_partition().expect("partition");
    assert!(partition.norm().expect("norm") < 1e-12);
}

/// Run the fully refined schedule with a soft rank goal and a relative tolerance.
fn schedule_rank_limited(
    preimage: &ReconstructionTarget,
    operator: &LinearOperator<IdxTensor, usize>,
    selection: &[DynIndex],
    rtol: f64,
    target_bond_dim: usize,
) -> MergeRefineResult<usize> {
    let leaves = 1usize << selection.len();
    schedule_merge_refine(
        preimage,
        &0,
        operator,
        selection,
        &SubsetOperatorOptions { unitary: true },
        ReconstructionTolerance { rtol, atol: 0.0 },
        &MergeRefineOptions {
            output_depth: None,
            max_work_items: 4 * leaves,
            merge_policy: MergePolicy::RankGoal(target_bond_dim.try_into().unwrap()),
            ..Default::default()
        },
        &mut CpuEngine::serial(),
    )
    .expect("schedule")
}

/// Dense value of a schedule result with all of its retained terms summed, in one
/// canonical index order. Adaptive results keep overlapping terms in one region,
/// so they are not always a strict partition.
fn dense_of_regions(result: &MergeRefineResult<usize>) -> (Vec<DynIndex>, Vec<Complex64>) {
    let mut canonical: Option<Vec<DynIndex>> = None;
    let mut total: Option<Vec<Complex64>> = None;
    for (_, terms) in result.regions() {
        for term in terms {
            let dense = term.data().to_dense().expect("dense");
            let term_indices = dense.indices().to_vec();
            let values = dense.to_vec::<Complex64>().expect("vector");
            match &canonical {
                None => {
                    canonical = Some(term_indices);
                    total = Some(values);
                }
                Some(indices) => {
                    let aligned = reorder(&values, &term_indices, indices);
                    let accumulator = total.as_mut().expect("accumulator");
                    for (target, value) in accumulator.iter_mut().zip(aligned) {
                        *target += value;
                    }
                }
            }
        }
    }
    (
        canonical.expect("at least one retained term"),
        total.expect("accumulator"),
    )
}

#[test]
fn merge_refine_schedule_truncates_within_the_global_allowance() {
    let r = 4usize;
    let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<Complex64> = (0..1usize << r)
        .map(|m| Complex64::new(1.0 + (m as f64).sin(), (m as f64).cos()))
        .collect();
    let tree = mps(&sites, &values);
    let preimage = dyadic_input_leaves(&tree, &sites);
    let operator = quantics_fourier_operator(r, FourierOptions::default()).expect("fourier");

    let limited = schedule_rank_limited(&preimage, &operator, &sites, 0.3, 2);
    let report = limited.report().clone();

    // Truncation happened and measured a residual that stayed inside the global
    // allowance. The soft goal decides splitting, not truncation: this region's
    // merged candidate already fits the goal, so the root stops and its later merges
    // truncate toward the allowance, which can retain a rank above the goal.
    assert!(report.compression_attempts > 0, "{report:?}");
    assert!(report.compressions > 0, "{report:?}");
    assert_eq!(report.stopped_regions, 1, "{report:?}");
    assert_eq!(report.region_count, 1, "{report:?}");
    assert!(
        report.max_transient_bond_dim > report.max_bond_dim,
        "transient {} retained {}",
        report.max_transient_bond_dim,
        report.max_bond_dim
    );
    assert!(report.error_bound > 0.0);
    assert!(report.error_bound <= report.absolute_tolerance);

    // The reported bound covers the deviation from the dense normalized DFT.
    let (indices, dense) = dense_of_regions(&limited);
    let expected = dft_oracle(&indices, &sites, &sites, &values);
    let oracle_error = max_error(&dense, &expected);
    assert!(
        oracle_error <= report.error_bound + 1e-12,
        "oracle residual {oracle_error:e} exceeds the bound {:e}",
        report.error_bound
    );
}

#[test]
fn merge_refine_schedule_zero_tolerance_keeps_the_exact_trajectory() {
    let r = 3usize;
    let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<Complex64> = (0..1usize << r)
        .map(|m| Complex64::new(m as f64 - 2.0, 0.5 * m as f64))
        .collect();
    let tree = mps(&sites, &values);
    let preimage = dyadic_input_leaves(&tree, &sites);
    let operator = quantics_fourier_operator(r, FourierOptions::default()).expect("fourier");

    let exact = schedule_exact(&preimage, &operator, &sites, None, 32);
    let limited = schedule_rank_limited(&preimage, &operator, &sites, 0.0, 1);
    let report = limited.report().clone();

    // A zero allowance leaves no budget, so every probe is rejected for free.
    assert!(report.compression_attempts > 0);
    assert_eq!(report.compressions, 0);
    assert_eq!(report.error_bound, 0.0);
    assert_eq!(report.absolute_tolerance, 0.0);
    // No truncation is affordable, so the merge policy keeps the operands as
    // separate terms; their ranks are at most the summed ranks of the exact run.
    assert!(report.max_bond_dim <= exact.report().max_bond_dim);

    let (indices, dense) = dense_of_regions(&limited);
    let (exact_indices, exact_dense) = dense_of(&exact.into_partition().expect("partition"));
    let exact_dense = reorder(&exact_dense, &exact_indices, &indices);
    assert!(max_error(&dense, &exact_dense) < 1e-12);
}

#[test]
fn merge_refine_schedule_keeps_exact_cancellation_with_a_rank_goal() {
    let site = DynIndex::new_dyn(2);
    let values = vec![Complex64::new(1.0, 0.0), Complex64::new(-1.0, 0.0)];
    let tree = mps(std::slice::from_ref(&site), &values);
    let preimage = dyadic_input_leaves(&tree, std::slice::from_ref(&site));
    let operator = one_site_matrix(&site, [1.0, 1.0, 0.0, 0.0]);

    let result = schedule_rank_limited(&preimage, &operator, &[site], 0.5, 1);
    let report = result.report();
    // Exact cancellation costs no accuracy budget. The stopped root keeps merging
    // its input siblings, so the cancelling pair is consolidated and dropped as a
    // zero contribution: the zero target has no retained region left.
    assert_eq!(report.error_bound, 0.0);
    assert_eq!(report.stopped_regions, 1);
    assert_eq!(report.term_count, 0);
    assert_eq!(report.region_count, 0);
    let partition = result.into_partition().expect("zero partition");
    assert!(partition.norm().expect("norm") < 1e-12);
}

#[test]
fn merge_refine_schedule_stops_at_the_root_when_the_merged_candidate_fits_the_goal() {
    let r = 3usize;
    let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<Complex64> = (0..1usize << r)
        .map(|m| {
            if m == 3 {
                Complex64::new(1.0, 0.0)
            } else {
                Complex64::new(0.0, 0.0)
            }
        })
        .collect();
    let tree = mps(&sites, &values);
    let preimage = dyadic_input_leaves(&tree, &sites);
    let operator = quantics_fourier_operator(r, FourierOptions::default()).expect("fourier");

    let result = schedule_rank_limited(&preimage, &operator, &sites, 1e-3, 1);
    let report = result.report().clone();

    // The candidate a stopped region keeps is the merged, unsplit plane wave, and
    // it already fits the goal at the first level. The decision compares that
    // candidate — not the pre-merge items — so the root stops without splitting and
    // without probing a child, instead of forcing the preset `2^r` output blocks.
    assert_eq!(report.refined_regions, 0, "{report:?}");
    assert_eq!(report.stopped_regions, 1, "{report:?}");
    assert_eq!(report.region_count, 1, "{report:?}");
    assert_eq!(report.term_count, 1, "{report:?}");
    assert!(report.region_count < 1usize << r);
    assert_eq!(report.max_bond_dim, 1);

    // The retained superposition is still the exact normalized DFT.
    let (indices, dense) = dense_of_regions(&result);
    let expected = dft_oracle(&indices, &sites, &sites, &values);
    let bound = report.error_bound;
    assert!(
        max_error(&dense, &expected) <= bound + 1e-12,
        "coordinate residual exceeds the bound {bound:e}"
    );
    let residual = l2_error(&dense, &expected);
    assert!(
        residual <= bound + 1e-12,
        "L2 residual {residual:e} exceeds the bound {bound:e}"
    );
}

#[test]
fn merge_refine_schedule_stops_above_the_goal_when_the_split_stores_more() {
    // The merged candidate exceeds the goal, so the children are probed; their
    // total stored parameters (two regions, each as large as the candidate) exceed
    // the candidate's, so the split is refused and the region stays above the soft
    // goal with one region instead of two.
    let r = 4usize;
    let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<Complex64> = (0..1usize << r)
        .map(|m| Complex64::new(1.0 + (m as f64 * 0.7).sin(), (m as f64 * 0.3).cos()))
        .collect();
    let tree = mps(&sites, &values);
    let preimage = dyadic_input_leaves(&tree, &sites);
    let operator = quantics_fourier_operator(r, FourierOptions::default()).expect("fourier");

    let result = schedule_rank_limited(&preimage, &operator, &sites, 1e-2, 1);
    let report = result.report().clone();

    assert_eq!(report.refined_regions, 0, "{report:?}");
    assert_eq!(report.stopped_regions, 1, "{report:?}");
    assert_eq!(report.region_count, 1, "{report:?}");
    // The soft goal decides splitting, not truncation: a refused split leaves the
    // region above the goal, and the work and term caps stay the backstop.
    assert!(report.max_bond_dim > 1, "{report:?}");
    assert!(
        report.error_bound <= report.absolute_tolerance,
        "{report:?}"
    );

    let (indices, dense) = dense_of_regions(&result);
    let expected = dft_oracle(&indices, &sites, &sites, &values);
    let residual = max_error(&dense, &expected);
    assert!(
        residual <= report.error_bound + 1e-12,
        "residual {residual:e} exceeds the bound {:e}",
        report.error_bound
    );
}

#[test]
fn merge_refine_schedule_without_a_goal_never_drops_a_small_contribution() {
    // A generous allowance must not let the no-goal trajectory drop the small
    // `0.01` leaves: without a rank goal nothing is truncated and the bound is zero.
    let sites: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let values = vec![
        Complex64::new(0.01, 0.0),
        Complex64::new(1.0, 0.0),
        Complex64::new(0.01, 0.0),
        Complex64::new(1.0, 0.0),
    ];
    let tree = mps(&sites, &values);
    let preimage = dyadic_input_leaves(&tree, &sites);
    let operator = identity_plus_scaled_x_tensor(&sites, 0.0);

    let result = schedule_merge_refine(
        &preimage,
        &0,
        &operator,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        ReconstructionTolerance {
            rtol: 0.0,
            atol: 1.0,
        },
        &MergeRefineOptions {
            output_depth: None,
            max_work_items: 8,
            ..Default::default()
        },
        &mut CpuEngine::serial(),
    )
    .expect("schedule");
    let report = result.report().clone();
    assert_eq!(report.error_bound, 0.0, "{report:?}");
    assert_eq!(report.dropped_terms, 0, "{report:?}");
    let (indices, dense) = dense_of_regions(&result);
    let (reference_indices, reference) = applied_dense(&operator, &tree, &sites);
    let reference = reorder(&reference, &reference_indices, &indices);
    assert!(max_error(&dense, &reference) < 1e-12);
}

#[test]
fn merge_refine_schedule_keeps_merging_a_region_below_the_rank_goal() {
    // Eight rank-one input leaves under an identity-like operator: the root region
    // is already below the goal at level 0, so it never refines. It must still
    // consolidate its input siblings on every later level instead of freezing at
    // one term per leaf (the `regions 1, terms 8` adaptive-stop failure mode).
    let r = 3usize;
    let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<Complex64> = (0..1usize << r)
        .map(|m| Complex64::new(1.0 + (m as f64 * 0.3).sin(), (m as f64 * 0.7).cos()))
        .collect();
    let tree = mps(&sites, &values);
    let preimage = dyadic_input_leaves(&tree, &sites);
    let operator = identity_plus_scaled_x_tensor(&sites, 0.0);

    let result = schedule_rank_limited(&preimage, &operator, &sites, 1e-12, 32);
    let report = result.report().clone();
    assert_eq!(report.refined_regions, 0, "{report:?}");
    assert_eq!(report.stopped_regions, 1, "{report:?}");
    assert_eq!(report.region_count, 1, "{report:?}");
    assert_eq!(
        report.term_count, 1,
        "a stopped region must still merge its input siblings: {report:?}"
    );
    assert!(
        report.error_bound <= report.absolute_tolerance,
        "bound {:e} exceeds the allowance {:e}",
        report.error_bound,
        report.absolute_tolerance
    );
    // Merging happened on the three later levels, not only in the discarded probe.
    assert_eq!(report.work_items_per_level, vec![8, 4, 2, 1], "{report:?}");

    // The consolidated superposition is the exact trajectory and the dense image.
    let (indices, dense) = dense_of_regions(&result);
    let exact = schedule_exact(&preimage, &operator, &sites, None, 64);
    let (exact_indices, exact_dense) = dense_of(&exact.into_partition().expect("partition"));
    let exact_dense = reorder(&exact_dense, &exact_indices, &indices);
    let deviation = max_error(&dense, &exact_dense);
    assert!(
        deviation <= report.error_bound + 1e-12,
        "deviation {deviation:e} exceeds the bound {:e}",
        report.error_bound
    );
    let (reference_indices, reference) = applied_dense(&operator, &tree, &sites);
    let reference = reorder(&reference, &reference_indices, &indices);
    assert!(max_error(&dense, &reference) < 1e-12);
}

#[test]
fn merge_refine_schedule_multi_term_merges_stay_within_the_allowance() {
    // A tight rank goal with a rank-additive input keeps both operands of a merge
    // as separate terms, so a level makes more share-sized charges than it has
    // live items. The per-charge allocation must keep the measured bound inside
    // the allowance without relying on the final clamp.
    let r = 3usize;
    let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<Complex64> = (0..1usize << r)
        .map(|m| Complex64::new(1.0 + (m as f64).sin(), (m as f64).cos()))
        .collect();
    let tree = mps(&sites, &values);
    let preimage = dyadic_input_leaves(&tree, &sites);
    let operator = identity_plus_scaled_x_tensor(&sites, 0.0);

    let result = schedule_rank_limited(&preimage, &operator, &sites, 0.25, 1);
    let report = result.report().clone();
    assert!(
        report.term_count > report.region_count,
        "the case must retain multi-term regions: {report:?}"
    );
    assert!(report.error_bound > 0.0, "{report:?}");
    assert!(
        report.error_bound <= report.absolute_tolerance,
        "bound {:e} exceeds the allowance {:e}",
        report.error_bound,
        report.absolute_tolerance
    );

    // The reported bound covers the deviation from the exact trajectory.
    let exact = schedule_exact(&preimage, &operator, &sites, None, 32);
    let (indices, dense) = dense_of_regions(&result);
    let (exact_indices, exact_dense) = dense_of(&exact.into_partition().expect("partition"));
    let exact_dense = reorder(&exact_dense, &exact_indices, &indices);
    let deviation = max_error(&dense, &exact_dense);
    assert!(
        deviation <= report.error_bound + 1e-12,
        "deviation {deviation:e} exceeds the bound {:e}",
        report.error_bound
    );
}

#[test]
fn merge_refine_schedule_rejects_a_term_budget_it_cannot_keep() {
    let r = 2usize;
    let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<Complex64> = (0..1usize << r)
        .map(|m| Complex64::new(m as f64 + 1.0, 0.0))
        .collect();
    let tree = mps(&sites, &values);
    let preimage = dyadic_input_leaves(&tree, &sites);
    let operator = quantics_fourier_operator(r, FourierOptions::default()).expect("fourier");

    // Four input leaves cannot be represented within a two-term budget.
    let error = schedule_merge_refine(
        &preimage,
        &0,
        &operator,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        ReconstructionTolerance {
            rtol: 1e-3,
            atol: 0.0,
        },
        &MergeRefineOptions {
            output_depth: None,
            max_work_items: 16,
            merge_policy: MergePolicy::RankGoal(1_usize.try_into().unwrap()),
            max_terms: 2,
            ..Default::default()
        },
        &mut CpuEngine::serial(),
    )
    .expect_err("two terms cannot hold four leaves");
    assert!(matches!(
        error,
        PartitionedTreeTNError::ResourceLimit {
            limit: "max_terms",
            ..
        }
    ));
    assert!(error.to_string().contains("max_terms"));
}

/// Schedule with truncating application options and a relative tolerance.
fn schedule_with_application(
    preimage: &ReconstructionTarget,
    operator: &LinearOperator<IdxTensor, usize>,
    selection: &[DynIndex],
    rtol: f64,
    apply_options: ApplyOptions<usize>,
) -> Result<MergeRefineResult<usize>, PartitionedTreeTNError> {
    let leaves = 1usize << selection.len();
    schedule_merge_refine(
        preimage,
        &0,
        operator,
        selection,
        &SubsetOperatorOptions { unitary: true },
        ReconstructionTolerance { rtol, atol: 0.0 },
        &MergeRefineOptions {
            output_depth: None,
            max_work_items: 4 * leaves,
            application: OperatorApplication::Measured(apply_options),
            ..Default::default()
        },
        &mut CpuEngine::serial(),
    )
}

/// `I^⊗r + scale · X^⊗r` as an `r`-node MPO of bond dimension two.
///
/// Its image of a dyadic input leaf is a rank-two superposition
/// (`|0...0> + scale · |1...1>`), so truncating the application to bond dimension
/// one has a measurable effect whose size `scale` controls, unlike a Fourier
/// operator whose leaf images are already low rank.
fn identity_plus_scaled_x_tensor(
    sites: &[DynIndex],
    scale: f64,
) -> LinearOperator<IdxTensor, usize> {
    let r = sites.len();
    let inputs: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    let outputs: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    let bonds: Vec<DynIndex> = (1..r).map(|_| DynIndex::new_dyn(2)).collect();
    let mut tensors = Vec::new();
    for i in 0..r {
        let mut indices: Vec<DynIndex> = Vec::new();
        if i > 0 {
            indices.push(bonds[i - 1].clone());
        }
        indices.push(inputs[i].clone());
        indices.push(outputs[i].clone());
        if i + 1 < r {
            indices.push(bonds[i].clone());
        }
        let dims: Vec<usize> = indices.iter().map(|index| index.dim).collect();
        let size: usize = dims.iter().product();
        let mut data = vec![Complex64::new(0.0, 0.0); size];
        for (linear, slot) in data.iter_mut().enumerate() {
            let mut coordinate = vec![0usize; indices.len()];
            let mut remainder = linear;
            for (position, dim) in dims.iter().enumerate() {
                coordinate[position] = remainder % dim;
                remainder /= dim;
            }
            // The bond selects the identity (block 0) or the scaled X (block 1).
            let (block, input, output) = if i == 0 {
                (coordinate[2], coordinate[0], coordinate[1])
            } else {
                (coordinate[0], coordinate[1], coordinate[2])
            };
            let kept = if block == 0 {
                input == output
            } else {
                input + output == 1
            };
            if kept {
                *slot = Complex64::new(if block == 0 { 1.0 } else { scale }, 0.0);
            }
        }
        tensors.push(IdxTensor::from_dense(indices, data).expect("tensor"));
    }
    let mpo = TreeTN::from_tensors(tensors, (0..r).collect()).expect("mpo");
    let mut input_mapping = HashMap::new();
    let mut output_mapping = HashMap::new();
    for i in 0..r {
        input_mapping.insert(
            i,
            IndexMapping {
                true_index: sites[i].clone(),
                internal_index: inputs[i].clone(),
            },
        );
        output_mapping.insert(
            i,
            IndexMapping {
                true_index: sites[i].clone(),
                internal_index: outputs[i].clone(),
            },
        );
    }
    LinearOperator::new(mpo, input_mapping, output_mapping)
}

#[test]
fn merge_refine_schedule_charges_a_truncating_application_to_the_bound() {
    let sites: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<Complex64> = (0..4)
        .map(|m| Complex64::new(1.0 + (m as f64).sin(), (m as f64).cos()))
        .collect();
    let tree = mps(&sites, &values);
    let preimage = dyadic_input_leaves(&tree, &sites);
    // A small second term keeps the truncation error affordable at `rtol = 0.5`.
    let operator = identity_plus_scaled_x_tensor(&sites, 0.1);

    // Truncating each application to bond dimension one removes a real part of
    // every leaf image, which the schedule must charge before any compression.
    let result = schedule_with_application(
        &preimage,
        &operator,
        &sites,
        0.5,
        ApplyOptions::zipup().with_max_bond_dim(1),
    )
    .expect("approximate application");
    let report = result.report().clone();
    assert!(report.error_bound > 1e-6, "bound {:e}", report.error_bound);
    assert!(report.error_bound <= report.absolute_tolerance);

    // The bound covers the deviation from the exact trajectory.
    let exact = schedule_exact(&preimage, &operator, &sites, None, 16);
    let (indices, dense) = dense_of_regions(&result);
    let (exact_indices, exact_dense) = dense_of(&exact.into_partition().expect("partition"));
    let exact_dense = reorder(&exact_dense, &exact_indices, &indices);
    let deviation = max_error(&dense, &exact_dense);
    assert!(
        deviation <= report.error_bound + 1e-12,
        "deviation {deviation:e} exceeds the bound {:e}",
        report.error_bound
    );
}

#[test]
fn spectator_splits_charge_each_original_application_error_once() {
    let sites: Vec<_> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<_> = (0..8)
        .map(|m| Complex64::new(1.0 + (m as f64).sin(), (m as f64).cos()))
        .collect();
    let tree = mps(&sites, &values);
    let partition = PartitionedTreeTN::from_subdomains(
        [
            vec![(sites[0].clone(), 0), (sites[1].clone(), 0)],
            vec![(sites[0].clone(), 0), (sites[1].clone(), 1)],
            vec![(sites[0].clone(), 1)],
        ]
        .into_iter()
        .map(|pairs| {
            SubDomainTreeTN::new(tree.clone(), Projector::from_pairs(pairs).unwrap()).unwrap()
        })
        .collect(),
    )
    .unwrap();
    let preimage =
        ReconstructionTarget::from_partition(&partition, &mut CpuEngine::serial()).unwrap();
    let selection = [sites[0].clone(), sites[2].clone()];
    let operator = identity_plus_scaled_x_tensor(&selection, 0.1)
        .rename_nodes(&[(0, 0), (1, 2)])
        .unwrap();
    let inputs: Vec<_> = selection
        .iter()
        .enumerate()
        .map(|(j, index)| {
            (
                operator
                    .get_input_mapping(&(2 * j))
                    .unwrap()
                    .true_index
                    .clone(),
                index.clone(),
            )
        })
        .collect();
    let outputs: Vec<_> = selection
        .iter()
        .enumerate()
        .map(|(j, index)| {
            (
                operator
                    .get_output_mapping(&(2 * j))
                    .unwrap()
                    .true_index
                    .clone(),
                index.clone(),
            )
        })
        .collect();
    let approximate = ApplyOptions::zipup().with_max_bond_dim(1);
    // The scheduler measures each leaf with the session kernels, whose Zip-up
    // keeps the spectator identity out of its QR sweep; the reference uses the
    // same kernels.
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let mut application_error = 0.0;
    for patch in partition.values() {
        let exact = apply_linear_operator_to_indices_on_session(
            &operator,
            patch.data(),
            &inputs,
            &outputs,
            ApplyOptions {
                center: Some(1),
                svd_policy: Some(tensor4all_core::SvdTruncationPolicy::new(0.0)),
                ..ApplyOptions::zipup()
            },
            &mut session,
        )
        .unwrap();
        let rounded = apply_linear_operator_to_indices_on_session(
            &operator,
            patch.data(),
            &inputs,
            &outputs,
            approximate.clone(),
            &mut session,
        )
        .unwrap();
        application_error += exact.axpby(1.0, &rounded, -1.0).unwrap().norm().unwrap();
    }
    assert!(application_error > 1e-6);
    let (expected_indices, expected) = applied_dense(&operator, &tree, &selection);
    for depth in 0..=2 {
        let result = schedule_merge_refine(
            &preimage,
            &0,
            &operator,
            &selection,
            &SubsetOperatorOptions { unitary: true },
            ReconstructionTolerance {
                rtol: 0.5,
                atol: 0.0,
            },
            &MergeRefineOptions {
                output_depth: Some(depth),
                application: OperatorApplication::Measured(approximate.clone()),
                ..Default::default()
            },
            &mut CpuEngine::serial(),
        )
        .unwrap();
        let report = result.report();
        assert_eq!(report.applied_operator_count, 3);
        assert_eq!(report.work_items_per_level[0], 4);
        assert!((report.error_bound - application_error).abs() < 1e-12);
        assert!(report.error_bound <= report.absolute_tolerance);
        let (indices, actual) = dense_of_regions(&result);
        let oracle = IdxTensor::from_dense(expected_indices.clone(), expected.clone()).unwrap();
        let actual = IdxTensor::from_dense(indices, actual).unwrap();
        assert!(actual.sub(&oracle).unwrap().norm().unwrap() <= report.error_bound + 1e-12);
    }
}

#[test]
fn merge_refine_schedule_rejects_an_unaffordable_application_error() {
    let sites: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<Complex64> = (0..4)
        .map(|m| Complex64::new(1.0 + m as f64, 0.5 * m as f64))
        .collect();
    let tree = mps(&sites, &values);
    let preimage = dyadic_input_leaves(&tree, &sites);
    let operator = identity_plus_scaled_x_tensor(&sites, 0.1);

    // A bond-dimension-one application cannot fit a near-exact tolerance.
    let error = schedule_with_application(
        &preimage,
        &operator,
        &sites,
        1e-12,
        ApplyOptions::zipup().with_max_bond_dim(1),
    )
    .expect_err("the application error exceeds the allowance");
    assert!(
        error.to_string().contains("application error"),
        "unexpected error: {error}"
    );
}

/// The dyadic input leaves of `sites` whose coordinate set is listed in `keep`.
fn sparse_input_leaves(
    tree: &TreeTN<IdxTensor, usize>,
    sites: &[DynIndex],
    keep: &[usize],
) -> ReconstructionTarget {
    let full = SubDomainTreeTN::from_treetn(tree.clone()).expect("subdomain");
    let leaves = keep
        .iter()
        .map(|leaf| {
            full.project(&input_leaf_projector(sites, *leaf))
                .expect("project")
                .expect("nonzero leaf")
        })
        .collect::<Vec<_>>();
    ReconstructionTarget::from_partition(
        &PartitionedTreeTN::from_subdomains(leaves).expect("partition"),
        &mut CpuEngine::serial(),
    )
    .expect("target")
}

#[test]
fn merge_refine_schedule_accepts_sparse_leaves_only_under_an_explicit_contract() {
    let r = 2usize;
    let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    // The leaf at coordinate one is zero in this state, so omitting it must not
    // change the result under the zero-for-missing contract.
    let values: Vec<Complex64> = vec![
        Complex64::new(1.0, 0.5),
        Complex64::new(0.0, 0.0),
        Complex64::new(-2.0, 1.0),
        Complex64::new(0.5, -0.5),
    ];
    let tree = mps(&sites, &values);
    let complete = dyadic_input_leaves(&tree, &sites);
    let sparse = sparse_input_leaves(&tree, &sites, &[0, 2, 3]);
    let operator = quantics_fourier_operator(r, FourierOptions::default()).expect("fourier");
    let tolerance = ReconstructionTolerance {
        rtol: 1e-12,
        atol: 0.0,
    };

    // The default contract rejects the sparse preimage.
    let error = schedule_merge_refine(
        &sparse,
        &0,
        &operator,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        tolerance,
        &MergeRefineOptions {
            coverage: CoverageContract::Complete,
            ..Default::default()
        },
        &mut CpuEngine::serial(),
    )
    .expect_err("the default contract requires every leaf");
    assert!(error
        .to_string()
        .contains("cover every selected-coordinate assignment"));

    // With the explicit contract the omitted leaf contributes exactly zero, so
    // the sparse run matches the complete one.
    let sparse_result = schedule_merge_refine(
        &sparse,
        &0,
        &operator,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        tolerance,
        &MergeRefineOptions {
            coverage: CoverageContract::ZeroForMissingLeaves,
            ..Default::default()
        },
        &mut CpuEngine::serial(),
    )
    .expect("sparse coverage");
    let complete_result = schedule_exact(&complete, &operator, &sites, None, 32);

    let (indices, sparse_dense) = dense_of_regions(&sparse_result);
    let (complete_indices, complete_dense) =
        dense_of(&complete_result.into_partition().expect("partition"));
    let complete_dense = reorder(&complete_dense, &complete_indices, &indices);
    assert!(max_error(&sparse_dense, &complete_dense) < 1e-12);
    assert_eq!(sparse_result.report().applied_operator_count, 3);
    assert_eq!(sparse_result.report().error_bound, 0.0);
}

#[test]
fn merge_refine_schedule_accepts_an_empty_preimage_under_the_zero_contract() {
    let r = 2usize;
    let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    let empty = ReconstructionTarget::from_partition(
        &PartitionedTreeTN::<usize>::new(),
        &mut CpuEngine::serial(),
    )
    .expect("empty target");
    let operator = quantics_fourier_operator(r, FourierOptions::default()).expect("fourier");

    let result = schedule_merge_refine(
        &empty,
        &0,
        &operator,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        ReconstructionTolerance::default(),
        &MergeRefineOptions {
            coverage: CoverageContract::ZeroForMissingLeaves,
            ..Default::default()
        },
        &mut CpuEngine::serial(),
    )
    .expect("an empty preimage is the zero target");
    let report = result.report();
    assert_eq!(report.applied_operator_count, 0);
    assert_eq!(report.region_count, 0);
    assert_eq!(report.error_bound, 0.0);
    assert_eq!(report.reference_scale, 0.0);
    assert!(result.into_partition().expect("partition").is_empty());
}

/// The projector fixing the first `depth` of `sites` to `prefix`.
fn prefix_projector(sites: &[DynIndex], depth: usize, prefix: usize) -> Projector {
    let pairs = sites
        .iter()
        .take(depth)
        .enumerate()
        .map(|(position, site)| (site.clone(), (prefix >> (depth - 1 - position)) & 1));
    Projector::from_pairs(pairs).expect("projector")
}

/// A target built from explicit prefix projectors on `sites`.
fn leaf_target(
    tree: &TreeTN<IdxTensor, usize>,
    projectors: Vec<Projector>,
) -> ReconstructionTarget {
    let full = SubDomainTreeTN::from_treetn(tree.clone()).expect("subdomain");
    let leaves = projectors
        .into_iter()
        .map(|projector| {
            full.project(&projector)
                .expect("project")
                .expect("nonzero leaf")
        })
        .collect::<Vec<_>>();
    ReconstructionTarget::from_partition(
        &PartitionedTreeTN::from_subdomains(leaves).expect("partition"),
        &mut CpuEngine::serial(),
    )
    .expect("target")
}

/// The asymmetric three-bit tree `{0, 10, 110, 111}`, whose leaves have unequal
/// depths and together cover the whole input domain.
fn asymmetric_leaves(tree: &TreeTN<IdxTensor, usize>, sites: &[DynIndex]) -> ReconstructionTarget {
    leaf_target(
        tree,
        vec![
            prefix_projector(sites, 1, 0),
            prefix_projector(sites, 2, 2),
            prefix_projector(sites, 3, 6),
            prefix_projector(sites, 3, 7),
        ],
    )
}

#[test]
fn merge_refine_schedule_merges_an_asymmetric_dyadic_input_tree() {
    let r = 3usize;
    let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<Complex64> = (0..1usize << r)
        .map(|m| Complex64::new(1.0 + (m as f64 * 0.7).sin(), (m as f64 * 0.3).cos()))
        .collect();
    let tree = mps(&sites, &values);
    let preimage = asymmetric_leaves(&tree, &sites);
    let operator = quantics_fourier_operator(r, FourierOptions::default()).expect("fourier");

    // Four leaves and one depth per level. Each refined region keeps its own copy
    // of the unmerged prefixes, so the additions repeat per region (2 + 4 + 8) and
    // the live item count grows instead of staying at the leaf count.
    let result = schedule_exact(&preimage, &operator, &sites, None, 32);
    let report = result.report().clone();
    assert_eq!(report.applied_operator_count, 4);
    assert_eq!(report.additions, 14);
    assert_eq!(report.work_items_per_level, vec![4, 6, 8, 8]);
    assert_eq!(report.peak_work_items, 8);
    assert_eq!(report.error_bound, 0.0);

    // The leaves partition the domain, so the merged result is the whole DFT.
    let (indices, dense) = dense_of_regions(&result);
    let expected = dft_oracle(&indices, &sites, &sites, &values);
    let residual = max_error(&dense, &expected);
    assert!(residual < TOL, "residual {residual:e}");

    // Fully merged, so every output region holds one term.
    assert_eq!(report.region_count, 1usize << r);
    let partition = result.into_partition().expect("partition");
    let (partition_indices, partition_dense) = dense_of(&partition);
    let expected = dft_oracle(&partition_indices, &sites, &sites, &values);
    assert!(max_error(&partition_dense, &expected) < TOL);
}

#[test]
fn merge_refine_schedule_handles_a_sparse_prefix_under_the_zero_contract() {
    let r = 3usize;
    let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<Complex64> = (0..1usize << r)
        .map(|m| Complex64::new(1.0 + m as f64, 0.5 * m as f64))
        .collect();
    let tree = mps(&sites, &values);
    // Only the `k1 = 0` half of the input is present.
    let half = prefix_projector(&sites, 1, 0);
    let preimage = leaf_target(&tree, vec![half.clone()]);
    let operator = quantics_fourier_operator(r, FourierOptions::default()).expect("fourier");
    let tolerance = ReconstructionTolerance {
        rtol: 1e-12,
        atol: 0.0,
    };

    let error = schedule_merge_refine(
        &preimage,
        &0,
        &operator,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        tolerance,
        &MergeRefineOptions {
            coverage: CoverageContract::Complete,
            ..Default::default()
        },
        &mut CpuEngine::serial(),
    )
    .expect_err("half the domain does not cover the whole selection");
    assert!(error
        .to_string()
        .contains("cover every selected-coordinate assignment"));

    let result = schedule_merge_refine(
        &preimage,
        &0,
        &operator,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        tolerance,
        &MergeRefineOptions {
            coverage: CoverageContract::ZeroForMissingLeaves,
            ..Default::default()
        },
        &mut CpuEngine::serial(),
    )
    .expect("the missing half is an explicit zero");
    assert_eq!(result.report().applied_operator_count, 1);
    assert_eq!(result.report().additions, 0);

    // The present half transforms as if the rest of the input were zero.
    let masked = mask_input_leaves(&values, &sites, &half);
    let (indices, dense) = dense_of_regions(&result);
    let expected = dft_oracle(&indices, &sites, &sites, &masked);
    let residual = max_error(&dense, &expected);
    assert!(residual < TOL, "residual {residual:e}");
}

#[test]
fn merge_refine_schedule_enforces_the_work_limit_on_every_level() {
    let r = 3usize;
    let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<Complex64> = (0..1usize << r)
        .map(|m| Complex64::new(1.0 + m as f64, 0.0))
        .collect();
    let tree = mps(&sites, &values);
    let preimage = asymmetric_leaves(&tree, &sites);
    let operator = quantics_fourier_operator(r, FourierOptions::default()).expect("fourier");

    // The asymmetric tree starts with four leaves but holds six items after the
    // first level, so a limit of five must be reported, not silently exceeded.
    let error = schedule_merge_refine(
        &preimage,
        &0,
        &operator,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        ReconstructionTolerance::default(),
        &MergeRefineOptions {
            max_work_items: 5,
            ..Default::default()
        },
        &mut CpuEngine::serial(),
    )
    .expect_err("six live items exceed the limit of five");
    assert!(matches!(
        error,
        PartitionedTreeTNError::ResourceLimit {
            limit: "max_work_items",
            value: 6,
            ..
        }
    ));

    // A limit above the level peak accepts the same schedule.
    let result = schedule_exact(&preimage, &operator, &sites, None, 8);
    assert_eq!(result.report().peak_work_items, 8);
    assert_eq!(result.report().work_items_per_level, vec![4, 6, 8, 8]);
}

#[test]
fn merge_refine_schedule_drops_negligible_contributions_within_the_allowance() {
    let r = 3usize;
    let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    // The lower half of the domain carries a generic function and the upper half
    // is negligible, so merged contributions covering only the upper half are the
    // ones the global policy may drop.
    let values: Vec<Complex64> = (0..1usize << r)
        .map(|m| {
            if m < 1usize << (r - 1) {
                Complex64::new(1.0 + (m as f64 * 0.6).sin(), 0.3 * m as f64)
            } else {
                Complex64::new(1e-3 * (1.0 + m as f64), 0.0)
            }
        })
        .collect();
    let tree = mps(&sites, &values);
    let preimage = dyadic_input_leaves(&tree, &sites);
    let operator = quantics_fourier_operator(r, FourierOptions::default()).expect("fourier");
    let reference = schedule_exact(&preimage, &operator, &sites, None, 64);
    let (reference_indices, reference_dense) =
        dense_of(&reference.into_partition().expect("partition"));

    // A loose tolerance drops contributions whose measured norm fits their share.
    let loose = schedule_rank_limited(&preimage, &operator, &sites, 0.5, 2);
    let report = loose.report().clone();
    assert!(report.dropped_terms > 0, "{report:?}");
    assert!(report.dropped_error > 0.0);
    assert!(report.error_bound <= report.absolute_tolerance);
    let (indices, dense) = dense_of_regions(&loose);
    let reference_dense = reorder(&reference_dense, &reference_indices, &indices);
    let deviation = max_error(&dense, &reference_dense);
    assert!(
        deviation <= report.error_bound + 1e-12,
        "deviation {deviation:e} exceeds the bound {:e}",
        report.error_bound
    );

    // A near-exact tolerance cannot afford dropping.
    let tight = schedule_rank_limited(&preimage, &operator, &sites, 1e-12, 2);
    let tight_report = tight.report().clone();
    assert_eq!(tight_report.dropped_terms, 0);
    assert_eq!(tight_report.dropped_error, 0.0);
    let (tight_indices, tight_dense) = dense_of_regions(&tight);
    let reference_dense = reorder(&reference_dense, &reference_indices, &tight_indices);
    assert!(max_error(&tight_dense, &reference_dense) < 1e-10);
}

#[test]
fn merge_refine_schedule_bound_does_not_grow_with_the_level_count() {
    // One measured application error per leaf is confined to the region that
    // measured it, so the reported bound must not grow like `2^(levels/2)` as the
    // output is refined: before the component ledger it exceeded the true L2
    // deviation by 3.9x at two levels and 7.2x at three.
    for (r, max_ratio) in [(2usize, 3.0f64), (3, 4.0)] {
        let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
        let values: Vec<Complex64> = (0..1usize << r)
            .map(|m| Complex64::new(1.0 + (m as f64 * 0.7).sin(), 0.2 * m as f64))
            .collect();
        let tree = mps(&sites, &values);
        let preimage = dyadic_input_leaves(&tree, &sites);
        let operator = identity_plus_scaled_x_tensor(&sites, 0.1);

        let exact = schedule_exact(&preimage, &operator, &sites, None, 16);
        let (exact_indices, exact_dense) = dense_of(&exact.into_partition().expect("partition"));
        let approximate = schedule_with_application(
            &preimage,
            &operator,
            &sites,
            0.5,
            ApplyOptions::zipup().with_max_bond_dim(1),
        )
        .expect("approximate application");
        let report = approximate.report().clone();
        assert_eq!(report.level_count, r);
        assert!(report.error_bound > 0.0);

        let (indices, dense) = dense_of_regions(&approximate);
        let reference = reorder(&exact_dense, &exact_indices, &indices);
        let deviation = dense
            .iter()
            .zip(&reference)
            .map(|(a, b)| (*a - *b).norm_sqr())
            .sum::<f64>()
            .sqrt();
        assert!(
            deviation <= report.error_bound + 1e-12,
            "r = {r}: deviation {deviation:e} exceeds the bound {:e}",
            report.error_bound
        );
        let ratio = report.error_bound / deviation;
        assert!(
            ratio <= max_ratio,
            "r = {r}: bound {:.3e} is {ratio:.2}x the deviation {deviation:.3e}",
            report.error_bound
        );
    }
}

/// A one-dimensional Fourier transform whose operator nodes are `nodes`, bound to
/// the corresponding state indices.
fn axis_fourier_operator(nodes: &[usize], sites: &[DynIndex]) -> LinearOperator<IdxTensor, usize> {
    let renamed: Vec<(usize, usize)> = (0..nodes.len())
        .map(|position| (position, nodes[position]))
        .collect();
    let operator = quantics_fourier_operator(nodes.len(), FourierOptions::default())
        .expect("fourier")
        .rename_nodes(&renamed)
        .expect("rename");
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    for (node, site) in nodes.iter().zip(sites) {
        inputs.push((
            operator
                .get_input_mapping(node)
                .expect("input mapping")
                .true_index
                .clone(),
            site.clone(),
        ));
        outputs.push((
            operator
                .get_output_mapping(node)
                .expect("output mapping")
                .true_index
                .clone(),
            site.clone(),
        ));
    }
    bind_linear_operator_indices(&operator, &inputs, &outputs).expect("bind")
}

/// A chain network over `sites` with one node per site.
fn chain_target(sites: &[DynIndex]) -> SiteIndexNetwork<usize, DynIndex> {
    let mut target: SiteIndexNetwork<usize, DynIndex> = SiteIndexNetwork::new();
    for (node, site) in sites.iter().enumerate() {
        target.add_node(node, HashSet::new()).expect("target node");
        target
            .add_site_index(&node, site.clone())
            .expect("site index");
    }
    for node in 0..sites.len().saturating_sub(1) {
        target.add_edge(&node, &(node + 1)).expect("edge");
    }
    target
}

/// The product of the one-dimensional Fourier transforms of equal-length axis
/// blocks, composed into one operator over the whole chain.
fn chain_axis_fourier_operator(
    axis_lengths: &[usize],
    sites: &[DynIndex],
) -> LinearOperator<IdxTensor, usize> {
    assert_eq!(axis_lengths.iter().sum::<usize>(), sites.len());
    let mut blocks = Vec::with_capacity(axis_lengths.len());
    let mut start = 0usize;
    for &length in axis_lengths {
        blocks.push((
            length,
            axis_fourier_operator(
                &(start..start + length).collect::<Vec<_>>(),
                &sites[start..start + length],
            ),
        ));
        start += length;
    }
    // The exclusivity check compares one representative node per operator, so a
    // chain of three or more axes composes on its growing prefix instead of at
    // once; every prefix is itself a chain over the leading sites.
    let (length, mut composed) = blocks.remove(0);
    let mut covered = length;
    for (length, axis) in blocks {
        covered += length;
        composed = compose_exclusive_linear_operators(
            &chain_target(&sites[..covered]),
            &[&composed, &axis],
            &HashMap::new(),
        )
        .expect("composition");
    }
    composed
}

/// Dense value of the product transform, applied one axis block at a time, in one
/// canonical index order.
fn axis_product_dense(
    lengths: &[usize],
    sites: &[DynIndex],
    values: &[Complex64],
) -> (Vec<DynIndex>, Vec<Complex64>) {
    let mut tree = mps(sites, values);
    let mut start = 0usize;
    for &length in lengths {
        let nodes: Vec<usize> = (start..start + length).collect();
        let axis = axis_fourier_operator(&nodes, &sites[start..start + length]);
        tree = apply_linear_operator_to_indices(&axis, &tree, &[], &[], ApplyOptions::naive())
            .expect("reference apply");
        start += length;
    }
    let dense = tree.to_dense().expect("dense");
    (
        dense.indices().to_vec(),
        dense.to_vec::<Complex64>().expect("vector"),
    )
}

/// One coordinate group per axis block of the chain.
fn axis_groups(lengths: &[usize], sites: &[DynIndex]) -> Vec<CoordinateGroup> {
    let mut groups = Vec::with_capacity(lengths.len());
    let mut start = 0usize;
    for &length in lengths {
        groups.push(CoordinateGroup::new(sites[start..start + length].to_vec()));
        start += length;
    }
    groups
}

/// Fixed leading output bits per axis of every region, in region order.
fn axis_depths(result: &MergeRefineResult<usize>, groups: &[CoordinateGroup]) -> Vec<Vec<usize>> {
    result
        .regions()
        .map(|(projector, _)| {
            groups
                .iter()
                .map(|group| {
                    group
                        .outputs
                        .iter()
                        .take_while(|index| projector.get(index).is_some())
                        .count()
                })
                .collect()
        })
        .collect()
}

/// The product of two one-dimensional Fourier transforms, composed into one
/// operator over a four-node chain: axis `0` on `sites[0..2]`, axis `1` on
/// `sites[2..4]`.
fn two_axis_fourier_operator(sites: &[DynIndex]) -> LinearOperator<IdxTensor, usize> {
    chain_axis_fourier_operator(&[2, 2], sites)
}

/// An identity MPO with unit links, preserving every logical site. Its node
/// tensors are dense, or compact diagonals when `compact` is set.
fn chain_identity_operator(sites: &[DynIndex], compact: bool) -> LinearOperator<IdxTensor, usize> {
    let links: Vec<_> = (1..sites.len()).map(|_| DynIndex::new_dyn(1)).collect();
    let mut inputs = HashMap::new();
    let mut outputs = HashMap::new();
    let tensors = sites
        .iter()
        .enumerate()
        .map(|(node, site)| {
            let input = DynIndex::new_dyn(2);
            let output = DynIndex::new_dyn(2);
            let pair = vec![input.clone(), output.clone()];
            let mut tensor = if compact {
                IdxTensor::from_diag(pair, vec![1.0; 2]).unwrap()
            } else {
                IdxTensor::from_dense(pair, vec![1.0, 0.0, 0.0, 1.0]).unwrap()
            };
            for link in node
                .checked_sub(1)
                .and_then(|previous| links.get(previous))
                .into_iter()
                .chain(links.get(node))
            {
                let one = IdxTensor::from_dense(vec![link.clone()], vec![1.0]).unwrap();
                tensor = tensor4all_core::outer_product(&tensor, &one).unwrap();
            }
            inputs.insert(
                node,
                IndexMapping {
                    true_index: site.clone(),
                    internal_index: input,
                },
            );
            outputs.insert(
                node,
                IndexMapping {
                    true_index: site.clone(),
                    internal_index: output,
                },
            );
            tensor
        })
        .collect();
    LinearOperator::new(
        TreeTN::from_tensors(tensors, (0..sites.len()).collect()).unwrap(),
        inputs,
        outputs,
    )
}

#[test]
fn tolerance_schedule_selects_the_cheaper_axis_and_stops_the_other() {
    let sites: Vec<_> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    // Given site 2 the first two sites form a rank-one product. Given site 1,
    // sites 0 and 2 remain coupled: only the site-2 split reduces total storage.
    let a = [1.0, 1.0, 1.0, 2.0];
    let b = [1.0, 1.0, 1.0, 3.0];
    let values: Vec<_> = (0..8)
        .map(|m| {
            let (x, y, z) = ((m >> 2) & 1, (m >> 1) & 1, m & 1);
            Complex64::new(a[x + 2 * z] * b[y + 2 * z], 0.0)
        })
        .collect();
    let tree = mps(&sites, &values);
    let preimage = partitioned_target(&tree, &sites[0]);
    let groups = axis_groups(&[2, 1], &sites);
    let schedule = |operator| {
        schedule_merge_refine(
            &preimage,
            &0,
            &operator,
            &sites,
            &SubsetOperatorOptions { unitary: true },
            ReconstructionTolerance {
                rtol: 1e-10,
                atol: 0.0,
            },
            &MergeRefineOptions {
                merge_policy: MergePolicy::Tolerance,
                coordinate_groups: Some(groups.clone()),
                output_depth: Some(1),
                ..Default::default()
            },
            &mut CpuEngine::serial(),
        )
    };
    // The host session refuses compact operator tensors rather than silently
    // densifying them; only a uniform identity filling a spectator node is
    // applied in compact form.
    let refused = schedule(chain_identity_operator(&sites, true)).unwrap_err();
    assert!(
        format!("{refused:?}").contains("compact structured payload"),
        "{refused:?}"
    );
    let result = schedule(chain_identity_operator(&sites, false)).unwrap();
    assert_eq!(axis_depths(&result, &groups), vec![vec![0, 1]; 2]);
    assert_eq!(result.report().refined_regions, 1);
    assert_eq!(result.report().stopped_regions, 1);
    let mut fixed = Vec::new();
    for (projector, _) in result.regions() {
        assert_eq!(projector.get(&sites[0]), None);
        assert_eq!(projector.get(&sites[1]), None);
        fixed.push(projector.get(&sites[2]).unwrap());
    }
    fixed.sort_unstable();
    assert_eq!(fixed, vec![0, 1]);
    let expected = tree.to_dense().unwrap();
    let actual = result
        .into_partition()
        .unwrap()
        .to_treetn()
        .unwrap()
        .to_dense()
        .unwrap();
    assert!(actual.sub(&expected).unwrap().maxabs().unwrap() < TOL);
}

#[test]
fn merge_refine_schedule_transforms_two_coordinate_axes_in_one_level() {
    let sites: Vec<DynIndex> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<Complex64> = (0..16)
        .map(|m| Complex64::new(1.0 + (m as f64 * 0.4).sin(), 0.1 * m as f64))
        .collect();
    let tree = mps(&sites, &values);
    let preimage = dyadic_input_leaves(&tree, &sites);
    let operator = two_axis_fourier_operator(&sites);
    let groups = vec![
        CoordinateGroup::new(sites[0..2].to_vec()),
        CoordinateGroup::new(sites[2..4].to_vec()),
    ];

    // Reference: the two one-dimensional transforms applied in sequence.
    let mut reference = tree.clone();
    for (nodes, axis_sites) in [([0usize, 1], &sites[0..2]), ([2usize, 3], &sites[2..4])] {
        let axis = axis_fourier_operator(&nodes, axis_sites);
        reference =
            apply_linear_operator_to_indices(&axis, &reference, &[], &[], ApplyOptions::naive())
                .expect("reference apply");
    }
    let reference_dense = reference.to_dense().expect("dense");
    let reference_indices = reference_dense.indices().to_vec();
    let reference_values = reference_dense.to_vec::<Complex64>().expect("vector");

    // One level fixes the most significant frequency bit of each axis: with the
    // documented per-axis reversal those sit on the axes' last input indices, so a
    // two-axis level produces four output regions.
    let partial = schedule_merge_refine(
        &preimage,
        &0,
        &operator,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        ReconstructionTolerance {
            rtol: 1e-12,
            atol: 0.0,
        },
        &MergeRefineOptions {
            coordinate_groups: Some(groups.clone()),
            output_depth: Some(1),
            max_work_items: 64,
            ..Default::default()
        },
        &mut CpuEngine::serial(),
    )
    .expect("partial schedule");
    assert_eq!(partial.report().region_count, 4);
    assert_eq!(partial.report().work_items_per_level, vec![16, 16]);
    for (projector, _) in partial.regions() {
        assert!(projector.get(&sites[1]).is_some());
        assert!(projector.get(&sites[3]).is_some());
        assert!(projector.get(&sites[0]).is_none());
        assert!(projector.get(&sites[2]).is_none());
    }

    // The fully refined run reproduces the product transform as a strict partition.
    let full = schedule_merge_refine(
        &preimage,
        &0,
        &operator,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        ReconstructionTolerance {
            rtol: 1e-12,
            atol: 0.0,
        },
        &MergeRefineOptions {
            coordinate_groups: Some(groups),
            max_work_items: 64,
            ..Default::default()
        },
        &mut CpuEngine::serial(),
    )
    .expect("full schedule");
    assert_eq!(full.report().applied_operator_count, 16);
    assert_eq!(full.report().region_count, 16);
    assert_eq!(full.report().error_bound, 0.0);
    let partition = full.into_partition().expect("partition");
    let (indices, dense) = dense_of(&partition);
    let reference_values = reorder(&reference_values, &reference_indices, &indices);
    let error = max_error(&dense, &reference_values);
    assert!(error < TOL, "max error {error:e}");
}

/// The projector fixing the first `depth` output indices of one `CoordinateGroup`.
fn output_prefix_projector(group: &CoordinateGroup, depth: usize, prefix: usize) -> Projector {
    let pairs = group
        .outputs
        .iter()
        .take(depth)
        .enumerate()
        .map(|(position, index)| (index.clone(), (prefix >> (depth - 1 - position)) & 1));
    Projector::from_pairs(pairs).expect("projector")
}

/// The dense values of `region`'s single term, reordered to the index order of
/// `indices`.
fn region_dense(
    regions: &MergeRefineResult<usize>,
    region: &Projector,
    indices: &[DynIndex],
) -> Vec<Complex64> {
    let term = regions
        .regions()
        .find(|(output, _)| *output == region)
        .expect("the region must be present")
        .1[0]
        .data()
        .to_dense()
        .expect("dense");
    reorder(
        &term.to_vec::<Complex64>().expect("vector"),
        term.indices(),
        indices,
    )
}

#[test]
fn merge_refine_schedule_computes_only_the_selected_output_regions() {
    let r = 4usize;
    let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<Complex64> = (0..1usize << r)
        .map(|m| Complex64::new((m as f64 * 0.8).sin() + 1.0, (m as f64 * 0.5).cos()))
        .collect();
    let tree = mps(&sites, &values);
    let preimage = dyadic_input_leaves(&tree, &sites);
    let operator = quantics_fourier_operator(r, FourierOptions::default()).expect("fourier");
    let tolerance = ReconstructionTolerance {
        rtol: 1e-12,
        atol: 0.0,
    };

    // Unselected, the trajectory refines all 16 output coordinates and repeats the
    // 8 + 4 + 2 + 1 input merges for every child of every level.
    let all = schedule_exact(&preimage, &operator, &sites, None, 64);
    assert_eq!(all.report().additions, 64);
    assert_eq!(all.report().work_items_per_level, vec![16, 16, 16, 16, 16]);
    assert_eq!(all.report().region_count, 16);

    // The caller needs the one output coordinate with every bit zero, so one child
    // per level keeps one path and merges the input siblings along it once.
    let group = CoordinateGroup::new(sites.clone());
    let wanted = output_prefix_projector(&group, r, 0);
    let selected = schedule_merge_refine(
        &preimage,
        &0,
        &operator,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        tolerance,
        &MergeRefineOptions {
            output_regions: Some(vec![OutputRegion::new(r, 0)]),
            ..Default::default()
        },
        &mut CpuEngine::serial(),
    )
    .expect("selected schedule");
    let report = selected.report().clone();
    assert_eq!(report.applied_operator_count, 16);
    assert_eq!(report.additions, 15);
    assert_eq!(report.work_items_per_level, vec![16, 8, 4, 2, 1]);
    assert_eq!(report.region_count, 1);
    assert_eq!(report.term_count, 1);
    assert_eq!(report.error_bound, 0.0);
    // Coverage is reported apart from accuracy: one child is kept per level and
    // its sibling is never computed.
    assert_eq!(report.pruned_regions, r);
    assert_eq!(all.report().pruned_regions, 0);

    // The computed region is the same region, bit for bit, that the unselected
    // trajectory returns among its 16.
    let (indices, dense) = dense_of_regions(&selected);
    let unselected = region_dense(&all, &wanted, &indices);
    assert_eq!(
        max_error(&dense, &unselected),
        0.0,
        "the selected region must equal the unselected one"
    );
}

#[test]
fn merge_refine_schedule_rejects_an_invalid_output_selection() {
    let sites: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<Complex64> = (0..4)
        .map(|m| Complex64::new(1.0 + m as f64, 0.5 * m as f64))
        .collect();
    let tree = mps(&sites, &values);
    let preimage = dyadic_input_leaves(&tree, &sites);
    let operator = quantics_fourier_operator(2, FourierOptions::default()).expect("fourier");
    let tolerance = ReconstructionTolerance::default();
    let run = |output_regions| {
        schedule_merge_refine(
            &preimage,
            &0,
            &operator,
            &sites,
            &SubsetOperatorOptions { unitary: true },
            tolerance,
            &MergeRefineOptions {
                output_regions,
                ..Default::default()
            },
            &mut CpuEngine::serial(),
        )
    };

    // Naming no region asks for nothing, so it is rejected instead of returning an
    // empty result.
    let error = run(Some(Vec::new())).expect_err("an empty selection is invalid");
    assert!(error.to_string().contains("at least one region"));

    // A region deeper than its group has output indices names no prefix.
    let error = run(Some(vec![OutputRegion::new(3, 0)])).expect_err("too deep");
    assert!(error.to_string().contains("more bits"));

    // The prefix value must fit its depth.
    let error = run(Some(vec![OutputRegion::new(1, 2)])).expect_err("prefix too large");
    assert!(error.to_string().contains("smaller than 2^depth"));

    // One (depth, prefix) pair per coordinate group.
    let error =
        run(Some(vec![OutputRegion::per_axis([(1, 0), (1, 0)])])).expect_err("wrong axis count");
    assert!(error.to_string().contains("one (depth, prefix) pair"));
}

#[test]
fn merge_refine_schedule_selects_an_output_region_across_two_axes_with_sparse_input() {
    let sites: Vec<DynIndex> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<Complex64> = (0..16)
        .map(|m| Complex64::new(1.0 + (m as f64 * 0.4).sin(), 0.1 * m as f64))
        .collect();
    let tree = mps(&sites, &values);
    // Input leaf 7 is omitted and read as zero under the explicit contract.
    let keep: Vec<usize> = (0..16).filter(|leaf| *leaf != 7).collect();
    let preimage = sparse_input_leaves(&tree, &sites, &keep);
    let operator = two_axis_fourier_operator(&sites);
    let groups = vec![
        CoordinateGroup::new(sites[0..2].to_vec()),
        CoordinateGroup::new(sites[2..4].to_vec()),
    ];
    let tolerance = ReconstructionTolerance {
        rtol: 1e-12,
        atol: 0.0,
    };
    let run = |output_regions| {
        schedule_merge_refine(
            &preimage,
            &0,
            &operator,
            &sites,
            &SubsetOperatorOptions { unitary: true },
            tolerance,
            &MergeRefineOptions {
                coordinate_groups: Some(groups.clone()),
                coverage: CoverageContract::ZeroForMissingLeaves,
                max_work_items: 64,
                output_regions,
                ..Default::default()
            },
            &mut CpuEngine::serial(),
        )
    };

    // One output coordinate of the product grid, so a two-axis level keeps one of
    // its four children.
    let wanted = output_prefix_projector(&groups[0], 2, 0b10)
        .intersection(&output_prefix_projector(&groups[1], 2, 0b01))
        .expect("the two axis regions fix disjoint indices");
    let selected =
        run(Some(vec![OutputRegion::per_axis([(2, 0b10), (2, 0b01)])])).expect("selected schedule");
    let all = run(None).expect("unselected schedule");
    assert_eq!(all.report().region_count, 16);
    assert_eq!(selected.report().region_count, 1);
    assert_eq!(selected.report().applied_operator_count, 15);
    assert_eq!(selected.report().error_bound, 0.0);
    // Two axes advance together: 3 of 4 children are cut at each of the 2 levels.
    assert_eq!(selected.report().pruned_regions, 6);
    assert_eq!(all.report().pruned_regions, 0);
    assert!(
        selected.report().additions < all.report().additions,
        "a selection must skip work: {} is not below {}",
        selected.report().additions,
        all.report().additions
    );

    // The selected region matches the same region of the unselected run exactly.
    let (indices, dense) = dense_of_regions(&selected);
    let unselected = region_dense(&all, &wanted, &indices);
    assert_eq!(max_error(&dense, &unselected), 0.0);
}

#[test]
fn merge_refine_schedule_rejects_inconsistent_coordinate_groups() {
    let sites: Vec<DynIndex> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<Complex64> = vec![Complex64::new(1.0, 0.0); 16];
    let tree = mps(&sites, &values);
    let preimage = dyadic_input_leaves(&tree, &sites);
    let operator = two_axis_fourier_operator(&sites);
    let tolerance = ReconstructionTolerance::default();

    // A group whose outputs are not its inputs is rejected.
    let error = schedule_merge_refine(
        &preimage,
        &0,
        &operator,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        tolerance,
        &MergeRefineOptions {
            coordinate_groups: Some(vec![CoordinateGroup::with_outputs(
                sites[0..2].to_vec(),
                sites[2..4].to_vec(),
            )]),
            ..Default::default()
        },
        &mut CpuEngine::serial(),
    )
    .expect_err("inputs and outputs must be the same indices");
    assert!(error.to_string().contains("same full indices"));

    // Groups that do not assign every selected index once are rejected.
    let error = schedule_merge_refine(
        &preimage,
        &0,
        &operator,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        tolerance,
        &MergeRefineOptions {
            coordinate_groups: Some(vec![CoordinateGroup::new(sites[0..2].to_vec())]),
            ..Default::default()
        },
        &mut CpuEngine::serial(),
    )
    .expect_err("every selected index must be assigned exactly once");
    assert!(error
        .to_string()
        .contains("assign every selected index exactly once"));
}

#[test]
fn merge_refine_schedule_refines_when_the_split_stores_no_more_than_the_candidate() {
    // The accept direction of the split guard, with every decision far from a
    // rounding boundary.
    //
    // Input `w(x) = 1 + c e^{-2 pi i x / N}` has the exact normalized DFT
    // `sqrt(N) (delta_0 + c delta_{N-1})`: two deltas whose output bit strings differ
    // in every bit. Split into its two input halves (siblings at depth 1), the root's
    // first level merges them, which compresses both the root candidate and each child.
    //
    // - Root candidate: the two deltas, exactly rank 2 across every bond with singular
    //   values `sqrt(N)` and `|c| sqrt(N)`; dropping the second costs
    //   `|c| sqrt(N) ~ 4.8`, against an allowance of `rtol * ||w|| ~ 1e-8`. So it
    //   exceeds the goal of 1 under any arithmetic order.
    // - Children: fixing any output bit keeps exactly one delta, so each child is
    //   exactly rank 1; the second singular value is rounding noise, far below the
    //   share it is compressed against.
    // - Storage: one rank-1 child stores `2 r` = 12 parameters, two store 24, while
    //   the rank-2 candidate stores `4 + 8 (r - 2) + 4` = 40, so the split pays by a
    //   wide margin rather than by one parameter.
    let r = 6usize;
    let n = 1usize << r;
    let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    let c = Complex64::new(0.0, 0.6);
    let values: Vec<Complex64> = (0..n)
        .map(|x| {
            Complex64::new(1.0, 0.0)
                + c * Complex64::from_polar(1.0, -2.0 * std::f64::consts::PI * x as f64 / n as f64)
        })
        .collect();
    let tree = mps(&sites, &values);
    let preimage = partitioned_target(&tree, &sites[0]);
    let operator = quantics_fourier_operator(r, FourierOptions::default()).expect("fourier");

    let result = schedule_rank_limited(&preimage, &operator, &sites, 1e-8, 1);
    let report = result.report().clone();

    // One split at the root, accepted; each child then fits the goal and stops.
    assert_eq!(report.refined_regions, 1, "{report:?}");
    assert_eq!(report.region_count, 2, "{report:?}");
    assert_eq!(report.stopped_regions, 2, "{report:?}");
    assert_eq!(report.max_bond_dim, 1, "{report:?}");
    // The rank-2 candidate was formed before the split.
    assert!(report.max_transient_bond_dim >= 2, "{report:?}");
    assert!(
        report.error_bound <= report.absolute_tolerance,
        "{report:?}"
    );

    let (indices, dense) = dense_of_regions(&result);
    let expected = dft_oracle(&indices, &sites, &sites, &values);

    // Premise, from the oracle rather than the schedule: the exact DFT is the two
    // deltas, with magnitudes `sqrt(N)` and `|c| sqrt(N)`, at dense positions that
    // differ in every output bit.
    let scale = (n as f64).sqrt();
    let peaks: Vec<(usize, Complex64)> = expected
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, value)| value.norm() > 1e-9 * scale)
        .collect();
    assert_eq!(peaks.len(), 2, "{peaks:?}");
    let mut magnitudes: Vec<f64> = peaks
        .iter()
        .map(|(_, value)| value.norm() / scale)
        .collect();
    magnitudes.sort_by(f64::total_cmp);
    assert!((magnitudes[0] - c.norm()).abs() < 1e-12, "{magnitudes:?}");
    assert!((magnitudes[1] - 1.0).abs() < 1e-12, "{magnitudes:?}");
    assert_eq!(peaks[0].0 ^ peaks[1].0, n - 1, "{peaks:?}");

    // The retained superposition is the exact normalized DFT within the bound.
    let residual = max_error(&dense, &expected);
    assert!(
        residual <= report.error_bound + 1e-9,
        "residual {residual:e} exceeds the bound {:e}",
        report.error_bound
    );
}

#[test]
fn merge_refine_schedule_stops_both_axes_when_the_merged_candidate_fits_the_goal() {
    let lengths = [2usize, 2];
    let sites: Vec<DynIndex> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<Complex64> = (0..16)
        .map(|m| {
            let (x, y) = (m >> 2, m & 3);
            Complex64::new(
                1.0 + (x as f64 * 0.9).sin() + 0.3 * y as f64,
                0.2 * (x + 2 * y) as f64,
            )
        })
        .collect();
    let tree = mps(&sites, &values);
    let preimage = dyadic_input_leaves(&tree, &sites);
    let operator = chain_axis_fourier_operator(&lengths, &sites);
    let groups = axis_groups(&lengths, &sites);
    let schedule = |goal: Option<usize>, depth: usize| {
        schedule_merge_refine(
            &preimage,
            &0,
            &operator,
            &sites,
            &SubsetOperatorOptions { unitary: true },
            ReconstructionTolerance {
                rtol: 1e-12,
                atol: 0.0,
            },
            &MergeRefineOptions {
                coordinate_groups: Some(groups.clone()),
                output_depth: Some(depth),
                max_work_items: 4096,
                merge_policy: goal
                    .map(|goal| MergePolicy::RankGoal(goal.try_into().unwrap()))
                    .unwrap_or_default(),
                ..Default::default()
            },
            &mut CpuEngine::serial(),
        )
        .expect("schedule")
    };

    // A rank goal above the root's merged candidate stops every refining axis
    // without a probe (one stop per axis), so the level keeps the root region
    // instead of splitting into `2^2` children and the next level merges those four
    // groups at the same key.
    let adaptive = schedule(Some(64), 2);
    let report = adaptive.report().clone();
    assert_eq!(report.refined_regions, 0, "{report:?}");
    assert_eq!(report.stopped_regions, 2, "{report:?}");
    assert_eq!(report.region_count, 1);
    assert_eq!(report.work_items_per_level, vec![16, 4, 1]);
    assert_eq!(axis_depths(&adaptive, &groups), vec![vec![0, 0]]);

    // The same level without a rank goal splits both axes, which is the `2^2`
    // children the per-axis decision avoids.
    let uniform = schedule(None, 1);
    assert_eq!(uniform.report().region_count, 4);
    assert_eq!(uniform.report().error_bound, 0.0);
    assert_eq!(axis_depths(&uniform, &groups), vec![vec![1, 1]; 4]);
    assert_eq!(
        report.work_items_per_level[1] * (1 << lengths.len()),
        uniform.report().work_items_per_level[1]
    );

    let (reference_indices, reference_values) = axis_product_dense(&lengths, &sites, &values);
    for result in [&adaptive, &uniform] {
        let (indices, dense) = dense_of_regions(result);
        let expected = reorder(&reference_values, &reference_indices, &indices);
        let bound = result.report().error_bound;
        assert!(
            max_error(&dense, &expected) <= bound + 1e-12,
            "coordinate residual exceeds the bound {bound:e}"
        );
        let residual = l2_error(&dense, &expected);
        assert!(
            residual <= bound + 1e-12,
            "L2 residual {residual:e} exceeds the bound {bound:e}"
        );
    }
}

#[test]
fn merge_refine_schedule_stops_three_axes_when_the_merged_candidate_fits_the_goal() {
    let lengths = [2usize, 2, 2];
    let sites: Vec<DynIndex> = (0..6).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<Complex64> = (0..64)
        .map(|m| {
            let (x, y, z) = (m >> 4, (m >> 2) & 3, m & 3);
            Complex64::new(
                1.0 + (x as f64 * 0.9).sin() + 0.3 * y as f64 + 0.05 * z as f64,
                0.2 * (x + 2 * y + 3 * z) as f64,
            )
        })
        .collect();
    let tree = mps(&sites, &values);
    let preimage = dyadic_input_leaves(&tree, &sites);
    let operator = chain_axis_fourier_operator(&lengths, &sites);
    let groups = axis_groups(&lengths, &sites);

    let result = schedule_merge_refine(
        &preimage,
        &0,
        &operator,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        ReconstructionTolerance {
            rtol: 1e-12,
            atol: 0.0,
        },
        &MergeRefineOptions {
            coordinate_groups: Some(groups.clone()),
            output_depth: Some(2),
            max_work_items: 4096,
            merge_policy: MergePolicy::RankGoal(64_usize.try_into().unwrap()),
            ..Default::default()
        },
        &mut CpuEngine::serial(),
    )
    .expect("schedule");
    let report = result.report().clone();

    // The rank goal is above the root's merged candidate, so all three refining axes
    // stop without a probe (one stop per axis). The level therefore keeps the root region
    // instead of splitting it into `2^3` children, which is why it holds one group
    // of eight work items where a uniform level holds sixty-four, and the next level
    // merges those eight at the same output key instead of freezing them.
    assert_eq!(report.refined_regions, 0, "{report:?}");
    assert_eq!(report.stopped_regions, 3, "{report:?}");
    assert_eq!(report.region_count, 1);
    assert_eq!(report.level_count, 2);
    assert_eq!(report.work_items_per_level, vec![64, 8, 1]);
    assert_eq!(axis_depths(&result, &groups), vec![vec![0, 0, 0]]);

    // The coarse region still reproduces the product transform inside the bound.
    let (reference_indices, reference_values) = axis_product_dense(&lengths, &sites, &values);
    let (indices, dense) = dense_of_regions(&result);
    let expected = reorder(&reference_values, &reference_indices, &indices);
    let bound = report.error_bound;
    assert!(
        max_error(&dense, &expected) <= bound + 1e-12,
        "coordinate residual exceeds the bound {bound:e}"
    );
    let residual = l2_error(&dense, &expected);
    assert!(
        residual <= bound + 1e-12,
        "L2 residual {residual:e} exceeds the bound {bound:e}"
    );
}

#[path = "qft_reconstruction/tolerance_merges.rs"]
mod tolerance_merges;

#[path = "qft_reconstruction/output_selection.rs"]
mod output_selection;

#[path = "qft_reconstruction/golden_decisions.rs"]
mod golden_decisions;
