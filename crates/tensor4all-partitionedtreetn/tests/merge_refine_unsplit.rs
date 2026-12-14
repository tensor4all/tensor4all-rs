//! The merge-refine decision must be compared with the *unsplit* merge.
//!
//! A region that stops refining keeps the region's input siblings merged before
//! any output bit is fixed. Comparing a pre-merge parent bond with the
//! post-merge children bond mistakes the merge itself for a refinement: the
//! children can have the same max bond as the pre-merge leaves while the split
//! still stores fewer parameters than the merged candidate. This test pins both
//! sides of the same run so the guard measures the right quantity.
//!
//! The operator is a sum of four product maps chosen so that each input leaf
//! image has rank two, while the uncompressed merged candidate is stored as a
//! rank-four term. With `RankGoal(2)` the root merges the leaves, cannot
//! compress the candidate down to two, and must decide whether to split it:
//!
//! - the pre-merge leaves have max bond two and the post-merge children have
//!   max bond two as well, so a max-bond comparison would stop;
//! - the retained refined terms store 34 parameters in total, below the 86 of
//!   the rank-four merged candidate, so the parameter-count guard refines.
//!
//! `RankGoal(4)` is the same tree without the refine step: it keeps the merged
//! candidate as one rank-four term and stops at the root. (The `Exact` policy
//! refines every output bit instead, so a goal wide enough to stop at the root
//! is what yields the unsplit merged term.) The refined partition must recombine
//! to exactly that dense state; it is not allowed to be a trivially smaller
//! tree.

use std::collections::HashMap;
use std::num::NonZeroUsize;

use hataori_tenferro::TenferroLanes;
use tensor4all_core::{DynIndex, IdxTensor, IndexLike};
use tensor4all_partitionedtreetn::{
    reconstruction::{
        schedule_merge_refine, schedule_merge_refine_on_lanes, CoordinateGroup, MergePolicy,
        MergeRefineOptions, ReconstructionTarget, ReconstructionTolerance, SubsetOperatorOptions,
    },
    PartitionedTreeTN, PartitionedTreeTNError, Projector, SubDomainTreeTN, TreeTN,
};
use tensor4all_tensorbackend::CpuEngine;
use tensor4all_treetn::{IndexMapping, LinearOperator};

/// Decode a column-major flat offset, the layout `IdxTensor::from_dense` expects.
fn decode(mut flat: usize, dims: &[usize]) -> Vec<usize> {
    let mut coords = vec![0; dims.len()];
    for position in 0..dims.len() {
        coords[position] = flat % dims[position];
        flat /= dims[position];
    }
    coords
}

/// The GHZ-like chain `weights[0] |0...0> + weights[1] |1...1>`.
fn ghz_state(sites: &[DynIndex], weights: &[f64]) -> TreeTN<IdxTensor, usize> {
    let node_count = sites.len();
    let bonds: Vec<DynIndex> = (0..node_count.saturating_sub(1))
        .map(|_| DynIndex::new_dyn(2))
        .collect();
    let mut legs: Vec<Vec<DynIndex>> = sites.iter().map(|site| vec![site.clone()]).collect();
    for (position, bond) in bonds.iter().enumerate() {
        legs[position].push(bond.clone());
        legs[position + 1].push(bond.clone());
    }
    let tensors = legs
        .iter()
        .enumerate()
        .map(|(node, indices)| {
            let dims: Vec<usize> = indices.iter().map(IndexLike::dim).collect();
            let size = dims.iter().product();
            let mut data = vec![0.0_f64; size];
            for (flat, entry) in data.iter_mut().enumerate() {
                let coords = decode(flat, &dims);
                let site = coords[0];
                let connected = if node_count == 1 {
                    true
                } else if node == 0 || node + 1 == node_count {
                    coords[1] == site
                } else {
                    coords[1] == site && coords[2] == site
                };
                if connected {
                    *entry = if node == 0 { weights[site] } else { 1.0 };
                }
            }
            IdxTensor::from_dense(indices.clone(), data).unwrap()
        })
        .collect();
    TreeTN::from_tensors(tensors, (0..node_count).collect()).unwrap()
}

/// `|e_0><e_0| + |e_24><e_0| + |e_32><e_63| + |e_63><e_63|` on six sites.
///
/// Each term is a product operator, so the chain MPO has bond dimension four.
/// On the two input leaves `e_0` and `e_63` the map returns
/// `e_0 + e_24 = |0> (|00> + |11>) |000>` and
/// `e_32 + e_63 = |1> (|00000> + |11111>)`, both of rank two, while their
/// weighted sum `e_0 + e_24 + 0.6 e_32 + 0.6 e_63` has exact rank three. The
/// merge keeps the direct rank-four sum unless a goal of three asks for the
/// compression, so the rank goal decides which stored representation the split
/// is measured against.
fn four_product_operator(sites: &[DynIndex]) -> LinearOperator<IdxTensor, usize> {
    let node_count = sites.len();
    assert_eq!(
        node_count, 6,
        "the term bit patterns are written for six sites"
    );
    let terms: [([usize; 6], [usize; 6]); 4] = [
        ([0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]),
        ([0, 0, 0, 0, 0, 0], [0, 1, 1, 0, 0, 0]),
        ([1, 1, 1, 1, 1, 1], [1, 0, 0, 0, 0, 0]),
        ([1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]),
    ];
    let inputs: Vec<DynIndex> = (0..node_count).map(|_| DynIndex::new_dyn(2)).collect();
    let outputs: Vec<DynIndex> = (0..node_count).map(|_| DynIndex::new_dyn(2)).collect();
    let bonds: Vec<DynIndex> = (0..node_count - 1)
        .map(|_| DynIndex::new_dyn(terms.len()))
        .collect();
    let tensors = (0..node_count)
        .map(|node| {
            let mut indices = vec![inputs[node].clone(), outputs[node].clone()];
            if let Some(left) = node.checked_sub(1) {
                indices.push(bonds[left].clone());
            }
            if let Some(right) = bonds.get(node) {
                indices.push(right.clone());
            }
            let dims: Vec<usize> = indices.iter().map(IndexLike::dim).collect();
            let size = dims.iter().product();
            let mut data = vec![0.0_f64; size];
            for (flat, entry) in data.iter_mut().enumerate() {
                let coords = decode(flat, &dims);
                let input = coords[0];
                let output = coords[1];
                let left = node.checked_sub(1).map(|_| coords[2]);
                let right = bonds
                    .get(node)
                    .map(|_| if node == 0 { coords[2] } else { coords[3] });
                *entry = terms
                    .iter()
                    .enumerate()
                    .filter(|(channel, (term_input, term_output))| {
                        left.is_none_or(|value| value == *channel)
                            && right.is_none_or(|value| value == *channel)
                            && term_input[node] == input
                            && term_output[node] == output
                    })
                    .count() as f64;
            }
            IdxTensor::from_dense(indices, data).unwrap()
        })
        .collect();
    let mpo = TreeTN::from_tensors(tensors, (0..node_count).collect()).unwrap();
    let mut input_mapping = HashMap::new();
    let mut output_mapping = HashMap::new();
    for node in 0..node_count {
        input_mapping.insert(
            node,
            IndexMapping {
                true_index: sites[node].clone(),
                internal_index: inputs[node].clone(),
            },
        );
        output_mapping.insert(
            node,
            IndexMapping {
                true_index: sites[node].clone(),
                internal_index: outputs[node].clone(),
            },
        );
    }
    LinearOperator::new(mpo, input_mapping, output_mapping).unwrap()
}

#[test]
fn merge_refine_matches_the_unsplit_merge() {
    let sites: Vec<DynIndex> = (0..6).map(|_| DynIndex::new_dyn(2)).collect();
    let state = ghz_state(&sites, &[1.0, 0.6]);
    let full = SubDomainTreeTN::from_treetn(state).unwrap();
    let leaf = |value: usize| -> SubDomainTreeTN {
        full.project(&Projector::from_pairs([(sites[0].clone(), value)]).unwrap())
            .unwrap()
            .expect("the GHZ state has both prefixes")
    };
    let preimage = ReconstructionTarget::from_partition(
        &PartitionedTreeTN::from_subdomains(vec![leaf(0), leaf(1)]).unwrap(),
        &mut CpuEngine::serial(),
    )
    .unwrap();
    let operator = four_product_operator(&sites);
    let run = |policy: MergePolicy| {
        schedule_merge_refine(
            &preimage,
            &0,
            &operator,
            &sites,
            &SubsetOperatorOptions::default(),
            ReconstructionTolerance {
                rtol: 1e-12,
                atol: 0.0,
            },
            &MergeRefineOptions {
                merge_policy: policy,
                ..Default::default()
            },
            &mut CpuEngine::serial(),
        )
        .unwrap()
    };

    // The rank goal is not reached at the root, so the schedule must split,
    // but splitting does not lower the max bond below the pre-merge leaves.
    let refined = run(MergePolicy::RankGoal(NonZeroUsize::new(2).unwrap()));
    let refined_report = refined.report();
    assert_eq!(refined_report.region_count, 2);
    assert_eq!(refined_report.term_count, 2);
    assert_eq!(refined_report.refined_regions, 1);
    assert_eq!(refined_report.stopped_regions, 2);
    assert_eq!(refined_report.max_bond_dim, 2);
    assert_eq!(refined_report.logical_parameters, 34);
    assert!(
        refined
            .regions()
            .all(|(_, terms)| !terms.is_empty()
                && terms.iter().all(|term| term.norm().unwrap() > 1e-8)),
        "the refined tree must keep both regions non-empty"
    );

    // The same tree without the refine step keeps the merged candidate at the
    // root: one rank-four term with more stored parameters than the split.
    let unsplit = run(MergePolicy::RankGoal(NonZeroUsize::new(4).unwrap()));
    let unsplit_report = unsplit.report();
    assert_eq!(unsplit_report.region_count, 1);
    assert_eq!(unsplit_report.term_count, 1);
    assert_eq!(unsplit_report.refined_regions, 0);
    assert_eq!(unsplit_report.stopped_regions, 1);
    assert_eq!(unsplit_report.max_bond_dim, 4);
    assert_eq!(unsplit_report.logical_parameters, 86);
    assert!(refined_report.logical_parameters < unsplit_report.logical_parameters);
    assert!(refined_report.max_bond_dim < unsplit_report.max_bond_dim);

    let refined_dense = refined
        .into_partition()
        .unwrap()
        .to_treetn()
        .unwrap()
        .to_dense()
        .unwrap();
    let unsplit_dense = unsplit
        .into_partition()
        .unwrap()
        .to_treetn()
        .unwrap()
        .to_dense()
        .unwrap();
    // `e_0 + e_24 + 0.6 e_32 + 0.6 e_63`, so the norm must be sqrt(2.72).
    let expected_norm = (1.0_f64 + 1.0 + 0.6_f64.powi(2) + 0.6_f64.powi(2)).sqrt();
    assert!((unsplit_dense.norm().unwrap() - expected_norm).abs() < 1e-12);
    let max_difference = refined_dense.sub(&unsplit_dense).unwrap().maxabs().unwrap();
    assert!(
        max_difference < 1e-12,
        "refined and unsplit dense states differ by {max_difference}"
    );
}

#[test]
fn tolerance_level_wide_pair_pool_matches_serial_full_schedule() {
    let sites: Vec<DynIndex> = (0..6).map(|_| DynIndex::new_dyn(2)).collect();
    let state = ghz_state(&sites, &[1.0, 0.6]);
    let full = SubDomainTreeTN::from_treetn(state).unwrap();
    let leaf = |value: usize| -> SubDomainTreeTN {
        full.project(&Projector::from_pairs([(sites[0].clone(), value)]).unwrap())
            .unwrap()
            .expect("the GHZ state has both prefixes")
    };
    let preimage = ReconstructionTarget::from_partition(
        &PartitionedTreeTN::from_subdomains(vec![leaf(0), leaf(1)]).unwrap(),
        &mut CpuEngine::serial(),
    )
    .unwrap();
    let operator = four_product_operator(&sites);
    let groups = vec![
        CoordinateGroup::new(sites[..3].to_vec()),
        CoordinateGroup::new(sites[3..].to_vec()),
    ];
    let options = MergeRefineOptions {
        merge_policy: MergePolicy::Tolerance,
        coordinate_groups: Some(groups),
        output_split_depth: Some(2),
        ..Default::default()
    };
    let tolerance = ReconstructionTolerance {
        rtol: 1e-12,
        atol: 0.0,
    };
    let serial = schedule_merge_refine(
        &preimage,
        &0,
        &operator,
        &sites,
        &SubsetOperatorOptions::default(),
        tolerance,
        &options,
        &mut CpuEngine::serial(),
    )
    .unwrap();
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let parallel = schedule_merge_refine_on_lanes(
        &mut lanes,
        &preimage,
        &0,
        &operator,
        &sites,
        &SubsetOperatorOptions::default(),
        tolerance,
        &options,
    )
    .unwrap();

    let serial_report = serial.report();
    let parallel_report = parallel.report();
    assert_eq!(parallel_report.region_count, serial_report.region_count);
    assert_eq!(parallel_report.term_count, serial_report.term_count);
    assert_eq!(parallel_report.additions, serial_report.additions);
    assert_eq!(parallel_report.compressions, serial_report.compressions);
    assert_eq!(
        parallel_report.max_transient_bond_dim,
        serial_report.max_transient_bond_dim
    );
    assert_eq!(
        parallel_report.error_bound.to_bits(),
        serial_report.error_bound.to_bits()
    );
    let serial_dense = serial
        .into_partition()
        .unwrap()
        .to_treetn()
        .unwrap()
        .to_dense()
        .unwrap();
    let parallel_dense = parallel
        .into_partition()
        .unwrap()
        .to_treetn()
        .unwrap()
        .to_dense()
        .unwrap();
    let difference = parallel_dense.sub(&serial_dense).unwrap();
    assert_eq!(difference.maxabs().unwrap(), 0.0);

    let invalid_options = MergeRefineOptions {
        output_split_depth: Some(4),
        ..options
    };
    let error = schedule_merge_refine(
        &preimage,
        &0,
        &operator,
        &sites,
        &SubsetOperatorOptions::default(),
        tolerance,
        &invalid_options,
        &mut CpuEngine::serial(),
    )
    .unwrap_err();
    assert!(matches!(
        error,
        PartitionedTreeTNError::InvalidOptions { .. }
    ));
}
