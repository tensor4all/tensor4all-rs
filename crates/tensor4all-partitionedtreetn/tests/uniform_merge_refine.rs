//! Integration tests for fixed-output-layout uniform merge-refine butterfly
//! scheduling (`schedule_merge_refine_uniform` and
//! `schedule_merge_refine_uniform_on_lanes`).

use std::collections::{BTreeMap, HashMap};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use hataori_tenferro::TenferroLanes;
use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tensor4all_core::{DynIndex, IdxTensor, SvdTruncationPolicy, TensorElement};
use tensor4all_partitionedtreetn::{
    reconstruction::{
        schedule_merge_refine, schedule_merge_refine_uniform,
        schedule_merge_refine_uniform_on_lanes, CoordinateGroup, CoverageContract, MergePolicy,
        MergeRefineOptions, MergeRefineResult, OutputRegion, ReconstructionTarget,
        ReconstructionTolerance, SubsetOperatorOptions, UniformMergeRefineOptions,
    },
    PartitionedTreeTN, PartitionedTreeTNError, Projector, SubDomainTreeTN, SumEngine, TreeTN,
};
use tensor4all_tensorbackend::with_default_backend;
use tensor4all_treetn::{IndexMapping, LinearOperator, TruncationOptions};

fn make_lanes(count: usize) -> TenferroLanes {
    let engines = (0..count).map(|_| CpuEngine::serial()).collect();
    TenferroLanes::new(engines).expect("one serial CpuEngine per lane")
}

/// Build a chain TreeTN of binary sites with bond dimension `bond_dim` (1 or 2)
/// and deterministic nontrivial entries for `f64` or `Complex64`.
fn build_chain_state<T>(sites: &[DynIndex], bond_dim: usize) -> TreeTN<IdxTensor, usize>
where
    T: TensorElement + From<f64>,
{
    let n = sites.len();
    assert!(n >= 1);
    let bonds: Vec<DynIndex> = (0..n.saturating_sub(1))
        .map(|_| DynIndex::new_dyn(bond_dim))
        .collect();
    let mut tensors = Vec::with_capacity(n);
    for (i, site) in sites.iter().enumerate() {
        let left = if i > 0 {
            Some(bonds[i - 1].clone())
        } else {
            None
        };
        let right = if i + 1 < n {
            Some(bonds[i].clone())
        } else {
            None
        };
        let mut inds = Vec::new();
        if let Some(l) = &left {
            inds.push(l.clone());
        }
        inds.push(site.clone());
        if let Some(r) = &right {
            inds.push(r.clone());
        }
        let total: usize = inds.iter().map(|idx| idx.dim).product();
        let data: Vec<T> = (0..total)
            .map(|k| {
                let angle = 0.17 * ((i + 1) as f64) + 0.31 * ((k + 1) as f64);
                T::from(angle.cos() + 0.25 * (k as f64) / (total as f64))
            })
            .collect();
        tensors.push(IdxTensor::from_dense(inds, data).unwrap());
    }
    TreeTN::from_tensors(tensors, (0..n).collect()).unwrap()
}

/// Build a complex chain TreeTN with genuinely non-zero imaginary parts.
fn build_complex_chain_state(sites: &[DynIndex], bond_dim: usize) -> TreeTN<IdxTensor, usize> {
    let n = sites.len();
    assert!(n >= 1);
    let bonds: Vec<DynIndex> = (0..n.saturating_sub(1))
        .map(|_| DynIndex::new_dyn(bond_dim))
        .collect();
    let mut tensors = Vec::with_capacity(n);
    for (i, site) in sites.iter().enumerate() {
        let left = if i > 0 {
            Some(bonds[i - 1].clone())
        } else {
            None
        };
        let right = if i + 1 < n {
            Some(bonds[i].clone())
        } else {
            None
        };
        let mut inds = Vec::new();
        if let Some(l) = &left {
            inds.push(l.clone());
        }
        inds.push(site.clone());
        if let Some(r) = &right {
            inds.push(r.clone());
        }
        let total: usize = inds.iter().map(|idx| idx.dim).product();
        let data: Vec<Complex64> = (0..total)
            .map(|k| {
                let a = 0.23 * ((i + 1) as f64) + 0.19 * ((k + 1) as f64);
                Complex64::new(a.cos(), 0.7 * a.sin())
            })
            .collect();
        tensors.push(IdxTensor::from_dense(inds, data).unwrap());
    }
    TreeTN::from_tensors(tensors, (0..n).collect()).unwrap()
}

/// Build a unitary Hadamard-product MPO on `n_sites` binary sites (bond dim 1,
/// exact unitary, nontrivial mixing across all input leaves).
fn build_hadamard_mpo<T>(n_sites: usize) -> LinearOperator<IdxTensor, usize>
where
    T: TensorElement + From<f64>,
{
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let bonds: Vec<DynIndex> = (0..n_sites.saturating_sub(1))
        .map(|_| DynIndex::new_dyn(1))
        .collect();
    let mut tensors = Vec::with_capacity(n_sites);
    let mut input_mapping = HashMap::new();
    let mut output_mapping = HashMap::new();
    for i in 0..n_sites {
        let in_int = DynIndex::new_dyn(2);
        let out_int = DynIndex::new_dyn(2);
        let in_true = DynIndex::new_dyn(2);
        let out_true = DynIndex::new_dyn(2);
        let mut inds = Vec::new();
        if i > 0 {
            inds.push(bonds[i - 1].clone());
        }
        inds.push(in_int.clone());
        inds.push(out_int.clone());
        if i + 1 < n_sites {
            inds.push(bonds[i].clone());
        }
        // Column-major 2x2 Hadamard [[1, 1], [1, -1]] / sqrt(2)
        let data = vec![
            T::from(inv_sqrt2),
            T::from(inv_sqrt2),
            T::from(inv_sqrt2),
            T::from(-inv_sqrt2),
        ];
        tensors.push(IdxTensor::from_dense(inds, data).unwrap());
        input_mapping.insert(
            i,
            IndexMapping {
                true_index: in_true,
                internal_index: in_int,
            },
        );
        output_mapping.insert(
            i,
            IndexMapping {
                true_index: out_true,
                internal_index: out_int,
            },
        );
    }
    let mpo = TreeTN::from_tensors(tensors, (0..n_sites).collect()).unwrap();
    LinearOperator::new(mpo, input_mapping, output_mapping)
}

/// Partition `state` uniformly across all assignments of `partition_sites`.
fn uniform_partition(
    state: &TreeTN<IdxTensor, usize>,
    partition_sites: &[DynIndex],
) -> PartitionedTreeTN<usize> {
    let n_bits = partition_sites.len();
    let n_patches = 1usize << n_bits;
    let base = SubDomainTreeTN::from_treetn(state.clone()).unwrap();
    let mut patches = Vec::with_capacity(n_patches);
    for code in 0..n_patches {
        let pairs: Vec<(DynIndex, usize)> = partition_sites
            .iter()
            .enumerate()
            .map(|(bit, site)| (site.clone(), (code >> (n_bits - 1 - bit)) & 1))
            .collect();
        let proj = Projector::from_pairs(pairs).unwrap();
        if let Some(patch) = base.project(&proj).unwrap() {
            patches.push(patch);
        }
    }
    PartitionedTreeTN::from_subdomains(patches).unwrap()
}

/// Extract bitwise representation of every retained region in canonical order.
fn result_bit_signature_f64(
    result: &MergeRefineResult<usize>,
) -> Vec<(Vec<(usize, usize)>, Vec<Vec<u64>>)> {
    let mut out = Vec::new();
    for (proj, terms) in result.regions() {
        assert_eq!(terms.len(), 1);
        let term = &terms[0];
        let mut nodes = term.data().node_names();
        nodes.sort();
        let mut node_bits = Vec::with_capacity(nodes.len());
        for node in &nodes {
            let idx = term.data().node_index(node).unwrap();
            let tensor = term.data().tensor(idx).unwrap();
            let vals: Vec<u64> = tensor
                .to_vec::<f64>()
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect();
            node_bits.push(vals);
        }
        let mut proj_key: Vec<(usize, usize)> = Vec::new();
        for (node_idx, node) in nodes.iter().enumerate() {
            for site in term.data().node_site_indices(node).unwrap_or_default() {
                if let Some(val) = proj.get(&site) {
                    proj_key.push((node_idx, val));
                }
            }
        }
        out.push((proj_key, node_bits));
    }
    out
}

fn result_bit_signature_c64(
    result: &MergeRefineResult<usize>,
) -> Vec<(Vec<(usize, usize)>, Vec<Vec<(u64, u64)>>)> {
    let mut out = Vec::new();
    for (proj, terms) in result.regions() {
        assert_eq!(terms.len(), 1);
        let term = &terms[0];
        let mut nodes = term.data().node_names();
        nodes.sort();
        let mut node_bits = Vec::with_capacity(nodes.len());
        for node in &nodes {
            let idx = term.data().node_index(node).unwrap();
            let tensor = term.data().tensor(idx).unwrap();
            let vals: Vec<(u64, u64)> = tensor
                .to_vec::<Complex64>()
                .unwrap()
                .into_iter()
                .map(|z| (z.re.to_bits(), z.im.to_bits()))
                .collect();
            node_bits.push(vals);
        }
        let mut proj_key: Vec<(usize, usize)> = Vec::new();
        for (node_idx, node) in nodes.iter().enumerate() {
            for site in term.data().node_site_indices(node).unwrap_or_default() {
                if let Some(val) = proj.get(&site) {
                    proj_key.push((node_idx, val));
                }
            }
        }
        out.push((proj_key, node_bits));
    }
    out
}

#[test]
fn uniform_exact_matches_merge_policy_exact_f64_and_c64() {
    // 2D 2x2 axes (2 bits each) + 1 spectator bit = 5 sites.
    let sites: Vec<DynIndex> = (0..5).map(|_| DynIndex::new_dyn(2)).collect();
    let axis0 = vec![sites[0].clone(), sites[1].clone()];
    let axis1 = vec![sites[2].clone(), sites[3].clone()];
    let selection = vec![
        sites[0].clone(),
        sites[1].clone(),
        sites[2].clone(),
        sites[3].clone(),
    ];
    let groups = vec![
        CoordinateGroup::new(axis0.clone()),
        CoordinateGroup::new(axis1.clone()),
    ];

    for is_complex in [false, true] {
        let state = if is_complex {
            build_complex_chain_state(&sites, 2)
        } else {
            build_chain_state::<f64>(&sites, 2)
        };
        let op = if is_complex {
            build_hadamard_mpo::<Complex64>(4)
        } else {
            build_hadamard_mpo::<f64>(4)
        };
        let partition = uniform_partition(&state, &selection);
        let preimage = ReconstructionTarget::from_partition(&partition).unwrap();

        let ref_opts = MergeRefineOptions {
            coordinate_groups: Some(groups.clone()),
            merge_policy: MergePolicy::Exact,
            ..Default::default()
        };
        let reference = schedule_merge_refine(
            &preimage,
            &0,
            &op,
            &selection,
            &SubsetOperatorOptions { unitary: true },
            ReconstructionTolerance {
                rtol: 0.0,
                atol: 0.0,
            },
            &ref_opts,
        )
        .unwrap();
        let ref_dense = reference
            .clone()
            .into_partition()
            .unwrap()
            .to_treetn()
            .unwrap()
            .to_dense()
            .unwrap();

        for sum_engine in [
            SumEngine::Binary,
            SumEngine::Nary,
            SumEngine::NaryWithin { limit_bytes: 1 },
            SumEngine::NaryWithin {
                limit_bytes: 1 << 20,
            },
        ] {
            let uniform_opts = UniformMergeRefineOptions {
                coordinate_groups: Some(groups.clone()),
                sum_engine,
                ..Default::default()
            };
            let result = schedule_merge_refine_uniform(
                &preimage,
                &0,
                &op,
                &selection,
                &SubsetOperatorOptions { unitary: true },
                &uniform_opts,
            )
            .unwrap();

            assert_eq!(result.report().stopped_regions, 0);
            assert_eq!(
                result.report().region_count,
                reference.report().region_count
            );
            assert_eq!(result.report().level_count, 2);
            let dense = result
                .into_partition()
                .unwrap()
                .to_treetn()
                .unwrap()
                .to_dense()
                .unwrap();
            let err = dense.sub(&ref_dense).unwrap().maxabs();
            assert!(
                err < 1e-12,
                "is_complex={is_complex} engine={sum_engine:?}: maxabs={err}"
            );
        }
    }
}

#[test]
fn uniform_truncated_within_bound_across_sum_engines() {
    let sites: Vec<DynIndex> = (0..5).map(|_| DynIndex::new_dyn(2)).collect();
    let selection = vec![
        sites[0].clone(),
        sites[1].clone(),
        sites[2].clone(),
        sites[3].clone(),
    ];
    let groups = vec![
        CoordinateGroup::new(vec![sites[0].clone(), sites[1].clone()]),
        CoordinateGroup::new(vec![sites[2].clone(), sites[3].clone()]),
    ];
    let state = build_chain_state::<f64>(&sites, 2);
    let op = build_hadamard_mpo::<f64>(4);
    let partition = uniform_partition(&state, &selection);
    let preimage = ReconstructionTarget::from_partition(&partition).unwrap();

    let exact = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        &selection,
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions {
            coordinate_groups: Some(groups.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    let exact_dense = exact
        .into_partition()
        .unwrap()
        .to_treetn()
        .unwrap()
        .to_dense()
        .unwrap();

    let policy = SvdTruncationPolicy::new(1e-12)
        .with_squared_values()
        .with_discarded_tail_sum();
    let trunc = TruncationOptions::default()
        .with_svd_policy(policy)
        .with_max_bond_dim(4);

    for sum_engine in [
        SumEngine::Binary,
        SumEngine::Nary,
        SumEngine::NaryWithin {
            limit_bytes: 1 << 20,
        },
    ] {
        let opts = UniformMergeRefineOptions {
            coordinate_groups: Some(groups.clone()),
            truncation: Some(trunc),
            sum_engine,
            ..Default::default()
        };
        let res = schedule_merge_refine_uniform(
            &preimage,
            &0,
            &op,
            &selection,
            &SubsetOperatorOptions { unitary: true },
            &opts,
        )
        .unwrap();
        assert_eq!(res.report().stopped_regions, 0);
        assert!(res.report().max_bond_dim <= 4);
        let dense = res
            .into_partition()
            .unwrap()
            .to_treetn()
            .unwrap()
            .to_dense()
            .unwrap();
        let rel = dense.sub(&exact_dense).unwrap().norm().unwrap() / exact_dense.norm().unwrap();
        assert!(rel < 1e-5, "engine={sum_engine:?} rel={rel}");
    }
}

#[test]
fn uniform_periodic_symmetric_2d_with_2x30_spectator_bits() {
    // Test both 8x8 (L=3) and 16x16 (L=4) with 2x30 = 60 spectator bits,
    // lightweight rank-1 synthetic state so CI finishes well under 5 s.
    for (bits_per_axis, expected_regions, expected_refined) in
        [(3usize, 64usize, 21usize), (4usize, 256usize, 85usize)]
    {
        let n_active = 2 * bits_per_axis;
        let n_spectators = 60usize;
        let total_sites = n_active + n_spectators;
        let sites: Vec<DynIndex> = (0..total_sites).map(|_| DynIndex::new_dyn(2)).collect();
        let axis0: Vec<DynIndex> = sites[0..bits_per_axis].to_vec();
        let axis1: Vec<DynIndex> = sites[bits_per_axis..n_active].to_vec();
        let selection: Vec<DynIndex> = sites[0..n_active].to_vec();
        let groups = vec![
            CoordinateGroup::new(axis0.clone()),
            CoordinateGroup::new(axis1.clone()),
        ];

        let state = build_chain_state::<f64>(&sites, 1);
        let op = build_hadamard_mpo::<f64>(n_active);
        let partition = uniform_partition(&state, &selection);
        let preimage = ReconstructionTarget::from_partition(&partition).unwrap();

        let opts = UniformMergeRefineOptions {
            output_depth: Some(bits_per_axis),
            coordinate_groups: Some(groups),
            truncation: Some(
                TruncationOptions::default()
                    .with_svd_policy(
                        SvdTruncationPolicy::new(1e-12)
                            .with_squared_values()
                            .with_discarded_tail_sum(),
                    )
                    .with_max_bond_dim(2),
            ),
            sum_engine: SumEngine::Nary,
            ..Default::default()
        };

        let mut lanes = make_lanes(2);
        let result = schedule_merge_refine_uniform_on_lanes(
            &mut lanes,
            &preimage,
            &0,
            &op,
            &selection,
            &SubsetOperatorOptions { unitary: true },
            &opts,
        )
        .unwrap();

        let report = result.report();
        assert_eq!(report.stopped_regions, 0);
        assert_eq!(report.level_count, bits_per_axis);
        assert_eq!(report.region_count, expected_regions);
        assert_eq!(report.refined_regions, expected_refined);
        assert_eq!(report.applied_operator_count, expected_regions);
        // Constant live work items at every level: never collapses to an unsplit region.
        assert_eq!(
            report.work_items_per_level,
            vec![expected_regions; bits_per_axis + 1]
        );
        // Every output region fixes exactly the `2 * bits_per_axis` output bits
        // and leaves all 60 spectator bits free (`spectator_cells = 1`).
        for (proj, terms) in result.regions() {
            assert_eq!(terms.len(), 1);
            assert_eq!(proj.len(), n_active);
            for spec in &sites[n_active..] {
                assert!(!proj.is_projected_at(spec));
            }
        }
        let part = result.into_partition().unwrap();
        assert_eq!(part.len(), expected_regions);
    }
}

#[test]
fn uniform_lanes_bit_for_bit_invariance_f64_and_c64() {
    let sites: Vec<DynIndex> = (0..5).map(|_| DynIndex::new_dyn(2)).collect();
    let selection = vec![
        sites[0].clone(),
        sites[1].clone(),
        sites[2].clone(),
        sites[3].clone(),
    ];
    let groups = vec![
        CoordinateGroup::new(vec![sites[0].clone(), sites[1].clone()]),
        CoordinateGroup::new(vec![sites[2].clone(), sites[3].clone()]),
    ];

    let trunc = TruncationOptions::default()
        .with_svd_policy(
            SvdTruncationPolicy::new(1e-12)
                .with_squared_values()
                .with_discarded_tail_sum(),
        )
        .with_max_bond_dim(4);

    // f64 bit-for-bit across 1, 2, 4 lanes (both exact and truncated)
    {
        let state = build_chain_state::<f64>(&sites, 2);
        let op = build_hadamard_mpo::<f64>(4);
        let partition = uniform_partition(&state, &selection);
        let preimage = ReconstructionTarget::from_partition(&partition).unwrap();

        for truncation in [None, Some(trunc)] {
            let opts = UniformMergeRefineOptions {
                coordinate_groups: Some(groups.clone()),
                truncation,
                sum_engine: SumEngine::Nary,
                ..Default::default()
            };
            let mut l1 = make_lanes(1);
            let mut l2 = make_lanes(2);
            let mut l4 = make_lanes(4);
            let r1 = schedule_merge_refine_uniform_on_lanes(
                &mut l1,
                &preimage,
                &0,
                &op,
                &selection,
                &SubsetOperatorOptions { unitary: true },
                &opts,
            )
            .unwrap();
            let r2 = schedule_merge_refine_uniform_on_lanes(
                &mut l2,
                &preimage,
                &0,
                &op,
                &selection,
                &SubsetOperatorOptions { unitary: true },
                &opts,
            )
            .unwrap();
            let r4 = schedule_merge_refine_uniform_on_lanes(
                &mut l4,
                &preimage,
                &0,
                &op,
                &selection,
                &SubsetOperatorOptions { unitary: true },
                &opts,
            )
            .unwrap();

            let s1 = result_bit_signature_f64(&r1);
            let s2 = result_bit_signature_f64(&r2);
            let s4 = result_bit_signature_f64(&r4);
            assert_eq!(s1, s2, "f64 1-lane vs 2-lane bit mismatch");
            assert_eq!(s1, s4, "f64 1-lane vs 4-lane bit mismatch");
            assert_eq!(r1.report().region_count, r2.report().region_count);
            assert_eq!(r1.report().additions, r4.report().additions);
        }
    }

    // Complex64 bit-for-bit across 1, 2, 4 lanes (both exact and truncated)
    {
        let state = build_complex_chain_state(&sites, 2);
        let op = build_hadamard_mpo::<Complex64>(4);
        let partition = uniform_partition(&state, &selection);
        let preimage = ReconstructionTarget::from_partition(&partition).unwrap();

        for truncation in [None, Some(trunc)] {
            let opts = UniformMergeRefineOptions {
                coordinate_groups: Some(groups.clone()),
                truncation,
                sum_engine: SumEngine::Binary,
                ..Default::default()
            };
            let mut l1 = make_lanes(1);
            let mut l2 = make_lanes(2);
            let mut l4 = make_lanes(4);
            let r1 = schedule_merge_refine_uniform_on_lanes(
                &mut l1,
                &preimage,
                &0,
                &op,
                &selection,
                &SubsetOperatorOptions { unitary: true },
                &opts,
            )
            .unwrap();
            let r2 = schedule_merge_refine_uniform_on_lanes(
                &mut l2,
                &preimage,
                &0,
                &op,
                &selection,
                &SubsetOperatorOptions { unitary: true },
                &opts,
            )
            .unwrap();
            let r4 = schedule_merge_refine_uniform_on_lanes(
                &mut l4,
                &preimage,
                &0,
                &op,
                &selection,
                &SubsetOperatorOptions { unitary: true },
                &opts,
            )
            .unwrap();

            let s1 = result_bit_signature_c64(&r1);
            let s2 = result_bit_signature_c64(&r2);
            let s4 = result_bit_signature_c64(&r4);
            assert_eq!(s1, s2, "c64 1-lane vs 2-lane bit mismatch");
            assert_eq!(s1, s4, "c64 1-lane vs 4-lane bit mismatch");
        }
    }
}

#[test]
fn uniform_output_regions_filter_and_validation() {
    let sites: Vec<DynIndex> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let groups = vec![
        CoordinateGroup::new(vec![sites[0].clone(), sites[1].clone()]),
        CoordinateGroup::new(vec![sites[2].clone(), sites[3].clone()]),
    ];
    let state = build_chain_state::<f64>(&sites, 2);
    let op = build_hadamard_mpo::<f64>(4);
    let partition = uniform_partition(&state, &sites);
    let preimage = ReconstructionTarget::from_partition(&partition).unwrap();

    let full = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions {
            coordinate_groups: Some(groups.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    let full_map: BTreeMap<_, _> = full
        .regions()
        .map(|(p, t)| (p.clone(), t[0].data().clone().to_dense().unwrap()))
        .collect();

    let wanted = vec![
        OutputRegion::per_axis([(1, 0), (2, 0b10)]),
        OutputRegion::per_axis([(2, 0b11), (1, 1)]),
    ];
    let filtered_opts = UniformMergeRefineOptions {
        coordinate_groups: Some(groups.clone()),
        output_regions: Some(wanted),
        ..Default::default()
    };

    let filtered_serial = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        &filtered_opts,
    )
    .unwrap();
    let mut lanes = make_lanes(2);
    let filtered_lanes = schedule_merge_refine_uniform_on_lanes(
        &mut lanes,
        &preimage,
        &0,
        &op,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        &filtered_opts,
    )
    .unwrap();

    assert_eq!(filtered_serial.report().stopped_regions, 0);
    assert!(filtered_serial.report().pruned_regions > 0);
    assert_eq!(
        filtered_serial.report().region_count,
        filtered_lanes.report().region_count
    );
    assert!(filtered_serial.report().region_count < full.report().region_count);
    for (proj, terms) in filtered_lanes.regions() {
        let expected = full_map.get(proj).expect("filtered region exists in full");
        let actual = terms[0].data().clone().to_dense().unwrap();
        assert!(actual.sub(expected).unwrap().maxabs() < 1e-12);
    }

    // Empty output_regions is rejected.
    let err = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions {
            coordinate_groups: Some(groups.clone()),
            output_regions: Some(Vec::new()),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::InvalidOptions { .. }));

    // output_depth exceeding longest axis is rejected.
    let err = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions {
            coordinate_groups: Some(groups.clone()),
            output_depth: Some(3),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::InvalidOptions { .. }));

    // Zero max_bond_dim in truncation is rejected.
    let err = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions {
            coordinate_groups: Some(groups),
            truncation: Some(TruncationOptions::default().with_max_bond_dim(0)),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::InvalidOptions { .. }));
}

#[test]
fn uniform_canonical_first_error_across_lane_counts() {
    let sites: Vec<DynIndex> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let groups = vec![
        CoordinateGroup::new(vec![sites[0].clone(), sites[1].clone()]),
        CoordinateGroup::new(vec![sites[2].clone(), sites[3].clone()]),
    ];
    let state = build_chain_state::<f64>(&sites, 2);
    let op = build_hadamard_mpo::<f64>(4);
    let partition = uniform_partition(&state, &sites);
    let preimage = ReconstructionTarget::from_partition(&partition).unwrap();

    // Limit of 1 byte causes every butterfly group sum to fail with GroupSumLimit.
    let opts = UniformMergeRefineOptions {
        coordinate_groups: Some(groups),
        group_sum_limit_bytes: 1,
        ..Default::default()
    };

    let err_serial = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        &opts,
    )
    .unwrap_err();
    assert!(matches!(
        err_serial,
        PartitionedTreeTNError::GroupSumLimit { .. }
    ));

    for n_lanes in [1usize, 2, 4] {
        let mut lanes = make_lanes(n_lanes);
        let err = schedule_merge_refine_uniform_on_lanes(
            &mut lanes,
            &preimage,
            &0,
            &op,
            &sites,
            &SubsetOperatorOptions { unitary: true },
            &opts,
        )
        .unwrap_err();
        assert_eq!(
            err.to_string(),
            err_serial.to_string(),
            "canonical first error mismatch on {n_lanes} lanes"
        );
    }
}

#[test]
fn uniform_lanes_zero_global_engine_entry() {
    let sites: Vec<DynIndex> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let groups = vec![
        CoordinateGroup::new(vec![sites[0].clone(), sites[1].clone()]),
        CoordinateGroup::new(vec![sites[2].clone(), sites[3].clone()]),
    ];
    let state = build_chain_state::<f64>(&sites, 2);
    let op = build_hadamard_mpo::<f64>(4);
    let partition = uniform_partition(&state, &sites);
    let preimage = ReconstructionTarget::from_partition(&partition).unwrap();

    let opts = UniformMergeRefineOptions {
        coordinate_groups: Some(groups),
        truncation: Some(
            TruncationOptions::default()
                .with_svd_policy(
                    SvdTruncationPolicy::new(1e-12)
                        .with_squared_values()
                        .with_discarded_tail_sum(),
                )
                .with_max_bond_dim(4),
        ),
        sum_engine: SumEngine::Nary,
        coverage: CoverageContract::Complete,
        ..Default::default()
    };

    let mut lanes = make_lanes(2);
    let (ready_tx, ready_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let hold = Duration::from_secs(15);
    let budget = Duration::from_secs(8);

    let holder = std::thread::spawn(move || {
        with_default_backend(|_global| {
            ready_tx.send(()).expect("signal global backend held");
            let _ = release_rx.recv_timeout(hold);
        });
    });
    ready_rx.recv().expect("global backend holder ready");

    let started = Instant::now();
    // Use unitary: false so even operator norm runs on the lane session.
    let result = schedule_merge_refine_uniform_on_lanes(
        &mut lanes,
        &preimage,
        &0,
        &op,
        &sites,
        &SubsetOperatorOptions { unitary: false },
        &opts,
    )
    .unwrap();
    let elapsed = started.elapsed();

    let _ = release_tx.send(());
    holder.join().expect("holder thread joined");

    assert!(
        elapsed < budget,
        "schedule_merge_refine_uniform_on_lanes took {elapsed:?} >= {budget:?} while global backend was held"
    );
    assert_eq!(result.report().stopped_regions, 0);
    assert_eq!(result.report().region_count, 16);
}
