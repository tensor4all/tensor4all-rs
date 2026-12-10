//! Integration tests for fixed-output-layout uniform merge-refine butterfly
//! scheduling (`schedule_merge_refine_uniform` and
//! `schedule_merge_refine_uniform_on_lanes`).

use std::collections::HashMap;
use std::num::NonZeroUsize;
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
        MergeRefineOptions, MergeRefineResult, OperatorApplication, OutputRegion,
        ReconstructionTarget, ReconstructionTolerance, SubsetOperatorOptions,
        UniformMergeRefineOptions,
    },
    GroupSum, PartitionedContractionOptions, PartitionedTreeTN, PartitionedTreeTNError, Projector,
    SubDomainTreeTN, SumEngine, TreeTN,
};
use tensor4all_tensorbackend::with_default_backend;
use tensor4all_treetn::{
    contraction::{ContractionMethod, ContractionOptions},
    ApplyOptions, IndexMapping, LinearOperator, TruncationOptions,
};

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

type BitSignature<B> = Vec<(Vec<(usize, usize)>, Vec<Vec<B>>)>;

/// Extract bitwise representation of every retained region in canonical order.
fn result_bit_signature_f64(result: &MergeRefineResult<usize>) -> BitSignature<u64> {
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

fn result_bit_signature_c64(result: &MergeRefineResult<usize>) -> BitSignature<(u64, u64)> {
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
        let preimage =
            ReconstructionTarget::from_partition(&partition, &mut CpuEngine::serial()).unwrap();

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
            &mut CpuEngine::serial(),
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
                merge_refine: MergeRefineOptions {
                    coordinate_groups: Some(groups.clone()),
                    ..Default::default()
                },
                contraction: PartitionedContractionOptions {
                    group_sum: GroupSum::Exact(sum_engine),
                    ..Default::default()
                },
                truncation: TruncationOptions::default(),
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
            assert_eq!(result.report().error_bound, 0.0);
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
            let err = dense.sub(&ref_dense).unwrap().maxabs().unwrap();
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
    let preimage =
        ReconstructionTarget::from_partition(&partition, &mut CpuEngine::serial()).unwrap();

    let exact = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        &selection,
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                coordinate_groups: Some(groups.clone()),
                ..Default::default()
            },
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
            merge_refine: MergeRefineOptions {
                coordinate_groups: Some(groups.clone()),
                ..Default::default()
            },
            contraction: PartitionedContractionOptions {
                group_sum: GroupSum::Exact(sum_engine),
                ..Default::default()
            },
            truncation: trunc,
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
        let reported_bound = res.report().error_bound;
        let dense = res
            .into_partition()
            .unwrap()
            .to_treetn()
            .unwrap()
            .to_dense()
            .unwrap();
        let abs_err = dense.sub(&exact_dense).unwrap().norm().unwrap();
        let rel = abs_err / exact_dense.norm().unwrap();
        assert!(rel < 1e-5, "engine={sum_engine:?} rel={rel}");
        assert!(
            abs_err <= reported_bound + 1e-12,
            "engine={sum_engine:?} abs_err={abs_err} exceeded reported_bound={reported_bound}"
        );
    }

    // Aggressive rank-1 cap forces non-trivial truncation error: verify
    // `report().error_bound > 0.0` and still bounds the actual dense error.
    let aggressive = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            coordinate_groups: Some(groups),
            ..Default::default()
        },
        truncation: TruncationOptions::default().with_max_bond_dim(1),
        ..Default::default()
    };
    let res = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        &selection,
        &SubsetOperatorOptions { unitary: true },
        &aggressive,
    )
    .unwrap();
    let reported_bound = res.report().error_bound;
    assert!(
        reported_bound > 0.0,
        "expected positive error_bound under rank-1 truncation, got {reported_bound}"
    );
    let dense = res
        .into_partition()
        .unwrap()
        .to_treetn()
        .unwrap()
        .to_dense()
        .unwrap();
    let abs_err = dense.sub(&exact_dense).unwrap().norm().unwrap();
    assert!(
        abs_err <= reported_bound + 1e-12,
        "abs_err={abs_err} exceeded reported_bound={reported_bound}"
    );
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
        let preimage =
            ReconstructionTarget::from_partition(&partition, &mut CpuEngine::serial()).unwrap();

        let opts = UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                output_depth: Some(bits_per_axis),
                coordinate_groups: Some(groups),
                ..Default::default()
            },
            contraction: PartitionedContractionOptions {
                group_sum: GroupSum::Exact(SumEngine::Nary),
                ..Default::default()
            },
            truncation: TruncationOptions::default()
                .with_svd_policy(
                    SvdTruncationPolicy::new(1e-12)
                        .with_squared_values()
                        .with_discarded_tail_sum(),
                )
                .with_max_bond_dim(2),
            ..Default::default()
        };

        let mut lanes = make_lanes(4);
        let result = schedule_merge_refine_uniform_on_lanes(
            &mut lanes,
            &preimage,
            &0,
            &op,
            &selection,
            &SubsetOperatorOptions { unitary: true },
            &opts,
            None,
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

    // f64 bit-for-bit across serial, 1, 2, 4 lanes (both exact and truncated)
    {
        let state = build_chain_state::<f64>(&sites, 2);
        let op = build_hadamard_mpo::<f64>(4);
        let partition = uniform_partition(&state, &selection);
        let preimage =
            ReconstructionTarget::from_partition(&partition, &mut CpuEngine::serial()).unwrap();

        for truncation in [TruncationOptions::default(), trunc] {
            let opts = UniformMergeRefineOptions {
                merge_refine: MergeRefineOptions {
                    coordinate_groups: Some(groups.clone()),
                    ..Default::default()
                },
                contraction: PartitionedContractionOptions {
                    group_sum: GroupSum::Exact(SumEngine::Nary),
                    ..Default::default()
                },
                truncation,
                ..Default::default()
            };
            let rs = schedule_merge_refine_uniform(
                &preimage,
                &0,
                &op,
                &selection,
                &SubsetOperatorOptions { unitary: true },
                &opts,
            )
            .unwrap();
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
                None,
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
                None,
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
                None,
            )
            .unwrap();

            let ss = result_bit_signature_f64(&rs);
            let s1 = result_bit_signature_f64(&r1);
            let s2 = result_bit_signature_f64(&r2);
            let s4 = result_bit_signature_f64(&r4);
            assert_eq!(ss, s1, "f64 serial vs 1-lane bit mismatch");
            assert_eq!(s1, s2, "f64 1-lane vs 2-lane bit mismatch");
            assert_eq!(s1, s4, "f64 1-lane vs 4-lane bit mismatch");
            assert_eq!(r1.report().region_count, r2.report().region_count);
            assert_eq!(r1.report().additions, r4.report().additions);
            assert_eq!(
                r1.report().error_bound.to_bits(),
                r4.report().error_bound.to_bits()
            );
        }
    }

    // Complex64 bit-for-bit across serial, 1, 2, 4 lanes (both exact and truncated)
    {
        let state = build_complex_chain_state(&sites, 2);
        let op = build_hadamard_mpo::<Complex64>(4);
        let partition = uniform_partition(&state, &selection);
        let preimage =
            ReconstructionTarget::from_partition(&partition, &mut CpuEngine::serial()).unwrap();

        for truncation in [TruncationOptions::default(), trunc] {
            let opts = UniformMergeRefineOptions {
                merge_refine: MergeRefineOptions {
                    coordinate_groups: Some(groups.clone()),
                    ..Default::default()
                },
                contraction: PartitionedContractionOptions {
                    group_sum: GroupSum::Exact(SumEngine::Binary),
                    ..Default::default()
                },
                truncation,
                ..Default::default()
            };
            let rs = schedule_merge_refine_uniform(
                &preimage,
                &0,
                &op,
                &selection,
                &SubsetOperatorOptions { unitary: true },
                &opts,
            )
            .unwrap();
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
                None,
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
                None,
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
                None,
            )
            .unwrap();

            let ss = result_bit_signature_c64(&rs);
            let s1 = result_bit_signature_c64(&r1);
            let s2 = result_bit_signature_c64(&r2);
            let s4 = result_bit_signature_c64(&r4);
            assert_eq!(ss, s1, "c64 serial vs 1-lane bit mismatch");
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
    let preimage =
        ReconstructionTarget::from_partition(&partition, &mut CpuEngine::serial()).unwrap();

    let full = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                coordinate_groups: Some(groups.clone()),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    let full_map: HashMap<_, _> = full
        .regions()
        .map(|(p, t)| (p.clone(), t[0].data().clone().to_dense().unwrap()))
        .collect();

    let wanted = vec![
        OutputRegion::per_axis([(1, 0), (2, 0b10)]),
        OutputRegion::per_axis([(2, 0b11), (1, 1)]),
    ];
    let filtered_opts = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            coordinate_groups: Some(groups.clone()),
            output_regions: Some(wanted),
            ..Default::default()
        },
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
        None,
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
        assert!(actual.sub(expected).unwrap().maxabs().unwrap() < 1e-12);
    }

    // Empty output_regions is rejected.
    let err = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                coordinate_groups: Some(groups.clone()),
                output_regions: Some(Vec::new()),
                ..Default::default()
            },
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
            merge_refine: MergeRefineOptions {
                coordinate_groups: Some(groups.clone()),
                output_depth: Some(3),
                ..Default::default()
            },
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
            merge_refine: MergeRefineOptions {
                coordinate_groups: Some(groups),
                ..Default::default()
            },
            truncation: TruncationOptions::default().with_max_bond_dim(0),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::InvalidOptions { .. }));
}

#[test]
fn uniform_rejects_ignored_adaptive_knobs() {
    let sites: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let state = build_chain_state::<f64>(&sites, 1);
    let op = build_hadamard_mpo::<f64>(2);
    let partition = uniform_partition(&state, &sites);
    let preimage =
        ReconstructionTarget::from_partition(&partition, &mut CpuEngine::serial()).unwrap();

    // Reject MergePolicy::RankGoal
    let err = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                merge_policy: MergePolicy::RankGoal(NonZeroUsize::new(4).unwrap()),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::InvalidOptions { .. }));

    // Reject MergePolicy::Tolerance
    let err = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                merge_policy: MergePolicy::Tolerance,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::InvalidOptions { .. }));

    // Reject OperatorApplication::Measured
    let err = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                application: OperatorApplication::Measured(ApplyOptions::zipup()),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::InvalidOptions { .. }));

    // Reject OperatorApplication::Certified
    let err = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                application: OperatorApplication::certified(0.5),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::InvalidOptions { .. }));

    // Reject ContractionMethod::Naive inside PartitionedContractionOptions
    let err = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions {
            contraction: PartitionedContractionOptions {
                contraction: ContractionOptions::new(ContractionMethod::Naive),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::InvalidOptions { .. }));

    // Reject approximate GroupSum inside PartitionedContractionOptions
    let err = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions {
            contraction: PartitionedContractionOptions {
                group_sum: GroupSum::fit_with_pairwise_seed(
                    tensor4all_partitionedtreetn::PairwiseSumOrder::Balanced,
                ),
                ..Default::default()
            },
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
    let preimage =
        ReconstructionTarget::from_partition(&partition, &mut CpuEngine::serial()).unwrap();

    // Limit of 1 byte causes every butterfly group sum to fail with GroupSumLimit.
    let opts = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            coordinate_groups: Some(groups),
            ..Default::default()
        },
        contraction: PartitionedContractionOptions {
            group_sum_limit_bytes: 1,
            ..Default::default()
        },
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
            None,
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
    let preimage =
        ReconstructionTarget::from_partition(&partition, &mut CpuEngine::serial()).unwrap();

    let opts = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            coordinate_groups: Some(groups),
            coverage: CoverageContract::Complete,
            ..Default::default()
        },
        contraction: PartitionedContractionOptions {
            group_sum: GroupSum::Exact(SumEngine::Nary),
            ..Default::default()
        },
        truncation: TruncationOptions::default()
            .with_svd_policy(
                SvdTruncationPolicy::new(1e-12)
                    .with_squared_values()
                    .with_discarded_tail_sum(),
            )
            .with_max_bond_dim(4),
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
        None,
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

#[test]
fn uniform_canonical_input_key_summation_order_is_pinned() {
    // 1-node, 2-bit state with non-associative binary sum values across the 4
    // canonical InputKeys [00, 01, 10, 11]: ((1.0 + 1e16) - 1e16) + 0.0 == 0.0
    // whereas reversed order yields ((0.0 - 1e16) + 1e16) + 1.0 == 1.0.
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    // Column-major over [s0, s1]:
    // (s0=0, s1=0) -> idx 0: 1.0
    // (s0=1, s1=0) -> idx 1: -1e16
    // (s0=0, s1=1) -> idx 2: 1e16
    // (s0=1, s1=1) -> idx 3: 0.0
    // InputKey order for single axis [s0, s1]: (0,0)=1.0, (0,1)=1e16, (1,0)=-1e16, (1,1)=0.0.
    // Use an all-ones rank-1 operator on each bit so every output coordinate
    // sums all 4 input leaves in canonical InputKey order.
    let state = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0.clone(), s1.clone()], vec![1.0, -1e16, 1e16, 0.0])
                .unwrap(),
        ],
        vec![0usize],
    )
    .unwrap();
    let partition = uniform_partition(&state, &[s0.clone(), s1.clone()]);
    let preimage =
        ReconstructionTarget::from_partition(&partition, &mut CpuEngine::serial()).unwrap();

    let mut tensors = Vec::new();
    let mut in_map = HashMap::new();
    let mut out_map = HashMap::new();
    let bond = DynIndex::new_dyn(1);
    for (i, b_inds) in [vec![bond.clone()], vec![bond]].into_iter().enumerate() {
        let in_int = DynIndex::new_dyn(2);
        let out_int = DynIndex::new_dyn(2);
        let in_true = DynIndex::new_dyn(2);
        let out_true = DynIndex::new_dyn(2);
        let mut inds = vec![in_int.clone(), out_int.clone()];
        inds.extend(b_inds);
        tensors.push(IdxTensor::from_dense(inds, vec![1.0_f64; 4]).unwrap());
        in_map.insert(
            i,
            IndexMapping {
                true_index: in_true,
                internal_index: in_int,
            },
        );
        out_map.insert(
            i,
            IndexMapping {
                true_index: out_true,
                internal_index: out_int,
            },
        );
    }
    let op = LinearOperator::new(
        TreeTN::from_tensors(tensors, vec![0usize, 1]).unwrap(),
        in_map,
        out_map,
    );

    // CoordinateGroup with 2 axes of 1 bit each merges all 4 siblings in one
    // level in canonical InputKey order [(0,0), (0,1), (1,0), (1,1)]:
    // (((1.0 + 1e16) - 1e16) + 0.0) == 0.0 (reversed order gives 1.0).
    let opts = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            coordinate_groups: Some(vec![
                CoordinateGroup::new(vec![s0.clone()]),
                CoordinateGroup::new(vec![s1.clone()]),
            ]),
            ..Default::default()
        },
        contraction: PartitionedContractionOptions {
            group_sum: GroupSum::Exact(SumEngine::Binary),
            ..Default::default()
        },
        truncation: TruncationOptions::default(),
        ..Default::default()
    };

    for n_lanes in [1usize, 2, 4] {
        let mut lanes = make_lanes(n_lanes);
        let res = schedule_merge_refine_uniform_on_lanes(
            &mut lanes,
            &preimage,
            &0,
            &op,
            &[s0.clone(), s1.clone()],
            &SubsetOperatorOptions { unitary: false },
            &opts,
            None,
        )
        .unwrap();
        let dense = res
            .into_partition()
            .unwrap()
            .to_treetn()
            .unwrap()
            .to_dense()
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_eq!(
            dense,
            vec![0.0; 4],
            "non-associative binary sum must follow canonical InputKey order on {n_lanes} lanes"
        );
    }
}

#[test]
fn uniform_lanes_zero_global_engine_entry_with_spectators_steiner_gap_and_product() {
    use std::sync::{Arc, Barrier};
    use std::time::{Duration, Instant};

    // Case A: 5-site chain with 1 leaf spectator (selection = sites[0..4]).
    let sites_leaf: Vec<DynIndex> = (0..5).map(|_| DynIndex::new_dyn(2)).collect();
    let tree_leaf = build_chain_state::<f64>(&sites_leaf, 2);
    let part_leaf = uniform_partition(&tree_leaf, &[sites_leaf[0].clone()]);
    let preimage_leaf =
        ReconstructionTarget::from_partition(&part_leaf, &mut CpuEngine::serial()).unwrap();
    let op_leaf = build_hadamard_mpo::<f64>(4);

    // Case B: 3-site chain with interior Steiner-gap spectator [s0, spec_mid, s1], selection = [s0, s1].
    let sites_gap: Vec<DynIndex> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let tree_gap = build_chain_state::<f64>(&sites_gap, 2);
    let part_gap = uniform_partition(&tree_gap, &[sites_gap[0].clone()]);
    let preimage_gap =
        ReconstructionTarget::from_partition(&part_gap, &mut CpuEngine::serial()).unwrap();
    let op_gap = build_hadamard_mpo::<f64>(2);

    // Case C: from_tensor_products preimage on 2 sites (same topology, disjoint site indices).
    let sites_prod: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let t_left = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense_compact(vec![sites_prod[0].clone()], vec![1.0_f64, 2.0]).unwrap(),
        ],
        vec![0usize],
    )
    .unwrap();
    let t_right = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense_compact(vec![sites_prod[1].clone()], vec![3.0_f64, 4.0]).unwrap(),
        ],
        vec![0usize],
    )
    .unwrap();
    let sub_left = SubDomainTreeTN::from_treetn(t_left).unwrap();
    let sub_right = SubDomainTreeTN::from_treetn(t_right).unwrap();
    let preimage_prod =
        ReconstructionTarget::from_tensor_products(vec![(sub_left, sub_right)]).unwrap();
    let op_prod = build_hadamard_mpo::<f64>(2);

    let mut lanes = make_lanes(2);
    let entered = Arc::new(Barrier::new(2));
    let entered_bg = Arc::clone(&entered);
    let hold_duration = Duration::from_millis(600);
    let holder = std::thread::spawn(move || {
        tensor4all_tensorbackend::with_default_backend(|_ctx| {
            entered_bg.wait();
            std::thread::sleep(hold_duration);
        });
    });

    entered.wait();
    let start = Instant::now();

    let res_leaf = schedule_merge_refine_uniform_on_lanes(
        &mut lanes,
        &preimage_leaf,
        &0,
        &op_leaf,
        &sites_leaf[0..4],
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions::default(),
        None,
    )
    .unwrap();
    let res_gap = schedule_merge_refine_uniform_on_lanes(
        &mut lanes,
        &preimage_gap,
        &0,
        &op_gap,
        &[sites_gap[0].clone(), sites_gap[2].clone()],
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions::default(),
        None,
    )
    .unwrap();
    let res_prod = schedule_merge_refine_uniform_on_lanes(
        &mut lanes,
        &preimage_prod,
        &0,
        &op_prod,
        &sites_prod,
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions::default(),
        None,
    )
    .unwrap();

    let elapsed = start.elapsed();
    holder.join().unwrap();

    assert!(
        elapsed < hold_duration,
        "uniform_on_lanes with spectators/Steiner-gap/product blocked on global backend ({elapsed:?} >= {hold_duration:?})"
    );
    assert_eq!(res_leaf.report().stopped_regions, 0);
    assert_eq!(res_gap.report().stopped_regions, 0);
    assert_eq!(res_prod.report().stopped_regions, 0);
    assert!(
        (res_gap.into_partition().unwrap().norm().unwrap() - tree_gap.clone().norm().unwrap())
            .abs()
            < 1e-10
    );
    assert!(
        (res_prod.into_partition().unwrap().norm().unwrap() - (5.0_f64 * 25.0).sqrt()).abs()
            < 1e-10
    );
}

#[test]
fn uniform_compute_error_bound_false_matches_true_and_skips_bound() {
    let sites: Vec<DynIndex> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let tree = build_chain_state::<f64>(&sites, 3);
    let partition = uniform_partition(&tree, &[sites[0].clone(), sites[1].clone()]);
    let preimage =
        ReconstructionTarget::from_partition(&partition, &mut CpuEngine::serial()).unwrap();
    let op = build_hadamard_mpo::<f64>(4);

    let trunc = TruncationOptions::default().with_max_bond_dim(1);
    let opts_with_bound = UniformMergeRefineOptions {
        truncation: trunc,
        compute_error_bound: true,
        ..Default::default()
    };
    let opts_without_bound = UniformMergeRefineOptions {
        truncation: trunc,
        compute_error_bound: false,
        ..Default::default()
    };

    let res_true_serial = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        &opts_with_bound,
    )
    .unwrap();
    let res_false_serial = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        &opts_without_bound,
    )
    .unwrap();

    let mut lanes = make_lanes(2);
    let res_false_lanes = schedule_merge_refine_uniform_on_lanes(
        &mut lanes,
        &preimage,
        &0,
        &op,
        &sites,
        &SubsetOperatorOptions { unitary: true },
        &opts_without_bound,
        None,
    )
    .unwrap();

    assert!(res_true_serial.report().error_bound > 0.0);
    assert_eq!(res_false_serial.report().error_bound, 0.0);
    assert_eq!(res_false_lanes.report().error_bound, 0.0);
    assert!(res_false_serial
        .report()
        .levels
        .iter()
        .all(|l| l.error_bound == 0.0));
    assert_eq!(
        res_true_serial.report().compressions,
        res_false_serial.report().compressions
    );
    assert_eq!(
        res_true_serial.report().compression_attempts,
        res_false_serial.report().compression_attempts
    );
    assert_eq!(
        res_true_serial.report().max_bond_dim,
        res_false_serial.report().max_bond_dim
    );

    let d_true = res_true_serial
        .into_partition()
        .unwrap()
        .to_treetn()
        .unwrap()
        .to_dense()
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    let d_false_serial = res_false_serial
        .into_partition()
        .unwrap()
        .to_treetn()
        .unwrap()
        .to_dense()
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    let d_false_lanes = res_false_lanes
        .into_partition()
        .unwrap()
        .to_treetn()
        .unwrap()
        .to_dense()
        .unwrap()
        .to_vec::<f64>()
        .unwrap();

    let bits = |v: &[f64]| -> Vec<u64> { v.iter().map(|x| x.to_bits()).collect() };
    assert_eq!(bits(&d_true), bits(&d_false_serial));
    assert_eq!(bits(&d_true), bits(&d_false_lanes));
}

#[test]
fn uniform_multi_spectator_streaming_matches_across_lane_counts_and_single_spectator() {
    // 5-site chain: 3 active sites (selection = sites[0..3]) + 2 spectator sites
    // (sites[3], sites[4]) => 4 independent spectator groups, each with 2 input
    // patches (split on sites[0]).
    // - n_lanes = 1, 2 => patches_per_spectator >= n_lanes => batch_size = 1 (4 batches)
    // - n_lanes = 4    => patches_per_spectator <  n_lanes => batch_size = 2 (2 batches)
    // - n_lanes = 8    => patches_per_spectator <  n_lanes => batch_size = 4 (1 batch)
    let sites: Vec<DynIndex> = (0..5).map(|_| DynIndex::new_dyn(2)).collect();
    let tree = build_chain_state::<f64>(&sites, 2);
    let partition = uniform_partition(
        &tree,
        &[sites[0].clone(), sites[3].clone(), sites[4].clone()],
    );
    let preimage =
        ReconstructionTarget::from_partition(&partition, &mut CpuEngine::serial()).unwrap();
    let op = build_hadamard_mpo::<f64>(3);
    let selection = &sites[0..3];

    for trunc in [
        TruncationOptions::default(),
        TruncationOptions::default().with_max_bond_dim(1),
    ] {
        let opts = UniformMergeRefineOptions {
            truncation: trunc,
            ..Default::default()
        };
        let rs = schedule_merge_refine_uniform(
            &preimage,
            &0,
            &op,
            selection,
            &SubsetOperatorOptions { unitary: true },
            &opts,
        )
        .unwrap();
        let ref_report = rs.report().clone();
        let ref_dense = rs
            .into_partition()
            .unwrap()
            .to_treetn()
            .unwrap()
            .to_dense()
            .unwrap();
        let ref_bits: Vec<u64> = ref_dense
            .to_vec::<f64>()
            .unwrap()
            .into_iter()
            .map(f64::to_bits)
            .collect();

        for n_lanes in [1usize, 2, 4, 8] {
            let mut lanes = make_lanes(n_lanes);
            let rl = schedule_merge_refine_uniform_on_lanes(
                &mut lanes,
                &preimage,
                &0,
                &op,
                selection,
                &SubsetOperatorOptions { unitary: true },
                &opts,
                None,
            )
            .unwrap();
            assert_eq!(
                rl.report().error_bound.to_bits(),
                ref_report.error_bound.to_bits(),
                "error_bound mismatch for n_lanes={n_lanes}"
            );
            assert_eq!(
                rl.report().work_items_per_level,
                ref_report.work_items_per_level
            );
            assert_eq!(rl.report().peak_work_items, ref_report.peak_work_items);
            assert_eq!(rl.report().additions, ref_report.additions);
            assert_eq!(rl.report().projections, ref_report.projections);
            assert_eq!(rl.report().compressions, ref_report.compressions);
            assert_eq!(rl.report().region_count, ref_report.region_count);

            let dense = rl
                .into_partition()
                .unwrap()
                .to_treetn()
                .unwrap()
                .to_dense()
                .unwrap();
            let bits: Vec<u64> = dense
                .to_vec::<f64>()
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect();
            assert_eq!(bits, ref_bits, "dense mismatch for n_lanes={n_lanes}");
        }

        // Verify exact match against running each spectator cell independently.
        let mut single_spectator_sum: Option<IdxTensor> = None;
        for s3 in 0..2usize {
            for s4 in 0..2usize {
                let spec_proj =
                    Projector::from_pairs([(sites[3].clone(), s3), (sites[4].clone(), s4)])
                        .unwrap();
                let sub_part = partition.restrict(&[spec_proj]).unwrap();
                let sub_preimage =
                    ReconstructionTarget::from_partition(&sub_part, &mut CpuEngine::serial())
                        .unwrap();
                let sub_res = schedule_merge_refine_uniform(
                    &sub_preimage,
                    &0,
                    &op,
                    selection,
                    &SubsetOperatorOptions { unitary: true },
                    &opts,
                )
                .unwrap();
                let sub_dense = sub_res
                    .into_partition()
                    .unwrap()
                    .to_treetn()
                    .unwrap()
                    .to_dense()
                    .unwrap();
                single_spectator_sum = Some(match single_spectator_sum {
                    None => sub_dense,
                    Some(acc) => acc.add(&sub_dense).unwrap(),
                });
            }
        }
        let diff = ref_dense
            .sub(&single_spectator_sum.unwrap())
            .unwrap()
            .norm()
            .unwrap();
        assert!(
            diff < 1e-12,
            "multi-spectator streaming diverged from single-spectator runs: diff={diff}"
        );
    }
}

#[test]
fn uniform_output_regions_by_spectator_triangular_pruning_and_lane_parity() {
    use std::collections::HashMap;
    use tensor4all_partitionedtreetn::reconstruction::OutputRegion;

    // Test both n_p = 4 (depth 2: 10 triangular vs 16 full) and
    // n_p = 8 (depth 3: 36 triangular vs 64 full).
    for depth in [2usize, 3usize] {
        let n_p = 1usize << depth;
        let expected_triangular = n_p * (n_p + 1) / 2;
        let full_box = n_p * n_p;

        // `depth` active bits (sites[0..depth]) + `depth` spectator bits (sites[depth..2*depth]).
        let sites: Vec<DynIndex> = (0..(2 * depth)).map(|_| DynIndex::new_dyn(2)).collect();
        let tree = build_chain_state::<f64>(&sites, 2);
        // Split on the MSB of the active axis and all spectator bits.
        let mut split_sites = vec![sites[0].clone()];
        split_sites.extend(sites[depth..].iter().cloned());
        let partition = uniform_partition(&tree, &split_sites);
        let preimage =
            ReconstructionTarget::from_partition(&partition, &mut CpuEngine::serial()).unwrap();
        let op = build_hadamard_mpo::<f64>(depth);
        let selection = &sites[0..depth];

        // Full-box reference transform.
        let full_res = schedule_merge_refine_uniform(
            &preimage,
            &0,
            &op,
            selection,
            &SubsetOperatorOptions { unitary: true },
            &UniformMergeRefineOptions::default(),
        )
        .unwrap();
        assert_eq!(full_res.report().region_count, full_box);

        // Build spectator-keyed triangular filter: for spectator p_0 in 0..n_p,
        // keep output prefixes p_1 in p_0..n_p (0 <= p_0 <= p_1 < n_p).
        let mut by_spectator: HashMap<Projector, Vec<OutputRegion>> = HashMap::new();
        let mut triangular_projectors: Vec<Projector> = Vec::new();
        for p0 in 0..n_p {
            let mut spec_pairs = Vec::with_capacity(depth);
            for bit_pos in 0..depth {
                let bit = (p0 >> (depth - 1 - bit_pos)) & 1;
                spec_pairs.push((sites[depth + bit_pos].clone(), bit));
            }
            let spec_proj = Projector::from_pairs(spec_pairs.clone()).unwrap();
            let regions: Vec<OutputRegion> =
                (p0..n_p).map(|p1| OutputRegion::new(depth, p1)).collect();
            by_spectator.insert(spec_proj, regions);

            // Output bits of selection are reversed: selection[depth - 1 - bit_pos].
            for p1 in p0..n_p {
                let mut full_pairs = spec_pairs.clone();
                for bit_pos in 0..depth {
                    let bit = (p1 >> (depth - 1 - bit_pos)) & 1;
                    full_pairs.push((selection[depth - 1 - bit_pos].clone(), bit));
                }
                triangular_projectors.push(Projector::from_pairs(full_pairs).unwrap());
            }
        }

        let opts = UniformMergeRefineOptions {
            output_regions_by_spectator: Some(by_spectator),
            ..Default::default()
        };
        let tri_serial = schedule_merge_refine_uniform(
            &preimage,
            &0,
            &op,
            selection,
            &SubsetOperatorOptions { unitary: true },
            &opts,
        )
        .unwrap();

        assert_eq!(tri_serial.report().region_count, expected_triangular);
        let expected_work_per_level: Vec<usize> = if depth == 2 {
            vec![8, 6, 10]
        } else {
            vec![16, 12, 20, 36]
        };
        assert_eq!(
            tri_serial.report().work_items_per_level,
            expected_work_per_level
        );
        assert!(
            tri_serial.report().peak_work_items < full_box,
            "expected peak_work_items ({}) < full_box ({full_box}) for depth={depth}",
            tri_serial.report().peak_work_items
        );
        assert!(tri_serial.report().pruned_regions > 0);

        let sum_partition_dense = |part: &PartitionedTreeTN<usize>| -> IdxTensor {
            part.iter()
                .map(|(_, sd)| sd.data().to_dense().unwrap())
                .reduce(|acc, t| acc.add(&t).unwrap())
                .unwrap()
        };
        let full_restricted_part = full_res
            .into_partition()
            .unwrap()
            .restrict(&triangular_projectors)
            .unwrap();
        let full_restricted_dense = sum_partition_dense(&full_restricted_part);
        let tri_report = tri_serial.report().clone();
        let tri_part = tri_serial.into_partition().unwrap();
        let tri_dense = sum_partition_dense(&tri_part);
        let diff = tri_dense
            .sub(&full_restricted_dense)
            .unwrap()
            .norm()
            .unwrap();
        assert!(
            diff < 1e-12,
            "triangular filtered transform diverged from restricted full-box: diff={diff}"
        );

        let ref_bits: Vec<u64> = tri_dense
            .to_vec::<f64>()
            .unwrap()
            .into_iter()
            .map(f64::to_bits)
            .collect();
        for n_lanes in [1usize, 2, 4, 8, 16] {
            let mut lanes = make_lanes(n_lanes);
            let tri_lanes = schedule_merge_refine_uniform_on_lanes(
                &mut lanes,
                &preimage,
                &0,
                &op,
                selection,
                &SubsetOperatorOptions { unitary: true },
                &opts,
                None,
            )
            .unwrap();
            assert_eq!(
                tri_lanes.report().work_items_per_level,
                tri_report.work_items_per_level
            );
            assert_eq!(tri_lanes.report().region_count, expected_triangular);
            assert_eq!(tri_lanes.report().pruned_regions, tri_report.pruned_regions);
            assert_eq!(
                tri_lanes.report().error_bound.to_bits(),
                tri_report.error_bound.to_bits()
            );
            let lane_part = tri_lanes.into_partition().unwrap();
            let lane_bits: Vec<u64> = sum_partition_dense(&lane_part)
                .to_vec::<f64>()
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect();
            assert_eq!(
                lane_bits, ref_bits,
                "lane parity mismatch for n_lanes={n_lanes}"
            );
        }
    }

    // Full-depth-split active input axis (depth = 3, all 3 active bits + 3 spectator bits
    // split => 64 Stage-0 leaves) must prune strictly at every level: [64, 48, 40, 36].
    let depth = 3usize;
    let n_p = 1usize << depth;
    let sites: Vec<DynIndex> = (0..(2 * depth)).map(|_| DynIndex::new_dyn(2)).collect();
    let tree = build_chain_state::<f64>(&sites, 2);
    let partition = uniform_partition(&tree, &sites);
    let preimage =
        ReconstructionTarget::from_partition(&partition, &mut CpuEngine::serial()).unwrap();
    let op = build_hadamard_mpo::<f64>(depth);
    let selection = &sites[0..depth];
    let mut by_spectator: HashMap<Projector, Vec<OutputRegion>> = HashMap::new();
    for p0 in 0..n_p {
        let mut spec_pairs = Vec::with_capacity(depth);
        for bit_pos in 0..depth {
            let bit = (p0 >> (depth - 1 - bit_pos)) & 1;
            spec_pairs.push((sites[depth + bit_pos].clone(), bit));
        }
        let spec_proj = Projector::from_pairs(spec_pairs).unwrap();
        let regions: Vec<OutputRegion> = (p0..n_p).map(|p1| OutputRegion::new(depth, p1)).collect();
        by_spectator.insert(spec_proj, regions);
    }
    let tri_full_split = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        selection,
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions {
            output_regions_by_spectator: Some(by_spectator),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        tri_full_split.report().work_items_per_level,
        vec![64, 48, 40, 36]
    );
}

#[test]
fn uniform_output_regions_by_spectator_edge_cases_and_validation() {
    use std::collections::HashMap;
    use tensor4all_partitionedtreetn::reconstruction::{MergeRefineOptions, OutputRegion};

    let sites: Vec<DynIndex> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let tree = build_chain_state::<f64>(&sites, 2);
    let partition = uniform_partition(&tree, &[sites[0].clone(), sites[2].clone()]);
    let preimage =
        ReconstructionTarget::from_partition(&partition, &mut CpuEngine::serial()).unwrap();
    let op = build_hadamard_mpo::<f64>(2);
    let selection = &sites[0..2];
    let spec0 = Projector::from_pairs([(sites[2].clone(), 0)]).unwrap();
    let spec1 = Projector::from_pairs([(sites[2].clone(), 1)]).unwrap();

    // 1. Spectator with empty region list and missing spectator are both pruned.
    let mut partial = HashMap::new();
    partial.insert(spec0.clone(), vec![]);
    let res_empty_spec = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        selection,
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions {
            output_regions_by_spectator: Some(partial),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(res_empty_spec.report().region_count, 0);
    assert_eq!(res_empty_spec.report().applied_operator_count, 0);
    assert_eq!(res_empty_spec.report().work_items_per_level[0], 0);
    assert_eq!(res_empty_spec.report().pruned_regions, 2);

    // 2. output_depth == Some(0) keeps only spectators with non-empty region lists.
    let mut keep_spec1 = HashMap::new();
    keep_spec1.insert(spec0.clone(), vec![]);
    keep_spec1.insert(spec1.clone(), vec![OutputRegion::new(1, 0)]);
    let res_depth0 = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        selection,
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                output_depth: Some(0),
                ..Default::default()
            },
            output_regions_by_spectator: Some(keep_spec1.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(res_depth0.report().region_count, 1);
    assert_eq!(res_depth0.report().pruned_regions, 1);
    assert_eq!(res_depth0.regions().next().unwrap().0, &spec1);

    // 3. Setting both merge_refine.output_regions and output_regions_by_spectator is rejected.
    let err_both = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        selection,
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                output_regions: Some(vec![OutputRegion::new(1, 0)]),
                ..Default::default()
            },
            output_regions_by_spectator: Some(keep_spec1),
            ..Default::default()
        },
    );
    assert!(matches!(
        err_both,
        Err(PartitionedTreeTNError::InvalidOptions { .. })
    ));

    // 4. Spectator key constraining a selected axis index is rejected.
    let mut bad_key = HashMap::new();
    bad_key.insert(
        Projector::from_pairs([(sites[0].clone(), 0)]).unwrap(),
        vec![OutputRegion::new(1, 0)],
    );
    let err_key = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        selection,
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions {
            output_regions_by_spectator: Some(bad_key),
            ..Default::default()
        },
    );
    assert!(matches!(
        err_key,
        Err(PartitionedTreeTNError::InvalidOptions { .. })
    ));

    // 5. Invalid OutputRegion inside output_regions_by_spectator is rejected.
    let mut bad_region = HashMap::new();
    bad_region.insert(spec0, vec![OutputRegion::new(3, 0)]);
    let err_region = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        selection,
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions {
            output_regions_by_spectator: Some(bad_region),
            ..Default::default()
        },
    );
    assert!(matches!(
        err_region,
        Err(PartitionedTreeTNError::InvalidOptions { .. })
    ));

    // 6. Unknown spectator key (unrelated index or mismatched cell) is rejected.
    let unrelated = DynIndex::new_dyn(2);
    let mut unknown_site_key = HashMap::new();
    unknown_site_key.insert(
        Projector::from_pairs([(unrelated, 0)]).unwrap(),
        vec![OutputRegion::new(1, 0)],
    );
    let err_unknown_site = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        selection,
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions {
            output_regions_by_spectator: Some(unknown_site_key),
            ..Default::default()
        },
    );
    assert!(matches!(
        err_unknown_site,
        Err(PartitionedTreeTNError::InvalidOptions { .. })
    ));

    let mut bare_key = HashMap::new();
    bare_key.insert(Projector::new(), vec![OutputRegion::new(1, 0)]);
    let err_bare_key = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        selection,
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions {
            output_regions_by_spectator: Some(bare_key),
            ..Default::default()
        },
    );
    assert!(matches!(
        err_bare_key,
        Err(PartitionedTreeTNError::InvalidOptions { .. })
    ));
}

fn sum_partition_dense(partition: &PartitionedTreeTN<usize>) -> IdxTensor {
    partition
        .iter()
        .map(|(_, sd)| sd.data().to_dense().unwrap())
        .reduce(|a, b| a.add(&b).unwrap())
        .unwrap()
}

#[test]
fn uniform_on_lanes_item_sites_grouping_bit_identical_to_serial() {
    let sites: Vec<DynIndex> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let tree = build_chain_state::<f64>(&sites, 3);
    // Project transformed-axis prefix (sites[0]) and both spectator sites (sites[2], sites[3]).
    let partition = uniform_partition(
        &tree,
        &[sites[0].clone(), sites[2].clone(), sites[3].clone()],
    );
    let preimage =
        ReconstructionTarget::from_partition(&partition, &mut CpuEngine::serial()).unwrap();
    let op = build_hadamard_mpo::<f64>(2);
    let selection = &sites[0..2];

    let exact_opts = UniformMergeRefineOptions::default();
    let trunc_opts = UniformMergeRefineOptions {
        truncation: TruncationOptions::default().with_max_bond_dim(2),
        ..Default::default()
    };

    let groupings: Vec<(&str, Option<Vec<DynIndex>>)> = vec![
        ("none", None),
        ("single-spectator", Some(vec![sites[2].clone()])),
        (
            "two-spectators-reversed",
            Some(vec![sites[3].clone(), sites[2].clone()]),
        ),
        (
            "duplicate-spectator",
            Some(vec![sites[2].clone(), sites[2].clone()]),
        ),
        ("empty-slice", Some(vec![])),
    ];

    for (mode, opts) in [("exact", &exact_opts), ("truncated", &trunc_opts)] {
        let serial = schedule_merge_refine_uniform(
            &preimage,
            &0,
            &op,
            selection,
            &SubsetOperatorOptions { unitary: true },
            opts,
        )
        .unwrap();
        let serial_report = serial.report().clone();
        let serial_bits: Vec<u64> = sum_partition_dense(&serial.into_partition().unwrap())
            .to_vec::<f64>()
            .unwrap()
            .into_iter()
            .map(f64::to_bits)
            .collect();

        for n_lanes in [1usize, 2, 4] {
            for (label, item_sites) in &groupings {
                let mut lanes = make_lanes(n_lanes);
                let result = schedule_merge_refine_uniform_on_lanes(
                    &mut lanes,
                    &preimage,
                    &0,
                    &op,
                    selection,
                    &SubsetOperatorOptions { unitary: true },
                    opts,
                    item_sites.as_deref(),
                )
                .unwrap();
                assert_eq!(
                    result.report().work_items_per_level,
                    serial_report.work_items_per_level,
                    "{mode}/{label}/lanes={n_lanes}: work_items_per_level mismatch"
                );
                assert_eq!(
                    result.report().error_bound.to_bits(),
                    serial_report.error_bound.to_bits(),
                    "{mode}/{label}/lanes={n_lanes}: error_bound mismatch"
                );
                let bits: Vec<u64> = sum_partition_dense(&result.into_partition().unwrap())
                    .to_vec::<f64>()
                    .unwrap()
                    .into_iter()
                    .map(f64::to_bits)
                    .collect();
                assert_eq!(
                    bits, serial_bits,
                    "{mode}/{label}/lanes={n_lanes}: dense output not bit-identical to serial"
                );
            }
        }
    }
}

#[test]
fn uniform_on_lanes_item_sites_with_pruned_and_skewed_items() {
    use std::collections::HashMap;
    use tensor4all_partitionedtreetn::reconstruction::OutputRegion;

    let sites: Vec<DynIndex> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let tree = build_chain_state::<f64>(&sites, 2);
    let partition = uniform_partition(
        &tree,
        &[sites[0].clone(), sites[2].clone(), sites[3].clone()],
    );
    let preimage =
        ReconstructionTarget::from_partition(&partition, &mut CpuEngine::serial()).unwrap();
    let op = build_hadamard_mpo::<f64>(2);
    let selection = &sites[0..2];

    // Skewed work across spectator items:
    // - sites[2] = 0, sites[3] = 0: completely pruned (empty)
    // - sites[2] = 0, sites[3] = 1: 1 cheap region
    // - sites[2] = 1, sites[3] = 0 & 1: all 4 regions
    let mut by_spectator: HashMap<Projector, Vec<OutputRegion>> = HashMap::new();
    let s00 = Projector::from_pairs([(sites[2].clone(), 0), (sites[3].clone(), 0)]).unwrap();
    let s01 = Projector::from_pairs([(sites[2].clone(), 0), (sites[3].clone(), 1)]).unwrap();
    let s10 = Projector::from_pairs([(sites[2].clone(), 1), (sites[3].clone(), 0)]).unwrap();
    let s11 = Projector::from_pairs([(sites[2].clone(), 1), (sites[3].clone(), 1)]).unwrap();
    by_spectator.insert(s00, vec![]);
    by_spectator.insert(s01, vec![OutputRegion::new(2, 0)]);
    let all_regions: Vec<OutputRegion> = (0..4).map(|p| OutputRegion::new(2, p)).collect();
    by_spectator.insert(s10, all_regions.clone());
    by_spectator.insert(s11, all_regions);

    let opts = UniformMergeRefineOptions {
        output_regions_by_spectator: Some(by_spectator),
        ..Default::default()
    };

    let serial = schedule_merge_refine_uniform(
        &preimage,
        &0,
        &op,
        selection,
        &SubsetOperatorOptions { unitary: true },
        &opts,
    )
    .unwrap();
    let serial_bits: Vec<u64> = sum_partition_dense(&serial.into_partition().unwrap())
        .to_vec::<f64>()
        .unwrap()
        .into_iter()
        .map(f64::to_bits)
        .collect();

    for n_lanes in [1usize, 2, 4] {
        for item_sites in [None, Some(std::slice::from_ref(&sites[2]))] {
            let mut lanes = make_lanes(n_lanes);
            let res = schedule_merge_refine_uniform_on_lanes(
                &mut lanes,
                &preimage,
                &0,
                &op,
                selection,
                &SubsetOperatorOptions { unitary: true },
                &opts,
                item_sites,
            )
            .unwrap();
            let bits: Vec<u64> = sum_partition_dense(&res.into_partition().unwrap())
                .to_vec::<f64>()
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect();
            assert_eq!(
                bits, serial_bits,
                "skewed/pruned item_sites={item_sites:?} n_lanes={n_lanes} diverged from serial"
            );
        }
    }
}

#[test]
fn uniform_on_lanes_item_sites_validation_errors() {
    let sites: Vec<DynIndex> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let tree = build_chain_state::<f64>(&sites, 2);
    // Project sites[0] (transformed axis) and sites[2] (spectator); leave sites[3] unprojected.
    let partition = uniform_partition(&tree, &[sites[0].clone(), sites[2].clone()]);
    let preimage =
        ReconstructionTarget::from_partition(&partition, &mut CpuEngine::serial()).unwrap();
    let op = build_hadamard_mpo::<f64>(2);
    let selection = &sites[0..2];
    let opts = UniformMergeRefineOptions::default();

    // 1. Transformed-axis site (projected by every patch) -> ItemSitesNotSpectators.
    let mut lanes = make_lanes(2);
    let err = schedule_merge_refine_uniform_on_lanes(
        &mut lanes,
        &preimage,
        &0,
        &op,
        selection,
        &SubsetOperatorOptions { unitary: true },
        &opts,
        Some(std::slice::from_ref(&sites[0])),
    )
    .expect_err("transformed-axis site in item_sites must fail");
    assert!(
        matches!(err, PartitionedTreeTNError::ItemSitesNotSpectators { ref index } if *index == sites[0]),
        "expected ItemSitesNotSpectators(sites[0]), got {err:?}"
    );

    // 2. Outside-layout site -> InvalidItemSites.
    let foreign = DynIndex::new_dyn(2);
    let err = schedule_merge_refine_uniform_on_lanes(
        &mut lanes,
        &preimage,
        &0,
        &op,
        selection,
        &SubsetOperatorOptions { unitary: true },
        &opts,
        Some(std::slice::from_ref(&foreign)),
    )
    .expect_err("outside-layout site in item_sites must fail");
    assert!(
        matches!(err, PartitionedTreeTNError::InvalidItemSites { ref index } if *index == foreign),
        "expected InvalidItemSites(foreign), got {err:?}"
    );

    // 3. Unprojected spectator site in layout -> InvalidItemSites.
    let err = schedule_merge_refine_uniform_on_lanes(
        &mut lanes,
        &preimage,
        &0,
        &op,
        selection,
        &SubsetOperatorOptions { unitary: true },
        &opts,
        Some(std::slice::from_ref(&sites[3])),
    )
    .expect_err("unprojected spectator site in item_sites must fail");
    assert!(
        matches!(err, PartitionedTreeTNError::InvalidItemSites { ref index } if *index == sites[3]),
        "expected InvalidItemSites(sites[3]), got {err:?}"
    );

    // 4. Partially projected spectator site -> InvalidItemSites.
    let p_a = Projector::from_pairs([
        (sites[0].clone(), 0),
        (sites[2].clone(), 0),
        (sites[3].clone(), 0),
    ])
    .unwrap();
    let p_b = Projector::from_pairs([
        (sites[0].clone(), 0),
        (sites[2].clone(), 0),
        (sites[3].clone(), 1),
    ])
    .unwrap();
    let p_c = Projector::from_pairs([(sites[0].clone(), 1), (sites[2].clone(), 0)]).unwrap();
    let full = SubDomainTreeTN::from_treetn(tree.clone()).unwrap();
    let partial = PartitionedTreeTN::from_subdomains(vec![
        full.project(&p_a).unwrap().unwrap(),
        full.project(&p_b).unwrap().unwrap(),
        full.project(&p_c).unwrap().unwrap(),
    ])
    .unwrap();
    let partial_preimage =
        ReconstructionTarget::from_partition(&partial, &mut CpuEngine::serial()).unwrap();
    let err = schedule_merge_refine_uniform_on_lanes(
        &mut lanes,
        &partial_preimage,
        &0,
        &op,
        selection,
        &SubsetOperatorOptions { unitary: true },
        &opts,
        Some(std::slice::from_ref(&sites[3])),
    )
    .expect_err("partially projected spectator site in item_sites must fail");
    assert!(
        matches!(err, PartitionedTreeTNError::InvalidItemSites { ref index } if *index == sites[3]),
        "expected InvalidItemSites(sites[3]), got {err:?}"
    );
}
