//! Integration tests for static variable-depth (dyadic graded) output tilings
//! and heterogeneous-depth input-merge continuation in the uniform butterfly
//! Fourier transform.

use std::collections::HashMap;
use std::f64::consts::PI;

use num_complex::Complex64;
use tensor4all_core::{DynIndex, IdxTensor, SvdTruncationPolicy, TensorVectorSpace};
use tensor4all_partitionedtreetn::{
    reconstruction::{
        AxisOrder, MergeBudget, MergeRefineOptions, OperatorApplication, OutputRegion,
        ReconstructionTolerance, UniformMergeRefineOptions,
    },
    PartitionedTreeTN, Projector, SubDomainTreeTN, TenferroLanes,
};
use tensor4all_quanticstransform::{
    patched_fourier_transform_uniform, patched_fourier_transform_uniform_on_lanes, FourierOptions,
};
use tensor4all_tensorbackend::CpuEngine;
use tensor4all_treetn::{TreeTN, TruncationOptions};

/// Disjoint dyadic graded tiling of `[0, 2^R)` around `0 mod 2^R` with
/// depths `2..=max_depth` (`2 * max_depth` regions, Kraft sum = 1).
fn graded_periodic_regions(max_depth: usize) -> Vec<OutputRegion> {
    assert!(max_depth >= 2);
    let mut regions = Vec::with_capacity(2 * max_depth);
    for d in 2..max_depth {
        regions.push(OutputRegion::new(d, 1));
        regions.push(OutputRegion::new(d, (1usize << d) - 2));
    }
    regions.push(OutputRegion::new(max_depth, 0));
    regions.push(OutputRegion::new(max_depth, 1));
    regions.push(OutputRegion::new(max_depth, (1usize << max_depth) - 2));
    regions.push(OutputRegion::new(max_depth, (1usize << max_depth) - 1));
    regions
}

fn uniform_regions(depth: usize) -> Vec<OutputRegion> {
    (0..(1usize << depth))
        .map(|prefix| OutputRegion::new(depth, prefix))
        .collect()
}

fn build_chain_from_dense(sites: &[DynIndex], values: &[Complex64]) -> TreeTN<IdxTensor, usize> {
    let full = IdxTensor::from_dense_compact(sites.to_vec(), values.to_vec()).expect("dense");
    let mut tree = TreeTN::new();
    tree.add_tensor(0, full).expect("single node");
    let mut target = tensor4all_treetn::SiteIndexNetwork::new();
    for (i, site) in sites.iter().enumerate() {
        target
            .add_node(i, std::collections::HashSet::from([site.clone()]))
            .expect("node");
        if i > 0 {
            target.add_edge(&(i - 1), &i).expect("edge");
        }
    }
    tree.restructure_to(&target, &tensor4all_treetn::RestructureOptions::default())
        .expect("restructure")
}

fn partition_by_regions(
    tree: &TreeTN<IdxTensor, usize>,
    axes: &[Vec<DynIndex>],
    regions: &[OutputRegion],
) -> PartitionedTreeTN<usize> {
    let base = SubDomainTreeTN::from_treetn(tree.clone()).expect("base");
    let mut parts = Vec::with_capacity(regions.len());
    for region in regions {
        let mut proj = Projector::new();
        for (axis, &(depth, prefix)) in axes.iter().zip(region.axes()) {
            for (pos, site) in axis.iter().enumerate().take(depth) {
                let bit = (prefix >> (depth - 1 - pos)) & 1;
                proj.insert(site.clone(), bit).expect("insert");
            }
        }
        if let Some(sub) = base.project(&proj).expect("project") {
            parts.push(sub);
        }
    }
    PartitionedTreeTN::from_subdomains(parts).expect("partition")
}

fn dense_1d_dft(input: &[Complex64], forward: bool) -> Vec<Complex64> {
    let n = input.len();
    let r = n.trailing_zeros() as usize;
    let bit_rev = |v: usize| -> usize { v.reverse_bits() >> (usize::BITS as usize - r) };
    let sign = if forward { -1.0 } else { 1.0 };
    let scale = (n as f64).sqrt().recip();
    let mut out = vec![Complex64::new(0.0, 0.0); n];
    // `IdxTensor::from_dense_compact` is column-major: `sites[0]` (MSB of quantics
    // coordinate `j`) is the fastest-varying flat-buffer axis, so flat index `flat`
    // corresponds to quantics coordinate `j = bit_rev(flat)`.
    for (flat_k, slot) in out.iter_mut().enumerate() {
        let k = bit_rev(flat_k);
        let mut acc = Complex64::new(0.0, 0.0);
        for (flat_j, &val) in input.iter().enumerate() {
            let j = bit_rev(flat_j);
            let angle = sign * 2.0 * PI * ((j * k) as f64) / (n as f64);
            acc += val * Complex64::from_polar(1.0, angle);
        }
        *slot = acc * scale;
    }
    out
}

fn partition_to_dense(part: &PartitionedTreeTN<usize>, sites: &[DynIndex]) -> Vec<Complex64> {
    let full = part.to_dense::<Complex64>().expect("to_dense");
    let permuted = full.permute_indices(sites).expect("permute");
    permuted.to_vec::<Complex64>().expect("c64")
}

fn max_abs_diff(a: &[Complex64], b: &[Complex64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x - *y).norm())
        .fold(0.0_f64, f64::max)
}

/// Rank-1 QTT for `f(x) = exp(-alpha * x)` (or reversed `exp(-alpha * (2^R - 1 - x))`)
/// without any dense `2^R` allocation.
fn rank1_exp_qtt(sites: &[DynIndex], alpha: f64, reverse: bool) -> TreeTN<IdxTensor, usize> {
    let r = sites.len();
    let mut tree = TreeTN::new();
    let mut prev_bond: Option<DynIndex> = None;
    for (j, site) in sites.iter().enumerate() {
        let weight = 2.0_f64.powi((r - 1 - j) as i32);
        let (v0, v1) = if reverse {
            ((-alpha * weight).exp(), 1.0)
        } else {
            (1.0, (-alpha * weight).exp())
        };
        let mut inds = Vec::with_capacity(3);
        if let Some(left) = prev_bond.clone() {
            inds.push(left);
        }
        inds.push(site.clone());
        let next_bond = if j + 1 < r {
            let b = DynIndex::new_dyn(1);
            inds.push(b.clone());
            Some(b)
        } else {
            None
        };
        let tensor = IdxTensor::from_dense_compact(
            inds,
            vec![Complex64::new(v0, 0.0), Complex64::new(v1, 0.0)],
        )
        .expect("core");
        tree.add_tensor(j, tensor).expect("node");
        if let Some(left) = prev_bond {
            let prev_node = tree.node_index(&(j - 1)).expect("prev");
            let cur_node = tree.node_index(&j).expect("cur");
            tree.connect(prev_node, &left, cur_node, &left)
                .expect("connect");
        }
        prev_bond = next_bond;
    }
    tree
}

#[test]
fn dense_1d_parity_uniform_graded_roundtrip_r6_and_r8() {
    for (r, d_in, d_graded_max) in [(6usize, 3usize, 5usize), (8usize, 4usize, 7usize)] {
        let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
        let n = 1usize << r;
        let input: Vec<Complex64> = (0..n)
            .map(|j| {
                let x = (j as f64) / (n as f64);
                Complex64::new((2.0 * PI * 3.0 * x).cos() + 0.3 * x, (-x).sin())
            })
            .collect();
        let tree = build_chain_from_dense(&sites, &input);
        let uniform_in =
            partition_by_regions(&tree, std::slice::from_ref(&sites), &uniform_regions(d_in));
        let graded_targets = graded_periodic_regions(d_graded_max);

        // Forward: uniform (d_in) -> graded (2..=d_graded_max), which has BOTH
        // outer shells (d_out = 2 < d_in) AND inner shells (d_out = d_graded_max > d_in).
        let fwd_opts = UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                output_depth: Some(d_graded_max.max(d_in)),
                output_regions: Some(graded_targets.clone()),
                ..Default::default()
            },
            stop_at_output_regions: true,
            ..Default::default()
        };
        let fwd = patched_fourier_transform_uniform(
            &uniform_in,
            &0,
            std::slice::from_ref(&sites),
            FourierOptions::forward(),
            &fwd_opts,
        )
        .expect("forward uniform->graded");
        assert_eq!(fwd.report().region_count, graded_targets.len());
        let graded_part = fwd.into_partition().expect("single term per region");

        // Compare against dense 1D DFT (note output bits are bit-reversed on `sites`).
        let rev_sites: Vec<DynIndex> = sites.iter().rev().cloned().collect();
        let expected_fwd = dense_1d_dft(&input, true);
        let actual_fwd = partition_to_dense(&graded_part, &rev_sites);
        let fwd_err = max_abs_diff(&actual_fwd, &expected_fwd);
        assert!(
            fwd_err < 1.0e-12,
            "R={r} uniform->graded dense parity err={fwd_err}"
        );

        // Inverse: graded (2..=d_graded_max) -> uniform (d_in) via input-only merge continuation.
        let inv_opts = UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                output_depth: Some(d_graded_max.max(d_in)),
                output_regions: Some(uniform_regions(d_in)),
                ..Default::default()
            },
            stop_at_output_regions: true,
            ..Default::default()
        };
        let inv = patched_fourier_transform_uniform(
            &graded_part,
            &0,
            &[rev_sites],
            FourierOptions::inverse(),
            &inv_opts,
        )
        .expect("inverse graded->uniform");
        assert_eq!(inv.report().region_count, 1usize << d_in);
        let back_part = inv.into_partition().expect("single term per region");
        let actual_back = partition_to_dense(&back_part, &sites);
        let back_err = max_abs_diff(&actual_back, &input);
        assert!(
            back_err < 1.0e-12,
            "R={r} graded->uniform round-trip err={back_err}"
        );
    }
}

#[test]
fn dense_2d_parity_graded_fused_and_sequential_r6() {
    // 2D 3x3-bit (64-point) transform with uniform(d=2) -> graded(2..=3) -> uniform(d=2)
    // testing both AxisOrder::Fused and AxisOrder::Sequential.
    let ax0: Vec<DynIndex> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let ax1: Vec<DynIndex> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let mut all_sites = ax0.clone();
    all_sites.extend(ax1.iter().cloned());
    let input: Vec<Complex64> = (0..64)
        .map(|i| Complex64::new(((i * 7 + 3) as f64).sin(), ((i * 5 + 1) as f64).cos()))
        .collect();
    let tree = build_chain_from_dense(&all_sites, &input);
    let init_regions: Vec<OutputRegion> = (0..4)
        .flat_map(|p0| (0..4).map(move |p1| OutputRegion::per_axis([(2, p0), (2, p1)])))
        .collect();
    let state = partition_by_regions(&tree, &[ax0.clone(), ax1.clone()], &init_regions);

    let g1d = graded_periodic_regions(3);
    let g2d: Vec<OutputRegion> = g1d
        .iter()
        .flat_map(|r0| {
            g1d.iter()
                .map(|r1| OutputRegion::per_axis([r0.axes()[0], r1.axes()[0]]))
        })
        .collect();

    for axis_order in [AxisOrder::Fused, AxisOrder::Sequential] {
        let trunc = TruncationOptions::default().with_svd_policy(SvdTruncationPolicy::new(1.0e-13));
        let fwd_opts = UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                output_depth: Some(3),
                output_regions: Some(g2d.clone()),
                ..Default::default()
            },
            stop_at_output_regions: true,
            truncation: trunc,
            axis_order,
            ..Default::default()
        };
        let fwd_res = patched_fourier_transform_uniform(
            &state,
            &0,
            &[ax0.clone(), ax1.clone()],
            FourierOptions::forward(),
            &fwd_opts,
        )
        .expect("2D forward");
        assert_eq!(fwd_res.report().region_count, g2d.len());
        let fwd = fwd_res.into_partition().expect("2D forward partition");
        // Verify variable-depth projectors are preserved (both depth-2 and depth-3 patches).
        let ax0_depths: std::collections::BTreeSet<usize> = fwd
            .values()
            .map(|sd| {
                ax0.iter()
                    .filter(|idx| sd.projector().get(idx).is_some())
                    .count()
            })
            .collect();
        assert_eq!(ax0_depths, std::collections::BTreeSet::from([2, 3]));

        let rev0: Vec<DynIndex> = ax0.iter().rev().cloned().collect();
        let rev1: Vec<DynIndex> = ax1.iter().rev().cloned().collect();
        let inv_opts = UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                output_depth: Some(3),
                output_regions: Some(init_regions.clone()),
                ..Default::default()
            },
            stop_at_output_regions: true,
            truncation: trunc,
            axis_order,
            ..Default::default()
        };
        let back_res = patched_fourier_transform_uniform(
            &fwd,
            &0,
            &[rev0, rev1],
            FourierOptions::inverse(),
            &inv_opts,
        )
        .expect("2D inverse");
        assert_eq!(back_res.report().region_count, init_regions.len());
        let back = back_res.into_partition().expect("2D inverse partition");

        let actual = partition_to_dense(&back, &all_sites);
        let err = max_abs_diff(&actual, &input);
        assert!(err < 1.0e-12, "2D {axis_order:?} round-trip err={err}");
    }
}

#[test]
fn dense_2d_non_cartesian_fused_preserves_exact_target_regions() {
    let ax0: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let ax1: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let mut all_sites = ax0.clone();
    all_sites.extend(ax1.iter().cloned());
    let input: Vec<Complex64> = (0..16)
        .map(|i| Complex64::new(((i * 5 + 1) as f64).sin(), ((i * 3 + 2) as f64).cos()))
        .collect();
    let tree = build_chain_from_dense(&all_sites, &input);
    let init_regions = vec![OutputRegion::per_axis([(0, 0), (0, 0)])];
    let state = partition_by_regions(&tree, &[ax0.clone(), ax1.clone()], &init_regions);

    // Case 1: 3-region non-Cartesian guillotine tiling (one half unsplit on axis 1).
    let tiling3 = vec![
        OutputRegion::per_axis([(1, 0), (1, 0)]),
        OutputRegion::per_axis([(1, 0), (1, 1)]),
        OutputRegion::per_axis([(1, 1), (0, 0)]),
    ];
    // Case 2: 6-region asymmetric corner refinement.
    let tiling6 = vec![
        OutputRegion::per_axis([(2, 0), (2, 0)]),
        OutputRegion::per_axis([(2, 0), (2, 1)]),
        OutputRegion::per_axis([(2, 1), (1, 0)]),
        OutputRegion::per_axis([(1, 0), (1, 1)]),
        OutputRegion::per_axis([(1, 1), (1, 0)]),
        OutputRegion::per_axis([(1, 1), (1, 1)]),
    ];

    // Case 3: 4-region anisotropic multi-step guillotine tiling (deferred Axis 1 cut).
    let tiling4 = vec![
        OutputRegion::per_axis([(2, 0), (1, 0)]),
        OutputRegion::per_axis([(2, 0), (1, 1)]),
        OutputRegion::per_axis([(2, 1), (0, 0)]),
        OutputRegion::per_axis([(1, 1), (0, 0)]),
    ];

    let rev0: Vec<DynIndex> = ax0.iter().rev().cloned().collect();
    let rev1: Vec<DynIndex> = ax1.iter().rev().cloned().collect();
    for (name, targets, depth) in [
        ("3-region", tiling3, 1usize),
        ("4-region-anisotropic", tiling4, 2usize),
        ("6-region", tiling6, 2usize),
    ] {
        let fwd_opts = UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                output_depth: Some(depth),
                output_regions: Some(targets.clone()),
                ..Default::default()
            },
            stop_at_output_regions: true,
            axis_order: AxisOrder::Fused,
            ..Default::default()
        };
        let fwd = patched_fourier_transform_uniform(
            &state,
            &0,
            &[ax0.clone(), ax1.clone()],
            FourierOptions::forward(),
            &fwd_opts,
        )
        .expect("non-Cartesian 2D forward");
        assert_eq!(
            fwd.report().region_count,
            targets.len(),
            "{name}: must preserve exact non-Cartesian target region count without over-splitting"
        );
        let fwd_part = fwd.into_partition().expect("partition");

        // Round-trip back to unsplit root and verify < 1e-12 dense parity.
        let inv_opts = UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                output_depth: Some(depth),
                output_regions: Some(init_regions.clone()),
                ..Default::default()
            },
            stop_at_output_regions: true,
            axis_order: AxisOrder::Fused,
            ..Default::default()
        };
        let back = patched_fourier_transform_uniform(
            &fwd_part,
            &0,
            &[rev0.clone(), rev1.clone()],
            FourierOptions::inverse(),
            &inv_opts,
        )
        .expect("non-Cartesian 2D inverse")
        .into_partition()
        .expect("back partition");
        let err = max_abs_diff(&partition_to_dense(&back, &all_sites), &input);
        assert!(err < 1.0e-12, "{name}: round-trip err={err}");
    }
}

#[test]
fn sequential_unequal_axes_clamps_output_split_depth() {
    // Axis 0 has 2 bits, Axis 1 has 3 bits; output_split_depth = Some(3) exceeds
    // Axis 0's length and must be clamped per axis in AxisOrder::Sequential.
    let ax0: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let ax1: Vec<DynIndex> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let mut all_sites = ax0.clone();
    all_sites.extend(ax1.iter().cloned());
    let input: Vec<Complex64> = (0..32)
        .map(|i| Complex64::new(((i * 3 + 1) as f64).cos(), ((i * 2 + 5) as f64).sin()))
        .collect();
    let tree = build_chain_from_dense(&all_sites, &input);
    let state = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(tree).expect("sd"))
        .expect("state");

    let opts = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            output_depth: Some(3),
            output_split_depth: Some(3),
            ..Default::default()
        },
        axis_order: AxisOrder::Sequential,
        ..Default::default()
    };
    let fwd = patched_fourier_transform_uniform(
        &state,
        &0,
        &[ax0.clone(), ax1.clone()],
        FourierOptions::forward(),
        &opts,
    )
    .expect("unequal-axes sequential with output_split_depth");
    assert_eq!(fwd.report().region_count, 32);
    let fwd_part = fwd.into_partition().expect("fwd partition");

    let rev0: Vec<DynIndex> = ax0.iter().rev().cloned().collect();
    let rev1: Vec<DynIndex> = ax1.iter().rev().cloned().collect();
    let back = patched_fourier_transform_uniform(
        &fwd_part,
        &0,
        &[rev0, rev1],
        FourierOptions::inverse(),
        &opts,
    )
    .expect("unequal-axes sequential inverse")
    .into_partition()
    .expect("back partition");
    let err = max_abs_diff(&partition_to_dense(&back, &all_sites), &input);
    assert!(err < 1.0e-12, "unequal-axes sequential err={err}");
}

#[test]
fn fast_graded_roundtrip_r10_with_volume_budget() {
    let (r, d_in, d_max) = (10usize, 3usize, 7usize);
    let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    let alpha = 1.0e-2_f64;
    let tree = rank1_exp_qtt(&sites, alpha, false);
    let uniform_in =
        partition_by_regions(&tree, std::slice::from_ref(&sites), &uniform_regions(d_in));
    let in_norm = uniform_in.norm().expect("in norm");

    let graded_targets = graded_periodic_regions(d_max);
    let fwd_opts = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            output_depth: Some(d_max),
            output_regions: Some(graded_targets.clone()),
            ..Default::default()
        },
        stop_at_output_regions: true,
        merge_budget: MergeBudget::Volume {
            cutoff: 1.0e-24,
            reference_norm_squared: None,
        },
        truncation: TruncationOptions::default()
            .with_svd_policy(SvdTruncationPolicy::new(1.0e-13))
            .with_max_bond_dim(32),
        compute_error_bound: false,
        ..Default::default()
    };
    let fwd = patched_fourier_transform_uniform(
        &uniform_in,
        &0,
        std::slice::from_ref(&sites),
        FourierOptions::forward(),
        &fwd_opts,
    )
    .expect("R=10 forward");
    assert!(fwd.report().region_count <= graded_targets.len());
    let graded_part = fwd.into_partition().expect("R=10 forward partition");

    let rev_sites: Vec<DynIndex> = sites.iter().rev().cloned().collect();
    let inv_opts = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            output_depth: Some(d_max),
            output_regions: Some(uniform_regions(d_in)),
            ..Default::default()
        },
        stop_at_output_regions: true,
        merge_budget: MergeBudget::Volume {
            cutoff: 1.0e-24,
            reference_norm_squared: None,
        },
        truncation: TruncationOptions::default()
            .with_svd_policy(SvdTruncationPolicy::new(1.0e-13))
            .with_max_bond_dim(32),
        compute_error_bound: false,
        ..Default::default()
    };
    let inv = patched_fourier_transform_uniform(
        &graded_part,
        &0,
        &[rev_sites],
        FourierOptions::inverse(),
        &inv_opts,
    )
    .expect("R=10 inverse");
    let back_part = inv.into_partition().expect("R=10 inverse partition");
    let diff_norm = back_part
        .sub(&uniform_in)
        .expect("sub")
        .norm()
        .expect("diff norm");
    let rel_err = diff_norm / in_norm;
    assert!(
        rel_err < 1.0e-10,
        "R=10 graded round-trip rel_err={rel_err}"
    );
}

#[test]
fn bit_identical_one_vs_four_lanes_graded_and_by_spectator() {
    let spec = DynIndex::new_dyn(2);
    let axis: Vec<DynIndex> = (0..6).map(|_| DynIndex::new_dyn(2)).collect();
    let mut all_sites = vec![spec.clone()];
    all_sites.extend(axis.iter().cloned());
    let values: Vec<Complex64> = (0..128)
        .map(|i| Complex64::new(((i * 11 + 1) as f64).sin(), ((i * 3 + 2) as f64).cos()))
        .collect();
    let tree = build_chain_from_dense(&all_sites, &values);
    let base = SubDomainTreeTN::from_treetn(tree).expect("base");
    let mut parts = Vec::new();
    for s in 0..2 {
        for p in 0..8 {
            let mut proj = Projector::new();
            proj.insert(spec.clone(), s).expect("spec");
            for (pos, site) in axis.iter().enumerate().take(3) {
                proj.insert(site.clone(), (p >> (2 - pos)) & 1)
                    .expect("axis");
            }
            if let Some(sub) = base.project(&proj).expect("proj") {
                parts.push(sub);
            }
        }
    }
    let state = PartitionedTreeTN::from_subdomains(parts).expect("state");

    let mut by_spec = HashMap::new();
    by_spec.insert(
        Projector::from_pairs([(spec.clone(), 0)]).expect("p0"),
        graded_periodic_regions(5),
    );
    by_spec.insert(
        Projector::from_pairs([(spec.clone(), 1)]).expect("p1"),
        graded_periodic_regions(4),
    );

    for merge_budget in [
        MergeBudget::Norm,
        MergeBudget::Volume {
            cutoff: 1.0e-16,
            reference_norm_squared: None,
        },
    ] {
        let opts = UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                output_depth: Some(5),
                ..Default::default()
            },
            output_regions_by_spectator: Some(by_spec.clone()),
            stop_at_output_regions: true,
            merge_budget,
            truncation: TruncationOptions::default()
                .with_svd_policy(SvdTruncationPolicy::new(1.0e-10)),
            ..Default::default()
        };
        let mut lanes1 = TenferroLanes::new(vec![CpuEngine::serial()]).expect("1 lane");
        let mut lanes4 = TenferroLanes::new(vec![
            CpuEngine::serial(),
            CpuEngine::serial(),
            CpuEngine::serial(),
            CpuEngine::serial(),
        ])
        .expect("4 lanes");
        let r1_res = patched_fourier_transform_uniform_on_lanes(
            &mut lanes1,
            &state,
            &0,
            std::slice::from_ref(&axis),
            FourierOptions::forward(),
            &opts,
            None,
        )
        .expect("1 lane");
        let expected_regions = graded_periodic_regions(5).len() + graded_periodic_regions(4).len();
        assert_eq!(r1_res.report().region_count, expected_regions);
        let r1 = r1_res.into_partition().expect("p1");
        let r4_res = patched_fourier_transform_uniform_on_lanes(
            &mut lanes4,
            &state,
            &0,
            std::slice::from_ref(&axis),
            FourierOptions::forward(),
            &opts,
            None,
        )
        .expect("4 lanes");
        assert_eq!(r4_res.report().region_count, expected_regions);
        let r4 = r4_res.into_partition().expect("p4");

        let d1 = partition_to_dense(&r1, &all_sites);
        let d4 = partition_to_dense(&r4, &all_sites);
        assert_eq!(d1.len(), d4.len());
        for (a, b) in d1.iter().zip(&d4) {
            assert_eq!(a.re.to_bits(), b.re.to_bits(), "re bit mismatch");
            assert_eq!(a.im.to_bits(), b.im.to_bits(), "im bit mismatch");
        }
    }
}

#[test]
fn full_depth_uniform_output_regions_matches_dense_and_unfiltered() {
    let r = 4usize;
    let n = 1usize << r;
    let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    let rev_sites: Vec<DynIndex> = sites.iter().rev().cloned().collect();
    let input: Vec<Complex64> = (0..n)
        .map(|j| Complex64::new(((j * 5 + 1) as f64).cos(), ((j * 3 + 2) as f64).sin()))
        .collect();
    let tree = build_chain_from_dense(&sites, &input);
    let expected = dense_1d_dft(&input, true);
    let full_targets = uniform_regions(r);

    for (label, in_regions) in [
        ("uniform_in", uniform_regions(2)),
        ("graded_in", graded_periodic_regions(3)),
    ] {
        let state = partition_by_regions(&tree, std::slice::from_ref(&sites), &in_regions);
        let full_opts = UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                output_depth: Some(r),
                output_regions: Some(full_targets.clone()),
                ..Default::default()
            },
            stop_at_output_regions: true,
            ..Default::default()
        };
        let res = patched_fourier_transform_uniform(
            &state,
            &0,
            std::slice::from_ref(&sites),
            FourierOptions::forward(),
            &full_opts,
        )
        .expect("full-depth uniform output_regions");
        assert_eq!(
            res.report().region_count,
            n,
            "{label}: full-depth uniform output_regions must produce 2^R regions"
        );
        let part = res.into_partition().expect("partition");
        let actual = partition_to_dense(&part, &rev_sites);
        let err = max_abs_diff(&actual, &expected);
        assert!(err < 1.0e-12, "{label}: dense parity err={err}");

        let unfiltered = patched_fourier_transform_uniform(
            &state,
            &0,
            std::slice::from_ref(&sites),
            FourierOptions::forward(),
            &UniformMergeRefineOptions::default(),
        )
        .expect("unfiltered")
        .into_partition()
        .expect("unfiltered partition");
        let diff_unfiltered = max_abs_diff(&actual, &partition_to_dense(&unfiltered, &rev_sites));
        assert!(
            diff_unfiltered < 1.0e-12,
            "{label}: mismatch vs unfiltered={diff_unfiltered}"
        );
    }
}

#[test]
fn asymmetric_depth_stop_at_output_regions_parity_and_structure() {
    // 1. Deep-to-shallow (input_depth = 8 > output_depth = 3) and
    //    Shallow-to-deep (input_depth = 3 < output_depth = 8) on R = 8
    //    with 2 spectator bits (4 spectators -> exercises spectator-fused batching),
    //    across MergeBudget::Norm, MergeBudget::Volume, OperatorApplication::Certified,
    //    and L = 1, 2, 4 lanes.
    let r = 8usize;
    let n = 1usize << r;
    let spec_bits = 2usize;
    let n_spec = 1usize << spec_bits;
    let spec_sites: Vec<DynIndex> = (0..spec_bits).map(|_| DynIndex::new_dyn(2)).collect();
    let axis_sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    let mut all_sites = axis_sites.clone();
    all_sites.extend(spec_sites.iter().cloned());
    let mut rev_all_sites: Vec<DynIndex> = axis_sites.iter().rev().cloned().collect();
    rev_all_sites.extend(spec_sites.iter().cloned());

    let mut dense_in = Vec::with_capacity(n_spec * n);
    let mut dense_expected = Vec::with_capacity(n_spec * n);
    for s in 0..n_spec {
        let slice: Vec<Complex64> = (0..n)
            .map(|j| {
                let x = j as f64 / n as f64;
                let phase = 2.0 * PI * (s as f64 + 1.0) * x;
                let peak = (-40.0 * (x - 0.02 * s as f64).powi(2)).exp();
                Complex64::new(peak + 0.2 * phase.cos(), 0.15 * phase.sin())
            })
            .collect();
        dense_expected.extend(dense_1d_dft(&slice, true));
        dense_in.extend(slice);
    }
    let full_tree = build_chain_from_dense(&all_sites, &dense_in);
    let base = SubDomainTreeTN::from_treetn(full_tree.clone()).expect("base");
    let build_state = |regions: &[OutputRegion]| -> PartitionedTreeTN<usize> {
        let mut subdomains = Vec::with_capacity(n_spec * regions.len());
        for s in 0..n_spec {
            for reg in regions {
                let mut proj = Projector::new();
                for (bit, idx) in spec_sites.iter().enumerate() {
                    proj.insert(idx.clone(), (s >> bit) & 1).expect("spec bit");
                }
                let (depth, prefix) = reg.axes()[0];
                for (pos, site) in axis_sites.iter().enumerate().take(depth) {
                    let bit = (prefix >> (depth - 1 - pos)) & 1;
                    proj.insert(site.clone(), bit).expect("axis bit");
                }
                if let Some(sub) = base.project(&proj).expect("project") {
                    subdomains.push(sub);
                }
            }
        }
        PartitionedTreeTN::from_subdomains(subdomains).expect("state")
    };

    let graded_8 = graded_periodic_regions(8);
    let uniform_3 = uniform_regions(3);

    // Case A: Deep-to-shallow (input_depth = 8 > output_depth = 3)
    let state_d2s = build_state(&graded_8);
    // Case B: Shallow-to-deep (input_depth = 3 < output_depth = 8)
    let state_s2d = build_state(&uniform_3);

    let trunc = TruncationOptions::default()
        .with_svd_policy(SvdTruncationPolicy::new(1.0e-15).with_discarded_tail_sum());

    for (mode_name, merge_budget, application, truncation, tolerance, parity_tol) in [
        (
            "norm_exact",
            MergeBudget::Norm,
            OperatorApplication::Exact,
            trunc,
            None,
            1.0e-12,
        ),
        (
            "volume_exact",
            MergeBudget::Volume {
                cutoff: 1.0e-26,
                reference_norm_squared: None,
            },
            OperatorApplication::Exact,
            trunc,
            None,
            1.0e-12,
        ),
        (
            "norm_certified",
            MergeBudget::Norm,
            OperatorApplication::Certified {
                share: 0.5,
                memory_limit: 128 * 1024 * 1024,
            },
            TruncationOptions::default(),
            Some(ReconstructionTolerance {
                rtol: 1.0e-9,
                atol: 0.0,
            }),
            1.0e-9,
        ),
    ] {
        for lane_count in [1usize, 2, 4] {
            // Deep-to-shallow: 8 > 3
            let opts_d2s = UniformMergeRefineOptions {
                merge_refine: MergeRefineOptions {
                    output_depth: Some(8),
                    output_regions: Some(uniform_3.clone()),
                    application: application.clone(),
                    ..Default::default()
                },
                merge_budget,
                truncation,
                tolerance,
                stop_at_output_regions: true,
                ..Default::default()
            };
            let mut lanes =
                TenferroLanes::new((0..lane_count).map(|_| CpuEngine::serial()).collect())
                    .expect("lanes");
            let res_d2s = patched_fourier_transform_uniform_on_lanes(
                &mut lanes,
                &state_d2s,
                &0,
                std::slice::from_ref(&axis_sites),
                FourierOptions::forward(),
                &opts_d2s,
                None,
            )
            .expect("d2s");
            let rep_d2s = res_d2s.report();
            assert_eq!(
                rep_d2s.level_count, 8,
                "{mode_name} L={lane_count} d2s level_count"
            );
            assert_eq!(
                rep_d2s.levels.len(),
                8,
                "{mode_name} L={lane_count} d2s levels.len"
            );
            // Pre-merge levels 1..=5 keep 1 output region per spectator (never 8x).
            for (offset, &work) in rep_d2s.work_items_per_level[1..=5].iter().enumerate() {
                let level_idx = offset + 1;
                assert!(
                    work <= n_spec * graded_8.len(),
                    "{mode_name} L={lane_count} d2s pre-merge level {level_idx}: work={work} > {}",
                    n_spec * graded_8.len()
                );
            }
            let part_d2s = res_d2s.into_partition().expect("d2s part");
            let actual_d2s = partition_to_dense(&part_d2s, &rev_all_sites);
            let err_d2s = max_abs_diff(&actual_d2s, &dense_expected);
            assert!(
                err_d2s < parity_tol,
                "{mode_name} L={lane_count} d2s parity err={err_d2s} >= {parity_tol}"
            );

            // Shallow-to-deep: 3 < 8
            let opts_s2d = UniformMergeRefineOptions {
                merge_refine: MergeRefineOptions {
                    output_depth: Some(8),
                    output_regions: Some(graded_8.clone()),
                    application: application.clone(),
                    ..Default::default()
                },
                merge_budget,
                truncation,
                tolerance,
                stop_at_output_regions: true,
                ..Default::default()
            };
            let res_s2d = patched_fourier_transform_uniform_on_lanes(
                &mut lanes,
                &state_s2d,
                &0,
                std::slice::from_ref(&axis_sites),
                FourierOptions::forward(),
                &opts_s2d,
                None,
            )
            .expect("s2d");
            let rep_s2d = res_s2d.report();
            assert_eq!(
                rep_s2d.level_count, 3,
                "{mode_name} L={lane_count} s2d must have 3 levels (zero post-merge slicing)"
            );
            assert_eq!(
                rep_s2d.levels.len(),
                3,
                "{mode_name} L={lane_count} s2d levels.len"
            );
            assert_eq!(
                rep_s2d.region_count,
                n_spec * graded_8.len(),
                "{mode_name} L={lane_count} s2d region_count"
            );
            assert_eq!(
                rep_s2d.pruned_regions, 0,
                "{mode_name} L={lane_count} s2d full-coverage must report 0 pruned regions"
            );
            let part_s2d = res_s2d.into_partition().expect("s2d part");
            let actual_s2d = partition_to_dense(&part_s2d, &rev_all_sites);
            let err_s2d = max_abs_diff(&actual_s2d, &dense_expected);
            assert!(
                err_s2d < parity_tol,
                "{mode_name} L={lane_count} s2d parity err={err_s2d} >= {parity_tol}"
            );
        }
    }

    // Case C: Degenerate no-merge case (input_depth = 0 < output_depth = 4)
    let r_deg = 6usize;
    let n_deg = 1usize << r_deg;
    let sites_deg: Vec<DynIndex> = (0..r_deg).map(|_| DynIndex::new_dyn(2)).collect();
    let rev_deg: Vec<DynIndex> = sites_deg.iter().rev().cloned().collect();
    let in_deg: Vec<Complex64> = (0..n_deg)
        .map(|j| Complex64::new(((j * 7 + 1) as f64).cos(), ((j * 5 + 3) as f64).sin()))
        .collect();
    let exp_deg = dense_1d_dft(&in_deg, true);
    let tree_deg = build_chain_from_dense(&sites_deg, &in_deg);
    let state_deg =
        PartitionedTreeTN::from_subdomains(vec![
            SubDomainTreeTN::new(tree_deg, Projector::new()).expect("unpartitioned")
        ])
        .expect("state_deg");
    let graded_4 = graded_periodic_regions(4);
    let opts_deg = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            output_depth: Some(4),
            output_regions: Some(graded_4.clone()),
            ..Default::default()
        },
        stop_at_output_regions: true,
        ..Default::default()
    };
    let res_deg = patched_fourier_transform_uniform(
        &state_deg,
        &0,
        std::slice::from_ref(&sites_deg),
        FourierOptions::forward(),
        &opts_deg,
    )
    .expect("deg");
    assert_eq!(res_deg.report().level_count, 1);
    assert_eq!(res_deg.report().levels.len(), 1);
    assert_eq!(res_deg.report().region_count, graded_4.len());
    let actual_deg = partition_to_dense(&res_deg.into_partition().expect("deg part"), &rev_deg);
    let err_deg = max_abs_diff(&actual_deg, &exp_deg);
    assert!(err_deg < 1.0e-12, "deg parity err={err_deg}");
}
