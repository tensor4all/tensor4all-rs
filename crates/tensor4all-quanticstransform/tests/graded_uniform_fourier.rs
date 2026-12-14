//! Integration tests for static variable-depth (dyadic graded) output tilings
//! and heterogeneous-depth input-merge continuation in the uniform butterfly
//! Fourier transform.

use std::collections::HashMap;
use std::f64::consts::PI;

use num_complex::Complex64;
use tensor4all_core::{DynIndex, IdxTensor, SvdTruncationPolicy, TensorVectorSpace};
use tensor4all_partitionedtreetn::{
    reconstruction::{
        AxisOrder, MergeBudget, MergeRefineOptions, OutputRegion, UniformMergeRefineOptions,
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
        let fwd = patched_fourier_transform_uniform(
            &state,
            &0,
            &[ax0.clone(), ax1.clone()],
            FourierOptions::forward(),
            &fwd_opts,
        )
        .expect("2D forward")
        .into_partition()
        .expect("2D forward partition");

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
        let back = patched_fourier_transform_uniform(
            &fwd,
            &0,
            &[rev0, rev1],
            FourierOptions::inverse(),
            &inv_opts,
        )
        .expect("2D inverse")
        .into_partition()
        .expect("2D inverse partition");

        let actual = partition_to_dense(&back, &all_sites);
        let err = max_abs_diff(&actual, &input);
        assert!(err < 1.0e-12, "2D {axis_order:?} round-trip err={err}");
    }
}

#[test]
fn deep_graded_roundtrip_r20_and_r30_with_volume_budget() {
    for (r, d_in, d_max) in [(20usize, 5usize, 15usize), (30usize, 5usize, 25usize)] {
        let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
        // Narrow localized exponential peak at x = 0 (rank-1 QTT, zero dense allocation).
        let alpha = 1.0e-3_f64;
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
        let t0 = std::time::Instant::now();
        let fwd = patched_fourier_transform_uniform(
            &uniform_in,
            &0,
            std::slice::from_ref(&sites),
            FourierOptions::forward(),
            &fwd_opts,
        )
        .expect("deep forward");
        let fwd_ms = t0.elapsed().as_millis();
        eprintln!(
            "R={r} fwd: regions={}/{} max_bond={} time={}ms",
            fwd.report().region_count,
            graded_targets.len(),
            fwd.report().max_bond_dim,
            fwd_ms
        );
        assert!(
            fwd.report().region_count <= graded_targets.len(),
            "R={r}: expected O(R) active patches, got {}",
            fwd.report().region_count
        );
        let graded_part = fwd.into_partition().expect("deep forward partition");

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
        let t1 = std::time::Instant::now();
        let inv = patched_fourier_transform_uniform(
            &graded_part,
            &0,
            &[rev_sites],
            FourierOptions::inverse(),
            &inv_opts,
        )
        .expect("deep inverse");
        let inv_ms = t1.elapsed().as_millis();
        let inv_regions = inv.report().region_count;
        let inv_max_bond = inv.report().max_bond_dim;
        let back_part = inv.into_partition().expect("deep inverse partition");
        let diff_norm = back_part
            .sub(&uniform_in)
            .expect("sub")
            .norm()
            .expect("diff norm");
        let rel_err = diff_norm / in_norm;
        eprintln!(
            "R={r} inv: regions={inv_regions} max_bond={inv_max_bond} time={}ms rel_err={rel_err:.3e}",
            inv_ms
        );
        assert!(
            rel_err < 1.0e-10,
            "R={r} deep graded round-trip rel_err={rel_err}"
        );
    }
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
        let r1 = patched_fourier_transform_uniform_on_lanes(
            &mut lanes1,
            &state,
            &0,
            std::slice::from_ref(&axis),
            FourierOptions::forward(),
            &opts,
            None,
        )
        .expect("1 lane")
        .into_partition()
        .expect("p1");
        let r4 = patched_fourier_transform_uniform_on_lanes(
            &mut lanes4,
            &state,
            &0,
            std::slice::from_ref(&axis),
            FourierOptions::forward(),
            &opts,
            None,
        )
        .expect("4 lanes")
        .into_partition()
        .expect("p4");

        let d1 = partition_to_dense(&r1, &all_sites);
        let d4 = partition_to_dense(&r4, &all_sites);
        assert_eq!(d1.len(), d4.len());
        for (a, b) in d1.iter().zip(&d4) {
            assert_eq!(a.re.to_bits(), b.re.to_bits(), "re bit mismatch");
            assert_eq!(a.im.to_bits(), b.im.to_bits(), "im bit mismatch");
        }
    }
}
