//! Slow graded uniform Fourier witness moved out of the default suite (#1977).

use super::*;

#[test]
#[ignore = "heavy: runs in the scheduled heavy-tests workflow (see CONTRIBUTING.md)"]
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
