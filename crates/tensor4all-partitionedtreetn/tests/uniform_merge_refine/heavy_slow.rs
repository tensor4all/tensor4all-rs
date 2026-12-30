//! Slow uniform merge-refine witness moved out of the default suite (#1977).

use super::*;

#[test]
#[ignore = "heavy: runs in the scheduled heavy-tests workflow (see CONTRIBUTING.md)"]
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
