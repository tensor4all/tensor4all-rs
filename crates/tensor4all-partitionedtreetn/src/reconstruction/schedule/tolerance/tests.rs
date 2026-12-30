use super::*;
use crate::TreeTN;

#[test]
fn forecast_truncates_depth_and_skips_inactive_levels() {
    let keys: BTreeSet<_> = [0usize, 2, 8, 10]
        .into_iter()
        .map(|value| vec![(4, value)])
        .collect();
    let cells = BTreeMap::from([(0, keys)]);
    let line = geometry(&[4]);
    let observed = |depth| {
        forecast(&line, cells.clone(), depth)
            .unwrap()
            .into_iter()
            .map(|p| (p.active, p.merging_levels_left))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        observed(4),
        vec![(false, 2), (true, 2), (false, 1), (true, 1)]
    );
    assert_eq!(observed(3), vec![(false, 1), (true, 1), (false, 0)]);
    assert!(observed(0).is_empty());
    let axes = BTreeMap::from([(
        0,
        [0usize, 1]
            .into_iter()
            .flat_map(|a| (0..2).map(move |b| vec![(1, a), (1, b)]))
            .collect(),
    )]);
    let mut plane = geometry(&[2, 2]);
    plane.input_depths = vec![1, 1];
    let plans = forecast(&plane, axes, 2).unwrap();
    assert!(plans[0].active);
    assert!(!plans[1].active);
    assert_eq!(plans[0].merging_levels_left, 1);
}

#[test]
fn candidate_order_chooses_cheaper_singles_and_deterministic_ties() {
    assert!(!prefers(80, Kind::Joint, 40, Kind::Single(0)));
    assert!(prefers(40, Kind::Joint, 40, Kind::Single(0)));
    assert!(prefers(40, Kind::Single(0), 40, Kind::Single(1)));
    assert!(!prefers(40, Kind::Single(1), 40, Kind::Single(0)));
    assert!(prefers(100, Kind::Single(0), 100, Kind::Unsplit));
    assert!(!prefers(100, Kind::Unsplit, 100, Kind::Single(0)));
    assert!(prefers(20, Kind::Single(1), 40, Kind::Joint));
}

fn item_value_bits(items: &BTreeMap<InputKey, Item<usize>>) -> Vec<(InputKey, Vec<Vec<u64>>)> {
    items
        .iter()
        .map(|(key, item)| {
            let terms = item
                .terms
                .iter()
                .map(|term| {
                    term.data()
                        .to_dense()
                        .unwrap()
                        .to_vec::<f64>()
                        .unwrap()
                        .into_iter()
                        .map(f64::to_bits)
                        .collect()
                })
                .collect();
            (key.clone(), terms)
        })
        .collect()
}

#[test]
fn pair_jobs_preserve_serial_sibling_fold_and_accounting() {
    let mut geom = geometry(&[2, 2]);
    geom.spectators = vec![Projector::new()];
    let root = geom.root_output(0);
    let input_keys = [
        vec![(2, 0), (2, 0)],
        vec![(2, 0), (2, 1)],
        vec![(2, 1), (2, 0)],
        vec![(2, 1), (2, 1)],
        vec![(2, 0), (2, 2)],
        vec![(2, 2), (2, 0)],
        vec![(2, 2), (2, 1)],
        // A shallower leaf waits for its neighbours at this level.
        vec![(1, 1), (1, 1)],
    ];
    let sites: Vec<_> = geom
        .axes
        .iter()
        .flat_map(|axis| axis.outputs.iter().cloned())
        .collect();
    let items = input_keys
        .into_iter()
        .enumerate()
        .map(|(slot, key)| {
            let scale = (slot + 1) as f64;
            let values = (1..=16).map(|value| scale * value as f64).collect();
            let tensor = IdxTensor::from_dense(sites.clone(), values).unwrap();
            let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).unwrap();
            let term = SubDomainTreeTN::from_treetn(tree).unwrap();
            (key, Item { terms: vec![term] })
        })
        .collect::<BTreeMap<_, _>>();
    let shape = merge_shape(&geom, 1, &items).unwrap();
    assert_eq!((shape.parents, shape.pairs), (4, 4));
    let options = MergeRefineOptions {
        merge_policy: MergePolicy::Tolerance,
        output_split_depth: Some(1),
        max_work_items: 32,
        ..Default::default()
    };
    let context = ProbeContext {
        geometry: &geom,
        center: &0,
        options: &options,
        level_index: 1,
        share: 4.0,
    };
    let tighter_context = ProbeContext {
        share: 0.25,
        ..context
    };
    let output_keys = geom
        .child_keys(&root, &[0, 1], None, (4, "max_work_items"))
        .unwrap();

    // This nonuniform input has a four-sibling group, a two-sibling group, and
    // two singletons, exercising both merge rounds and restriction-only jobs.
    let mut serial = BTreeMap::new();
    let mut serial_counters = MergeCounters::default();
    for output in &output_keys {
        let projector = geom.output_projector(output).unwrap();
        let mut incurred = 0.0;
        let merged = restrict_and_merge(
            &context,
            &items,
            &projector,
            &mut serial_counters,
            &mut incurred,
            &mut MergeExecution::Legacy,
        )
        .unwrap();
        serial.insert(output.clone(), (merged, incurred));
    }
    let mut tighter_serial = BTreeMap::new();
    let mut tighter_serial_counters = MergeCounters::default();
    for output in &output_keys {
        let projector = geom.output_projector(output).unwrap();
        let mut incurred = 0.0;
        let merged = restrict_and_merge(
            &tighter_context,
            &items,
            &projector,
            &mut tighter_serial_counters,
            &mut incurred,
            &mut MergeExecution::Legacy,
        )
        .unwrap();
        tighter_serial.insert(output.clone(), (merged, incurred));
    }

    let mut lanes = hataori_tenferro::TenferroLanes::new(vec![
        tensor4all_tensorbackend::CpuEngine::serial(),
        tensor4all_tensorbackend::CpuEngine::serial(),
    ])
    .unwrap();
    // Unbounded, and one job at a time: the bound changes only concurrency.
    for limit in [None, std::num::NonZeroUsize::new(1)] {
        let lane_batches = parallel::restrict_and_merge_candidate_requests_on_lanes(
            &mut lanes,
            vec![
                parallel::CandidateBatchRequest {
                    context,
                    items: &items,
                    keys: output_keys.clone(),
                },
                parallel::CandidateBatchRequest {
                    context: tighter_context,
                    items: &items,
                    keys: output_keys.clone(),
                },
            ],
            limit,
        )
        .unwrap();
        assert_eq!(lane_batches.len(), 2);
        for (request_index, batch) in lane_batches.into_iter().enumerate() {
            let batch = batch.unwrap();
            let (expected, expected_counters) = if request_index == 0 {
                (&serial, &serial_counters)
            } else {
                (&tighter_serial, &tighter_serial_counters)
            };
            let lane_regions: BTreeMap<_, _> = batch
                .regions
                .into_iter()
                .map(|(key, items, incurred)| (key, (items, incurred)))
                .collect();
            assert_eq!(
                lane_regions.keys().collect::<Vec<_>>(),
                expected.keys().collect::<Vec<_>>()
            );
            for (key, (items, incurred)) in expected {
                let (lane_items, lane_incurred) = &lane_regions[key];
                assert_eq!(
                    item_value_bits(items),
                    item_value_bits(lane_items),
                    "request={request_index} {key:?}"
                );
                assert_eq!(
                    incurred.to_bits(),
                    lane_incurred.to_bits(),
                    "request={request_index} {key:?}"
                );
            }
            let mut lane_counters = MergeCounters::default();
            batch.accounting.replay(&mut lane_counters).unwrap();
            assert_eq!(lane_counters.additions, expected_counters.additions);
            assert_eq!(lane_counters.projections, expected_counters.projections);
            assert_eq!(
                lane_counters.compression_attempts,
                expected_counters.compression_attempts
            );
            assert_eq!(lane_counters.compressions, expected_counters.compressions);
            assert_eq!(lane_counters.dropped_terms, expected_counters.dropped_terms);
            assert_eq!(
                lane_counters.dropped_error.to_bits(),
                expected_counters.dropped_error.to_bits()
            );
        }
    }

    let fixed_options = MergeRefineOptions {
        output_split_depth: Some(2),
        ..options.clone()
    };
    let fixed_context = ProbeContext {
        options: &fixed_options,
        ..context
    };
    let source_level = BTreeMap::from([(root.clone(), items.clone())]);
    let mut serial_level_counters = MergeCounters::default();
    let (serial_level, serial_components) = advance(
        &fixed_context,
        source_level.clone(),
        1,
        None,
        4.0,
        &mut serial_level_counters,
        &mut MergeExecution::Legacy,
    )
    .unwrap();
    let mut level_lanes = hataori_tenferro::TenferroLanes::new(vec![
        tensor4all_tensorbackend::CpuEngine::serial(),
        tensor4all_tensorbackend::CpuEngine::serial(),
    ])
    .unwrap();
    let mut level_counters = MergeCounters::default();
    let (level_regions, level_components) = parallel::advance_level_wide_pair_parallelism(
        &fixed_context,
        &source_level,
        1,
        None,
        4.0,
        &mut level_counters,
        &mut level_lanes,
    )
    .unwrap()
    .unwrap();
    let level_bits = |level: &Level<usize>| {
        level
            .iter()
            .map(|(region, items)| (region.clone(), item_value_bits(items)))
            .collect::<Vec<_>>()
    };
    assert_eq!(level_bits(&level_regions), level_bits(&serial_level));
    assert_eq!(level_components, serial_components);
    assert_eq!(level_counters.additions, serial_level_counters.additions);
    assert_eq!(
        level_counters.projections,
        serial_level_counters.projections
    );
    assert_eq!(
        level_counters.compression_attempts,
        serial_level_counters.compression_attempts
    );
    assert_eq!(
        level_counters.compressions,
        serial_level_counters.compressions
    );
    assert_eq!(
        level_counters.dropped_terms,
        serial_level_counters.dropped_terms
    );
    assert_eq!(
        level_counters.dropped_error.to_bits(),
        serial_level_counters.dropped_error.to_bits()
    );
    assert_eq!(
        level_counters.refined_regions,
        serial_level_counters.refined_regions
    );
    assert_eq!(
        level_counters.pruned_regions,
        serial_level_counters.pruned_regions
    );
}

fn geometry(lengths: &[usize]) -> ScheduleGeometry {
    let indices: Vec<_> = (0..lengths.iter().sum())
        .map(|_| DynIndex::new_dyn(2))
        .collect();
    let mut offset = 0;
    let groups: Vec<_> = lengths
        .iter()
        .map(|&n| {
            let axis = CoordinateGroup::new(indices[offset..offset + n].to_vec());
            offset += n;
            axis
        })
        .collect();
    ScheduleGeometry::new(&indices, Some(&groups)).unwrap()
}

/// Two input siblings whose sum keeps one large term on each half of axis
/// zero, both in the first half of axis one, plus a small term of merged norm
/// `2 * small` that a candidate keeps or drops depending on its share.
fn split_probe_items(geometry: &ScheduleGeometry, small: f64) -> BTreeMap<InputKey, Item<usize>> {
    let sites: Vec<_> = geometry
        .axes
        .iter()
        .flat_map(|axis| axis.outputs.iter().cloned())
        .collect();
    let terms = [
        [4.0_f64, 0.0, 0.0, 0.0],
        [0.0, 8.0, 0.0, 0.0],
        [small, 0.0, 0.0, 0.0],
    ]
    .into_iter()
    .map(|values| {
        let tensor = IdxTensor::from_dense(sites.clone(), values.to_vec()).unwrap();
        let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).unwrap();
        SubDomainTreeTN::from_treetn(tree).unwrap()
    })
    .collect::<Vec<_>>();
    BTreeMap::from([
        (
            vec![(1, 0), (1, 0)],
            Item {
                terms: terms.clone(),
            },
        ),
        (vec![(1, 1), (1, 0)], Item { terms }),
    ])
}

#[test]
fn tolerance_prefix_changes_admission_only() {
    let mut geom = geometry(&[1, 1]);
    geom.spectators = vec![Projector::new()];
    let root = geom.root_output(0);
    // Shares with allowance 4 and one pair: unsplit 4, single 4/sqrt(2),
    // joint 4/sqrt(4) = 2. The small sibling terms merge to a norm of 1.875,
    // dropped by every candidate, but kept if a share shrank by more than
    // 6.25%: e.g. a share that also divided by the prefix
    // (4/sqrt(4 + 1) ~ 1.79 for the joint probe when `previous` is 1).
    // Growing shares are covered by `tolerance_candidates_ignore_the_prefix`.
    // The fixture norms and the expected error totals below are exact in
    // binary.
    let items = split_probe_items(&geom, 0.9375);
    let options = MergeRefineOptions {
        merge_policy: MergePolicy::Tolerance,
        max_work_items: 4,
        ..Default::default()
    };
    let context = ProbeContext {
        geometry: &geom,
        center: &0,
        options: &options,
        level_index: 1,
        share: 0.0,
    };
    let shape = merge_shape(&geom, 1, &items).unwrap();
    assert_eq!((shape.parents, shape.pairs), (1, 1));
    let low = OutputKey {
        spectator: 0,
        prefix: vec![(1, 0), (1, 0)],
    };
    let high = OutputKey {
        spectator: 0,
        prefix: vec![(1, 1), (1, 0)],
    };
    let trial = LevelTrial {
        context: &context,
        level_index: 1,
        wanted: None,
        allowance: 4.0,
        total_pairs: 1,
    };
    for previous in [0, 1] {
        let retained = RetainedWork {
            items: previous,
            terms: previous,
        };
        let mut counters = MergeCounters::default();
        let chosen = trial
            .run_region(
                &root,
                &items,
                shape,
                retained,
                &mut counters,
                &mut MergeExecution::Legacy,
            )
            .unwrap();
        assert_eq!(chosen.kind, Kind::Joint, "previous = {previous}");
        assert_eq!(
            (chosen.retained.items, chosen.retained.terms),
            (previous + 2, previous + 2),
            "previous = {previous}"
        );
        assert_eq!(chosen.regions.len(), 4, "previous = {previous}");
        assert_eq!(chosen.regions[0].0, low, "previous = {previous}");
        assert_eq!(chosen.regions[2].0, high, "previous = {previous}");
        assert_eq!(
            chosen
                .regions
                .iter()
                .map(|(_, _, incurred)| incurred.to_bits())
                .collect::<Vec<_>>(),
            [1.875_f64, 0.0, 0.0, 0.0].map(f64::to_bits),
            "previous = {previous}"
        );
        assert_eq!(
            (counters.additions, counters.projections),
            (9, 36),
            "previous = {previous}"
        );
        assert_eq!(
            (counters.compression_attempts, counters.compressions),
            (8, 0),
            "previous = {previous}"
        );
        assert_eq!(counters.dropped_terms, 19, "previous = {previous}");
        // One 1.875 drop in each of the unsplit, two single and joint candidates.
        assert_eq!(
            counters.dropped_error.to_bits(),
            7.5_f64.to_bits(),
            "previous = {previous}"
        );
    }

    let mut counters = MergeCounters::default();
    let (next, components) = advance(
        &context,
        BTreeMap::from([(root, items)]),
        1,
        None,
        4.0,
        &mut counters,
        &mut MergeExecution::Legacy,
    )
    .unwrap();
    assert_eq!(components.len(), 1);
    assert_eq!(components[&low].to_bits(), 1.875_f64.to_bits());
    assert_eq!(next.len(), 2);
    for (region, expected) in [
        (low, [8.0_f64, 0.0, 0.0, 0.0]),
        (high, [0.0, 16.0, 0.0, 0.0]),
    ] {
        let parent = &next[&region][&vec![(0, 0), (0, 0)]];
        assert_eq!(parent.terms.len(), 1);
        let term = parent.terms[0].data().to_dense().unwrap();
        assert_eq!(
            term.to_vec::<f64>()
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect::<Vec<_>>(),
            expected.map(f64::to_bits)
        );
    }
}

/// What one candidate decides from its local inputs, with the prefix removed:
/// per child its key, retained term count and incurred error bits; the
/// candidate's parameters; the items and terms it adds to the prefix; and the
/// dropped term count and error bits it charges.
type CandidateSummary = (
    Vec<(OutputKey, usize, u64)>,
    usize,
    (usize, usize),
    (usize, u64),
);

fn candidate_summary(
    trial: &RegionTrial<'_, '_, usize>,
    axes: &[usize],
    kind: Kind,
    previous: usize,
) -> CandidateSummary {
    let mut counters = MergeCounters::default();
    let retained = RetainedWork {
        items: previous,
        terms: previous,
    };
    let candidate = trial
        .candidate(
            axes,
            kind,
            retained,
            &mut counters,
            &mut MergeExecution::Legacy,
        )
        .unwrap();
    (
        candidate
            .regions
            .iter()
            .map(|(key, items, incurred)| {
                let terms = items.values().map(|item| item.terms.len()).sum();
                (key.clone(), terms, incurred.to_bits())
            })
            .collect(),
        candidate.parameters,
        (
            candidate.retained.items - previous,
            candidate.retained.terms - previous,
        ),
        (counters.dropped_terms, counters.dropped_error.to_bits()),
    )
}

#[test]
fn tolerance_candidates_ignore_the_prefix() {
    // With allowance 4 and one pair the joint share is exactly 2. The small
    // sibling terms merge to 1.875 or 2.125, 1/16 of the share below or above
    // it, so a joint share that moved by more than 6.25% in either direction
    // with the prefix flips one drop decision. Both limits stay slack for
    // every prefix tried.
    for (small, joint_keeps_small) in [(0.9375_f64, false), (1.0625, true)] {
        let mut geom = geometry(&[1, 1]);
        geom.spectators = vec![Projector::new()];
        let root = geom.root_output(0);
        let items = split_probe_items(&geom, small);
        let options = MergeRefineOptions {
            merge_policy: MergePolicy::Tolerance,
            max_work_items: 8,
            ..Default::default()
        };
        let context = ProbeContext {
            geometry: &geom,
            center: &0,
            options: &options,
            level_index: 1,
            share: 0.0,
        };
        let shape = merge_shape(&geom, 1, &items).unwrap();
        let trial = RegionTrial {
            context: &context,
            region: &root,
            items: &items,
            wanted: None,
            budget: 4.0,
            shape,
            max_children: child_limit(&context, shape).unwrap(),
        };
        let axes = geom.refining_axes(&root, 1);
        assert_eq!(axes, [0, 1]);
        let candidates = [
            (vec![], Kind::Unsplit),
            (vec![0], Kind::Single(0)),
            (vec![1], Kind::Single(1)),
            (vec![0, 1], Kind::Joint),
        ];
        for (axes, kind) in &candidates {
            let without_prefix = candidate_summary(&trial, axes, *kind, 0);
            for previous in [1, 2] {
                assert_eq!(
                    candidate_summary(&trial, axes, *kind, previous),
                    without_prefix,
                    "small = {small}, {kind:?}, previous = {previous}"
                );
            }
        }

        // Anchor the joint drop decision itself, so that the comparison above
        // is not between two equally wrong shares.
        let (regions, _, (_, terms), (_, dropped_error)) =
            candidate_summary(&trial, &[0, 1], Kind::Joint, 0);
        let merged = 2.0 * small;
        let (low_terms, low_incurred, expected_terms, expected_error) = if joint_keeps_small {
            (2, 0.0_f64, 3, 0.0_f64)
        } else {
            (1, merged, 2, merged)
        };
        assert_eq!(
            (regions[0].1, regions[0].2),
            (low_terms, low_incurred.to_bits()),
            "small = {small}"
        );
        assert_eq!(terms, expected_terms, "small = {small}");
        assert_eq!(dropped_error, expected_error.to_bits(), "small = {small}");
    }
}

#[test]
fn tolerance_prefix_rejects_axis_before_joint_probe() {
    let mut geom = geometry(&[1, 1]);
    geom.spectators = vec![Projector::new()];
    let root = geom.root_output(0);
    let items = split_probe_items(&geom, 0.5);
    let options = MergeRefineOptions {
        merge_policy: MergePolicy::Tolerance,
        max_work_items: 4,
        ..Default::default()
    };
    let context = ProbeContext {
        geometry: &geom,
        center: &0,
        options: &options,
        level_index: 1,
        share: 0.0,
    };
    let shape = merge_shape(&geom, 1, &items).unwrap();
    let trial = RegionTrial {
        context: &context,
        region: &root,
        items: &items,
        wanted: None,
        budget: 4.0,
        shape,
        max_children: child_limit(&context, shape).unwrap(),
    };
    let retained = RetainedWork { items: 3, terms: 3 };
    let mut rejected = MergeCounters::default();
    let outcome = trial.candidate(
        &[0],
        Kind::Single(0),
        retained,
        &mut rejected,
        &mut MergeExecution::Legacy,
    );
    assert!(matches!(
        outcome,
        Err(PartitionedTreeTNError::ResourceLimit {
            operation: "tolerance merge-refine retained candidate",
            limit: "max_work_items",
            value: 5,
        })
    ));
    assert_eq!((rejected.additions, rejected.projections), (2, 8));

    let mut counters = MergeCounters::default();
    let chosen = trial
        .choose(1, retained, &mut counters, &mut MergeExecution::Legacy)
        .unwrap();
    assert_eq!(chosen.kind, Kind::Single(1));
    assert_eq!((chosen.retained.items, chosen.retained.terms), (4, 5));
    assert_eq!(chosen.regions[0].2.to_bits(), 1.0_f64.to_bits());
    // One unsplit, both children of the rejected axis, and both of the
    // surviving axis. A joint probe would add four more merges.
    assert_eq!((counters.additions, counters.projections), (5, 20));
    assert_eq!((counters.refined_regions, counters.stopped_regions), (1, 1));
    assert_eq!(counters.dropped_error.to_bits(), 3.0_f64.to_bits());
}

#[test]
fn tolerance_keeps_first_region_fault() {
    let mut geom = geometry(&[1, 1]);
    geom.spectators = vec![Projector::new(); 3];
    let items = split_probe_items(&geom, 0.5);
    // A prior region keeps one term. The middle region's required candidate
    // fits in isolation and fails once the earlier region's term is included.
    let initial = BTreeMap::from([(
        vec![(0, 0), (0, 0)],
        Item::single(items.first_key_value().unwrap().1.terms[0].clone()),
    )]);
    let options = MergeRefineOptions {
        merge_policy: MergePolicy::Tolerance,
        max_terms: 2,
        ..Default::default()
    };
    let context = ProbeContext {
        geometry: &geom,
        center: &0,
        options: &options,
        level_index: 1,
        share: 0.0,
    };
    let later = BTreeMap::from([(geom.root_output(2), BTreeMap::new())]);
    let error = advance(
        &context,
        later.clone(),
        1,
        None,
        4.0,
        &mut MergeCounters::default(),
        &mut MergeExecution::Legacy,
    )
    .unwrap_err();
    assert!(matches!(
        error,
        PartitionedTreeTNError::InvalidOptions {
            reason: "a tolerance candidate needs at least one input parent",
            ..
        }
    ));

    let mut counters = MergeCounters::default();
    let mut level = later;
    level.insert(geom.root_output(1), items);
    level.insert(geom.root_output(0), initial);
    let error = advance(
        &context,
        level,
        1,
        None,
        4.0,
        &mut counters,
        &mut MergeExecution::Legacy,
    )
    .unwrap_err();
    assert!(matches!(
        error,
        PartitionedTreeTNError::ResourceLimit {
            operation: "tolerance merge-refine retained candidate",
            limit: "max_terms",
            value: 3,
        }
    ));
    assert_eq!((counters.additions, counters.projections), (1, 14));
    assert_eq!(counters.dropped_terms, 1);
    assert_eq!(counters.dropped_error.to_bits(), 1.0_f64.to_bits());
}

#[test]
fn merge_refine_multi_node_uses_only_supplied_engines() {
    use std::{sync::mpsc, thread, time::Duration};
    use tensor4all_core::{AnyScalar, TensorElement};
    use tensor4all_tensorbackend::{explicit::Session, with_default_backend, CpuEngine};

    fn check<T: TensorElement + From<f64>>() {
        let mut geom = geometry(&[1]);
        geom.spectators = vec![Projector::new()];
        let axis = geom.axes[0].outputs[0].clone();
        let bonds: Vec<_> = (0..3).map(|_| DynIndex::new_dyn(1)).collect();
        let mut center_indices = vec![axis];
        center_indices.extend(bonds.iter().cloned());
        let mut tensors =
            vec![IdxTensor::from_dense(center_indices, vec![T::from(1.0), T::from(0.0)]).unwrap()];
        for bond in bonds {
            tensors.push(
                IdxTensor::from_dense(
                    vec![bond, DynIndex::new_dyn(2)],
                    vec![T::from(1.0), T::from(2.0)],
                )
                .unwrap(),
            );
        }
        let tree = TreeTN::from_tensors(tensors, vec![0usize, 1, 2, 3]).unwrap();
        let expected = tree
            .to_dense()
            .unwrap()
            .scale(AnyScalar::new_real(2.0))
            .unwrap();
        let term = SubDomainTreeTN::from_treetn(tree).unwrap();
        let level = BTreeMap::from([(
            geom.root_output(0),
            BTreeMap::from([
                (vec![(1, 0)], Item::single(term.clone())),
                (vec![(1, 1)], Item::single(term)),
            ]),
        )]);
        let options = MergeRefineOptions {
            merge_policy: MergePolicy::Tolerance,
            ..Default::default()
        };
        let context = ProbeContext {
            geometry: &geom,
            center: &0,
            options: &options,
            level_index: 1,
            share: 0.0,
        };

        let (ready, held) = mpsc::channel();
        let (release, stop) = mpsc::channel();
        let holder = thread::spawn(move || {
            with_default_backend(|_| {
                ready.send(()).unwrap();
                stop.recv_timeout(Duration::from_secs(30)).is_ok()
            })
        });
        held.recv_timeout(Duration::from_secs(40)).unwrap();
        let mut engine = CpuEngine::serial();
        let mut session = Session::new(&mut engine);
        let mut counters = MergeCounters::default();
        let outcome = advance(
            &context,
            level,
            1,
            None,
            1e-6,
            &mut counters,
            &mut MergeExecution::Session(&mut session),
        );
        let _ = release.send(());
        assert!(
            holder.join().unwrap(),
            "the trial waited for the global backend"
        );

        let (next, components) = outcome.unwrap();
        assert_eq!((counters.additions, counters.compressions), (3, 2));
        assert_eq!(counters.max_transient_bond_dim, 2);
        assert_eq!(counters.dropped_terms, 1);
        let retained = OutputKey {
            spectator: 0,
            prefix: vec![(1, 0)],
        };
        assert_eq!(next.len(), 1);
        let item = &next[&retained][&vec![(0, 0)]];
        assert_eq!(item.terms.len(), 1);
        assert_eq!(item.terms[0].max_bond_dim(), 1);
        assert!(components.get(&retained).copied().unwrap_or(0.0) <= 1e-6);
        let actual = item.terms[0].data().to_dense().unwrap();
        assert!(actual.sub(&expected).unwrap().maxabs().unwrap() < 1e-10);
    }

    check::<f64>();
    check::<num_complex::Complex64>();
}

#[test]
fn child_planning_bounds_allocation_and_prunes_before_expansion() {
    let width = usize::BITS as usize - 1;
    let geom = geometry(&vec![1; width]);
    let root = geom.root_output(0);
    let axes = geom.refining_axes(&root, 1);
    let error = geom
        .child_keys(&root, &axes, None, (2, "max_work_items"))
        .unwrap_err();
    assert!(matches!(
        error,
        PartitionedTreeTNError::ResourceLimit {
            limit: "max_work_items",
            value: 3,
            ..
        }
    ));
    let wanted = vec![vec![(1, 0); width]];
    let children = geom
        .child_keys(&root, &axes, Some(&wanted), (1, "max_work_items"))
        .unwrap();
    assert_eq!(
        children
            .iter()
            .map(|key| key.prefix.clone())
            .collect::<Vec<_>>(),
        wanted
    );
    assert!(geom
        .child_keys(&root, &[], None, (0, "max_work_items"))
        .is_err());
    // The private key planner rejects packed-coordinate overflow rather than wrapping.
    let geom = geometry(&[usize::BITS as usize - 1]);
    let mut key = geom.root_output(0);
    key.prefix[0] = (64, usize::MAX);
    assert!(geom
        .child_keys(&key, &[0], None, (2, "max_work_items"))
        .unwrap_err()
        .to_string()
        .contains("usize coordinate capacity"));
}

#[test]
fn candidate_limits_distinguish_planned_keys_from_retained_work() {
    let geom = geometry(&[2]);
    let mut options = MergeRefineOptions::<usize> {
        merge_policy: MergePolicy::Tolerance,
        max_work_items: 8,
        max_terms: 1,
        ..Default::default()
    };
    let context = |options| ProbeContext {
        geometry: &geom,
        center: &0,
        options,
        level_index: 1,
        share: 0.0,
    };
    let shape = MergeShape {
        parents: 2,
        pairs: 1,
    };
    assert_eq!(
        child_limit(&context(&options), shape).unwrap(),
        (8, "max_work_items")
    );
    assert!(child_limit(
        &context(&options),
        MergeShape {
            parents: 0,
            pairs: 0
        }
    )
    .is_err());

    let site = DynIndex::new_dyn(2);
    let term = SubDomainTreeTN::from_treetn(
        TreeTN::from_tensors(
            vec![IdxTensor::from_dense(vec![site], vec![1.0, 2.0]).unwrap()],
            vec![0usize],
        )
        .unwrap(),
    )
    .unwrap();
    let items = BTreeMap::from([
        (
            vec![(1, 0)],
            Item {
                terms: vec![term.clone()],
            },
        ),
        (
            vec![(1, 1)],
            Item {
                terms: vec![term.clone()],
            },
        ),
    ]);
    let multiple_terms = BTreeMap::from([(
        vec![(0, 0)],
        Item {
            terms: vec![term.clone(), term],
        },
    )]);
    let error = RetainedWork::default()
        .include(&multiple_terms, &options)
        .unwrap_err();
    assert!(matches!(
        error,
        PartitionedTreeTNError::ResourceLimit {
            limit: "max_terms",
            value: 2,
            ..
        }
    ));
    let error = RetainedWork::default()
        .include(&items, &options)
        .unwrap_err();
    assert!(matches!(
        error,
        PartitionedTreeTNError::ResourceLimit {
            limit: "max_terms",
            value: 2,
            ..
        }
    ));
    options.max_terms = 8;
    options.max_work_items = 1;
    let error = RetainedWork::default()
        .include(&items, &options)
        .unwrap_err();
    assert!(matches!(
        error,
        PartitionedTreeTNError::ResourceLimit {
            limit: "max_work_items",
            value: 2,
            ..
        }
    ));
    options.max_work_items = 3;
    options.max_terms = 3;
    let mut used = RetainedWork { items: 1, terms: 1 };
    used.include(&items, &options).unwrap();
    assert_eq!((used.items, used.terms), (3, 3));
    let error = used.include(&items, &options).unwrap_err();
    assert!(matches!(
        error,
        PartitionedTreeTNError::ResourceLimit {
            limit: "max_work_items",
            value: 5,
            ..
        }
    ));
}

#[test]
fn candidate_counts_only_children_retained_after_restriction() {
    let geom = geometry(&[1]);
    let site = geom.axes[0].inputs[0].clone();
    let tensor = IdxTensor::from_dense(vec![site.clone()], vec![2.0, 3.0]).unwrap();
    let term = SubDomainTreeTN::new(
        TreeTN::from_tensors(vec![tensor], vec![0usize]).unwrap(),
        Projector::from_pairs([(site, 0)]).unwrap(),
    )
    .unwrap();
    let items = BTreeMap::from([(vec![(0, 0)], Item { terms: vec![term] })]);
    let options = MergeRefineOptions {
        merge_policy: MergePolicy::Tolerance,
        max_terms: 1,
        ..Default::default()
    };
    let context = ProbeContext {
        geometry: &geom,
        center: &0,
        options: &options,
        level_index: 1,
        share: 0.0,
    };
    let root = geom.root_output(0);
    let shape = merge_shape(&geom, 1, &items).unwrap();
    let trial = RegionTrial {
        context: &context,
        region: &root,
        items: &items,
        wanted: None,
        budget: 0.0,
        shape,
        max_children: child_limit(&context, shape).unwrap(),
    };
    let chosen = trial
        .choose(
            1,
            RetainedWork::default(),
            &mut MergeCounters::default(),
            &mut MergeExecution::Legacy,
        )
        .unwrap();
    assert_eq!(chosen.kind, Kind::Single(0));
    assert_eq!((chosen.retained.items, chosen.retained.terms), (1, 1));
    assert_eq!(chosen.regions.len(), 2);
    assert_eq!(
        chosen
            .regions
            .iter()
            .filter(|(_, items, _)| !items.is_empty())
            .count(),
        1
    );
    let value = &chosen
        .regions
        .iter()
        .find(|(_, items, _)| !items.is_empty())
        .unwrap()
        .1;
    let dense = value.values().next().unwrap().terms[0]
        .data()
        .to_dense()
        .unwrap();
    assert_eq!(dense.to_vec::<f64>().unwrap(), vec![2.0, 0.0]);
}

#[test]
fn over_limit_split_preserves_feasible_nonuniform_unsplit_candidate() {
    fn check<T: tensor4all_core::TensorElement + From<f64>>() {
        let mut geom = geometry(&[2]);
        geom.spectators = vec![Projector::new()];
        let root = geom.root_output(0);
        let term = SubDomainTreeTN::from_treetn(
            TreeTN::from_tensors(
                vec![IdxTensor::from_dense(
                    geom.axes[0].outputs.clone(),
                    [1.0, 2.0, 3.0, 4.0].into_iter().map(T::from).collect(),
                )
                .unwrap()],
                vec![0usize],
            )
            .unwrap(),
        )
        .unwrap();
        // The reviewer's exact reproduction: a two-bit axis, nonuniform leaves
        // (1, 0) and (2, 2), two distinct parents and no sibling pair.
        let items = BTreeMap::from([
            (vec![(1, 0)], Item::single(term.clone())),
            (vec![(2, 2)], Item::single(term.clone())),
        ]);
        let shape = merge_shape(&geom, 1, &items).unwrap();
        assert_eq!((shape.parents, shape.pairs), (2, 0));
        for (max_work_items, max_terms, previous) in [(3, 8, 0), (8, 3, 0), (4, 4, 1)] {
            let options = MergeRefineOptions {
                merge_policy: MergePolicy::Tolerance,
                max_work_items,
                max_terms,
                ..Default::default()
            };
            let context = ProbeContext {
                geometry: &geom,
                center: &0,
                options: &options,
                level_index: 1,
                share: 0.0,
            };
            let trial = RegionTrial {
                context: &context,
                region: &root,
                items: &items,
                wanted: None,
                budget: 0.0,
                shape,
                max_children: child_limit(&context, shape).unwrap(),
            };
            let retained = RetainedWork {
                items: previous,
                terms: previous,
            };
            let error = trial
                .candidate(
                    &[0],
                    Kind::Single(0),
                    retained,
                    &mut MergeCounters::default(),
                    &mut MergeExecution::Legacy,
                )
                .err()
                .unwrap();
            assert!(matches!(
                error,
                PartitionedTreeTNError::ResourceLimit { .. }
            ));
            let mut counters = MergeCounters::default();
            let chosen = trial
                .choose(1, retained, &mut counters, &mut MergeExecution::Legacy)
                .unwrap();
            assert_eq!(chosen.kind, Kind::Unsplit);
            assert_eq!(chosen.regions.len(), 1);
            assert_eq!(chosen.regions[0].0, root);
            assert_eq!(chosen.regions[0].2, 0.0);
            assert_eq!(
                (chosen.retained.items, chosen.retained.terms),
                (previous + 2, previous + 2)
            );
            assert_eq!(counters.refined_regions, 0);
            assert_eq!(counters.stopped_regions, 1);
            assert_eq!(counters.pruned_regions, 0);
            // The rejected probe must not replace or alter either retained term.
            let expected = term.data().to_dense().unwrap();
            for item in chosen.regions[0].1.values() {
                assert_eq!(item.terms.len(), 1);
                let actual = item.terms[0].data().to_dense().unwrap();
                assert_eq!(actual.sub(&expected).unwrap().maxabs().unwrap(), 0.0);
            }
        }
    }
    check::<f64>();
    check::<num_complex::Complex64>();
}

#[test]
fn serial_joint_probes_keep_the_chosen_partition_and_its_ledger() {
    let mut geom = geometry(&[2, 2]);
    geom.input_depths = vec![1, 1];
    geom.spectators = vec![Projector::new()];
    let root = geom.root_output(0);
    // Empty items are reachable after exact cancellation. Their zero storage
    // makes the documented tie order observable without backend factorization.
    let items: BTreeMap<_, _> = (0..2)
        .flat_map(|a| {
            (0..2).map(move |b| (vec![(1, a), (1, b)], Item::<usize> { terms: Vec::new() }))
        })
        .collect();
    let shape = merge_shape(&geom, 1, &items).unwrap();
    assert_eq!((shape.parents, shape.pairs), (1, 3));
    let options = MergeRefineOptions {
        merge_policy: MergePolicy::Tolerance,
        ..Default::default()
    };
    let context = ProbeContext {
        geometry: &geom,
        center: &0,
        options: &options,
        level_index: 1,
        share: 0.0,
    };
    let mut counters = MergeCounters::default();
    let trial = RegionTrial {
        context: &context,
        region: &root,
        items: &items,
        wanted: None,
        budget: 1.0,
        shape,
        max_children: (4096, "max_work_items"),
    };
    let selected = trial
        .choose(
            1,
            RetainedWork::default(),
            &mut counters,
            &mut MergeExecution::Legacy,
        )
        .unwrap();
    assert_eq!(selected.kind, Kind::Joint);
    assert_eq!(
        selected
            .regions
            .iter()
            .map(|(key, _, _)| key.prefix.clone())
            .collect::<BTreeSet<_>>(),
        (0..2)
            .flat_map(|a| (0..2).map(move |b| vec![(1, a), (1, b)]))
            .collect()
    );
    assert!(selected.regions.iter().all(|(_, _, error)| *error == 0.0));
    assert_eq!(counters.additions, 27);
    assert_eq!(counters.refined_regions, 1);
    assert_eq!(counters.stopped_regions, 0);
    assert_eq!(counters.pruned_regions, 0);
    let mut counters = MergeCounters::default();
    let stopped = trial
        .choose(
            2,
            RetainedWork::default(),
            &mut counters,
            &mut MergeExecution::Legacy,
        )
        .unwrap();
    assert_eq!(stopped.kind, Kind::Unsplit);
    assert_eq!(counters.additions, 3);
    let mut counters = MergeCounters::default();
    let (next, components) = advance(
        &context,
        BTreeMap::from([(root.clone(), items.clone())]),
        1,
        None,
        1.0,
        &mut counters,
        &mut MergeExecution::Legacy,
    )
    .unwrap();
    assert!(next.is_empty());
    assert!(components.is_empty());
    assert_eq!(counters.additions, 27);

    // Each single-axis candidate fits, but planning four joint children does
    // not. Keep the first single on the deterministic tie, without aborting.
    let mut counters = MergeCounters::default();
    let selected = RegionTrial {
        max_children: (2, "max_work_items"),
        ..trial
    }
    .choose(
        1,
        RetainedWork::default(),
        &mut counters,
        &mut MergeExecution::Legacy,
    )
    .unwrap();
    assert_eq!(selected.kind, Kind::Single(0));
    assert_eq!(selected.regions.len(), 2);
    assert_eq!(counters.additions, 15);
    assert_eq!(counters.refined_regions, 1);
    assert_eq!(counters.stopped_regions, 1);
    assert_eq!(counters.pruned_regions, 0);

    // Single-axis probes each exclude a sibling, but only the selected joint
    // split contributes its three cut children. Empty retained tensors do not
    // turn a coverage count into an output-result count.
    let wanted = vec![vec![(1, 0), (1, 0)]];
    let mut counters = MergeCounters::default();
    let selected = RegionTrial {
        wanted: Some(&wanted),
        ..trial
    }
    .choose(
        1,
        RetainedWork::default(),
        &mut counters,
        &mut MergeExecution::Legacy,
    )
    .unwrap();
    assert_eq!(selected.kind, Kind::Joint);
    assert_eq!(selected.regions.len(), 1);
    assert_eq!(counters.pruned_regions, 3);
    assert_eq!(counters.refined_regions, 1);
}

/// A region that intersects no requested output region keeps no child key in
/// any candidate. Every candidate then stores zero parameters, so the singles
/// pass and the joint split wins the tie. The documented counter semantics
/// (#1130 design: selected split decisions, including selections whose children
/// are all pruned) count that selection as one refinement and all `2^axes` of
/// its children as pruned, while nothing is restricted, added, or retained.
#[test]
fn fully_pruned_region_counts_its_selected_split_and_every_child() {
    let mut geom = geometry(&[2, 2]);
    geom.input_depths = vec![1, 1];
    geom.spectators = vec![Projector::new()];
    let region = OutputKey {
        spectator: 0,
        prefix: vec![(1, 1), (1, 1)],
    };
    let wanted = vec![vec![(1, 0), (1, 0)]];
    let items: BTreeMap<_, _> = (0..2)
        .flat_map(|a| {
            (0..2).map(move |b| (vec![(1, a), (1, b)], Item::<usize> { terms: Vec::new() }))
        })
        .collect();
    let shape = merge_shape(&geom, 1, &items).unwrap();
    assert_eq!((shape.parents, shape.pairs), (1, 3));
    let options = MergeRefineOptions {
        merge_policy: MergePolicy::Tolerance,
        ..Default::default()
    };
    let context = ProbeContext {
        geometry: &geom,
        center: &0,
        options: &options,
        level_index: 1,
        share: 0.0,
    };
    let trial = RegionTrial {
        context: &context,
        region: &region,
        items: &items,
        wanted: Some(&wanted),
        budget: 1.0,
        shape,
        max_children: (4096, "max_work_items"),
    };
    assert_eq!(geom.refining_axes(&region, 2), vec![0, 1]);
    let mut counters = MergeCounters::default();
    let selected = trial
        .choose(
            2,
            RetainedWork::default(),
            &mut counters,
            &mut MergeExecution::Legacy,
        )
        .unwrap();
    assert_eq!(selected.kind, Kind::Joint);
    assert!(selected.regions.is_empty());
    assert_eq!(selected.parameters, 0);
    assert_eq!(
        (
            counters.refined_regions,
            counters.stopped_regions,
            counters.pruned_regions
        ),
        (1, 0, 4)
    );
    assert_eq!((counters.additions, counters.projections), (0, 0));

    let mut counters = MergeCounters::default();
    let (next, components) = advance(
        &context,
        BTreeMap::from([(region, items)]),
        2,
        Some(&wanted),
        1.0,
        &mut counters,
        &mut MergeExecution::Legacy,
    )
    .unwrap();
    assert!(next.is_empty());
    assert!(components.is_empty());
    assert_eq!(
        (
            counters.refined_regions,
            counters.stopped_regions,
            counters.pruned_regions
        ),
        (1, 0, 4)
    );
}

#[test]
fn joint_retained_limits_reject_only_resource_failures() {
    let mut geom = geometry(&[2, 2]);
    geom.spectators = vec![Projector::new()];
    let root = geom.root_output(0);
    let term = SubDomainTreeTN::from_treetn(
        TreeTN::from_tensors(
            vec![IdxTensor::from_dense(
                geom.axes
                    .iter()
                    .flat_map(|axis| axis.outputs.clone())
                    .collect(),
                (1..=16).map(f64::from).collect(),
            )
            .unwrap()],
            vec![0usize],
        )
        .unwrap(),
    )
    .unwrap();
    let items = BTreeMap::from([
        (vec![(1, 0), (0, 0)], Item::single(term.clone())),
        (vec![(2, 2), (0, 0)], Item::single(term)),
    ]);
    let shape = merge_shape(&geom, 1, &items).unwrap();
    for (max_work_items, max_terms) in [(5, 16), (16, 5)] {
        let options = MergeRefineOptions {
            merge_policy: MergePolicy::Tolerance,
            max_work_items,
            max_terms,
            ..Default::default()
        };
        let context = ProbeContext {
            geometry: &geom,
            center: &0,
            options: &options,
            level_index: 1,
            share: 0.0,
        };
        let trial = RegionTrial {
            context: &context,
            region: &root,
            items: &items,
            wanted: None,
            budget: 0.0,
            shape,
            max_children: child_limit(&context, shape).unwrap(),
        };
        let retained = RetainedWork::default();
        let error = trial
            .candidate(
                &[0, 1],
                Kind::Joint,
                retained,
                &mut MergeCounters::default(),
                &mut MergeExecution::Legacy,
            )
            .err()
            .unwrap();
        assert!(matches!(
            error,
            PartitionedTreeTNError::ResourceLimit { value: 6, .. }
        ));
        assert!(trial
            .probe(
                &mut Wave::new(),
                &[0, 1],
                Kind::Joint,
                retained,
                &mut MergeCounters::default(),
                &mut MergeExecution::Legacy
            )
            .unwrap()
            .is_none());
        let chosen = trial
            .choose(
                1,
                retained,
                &mut MergeCounters::default(),
                &mut MergeExecution::Legacy,
            )
            .unwrap();
        // Dense single-node projections retain their full payload, so these
        // splits do not pay. Resource handling must not change that decision.
        assert_eq!(chosen.kind, Kind::Unsplit);
        assert_eq!((chosen.retained.items, chosen.retained.terms), (2, 2));
        assert_eq!(chosen.regions.len(), 1);
        assert_eq!(chosen.regions[0].0.prefix, vec![(0, 0), (0, 0)]);
        // Coordinate overflow is a validation failure, not a rejected resource
        // probe. It must remain observable even when an incumbent exists.
        let mut invalid_root = root.clone();
        invalid_root.prefix[0] = (usize::BITS as usize, usize::MAX);
        let error = RegionTrial {
            region: &invalid_root,
            ..trial
        }
        .probe(
            &mut Wave::new(),
            &[0],
            Kind::Single(0),
            retained,
            &mut MergeCounters::default(),
            &mut MergeExecution::Legacy,
        )
        .err()
        .unwrap();
        assert!(matches!(
            error,
            PartitionedTreeTNError::InvalidOptions { .. }
        ));
    }
}

/// The middle cut really needs rank four, while the end cuts contain redundant
/// rank-four spaces. Tolerance mode must reduce those spaces even though the
/// largest bond is unchanged.
#[test]
fn tolerance_compression_reduces_other_bonds_when_the_maximum_stays_fixed() {
    fn check<T: tensor4all_core::TensorElement + From<f64>>() {
        let sites: Vec<_> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
        let bonds: Vec<_> = (0..3).map(|_| DynIndex::new_dyn(4)).collect();
        use rand::{Rng, SeedableRng};
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1130);
        let tensors = sites
            .iter()
            .enumerate()
            .map(|(i, site)| {
                let mut indices = Vec::new();
                if i > 0 {
                    indices.push(bonds[i - 1].clone());
                }
                indices.push(site.clone());
                if i < 3 {
                    indices.push(bonds[i].clone());
                }
                let size = indices.iter().map(|index| index.dim).product();
                let values: Vec<T> = (0..size)
                    .map(|_| T::from(rng.random_range(-1.0..1.0)))
                    .collect();
                IdxTensor::from_dense(indices, values).unwrap()
            })
            .collect();
        let source = SubDomainTreeTN::from_treetn(
            TreeTN::from_tensors(tensors, (0usize..4).collect()).unwrap(),
        )
        .unwrap();
        let mut counters = MergeCounters::default();
        let (candidate, residual) = compress_item(
            &source,
            &0,
            None,
            1e-6,
            &mut counters,
            &mut MergeExecution::Legacy,
        )
        .unwrap();
        assert_eq!(candidate.max_bond_dim(), source.max_bond_dim());
        assert!(
            crate::patching::logical_parameter_count(&candidate).unwrap()
                < crate::patching::logical_parameter_count(&source).unwrap()
        );
        assert_eq!(counters.compressions, 1);
        let expected = source.data().to_dense().unwrap();
        let actual = candidate.data().to_dense().unwrap();
        let error = actual.sub(&expected).unwrap().norm().unwrap();
        assert!(
            error <= residual + 1e-12,
            "error={error:e}, residual={residual:e}"
        );
        assert!(residual <= 1e-6);
    }
    check::<f64>();
    check::<num_complex::Complex64>();
}

fn serial_lanes(count: usize) -> hataori_tenferro::TenferroLanes {
    hataori_tenferro::TenferroLanes::new(
        (0..count)
            .map(|_| tensor4all_tensorbackend::CpuEngine::serial())
            .collect(),
    )
    .unwrap()
}

/// One single-term item over every output site of `geometry`.
fn dense_item(geometry: &ScheduleGeometry, values: Vec<f64>) -> Item<usize> {
    let sites: Vec<_> = geometry
        .axes
        .iter()
        .flat_map(|axis| axis.outputs.iter().cloned())
        .collect();
    let tensor = IdxTensor::from_dense(sites, values).unwrap();
    let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).unwrap();
    Item::single(SubDomainTreeTN::from_treetn(tree).unwrap())
}

/// Two regions of one input-sibling pair each, forced to split, whose four
/// candidates drop the norms `1`, `2^-53`, `2^-53`, ... The ordered sum loses
/// every `2^-53` against the leading one; a sum of subtotals does not.
#[test]
fn pooled_level_folds_dropped_norms_in_serial_order() {
    let mut geom = geometry(&[1]);
    geom.spectators = vec![Projector::new(); 2];
    let half_ulp = 2.0_f64.powi(-53);
    let pair = |low: f64, high: f64| {
        BTreeMap::from([
            (vec![(1, 0)], dense_item(&geom, vec![low, 0.0])),
            (vec![(1, 1)], dense_item(&geom, vec![0.0, high])),
        ])
    };
    let level = BTreeMap::from([
        (geom.root_output(0), pair(1.0, 0.0)),
        (geom.root_output(1), pair(half_ulp, half_ulp)),
    ]);
    // Every contribution fits its share and is dropped.
    let options = MergeRefineOptions {
        merge_policy: MergePolicy::Tolerance,
        output_split_depth: Some(1),
        ..Default::default()
    };
    let context = ProbeContext {
        geometry: &geom,
        center: &0,
        options: &options,
        level_index: 1,
        share: 0.0,
    };
    let run = |execution: &mut MergeExecution<'_, '_>| {
        let mut counters = MergeCounters::default();
        let (next, _) = advance(
            &context,
            level.clone(),
            1,
            None,
            16.0,
            &mut counters,
            execution,
        )
        .unwrap();
        assert!(next.is_empty());
        (counters.dropped_terms, counters.dropped_error.to_bits())
    };
    let serial = run(&mut MergeExecution::Legacy);
    for count in [1, 2, 4] {
        let mut lanes = serial_lanes(count);
        assert_eq!(
            run(&mut MergeExecution::Lanes(&mut lanes)),
            serial,
            "{count} lanes"
        );
    }
}

/// With two axes the children of different input parents interleave in key
/// order. Parent `(0, 0)` fails at its third child and parent `(0, 1)` at its
/// second, which has the lower key: the serial loop meets the latter first.
#[test]
fn pooled_candidate_reports_the_first_serial_error() {
    let mut geom = geometry(&[2, 2]);
    geom.spectators = vec![Projector::new()];
    let good = || dense_item(&geom, (1..=16).map(f64::from).collect());
    // Two ways to fail with different errors: a term on a foreign site, and a
    // term whose norm overflows.
    let foreign = {
        let tensor = IdxTensor::from_dense(vec![DynIndex::new_dyn(2)], vec![1.0, 2.0]).unwrap();
        let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).unwrap();
        Item::single(SubDomainTreeTN::from_treetn(tree).unwrap())
    };
    let overflowing = dense_item(&geom, vec![f64::MAX; 16]);
    let items = BTreeMap::from([
        (vec![(2, 0), (2, 0)], good()),
        (vec![(2, 0), (2, 1)], good()),
        (vec![(2, 0), (2, 2)], good()),
        (vec![(2, 0), (2, 3)], overflowing),
        (vec![(2, 1), (2, 0)], foreign),
    ]);
    let options = MergeRefineOptions {
        merge_policy: MergePolicy::Tolerance,
        ..Default::default()
    };
    let context = ProbeContext {
        geometry: &geom,
        center: &0,
        options: &options,
        level_index: 1,
        share: 0.0,
    };
    let root = geom.root_output(0);
    let mut incurred = 0.0;
    let serial = restrict_and_merge(
        &context,
        &items,
        &Projector::new(),
        &mut MergeCounters::default(),
        &mut incurred,
        &mut MergeExecution::Legacy,
    )
    .unwrap_err();
    assert!(
        matches!(serial, PartitionedTreeTNError::NonFiniteAdaptiveValue),
        "{serial:?}"
    );
    let mut lanes = serial_lanes(2);
    let batches = parallel::restrict_and_merge_candidate_requests_on_lanes(
        &mut lanes,
        vec![parallel::CandidateBatchRequest {
            context,
            items: &items,
            keys: vec![root],
        }],
        None,
    )
    .unwrap();
    let pooled = batches.into_iter().next().unwrap().err().unwrap();
    assert_eq!(format!("{pooled:?}"), format!("{serial:?}"));
}

/// Candidate waves change where a region's candidates are computed, not which
/// one is kept, what it holds, or what the schedule counts.
#[test]
fn candidate_waves_match_the_serial_region() {
    let mut geom = geometry(&[1, 1]);
    geom.spectators = vec![Projector::new()];
    let root = geom.root_output(0);
    let constant = || dense_item(&geom, vec![1.0; 4]);
    let uniform = BTreeMap::from([
        (vec![(1, 0), (1, 0)], constant()),
        (vec![(1, 0), (1, 1)], constant()),
        (vec![(1, 1), (1, 0)], constant()),
    ]);
    let separated = split_probe_items(&geom, 0.9375);
    let empty: BTreeMap<_, _> = uniform
        .keys()
        .map(|key| (key.clone(), Item::<usize> { terms: Vec::new() }))
        .collect();
    let prefix = |count| RetainedWork {
        items: count,
        terms: count,
    };
    // Items, incoming prefix, `max_work_items`, planned-child limit, split cap,
    // and the candidate the serial loop keeps.
    let cases = [
        (&separated, prefix(0), 4, 4, None, Kind::Joint),
        // Admission rejects axis 0 after its merges; axis 1 still fits.
        (
            &split_probe_items(&geom, 0.5),
            prefix(3),
            4,
            4,
            None,
            Kind::Single(1),
        ),
        // Planning rejects the joint probe before any merge.
        (&empty, prefix(0), 4, 2, None, Kind::Single(0)),
        // Planning rejects both single-axis probes as well.
        (&empty, prefix(0), 4, 1, None, Kind::Unsplit),
        (&uniform, prefix(0), 4, 4, None, Kind::Unsplit),
        (&uniform, prefix(0), 4, 4, Some(1), Kind::Joint),
    ];
    for (case, (items, retained, max_work_items, children, split_depth, kind)) in
        cases.into_iter().enumerate()
    {
        for limit in [None, std::num::NonZeroUsize::new(1)] {
            let options = MergeRefineOptions {
                merge_policy: MergePolicy::Tolerance,
                max_work_items,
                output_split_depth: split_depth,
                max_parallel_leaf_applications: limit,
                ..Default::default()
            };
            let context = ProbeContext {
                geometry: &geom,
                center: &0,
                options: &options,
                level_index: 1,
                share: 0.0,
            };
            let trial = RegionTrial {
                context: &context,
                region: &root,
                items,
                wanted: None,
                budget: 4.0,
                shape: merge_shape(&geom, 1, items).unwrap(),
                max_children: (children, "max_work_items"),
            };
            let run = |execution: &mut MergeExecution<'_, '_>| {
                let mut counters = MergeCounters::default();
                let chosen = trial.choose(1, retained, &mut counters, execution).unwrap();
                let regions: Vec<_> = chosen
                    .regions
                    .iter()
                    .map(|(key, items, incurred)| {
                        (key.clone(), item_value_bits(items), incurred.to_bits())
                    })
                    .collect();
                assert_eq!(chosen.kind, kind, "case {case}");
                (
                    regions,
                    chosen.parameters,
                    (chosen.retained.items, chosen.retained.terms),
                    (counters.dropped_terms, counters.dropped_error.to_bits()),
                    (counters.additions, counters.projections),
                    (counters.compression_attempts, counters.compressions),
                    (counters.refined_regions, counters.stopped_regions),
                    (counters.pruned_regions, counters.max_transient_bond_dim),
                )
            };
            let serial = run(&mut MergeExecution::Legacy);
            for count in [1, 2, 4] {
                let mut lanes = serial_lanes(count);
                assert_eq!(
                    run(&mut MergeExecution::Lanes(&mut lanes)),
                    serial,
                    "case {case}, {count} lanes, limit {limit:?}"
                );
            }
        }
    }
}

/// Several lanes prepare all single-axis probes of a region together. One lane
/// prepares nothing, which keeps the serial memory bound of two candidates.
#[test]
fn candidate_waves_need_several_lanes() {
    let mut geom = geometry(&[1, 1]);
    geom.spectators = vec![Projector::new()];
    let root = geom.root_output(0);
    let items = split_probe_items(&geom, 0.5);
    let options = MergeRefineOptions {
        merge_policy: MergePolicy::Tolerance,
        ..Default::default()
    };
    let context = ProbeContext {
        geometry: &geom,
        center: &0,
        options: &options,
        level_index: 1,
        share: 0.0,
    };
    let shape = merge_shape(&geom, 1, &items).unwrap();
    let trial = RegionTrial {
        context: &context,
        region: &root,
        items: &items,
        wanted: None,
        budget: 4.0,
        shape,
        max_children: child_limit(&context, shape).unwrap(),
    };
    let singles: [(Kind, &[usize]); 2] = [(Kind::Single(0), &[0]), (Kind::Single(1), &[1])];
    let prepared = |execution: &mut MergeExecution<'_, '_>| {
        trial
            .prepare(&singles, execution)
            .unwrap()
            .into_iter()
            .map(|(kind, batch)| (kind, batch.unwrap().regions.len()))
            .collect::<Vec<_>>()
    };
    assert!(prepared(&mut MergeExecution::Legacy).is_empty());
    let mut lanes = serial_lanes(1);
    assert!(prepared(&mut MergeExecution::Lanes(&mut lanes)).is_empty());
    let mut lanes = serial_lanes(2);
    assert_eq!(
        prepared(&mut MergeExecution::Lanes(&mut lanes)),
        [(Kind::Single(0), 2), (Kind::Single(1), 2)]
    );
}

#[test]
fn cost_ordered_jobs_return_results_and_errors_in_canonical_order_concurrently() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Barrier,
    };

    let jobs = || {
        vec![
            (0usize, 0usize, 1u128, 0usize),
            (0, 1, 3, 1),
            (1, 0, 4, 2),
            (0, 2, 2, 3),
        ]
    };
    for limit in [None, std::num::NonZeroUsize::new(2)] {
        let mut lanes = hataori_tenferro::TenferroLanes::new(vec![
            tensor4all_tensorbackend::CpuEngine::serial(),
            tensor4all_tensorbackend::CpuEngine::serial(),
            tensor4all_tensorbackend::CpuEngine::serial(),
            tensor4all_tensorbackend::CpuEngine::serial(),
        ])
        .unwrap();
        let rendezvous = Arc::new(Barrier::new(2));
        let active = AtomicUsize::new(0);
        let peak = AtomicUsize::new(0);
        let results = parallel::run_cost_ordered_jobs_on_lanes(
            &mut lanes,
            jobs(),
            limit,
            |index, _session| {
                let current = active.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(current, Ordering::SeqCst);
                rendezvous.wait();
                active.fetch_sub(1, Ordering::SeqCst);
                if index == 1 {
                    Err(invalid("job-1-failed"))
                } else {
                    Ok(index)
                }
            },
        )
        .unwrap();
        assert_eq!(
            results.iter().map(|(key, _)| *key).collect::<Vec<_>>(),
            vec![(0, 0), (0, 1), (0, 2), (1, 0)]
        );
        assert!(matches!(&results[0].1, Ok(0)));
        assert!(matches!(
            &results[1].1,
            Err(PartitionedTreeTNError::InvalidOptions { reason, .. }) if reason.contains("job-1-failed")
        ));
        assert!(matches!(&results[2].1, Ok(3)));
        assert!(matches!(&results[3].1, Ok(2)));
        assert!(
            peak.load(Ordering::SeqCst) >= 2,
            "limit={limit:?}: cost-ordered jobs must not be serialized"
        );
    }
}
