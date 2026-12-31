use super::*;
use std::{
    num::NonZeroUsize,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Barrier,
    },
};
use tenferro_cpu::CpuEngine;
use tensor4all_treetn::TreeTN;

#[test]
fn run_jobs_on_lanes_lpt_respects_parallel_limit_and_restores_canonical_order() {
    let mut lanes = TenferroLanes::new((0..4).map(|_| CpuEngine::serial()).collect())
        .expect("four serial lanes");
    let rendezvous = Arc::new(Barrier::new(2));
    let active = AtomicUsize::new(0);
    let peak = AtomicUsize::new(0);

    let results = run_jobs_on_lanes_lpt(
        &mut lanes,
        vec![0, 1, 2, 3],
        NonZeroUsize::new(2),
        |_| WorkCost::ZERO,
        |index, _| {
            let current = active.fetch_add(1, Ordering::SeqCst) + 1;
            peak.fetch_max(current, Ordering::SeqCst);
            rendezvous.wait();
            active.fetch_sub(1, Ordering::SeqCst);
            Ok(index * index)
        },
    )
    .expect("bounded LPT dispatch");

    assert_eq!(results, vec![0, 1, 4, 9]);
    assert_eq!(peak.load(Ordering::SeqCst), 2);
}

#[test]
fn run_jobs_on_lanes_lpt_keeps_first_error_canonical_across_batches() {
    let mut lanes = TenferroLanes::new((0..2).map(|_| CpuEngine::serial()).collect())
        .expect("two serial lanes");
    let jobs = [(0, 1), (1, 2), (2, 8), (3, 9)]
        .into_iter()
        .map(|(index, dimension)| {
            let site = DynIndex::new_dyn(dimension);
            let tensor = IdxTensor::from_dense(vec![site], vec![1.0; dimension])
                .expect("valid work estimate tensor");
            let tree =
                TreeTN::from_tensors(vec![tensor], vec![0usize]).expect("valid one-node tree");
            (
                index,
                SubDomainTreeTN::from_treetn(tree).expect("valid subdomain"),
            )
        })
        .collect();

    let error = run_jobs_on_lanes_lpt(
        &mut lanes,
        jobs,
        NonZeroUsize::new(2),
        |(_, term)| WorkCost::of_subdomain(term),
        |(index, _), _| match index {
            3 => Err(PartitionedTreeTNError::Empty),
            0 => Err(invalid("canonical-item-0-wins")),
            _ => Ok(index),
        },
    )
    .expect_err("the lowest canonical error must win across bounded batches");

    assert!(
        matches!(error, PartitionedTreeTNError::InvalidOptions { reason, .. } if reason.contains("canonical-item-0-wins"))
    );
}

#[test]
fn run_jobs_on_lanes_lpt_canonical_earlier_error_wins_over_faster_later_error() {
    use std::sync::atomic::AtomicBool;

    for limit in [None, NonZeroUsize::new(2)] {
        let mut lanes =
            TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).expect("two lanes");
        let item1_failed = AtomicBool::new(false);
        let executed_beyond_wave = AtomicUsize::new(0);

        let err = run_jobs_on_lanes_lpt(
            &mut lanes,
            vec![0usize, 1, 2, 3, 4, 5],
            limit,
            |_| WorkCost::ZERO,
            |idx, _session| {
                if idx == 1 {
                    item1_failed.store(true, Ordering::Release);
                    Err(PartitionedTreeTNError::Empty)
                } else if idx == 0 {
                    while !item1_failed.load(Ordering::Acquire) {
                        std::hint::spin_loop();
                    }
                    Err(invalid("canonical-item-0-wins"))
                } else {
                    executed_beyond_wave.fetch_add(1, Ordering::SeqCst);
                    Ok(idx)
                }
            },
        )
        .expect_err("canonical item 0 failure must win over faster item 1 failure");

        assert!(
            matches!(err, PartitionedTreeTNError::InvalidOptions { reason, .. } if reason.contains("canonical-item-0-wins")),
            "limit={limit:?}: expected canonical item 0 InvalidOptions error, got {err:?}"
        );
        assert_eq!(
            executed_beyond_wave.load(Ordering::SeqCst),
            0,
            "limit={limit:?}: no jobs beyond the in-flight wave should execute once first_failed is set"
        );
    }
}

#[test]
fn run_jobs_on_lanes_cooperatively_cancels_later_items_after_first_error() {
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial()]).expect("single lane");
    let executed_before_or_at_fail = AtomicUsize::new(0);
    let executed_after_fail = AtomicUsize::new(0);

    let err = run_jobs_on_lanes(&mut lanes, vec![0usize, 1, 2, 3], |idx, _session| {
        if idx == 0 {
            executed_before_or_at_fail.fetch_add(1, Ordering::SeqCst);
            Err(invalid("canonical-item-0-failed"))
        } else {
            executed_after_fail.fetch_add(1, Ordering::SeqCst);
            Ok(idx)
        }
    })
    .expect_err("item 0 failure must propagate");

    assert!(
        matches!(err, PartitionedTreeTNError::InvalidOptions { reason, .. } if reason.contains("canonical-item-0-failed")),
        "expected item 0 error, got {err:?}"
    );
    assert_eq!(executed_before_or_at_fail.load(Ordering::SeqCst), 1);
    assert_eq!(
        executed_after_fail.load(Ordering::SeqCst),
        0,
        "items with idx > first_failed must execute zero work"
    );
}

#[test]
fn run_jobs_on_lanes_canonical_earlier_error_wins_over_faster_later_error() {
    use std::sync::atomic::AtomicBool;

    let mut lanes =
        TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).expect("two lanes");
    let item1_failed = AtomicBool::new(false);
    let executed_beyond_wave = AtomicUsize::new(0);

    let err = run_jobs_on_lanes(&mut lanes, vec![0usize, 1, 2, 3, 4, 5], |idx, _session| {
        if idx == 1 {
            item1_failed.store(true, Ordering::Release);
            Err(PartitionedTreeTNError::Empty)
        } else if idx == 0 {
            while !item1_failed.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
            Err(invalid("canonical-item-0-wins"))
        } else {
            executed_beyond_wave.fetch_add(1, Ordering::SeqCst);
            Ok(idx)
        }
    })
    .expect_err("canonical item 0 failure must win over faster item 1 failure");

    assert!(
        matches!(err, PartitionedTreeTNError::InvalidOptions { reason, .. } if reason.contains("canonical-item-0-wins")),
        "expected canonical item 0 InvalidOptions error, got {err:?}"
    );
    assert_eq!(
        executed_beyond_wave.load(Ordering::SeqCst),
        0,
        "no jobs beyond the in-flight wave (idx >= 2) should execute once first_failed is set"
    );
}

#[test]
fn build_level_jobs_shares_sibling_subdomains_via_arc() {
    use tensor4all_treetn::TreeTN;

    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let selection = vec![s0.clone(), s1.clone()];
    let mut geometry = ScheduleGeometry::new(&selection, None).expect("geometry");
    let leaf = |v0: usize| -> SubDomainTreeTN<usize> {
        let bond = DynIndex::new_dyn(1);
        let t0 = IdxTensor::from_dense_compact(vec![s0.clone(), bond.clone()], vec![1.0, 2.0])
            .expect("t0");
        let t1 = IdxTensor::from_dense_compact(vec![bond, s1.clone()], vec![3.0, 4.0]).expect("t1");
        let tree = TreeTN::from_tensors(vec![t0, t1], vec![0usize, 1usize]).expect("tree");
        SubDomainTreeTN::new(
            tree,
            Projector::from_pairs([(s0.clone(), v0)]).expect("proj"),
        )
        .expect("subdomain")
    };
    let leaves = [leaf(0), leaf(1)];
    spectators::prepare(
        leaves.iter().map(SubDomainTreeTN::projector),
        &mut geometry,
        super::super::CoverageContract::Complete,
        16,
        16,
    )
    .expect("spectators");

    let mut level: BTreeMap<OutputKey, BTreeMap<InputKey, SubDomainTreeTN<usize>>> =
        BTreeMap::new();
    let root = geometry.root_output(0);
    for l in leaves {
        let key = geometry.input_prefix(l.projector()).expect("input prefix");
        level.entry(root.clone()).or_default().insert(key, l);
    }

    let mut counters = MergeCounters::default();
    let jobs = build_level_jobs(
        level,
        &geometry,
        1,
        LevelSchedule::new(1, false, 1, 1),
        None,
        false,
        &OutputFilter::All,
        &mut counters,
    )
    .expect("build jobs");
    assert_eq!(jobs.len(), 2, "1D level 1 splits into 2 child output keys");
    assert!(
        Arc::ptr_eq(&jobs[0].siblings, &jobs[1].siblings),
        "sibling slice must be shared via Arc across child jobs"
    );
}

#[test]
fn dynamic_spectator_batch_packing_packs_more_small_spectators_than_full_rows_in_triangular_fixture(
) {
    // 3-bit active axis => n_p = 8 output prefixes; 8 spectator groups where
    // spectator s (0..8) keeps triangular-tip prefixes 0..=s (1..=8 outputs).
    let depth = 3usize;
    let n_p = 1usize << depth;
    let selection: Vec<DynIndex> = (0..depth).map(|_| DynIndex::new_dyn(2)).collect();
    let mut geometry = ScheduleGeometry::new(&selection, None).expect("geometry");
    geometry.spectators = (0..n_p).map(|_| Projector::new()).collect();

    let by_spectator: Vec<Vec<InputKey>> = (0..n_p)
        .map(|s| (0..=s).map(|p| vec![(depth, p)]).collect())
        .collect();
    let tri_filter = OutputFilter::BySpectator(by_spectator);
    let full_filter = OutputFilter::All;

    // Test both unsplit active input (stage0_items = 1) and full-depth-split
    // active input (stage0_items = 8).
    let unsplit_keys: Vec<InputKey> = vec![vec![(0, 0)]];
    let full_split_keys: Vec<InputKey> = (0..n_p).map(|i| vec![(depth, i)]).collect();

    for (label, stage0_keys) in [
        ("unsplit", &unsplit_keys),
        ("full_depth_split", &full_split_keys),
    ] {
        let tri_work: Vec<Vec<usize>> = (0..n_p)
            .map(|s| {
                estimate_spectator_level_work(
                    &geometry,
                    LevelSchedule::new(depth, false, depth, depth),
                    None,
                    false,
                    &tri_filter,
                    s,
                    stage0_keys.iter(),
                )
            })
            .collect();
        let full_work: Vec<Vec<usize>> = (0..n_p)
            .map(|s| {
                estimate_spectator_level_work(
                    &geometry,
                    LevelSchedule::new(depth, false, depth, depth),
                    None,
                    false,
                    &full_filter,
                    s,
                    stage0_keys.iter(),
                )
            })
            .collect();

        // With 4 lanes, triangular-tip rows pack strictly more spectators than
        // full rows even when the active input axis is split to full depth.
        let tri_batch = next_spectator_batch_len(&tri_work, 4);
        let full_batch = next_spectator_batch_len(&full_work, 4);
        assert!(
            tri_batch > full_batch,
            "{label}: expected triangular tip batch ({tri_batch}) > full batch ({full_batch}); tri_work={tri_work:?}, full_work={full_work:?}"
        );

        // Estimate-vs-actual loop: sum of per-spectator estimates across all
        // spectators matches the exact live butterfly item count at each level.
        let estimated_totals: Vec<usize> = (0..depth)
            .map(|lvl| tri_work.iter().map(|w| w[lvl]).sum())
            .collect();
        let expected_totals: Vec<usize> = if label == "unsplit" {
            vec![12, 20, 36]
        } else {
            vec![48, 40, 36]
        };
        assert_eq!(
            estimated_totals, expected_totals,
            "{label}: estimate totals must match exact per-level work"
        );
    }

    // Reversed-direction pin: at lane_budget = 4 (target 8 items per level),
    // smaller uniform rows ([2, 2]) pack more spectators (all three, 6 items
    // per level) than a heavy leading row ([8, 8]) (1).
    assert_eq!(
        next_spectator_batch_len(&[vec![2, 2], vec![2, 2], vec![2, 2]], 4),
        3
    );
    assert_eq!(next_spectator_batch_len(&[vec![8, 8], vec![1, 1]], 4), 1);

    // Mixed over-budget and under-budget rows drain cleanly to completion with
    // batch = 1 for over-budget spectators.
    let mut mixed = vec![
        vec![64, 64],
        vec![2, 2],
        vec![2, 2],
        vec![32, 32],
        vec![1, 1],
    ];
    let mut batches = Vec::new();
    while !mixed.is_empty() {
        let take = next_spectator_batch_len(&mixed, 4);
        assert!(take >= 1);
        batches.push(take);
        mixed.drain(..take);
    }
    assert_eq!(batches, vec![1, 2, 1, 1]);

    // Empty pending list returns 0.
    assert_eq!(next_spectator_batch_len(&[], 16), 0);
}

#[test]
fn spectator_batch_packs_past_the_old_two_lane_cap_until_every_level_reaches_target() {
    // At lane_budget = 4 the old rule capped a level at `2 * L = 8` accumulated
    // items and sealed the batch as soon as every level held `L = 4`. A
    // spectator whose levels are uneven therefore blocked every following
    // spectator, leaving one or two butterfly jobs per lane at each level of
    // every batch and a straggler tail per level (#1794).

    // Level 1 is far over the old 8-item cap but level 0 is under the target,
    // so the batch keeps packing: 2 spectators instead of the old 1.
    let uneven = vec![vec![2, 5, 5], vec![2, 5, 5]];
    assert_eq!(next_spectator_batch_len(&uneven, 4), 2);

    // The widened ceiling still seals a batch: a second [2, 9] row would push
    // level 1 to 18, above the 4 * L = 16 ceiling, while level 0 (4) is still
    // below the target, so the batch stays 1 long.
    let ceiling = vec![vec![2, 9], vec![2, 9], vec![2, 9]];
    assert_eq!(next_spectator_batch_len(&ceiling, 4), 1);
}

#[test]
fn equal_l1_and_l2_shares_never_overshoot_budget() {
    for &budget in &[1.0, 0.3, 1e-7, 1e-12, f64::from_bits(1)] {
        for &count in &[0usize, 1, 2, 3, 7, 17, 29, 49, 64, 4097] {
            let l1 = equal_l1_share(budget, count);
            assert!(l1.is_finite() && l1 >= 0.0);
            let mut sum = 0.0_f64;
            for _ in 0..count {
                sum += l1;
            }
            assert!(
                sum <= budget,
                "L1 share overshoot for budget={budget:e} count={count}: sum={sum:e}"
            );

            let l2 = equal_l2_share(budget, count);
            assert!(l2.is_finite() && l2 >= 0.0);
            let mut acc = 0.0_f64;
            for _ in 0..count {
                acc = acc.hypot(l2);
            }
            assert!(
                acc <= budget,
                "L2 share overshoot for budget={budget:e} count={count}: acc={acc:e}"
            );
        }
    }
    assert_eq!(equal_l1_share(0.0, 4), 0.0);
    assert_eq!(equal_l2_share(0.0, 4), 0.0);
    assert_eq!(equal_l1_share(-1.0, 4), 0.0);
    assert_eq!(equal_l2_share(f64::NAN, 4), 0.0);
}

#[test]
fn is_chain_network_accepts_chains_and_rejects_branched_trees() {
    use std::collections::HashSet;

    // 1-node tree is a chain.
    let mut single = SiteIndexNetwork::<usize, DynIndex>::new();
    single
        .add_node(0, HashSet::from([DynIndex::new_dyn(2)]))
        .unwrap();
    assert!(is_chain_network(&single));

    // 4-node chain: 0 - 1 - 2 - 3.
    let mut chain = SiteIndexNetwork::<usize, DynIndex>::new();
    for node in 0..4usize {
        chain
            .add_node(node, HashSet::from([DynIndex::new_dyn(2)]))
            .unwrap();
    }
    for (u, v) in [(0, 1), (1, 2), (2, 3)] {
        chain.add_edge(&u, &v).unwrap();
    }
    assert!(is_chain_network(&chain));

    // 4-node star: hub 0 connected to 1, 2, 3.
    let mut star = SiteIndexNetwork::<usize, DynIndex>::new();
    for node in 0..4usize {
        star.add_node(node, HashSet::from([DynIndex::new_dyn(2)]))
            .unwrap();
    }
    for leaf in 1..4usize {
        star.add_edge(&0, &leaf).unwrap();
    }
    assert!(!is_chain_network(&star));
}

#[test]
fn merge_plan_verifier_enforces_exact_unit_correspondence_and_rejects_drops_or_duplicates() {
    let r0 = OutputKey {
        spectator: 0,
        prefix: vec![(1, 0)],
    };
    let r1 = OutputKey {
        spectator: 1,
        prefix: vec![(1, 1)],
    };
    let r_unplanned = OutputKey {
        spectator: 2,
        prefix: vec![(1, 0)],
    };
    let p0: InputKey = vec![(0, 0)];
    let p_unplanned: InputKey = vec![(1, 1)];

    let plan = MergeAllowancePlan {
        merge_allowance: 1.0,
        level_allocations: vec![1.0],
        region_allocations: vec![equal_l2_share(1.0, 2)],
        planned_spectators: BTreeSet::from([0, 1]),
        planned_regions: vec![BTreeSet::from([r0.clone(), r1.clone()])],
        planned_parent_inputs: FxHashMap::from_iter([
            (0usize, vec![BTreeSet::from([p0.clone()])]),
            (1usize, vec![BTreeSet::from([p0.clone()])]),
        ]),
        planned_job_counts: vec![2],
    };

    // Unplanned region / sibling group rejected by `job_allowance`.
    assert!(plan.job_allowance(0, &r_unplanned, &p0).is_err());
    assert!(plan.job_allowance(0, &r0, &p_unplanned).is_err());
    assert!(plan.job_allowance(1, &r0, &p0).is_err());
    assert!(plan.job_allowance(0, &r0, &p0).is_ok());

    // Exact 1-to-1 correspondence across two spectator batches passes.
    let mut ok_verifier = MergePlanVerifier::new(&plan);
    ok_verifier.record_spectator_batch([0]).unwrap();
    ok_verifier
        .record_planned_unit(0, r0.clone(), p0.clone())
        .unwrap();
    ok_verifier
        .record_level_regions(
            0,
            &BTreeSet::from([r0.clone()]),
            &[(r0.clone(), 0.1)],
            false,
        )
        .unwrap();
    ok_verifier.record_spectator_batch([1]).unwrap();
    ok_verifier
        .record_planned_unit(0, r1.clone(), p0.clone())
        .unwrap();
    ok_verifier
        .record_level_regions(
            0,
            &BTreeSet::from([r1.clone()]),
            &[(r1.clone(), 0.1)],
            false,
        )
        .unwrap();
    ok_verifier.finish().unwrap();

    // Dropped spectator batch is caught by `finish`.
    let mut dropped_spectator = MergePlanVerifier::new(&plan);
    dropped_spectator.record_spectator_batch([0]).unwrap();
    dropped_spectator
        .record_planned_unit(0, r0.clone(), p0.clone())
        .unwrap();
    dropped_spectator
        .record_level_regions(0, &BTreeSet::from([r0.clone()]), &[], false)
        .unwrap();
    assert!(dropped_spectator.finish().is_err());

    // Duplicated spectator batch is rejected immediately.
    let mut dup_spectator = MergePlanVerifier::new(&plan);
    dup_spectator.record_spectator_batch([0]).unwrap();
    assert!(dup_spectator.record_spectator_batch([0]).is_err());

    // Duplicated planned unit is rejected immediately.
    let mut dup_unit = MergePlanVerifier::new(&plan);
    dup_unit.record_spectator_batch([0, 1]).unwrap();
    dup_unit
        .record_planned_unit(0, r0.clone(), p0.clone())
        .unwrap();
    assert!(dup_unit
        .record_planned_unit(0, r0.clone(), p0.clone())
        .is_err());

    // Duplicated summed region across batches is rejected immediately.
    let mut dup_region = MergePlanVerifier::new(&plan);
    dup_region.record_spectator_batch([0]).unwrap();
    dup_region
        .record_level_regions(0, &BTreeSet::from([r0.clone()]), &[], false)
        .unwrap();
    assert!(dup_region
        .record_level_regions(0, &BTreeSet::from([r0.clone()]), &[], false)
        .is_err());

    // Dropped job (both spectators visited, only 1 of 2 jobs run) is caught by `finish`.
    let mut dropped_job = MergePlanVerifier::new(&plan);
    dropped_job.record_spectator_batch([0, 1]).unwrap();
    dropped_job
        .record_planned_unit(0, r0.clone(), p0.clone())
        .unwrap();
    dropped_job
        .record_level_regions(0, &BTreeSet::from([r0.clone()]), &[], false)
        .unwrap();
    assert!(dropped_job.finish().is_err());

    // Over-budget region residual is rejected immediately.
    let mut over_budget = MergePlanVerifier::new(&plan);
    over_budget.record_spectator_batch([0]).unwrap();
    assert!(over_budget
        .record_level_regions(
            0,
            &BTreeSet::from([r0.clone()]),
            &[(r0, plan.region_allocations[0] + 1e-6)],
            false,
        )
        .is_err());
}

#[test]
fn merge_volume_plan_job_budget_looks_up_planned_regions_and_rejects_unplanned() {
    let r0 = OutputKey {
        spectator: 0,
        prefix: vec![(1, 0)],
    };
    let r1 = OutputKey {
        spectator: 1,
        prefix: vec![(1, 1)],
    };
    let r_unplanned = OutputKey {
        spectator: 2,
        prefix: vec![(1, 0)],
    };
    let p0: InputKey = vec![(0, 0)];
    let p1: InputKey = vec![(0, 1)];
    let p_unplanned: InputKey = vec![(1, 1)];
    let plan = MergeVolumePlan {
        level_budgets_squared: vec![1.0],
        // Region volumes 1:3 over the two cells: cell 0 gets 1/4, cell 1 3/4.
        region_budgets_squared: vec![BTreeMap::from([(r0.clone(), 0.25), (r1.clone(), 0.75)])],
        planned_regions: vec![BTreeSet::from([r0.clone(), r1.clone()])],
        // Cell 0 builds its region from one parent group, cell 1 from two.
        planned_parent_inputs: FxHashMap::from_iter([
            (0usize, vec![BTreeSet::from([p0.clone()])]),
            (1usize, vec![BTreeSet::from([p0.clone(), p1.clone()])]),
        ]),
    };
    assert!((plan.region_budget_squared(0, &r0).unwrap() - 0.25).abs() < 1e-15);
    assert!((plan.region_budget_squared(0, &r1).unwrap() - 0.75).abs() < 1e-15);
    assert!((plan.job_budget_squared(0, &r0, &p0).unwrap() - 0.25).abs() < 1e-15);
    assert!((plan.job_budget_squared(0, &r1, &p0).unwrap() - 0.375).abs() < 1e-15);
    assert!((plan.job_budget_squared(0, &r1, &p1).unwrap() - 0.375).abs() < 1e-15);
    // Unplanned spectator, region, level, and parent group are rejected.
    assert!(plan.region_budget_squared(0, &r_unplanned).is_err());
    assert!(plan.region_budget_squared(1, &r0).is_err());
    assert!(plan.job_budget_squared(0, &r_unplanned, &p0).is_err());
    assert!(plan.job_budget_squared(1, &r0, &p0).is_err());
    assert!(plan.job_budget_squared(0, &r0, &p1).is_err());
    assert!(plan.job_budget_squared(0, &r0, &p_unplanned).is_err());
}

/// A bond-dimension-one chain over `sites`, every site tensor `[1, 1]`.
fn product_chain(sites: &[DynIndex]) -> SubDomainTreeTN<usize> {
    use tensor4all_treetn::TreeTN;

    let bonds: Vec<DynIndex> = (1..sites.len()).map(|_| DynIndex::new_dyn(1)).collect();
    let tensors: Vec<IdxTensor> = sites
        .iter()
        .enumerate()
        .map(|(position, site)| {
            let mut indices = Vec::with_capacity(3);
            if position > 0 {
                indices.push(bonds[position - 1].clone());
            }
            indices.push(site.clone());
            if position + 1 < sites.len() {
                indices.push(bonds[position].clone());
            }
            IdxTensor::from_dense_compact(indices, vec![1.0, 1.0]).expect("site tensor")
        })
        .collect();
    let tree = TreeTN::from_tensors(tensors, (0..sites.len()).collect()).expect("chain");
    SubDomainTreeTN::from_treetn(tree).expect("free subdomain")
}

/// Stage 0 level of one free spectator cell over a one-axis, two-bit selection
/// with four singleton input patches, each image carrying the two selected
/// sites and `spectator_sites` free binary spectator sites.
///
/// Level 1 refines the root into two child regions and groups the four input
/// keys into `J = 2` parent sibling groups; level 2 has four child regions and
/// `J = 1`.
fn two_bit_stage0_level(
    spectator_sites: usize,
) -> (
    ScheduleGeometry,
    BTreeMap<OutputKey, BTreeMap<InputKey, SubDomainTreeTN<usize>>>,
) {
    let selection: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let mut geometry = ScheduleGeometry::new(&selection, None).expect("geometry");
    geometry.spectators = vec![Projector::new()];
    let sites: Vec<DynIndex> = selection
        .iter()
        .cloned()
        .chain((0..spectator_sites).map(|_| DynIndex::new_dyn(2)))
        .collect();
    let image = product_chain(&sites);
    let items: BTreeMap<InputKey, SubDomainTreeTN<usize>> = (0..4usize)
        .map(|value| (vec![(2usize, value)], image.clone()))
        .collect();
    let level = BTreeMap::from([(geometry.root_output(0), items)]);
    (geometry, level)
}

/// Sum of the planned volume job budgets of every `(child region, parent
/// sibling group)` unit at each level, with the unit count.
fn planned_job_budget_sums(
    geometry: &ScheduleGeometry,
    level: &BTreeMap<OutputKey, BTreeMap<InputKey, SubDomainTreeTN<usize>>>,
    plan: &MergeVolumePlan,
) -> Vec<(f64, usize)> {
    let walk = walk_planned_regions(
        geometry,
        LevelSchedule::new(2, false, 2, 2),
        None,
        false,
        &OutputFilter::All,
        level,
    )
    .expect("walk");
    (0..2)
        .map(|slot| {
            let mut sum = 0.0_f64;
            let mut units = 0usize;
            for region in &walk.planned_regions[slot] {
                for parent in &walk.planned_parent_inputs[&region.spectator][slot] {
                    sum += plan
                        .job_budget_squared(slot, region, parent)
                        .expect("job budget");
                    units += 1;
                }
            }
            (sum, units)
        })
        .collect()
}

#[test]
fn merge_volume_plan_splits_each_region_budget_over_its_parent_sibling_groups() {
    let (geometry, level) = two_bit_stage0_level(0);
    let global_budget_squared = 0.75;
    let plan = plan_merge_volume_budgets(
        &geometry,
        LevelSchedule::new(2, false, 2, 2),
        None,
        false,
        &OutputFilter::All,
        &level,
        &VolumeBudgetGroups::whole_output(geometry.spectators.len(), global_budget_squared),
    )
    .expect("volume plan");
    let sums = planned_job_budget_sums(&geometry, &level, &plan);
    // Level 1: two regions x J = 2 parents; level 2: four regions x J = 1.
    assert_eq!(
        sums.iter().map(|&(_, units)| units).collect::<Vec<_>>(),
        [4, 4]
    );
    for (slot, &(sum, _)) in sums.iter().enumerate() {
        assert!(
            sum <= global_budget_squared && global_budget_squared - sum <= 1e-15,
            "level {} job budgets sum to {sum}, expected cutoff * ||F||^2 = {global_budget_squared}",
            slot + 1
        );
    }
}

#[test]
fn merge_volume_plan_splits_each_budget_group_over_its_own_regions() {
    // Three spectator cells (c, y) = (0, 0), (0, 1), (1, 0) in two budget
    // groups by `c`: group 0 holds two cells, group 1 one cell.
    let selection: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let (c, y) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    let mut geometry = ScheduleGeometry::new(&selection, None).expect("geometry");
    geometry.spectators = [(0, 0), (0, 1), (1, 0)]
        .into_iter()
        .map(|(cv, yv)| Projector::from_pairs([(c.clone(), cv), (y.clone(), yv)]).expect("cell"))
        .collect();
    let sites: Vec<DynIndex> = selection
        .iter()
        .cloned()
        .chain([c.clone(), y.clone()])
        .collect();
    let image = product_chain(&sites);
    let level: BTreeMap<OutputKey, BTreeMap<InputKey, SubDomainTreeTN<usize>>> = (0..3)
        .map(|spectator| {
            let items = (0..4usize)
                .map(|value| (vec![(2usize, value)], image.clone()))
                .collect();
            (geometry.root_output(spectator), items)
        })
        .collect();
    let groups = VolumeBudgetGroups {
        group_of_spectator: vec![0, 0, 1],
        budgets_squared: vec![0.6, 0.3],
    };
    let plan = plan_merge_volume_budgets(
        &geometry,
        LevelSchedule::new(2, false, 2, 2),
        None,
        false,
        &OutputFilter::All,
        &level,
        &groups,
    )
    .expect("volume plan");
    let walk = walk_planned_regions(
        &geometry,
        LevelSchedule::new(2, false, 2, 2),
        None,
        false,
        &OutputFilter::All,
        &level,
    )
    .expect("walk");
    for slot in 0..2 {
        let mut group_sums = [0.0_f64; 2];
        for region in &walk.planned_regions[slot] {
            for parent in &walk.planned_parent_inputs[&region.spectator][slot] {
                group_sums[groups.group_of_spectator[region.spectator]] += plan
                    .job_budget_squared(slot, region, parent)
                    .expect("job budget");
            }
        }
        for (group, (&sum, &budget)) in group_sums.iter().zip(&groups.budgets_squared).enumerate() {
            assert!(
                (sum - budget).abs() <= 1e-15,
                "level {}: group {group} job budgets sum to {sum}, expected its own {budget}",
                slot + 1
            );
        }
        assert_eq!(plan.level_budgets_squared[slot], 0.6 + 0.3);
    }
}

#[test]
fn merge_volume_plan_measures_free_spectator_volume_beyond_64_binary_sites() {
    // 66 free binary spectator sites: the volume 2^68 of every image overflows
    // a machine word, so the share must be measured in floating point.
    let (geometry, level) = two_bit_stage0_level(66);
    let plan = plan_merge_volume_budgets(
        &geometry,
        LevelSchedule::new(2, false, 2, 2),
        None,
        false,
        &OutputFilter::All,
        &level,
        &VolumeBudgetGroups::whole_output(geometry.spectators.len(), 1.0),
    )
    .expect("volume plan beyond 64 free binary sites");
    let sums = planned_job_budget_sums(&geometry, &level, &plan);
    for (slot, &(sum, _)) in sums.iter().enumerate() {
        assert!(
            sum <= 1.0 && 1.0 - sum <= 1e-15,
            "level {} job budgets sum to {sum}, expected 1",
            slot + 1
        );
    }
}

/// One executed butterfly job of region `child_key` whose merged tree is the
/// single-site vector `values` over `site`.
fn butterfly_outcome(
    child_key: &OutputKey,
    parent: usize,
    site: &DynIndex,
    values: [f64; 2],
) -> ButterflyOutcome<usize> {
    use tensor4all_treetn::TreeTN;

    let tensor = IdxTensor::from_dense_compact(vec![site.clone()], values.to_vec()).expect("site");
    let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).expect("tree");
    ButterflyOutcome {
        child_key: child_key.clone(),
        parent_input: vec![(1, parent)],
        value: Some(SubDomainTreeTN::from_treetn(tree).expect("subdomain")),
        projections: 1,
        additions: 0,
        max_transient_bond_dim: 1,
        compression_attempts: 1,
        compressions: 0,
        residual: 0.0,
        norm_squared: None,
        dropped_region_norm: None,
    }
}

/// Run `drop_negligible_region_on_session` on one serial lane.
fn drop_region(
    outcomes: Vec<ButterflyOutcome<usize>>,
    budget_squared: f64,
) -> Vec<ButterflyOutcome<usize>> {
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial()]).expect("single lane");
    let options = UniformMergeRefineOptions::<usize>::default();
    let mut processed = run_jobs_on_lanes(&mut lanes, vec![outcomes], |mut outcomes, session| {
        drop_negligible_region_on_session(&mut outcomes, budget_squared, &options, session)?;
        Ok(outcomes)
    })
    .expect("region drop");
    processed.pop().expect("one region")
}

#[test]
fn volume_region_drop_judges_the_assembled_region_sum_not_each_parent() {
    let site = DynIndex::new_dyn(2);
    let region = OutputKey {
        spectator: 0,
        prefix: vec![(1, 0)],
    };
    let budget_squared = 1.0;

    // Four parents, each of squared norm 0.5 <= budget, add coherently to the
    // region sum [2, 2] of squared norm 8 > budget: the region survives.
    let kept = drop_region(
        (0..4)
            .map(|parent| butterfly_outcome(&region, parent, &site, [0.5, 0.5]))
            .collect(),
        budget_squared,
    );
    assert!(
        kept.iter().all(|outcome| outcome.value.is_some()),
        "a region whose sum exceeds its budget must survive although every parent fits it"
    );
    assert!(kept
        .iter()
        .all(|outcome| outcome.dropped_region_norm.is_none()));

    // Two parents, each of squared norm 2 > budget, cancel to a zero region
    // sum: the region is dropped, and the zero-norm drop is still counted.
    let dropped = drop_region(
        vec![
            butterfly_outcome(&region, 0, &site, [1.0, 1.0]),
            butterfly_outcome(&region, 1, &site, [-1.0, -1.0]),
        ],
        budget_squared,
    );
    assert!(dropped.iter().all(|outcome| outcome.value.is_none()));
    assert_eq!(dropped[0].dropped_region_norm, Some(0.0));
    let mut counters = MergeCounters::default();
    let assembled = assemble_level(dropped, &mut counters).expect("assemble");
    assert_eq!(assembled.dropped_terms, 1);
    assert_eq!(counters.dropped_terms, 1);
    assert_eq!(counters.dropped_error, 0.0);
}

fn butterfly_outcome_c64(
    region: &OutputKey,
    parent: usize,
    site: &DynIndex,
    entries: [num_complex::Complex64; 2],
) -> ButterflyOutcome<usize> {
    let tensor = IdxTensor::from_dense(vec![site.clone()], entries.to_vec()).expect("tensor");
    let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).expect("tree");
    ButterflyOutcome {
        child_key: region.clone(),
        parent_input: vec![(0, parent)],
        value: Some(SubDomainTreeTN::from_treetn(tree).expect("subdomain")),
        projections: 1,
        additions: 0,
        max_transient_bond_dim: 1,
        compression_attempts: 1,
        compressions: 0,
        residual: 0.0,
        norm_squared: None,
        dropped_region_norm: None,
    }
}

fn make_chain_subdomain(
    sites: &[DynIndex],
    bond_dim: usize,
    seed: u64,
    scale: f64,
) -> SubDomainTreeTN<usize> {
    let n = sites.len();
    let bonds: Vec<DynIndex> = (0..n - 1).map(|_| DynIndex::new_dyn(bond_dim)).collect();
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut next_val = || -> f64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 33) as f64) / ((1u64 << 31) as f64);
        (u - 0.5) * 0.2
    };
    let mut tensors = Vec::with_capacity(n);
    for i in 0..n {
        let mut inds = Vec::new();
        let mut len = sites[i].dim;
        if i > 0 {
            inds.push(bonds[i - 1].clone());
            len *= bonds[i - 1].dim;
        }
        inds.push(sites[i].clone());
        if i + 1 < n {
            inds.push(bonds[i].clone());
            len *= bonds[i].dim;
        }
        let mut data: Vec<f64> = (0..len).map(|_| next_val()).collect();
        if i == 0 {
            for v in &mut data {
                *v *= scale;
            }
        }
        tensors.push(IdxTensor::from_dense(inds, data).expect("chain tensor"));
    }
    let tree = TreeTN::from_tensors(tensors, (0..n).collect()).expect("chain tree");
    SubDomainTreeTN::from_treetn(tree).expect("chain subdomain")
}

#[test]
fn volume_region_drop_two_stage_matches_exact_sum_across_all_branches() {
    let site = DynIndex::new_dyn(2);
    let region = OutputKey {
        spectator: 0,
        prefix: vec![(1, 0)],
    };

    // (a) Stage 1 triangle-inequality drop: sum_norm = 0.75 <= 1.0.
    let tri_drop = drop_region(
        (0..3)
            .map(|p| butterfly_outcome(&region, p, &site, [0.25, 0.0]))
            .collect(),
        1.0,
    );
    assert!(tri_drop.iter().all(|o| o.value.is_none()));
    assert!((tri_drop[0].dropped_region_norm.expect("dropped") - 0.75).abs() < 1.0e-12);

    // (b) Stage 1 reverse-triangle-inequality keep: max_norm - rest = 3.0 - 1.0 = 2.0 > 1.0.
    let rev_tri_keep = drop_region(
        vec![
            butterfly_outcome(&region, 0, &site, [3.0, 0.0]),
            butterfly_outcome(&region, 1, &site, [-0.5, 0.0]),
            butterfly_outcome(&region, 2, &site, [0.0, 0.5]),
        ],
        1.0,
    );
    assert!(rev_tri_keep.iter().all(|o| o.value.is_some()));
    assert!(rev_tri_keep.iter().all(|o| o.dropped_region_norm.is_none()));

    // (c1) Stage 2 pairwise-Gram keep: sum_norm = 1.6 > 1.0, max - rest = 0.0, gram = 2.56 > 1.0.
    let gram_keep = drop_region(
        vec![
            butterfly_outcome(&region, 0, &site, [0.8, 0.0]),
            butterfly_outcome(&region, 1, &site, [0.8, 0.0]),
        ],
        1.0,
    );
    assert!(gram_keep.iter().all(|o| o.value.is_some()));

    // (c2) Stage 2 pairwise-Gram drop with partial destructive cancellation:
    // sum = [0.0, 0.2], norm^2 = 0.04 <= 1.0.
    let gram_drop = drop_region(
        vec![
            butterfly_outcome(&region, 0, &site, [0.8, 0.1]),
            butterfly_outcome(&region, 1, &site, [-0.8, 0.1]),
        ],
        1.0,
    );
    assert!(gram_drop.iter().all(|o| o.value.is_none()));
    let gram_drop_norm = gram_drop[0].dropped_region_norm.expect("dropped");
    assert!(
        gram_drop_norm >= 0.2 && (gram_drop_norm - 0.2) < 1.0e-10,
        "padded Stage-2 dropped_region_norm={gram_drop_norm} must upper-bound 0.2 tightly"
    );

    // (d) Near-threshold cancellation triggering the exact fallback:
    // sum = [0.0, 1e-7], exact norm^2 = 1e-14, while tol ~ 8e-12 >> 1e-14.
    let fallback_drop = drop_region(
        vec![
            butterfly_outcome(&region, 0, &site, [1.0, 0.0]),
            butterfly_outcome(&region, 1, &site, [-1.0, 1.0e-7]),
        ],
        1.01e-14,
    );
    assert!(fallback_drop.iter().all(|o| o.value.is_none()));
    assert!((fallback_drop[0].dropped_region_norm.expect("dropped") - 1.0e-7).abs() < 1.0e-12);

    let fallback_keep = drop_region(
        vec![
            butterfly_outcome(&region, 0, &site, [1.0, 0.0]),
            butterfly_outcome(&region, 1, &site, [-1.0, 1.0e-7]),
        ],
        0.99e-14,
    );
    assert!(fallback_keep.iter().all(|o| o.value.is_some()));

    // (e) Complex-valued TreeTN verifying 2 * Re(<T_i, T_j>):
    let c = num_complex::Complex64::new;
    // Orthogonal imaginary phase: ||[1, 0] + [i, 0]||^2 = 2.0.
    let c64_keep = drop_region(
        vec![
            butterfly_outcome_c64(&region, 0, &site, [c(1.0, 0.0), c(0.0, 0.0)]),
            butterfly_outcome_c64(&region, 1, &site, [c(0.0, 1.0), c(0.0, 0.0)]),
        ],
        1.5,
    );
    assert!(c64_keep.iter().all(|o| o.value.is_some()));

    let c64_drop = drop_region(
        vec![
            butterfly_outcome_c64(&region, 0, &site, [c(1.0, 0.0), c(0.0, 0.0)]),
            butterfly_outcome_c64(&region, 1, &site, [c(0.0, 1.0), c(0.0, 0.0)]),
        ],
        2.5,
    );
    assert!(c64_drop.iter().all(|o| o.value.is_none()));
    let c64_drop_norm = c64_drop[0].dropped_region_norm.expect("dropped");
    assert!(
        c64_drop_norm >= 2.0_f64.sqrt() && (c64_drop_norm - 2.0_f64.sqrt()) < 1.0e-10,
        "padded Stage-2 c64 dropped_region_norm={c64_drop_norm} must upper-bound sqrt(2) tightly"
    );

    // Anti-phase imaginary cancellation: ||[i, 0] + [-i, 0]||^2 = 0.0.
    let c64_cancel = drop_region(
        vec![
            butterfly_outcome_c64(&region, 0, &site, [c(0.0, 1.0), c(0.0, 0.0)]),
            butterfly_outcome_c64(&region, 1, &site, [c(0.0, -1.0), c(0.0, 0.0)]),
        ],
        0.5,
    );
    assert!(c64_cancel.iter().all(|o| o.value.is_none()));
    assert_eq!(c64_cancel[0].dropped_region_norm, Some(0.0));
}

#[test]
fn volume_region_drop_on_lanes_matches_serial_and_never_enters_global_backend() {
    let site = DynIndex::new_dyn(2);
    let options = UniformMergeRefineOptions::<usize>::default();
    let make_region = |idx: usize| OutputKey {
        spectator: idx,
        prefix: vec![(1, 0)],
    };
    let c = num_complex::Complex64::new;

    // Build a multi-region batch exercising single-term, Stage 1 drop/keep,
    // Stage 2 Gram drop/keep, complex-valued regions, and multi-lane exact-sum
    // fallback (both drop and keep) simultaneously.
    let batch: Vec<(OutputKey, f64, Vec<ButterflyOutcome<usize>>)> = vec![
        (
            make_region(0),
            1.0,
            vec![butterfly_outcome(&make_region(0), 0, &site, [0.5, 0.0])],
        ),
        (
            make_region(1),
            1.0,
            (0..3)
                .map(|p| butterfly_outcome(&make_region(1), p, &site, [0.25, 0.0]))
                .collect(),
        ),
        (
            make_region(2),
            1.0,
            vec![
                butterfly_outcome(&make_region(2), 0, &site, [3.0, 0.0]),
                butterfly_outcome(&make_region(2), 1, &site, [-0.5, 0.0]),
            ],
        ),
        (
            make_region(3),
            1.0,
            vec![
                butterfly_outcome(&make_region(3), 0, &site, [0.8, 0.0]),
                butterfly_outcome(&make_region(3), 1, &site, [0.8, 0.0]),
            ],
        ),
        (
            make_region(4),
            1.0,
            vec![
                butterfly_outcome(&make_region(4), 0, &site, [0.8, 0.1]),
                butterfly_outcome(&make_region(4), 1, &site, [-0.8, 0.1]),
            ],
        ),
        (
            make_region(5),
            1.0,
            vec![
                butterfly_outcome_c64(&make_region(5), 0, &site, [c(0.8, 0.2), c(0.0, 0.0)]),
                butterfly_outcome_c64(&make_region(5), 1, &site, [c(-0.8, 0.2), c(0.0, 0.0)]),
            ],
        ),
        // Multi-lane fallback drop: sum = [0, 1e-7], exact norm^2 = 1e-14 <= 1.01e-14.
        (
            make_region(6),
            1.01e-14,
            vec![
                butterfly_outcome(&make_region(6), 0, &site, [1.0, 0.0]),
                butterfly_outcome(&make_region(6), 1, &site, [-1.0, 1.0e-7]),
            ],
        ),
        // Multi-lane fallback keep (Complex64): sum = [0, 1e-7 i], exact norm^2 = 1e-14 > 0.99e-14.
        (
            make_region(7),
            0.99e-14,
            vec![
                butterfly_outcome_c64(&make_region(7), 0, &site, [c(0.0, 1.0), c(0.0, 0.0)]),
                butterfly_outcome_c64(&make_region(7), 1, &site, [c(0.0, -1.0), c(0.0, 1.0e-7)]),
            ],
        ),
    ];

    // Multi-lane f32 cancellation regions (6-site D=8 chain with leaf perturbation):
    // verifies that `drop_negligible_regions_on_lanes` scales `region.eps` by
    // `ScalarKind::epsilon()` rather than `f64::EPSILON` and routes to exact fallback.
    let f32_sites: Vec<DynIndex> = (0..6).map(|_| DynIndex::new_dyn(2)).collect();
    let f32_t1 = make_chain_subdomain_f32(&f32_sites, 8, 6, 1.0, None);
    let f32_t2 = make_chain_subdomain_f32(&f32_sites, 8, 6, -1.0, Some((99, 1.0e-3)));
    let f32_exact_norm_sq = {
        let mut s_lanes = TenferroLanes::new(vec![CpuEngine::serial()]).expect("1 lane");
        run_jobs_on_lanes(
            &mut s_lanes,
            vec![vec![f32_t1.clone(), f32_t2.clone()]],
            |subs, session| {
                let refs: Vec<&SubDomainTreeTN<usize>> = subs.iter().collect();
                exact_sum_norm_squared_on_session(&refs, &options, session)
            },
        )
        .expect("f32 exact norm")
        .pop()
        .expect("one")
    };
    let make_f32_pair = |region_idx: usize| -> Vec<ButterflyOutcome<usize>> {
        let key = make_region(region_idx);
        [f32_t1.clone(), f32_t2.clone()]
            .into_iter()
            .enumerate()
            .map(|(p, sub)| ButterflyOutcome {
                child_key: key.clone(),
                parent_input: vec![(0, p)],
                value: Some(sub),
                projections: 1,
                additions: 0,
                max_transient_bond_dim: 8,
                compression_attempts: 1,
                compressions: 0,
                residual: 0.0,
                norm_squared: None,
                dropped_region_norm: None,
            })
            .collect()
    };
    let mut batch = batch;
    batch.push((make_region(8), 0.8 * f32_exact_norm_sq, make_f32_pair(8)));
    batch.push((make_region(9), 1.25 * f32_exact_norm_sq, make_f32_pair(9)));

    let volume = MergeVolumePlan {
        level_budgets_squared: vec![batch.iter().map(|(_, b, _)| *b).sum()],
        region_budgets_squared: vec![batch.iter().map(|(k, b, _)| (k.clone(), *b)).collect()],
        planned_regions: vec![batch.iter().map(|(k, _, _)| k.clone()).collect()],
        planned_parent_inputs: FxHashMap::default(),
    };
    let flat_outcomes: Vec<ButterflyOutcome<usize>> =
        batch.into_iter().flat_map(|(_, _, os)| os).collect();

    // Serial reference with the exact per-region budgets from `volume`.
    let mut serial_lanes =
        TenferroLanes::new(vec![CpuEngine::serial()]).expect("single serial lane");
    let mut grouped: BTreeMap<OutputKey, Vec<ButterflyOutcome<usize>>> = BTreeMap::new();
    for o in &flat_outcomes {
        grouped
            .entry(o.child_key.clone())
            .or_default()
            .push(ButterflyOutcome {
                child_key: o.child_key.clone(),
                parent_input: o.parent_input.clone(),
                value: o.value.clone(),
                projections: o.projections,
                additions: o.additions,
                max_transient_bond_dim: o.max_transient_bond_dim,
                compression_attempts: o.compression_attempts,
                compressions: o.compressions,
                residual: o.residual,
                norm_squared: o.norm_squared,
                dropped_region_norm: o.dropped_region_norm,
            });
    }
    let serial_expected: Vec<ButterflyOutcome<usize>> = grouped
        .into_iter()
        .flat_map(|(key, os)| {
            let b_sq = volume.region_budget_squared(0, &key).expect("budget");
            let mut processed =
                run_jobs_on_lanes(&mut serial_lanes, vec![os], |mut os, session| {
                    drop_negligible_region_on_session(&mut os, b_sq, &options, session)?;
                    Ok(os)
                })
                .expect("serial drop");
            processed.pop().expect("one")
        })
        .collect();

    // Run `drop_negligible_regions_on_lanes` on 4 lanes while holding the global backend!
    let (locked_tx, locked_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let holder = std::thread::spawn(move || {
        tensor4all_tensorbackend::with_default_backend(|_global| {
            let _ = locked_tx.send(());
            let _ = release_rx.recv();
        });
    });
    locked_rx.recv().expect("global backend locked");

    let mut lanes = TenferroLanes::new((0..4).map(|_| CpuEngine::serial()).collect())
        .expect("four serial lanes");
    let lane_out =
        drop_negligible_regions_on_lanes(&mut lanes, flat_outcomes, &volume, 0, false, &options)
            .expect("lane drop while global backend held");

    let _ = release_tx.send(());
    holder.join().expect("holder thread");

    assert_eq!(lane_out.len(), serial_expected.len());
    for (lane, serial) in lane_out.iter().zip(serial_expected.iter()) {
        assert_eq!(lane.value.is_some(), serial.value.is_some());
        assert_eq!(
            lane.dropped_region_norm.map(f64::to_bits),
            serial.dropped_region_norm.map(f64::to_bits)
        );
        assert_eq!(lane.residual.to_bits(), serial.residual.to_bits());
    }
}

/// Copy one outcome so the same executed batch can be judged twice: with the
/// squared norms the butterfly jobs stored inline and with them stripped.
fn copy_butterfly_outcome(outcome: &ButterflyOutcome<usize>) -> ButterflyOutcome<usize> {
    ButterflyOutcome {
        child_key: outcome.child_key.clone(),
        parent_input: outcome.parent_input.clone(),
        value: outcome.value.clone(),
        projections: outcome.projections,
        additions: outcome.additions,
        max_transient_bond_dim: outcome.max_transient_bond_dim,
        compression_attempts: outcome.compression_attempts,
        compressions: outcome.compressions,
        residual: outcome.residual,
        norm_squared: outcome.norm_squared,
        dropped_region_norm: outcome.dropped_region_norm,
    }
}

#[test]
fn volume_butterfly_jobs_store_inline_norm_squared_and_skip_the_stage1_lane_fanout() {
    let sites: Vec<DynIndex> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let region = |spectator: usize| OutputKey {
        spectator,
        prefix: vec![(1, 0)],
    };
    let child_projector = Projector::from_pairs([(sites[0].clone(), 0usize)]).expect("projector");
    let options = UniformMergeRefineOptions::<usize> {
        merge_budget: MergeBudget::Volume {
            cutoff: 1.0e-12,
            reference_norm_squared: Some(1.0),
        },
        ..Default::default()
    };
    let make_job = |spectator: usize, parent: usize| ButterflyJob {
        child_key: region(spectator),
        child_projector: child_projector.clone(),
        parent_input: vec![(1, parent)],
        siblings: Arc::from(vec![
            make_chain_subdomain(&sites, 3, 11 + spectator as u64, 1.0),
            make_chain_subdomain(&sites, 3, 23 + spectator as u64, 0.5),
        ]) as Arc<[SubDomainTreeTN<usize>]>,
        is_output_frozen: false,
    };

    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let mut outcomes: Vec<ButterflyOutcome<usize>> = Vec::new();
    for &(spectator, parent) in &[(0usize, 0usize), (0, 1), (1, 0), (1, 1)] {
        let outcome = execute_butterfly_job_on_session(
            make_job(spectator, parent),
            &0,
            &options,
            MergeBudgetMode::Volume {
                budget_squared: 1.0e-12,
            },
            true,
            &mut session,
        )
        .expect("volume butterfly job");
        // The job measured the squared norm of its own truncated tree, so the
        // volume drop judge never has to measure it again on a lane.
        let mut probe = outcome.value.clone().expect("live region");
        let expected = probe
            .norm_squared_on_session(&mut session)
            .expect("independent norm");
        let stored = outcome.norm_squared.expect("inline norm");
        assert!((stored - expected).abs() <= 1.0e-12 * expected.max(1.0));
        outcomes.push(outcome);
    }

    // A non-volume budget asks for no norm, so the job stores none.
    let exact = execute_butterfly_job_on_session(
        make_job(2, 0),
        &0,
        &options,
        MergeBudgetMode::Exact,
        true,
        &mut session,
    )
    .expect("exact butterfly job");
    assert!(exact.norm_squared.is_none());

    let volume = MergeVolumePlan {
        level_budgets_squared: vec![2.0e-12],
        region_budgets_squared: vec![[(region(0), 1.0e-12), (region(1), 1.0e-12)]
            .into_iter()
            .collect()],
        planned_regions: vec![[region(0), region(1)].into_iter().collect()],
        planned_parent_inputs: FxHashMap::default(),
    };
    let mut lanes = TenferroLanes::new((0..2).map(|_| CpuEngine::serial()).collect())
        .expect("two serial lanes");

    // Reference: the same batch with the inline norms stripped must still work
    // through the Stage-1 fan-out, so the counter observes the difference.
    let batch_source: Vec<ButterflyOutcome<usize>> =
        outcomes.iter().map(copy_butterfly_outcome).collect();
    let stripped: Vec<ButterflyOutcome<usize>> = batch_source
        .iter()
        .map(|outcome| {
            let mut copy = copy_butterfly_outcome(outcome);
            copy.norm_squared = None;
            copy
        })
        .collect();
    STAGE1_TERM_JOBS.with(|count| count.set(0));
    let dispatched =
        drop_negligible_regions_on_lanes(&mut lanes, stripped, &volume, 0, false, &options)
            .expect("stripped volume drop");
    assert_eq!(
        STAGE1_TERM_JOBS.with(|count| count.get()),
        4,
        "a batch without inline norms dispatches one Stage-1 job per live term"
    );

    STAGE1_TERM_JOBS.with(|count| count.set(0));
    let judged =
        drop_negligible_regions_on_lanes(&mut lanes, outcomes, &volume, 0, false, &options)
            .expect("inline volume drop");
    assert_eq!(
        STAGE1_TERM_JOBS.with(|count| count.get()),
        0,
        "inline norms must remove the second lane fan-out over the butterflies just produced"
    );

    assert_eq!(judged.len(), dispatched.len());
    for (inline, dispatched) in judged.iter().zip(dispatched.iter()) {
        assert_eq!(inline.child_key, dispatched.child_key);
        assert_eq!(inline.parent_input, dispatched.parent_input);
        assert_eq!(inline.value.is_some(), dispatched.value.is_some());
        assert_eq!(
            inline.dropped_region_norm.map(f64::to_bits),
            dispatched.dropped_region_norm.map(f64::to_bits)
        );
        assert_eq!(inline.residual.to_bits(), dispatched.residual.to_bits());
    }

    // A partly cached region dispatches only the term it has no norm for, and
    // that term's norm still lands in its own canonical slot: the decision
    // matches the fully cached run.
    let mut mixed: Vec<ButterflyOutcome<usize>> =
        batch_source.iter().map(copy_butterfly_outcome).collect();
    mixed[0].norm_squared = None;
    STAGE1_TERM_JOBS.with(|count| count.set(0));
    let mixed_judged =
        drop_negligible_regions_on_lanes(&mut lanes, mixed, &volume, 0, false, &options)
            .expect("mixed volume drop");
    assert_eq!(
        STAGE1_TERM_JOBS.with(|count| count.get()),
        1,
        "only the term without a cached norm is dispatched"
    );
    for (mixed, cached) in mixed_judged.iter().zip(judged.iter()) {
        assert_eq!(mixed.value.is_some(), cached.value.is_some());
        assert_eq!(
            mixed.dropped_region_norm.map(f64::to_bits),
            cached.dropped_region_norm.map(f64::to_bits)
        );
        assert_eq!(mixed.residual.to_bits(), cached.residual.to_bits());
    }
}

#[test]
fn volume_norm_probe_is_skipped_for_terms_that_are_not_judged() {
    // A patch carrying an implicit identity node cannot be norm-measured
    // (`ImplicitIdentityUnsupported`) but is a valid butterfly merge input.
    // Intermediate multi-term regions are passed through unjudged, so the
    // butterfly job must not probe them for a volume norm: probing would
    // canonicalize and fail on a value the pass-through has to hand on intact.
    let s_out = DynIndex::new_dyn(2);
    let s_in = DynIndex::new_dyn(2);
    let bond = DynIndex::new_dyn(1);
    let t0 = IdxTensor::from_dense(
        vec![s_out, s_in, bond.clone()],
        vec![2.0_f64, 0.0, 0.0, 3.0],
    )
    .expect("t0");
    let t1 = IdxTensor::from_dense(vec![bond], vec![1.0_f64]).expect("t1");
    let tree = TreeTN::from_tensors(vec![t0, t1], vec![0usize, 1usize]).expect("tree");
    let patch = SubDomainTreeTN::with_implicit_identity_nodes(tree, Projector::new(), [1usize])
        .expect("implicit identity patch");
    assert!(patch.has_implicit_identity_nodes());

    let make_job = |spectator: usize| ButterflyJob {
        child_key: OutputKey {
            spectator,
            prefix: vec![(1, 0)],
        },
        child_projector: Projector::new(),
        parent_input: vec![(1, 0)],
        siblings: Arc::from(vec![patch.clone()]) as Arc<[SubDomainTreeTN<usize>]>,
        is_output_frozen: false,
    };
    let options = UniformMergeRefineOptions::<usize>::default();
    let volume_mode = MergeBudgetMode::Volume {
        budget_squared: 1.0e-12,
    };

    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let unprobed = execute_butterfly_job_on_session(
        make_job(0),
        &0,
        &options,
        volume_mode,
        false,
        &mut session,
    )
    .expect("unjudged pass-through must not measure a volume norm");
    assert!(unprobed.norm_squared.is_none());
    assert!(unprobed.value.is_some());

    let probed = execute_butterfly_job_on_session(
        make_job(1),
        &0,
        &options,
        volume_mode,
        true,
        &mut session,
    );
    match probed {
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported { .. }) => {}
        Err(other) => panic!("expected an implicit-identity failure, got {other:?}"),
        Ok(_) => panic!("probing the same tree must fail on the implicit identity node"),
    }
}

#[test]
fn volume_region_drop_multiterm_gram_matches_exact_sum() {
    let sites: Vec<DynIndex> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let n_regions = 4usize;
    let k_terms = 12usize;
    let bond_dim = 20usize;
    let options = UniformMergeRefineOptions::<usize>::default();

    let mut flat_outcomes = Vec::with_capacity(n_regions * k_terms);
    for r in 0..n_regions {
        let region = OutputKey {
            spectator: r,
            prefix: vec![(1, 0)],
        };
        for p in 0..k_terms {
            // Alternate signs so terms partially cancel and land in Stage 2 Gram.
            let sign = if p % 2 == 0 { 1.0 } else { -0.95 };
            let sub =
                make_chain_subdomain(&sites, bond_dim, (r as u64) * 1000 + (p as u64) + 1, sign);
            flat_outcomes.push(ButterflyOutcome {
                child_key: region.clone(),
                parent_input: vec![(0, p)],
                value: Some(sub),
                projections: 1,
                additions: 0,
                max_transient_bond_dim: bond_dim,
                compression_attempts: 1,
                compressions: 0,
                residual: 0.0,
                norm_squared: None,
                dropped_region_norm: None,
            });
        }
    }

    // Choose a budget strictly between exact_norm_sq and (sum_norm)^2 so EVERY
    // region is forced into Stage 2 pairwise Gram (2 drops + 2 keeps).
    let mut lanes = TenferroLanes::new((0..4).map(|_| CpuEngine::serial()).collect())
        .expect("four serial lanes");

    let mut grouped_for_setup: BTreeMap<OutputKey, Vec<SubDomainTreeTN<usize>>> = BTreeMap::new();
    for o in &flat_outcomes {
        grouped_for_setup
            .entry(o.child_key.clone())
            .or_default()
            .push(o.value.as_ref().expect("live").clone());
    }
    let mut per_region_budgets = BTreeMap::new();
    for (idx, (key, subs)) in grouped_for_setup.iter().enumerate() {
        let mut s_lanes = TenferroLanes::new(vec![CpuEngine::serial()]).expect("1 lane");
        let (norm_sqs, exact_sq) =
            run_jobs_on_lanes(&mut s_lanes, vec![subs.clone()], |mut subs, session| {
                let mut nsqs = Vec::with_capacity(subs.len());
                for s in &mut subs {
                    nsqs.push(s.norm_squared_on_session(session)?);
                }
                let refs: Vec<&SubDomainTreeTN<usize>> = subs.iter().collect();
                let ex = exact_sum_norm_squared_on_session(&refs, &options, session)?;
                Ok((nsqs, ex))
            })
            .expect("setup norms")
            .pop()
            .expect("one");
        // Half the regions get budget just above exact_sq (Stage 2 drop), half
        // just below exact_sq (Stage 2 keep), all strictly below sum_norm^2.
        let b_sq = if idx % 2 == 0 {
            exact_sq * 2.0
        } else {
            exact_sq * 0.5
        };
        assert!(
            matches!(
                decide_stage1_drop(&norm_sqs, b_sq, f64::EPSILON),
                Stage1DropDecision::Undecided { .. }
            ),
            "region {idx} must enter Stage 2 Gram (exact_sq={exact_sq}, b_sq={b_sq})"
        );
        per_region_budgets.insert(key.clone(), b_sq);
    }

    let volume = MergeVolumePlan {
        level_budgets_squared: vec![per_region_budgets.values().copied().sum()],
        region_budgets_squared: vec![per_region_budgets],
        planned_regions: vec![(0..n_regions)
            .map(|r| OutputKey {
                spectator: r,
                prefix: vec![(1, 0)],
            })
            .collect()],
        planned_parent_inputs: FxHashMap::default(),
    };

    // Baseline: exact_sum + QR per region on lanes (warmup + 5 timed iterations).
    let baseline_jobs: Vec<(OutputKey, Vec<SubDomainTreeTN<usize>>)> =
        grouped_for_setup.into_iter().collect();
    let run_baseline = |lanes: &mut TenferroLanes| -> Vec<bool> {
        run_jobs_on_lanes_lpt(
            lanes,
            baseline_jobs.clone(),
            None,
            |(_, subs)| WorkCost::sum_subdomains(subs.iter()),
            |(key, subs), session| {
                let refs: Vec<&SubDomainTreeTN<usize>> = subs.iter().collect();
                let norm_sq = exact_sum_norm_squared_on_session(&refs, &options, session)?;
                let b_sq = volume.region_budget_squared(0, &key)?;
                Ok(norm_sq <= b_sq)
            },
        )
        .expect("baseline exact_sum")
    };
    let clone_outcomes = || -> Vec<ButterflyOutcome<usize>> {
        flat_outcomes
            .iter()
            .map(|o| ButterflyOutcome {
                child_key: o.child_key.clone(),
                parent_input: o.parent_input.clone(),
                value: o.value.clone(),
                projections: o.projections,
                additions: o.additions,
                max_transient_bond_dim: o.max_transient_bond_dim,
                compression_attempts: o.compression_attempts,
                compressions: o.compressions,
                residual: o.residual,
                norm_squared: o.norm_squared,
                dropped_region_norm: o.dropped_region_norm,
            })
            .collect()
    };

    let baseline_dropped = run_baseline(&mut lanes);
    let _ =
        drop_negligible_regions_on_lanes(&mut lanes, clone_outcomes(), &volume, 0, false, &options)
            .expect("warmup optimized");

    let iters = 5u32;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        let _ = run_baseline(&mut lanes);
    }
    let baseline_elapsed = t0.elapsed() / iters;

    let mut last_optimized = Vec::new();
    let t1 = std::time::Instant::now();
    for _ in 0..iters {
        last_optimized = drop_negligible_regions_on_lanes(
            &mut lanes,
            clone_outcomes(),
            &volume,
            0,
            false,
            &options,
        )
        .expect("optimized two-stage drop");
    }
    let optimized_elapsed = t1.elapsed() / iters;

    let mut opt_by_region: BTreeMap<OutputKey, bool> = BTreeMap::new();
    for o in &last_optimized {
        opt_by_region
            .entry(o.child_key.clone())
            .or_insert(o.value.is_none());
    }
    let optimized_dropped: Vec<bool> = opt_by_region.into_values().collect();
    assert_eq!(optimized_dropped, baseline_dropped);
    assert_eq!(optimized_dropped.iter().filter(|&&d| d).count(), 2);
    assert_eq!(optimized_dropped.iter().filter(|&&d| !d).count(), 2);

    eprintln!(
        "volume_region_drop_multiterm_stage2 (regions={n_regions}, k={k_terms}, D={bond_dim}, lanes=4, avg/{iters}): \
         exact_sum={baseline_elapsed:?}, two_stage_gram={optimized_elapsed:?}, \
         speedup={:.2}x",
        baseline_elapsed.as_secs_f64() / optimized_elapsed.as_secs_f64().max(1.0e-9)
    );
}

#[test]
fn volume_region_drop_error_bound_soundness_and_f32_c32_and_nan() {
    let site = DynIndex::new_dyn(2);
    let region = OutputKey {
        spectator: 0,
        prefix: vec![(1, 0)],
    };

    // Severe cancellation: [1.0, 0.0] + [-1.0, 3.0e-8] has true norm 3.0e-8.
    // Must NOT under-report dropped_region_norm / residual as 0.0.
    let severe = drop_region(
        vec![
            butterfly_outcome(&region, 0, &site, [1.0, 0.0]),
            butterfly_outcome(&region, 1, &site, [-1.0, 3.0e-8]),
        ],
        1.0e-6,
    );
    assert!(severe.iter().all(|o| o.value.is_none()));
    let reported = severe[0].dropped_region_norm.expect("dropped");
    assert!(
        reported >= 3.0e-8 * (1.0 - 1.0e-12),
        "dropped_region_norm={reported} must bound true norm 3.0e-8"
    );
    assert!(
        severe[0].residual >= 3.0e-8 * (1.0 - 1.0e-12),
        "residual={} must bound true norm 3.0e-8",
        severe[0].residual
    );

    // Exact Stage 1 boundaries:
    // sum_norm^2 == budget_squared -> drops.
    let eq_upper = drop_region(
        vec![
            butterfly_outcome(&region, 0, &site, [0.5, 0.0]),
            butterfly_outcome(&region, 1, &site, [0.5, 0.0]),
        ],
        1.0,
    );
    assert!(eq_upper.iter().all(|o| o.value.is_none()));
    // (max_norm - rest_norm)^2 == budget_squared with opposing collinear terms -> drops.
    let eq_lower = drop_region(
        vec![
            butterfly_outcome(&region, 0, &site, [2.0, 0.0]),
            butterfly_outcome(&region, 1, &site, [-1.0, 0.0]),
        ],
        1.0,
    );
    assert!(eq_lower.iter().all(|o| o.value.is_none()));

    // f32 and Complex32 cancellation + zero-budget (cutoff = 0.0) exact fallback.
    let make_f32_outcome = |parent: usize, entries: [f32; 2]| {
        let tensor = IdxTensor::from_dense(vec![site.clone()], entries.to_vec()).expect("f32");
        let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).expect("tree");
        ButterflyOutcome {
            child_key: region.clone(),
            parent_input: vec![(0, parent)],
            value: Some(SubDomainTreeTN::from_treetn(tree).expect("sub")),
            projections: 1,
            additions: 0,
            max_transient_bond_dim: 1,
            compression_attempts: 1,
            compressions: 0,
            residual: 0.0,
            norm_squared: None,
            dropped_region_norm: None,
        }
    };
    let f32_keep_zero_budget = drop_region(
        vec![
            make_f32_outcome(0, [1.0_f32, 0.0]),
            make_f32_outcome(1, [-1.0_f32, 1.0e-3]),
        ],
        0.0,
    );
    assert!(f32_keep_zero_budget.iter().all(|o| o.value.is_some()));

    let c32 = num_complex::Complex32::new;
    let make_c32_outcome = |parent: usize, entries: [num_complex::Complex32; 2]| {
        let tensor = IdxTensor::from_dense(vec![site.clone()], entries.to_vec()).expect("c32");
        let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).expect("tree");
        ButterflyOutcome {
            child_key: region.clone(),
            parent_input: vec![(0, parent)],
            value: Some(SubDomainTreeTN::from_treetn(tree).expect("sub")),
            projections: 1,
            additions: 0,
            max_transient_bond_dim: 1,
            compression_attempts: 1,
            compressions: 0,
            residual: 0.0,
            norm_squared: None,
            dropped_region_norm: None,
        }
    };
    let c32_drop = drop_region(
        vec![
            make_c32_outcome(0, [c32(0.0, 1.0), c32(0.0, 0.0)]),
            make_c32_outcome(1, [c32(0.0, -1.0), c32(0.0, 1.0e-3)]),
        ],
        1.0e-4,
    );
    assert!(c32_drop.iter().all(|o| o.value.is_none()));
    assert!(c32_drop[0].dropped_region_norm.expect("dropped") >= 1.0e-3 * 0.99);

    // NaN norm must fail (never silently keep or convert NaN to 0.0).
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial()]).expect("1 lane");
    let options = UniformMergeRefineOptions::<usize>::default();
    let nan_outcomes = vec![butterfly_outcome(&region, 0, &site, [f64::NAN, 0.0])];
    let err = run_jobs_on_lanes(&mut lanes, vec![nan_outcomes], |mut os, session| {
        drop_negligible_region_on_session(&mut os, 1.0, &options, session)
    })
    .expect_err("NaN norm must fail");
    assert!(
        matches!(
            err,
            PartitionedTreeTNError::NonFiniteAdaptiveValue | PartitionedTreeTNError::TreeTN { .. }
        ),
        "unexpected error for NaN norm: {err:?}"
    );
}

fn make_chain_subdomain_f32(
    sites: &[DynIndex],
    bond_dim: usize,
    seed: u64,
    scale: f32,
    leaf_perturb: Option<(u64, f32)>,
) -> SubDomainTreeTN<usize> {
    let n = sites.len();
    let bonds: Vec<DynIndex> = (0..n - 1).map(|_| DynIndex::new_dyn(bond_dim)).collect();
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut next_val = || -> f32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 33) as f32) / ((1u64 << 31) as f32);
        (u - 0.5) * 0.25
    };
    let mut tensors = Vec::with_capacity(n);
    for i in 0..n {
        let mut inds = Vec::new();
        let mut len = sites[i].dim;
        if i > 0 {
            inds.push(bonds[i - 1].clone());
            len *= bonds[i - 1].dim;
        }
        inds.push(sites[i].clone());
        if i + 1 < n {
            inds.push(bonds[i].clone());
            len *= bonds[i].dim;
        }
        let mut data: Vec<f32> = (0..len).map(|_| next_val()).collect();
        if i == 0 {
            for v in &mut data {
                *v *= scale;
            }
        }
        if i + 1 == n
            && let Some((p_seed, p_scale)) = leaf_perturb
        {
            let mut p_state = p_seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            for v in &mut data {
                p_state = p_state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((p_state >> 33) as f32) / ((1u64 << 31) as f32);
                *v += p_scale * (u - 0.5);
            }
        }
        tensors.push(IdxTensor::from_dense(inds, data).expect("f32 chain tensor"));
    }
    let tree = TreeTN::from_tensors(tensors, (0..n).collect()).expect("f32 chain tree");
    SubDomainTreeTN::from_treetn(tree).expect("f32 chain subdomain")
}

#[test]
fn volume_region_drop_stage1_and_stage2_counters_and_f32_multisite_cancellation() {
    use crate::subdomain_tree_tn::EXACT_SUMS_BUILT;

    let drop_region_with_counts = |outcomes: Vec<ButterflyOutcome<usize>>, budget_squared: f64| {
        let mut lanes = TenferroLanes::new(vec![CpuEngine::serial()]).expect("single lane");
        let options = UniformMergeRefineOptions::<usize>::default();
        run_jobs_on_lanes(&mut lanes, vec![outcomes], |mut os, session| {
            EXACT_SUMS_BUILT.with(|c| c.set(0));
            STAGE2_GRAM_INNERS.with(|c| c.set(0));
            drop_negligible_region_on_session(&mut os, budget_squared, &options, session)?;
            let exact_sums = EXACT_SUMS_BUILT.with(|c| c.get());
            let gram_inners = STAGE2_GRAM_INNERS.with(|c| c.get());
            Ok((os, exact_sums, gram_inners))
        })
        .expect("region drop with counts")
        .pop()
        .expect("one")
    };

    let site = DynIndex::new_dyn(2);
    let region = OutputKey {
        spectator: 0,
        prefix: vec![(1, 0)],
    };

    // Non-collinear Stage-1 drop: [0.25, 0] + [0, 0.25] has sum_norm = 0.5 (distinct
    // from exact norm sqrt(0.125) ~= 0.35355), zero exact sums, zero Gram inners.
    let (s1_drop, exact_sums, gram_inners) = drop_region_with_counts(
        vec![
            butterfly_outcome(&region, 0, &site, [0.25, 0.0]),
            butterfly_outcome(&region, 1, &site, [0.0, 0.25]),
        ],
        1.0,
    );
    assert!(s1_drop.iter().all(|o| o.value.is_none()));
    assert!((s1_drop[0].dropped_region_norm.expect("dropped") - 0.5).abs() < 1.0e-12);
    assert_eq!(exact_sums, 0);
    assert_eq!(gram_inners, 0);

    // Stage-1 reverse-triangle keep: zero exact sums, zero Gram inners.
    let (s1_keep, exact_sums, gram_inners) = drop_region_with_counts(
        vec![
            butterfly_outcome(&region, 0, &site, [3.0, 0.0]),
            butterfly_outcome(&region, 1, &site, [-0.5, 0.0]),
            butterfly_outcome(&region, 2, &site, [0.0, 0.5]),
        ],
        1.0,
    );
    assert!(s1_keep.iter().all(|o| o.value.is_some()));
    assert_eq!(exact_sums, 0);
    assert_eq!(gram_inners, 0);

    // Stage-2 Gram drop: 1 pairwise inner product, 0 exact sums.
    let (s2_drop, exact_sums, gram_inners) = drop_region_with_counts(
        vec![
            butterfly_outcome(&region, 0, &site, [0.8, 0.1]),
            butterfly_outcome(&region, 1, &site, [-0.8, 0.1]),
        ],
        1.0,
    );
    assert!(s2_drop.iter().all(|o| o.value.is_none()));
    assert_eq!(exact_sums, 0);
    assert_eq!(gram_inners, 1);

    // Fallback drop: 1 pairwise inner product + 1 exact sum.
    let (fb_drop, exact_sums, gram_inners) = drop_region_with_counts(
        vec![
            butterfly_outcome(&region, 0, &site, [1.0, 0.0]),
            butterfly_outcome(&region, 1, &site, [-1.0, 1.0e-7]),
        ],
        1.01e-14,
    );
    assert!(fb_drop.iter().all(|o| o.value.is_none()));
    assert_eq!(exact_sums, 1);
    assert_eq!(gram_inners, 1);

    // Crossover guard: k = 65 > MAX_PAIRWISE_GRAM_TERMS = 64 routes directly to
    // exact-sum fallback with zero Stage-2 Gram inner products.
    let many_outcomes: Vec<ButterflyOutcome<usize>> = (0..65)
        .map(|p| {
            let sign = if p % 2 == 0 { 1.0 } else { -1.0 };
            butterfly_outcome(&region, p, &site, [sign * 0.5, 0.0])
        })
        .collect();
    let (many_drop, exact_sums, gram_inners) = drop_region_with_counts(many_outcomes, 1.0);
    assert!(many_drop.iter().all(|o| o.value.is_none()));
    assert_eq!(exact_sums, 1);
    assert_eq!(gram_inners, 0);

    // Multi-site f32 cancellation regression (2-term 6-site D=8 chain where t2
    // negates core 0 and perturbs leaf core 5 by 1e-3 so Stage 1 QR produces
    // distinct isometric gauges and Stage 2 must route to exact-sum fallback).
    let f32_sites: Vec<DynIndex> = (0..6).map(|_| DynIndex::new_dyn(2)).collect();
    let t1 = make_chain_subdomain_f32(&f32_sites, 8, 17, 1.0, None);
    let t2 = make_chain_subdomain_f32(&f32_sites, 8, 17, -1.0, Some((99, 1.0e-3)));
    let make_f32_chain_outcomes = || {
        [t1.clone(), t2.clone()]
            .into_iter()
            .enumerate()
            .map(|(p, sub)| ButterflyOutcome {
                child_key: region.clone(),
                parent_input: vec![(0, p)],
                value: Some(sub),
                projections: 1,
                additions: 0,
                max_transient_bond_dim: 8,
                compression_attempts: 1,
                compressions: 0,
                residual: 0.0,
                norm_squared: None,
                dropped_region_norm: None,
            })
            .collect::<Vec<_>>()
    };
    let mut s_lanes = TenferroLanes::new(vec![CpuEngine::serial()]).expect("1 lane");
    let options = UniformMergeRefineOptions::<usize>::default();
    let exact_norm_sq = run_jobs_on_lanes(
        &mut s_lanes,
        vec![vec![t1.clone(), t2.clone()]],
        |subs, session| {
            let refs: Vec<&SubDomainTreeTN<usize>> = subs.iter().collect();
            exact_sum_norm_squared_on_session(&refs, &options, session)
        },
    )
    .expect("exact f32 norm")
    .pop()
    .expect("one");
    assert!(exact_norm_sq > 0.0);

    let (kept_f32, exact_sums_keep, _) =
        drop_region_with_counts(make_f32_chain_outcomes(), 0.8 * exact_norm_sq);
    assert!(kept_f32.iter().all(|o| o.value.is_some()));
    assert_eq!(exact_sums_keep, 1);

    let (dropped_f32, exact_sums_drop, _) =
        drop_region_with_counts(make_f32_chain_outcomes(), 1.25 * exact_norm_sq);
    assert!(dropped_f32.iter().all(|o| o.value.is_none()));
    assert_eq!(exact_sums_drop, 1);
}

#[test]
fn volume_budget_variable_depth_tiling_shares_sum_to_one() {
    // 6-bit axis tiled by a disjoint dyadic graded partition of depths 2..=5:
    //   depth 2: 01, 10               (2 * 2^-2 = 0.5)
    //   depth 3: 001, 110             (2 * 2^-3 = 0.25)
    //   depth 4: 0001, 1110           (2 * 2^-4 = 0.125)
    //   depth 5: 00000, 00001, 11110, 11111 (4 * 2^-5 = 0.125)
    // Total volume = 1.0.
    let sites: Vec<DynIndex> = (0..6).map(|_| DynIndex::new_dyn(2)).collect();
    let geometry = ScheduleGeometry::new(&sites, None).expect("geometry");
    let targets = vec![
        OutputRegion::new(2, 0b01),
        OutputRegion::new(2, 0b10),
        OutputRegion::new(3, 0b001),
        OutputRegion::new(3, 0b110),
        OutputRegion::new(4, 0b0001),
        OutputRegion::new(4, 0b1110),
        OutputRegion::new(5, 0b00000),
        OutputRegion::new(5, 0b00001),
        OutputRegion::new(5, 0b11110),
        OutputRegion::new(5, 0b11111),
    ];
    let wanted: Vec<InputKey> = targets
        .iter()
        .map(|r| geometry.output_prefix(r).expect("prefix"))
        .collect();
    let filter = OutputFilter::Uniform(wanted);

    // One Stage 0 image with no free spectators (spectator volume = 1.0).
    let image = product_chain(&sites);
    let mut stage0_level: BTreeMap<OutputKey, BTreeMap<InputKey, SubDomainTreeTN<usize>>> =
        BTreeMap::new();
    stage0_level
        .entry(geometry.root_output(0))
        .or_default()
        .insert(vec![(0, 0)], image);

    let total_budget_sq = 1.0e-8_f64;
    let groups = VolumeBudgetGroups::whole_output(1, total_budget_sq);
    let plan = plan_merge_volume_budgets(
        &geometry,
        LevelSchedule::new(5, false, 5, 5),
        None,
        true,
        &filter,
        &stage0_level,
        &groups,
    )
    .expect("volume plan");

    // At the final level (slot 4), all 10 graded regions are present and their
    // volume-weighted budgets must equal `total_budget_sq * 2^(-depth)` and sum to `total_budget_sq`.
    let final_slot = 4;
    assert_eq!(plan.planned_regions[final_slot].len(), 10);
    let mut sum = 0.0_f64;
    for region in &plan.planned_regions[final_slot] {
        let depth = region.prefix[0].0;
        let expected = total_budget_sq * 2.0_f64.powi(-(depth as i32));
        let actual = plan
            .region_budget_squared(final_slot, region)
            .expect("region budget");
        assert!(
            (actual - expected).abs() <= 1.0e-15 * expected,
            "depth {depth}: actual={actual} expected={expected}"
        );
        sum += actual;
    }
    assert!(
        (sum - total_budget_sq).abs() <= 1.0e-15 * total_budget_sq,
        "sum={sum} expected={total_budget_sq}"
    );
}

#[test]
fn stop_at_output_regions_validation_errors() {
    // 1. Requires output_regions or output_regions_by_spectator.
    let mut opts = UniformMergeRefineOptions::<usize> {
        stop_at_output_regions: true,
        ..Default::default()
    };
    assert!(opts.validate_for_axes(&[6]).is_err());

    // 2. Forbids output_split_depth.
    opts.merge_refine.output_regions = Some(vec![OutputRegion::new(2, 0b01)]);
    opts.merge_refine.output_split_depth = Some(3);
    assert!(opts.validate_for_axes(&[6]).is_err());

    // 3. Rejects overlapping target OutputRegions.
    opts.merge_refine.output_split_depth = None;
    opts.merge_refine.output_regions = Some(vec![
        OutputRegion::new(2, 0b01),
        OutputRegion::new(3, 0b010),
    ]);
    assert!(opts.validate_for_axes(&[6]).is_err());

    // 4. Rejects duplicate target OutputRegions.
    opts.merge_refine.output_regions =
        Some(vec![OutputRegion::new(2, 0b01), OutputRegion::new(2, 0b01)]);
    assert!(opts.validate_for_axes(&[6]).is_err());

    // 5. Rejects output_depth smaller than max target region depth.
    opts.merge_refine.output_regions = Some(vec![
        OutputRegion::new(2, 0b01),
        OutputRegion::new(5, 0b00000),
    ]);
    opts.merge_refine.output_depth = Some(4);
    assert!(opts.validate_for_axes(&[6]).is_err());

    // 6. Accepts valid disjoint variable-depth target regions when output_depth >= max depth.
    opts.merge_refine.output_depth = Some(5);
    assert!(opts.validate_for_axes(&[6]).is_ok());

    // 7. Handles depth differences >= usize::BITS without shift-overflow panic or false negative.
    let mut wide_opts = UniformMergeRefineOptions::<usize> {
        stop_at_output_regions: true,
        ..Default::default()
    };
    wide_opts.merge_refine.output_regions =
        Some(vec![OutputRegion::new(0, 0), OutputRegion::new(64, 1)]);
    assert!(wide_opts.validate_for_axes(&[64]).is_err());

    // 8. Validates output_regions_by_spectator entries (overlap and output_depth) in validate_for_axes.
    let spec = DynIndex::new_dyn(2);
    let mut by_spec_overlap = std::collections::HashMap::new();
    by_spec_overlap.insert(
        Projector::from_pairs([(spec.clone(), 0)]).expect("proj"),
        vec![OutputRegion::new(2, 0b01), OutputRegion::new(3, 0b010)],
    );
    let by_spec_opts = UniformMergeRefineOptions::<usize> {
        stop_at_output_regions: true,
        output_regions_by_spectator: Some(by_spec_overlap),
        ..Default::default()
    };
    assert!(by_spec_opts.validate_for_axes(&[6]).is_err());

    let mut by_spec_deep = std::collections::HashMap::new();
    by_spec_deep.insert(
        Projector::from_pairs([(spec, 0)]).expect("proj"),
        vec![OutputRegion::new(2, 0b01), OutputRegion::new(5, 0b00000)],
    );
    let mut by_spec_depth_opts = UniformMergeRefineOptions::<usize> {
        stop_at_output_regions: true,
        output_regions_by_spectator: Some(by_spec_deep),
        ..Default::default()
    };
    by_spec_depth_opts.merge_refine.output_depth = Some(4);
    assert!(by_spec_depth_opts.validate_for_axes(&[6]).is_err());
    by_spec_depth_opts.merge_refine.output_depth = Some(5);
    assert!(by_spec_depth_opts.validate_for_axes(&[6]).is_ok());
}

#[test]
fn branch_child_keys_handles_deferred_anisotropic_guillotine_and_rejects_3d_pinwheel_cycle() {
    use crate::reconstruction::CoordinateGroup;

    // 1. Anisotropic multi-step guillotine tiling on both [2, 2] and unequal [2, 1] axes:
    //    [(2,0),(1,0)], [(2,0),(1,1)], [(2,1),(0,0)], [(1,1),(0,0)].
    //    At level 1, [(1,0),(0,0)] cannot cleanly cut Axis 1 yet because [(2,1),(0,0)]
    //    leaves Axis 1 unsplit; it must defer until level 2 cuts Axis 0 first.
    let targets = [
        OutputRegion::per_axis([(2, 0), (1, 0)]),
        OutputRegion::per_axis([(2, 0), (1, 1)]),
        OutputRegion::per_axis([(2, 1), (0, 0)]),
        OutputRegion::per_axis([(1, 1), (0, 0)]),
    ];
    for (n0, n1) in [(2usize, 2usize), (2usize, 1usize)] {
        let ax0: Vec<DynIndex> = (0..n0).map(|_| DynIndex::new_dyn(2)).collect();
        let ax1: Vec<DynIndex> = (0..n1).map(|_| DynIndex::new_dyn(2)).collect();
        let mut selection = ax0.clone();
        selection.extend(ax1.iter().cloned());
        let groups = vec![CoordinateGroup::new(ax0), CoordinateGroup::new(ax1)];
        let geometry = ScheduleGeometry::new(&selection, Some(&groups)).expect("geometry");
        let wanted: Vec<InputKey> = targets
            .iter()
            .map(|r| geometry.output_prefix(r).expect("prefix"))
            .collect();

        let (lvl1, _, _) = branch_child_keys(
            &geometry,
            &geometry.root_output(0),
            1,
            None,
            Some(&wanted),
            true,
        )
        .expect("level 1 deferred guillotine");
        assert_eq!(lvl1.len(), 2);

        let mut lvl2 = Vec::new();
        for key in &lvl1 {
            let (children, _, _) =
                branch_child_keys(&geometry, key, 2, None, Some(&wanted), true).expect("level 2");
            lvl2.extend(children);
        }
        let actual: BTreeSet<InputKey> = lvl2.into_iter().map(|k| k.prefix).collect();
        let expected: BTreeSet<InputKey> = wanted.into_iter().collect();
        assert_eq!(
            actual, expected,
            "axes=[{n0}, {n1}] must reach all 4 exact target regions"
        );
    }

    // 2. 3D non-guillotine pinwheel cycle: no axis at any depth can cleanly bisect all 3 targets.
    let ax0 = vec![DynIndex::new_dyn(2)];
    let ax1 = vec![DynIndex::new_dyn(2)];
    let ax2 = vec![DynIndex::new_dyn(2)];
    let mut sel3 = ax0.clone();
    sel3.extend(ax1.iter().cloned());
    sel3.extend(ax2.iter().cloned());
    let groups3 = vec![
        CoordinateGroup::new(ax0),
        CoordinateGroup::new(ax1),
        CoordinateGroup::new(ax2),
    ];
    let geom3 = ScheduleGeometry::new(&sel3, Some(&groups3)).expect("geom3");
    let pinwheel = [
        OutputRegion::per_axis([(0, 0), (1, 0), (1, 1)]),
        OutputRegion::per_axis([(1, 1), (0, 0), (1, 0)]),
        OutputRegion::per_axis([(1, 0), (1, 1), (0, 0)]),
    ];
    let wanted3: Vec<InputKey> = pinwheel
        .iter()
        .map(|r| geom3.output_prefix(r).expect("prefix3"))
        .collect();
    let err = branch_child_keys(&geom3, &geom3.root_output(0), 1, None, Some(&wanted3), true);
    assert!(
        matches!(err, Err(PartitionedTreeTNError::InvalidOptions { .. })),
        "3D non-guillotine pinwheel must return InvalidOptions, got {err:?}"
    );
}

#[test]
fn level1_frozen_singleton_is_still_compressed_under_volume_budget() {
    let sites: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let geometry = ScheduleGeometry::new(&sites, None).expect("geometry");
    let root = geometry.root_output(0);
    let mut level: BTreeMap<OutputKey, BTreeMap<InputKey, SubDomainTreeTN<usize>>> =
        BTreeMap::new();
    level
        .entry(root)
        .or_default()
        .insert(vec![(0, 0)], product_chain(&sites));

    let wanted = vec![vec![(0usize, 0usize)]];
    let filter = OutputFilter::Uniform(wanted);
    let mut counters = MergeCounters::default();
    let jobs = build_level_jobs(
        level,
        &geometry,
        1,
        LevelSchedule::new(1, true, 0, 0),
        None,
        true,
        &filter,
        &mut counters,
    )
    .expect("level 1 jobs");
    assert_eq!(jobs.len(), 1);
    assert!(
        !jobs[0].is_output_frozen,
        "level 1 Stage 0 singletons must not bypass MergeBudget::Volume compression"
    );

    let options = UniformMergeRefineOptions::<usize> {
        merge_budget: MergeBudget::Volume {
            cutoff: 1.0e-12,
            reference_norm_squared: Some(1.0),
        },
        stop_at_output_regions: true,
        ..Default::default()
    };
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let outcome = execute_butterfly_job_on_session(
        jobs.into_iter().next().expect("job"),
        &0,
        &options,
        MergeBudgetMode::Volume {
            budget_squared: 1.0e-12,
        },
        true,
        &mut session,
    )
    .expect("execute");
    assert_eq!(outcome.compression_attempts, 1);
}

#[test]
fn level_skip_predicate_truth_table() {
    // Every level above the final one passes multi-term regions through
    // unjudged, and the volume-norm probe gate reads the same predicate, so a
    // level can never be probed for a norm but left unjudged.
    assert!(skips_multiterm_intermediate(true, 0, 3));
    assert!(skips_multiterm_intermediate(true, 1, 3));
    assert!(
        !skips_multiterm_intermediate(true, 2, 3),
        "the final level is judged"
    );
    assert!(
        !skips_multiterm_intermediate(true, 0, 1),
        "a single-level run judges its only level"
    );
    assert!(
        !skips_multiterm_intermediate(false, 0, 3),
        "without stop_at_output_regions every level is judged"
    );
}

#[test]
fn level_skip_flag_passes_multiterm_regions_through_the_volume_judge() {
    // The judge honours the level's `skip_multiterm_intermediate` flag: the same
    // two-term negligible region is dropped when the flag is clear and handed on
    // intact when it is set.
    let site = DynIndex::new_dyn(2);
    let region = OutputKey {
        spectator: 0,
        prefix: vec![(1, 0)],
    };
    let outcomes = || {
        vec![
            butterfly_outcome(&region, 0, &site, [0.0, 1.0e-8]),
            butterfly_outcome(&region, 1, &site, [0.0, 1.0e-8]),
        ]
    };
    let volume = MergeVolumePlan {
        level_budgets_squared: vec![1.0e-12],
        region_budgets_squared: vec![[(region.clone(), 1.0e-12)].into_iter().collect()],
        planned_regions: vec![[region.clone()].into_iter().collect()],
        planned_parent_inputs: FxHashMap::default(),
    };
    let options = UniformMergeRefineOptions::<usize>::default();
    let mut lanes =
        TenferroLanes::new((0..2).map(|_| CpuEngine::serial()).collect()).expect("two lanes");

    let judged =
        drop_negligible_regions_on_lanes(&mut lanes, outcomes(), &volume, 0, false, &options)
            .expect("judged level");
    assert_eq!(
        judged.iter().filter(|o| o.value.is_some()).count(),
        0,
        "the judged two-term region drops as negligible"
    );

    let skipped =
        drop_negligible_regions_on_lanes(&mut lanes, outcomes(), &volume, 0, true, &options)
            .expect("skipped level");
    assert_eq!(
        skipped.iter().filter(|o| o.value.is_some()).count(),
        2,
        "a skipped level passes every term of a multi-term region through untouched"
    );
}

#[test]
fn level_schedule_asymmetric_depths_and_edge_cases() {
    // Deep-to-shallow: 8 > 3 => 5 pre-merge levels at output_cap = 0, then 1..=3.
    let d2s = LevelSchedule::new(8, true, 8, 3);
    assert_eq!(d2s.total_levels, 8);
    assert_eq!(d2s.pre_merge_levels, 5);
    assert_eq!(
        (1..=d2s.total_levels)
            .map(|l| d2s.output_cap(l))
            .collect::<Vec<_>>(),
        vec![0, 0, 0, 0, 0, 1, 2, 3]
    );

    // Shallow-to-deep: 3 < 8 => 3 levels with proportional multi-bit output cap.
    let s2d = LevelSchedule::new(8, true, 3, 8);
    assert_eq!(s2d.total_levels, 3);
    assert_eq!(s2d.pre_merge_levels, 0);
    assert_eq!(
        (1..=s2d.total_levels)
            .map(|l| s2d.output_cap(l))
            .collect::<Vec<_>>(),
        vec![3, 6, 8]
    );

    // Shallow-to-deep: 5 < 21 => 5 levels: 5, 9, 13, 17, 21.
    let s2d_21 = LevelSchedule::new(21, true, 5, 21);
    assert_eq!(s2d_21.total_levels, 5);
    assert_eq!(
        (1..=s2d_21.total_levels)
            .map(|l| s2d_21.output_cap(l))
            .collect::<Vec<_>>(),
        vec![5, 9, 13, 17, 21]
    );

    // Degenerate no-merge case: input_depth = 0 < output_depth = 4 => 1 level at cap 4.
    let zero_in = LevelSchedule::new(4, true, 0, 4);
    assert_eq!(zero_in.total_levels, 1);
    assert_eq!(zero_in.output_cap(1), 4);

    // Uniform / equal depth / output_depth == 0 stay on the 1-bit-per-level schedule.
    let eq = LevelSchedule::new(5, true, 5, 5);
    assert_eq!(eq.total_levels, 5);
    assert_eq!(
        (1..=5).map(|l| eq.output_cap(l)).collect::<Vec<_>>(),
        vec![1, 2, 3, 4, 5]
    );

    // Equal depth < output_depth (e.g. 5 -> 5 with output_depth = 21) caps total_levels to 5.
    let eq_capped = LevelSchedule::new(21, true, 5, 5);
    assert_eq!(eq_capped.total_levels, 5);
    assert_eq!(
        (1..=5).map(|l| eq_capped.output_cap(l)).collect::<Vec<_>>(),
        vec![1, 2, 3, 4, 5]
    );

    let no_stop = LevelSchedule::new(8, false, 3, 8);
    assert_eq!(no_stop.total_levels, 8);
    assert_eq!(
        (1..=8).map(|l| no_stop.output_cap(l)).collect::<Vec<_>>(),
        vec![1, 2, 3, 4, 5, 6, 7, 8]
    );

    let zero_depth = LevelSchedule::new(0, true, 4, 0);
    assert_eq!(zero_depth.total_levels, 0);
}

#[test]
fn pre_merge_level1_passes_through_without_reprojection() {
    let sites: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let geometry = ScheduleGeometry::new(&sites, None).expect("geometry");
    let root = geometry.root_output(0);
    let mut level: BTreeMap<OutputKey, BTreeMap<InputKey, SubDomainTreeTN<usize>>> =
        BTreeMap::new();
    level
        .entry(root)
        .or_default()
        .insert(vec![(0, 0)], product_chain(&sites));

    let wanted = vec![vec![(1usize, 0usize)], vec![(1usize, 1usize)]];
    let filter = OutputFilter::Uniform(wanted);
    let mut counters = MergeCounters::default();
    let pre_merge_sched = LevelSchedule::new(3, true, 3, 1);
    assert_eq!(pre_merge_sched.pre_merge_levels, 2);
    assert_eq!(pre_merge_sched.first_refine_level(), 3);
    let jobs = build_level_jobs(
        level.clone(),
        &geometry,
        1,
        pre_merge_sched,
        None,
        true,
        &filter,
        &mut counters,
    )
    .expect("pre-merge level 1 jobs");
    assert_eq!(jobs.len(), 1);
    assert!(
        jobs[0].is_output_frozen,
        "pre-merge level 1 (before first_refine_level) must mark root pass-through as frozen"
    );

    // Unsplit root target [OutputRegion::new(0, 0)] with pre_merge_levels >= 1 must
    // still unfreeze at first_refine_level so MergeBudget::Volume compresses it once.
    let unsplit_sched = LevelSchedule::new(3, true, 3, 0);
    assert_eq!(unsplit_sched.pre_merge_levels, 3);
    assert_eq!(unsplit_sched.first_refine_level(), 3);
    let unsplit_filter = OutputFilter::Uniform(vec![vec![(0usize, 0usize)]]);
    let jobs_pre = build_level_jobs(
        level.clone(),
        &geometry,
        1,
        unsplit_sched,
        None,
        true,
        &unsplit_filter,
        &mut counters,
    )
    .expect("unsplit pre-merge level 1");
    assert!(jobs_pre[0].is_output_frozen);
    let jobs_final = build_level_jobs(
        level,
        &geometry,
        3,
        unsplit_sched,
        None,
        true,
        &unsplit_filter,
        &mut counters,
    )
    .expect("unsplit final level");
    assert!(
        !jobs_final[0].is_output_frozen,
        "unsplit root target must unfreeze at first_refine_level for Volume compression"
    );
}

#[test]
fn branch_child_keys_counts_exact_pruned_children_on_multibit_splits() {
    let sites: Vec<DynIndex> = (0..6).map(|_| DynIndex::new_dyn(2)).collect();
    let geometry = ScheduleGeometry::new(&sites, None).expect("geometry");
    let root = geometry.root_output(0);
    // Full-coverage graded tiling of depth 6: 0 pruned children on a multi-bit split (output_cap = 6).
    let mut full_graded = Vec::new();
    for d in 2..=6 {
        full_graded.push(vec![(d, 1usize)]);
        full_graded.push(vec![(d, ((1usize << d) - 1) ^ 1usize)]);
    }
    full_graded.push(vec![(6, 0usize)]);
    full_graded.push(vec![(6, (1usize << 6) - 1)]);
    let (children, did_refine, pruned) =
        branch_child_keys(&geometry, &root, 6, None, Some(&full_graded), true)
            .expect("full graded");
    assert!(did_refine);
    assert_eq!(children.len(), full_graded.len());
    assert_eq!(
        pruned, 0,
        "full-coverage multi-bit split must report 0 pruned children"
    );

    // Exclude one leaf: exactly 1 pruned child.
    let partial: Vec<InputKey> = full_graded[1..].to_vec();
    let (p_children, p_refined, p_pruned) =
        branch_child_keys(&geometry, &root, 6, None, Some(&partial), true).expect("partial graded");
    assert!(p_refined);
    assert_eq!(p_children.len(), partial.len());
    assert_eq!(
        p_pruned, 1,
        "excluding one target region must report exactly 1 pruned child"
    );
}

#[test]
fn asymmetric_depth_graded_scaling_levels_and_work_items() {
    // Build a 1D graded dyadic tiling of depth `d_max` around both endpoints:
    // depth-1..d_max shells on the 0-branch and 1-branch (2 * d_max target regions).
    fn graded_1d_regions(d_max: usize) -> Vec<InputKey> {
        let mut regions = Vec::with_capacity(2 * d_max);
        // 0-side shells: 00..01 at depth 2..=d_max, plus 00..00 at depth d_max.
        for d in 2..=d_max {
            regions.push(vec![(d, 1usize)]);
        }
        regions.push(vec![(d_max, 0usize)]);
        // 1-side shells: 11..10 at depth 2..=d_max, plus 11..11 at depth d_max.
        for d in 2..=d_max {
            let mask = (1usize << d) - 1;
            regions.push(vec![(d, mask ^ 1usize)]);
        }
        regions.push(vec![(d_max, (1usize << d_max) - 1)]);
        regions
    }

    for d_max in [16usize, 21usize] {
        let d_u = 5usize;
        let sites: Vec<DynIndex> = (0..d_max).map(|_| DynIndex::new_dyn(2)).collect();
        let geometry = ScheduleGeometry::new(&sites, None).expect("geometry");

        // 1. Shallow-to-deep: uniform input depth 5 -> graded output depth d_max.
        let uniform_inputs: Vec<InputKey> = (0..(1usize << d_u)).map(|p| vec![(d_u, p)]).collect();
        let graded_targets = graded_1d_regions(d_max);
        let filter_s2d = OutputFilter::Uniform(graded_targets);
        let sched_s2d = LevelSchedule::new(d_max, true, d_u, d_max);
        assert_eq!(sched_s2d.total_levels, d_u);
        let work_s2d = estimate_spectator_level_work(
            &geometry,
            sched_s2d,
            None,
            true,
            &filter_s2d,
            0,
            uniform_inputs.iter(),
        );
        assert_eq!(
            work_s2d.len(),
            d_u,
            "d_max={d_max}: zero post-merge slicing levels"
        );
        // At level l (1..=d_u), remaining input keys = 2^(d_u - l), and output patches <= 2 * d_max.
        for (slot, &items) in work_s2d.iter().enumerate() {
            let rem_inputs = 1usize << (d_u - (slot + 1));
            let patches = items / rem_inputs;
            assert!(
                patches <= 2 * d_max,
                "d_max={d_max} level {}: patches={patches} must stay O(d_max) <= {}",
                slot + 1,
                2 * d_max
            );
        }

        // 2. Deep-to-shallow: graded input depth d_max -> uniform output depth 5.
        let graded_inputs = graded_1d_regions(d_max);
        let uniform_targets: Vec<InputKey> = (0..(1usize << d_u)).map(|p| vec![(d_u, p)]).collect();
        let filter_d2s = OutputFilter::Uniform(uniform_targets);
        let sched_d2s = LevelSchedule::new(d_max, true, d_max, d_u);
        assert_eq!(sched_d2s.total_levels, d_max);
        assert_eq!(sched_d2s.pre_merge_levels, d_max - d_u);
        let work_d2s = estimate_spectator_level_work(
            &geometry,
            sched_d2s,
            None,
            true,
            &filter_d2s,
            0,
            graded_inputs.iter(),
        );
        assert_eq!(work_d2s.len(), d_max);
        // During pre-merge levels 0..(d_max - d_u), output stays at 1 root region per spectator,
        // so work items <= graded_inputs.len() (never multiplied by 2^d_u = 32).
        for (slot, &items) in work_d2s.iter().take(d_max - d_u).enumerate() {
            assert!(
                items <= graded_inputs.len(),
                "d_max={d_max} pre-merge level {}: work={items} must stay at 1 output region (<= {})",
                slot + 1,
                graded_inputs.len()
            );
        }
    }
}

#[test]
fn volume_judge_fan_outs_are_bit_identical_under_every_max_parallel_merges() {
    // Each case is one region's terms, its budget, and whether the judge drops
    // it; every case appears three times so each fan-out has more jobs than a
    // small cap. Together they dispatch all three judge fan-outs: Stage 1 term
    // norms (no term carries an inline norm), Stage 2 pairwise inner products,
    // and the exact-sum fallback (after Stage 2, and directly for k > 64).
    let site = DynIndex::new_dyn(2);
    let cases: Vec<(Vec<[f64; 2]>, f64, bool)> = vec![
        // Stage 2 Gram drop.
        (vec![[0.8, 0.1], [-0.8, 0.1]], 1.0, true),
        // Stage 2, then the exact-sum fallback, then a drop.
        (vec![[1.0, 0.0], [-1.0, 1.0e-7]], 1.01e-14, true),
        // k = 65 > MAX_PAIRWISE_GRAM_TERMS goes straight to the fallback.
        (
            (0..65)
                .map(|p| if p % 2 == 0 { [0.5, 0.0] } else { [-0.5, 0.0] })
                .collect(),
            1.0,
            true,
        ),
        // Stage 1 reverse-triangle keep.
        (vec![[3.0, 0.0], [-0.5, 0.0], [0.0, 0.5]], 1.0, false),
    ];
    let mut regions = Vec::new();
    for copy in 0..3 {
        for (case, (terms, budget_squared, dropped)) in cases.iter().enumerate() {
            let key = OutputKey {
                spectator: copy * cases.len() + case,
                prefix: vec![(1, 0)],
            };
            regions.push((key, terms.clone(), *budget_squared, *dropped));
        }
    }
    let term_count: usize = regions.iter().map(|(_, terms, _, _)| terms.len()).sum();
    let budgets: BTreeMap<OutputKey, f64> = regions
        .iter()
        .map(|(key, _, budget_squared, _)| (key.clone(), *budget_squared))
        .collect();
    let volume = MergeVolumePlan {
        level_budgets_squared: vec![budgets.values().sum()],
        region_budgets_squared: vec![budgets],
        planned_regions: vec![regions.iter().map(|(key, ..)| key.clone()).collect()],
        planned_parent_inputs: FxHashMap::default(),
    };
    let outcomes = || -> Vec<ButterflyOutcome<usize>> {
        regions
            .iter()
            .flat_map(|(key, terms, _, _)| {
                terms
                    .iter()
                    .enumerate()
                    .map(|(parent, &values)| butterfly_outcome(key, parent, &site, values))
            })
            .collect()
    };
    type Judged = Vec<(OutputKey, Option<Vec<u64>>, Option<u64>)>;
    let judge = |cap: Option<NonZeroUsize>| -> (Judged, usize) {
        let options = UniformMergeRefineOptions::<usize> {
            max_parallel_merges: cap,
            ..Default::default()
        };
        let mut lanes = TenferroLanes::new((0..4).map(|_| CpuEngine::serial()).collect())
            .expect("four serial lanes");
        STAGE1_TERM_JOBS.with(|count| count.set(0));
        let judged =
            drop_negligible_regions_on_lanes(&mut lanes, outcomes(), &volume, 0, false, &options)
                .expect("judged level");
        let term_jobs = STAGE1_TERM_JOBS.with(|count| count.get());
        let judged = judged
            .into_iter()
            .map(|outcome| {
                let bits = outcome.value.as_ref().map(|value| {
                    let node = value.data().node_index(&0).expect("node 0");
                    value
                        .data()
                        .tensor(node)
                        .expect("tensor")
                        .to_vec::<f64>()
                        .expect("f64 values")
                        .into_iter()
                        .map(f64::to_bits)
                        .collect()
                });
                (
                    outcome.child_key,
                    bits,
                    outcome.dropped_region_norm.map(f64::to_bits),
                )
            })
            .collect();
        (judged, term_jobs)
    };

    let (reference, term_jobs) = judge(None);
    assert_eq!(term_jobs, term_count, "every term goes through Stage 1");
    for (key, _, _, dropped) in &regions {
        let live = reference
            .iter()
            .filter(|(child, bits, _)| child == key && bits.is_some())
            .count();
        assert_eq!(live == 0, *dropped, "region {key:?}");
    }
    for cap in [1usize, 2, 4, 9] {
        assert_eq!(
            judge(NonZeroUsize::new(cap)),
            (reference.clone(), term_jobs),
            "max_parallel_merges = {cap}"
        );
    }
}

/// A bond-dimension-two chain over binary `sites` with deterministic,
/// non-separable values, so merges and truncations have real work to do.
fn sine_chain(sites: &[DynIndex]) -> SubDomainTreeTN<usize> {
    let bonds: Vec<DynIndex> = (1..sites.len()).map(|_| DynIndex::new_dyn(2)).collect();
    let tensors: Vec<IdxTensor> = sites
        .iter()
        .enumerate()
        .map(|(position, site)| {
            let mut indices = Vec::with_capacity(3);
            if position > 0 {
                indices.push(bonds[position - 1].clone());
            }
            indices.push(site.clone());
            if position + 1 < sites.len() {
                indices.push(bonds[position].clone());
            }
            let values = (0..1usize << indices.len())
                .map(|k| (1.3 * (k + 7 * position) as f64 + 0.4).sin() + 0.3)
                .collect();
            IdxTensor::from_dense(indices, values).expect("site tensor")
        })
        .collect();
    let tree = TreeTN::from_tensors(tensors, (0..sites.len()).collect()).expect("chain");
    SubDomainTreeTN::from_treetn(tree).expect("free subdomain")
}

/// The identity on `n_sites` binary sites as a bond-one subset operator.
fn identity_operator(n_sites: usize) -> LinearOperator<IdxTensor, usize> {
    use std::collections::HashMap;
    use tensor4all_treetn::IndexMapping;

    let bonds: Vec<DynIndex> = (1..n_sites).map(|_| DynIndex::new_dyn(1)).collect();
    let mut tensors = Vec::with_capacity(n_sites);
    let mut input_mapping = HashMap::new();
    let mut output_mapping = HashMap::new();
    for position in 0..n_sites {
        let internal_in = DynIndex::new_dyn(2);
        let internal_out = DynIndex::new_dyn(2);
        let mut indices = Vec::with_capacity(4);
        if position > 0 {
            indices.push(bonds[position - 1].clone());
        }
        indices.push(internal_in.clone());
        indices.push(internal_out.clone());
        if position + 1 < n_sites {
            indices.push(bonds[position].clone());
        }
        // Column-major over [left, in, out, right]: the identity on the pair.
        tensors.push(IdxTensor::from_dense(indices, vec![1.0, 0.0, 0.0, 1.0]).expect("tensor"));
        input_mapping.insert(
            position,
            IndexMapping {
                true_index: DynIndex::new_dyn(2),
                internal_index: internal_in,
            },
        );
        output_mapping.insert(
            position,
            IndexMapping {
                true_index: DynIndex::new_dyn(2),
                internal_index: internal_out,
            },
        );
    }
    let mpo = TreeTN::from_tensors(tensors, (0..n_sites).collect()).expect("operator chain");
    LinearOperator::new(mpo, input_mapping, output_mapping).expect("operator")
}

/// The bits of every tensor of every stored region, in canonical order.
fn region_bits(result: &MergeRefineResult<usize>) -> Vec<(String, Vec<Vec<u64>>)> {
    result
        .regions()
        .map(|(projector, terms)| {
            let bits = terms
                .iter()
                .flat_map(|term| {
                    let mut nodes = term.data().node_names();
                    nodes.sort();
                    nodes
                        .into_iter()
                        .map(|node| {
                            let index = term.data().node_index(&node).expect("node");
                            term.data()
                                .tensor(index)
                                .expect("tensor")
                                .to_vec::<f64>()
                                .expect("f64 tensor")
                                .into_iter()
                                .map(f64::to_bits)
                                .collect::<Vec<u64>>()
                        })
                        .collect::<Vec<_>>()
                })
                .collect();
            (format!("{projector:?}"), bits)
        })
        .collect()
}

#[test]
fn spectator_batches_are_sized_for_max_parallel_merges_without_changing_results() {
    const LANES: usize = 4;
    // Sites in chain order: one selected axis `a0 a1 a2` and three spectator
    // bits `c0 c1 c2`. Partitioning on `a0 a1 c0 c1 c2` gives eight spectator
    // cells with two butterfly levels each, enough to fill several batches.
    let sites: Vec<DynIndex> = (0..6).map(|_| DynIndex::new_dyn(2)).collect();
    let partition_sites: Vec<DynIndex> = [0, 1, 3, 4, 5]
        .into_iter()
        .map(|position| sites[position].clone())
        .collect();
    let base = sine_chain(&sites);
    let patches: Vec<SubDomainTreeTN<usize>> = (0..1usize << partition_sites.len())
        .filter_map(|code| {
            let pairs: Vec<_> = partition_sites
                .iter()
                .enumerate()
                .map(|(bit, site)| (site.clone(), (code >> bit) & 1))
                .collect();
            let projector = Projector::from_pairs(pairs).expect("projector");
            base.project(&projector).expect("projection")
        })
        .collect();
    let spectator_count = 8;
    let partition = crate::PartitionedTreeTN::from_subdomains(patches).expect("partition");
    let preimage =
        ReconstructionTarget::from_partition(&partition, &mut CpuEngine::serial()).expect("target");
    let selection = sites[0..3].to_vec();
    let op = identity_operator(3);
    let subset = SubsetOperatorOptions { unitary: true };

    // Run once and return the result with the `(lane budget, spectator count)`
    // of every batch; `lanes = None` runs the serial entry.
    let run = |lanes: Option<usize>, options: &UniformMergeRefineOptions<usize>| {
        SPECTATOR_BATCHES.with(|batches| batches.borrow_mut().clear());
        let result = match lanes {
            None => schedule_merge_refine_uniform(&preimage, &0, &op, &selection, &subset, options),
            Some(count) => schedule_merge_refine_uniform_on_lanes(
                &mut TenferroLanes::new((0..count).map(|_| CpuEngine::serial()).collect())
                    .expect("serial lanes"),
                &preimage,
                &0,
                &op,
                &selection,
                &subset,
                options,
                None,
            ),
        }
        .expect("uniform merge-refine");
        let batches = SPECTATOR_BATCHES.with(|batches| batches.take());
        let spectators: usize = batches.iter().map(|&(_, take)| take).sum();
        assert_eq!(spectators, spectator_count, "every spectator in one batch");
        (result, batches)
    };
    let budgets = |batches: &[(usize, usize)]| -> Vec<usize> {
        batches.iter().map(|&(budget, _)| budget).collect()
    };

    let volume = UniformMergeRefineOptions {
        merge_budget: MergeBudget::Volume {
            cutoff: 1.0e-4,
            reference_norm_squared: None,
        },
        truncation: TruncationOptions::default().with_svd_policy(
            SvdTruncationPolicy::new(1.0e-4)
                .with_squared_values()
                .with_discarded_tail_sum(),
        ),
        ..Default::default()
    };
    for (name, base) in [
        ("exact", UniformMergeRefineOptions::default()),
        ("volume", volume),
    ] {
        let (serial, serial_batches) = run(None, &base);
        let (unbounded, unbounded_batches) = run(Some(LANES), &base);
        assert!(serial.report().region_count > 1, "{name}");
        assert_eq!(budgets(&serial_batches), vec![1; serial_batches.len()]);
        assert_eq!(
            budgets(&unbounded_batches),
            vec![LANES; unbounded_batches.len()]
        );
        // The fixture is large enough for the lane budget to matter.
        assert!(
            serial_batches.len() > unbounded_batches.len(),
            "{name}: serial {serial_batches:?}, {LANES} lanes {unbounded_batches:?}"
        );
        assert_eq!(region_bits(&unbounded), region_bits(&serial), "{name}");
        assert_eq!(
            format!("{:?}", unbounded.report()),
            format!("{:?}", serial.report()),
            "{name}"
        );

        for (cap, budget) in [(1, 1), (2, 2), (LANES, LANES), (LANES + 3, LANES)] {
            let options = UniformMergeRefineOptions {
                max_parallel_merges: NonZeroUsize::new(cap),
                ..base.clone()
            };
            let (capped, batches) = run(Some(LANES), &options);
            assert_eq!(budgets(&batches), vec![budget; batches.len()], "{name}");
            if budget == 1 {
                // One job at a time batches exactly like the serial entry.
                assert_eq!(batches, serial_batches, "{name}: cap {cap}");
            } else if budget == LANES {
                // A cap at or above the lane count changes nothing.
                assert_eq!(batches, unbounded_batches, "{name}: cap {cap}");
            } else {
                assert!(
                    batches.len() > unbounded_batches.len(),
                    "{name}: cap {cap} {batches:?}, unbounded {unbounded_batches:?}"
                );
            }
            assert_eq!(
                region_bits(&capped),
                region_bits(&serial),
                "{name}: cap {cap}"
            );
            assert_eq!(
                format!("{:?}", capped.report()),
                format!("{:?}", serial.report()),
                "{name}: cap {cap}"
            );
        }
    }
}

#[test]
fn spectator_batch_lane_budget_is_the_capped_lane_count() {
    let cap = NonZeroUsize::new;
    assert_eq!(spectator_batch_lane_budget(4, None), 4);
    assert_eq!(spectator_batch_lane_budget(4, cap(1)), 1);
    assert_eq!(spectator_batch_lane_budget(4, cap(3)), 3);
    assert_eq!(spectator_batch_lane_budget(4, cap(4)), 4);
    assert_eq!(spectator_batch_lane_budget(4, cap(9)), 4);
    assert_eq!(spectator_batch_lane_budget(0, None), 1);
    assert_eq!(spectator_batch_lane_budget(0, cap(2)), 1);
}
