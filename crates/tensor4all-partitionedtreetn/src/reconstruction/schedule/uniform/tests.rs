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
    let jobs = build_level_jobs(level, &geometry, 1, &OutputFilter::All, &mut counters)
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
                estimate_spectator_level_work(&geometry, depth, &tri_filter, s, stage0_keys.iter())
            })
            .collect();
        let full_work: Vec<Vec<usize>> = (0..n_p)
            .map(|s| {
                estimate_spectator_level_work(&geometry, depth, &full_filter, s, stage0_keys.iter())
            })
            .collect();

        // With 16 lanes, triangular-tip rows pack strictly more spectators than
        // full rows even when the active input axis is split to full depth.
        let tri_batch = next_spectator_batch_len(&tri_work, 16);
        let full_batch = next_spectator_batch_len(&full_work, 16);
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

    // Reversed-direction pin: at lane_budget = 4, smaller uniform rows ([2, 2])
    // pack more spectators (2) than a heavy leading row ([8, 8]) (1).
    assert_eq!(
        next_spectator_batch_len(&[vec![2, 2], vec![2, 2], vec![2, 2]], 4),
        2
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
        planned_parent_inputs: HashMap::from([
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
        region_budgets_squared: vec![HashMap::from([(0usize, 0.25), (1usize, 0.75)])],
        planned_regions: vec![BTreeSet::from([r0.clone(), r1.clone()])],
        // Cell 0 builds its region from one parent group, cell 1 from two.
        planned_parent_inputs: HashMap::from([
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
    let walk = walk_planned_regions(geometry, 2, &OutputFilter::All, level).expect("walk");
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
        2,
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
    let plan = plan_merge_volume_budgets(&geometry, 2, &OutputFilter::All, &level, &groups)
        .expect("volume plan");
    let walk = walk_planned_regions(&geometry, 2, &OutputFilter::All, &level).expect("walk");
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
        2,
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
