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
