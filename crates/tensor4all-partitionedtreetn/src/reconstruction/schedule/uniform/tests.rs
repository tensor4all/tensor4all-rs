use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use tenferro_cpu::CpuEngine;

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
fn dynamic_spectator_batch_packing_saturates_lanes_on_triangular_work() {
    // Triangular row work: 1, 2, 3, ..., 8 (36 total).
    let triangular: Vec<usize> = (1..=8).collect();
    // With 16 lanes, tip rows 1+2+3+4+5 = 15 pack into one batch of 5 spectators,
    // whereas full rows of 8 pack only 2 spectators per batch.
    assert_eq!(next_spectator_batch_len(&triangular, 16), 5);
    assert_eq!(next_spectator_batch_len(&[8, 8, 8, 8], 16), 2);
    // With 32 lanes, tip rows 1..=7 (28 work) pack into 7 spectators.
    assert_eq!(next_spectator_batch_len(&triangular, 32), 7);
    // Single spectator exceeding budget still advances by 1.
    assert_eq!(next_spectator_batch_len(&[64, 1], 16), 1);
    assert_eq!(next_spectator_batch_len(&[], 16), 0);
}
