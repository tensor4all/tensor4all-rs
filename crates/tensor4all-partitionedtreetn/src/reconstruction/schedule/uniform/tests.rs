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
