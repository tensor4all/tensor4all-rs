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
