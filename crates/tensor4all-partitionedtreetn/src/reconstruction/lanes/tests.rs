use super::*;
use std::sync::{atomic::AtomicUsize, Arc, Barrier};
use tenferro_cpu::{CpuEngine, Pool};

fn lanes(count: usize) -> TenferroLanes {
    TenferroLanes::new((0..count).map(|_| CpuEngine::serial()).collect()).unwrap()
}

#[test]
fn bounded_jobs_execute_concurrently_and_preserve_order() {
    let mut lanes = lanes(4);
    let rendezvous = Arc::new(Barrier::new(2));
    let active = AtomicUsize::new(0);
    let peak = AtomicUsize::new(0);
    let results = run_bounded_jobs_on_lanes(
        &mut lanes,
        vec![0, 1, 2, 3],
        NonZeroUsize::new(2),
        |index, _| {
            let current = active.fetch_add(1, Ordering::SeqCst) + 1;
            peak.fetch_max(current, Ordering::SeqCst);
            rendezvous.wait();
            active.fetch_sub(1, Ordering::SeqCst);
            Ok(index * index)
        },
    )
    .unwrap();
    assert_eq!(results, vec![0, 1, 4, 9]);
    assert_eq!(peak.load(Ordering::SeqCst), 2);
}

#[test]
fn nonserial_engine_is_rejected_only_in_a_multilane_executor() {
    let make_threaded = || CpuEngine::new(Pool::builder().threads(2).build().unwrap());
    let mut one = TenferroLanes::new(vec![make_threaded()]).unwrap();
    assert!(ensure_serial_cpu_lanes(&mut one, "test").is_ok());
    let mut two = TenferroLanes::new(vec![CpuEngine::serial(), make_threaded()]).unwrap();
    assert!(matches!(
        ensure_serial_cpu_lanes(&mut two, "test"),
        Err(PartitionedTreeTNError::InvalidOptions {
            operation: "test",
            ..
        })
    ));
}

#[test]
fn bounded_jobs_stop_after_the_first_failing_batch() {
    let mut lanes = lanes(4);
    let later = AtomicUsize::new(0);
    let error = run_bounded_jobs_on_lanes(
        &mut lanes,
        vec![0, 1, 2, 3],
        NonZeroUsize::new(2),
        |index, _| {
            if index == 1 {
                Err(PartitionedTreeTNError::Empty)
            } else {
                if index >= 2 {
                    later.fetch_add(1, Ordering::SeqCst);
                }
                Ok(index)
            }
        },
    )
    .unwrap_err();
    assert!(matches!(error, PartitionedTreeTNError::Empty));
    assert_eq!(later.load(Ordering::SeqCst), 0);
}
