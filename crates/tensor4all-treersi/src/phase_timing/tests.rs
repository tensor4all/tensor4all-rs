use super::*;

#[test]
fn timed_returns_the_closure_value() {
    assert_eq!(timed(Phase::Gather, || 7_u32), 7);
}

#[test]
fn phase_table_is_consistent() {
    for (position, phase) in Phase::ALL.iter().enumerate() {
        assert_eq!(phase.index(), position);
    }
    let nested = Phase::ALL.iter().filter(|p| p.is_nested()).count();
    assert_eq!(nested, 2);
    let mut names = Phase::ALL.iter().map(|p| p.name()).collect::<Vec<_>>();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), Phase::COUNT);
}

#[cfg(feature = "phase-timing")]
#[test]
fn timed_accumulates_calls_and_reset_clears() {
    reset();
    timed(Phase::RowId, || ());
    timed(Phase::RowId, || ());
    timed(Phase::Sketch, || ());
    let t = snapshot();
    assert_eq!(t.calls(Phase::RowId), 2);
    assert_eq!(t.calls(Phase::Sketch), 1);
    assert_eq!(t.calls(Phase::Exact), 0);
    reset();
    assert_eq!(snapshot(), PhaseTimings::default());
}

#[cfg(feature = "phase-timing")]
#[test]
fn registry_is_thread_local() {
    reset();
    timed(Phase::Hadamard, || ());
    std::thread::spawn(|| {
        reset();
        assert_eq!(snapshot().calls(Phase::Hadamard), 0);
    })
    .join()
    .expect("thread joins");
    assert_eq!(snapshot().calls(Phase::Hadamard), 1);
}
