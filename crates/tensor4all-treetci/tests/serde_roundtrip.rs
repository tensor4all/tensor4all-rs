//! The optional `serde` derives of the run summaries round-trip through JSON.

use tensor4all_treetci::{
    crossinterpolate2, DefaultProposer, TreeTciEvaluationStats, TreeTciGraph, TreeTciOptions,
    TreeTciTermination,
};

#[test]
fn evaluation_stats_of_a_run_round_trip_through_json() {
    let result = crossinterpolate2::<f64, _, _, _, _>(
        |batch| Ok::<_, anyhow::Error>(vec![1.0; batch.n_points()]),
        vec![2, 2],
        TreeTciGraph::linear_chain(2).unwrap(),
        vec![vec![0, 0]],
        TreeTciOptions {
            evaluation_cache_bytes: Some(1 << 20),
            seed: Some(0),
            ..Default::default()
        },
        None,
        &DefaultProposer,
        &mut (),
    )
    .unwrap();
    let stats = result.evaluation;
    assert!(stats.requested_points > 0 && stats.retained_byte_limit.is_some());

    let json = serde_json::to_string(&stats).unwrap();
    let back: TreeTciEvaluationStats = serde_json::from_str(&json).unwrap();
    assert_eq!(back, stats);
}

#[test]
fn evaluation_stats_missing_a_counter_load_it_as_zero() {
    let back: TreeTciEvaluationStats =
        serde_json::from_str(r#"{"requested_points": 7, "retained_byte_limit": 64}"#).unwrap();
    assert_eq!(
        back,
        TreeTciEvaluationStats {
            requested_points: 7,
            retained_byte_limit: Some(64),
            ..Default::default()
        }
    );
}

#[test]
fn every_termination_round_trips_and_an_unknown_one_fails() {
    for reason in [
        TreeTciTermination::Converged,
        TreeTciTermination::MaxBondDimension,
        TreeTciTermination::MaxIterations,
        TreeTciTermination::DegenerateCandidateSet,
        TreeTciTermination::LocalThresholdFloor,
    ] {
        let json = serde_json::to_string(&reason).unwrap();
        assert_eq!(json, format!("\"{reason:?}\""));
        let back: TreeTciTermination = serde_json::from_str(&json).unwrap();
        assert_eq!(back, reason);
    }
    assert!(serde_json::from_str::<TreeTciTermination>(r#""SomeFutureReason""#).is_err());
}
