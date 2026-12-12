use super::*;

fn sides<'a>(
    left: &'a [MultiIndexOwned],
    right: &'a [MultiIndexOwned],
) -> (CandidateSide<'a>, CandidateSide<'a>) {
    (
        CandidateSide {
            sites: &[2, 0],
            candidates: left,
        },
        CandidateSide {
            sites: &[1],
            candidates: right,
        },
    )
}

type MultiIndexOwned = Vec<usize>;

/// Each point's three coordinates as one number, site 0 most significant.
fn encode(batch: GlobalIndexBatch<'_>) -> Vec<usize> {
    batch
        .data()
        .chunks_exact(batch.n_sites())
        .map(|p| p[0] * 1_000_000 + p[1] * 1_000 + p[2])
        .collect()
}

#[test]
fn all_assembles_left_fastest_in_one_call_below_the_chunk() {
    let left = vec![vec![7, 1], vec![8, 2]];
    let right = vec![vec![5], vec![6], vec![9]];
    let (l, r) = sides(&left, &right);
    let request = CandidateRequest::new(3, l, r, CandidateEntries::All);
    assert_eq!(request.n_entries(), 6);
    assert_eq!(request.entry(3), Some((1, 1)));
    assert_eq!(request.entry(6), None);
    assert_eq!(
        request.entries().collect::<Vec<_>>(),
        [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)]
    );
    let mut calls = 0;
    let values = request
        .evaluate_as_points(|batch| {
            calls += 1;
            Ok::<_, ()>(encode(batch))
        })
        .unwrap();
    assert_eq!(calls, 1);
    // site 2 <- left[0], site 0 <- left[1], site 1 <- right.
    assert_eq!(
        values,
        vec![1_005_007, 2_005_008, 1_006_007, 2_006_008, 1_009_007, 2_009_008]
    );
}

#[test]
fn pairs_keep_their_order_and_repeats_across_chunk_boundaries() {
    let left = vec![vec![0, 0], vec![1, 1]];
    let right = vec![vec![0], vec![1]];
    let (l, r) = sides(&left, &right);
    let n = EVALUATION_CHUNK_POINTS + 3;
    let pairs: Vec<(usize, usize)> = (0..n).map(|k| (k % 2, (k / 2) % 2)).collect();
    let request = CandidateRequest::new(3, l, r, CandidateEntries::Pairs(&pairs));
    assert!(request.entries().eq(pairs.iter().copied()));
    assert_eq!(request.entry(n - 1), Some(pairs[n - 1]));
    assert_eq!(request.entry(n), None);
    let mut sizes = Vec::new();
    let values = request
        .evaluate_as_points(|batch| {
            sizes.push(batch.n_points());
            Ok::<_, ()>(encode(batch))
        })
        .unwrap();
    assert_eq!(sizes, vec![EVALUATION_CHUNK_POINTS, 3]);
    for (k, &value) in values.iter().enumerate() {
        let (i, j) = pairs[k];
        assert_eq!(value, i * 1_000_000 + j * 1_000 + i, "entry {k}");
    }
}

#[test]
fn the_first_error_stops_the_evaluation() {
    let left = vec![vec![0, 0]];
    let right = vec![vec![0]; EVALUATION_CHUNK_POINTS + 1];
    let (l, r) = sides(&left, &right);
    let request = CandidateRequest::new(3, l, r, CandidateEntries::All);
    let mut calls = 0;
    let error = request
        .evaluate_as_points(|_| {
            calls += 1;
            Err::<Vec<usize>, _>("refused")
        })
        .unwrap_err();
    assert_eq!((error, calls), ("refused", 1));
}

#[test]
fn an_empty_request_makes_no_call() {
    let left: Vec<Vec<usize>> = Vec::new();
    let right = vec![vec![0]];
    let (l, r) = sides(&left, &right);
    let request = CandidateRequest::new(3, l, r, CandidateEntries::All);
    let values = request
        .evaluate_as_points(|_| -> Result<Vec<usize>, ()> { panic!("no call expected") })
        .unwrap();
    assert!(values.is_empty());
}
