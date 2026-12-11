use super::*;

#[test]
fn failed_batches_are_retryable_without_retaining_partial_results() {
    for limit in [None, Some(0), Some(1024)] {
        let mut calls = 0;
        let mut evaluate = |batch: GlobalIndexBatch<'_>| {
            calls += 1;
            match calls {
                1 => anyhow::bail!("oracle unavailable"),
                2 => Ok(Vec::new()),
                _ => Ok(batch.data().iter().map(|&i| 10.0 * i as f64).collect()),
            }
        };
        let mut source = Compatibility::new(&mut evaluate);
        let mut evaluator = CachedExecution::new(&mut source, &[2], limit).unwrap();
        let batch = GlobalIndexBatch::new(&[1, 0, 1], 1, 3).unwrap();
        assert_eq!(
            evaluator.call(batch).unwrap_err().to_string(),
            "oracle unavailable"
        );
        if limit.is_some() {
            assert!(evaluator.call(batch).is_err());
        } else {
            // Uncached calls preserve the phase-specific length diagnostic
            // at the caller (initialization, edge update or materialization).
            assert!(evaluator.call(batch).unwrap().is_empty());
        }
        assert_eq!(evaluator.stats().cached_entries, 0);
        assert_eq!(evaluator.stats().evaluated_points, 0);
        assert_eq!(evaluator.call(batch).unwrap(), vec![10.0, 0.0, 10.0]);
        assert_eq!(evaluator.call(batch).unwrap(), vec![10.0, 0.0, 10.0]);
        let stats = evaluator.stats();
        assert_eq!(stats.requested_points, 12);
        assert_eq!(
            stats.evaluated_points,
            if limit.is_none() {
                6
            } else if limit == Some(0) {
                4
            } else {
                2
            }
        );
        assert_eq!(
            stats.cached_entries,
            if limit == Some(1024) { 2 } else { 0 }
        );
    }
}

#[test]
fn invalid_memo_coordinates_do_not_call_the_oracle() {
    let mut evaluate = |_: GlobalIndexBatch<'_>| -> anyhow::Result<Vec<f64>> {
        panic!("invalid batch must not reach the target")
    };
    let mut source = Compatibility::new(&mut evaluate);
    let mut evaluator = CachedExecution::new(&mut source, &[2], Some(1024)).unwrap();
    for batch in [
        GlobalIndexBatch::new(&[0, 2], 1, 2).unwrap(),
        GlobalIndexBatch::new(&[0, 0], 2, 1).unwrap(),
    ] {
        assert!(evaluator.call(batch).is_err());
        assert_eq!(evaluator.stats().cached_entries, 0);
    }
}

#[test]
fn wide_index_spaces_remain_supported_when_memo_is_disabled() {
    let dims = vec![2; 1025];
    let mut evaluate = |batch: GlobalIndexBatch<'_>| Ok(vec![3.0; batch.n_points()]);
    let mut source = Compatibility::new(&mut evaluate);
    let mut evaluator = CachedExecution::new(&mut source, &dims, None).unwrap();
    let indices = vec![0; 1025];
    assert_eq!(
        evaluator
            .call(GlobalIndexBatch::new(&indices, 1025, 1).unwrap())
            .unwrap(),
        vec![3.0]
    );

    let mut empty = |_: GlobalIndexBatch<'_>| -> anyhow::Result<Vec<f64>> { Ok(vec![]) };
    let mut source = Compatibility::new(&mut empty);
    assert!(CachedExecution::new(&mut source, &dims, Some(1024)).is_err());
}

/// Records the entry kinds a structured source receives.
#[derive(Default)]
struct Kinds {
    requests: Vec<Option<Vec<(usize, usize)>>>,
}

impl crate::TreeTciBatchEvaluator<f64> for Kinds {
    type Error = anyhow::Error;
    fn evaluate_points(&mut self, batch: GlobalIndexBatch<'_>) -> anyhow::Result<Vec<f64>> {
        Ok(batch.data().iter().map(|&i| i as f64).collect())
    }
    fn evaluate_candidates(&mut self, request: CandidateRequest<'_>) -> anyhow::Result<Vec<f64>> {
        self.requests.push(match request.entries {
            CandidateEntries::Pairs(pairs) => Some(pairs.to_vec()),
            _ => None,
        });
        Ok((0..request.n_entries())
            .map(|k| {
                let (i, j) = request.entry(k);
                (10 * request.left.candidates[i][0] + request.right.candidates[j][0]) as f64
            })
            .collect())
    }
}

#[test]
fn a_structured_source_gets_the_whole_matrix_as_all_and_a_range_as_pairs() {
    let left_candidates = [vec![0], vec![1], vec![2]];
    let right_candidates = [vec![0], vec![1]];
    let left = (&[0usize][..], &left_candidates[..]);
    let right = (&[1usize][..], &right_candidates[..]);
    for wrapped in [false, true] {
        let mut kinds = Kinds::default();
        let mut source = Structured::new(&mut kinds);
        let mut cached;
        let execution: &mut dyn BatchExecution<f64> = if wrapped {
            cached = CachedExecution::new(&mut source, &[3, 2], None).unwrap();
            &mut cached
        } else {
            &mut source
        };
        assert!(execution.serves_candidates());
        let mut sides = execution.candidate_sides(left, right).unwrap();
        let whole = execution
            .call_candidate_entries(&mut sides, 2, left, right, 0, 6)
            .unwrap();
        assert_eq!(whole, vec![0.0, 10.0, 20.0, 1.0, 11.0, 21.0]);
        let range = execution
            .call_candidate_entries(&mut sides, 2, left, right, 2, 3)
            .unwrap();
        assert_eq!(range, vec![20.0, 1.0, 11.0]);
        if wrapped {
            assert_eq!(execution.stats().evaluated_points, 9);
        }
        drop(sides);
        assert_eq!(
            kinds.requests,
            vec![None, Some(vec![(2, 0), (0, 1), (1, 1)])]
        );
    }
}
