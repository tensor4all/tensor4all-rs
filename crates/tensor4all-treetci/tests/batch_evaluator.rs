//! Structured candidate-matrix evaluation (#1481): parity with the flat
//! closures, the requests TreeTCI sends, and a TreeTN target read with
//! `evaluate_candidates_typed`.

use anyhow::Result;
use num_complex::Complex64;
use tensor4all_core::{
    ColMajorArrayRef, CommonScalar, DynIndex, IdxTensor, MatrixLuciScalar, Scalar, TensorElement,
};
use tensor4all_tensorbackend::FullPivLuScalar;
use tensor4all_treetci::{
    crossinterpolate2, crossinterpolate2_with_evaluator, AllEdges, CandidateEntries,
    CandidateRequest, DefaultProposer, GlobalIndexBatch, TreeTCI2, TreeTciBatchEvaluator,
    TreeTciEdge, TreeTciEvaluationMemo, TreeTciGraph, TreeTciOptions, TreeTciRunResult,
};
use tensor4all_treetn::{CachedEvaluatorOptions, EvaluationHint, TreeTN, TreeTNCachedEvaluator};

/// A three-branch tree: site 1 is a junction of degree three.
fn junction() -> (Vec<usize>, TreeTciGraph) {
    let edges = [
        TreeTciEdge::new(0, 1),
        TreeTciEdge::new(1, 2),
        TreeTciEdge::new(1, 3),
    ];
    (vec![3, 2, 3, 2], TreeTciGraph::new(4, &edges).unwrap())
}

/// A smooth target of moderate rank.
fn target<T: Scalar>(point: &[usize]) -> T {
    let x: f64 = point
        .iter()
        .enumerate()
        .map(|(s, &i)| (i as f64 + 1.0) / (s as f64 + 2.0))
        .sum();
    T::from_f64(1.0 / (1.0 + x * x))
}

/// The target plus an eps-sized term from the batch it arrives in, so a run
/// reproduces another bit for bit only if every call carries the same points.
fn batch_dependent<T: Scalar>(batch: GlobalIndexBatch<'_>) -> Vec<T> {
    let first: usize = batch.data()[..batch.n_sites()].iter().sum();
    let tag = (batch.n_points() % 7 + first % 5) as f64 * f64::EPSILON;
    batch
        .data()
        .chunks_exact(batch.n_sites())
        .map(|point| target::<T>(point) * T::from_f64(1.0 + tag))
        .collect()
}

/// Only the flat method: candidate matrices take the default.
struct FlatOnly<F>(F);

impl<T, F> TreeTciBatchEvaluator<T> for FlatOnly<F>
where
    F: FnMut(GlobalIndexBatch<'_>) -> Vec<T>,
{
    type Error = anyhow::Error;
    fn evaluate_points(&mut self, batch: GlobalIndexBatch<'_>) -> Result<Vec<T>> {
        Ok((self.0)(batch))
    }
}

fn options(cache: Option<usize>) -> TreeTciOptions {
    TreeTciOptions {
        tolerance: 1e-12,
        max_iter: 8,
        evaluation_cache_bytes: cache,
        seed: Some(7),
        ..Default::default()
    }
}

fn dense_bits<T>(result: &TreeTciRunResult) -> Vec<u64>
where
    T: TensorElement + Scalar + Into<Complex64>,
{
    let dense = result.treetn.contract_to_tensor().unwrap();
    dense
        .to_vec::<T>()
        .unwrap()
        .into_iter()
        .flat_map(|v| {
            let z: Complex64 = v.into();
            [z.re.to_bits(), z.im.to_bits()]
        })
        .collect()
}

fn assert_same_run<T>(a: &TreeTciRunResult, b: &TreeTciRunResult)
where
    T: TensorElement + Scalar + Into<Complex64>,
{
    assert_eq!(a.ranks, b.ranks);
    assert_eq!(
        a.errors.iter().map(|e| e.to_bits()).collect::<Vec<_>>(),
        b.errors.iter().map(|e| e.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(a.termination, b.termination);
    assert_eq!(a.evaluation, b.evaluation);
    assert_eq!(dense_bits::<T>(a), dense_bits::<T>(b));
}

fn default_matches_flat_bitwise<T>()
where
    T: FullPivLuScalar
        + CommonScalar
        + MatrixLuciScalar
        + TensorElement
        + tensor4all_treetci::globalpivot::ScalarParts
        + Scalar
        + Into<Complex64>,
{
    let (dims, graph) = junction();
    for cache in [None, Some(1 << 20)] {
        let mut flat_calls = Vec::new();
        let flat = crossinterpolate2::<T, _, _, _, _>(
            |batch: GlobalIndexBatch<'_>| {
                flat_calls.push(batch.data().to_vec());
                Ok::<_, anyhow::Error>(batch_dependent::<T>(batch))
            },
            dims.clone(),
            graph.clone(),
            vec![vec![0; 4]],
            options(cache),
            None,
            &DefaultProposer,
            &mut (),
        )
        .unwrap();
        let mut structured_calls = Vec::new();
        let structured = crossinterpolate2_with_evaluator::<T, _, _, _>(
            &mut FlatOnly(|batch: GlobalIndexBatch<'_>| {
                structured_calls.push(batch.data().to_vec());
                batch_dependent::<T>(batch)
            }),
            dims.clone(),
            graph.clone(),
            vec![vec![0; 4]],
            options(cache),
            None,
            &DefaultProposer,
            &mut (),
        )
        .unwrap();
        assert_same_run::<T>(&flat, &structured);
        assert_eq!(flat_calls, structured_calls, "cache {cache:?}");
        assert!(flat.ranks.last().copied().unwrap() > 1);
    }
}

#[test]
fn default_evaluate_candidates_reproduces_the_flat_run_f64() {
    default_matches_flat_bitwise::<f64>();
}

#[test]
fn default_evaluate_candidates_reproduces_the_flat_run_c64() {
    default_matches_flat_bitwise::<Complex64>();
}

#[test]
fn memo_entries_with_the_default_reproduce_the_flat_memo_entries() {
    let (dims, graph) = junction();
    let opts = options(Some(1 << 20));
    let run = |structured: bool| {
        let mut state = TreeTCI2::<f64>::new(dims.clone(), graph.clone()).unwrap();
        state.add_global_pivots(&[vec![0; 4]]).unwrap();
        state.set_max_sample_value(1.0);
        let mut memo = TreeTciEvaluationMemo::<f64>::new();
        let mut calls = Vec::new();
        let mut record = |batch: GlobalIndexBatch<'_>| {
            calls.push(batch.data().to_vec());
            batch_dependent::<f64>(batch)
        };
        let (first, second, tn) = if structured {
            let mut evaluator = FlatOnly(&mut record);
            let first = memo
                .optimize_with_evaluator(
                    &mut state,
                    &mut evaluator,
                    &opts,
                    &DefaultProposer,
                    &AllEdges,
                    &mut (),
                )
                .unwrap();
            let second = memo
                .optimize_with_evaluator(
                    &mut state,
                    &mut evaluator,
                    &opts,
                    &DefaultProposer,
                    &AllEdges,
                    &mut (),
                )
                .unwrap();
            let tn = memo
                .to_treetn_with_evaluator(&state, &mut evaluator, None)
                .unwrap();
            (first, second, tn)
        } else {
            let mut flat = |batch: GlobalIndexBatch<'_>| Ok::<_, anyhow::Error>(record(batch));
            let first = memo
                .optimize_with_proposer(
                    &mut state,
                    &mut flat,
                    &opts,
                    &DefaultProposer,
                    &AllEdges,
                    &mut (),
                )
                .unwrap();
            let second = memo
                .optimize_with_proposer(
                    &mut state,
                    &mut flat,
                    &opts,
                    &DefaultProposer,
                    &AllEdges,
                    &mut (),
                )
                .unwrap();
            let tn = memo.to_treetn(&state, &mut flat, None).unwrap();
            (first, second, tn)
        };
        let dense = tn.contract_to_tensor().unwrap().to_vec::<f64>().unwrap();
        (
            first.ranks,
            first.evaluation,
            second.ranks,
            second.evaluation,
            memo.stats(),
            dense.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            calls,
        )
    };
    assert_eq!(run(false), run(true));
}

/// A batch-independent target answered entry by entry, recording each request.
#[derive(Default)]
struct Entrywise {
    all: usize,
    pairs: usize,
    pair_lists: Vec<Vec<(usize, usize)>>,
    points: usize,
}

impl TreeTciBatchEvaluator<f64> for Entrywise {
    type Error = anyhow::Error;

    fn evaluate_points(&mut self, batch: GlobalIndexBatch<'_>) -> Result<Vec<f64>> {
        self.points += 1;
        Ok(batch
            .data()
            .chunks_exact(batch.n_sites())
            .map(target::<f64>)
            .collect())
    }

    fn evaluate_candidates(&mut self, request: CandidateRequest<'_>) -> Result<Vec<f64>> {
        // Every request covers each site exactly once.
        let mut seen = vec![false; request.n_sites()];
        for &site in request.left.sites.iter().chain(request.right.sites) {
            assert!(
                !std::mem::replace(&mut seen[site], true),
                "site {site} twice"
            );
        }
        assert!(seen.iter().all(|&s| s));
        assert!(request.n_entries() > 0, "an empty request was sent");
        match request.entries {
            CandidateEntries::All => self.all += 1,
            CandidateEntries::Pairs(pairs) => {
                self.pairs += 1;
                self.pair_lists.push(pairs.to_vec());
            }
            _ => unreachable!(),
        }
        let mut point = vec![0; request.n_sites()];
        Ok((0..request.n_entries())
            .map(|k| {
                let (i, j) = request.entry(k);
                for (side, c) in [(request.left, i), (request.right, j)] {
                    for (&site, &v) in side.sites.iter().zip(&side.candidates[c]) {
                        point[site] = v;
                    }
                }
                target::<f64>(&point)
            })
            .collect())
    }
}

fn flat_target(batch: GlobalIndexBatch<'_>) -> Result<Vec<f64>> {
    Ok(batch
        .data()
        .chunks_exact(batch.n_sites())
        .map(target::<f64>)
        .collect())
}

#[test]
fn entrywise_evaluator_gets_whole_matrices_without_a_memo() {
    let (dims, graph) = junction();
    let flat = crossinterpolate2::<f64, _, _, _, _>(
        flat_target,
        dims.clone(),
        graph.clone(),
        vec![vec![0; 4]],
        options(None),
        None,
        &DefaultProposer,
        &mut (),
    )
    .unwrap();
    let mut evaluator = Entrywise::default();
    let structured = crossinterpolate2_with_evaluator::<f64, _, _, _>(
        &mut evaluator,
        dims,
        graph,
        vec![vec![0; 4]],
        options(None),
        None,
        &DefaultProposer,
        &mut (),
    )
    .unwrap();
    assert_same_run::<f64>(&flat, &structured);
    assert!(evaluator.all > 0);
    assert_eq!(evaluator.pairs, 0);
}

#[test]
fn memo_requests_are_all_when_cold_pairs_when_mixed_and_none_when_retained() {
    let (dims, graph) = junction();
    let opts = options(Some(1 << 20));
    let mut state = TreeTCI2::<f64>::new(dims.clone(), graph.clone()).unwrap();
    state.add_global_pivots(&[vec![0; 4]]).unwrap();
    state.set_max_sample_value(1.0);
    let mut memo = TreeTciEvaluationMemo::<f64>::new();
    let mut evaluator = Entrywise::default();

    // A fresh memo: the first edge's matrix is cold and fits one chunk; the
    // later ones share entries with earlier matrices, so they mix hits and
    // misses.
    memo.optimize_with_evaluator(
        &mut state,
        &mut evaluator,
        &opts,
        &DefaultProposer,
        &AllEdges,
        &mut (),
    )
    .unwrap();
    assert!(
        evaluator.all > 0,
        "a cold matrix that fits one chunk is `All`"
    );
    assert!(evaluator.pairs > 0, "a partly retained matrix is `Pairs`");
    for pairs in &evaluator.pair_lists {
        // The distinct misses, in first-occurrence (left-fastest) order.
        let mut unique = pairs.clone();
        unique.sort_by_key(|&(i, j)| (j, i));
        unique.dedup();
        assert_eq!(&unique, pairs);
    }

    memo.optimize_with_evaluator(
        &mut state,
        &mut evaluator,
        &opts,
        &DefaultProposer,
        &AllEdges,
        &mut (),
    )
    .unwrap();

    // The memoized structured run equals the flat one, so `Pairs` values were
    // merged in request order with the hits.
    let mut flat_state = TreeTCI2::<f64>::new(dims, graph).unwrap();
    flat_state.add_global_pivots(&[vec![0; 4]]).unwrap();
    flat_state.set_max_sample_value(1.0);
    let mut flat_memo = TreeTciEvaluationMemo::<f64>::new();
    for _ in 0..2 {
        flat_memo
            .optimize_with_proposer(
                &mut flat_state,
                flat_target,
                &opts,
                &DefaultProposer,
                &AllEdges,
                &mut (),
            )
            .unwrap();
    }
    // Every pivot-tensor entry was retained by the sweeps: no request at all.
    let before = (evaluator.all, evaluator.pairs, evaluator.points);
    let structured_tn = memo
        .to_treetn_with_evaluator(&state, &mut evaluator, None)
        .unwrap();
    assert_eq!((evaluator.all, evaluator.pairs, evaluator.points), before);
    let flat_tn = flat_memo.to_treetn(&flat_state, flat_target, None).unwrap();
    let bits = |tn: &TreeTN<IdxTensor, usize>| {
        let dense = tn.contract_to_tensor().unwrap().to_vec::<f64>().unwrap();
        dense.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    };
    assert_eq!(bits(&structured_tn), bits(&flat_tn));
    assert_eq!(memo.stats(), flat_memo.stats());
}

/// A random real TreeTN on the junction topology, site `k` on node `k`.
fn random_tree(dims: &[usize], bond: usize) -> (TreeTN<IdxTensor, usize>, Vec<DynIndex>) {
    let sites: Vec<DynIndex> = dims.iter().map(|&d| DynIndex::new_dyn(d)).collect();
    let b01 = DynIndex::new_dyn(bond);
    let b12 = DynIndex::new_dyn(bond);
    let b13 = DynIndex::new_dyn(bond);
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    };
    let mut tensor = |indices: Vec<DynIndex>| {
        let size = indices.iter().map(|i| i.dim).product();
        IdxTensor::from_dense(indices, (0..size).map(|_| next()).collect::<Vec<f64>>()).unwrap()
    };
    let tensors = vec![
        tensor(vec![sites[0].clone(), b01.clone()]),
        tensor(vec![sites[1].clone(), b01, b12.clone(), b13.clone()]),
        tensor(vec![sites[2].clone(), b12]),
        tensor(vec![sites[3].clone(), b13]),
    ];
    (
        TreeTN::from_tensors(tensors, vec![0, 1, 2, 3]).unwrap(),
        sites,
    )
}

/// Reads a TreeTN: candidate matrices with `evaluate_candidates_typed`, each
/// checked against `evaluate_batched_typed` on the assembled points.
struct TreeTarget<'a> {
    evaluator: TreeTNCachedEvaluator<'a, usize>,
    requests: usize,
}

impl TreeTciBatchEvaluator<f64> for TreeTarget<'_> {
    type Error = anyhow::Error;

    fn evaluate_points(&mut self, batch: GlobalIndexBatch<'_>) -> Result<Vec<f64>> {
        let shape = [batch.n_sites(), batch.n_points()];
        Ok(self.evaluator.evaluate_batched_typed(
            ColMajorArrayRef::new(batch.data(), &shape)?,
            EvaluationHint::default(),
        )?)
    }

    fn evaluate_candidates(&mut self, request: CandidateRequest<'_>) -> Result<Vec<f64>> {
        self.requests += 1;
        let structured: Vec<f64> = self.evaluator.evaluate_candidates_typed(
            request.left,
            request.right,
            request.entries,
        )?;
        let points = request.evaluate_as_points(|batch| self.evaluate_points(batch))?;
        assert_eq!(structured.len(), points.len());
        let scale = points.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        for (s, p) in structured.iter().zip(&points) {
            assert!((s - p).abs() <= 1e-13 * scale, "{s} vs {p}");
        }
        Ok(structured)
    }
}

#[test]
fn treetn_target_through_evaluate_candidates_typed_matches_the_flat_run() {
    let (dims, graph) = junction();
    let (tree, sites) = random_tree(&dims, 2);
    let dims_for_reference = dims.clone();
    let mut flat_reader =
        TreeTNCachedEvaluator::new(&tree, &sites, CachedEvaluatorOptions::default()).unwrap();
    let flat = crossinterpolate2::<f64, _, _, _, _>(
        |batch: GlobalIndexBatch<'_>| {
            let shape = [batch.n_sites(), batch.n_points()];
            flat_reader
                .evaluate_batched_typed::<f64>(
                    ColMajorArrayRef::new(batch.data(), &shape)?,
                    EvaluationHint::default(),
                )
                .map_err(anyhow::Error::new)
        },
        dims.clone(),
        graph.clone(),
        vec![vec![0; 4]],
        options(None),
        None,
        &DefaultProposer,
        &mut (),
    )
    .unwrap();
    let mut target = TreeTarget {
        evaluator: TreeTNCachedEvaluator::new(&tree, &sites, CachedEvaluatorOptions::default())
            .unwrap(),
        requests: 0,
    };
    let structured = crossinterpolate2_with_evaluator::<f64, _, _, _>(
        &mut target,
        dims,
        graph,
        vec![vec![0; 4]],
        options(None),
        None,
        &DefaultProposer,
        &mut (),
    )
    .unwrap();
    // Includes the junction's site tensor, a matrix of three factors.
    assert!(target.requests > 0);
    // GEMM against per-point contraction order: equal to the TCI tolerance.
    // Dense values of the results are column-major over sites 0..4, site 0
    // fastest; evaluate the tree at the same points.
    let n: usize = dims_for_reference.iter().product();
    let mut all_points = Vec::with_capacity(4 * n);
    for k in 0..n {
        let mut rest = k;
        for &d in &dims_for_reference {
            all_points.push(rest % d);
            rest /= d;
        }
    }
    let mut reader =
        TreeTNCachedEvaluator::new(&tree, &sites, CachedEvaluatorOptions::default()).unwrap();
    let reference: Vec<f64> = reader
        .evaluate_batched_typed(
            ColMajorArrayRef::new(&all_points, &[4, n]).unwrap(),
            EvaluationHint::default(),
        )
        .unwrap();
    let scale = reference.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for result in [&flat, &structured] {
        let dense = result
            .treetn
            .contract_to_tensor()
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        let err = dense
            .iter()
            .zip(&reference)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(err <= 1e-10 * scale, "error {err} against scale {scale}");
    }
    assert_eq!(flat.ranks.last(), structured.ranks.last());
}

/// Returns one value too few for every candidate matrix.
struct ShortByOne;

impl TreeTciBatchEvaluator<f64> for ShortByOne {
    type Error = anyhow::Error;
    fn evaluate_points(&mut self, batch: GlobalIndexBatch<'_>) -> Result<Vec<f64>> {
        flat_target(batch)
    }
    fn evaluate_candidates(&mut self, request: CandidateRequest<'_>) -> Result<Vec<f64>> {
        Ok(vec![1.0; request.n_entries() - 1])
    }
}

#[test]
fn a_wrong_value_count_gets_the_flat_diagnostic() {
    let (dims, graph) = junction();
    for cache in [None, Some(1 << 20)] {
        // The flat closure misbehaves on the same batch: the first one with
        // more than one point (the start batch has one).
        let flat = crossinterpolate2::<f64, _, _, _, _>(
            |batch: GlobalIndexBatch<'_>| {
                let mut values = flat_target(batch)?;
                if batch.n_points() > 1 {
                    values.pop();
                }
                Ok::<_, anyhow::Error>(values)
            },
            dims.clone(),
            graph.clone(),
            vec![vec![0; 4]],
            options(cache),
            None,
            &DefaultProposer,
            &mut (),
        )
        .unwrap_err();
        let structured = crossinterpolate2_with_evaluator::<f64, _, _, _>(
            &mut ShortByOne,
            dims.clone(),
            graph.clone(),
            vec![vec![0; 4]],
            options(cache),
            None,
            &DefaultProposer,
            &mut (),
        )
        .unwrap_err();
        assert_eq!(
            format!("{structured:#}"),
            format!("{flat:#}"),
            "cache {cache:?}"
        );
    }
}

#[derive(Debug)]
struct QueryError(usize);

impl std::fmt::Display for QueryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "query {} failed", self.0)
    }
}

impl std::error::Error for QueryError {}

struct Failing;

impl TreeTciBatchEvaluator<f64> for Failing {
    type Error = QueryError;
    fn evaluate_points(&mut self, batch: GlobalIndexBatch<'_>) -> Result<Vec<f64>, QueryError> {
        Ok(vec![1.0; batch.n_points()])
    }
    fn evaluate_candidates(
        &mut self,
        request: CandidateRequest<'_>,
    ) -> Result<Vec<f64>, QueryError> {
        Err(QueryError(request.n_entries()))
    }
}

#[test]
fn the_evaluator_error_type_is_recovered_from_the_source_chain() {
    let (dims, graph) = junction();
    let error = crossinterpolate2_with_evaluator::<f64, _, _, _>(
        &mut Failing,
        dims,
        graph,
        vec![vec![0; 4]],
        options(None),
        None,
        &DefaultProposer,
        &mut (),
    )
    .unwrap_err();
    let tensor4all_treetci::TreeTciError::Operation { .. } = &error else {
        panic!("evaluator failures stay in the catch-all variant, got {error:?}");
    };
    let recovered = std::error::Error::source(&error)
        .expect("the evaluator error is the source of the run error")
        .downcast_ref::<QueryError>()
        .expect("the evaluator's own error type is preserved, not stringified");
    assert!(recovered.0 > 1);
}
