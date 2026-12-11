//! Batched target evaluation in the global pivot search (#1706).
//!
//! `find_global_pivots_batched` must give the point path's result whenever the
//! batch callback returns the point function's values bit for bit, hand the
//! callback exactly the points the point path evaluates, and fail the same way.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use num_complex::Complex64;
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use tensor4all_core::{MultiIndex, Scalar};
use tensor4all_simplett::{SimpleTensorTrain, TTScalar};
use tensor4all_tensorci::{
    crossinterpolate2_matrix_with_rng, optimize_with_finder_with_rng, DefaultGlobalPivotFinder,
    GlobalPivotFinder, GlobalPivotSearchInput, GlobalPivotSearchResult, MatrixShape,
    MatrixTCI2Result, TCI2OptimizationResult, TCI2Options, TCIError, TensorCI2,
};

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

trait TestScalar: Scalar + TTScalar + std::fmt::Debug {
    fn make(re: f64, im: f64) -> Self;
}

impl TestScalar for f64 {
    fn make(re: f64, _im: f64) -> Self {
        re
    }
}

impl TestScalar for Complex64 {
    fn make(re: f64, im: f64) -> Self {
        Complex64::new(re, im)
    }
}

/// A finder that implements only `find_global_pivots`, so the optimizer and
/// the trait reach the provided default of `find_global_pivots_batched`: the
/// behaviour before the batched entry existed.
struct PointOnlyFinder(DefaultGlobalPivotFinder);

impl GlobalPivotFinder for PointOnlyFinder {
    fn find_global_pivots<T, F>(
        &self,
        input: &GlobalPivotSearchInput<T>,
        f: &F,
        abs_tol: f64,
        rng: &mut dyn RngCore,
    ) -> Result<GlobalPivotSearchResult, TCIError>
    where
        T: Scalar + TTScalar,
        F: Fn(&MultiIndex) -> T,
    {
        self.0.find_global_pivots(input, f, abs_tol, rng)
    }
}

/// Evaluates `f` on `points` over `lanes` scoped threads, each taking one
/// contiguous chunk, and returns the values in input order.
fn evaluate_in_lanes<F>(f: &F, points: &[MultiIndex], lanes: usize) -> Vec<f64>
where
    F: Fn(&MultiIndex) -> f64 + Sync,
{
    let chunk = points.len().div_ceil(lanes).max(1);
    std::thread::scope(|scope| {
        let handles: Vec<_> = points
            .chunks(chunk)
            .map(|part| scope.spawn(move || part.iter().map(f).collect::<Vec<_>>()))
            .collect();
        handles
            .into_iter()
            .flat_map(|handle| handle.join().unwrap())
            .collect()
    })
}

/// Evaluates `f` from the last point to the first and stores by position.
fn evaluate_reversed<F>(f: &F, points: &[MultiIndex]) -> Vec<f64>
where
    F: Fn(&MultiIndex) -> f64,
{
    let mut values = vec![0.0; points.len()];
    for k in (0..points.len()).rev() {
        values[k] = f(&points[k]);
    }
    values
}

type BatchFn = Box<dyn Fn(&[MultiIndex]) -> Vec<f64>>;

/// The batch callbacks that must all agree with `f` bit for bit.
fn batch_variants(f: fn(&MultiIndex) -> f64) -> Vec<(String, BatchFn)> {
    let mut variants: Vec<(String, BatchFn)> = vec![
        (
            "serial".to_string(),
            Box::new(move |points| points.iter().map(f).collect()),
        ),
        (
            "reversed".to_string(),
            Box::new(move |points| evaluate_reversed(&f, points)),
        ),
    ];
    for lanes in [2, 3, 4] {
        variants.push((
            format!("{lanes} lanes"),
            Box::new(move |points| evaluate_in_lanes(&f, points, lanes)),
        ));
    }
    variants
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

// ---------------------------------------------------------------------------
// Finder level: equality and exact scans
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum Target {
    Separable,
    Spike,
    /// Zero except at the all-last corner, where the retained pairs sit.
    Corner,
}

fn corner(dims: &[usize]) -> MultiIndex {
    dims.iter().map(|&d| d - 1).collect()
}

fn target<T: TestScalar>(kind: Target, dims: &[usize], p: &[usize]) -> T {
    match kind {
        Target::Separable => {
            let re: f64 = p.iter().map(|&i| 1.0 + 0.3 * i as f64).product();
            T::make(re, 0.25 * re.sqrt())
        }
        Target::Spike => {
            let smooth: f64 = 0.01 * p.iter().map(|&i| 1.0 + 0.1 * i as f64).product::<f64>();
            let spike = p.iter().zip(dims).all(|(&i, &d)| i == d / 2);
            T::make(smooth + if spike { 10.0 } else { 0.0 }, 0.5 * smooth)
        }
        Target::Corner => {
            if p == corner(dims).as_slice() {
                T::make(2.0, 1.0)
            } else {
                T::make(0.0, 0.0)
            }
        }
    }
}

/// A zero train on `dims`, with the corner as the retained pivot pair of every
/// bond.
fn search_input<T: TestScalar>(dims: &[usize]) -> GlobalPivotSearchInput<T> {
    let c = corner(dims);
    let n = dims.len();
    GlobalPivotSearchInput {
        local_dims: dims.to_vec(),
        current_tt: SimpleTensorTrain::constant(dims, T::make(0.0, 0.0)),
        max_sample_value: 1.0,
        i_set: (0..n).map(|s| vec![c[..s].to_vec()]).collect(),
        j_set: (0..n).map(|s| vec![c[s + 1..].to_vec()]).collect(),
    }
}

/// Every batch is non-empty and is a walk start (one point) or one coordinate
/// scan: `dims[s] - 1` points that agree everywhere except at site `s`.
fn assert_starts_or_scans(batches: &[Vec<MultiIndex>], dims: &[usize]) {
    assert!(!batches.is_empty());
    for batch in batches {
        assert!(!batch.is_empty(), "empty batch");
        if batch.len() == 1 {
            continue;
        }
        let varying: Vec<usize> = (0..dims.len())
            .filter(|&site| batch.iter().any(|p| p[site] != batch[0][site]))
            .collect();
        assert_eq!(varying.len(), 1, "scan varies at one site: {batch:?}");
        assert_eq!(batch.len(), dims[varying[0]] - 1, "{batch:?}");
    }
}

/// Runs both finder entries on one case and checks equality of the results,
/// the stream position, and the exact scans. Returns the batches.
fn check_case<T: TestScalar>(
    kind: Target,
    dims: &[usize],
    seed: u64,
    abs_tol: f64,
) -> Vec<Vec<MultiIndex>> {
    let finder = DefaultGlobalPivotFinder::new(4, 4, 10.0);
    let input = search_input::<T>(dims);
    let value = |p: &[usize]| target::<T>(kind, dims, p);

    let point_log = RefCell::new(Vec::<MultiIndex>::new());
    let mut point_rng = ChaCha8Rng::seed_from_u64(seed);
    let point = finder
        .find_global_pivots(
            &input,
            &|p: &MultiIndex| {
                point_log.borrow_mut().push(p.clone());
                value(p)
            },
            abs_tol,
            &mut point_rng,
        )
        .unwrap();

    let batch_log = RefCell::new(Vec::<Vec<MultiIndex>>::new());
    let mut batch_rng = ChaCha8Rng::seed_from_u64(seed);
    let batched = finder
        .find_global_pivots_batched(
            &input,
            &|_: &MultiIndex| -> T { panic!("the batched search must not call the point target") },
            &|points: &[MultiIndex]| -> Vec<T> {
                batch_log.borrow_mut().push(points.to_vec());
                points.iter().map(|p| value(p)).collect()
            },
            abs_tol,
            &mut batch_rng,
        )
        .unwrap();

    let context = format!("{kind:?} {dims:?} seed {seed} tol {abs_tol}");
    assert_eq!(batched.pivots, point.pivots, "{context}");
    assert_eq!(
        batched.max_sampled_error.to_bits(),
        point.max_sampled_error.to_bits(),
        "{context}"
    );
    assert_eq!(batch_rng.next_u64(), point_rng.next_u64(), "{context}");

    let batches = batch_log.into_inner();
    assert_eq!(batches.concat(), point_log.into_inner(), "{context}");
    assert_starts_or_scans(&batches, dims);
    batches
}

/// The one-point batch of each retained pivot pair of `input`.
fn retained_starts<T: TestScalar>(input: &GlobalPivotSearchInput<T>) -> Vec<MultiIndex> {
    let n = input.local_dims.len();
    (0..n - 1)
        .map(|bond| {
            let left = input.i_set[bond + 1].last().unwrap();
            let right = input.j_set[bond].last().unwrap();
            left.iter().chain(right).copied().collect()
        })
        .collect()
}

/// Whether the retained-pair walks run on this case: they do iff no random
/// walk (the same starts, without index sets) measures a residual above
/// `abs_tol`.
fn retained_walks_run<T: TestScalar>(
    kind: Target,
    dims: &[usize],
    seed: u64,
    abs_tol: f64,
) -> bool {
    let mut input = search_input::<T>(dims);
    input.i_set.clear();
    input.j_set.clear();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let random_only = DefaultGlobalPivotFinder::new(4, 4, 10.0)
        .find_global_pivots(
            &input,
            &|p: &MultiIndex| target::<T>(kind, dims, p),
            abs_tol,
            &mut rng,
        )
        .unwrap();
    random_only.max_sampled_error <= abs_tol
}

fn finder_equality<T: TestScalar>() {
    let all_dims: [Vec<usize>; 4] = [
        vec![2; 10],
        vec![10, 10, 10],
        vec![2, 5, 3, 7, 2],
        // Size-one sites have nothing to scan, so no empty batch may appear.
        vec![3, 1, 4, 1, 2],
    ];
    let mut retained_cases = 0;
    for kind in [Target::Separable, Target::Spike, Target::Corner] {
        for dims in &all_dims {
            let starts = retained_starts(&search_input::<T>(dims));
            for seed in [1, 2, 3] {
                // Zero, a middle value, and one above every residual.
                for abs_tol in [0.0, 0.3, 1.0e3] {
                    let batches = check_case::<T>(kind, dims, seed, abs_tol);
                    if matches!(kind, Target::Corner)
                        && retained_walks_run::<T>(kind, dims, seed, abs_tol)
                    {
                        // Each retained-pair walk starts with a one-point
                        // batch at its pair.
                        retained_cases += 1;
                        for start in &starts {
                            assert!(
                                batches.iter().any(|b| b.len() == 1 && &b[0] == start),
                                "{dims:?} seed {seed} tol {abs_tol}: no retained start {start:?}"
                            );
                        }
                    }
                }
            }
        }
    }
    // The corner target on the larger grids leaves the random walks on the
    // zero region, so the retained-pair walks are exercised many times.
    assert!(retained_cases >= 20, "{retained_cases}");
}

#[test]
fn batched_search_equals_point_search_f64() {
    finder_equality::<f64>();
}

#[test]
fn batched_search_equals_point_search_c64() {
    finder_equality::<Complex64>();
}

// ---------------------------------------------------------------------------
// Unchanged default
// ---------------------------------------------------------------------------

#[test]
fn a_point_only_finder_reaches_the_default_which_ignores_the_batch() {
    let dims = [4, 4];
    let input = search_input::<f64>(&dims);
    let f = |p: &MultiIndex| (p[0] + p[1]) as f64;
    let finder = PointOnlyFinder(DefaultGlobalPivotFinder::new(3, 3, 10.0));

    let mut batched_rng = ChaCha8Rng::seed_from_u64(5);
    let batched = finder
        .find_global_pivots_batched(
            &input,
            &f,
            &|_: &[MultiIndex]| -> Vec<f64> { panic!("the default must not call `batched`") },
            0.5,
            &mut batched_rng,
        )
        .unwrap();
    let mut point_rng = ChaCha8Rng::seed_from_u64(5);
    let point = finder
        .find_global_pivots(&input, &f, 0.5, &mut point_rng)
        .unwrap();
    assert_eq!(batched, point);
    assert_eq!(batched.pivots, vec![vec![3, 3]; 3]);
    assert_eq!(batched.max_sampled_error, 6.0);
    assert_eq!(batched_rng.next_u64(), point_rng.next_u64());
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Supplies the all-zero starting point through the RNG-only search interface.
struct ZeroStream;
impl RngCore for ZeroStream {
    fn next_u32(&mut self) -> u32 {
        0
    }
    fn next_u64(&mut self) -> u64 {
        0
    }
    fn fill_bytes(&mut self, dest: &mut [u8]) {
        dest.fill(0);
    }
}

fn operation_message(error: TCIError) -> String {
    match error {
        TCIError::InvalidOperation { message } => message,
        other => panic!("expected InvalidOperation, got {other:?}"),
    }
}

#[test]
fn a_non_finite_residual_inside_a_scan_fails_alike_on_both_paths() {
    let input = search_input::<f64>(&[4, 4]);
    let finder = DefaultGlobalPivotFinder::new(1, 1, 10.0);
    // The walk starts at [0, 0]; its first scan visits [1, 0], [2, 0], [3, 0].
    let f = |p: &MultiIndex| {
        if p == &vec![2, 0] {
            f64::NAN
        } else {
            1.0
        }
    };

    let point_calls = RefCell::new(Vec::<MultiIndex>::new());
    let point_error = finder
        .find_global_pivots(
            &input,
            &|p: &MultiIndex| {
                point_calls.borrow_mut().push(p.clone());
                f(p)
            },
            0.5,
            &mut ZeroStream,
        )
        .unwrap_err();

    let batches = RefCell::new(Vec::<Vec<MultiIndex>>::new());
    let batched_error = finder
        .find_global_pivots_batched(
            &input,
            &|_: &MultiIndex| -> f64 { panic!("the batched search must not call `f`") },
            &|points: &[MultiIndex]| -> Vec<f64> {
                batches.borrow_mut().push(points.to_vec());
                points.iter().map(f).collect()
            },
            0.5,
            &mut ZeroStream,
        )
        .unwrap_err();

    let message = operation_message(point_error);
    assert_eq!(message, "non-finite global pivot residual at [2, 0]");
    assert_eq!(operation_message(batched_error), message);
    // The point path stops at the NaN; the point after it is never evaluated.
    assert_eq!(
        point_calls.into_inner(),
        vec![vec![0, 0], vec![1, 0], vec![2, 0]]
    );
    // The batched callback received the whole scan before the abort.
    assert_eq!(
        batches.into_inner(),
        vec![vec![vec![0, 0]], vec![vec![1, 0], vec![2, 0], vec![3, 0]]]
    );
}

#[test]
fn a_batch_of_the_wrong_length_is_an_error_not_a_panic() {
    let input = search_input::<f64>(&[4, 4]);
    let finder = DefaultGlobalPivotFinder::new(1, 1, 10.0);
    let f = |p: &MultiIndex| (p[0] + p[1]) as f64;
    // (values returned for a batch of `len`, message). The first batch is the
    // one-point start; the scan that follows has three points.
    type Resize = fn(usize) -> usize;
    let cases: [(Resize, &str); 3] = [
        (
            |len| len - 1,
            "batch callback returned 0 values for 1 requested entries",
        ),
        (
            |len| len + 1,
            "batch callback returned 2 values for 1 requested entries",
        ),
        (
            // Correct for the start, one short for the scan.
            |len| if len == 1 { 1 } else { len - 1 },
            "batch callback returned 2 values for 3 requested entries",
        ),
    ];
    for (resize, expected) in cases {
        let error = finder
            .find_global_pivots_batched(
                &input,
                &f,
                &|points: &[MultiIndex]| -> Vec<f64> {
                    let mut values: Vec<f64> = points.iter().map(f).collect();
                    values.resize(resize(points.len()), 0.0);
                    values
                },
                0.5,
                &mut ZeroStream,
            )
            .unwrap_err();
        assert_eq!(operation_message(error), expected);
    }
}

// ---------------------------------------------------------------------------
// Optimizer, scalar entry
// ---------------------------------------------------------------------------

/// Rank above two with a weak coupling, on a binary chain.
fn chain_target(index: &MultiIndex) -> f64 {
    let a: f64 = index.iter().map(|&i| 1.0 + 0.3 * i as f64).product();
    let b: f64 = index.iter().map(|&i| 1.0 / (1.0 + i as f64)).product();
    let c: f64 = index
        .iter()
        .map(|&i| (0.7 * i as f64).sin() + 1.5)
        .product();
    a + b + 0.01 * c
}

const CHAIN_SITES: usize = 10;

#[derive(Debug, PartialEq)]
struct ScalarRun {
    ranks: Vec<usize>,
    errors: Vec<u64>,
    cleanup_error: Option<u64>,
    train: Vec<u64>,
    next_draw: u64,
}

fn scalar_options() -> TCI2Options {
    TCI2Options {
        tolerance: 1e-9,
        ..TCI2Options::default()
    }
}

fn scalar_run<G, B>(finder: G, batched: Option<B>) -> (ScalarRun, TCI2OptimizationResult<f64>)
where
    G: GlobalPivotFinder,
    B: Fn(&[MultiIndex]) -> Vec<f64>,
{
    let mut tci = TensorCI2::<f64>::new(vec![2; CHAIN_SITES]).unwrap();
    tci.add_global_pivots(&[vec![0; CHAIN_SITES]]).unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(17);
    let result = optimize_with_finder_with_rng(
        tci,
        chain_target,
        batched,
        scalar_options(),
        finder,
        &mut rng,
    )
    .unwrap();
    let (train, _) = result.tci.to_tensor_train().unwrap().full_tensor().unwrap();
    let run = ScalarRun {
        ranks: result.ranks.clone(),
        errors: bits(&result.errors),
        cleanup_error: result.cleanup_error.map(f64::to_bits),
        train: bits(&train),
        next_draw: rng.next_u64(),
    };
    (run, result)
}

fn default_finder() -> DefaultGlobalPivotFinder {
    let options = scalar_options();
    DefaultGlobalPivotFinder::new(
        options.nsearch,
        options.max_nglobal_pivot,
        options.tol_margin_global_search,
    )
}

#[test]
fn scalar_entry_is_invariant_under_the_batch_evaluation_order_and_threads() {
    // Today's behaviour with the same callback: the finder reaches the provided
    // default and never sees the batches.
    let serial: BatchFn = Box::new(|points| points.iter().map(chain_target).collect());
    let (reference, result) = scalar_run(PointOnlyFinder(default_finder()), Some(serial));
    // The run is a real one: it needs more than one sweep and a higher rank.
    assert!(result.errors.len() > 1);
    assert!(reference.ranks.iter().any(|&rank| rank >= 3));
    assert!(reference.cleanup_error.is_some());

    for (name, batched) in batch_variants(chain_target) {
        let (run, _) = scalar_run(default_finder(), Some(batched));
        assert_eq!(run, reference, "{name}");
    }
    // No batch callback: the point entry, unchanged.
    let (run, _) = scalar_run(default_finder(), None::<BatchFn>);
    assert_eq!(run, reference, "no batch callback");
}

// ---------------------------------------------------------------------------
// Cleanup search
// ---------------------------------------------------------------------------

#[derive(Default)]
struct CallCounts {
    point: Cell<usize>,
    batched: Cell<usize>,
}

/// Counts which entry each search call went through.
struct SpyFinder {
    inner: DefaultGlobalPivotFinder,
    counts: Rc<CallCounts>,
}

impl GlobalPivotFinder for SpyFinder {
    fn find_global_pivots<T, F>(
        &self,
        input: &GlobalPivotSearchInput<T>,
        f: &F,
        abs_tol: f64,
        rng: &mut dyn RngCore,
    ) -> Result<GlobalPivotSearchResult, TCIError>
    where
        T: Scalar + TTScalar,
        F: Fn(&MultiIndex) -> T,
    {
        self.counts.point.set(self.counts.point.get() + 1);
        self.inner.find_global_pivots(input, f, abs_tol, rng)
    }

    fn find_global_pivots_batched<T, F, B>(
        &self,
        input: &GlobalPivotSearchInput<T>,
        f: &F,
        batched: &B,
        abs_tol: f64,
        rng: &mut dyn RngCore,
    ) -> Result<GlobalPivotSearchResult, TCIError>
    where
        T: Scalar + TTScalar,
        F: Fn(&MultiIndex) -> T,
        B: Fn(&[MultiIndex]) -> Vec<T>,
    {
        self.counts.batched.set(self.counts.batched.get() + 1);
        self.inner
            .find_global_pivots_batched(input, f, batched, abs_tol, rng)
    }
}

#[test]
fn every_search_including_the_cleanup_one_takes_the_entry_the_caller_chose() {
    for report_cleanup_error in [true, false] {
        let extra = usize::from(report_cleanup_error);
        for supply_batch in [true, false] {
            let counts = Rc::new(CallCounts::default());
            let finder = SpyFinder {
                inner: default_finder(),
                counts: Rc::clone(&counts),
            };
            let mut tci = TensorCI2::<f64>::new(vec![2; 6]).unwrap();
            tci.add_global_pivots(&[vec![0; 6]]).unwrap();
            let options = TCI2Options {
                report_cleanup_error,
                ..scalar_options()
            };
            let batched: Option<BatchFn> = supply_batch.then(|| {
                Box::new(|points: &[MultiIndex]| points.iter().map(chain_target).collect())
                    as BatchFn
            });
            let mut rng = ChaCha8Rng::seed_from_u64(3);
            let result = optimize_with_finder_with_rng(
                tci,
                chain_target,
                batched,
                options,
                finder,
                &mut rng,
            )
            .unwrap();
            assert_eq!(result.cleanup_error.is_some(), report_cleanup_error);
            // One search per sweep, plus the cleanup one when it is reported.
            let searches = result.errors.len() + extra;
            let (point, batched) = (counts.point.get(), counts.batched.get());
            if supply_batch {
                assert_eq!((point, batched), (0, searches));
            } else {
                assert_eq!((point, batched), (searches, 0));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Matrix entry
// ---------------------------------------------------------------------------

const MATRIX_SHAPE: MatrixShape = MatrixShape { rows: 2, cols: 3 };

fn matrix_value(x: &[usize], i: usize, j: usize) -> f64 {
    let s: f64 = x.iter().map(|&c| 1.0 + 0.5 * c as f64).sum();
    let t: f64 = x.iter().map(|&c| 1.0 / (1.0 + c as f64)).product();
    (1 + i + 2 * j) as f64 * s + (1 + i) as f64 * t
}

/// Fills the point batch over `lanes` scoped threads, one chunk of points and
/// of the output each.
fn fill_in_lanes(points: &[MultiIndex], out: &mut [f64], lanes: usize) {
    let block = MATRIX_SHAPE.rows * MATRIX_SHAPE.cols;
    let chunk = points.len().div_ceil(lanes).max(1);
    std::thread::scope(|scope| {
        for (part, out_part) in points.chunks(chunk).zip(out.chunks_mut(chunk * block)) {
            scope.spawn(move || {
                for (p, x) in part.iter().enumerate() {
                    for j in 0..MATRIX_SHAPE.cols {
                        for i in 0..MATRIX_SHAPE.rows {
                            out_part[p * block + i + MATRIX_SHAPE.rows * j] = matrix_value(x, i, j);
                        }
                    }
                }
            });
        }
    });
}

fn matrix_fit(lanes: usize) -> MatrixTCI2Result<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(5);
    crossinterpolate2_matrix_with_rng::<f64, _, _>(
        move |points: &[MultiIndex], out: &mut [f64]| fill_in_lanes(points, out, lanes),
        MATRIX_SHAPE,
        vec![6, 6, 6, 6],
        vec![],
        TCI2Options {
            tolerance: 1e-10,
            ..TCI2Options::default()
        },
        &mut rng,
    )
    .unwrap()
}

#[test]
fn matrix_entry_is_invariant_under_the_source_lanes() {
    let reference = matrix_fit(1);
    assert!(reference.result.ranks.iter().any(|&rank| rank >= 2));
    assert!(reference.sampling_stats().source_points > 0);
    let train = |fit: &MatrixTCI2Result<f64>| {
        let (values, _) = fit
            .result
            .tci
            .to_tensor_train()
            .unwrap()
            .full_tensor()
            .unwrap();
        bits(&values)
    };
    for lanes in [2, 3, 4] {
        let fit = matrix_fit(lanes);
        assert_eq!(fit.result.ranks, reference.result.ranks, "{lanes} lanes");
        assert_eq!(
            bits(&fit.result.errors),
            bits(&reference.result.errors),
            "{lanes} lanes"
        );
        assert_eq!(train(&fit), train(&reference), "{lanes} lanes");
        assert_eq!(
            fit.sampling_stats(),
            reference.sampling_stats(),
            "{lanes} lanes"
        );
    }
}
