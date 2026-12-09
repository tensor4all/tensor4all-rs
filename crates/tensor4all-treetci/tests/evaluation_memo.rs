use anyhow::Result;
use num_complex::{Complex32, Complex64};
use tensor4all_core::{CommonScalar, IdxTensor, MatrixLuciScalar, Scalar, TensorElement};
use tensor4all_tensorbackend::FullPivLuScalar;
use tensor4all_treetci::{
    crossinterpolate2, AllEdges, DefaultProposer, GlobalIndexBatch, TreeTciEdge, TreeTciGraph,
    TreeTciOptions,
};

fn memo_parity<T>()
where
    T: FullPivLuScalar
        + CommonScalar
        + MatrixLuciScalar
        + TensorElement
        + tensor4all_treetci::globalpivot::ScalarParts
        + Scalar
        + PartialEq
        + std::fmt::Debug,
{
    for (dims, edges) in [
        (
            vec![2; 4],
            vec![
                TreeTciEdge::new(0, 1),
                TreeTciEdge::new(1, 2),
                TreeTciEdge::new(2, 3),
            ],
        ),
        (
            vec![1, 2, 2, 2],
            vec![
                TreeTciEdge::new(0, 1),
                TreeTciEdge::new(0, 2),
                TreeTciEdge::new(0, 3),
            ],
        ),
    ] {
        let mut reference = None;
        // One table of 4 buckets of (u64 key, T value) pairs, padding included:
        // it holds three entries,
        // so a run that evaluates more points evicts.
        let evicting = 4 * (std::mem::size_of::<(u64, T)>() + 1) + 16;
        for limit in [None, Some(0), Some(16), Some(evicting), Some(1024)] {
            let mut evaluated = 0;
            let evaluate = |batch: GlobalIndexBatch<'_>| -> Result<Vec<T>> {
                evaluated += batch.n_points(); // FnMut, no RefCell wrapper required.
                Ok(batch
                    .data()
                    .chunks_exact(batch.n_sites())
                    .map(|point| {
                        <T as Scalar>::from_f64(point.iter().map(|&i| (i + 1) as f64).product())
                    })
                    .collect())
            };
            let result = crossinterpolate2::<T, _, _, _, _>(
                evaluate,
                dims.clone(),
                TreeTciGraph::new(dims.len(), &edges).unwrap(),
                vec![vec![0; dims.len()]],
                TreeTciOptions {
                    evaluation_cache_bytes: limit,
                    seed: Some(4),
                    tolerance: <T as Scalar>::epsilon() * 100.0,
                    ..Default::default()
                },
                None,
                &DefaultProposer,
                &mut (),
            )
            .unwrap();
            assert_eq!(result.evaluation.evaluated_points, evaluated);
            assert_eq!(result.evaluation.retained_byte_limit, limit);
            assert!(result.evaluation.requested_points >= evaluated);
            if let Some(limit) = limit {
                assert!(result.evaluation.retained_bytes <= limit);
                // Every evaluated value is retained, evicted later, or refused.
                let e = &result.evaluation;
                assert_eq!(
                    e.evaluated_points,
                    e.cached_entries + e.evicted_entries + e.dropped_inserts,
                    "limit {limit}"
                );
                if limit == evicting {
                    assert!(e.evicted_entries > 0, "limit {limit}: no eviction");
                }
                if limit == 1024 {
                    assert!(result.evaluation.cache_hits > 0);
                    assert!(evaluated < result.evaluation.requested_points);
                    assert_eq!(result.evaluation.cached_entries, evaluated);
                }
            } else {
                assert_eq!(result.evaluation.requested_points, evaluated);
                assert_eq!(result.evaluation.cached_entries, 0);
            }
            let dense = result.treetn.contract_to_tensor().unwrap();
            let values = dense.to_vec::<T>().unwrap();
            // Product fixture is invariant to physical-axis order; unit axes
            // contribute exactly one. Materialize once and compare by tensor subtraction.
            let expected = (0..values.len())
                .map(|mut linear| {
                    let mut value = 1.0;
                    for dim in dense.dims() {
                        value *= (linear % dim + 1) as f64;
                        linear /= dim;
                    }
                    <T as Scalar>::from_f64(value)
                })
                .collect::<Vec<_>>();
            let expected = IdxTensor::from_dense(dense.indices().to_vec(), expected).unwrap();
            assert!(
                dense.sub(&expected).unwrap().maxabs().unwrap() < <T as Scalar>::epsilon() * 1600.0
            );
            let fingerprint = (values, result.ranks, result.errors, result.termination);
            if let Some(reference) = &reference {
                assert_eq!(&fingerprint, reference);
            } else {
                reference = Some(fingerprint);
            }
        }
    }
}

#[test]
fn optional_memo_matches_uncached_runs_for_every_scalar_kind() {
    memo_parity::<f32>();
    memo_parity::<f64>();
    memo_parity::<Complex32>();
    memo_parity::<Complex64>();
}

#[test]
fn public_materialization_crosses_default_chunk_boundary() {
    use tensor4all_treetci::{to_treetn, TreeTCI2};
    let mut state =
        TreeTCI2::<f64>::new(vec![65_539, 1], TreeTciGraph::linear_chain(2).unwrap()).unwrap();
    state.add_global_pivots(&[vec![0, 0]]).unwrap();
    let sizes = std::cell::RefCell::new(Vec::new());
    let tn = to_treetn(
        &state,
        |batch| {
            sizes.borrow_mut().push(batch.n_points());
            Ok(batch
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| p[0] as f64 + 0.25)
                .collect())
        },
        None,
    )
    .unwrap();
    assert_eq!(*sizes.borrow(), vec![65_536, 3, 1, 1]);
    let dense = tn.contract_to_tensor().unwrap();
    let expected = IdxTensor::from_dense(
        dense.indices().to_vec(),
        (0..65_539).map(|i| i as f64 + 0.25).collect(),
    )
    .unwrap();
    assert_eq!(dense.sub(&expected).unwrap().maxabs().unwrap(), 0.0);
}

#[test]
fn public_edge_updates_cross_default_chunk_boundary_in_column_major_order() {
    use tensor4all_treetci::{optimize_default, TreeTCI2};
    let mut state =
        TreeTCI2::<f64>::new(vec![257, 257], TreeTciGraph::linear_chain(2).unwrap()).unwrap();
    state.add_global_pivots(&[vec![0, 0]]).unwrap();
    state.set_max_sample_value(1.0);
    let mut calls = Vec::new();
    optimize_default(
        &mut state,
        |batch: GlobalIndexBatch<'_>| {
            // Each candidate matrix is column-major: site zero varies first.
            if batch.n_points() > 257 {
                calls.push(batch.data().to_vec());
            }
            Ok(batch
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| (p[0] + 1) as f64 * (p[1] + 1) as f64)
                .collect())
        },
        &TreeTciOptions {
            max_iter: 1,
            enable_global_pivots: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(calls.len(), 4); // Two half-sweeps, each with two chunks.
    for chunks in calls.as_chunks::<2>().0.iter() {
        assert_eq!(chunks[0].len(), 2 * 65_536);
        assert_eq!(chunks[1].len(), 2 * (257 * 257 - 65_536));
        let points = chunks.concat();
        for (position, point) in points.as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(*point, [position % 257, position / 257]);
        }
    }
    assert_eq!(state.max_bond_dim(), 1);
}

#[test]
fn continued_optimization_and_caller_rng_each_own_a_fresh_cache() {
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use tensor4all_treetci::{optimize_with_proposer, optimize_with_proposer_with_rng, TreeTCI2};
    let mut state =
        TreeTCI2::<f64>::new(vec![2, 2], TreeTciGraph::linear_chain(2).unwrap()).unwrap();
    state.add_global_pivots(&[vec![0, 0]]).unwrap();
    state.set_max_sample_value(2.0);
    let options = TreeTciOptions {
        evaluation_cache_bytes: Some(1024),
        max_iter: 1,
        ..Default::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    for seeded in [true, false] {
        let mut points = 0;
        let evaluate = |batch: GlobalIndexBatch<'_>| {
            points += batch.n_points();
            Ok(vec![2.0; batch.n_points()])
        };
        let result = if seeded {
            optimize_with_proposer(
                &mut state,
                evaluate,
                &options,
                &DefaultProposer,
                &AllEdges,
                &mut (),
            )
        } else {
            optimize_with_proposer_with_rng(
                &mut state,
                evaluate,
                &options,
                &DefaultProposer,
                &mut (),
                &mut rng,
            )
        }
        .unwrap();
        assert_eq!(points, 4);
        assert_eq!(result.evaluation.evaluated_points, points);
        assert_eq!(result.evaluation.cached_entries, 4);
        assert!(result.evaluation.cache_hits > 0);
    }
}

#[test]
fn memo_accepts_a_borrowed_mutable_tree_evaluator() {
    use tensor4all_core::ColMajorArrayRef;
    use tensor4all_treetn::TreeTNCachedEvaluator;
    let graph = TreeTciGraph::linear_chain(2).unwrap();
    let source = crossinterpolate2::<f64, _, _, _, _>(
        |batch| {
            Ok::<_, anyhow::Error>(
                batch
                    .data()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|p| 2.0 * (p[0] + 1) as f64 * (p[1] + 1) as f64)
                    .collect(),
            )
        },
        vec![2, 2],
        graph.clone(),
        vec![vec![0, 0]],
        TreeTciOptions {
            seed: Some(0),
            ..Default::default()
        },
        None,
        &DefaultProposer,
        &mut (),
    )
    .unwrap()
    .treetn;
    let indices = (0..2)
        .map(|site| {
            source
                .tensor(source.node_index(&site).unwrap())
                .unwrap()
                .indices()[0]
                .clone()
        })
        .collect::<Vec<_>>();
    let mut oracle =
        TreeTNCachedEvaluator::<usize>::new(&source, &indices, Default::default()).unwrap();
    let result = crossinterpolate2::<f64, _, _, _, _>(
        |batch: GlobalIndexBatch<'_>| -> anyhow::Result<Vec<f64>> {
            let shape = [batch.n_sites(), batch.n_points()];
            Ok(oracle
                .evaluate_batched(ColMajorArrayRef::new(batch.data(), &shape)?)?
                .iter()
                .map(|v| v.real())
                .collect())
        },
        vec![2, 2],
        graph,
        vec![vec![0, 0]],
        TreeTciOptions {
            evaluation_cache_bytes: Some(1024),
            seed: Some(0),
            ..Default::default()
        },
        None,
        &DefaultProposer,
        &mut (),
    )
    .unwrap();
    assert_eq!(result.evaluation.evaluated_points, 4);
    let dense = result.treetn.contract_to_tensor().unwrap();
    let expected =
        IdxTensor::from_dense(dense.indices().to_vec(), vec![2.0, 4.0, 4.0, 8.0]).unwrap();
    assert!(dense.sub(&expected).unwrap().maxabs().unwrap() < 1e-12);
}

#[test]
fn memo_rejects_index_spaces_wider_than_its_side_keys() {
    // 129 binary sites need 129 bits, so the memo cache selects a 256-bit key,
    // which has no side-key support. The run fails at setup instead of silently
    // falling back to whole-point lookups.
    let error = crossinterpolate2::<f64, _, _, _, _>(
        |batch: GlobalIndexBatch<'_>| Ok::<_, anyhow::Error>(vec![1.0; batch.n_points()]),
        vec![2; 129],
        TreeTciGraph::linear_chain(129).unwrap(),
        vec![vec![0; 129]],
        TreeTciOptions {
            evaluation_cache_bytes: Some(1024),
            seed: Some(0),
            ..Default::default()
        },
        None,
        &DefaultProposer,
        &mut (),
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("no side-key support"),
        "unexpected error: {error}"
    );

    // Without memoization the same run is untouched by the keyed path.
    let result = crossinterpolate2::<f64, _, _, _, _>(
        |batch: GlobalIndexBatch<'_>| Ok::<_, anyhow::Error>(vec![1.0; batch.n_points()]),
        vec![2; 129],
        TreeTciGraph::linear_chain(129).unwrap(),
        vec![vec![0; 129]],
        TreeTciOptions {
            max_iter: 1,
            seed: Some(0),
            ..Default::default()
        },
        None,
        &DefaultProposer,
        &mut (),
    );
    assert!(result.is_ok(), "{result:?}");
}

fn comb_graph() -> TreeTciGraph {
    TreeTciGraph::new(
        7,
        &[
            TreeTciEdge::new(0, 1),
            TreeTciEdge::new(1, 2),
            TreeTciEdge::new(0, 3),
            TreeTciEdge::new(3, 4),
            TreeTciEdge::new(0, 5),
            TreeTciEdge::new(5, 6),
        ],
    )
    .unwrap()
}

fn comb_dims() -> Vec<usize> {
    vec![1, 4, 2, 4, 2, 4, 2]
}

fn comb_value<T: Scalar>(point: &[usize], phase: T) -> T {
    let x = point[1] + 4 * point[2];
    let y = point[3] + 4 * point[4];
    let z = point[5] + 4 * point[6];
    let s = (x + y + z) % 8;
    <T as Scalar>::from_f64([2.0, 0.125, 0.5, -0.25, 0.875, 0.375, -0.625, 1.25][s]) * phase
}

fn make_comb_state<T: Scalar>(phase: T) -> tensor4all_treetci::TreeTCI2<T> {
    let mut state = tensor4all_treetci::TreeTCI2::<T>::new(comb_dims(), comb_graph()).unwrap();
    let pivots: Vec<_> = (0..4)
        .flat_map(|x| (0..4).flat_map(move |y| (0..4).map(move |z| vec![0, x, 0, y, 0, z, 0])))
        .collect();
    state.add_global_pivots(&pivots).unwrap();
    state.set_max_sample_value(comb_value(&[0; 7], phase).abs_val());
    state
}

trait ScalarBits: Scalar + TensorElement {
    type Bits: PartialEq + std::fmt::Debug;

    fn to_bits(self) -> Self::Bits;
}

impl ScalarBits for f64 {
    type Bits = u64;

    fn to_bits(self) -> Self::Bits {
        f64::to_bits(self)
    }
}

impl ScalarBits for Complex64 {
    type Bits = (u64, u64);

    fn to_bits(self) -> Self::Bits {
        (self.re.to_bits(), self.im.to_bits())
    }
}

fn make_comb_evaluator<'a, T: Scalar>(
    count: &'a std::cell::Cell<usize>,
    phase: T,
) -> impl Fn(GlobalIndexBatch<'_>) -> Result<Vec<T>> + 'a {
    move |batch: GlobalIndexBatch<'_>| -> Result<Vec<T>> {
        count.set(count.get() + batch.n_points());
        let mut point = [0usize; 7];
        let mut values = Vec::with_capacity(batch.n_points());
        for p in 0..batch.n_points() {
            for (site, slot) in point.iter_mut().enumerate() {
                *slot = batch.get(site, p).unwrap();
            }
            values.push(comb_value(&point, phase));
        }
        Ok(values)
    }
}

/// Build a fixed, scalable probe set of multi-indices for `TreeTN::evaluate`.
///
/// The set is `O(sum(dims) + 32)` and never materializes the full index space:
/// - the origin `[0, ..., 0]` and max corner `[d_0 - 1, ..., d_{n-1} - 1]`;
/// - every single-site coordinate value swept from both corners (exercising every
///   physical slice of every site tensor); and
/// - 32 deterministic multi-branch combinations via SplitMix64 mixing so all
///   branches vary simultaneously (spanning all 8 residue classes `(x + y + z) % 8`
///   of the rank-8 comb fixture, and all 4 points of the 2x2 fixture).
fn fixed_probe_points(dims: &[usize]) -> Vec<Vec<usize>> {
    use std::collections::BTreeSet;

    let mut seen = BTreeSet::new();
    let mut points = Vec::new();
    let mut push = |point: Vec<usize>| {
        if seen.insert(point.clone()) {
            points.push(point);
        }
    };

    let origin = vec![0usize; dims.len()];
    let max_corner: Vec<usize> = dims.iter().map(|&d| d.saturating_sub(1)).collect();
    push(origin.clone());
    push(max_corner.clone());

    for (site, &dim) in dims.iter().enumerate() {
        for coord in 0..dim {
            let mut from_origin = origin.clone();
            from_origin[site] = coord;
            push(from_origin);

            let mut from_max = max_corner.clone();
            from_max[site] = coord;
            push(from_max);
        }
    }

    for k in 0..32u64 {
        let mut h = k.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let point: Vec<usize> = dims
            .iter()
            .enumerate()
            .map(|(site, &dim)| {
                h = h
                    .wrapping_mul(0xbf58_476d_1ce4_e5b9)
                    .wrapping_add((site as u64).wrapping_add(1));
                ((h >> 32) as usize) % dim
            })
            .collect();
        push(point);
    }

    points
}

fn assert_treetn_bit_identical<T: ScalarBits>(
    actual: &tensor4all_treetn::TreeTN<IdxTensor, usize>,
    expected: &tensor4all_treetn::TreeTN<IdxTensor, usize>,
    n_sites: usize,
) {
    use tensor4all_core::{AnyScalar, ColMajorArrayRef, IndexLike, TensorIndex};

    assert!(actual.same_topology(expected), "TreeTN topologies differ");

    let mut actual_site_indices = Vec::with_capacity(n_sites);
    let mut expected_site_indices = Vec::with_capacity(n_sites);
    let mut site_dims = Vec::with_capacity(n_sites);
    for site in 0..n_sites {
        let actual_tensor = actual.tensor(actual.node_index(&site).unwrap()).unwrap();
        let expected_tensor = expected
            .tensor(expected.node_index(&site).unwrap())
            .unwrap();
        assert_eq!(actual_tensor.dims(), expected_tensor.dims(), "site {site}");
        let actual_bits: Vec<T::Bits> = actual_tensor
            .to_vec::<T>()
            .unwrap()
            .into_iter()
            .map(ScalarBits::to_bits)
            .collect();
        let expected_bits: Vec<T::Bits> = expected_tensor
            .to_vec::<T>()
            .unwrap()
            .into_iter()
            .map(ScalarBits::to_bits)
            .collect();
        assert_eq!(actual_bits, expected_bits, "site {site} tensor bits differ");

        let actual_site = actual.node_site_indices(&site).unwrap();
        let expected_site = expected.node_site_indices(&site).unwrap();
        assert_eq!(actual_site.len(), 1, "site {site} expected one site index");
        assert_eq!(
            expected_site.len(),
            1,
            "site {site} expected one site index"
        );
        assert_eq!(actual_site[0].dim(), expected_site[0].dim(), "site {site}");
        site_dims.push(actual_site[0].dim());
        actual_site_indices.push(actual_site[0].clone());
        expected_site_indices.push(expected_site[0].clone());
    }

    // Scalable bit-identical check on the fixed multi-index probe set: because
    // both networks share identical topology and bit-identical site tensors,
    // TreeTN::evaluate executes identical scalar contractions and matches bit-for-bit.
    let probes = fixed_probe_points(&site_dims);
    let mut probe_data = Vec::with_capacity(n_sites * probes.len());
    for point in &probes {
        probe_data.extend_from_slice(point);
    }
    let probe_shape = [n_sites, probes.len()];
    let probe_array = ColMajorArrayRef::new(&probe_data, &probe_shape).unwrap();
    let actual_eval_bits: Vec<(u64, u64)> = actual
        .evaluate(&actual_site_indices, probe_array)
        .unwrap()
        .into_iter()
        .map(|v| (v.real().to_bits(), v.imag().to_bits()))
        .collect();
    let expected_eval_bits: Vec<(u64, u64)> = expected
        .evaluate(&expected_site_indices, probe_array)
        .unwrap()
        .into_iter()
        .map(|v| (v.real().to_bits(), v.imag().to_bits()))
        .collect();
    assert_eq!(
        actual_eval_bits, expected_eval_bits,
        "TreeTN::evaluate bits differ on fixed probe set"
    );

    // Scalable global check via uncompressed direct-sum difference and TN norm.
    // TreeTN::norm canonicalizes the direct-sum network via floating-point QR,
    // so cancellation can leave O(eps) rounding noise rather than exact 0.0.
    let expected_aligned = expected
        .replace_indices(&expected_site_indices, &actual_site_indices)
        .unwrap();
    let mut diff = actual
        .axpby(
            AnyScalar::new_real(1.0),
            &expected_aligned,
            AnyScalar::new_real(-1.0),
        )
        .unwrap();
    let diff_norm = diff.norm().unwrap();
    let mut reference = expected.clone();
    let ref_norm = reference.norm().unwrap();
    let rel_err = if ref_norm > 0.0 {
        diff_norm / ref_norm
    } else {
        diff_norm
    };
    assert!(
        rel_err < 1e-12,
        "TreeTN direct-sum residual too large: diff.norm() / reference.norm() = {rel_err:e} (diff_norm = {diff_norm:e}, ref_norm = {ref_norm:e})"
    );
}

/// Relative band around recorded x86_64 Stage-2 request counts on the 7-site
/// comb fixture (`#1690`, same mechanism as `#1447` / `#1452`).
const COMB_STAGE2_REQUESTED_BAND: f64 = 0.05;

/// Relative band around recorded x86_64 Stage-2 evicting-cache miss counts
/// under the 6 KiB budget (`#1690`).
const COMB_STAGE2_EVICTING_BAND: f64 = 0.10;

/// Bytes of the evicting-budget comb fixture (`6 KiB`).
const COMB_TIGHT_BUDGET_BYTES: usize = 6 * 1024;

/// Assert Stage-2 request counts on the 7-site comb fixture (`[1, 4, 2, 4, 2, 4, 2]`).
///
/// Stage 2 reaches exact rank 8 on its first sweep (`ranks = [8, 8, 8]`,
/// `nglobal_pivots = [0, 0, 0]`, `state.max_bond_error() == 0.0`), so its
/// three `find_global_pivots_erased` passes compare `O(1e-16)` contraction
/// readout rounding noise and never cross `abs_tol = 2e-13`. All three search
/// stages therefore run (`8` random + `3` retained + `8` restart walks = `19`
/// walks/iteration, `57` walks total, plus Stage-3 enumeration). Each
/// `floating_zone_walk` sweep evaluates
/// `sum_i (local_dims[i] - 1) = 0 + 3 + 1 + 3 + 1 + 3 + 1 = 12` points and
/// stops on exact `f64` equality `max_error == prev_max_error`
/// (`crates/tensor4all-core/src/floating_zone.rs`), so cross-architecture
/// readout rounding shifts the total request count by an integer multiple of
/// `12` while keeping all fixed Stage-2 contributions (`9816` local + `2760`
/// materialization + `57` initial walk points + Stage-3 enumeration) identical:
/// measured `14_319` on x86_64 Linux vs `14_127` (`-192 = -16 * 12`, `-1.34%`)
/// on aarch64 macOS (run `48165041500`).
fn assert_comb_stage2_requested_points(requested_points: usize, recorded_x86_64: usize) {
    assert_eq!(
        requested_points % 12,
        recorded_x86_64 % 12,
        "Stage-2 request count {requested_points} is not congruent mod 12 to x86_64 \
         baseline {recorded_x86_64} (one floating_zone_walk sweep on [1,4,2,4,2,4,2] is 12 points)"
    );
    let recorded = recorded_x86_64 as f64;
    assert!(
        (requested_points as f64 - recorded).abs() <= COMB_STAGE2_REQUESTED_BAND * recorded,
        "Stage-2 request count {requested_points} outside ±{COMB_STAGE2_REQUESTED_BAND} band \
         around x86_64 baseline {recorded_x86_64}"
    );
}

/// Exact `MemoTable<u64, f64>` accounting under [`COMB_TIGHT_BUDGET_BYTES`].
///
/// `MemoTable` (`crates/tensor4all-core/src/cached_function/memo_table.rs`)
/// accounts `buckets * (size_of::<(u64, f64)>() + 1) + 16 = buckets * 17 + 16`
/// bytes per allocated generation on every 64-bit architecture (`GROUP_WIDTH = 16`
/// is constant). Under `6144` bytes, the two generations alternate between
/// capacities `224` (`256` buckets, `4368` B) and `56` (`64` buckets, `1104` B)
/// because `4368 + 1104 = 5472 <= 6144` while `4368 + 2192 = 6560 > 6144` and
/// `8720 > 6144`. For any `evaluated_points > 280` with `dropped_inserts == 0`,
/// `cached_entries`, `evicted_entries`, and `retained_bytes` are therefore exact
/// deterministic functions of `evaluated_points`.
fn assert_tight_budget_f64_memo_accounting(
    stats: &tensor4all_treetci::TreeTciEvaluationStats,
    evaluated_points: usize,
) {
    fn buckets_for_len(len: usize) -> usize {
        match len {
            0 => 0,
            1..=3 => 4,
            4..=7 => 8,
            8..=14 => 16,
            15..=28 => 32,
            29..=56 => 64,
            57..=112 => 128,
            113..=224 => 256,
            other => panic!("unexpected generation length {other} under 6 KiB f64 budget"),
        }
    }
    fn table_bytes(buckets: usize) -> usize {
        if buckets == 0 {
            0
        } else {
            buckets * (std::mem::size_of::<(u64, f64)>() + 1) + 16
        }
    }

    assert!(
        evaluated_points > 280,
        "expected evicting run with > 280 misses, got {evaluated_points}"
    );
    let q = (evaluated_points - 1) / 280;
    let rem = (evaluated_points - 1) % 280 + 1;
    let (expected_evicted, expected_cached, expected_retained_bytes) = if rem <= 224 {
        (
            (q - 1) * 280 + 224,
            56 + rem,
            table_bytes(64) + table_bytes(buckets_for_len(rem)),
        )
    } else {
        (
            q * 280,
            rem,
            table_bytes(256) + table_bytes(buckets_for_len(rem - 224)),
        )
    };

    assert_eq!(stats.evaluated_points, evaluated_points);
    // Fixture property: `evaluation_cache_bytes` is `Some(6 KiB)` (large enough
    // for individual entries, so `dropped_inserts == 0`), meaning every miss
    // triggers one evaluation. With caching disabled (`None`), `cache_misses` is 0.
    assert_eq!(stats.cache_misses, stats.evaluated_points);
    assert_eq!(
        stats.cache_hits + stats.cache_misses,
        stats.requested_points
    );
    assert_eq!(stats.cached_entries, expected_cached);
    assert_eq!(stats.evicted_entries, expected_evicted);
    assert_eq!(stats.dropped_inserts, 0);
    assert_eq!(stats.retained_byte_limit, Some(COMB_TIGHT_BUDGET_BYTES));
    assert_eq!(stats.retained_bytes, expected_retained_bytes);
    assert!(stats.retained_bytes <= COMB_TIGHT_BUDGET_BYTES);
    assert_eq!(
        stats.evaluated_points,
        stats.cached_entries + stats.evicted_entries + stats.dropped_inserts
    );
}

#[test]
fn continued_memo_eliminates_materialization_and_warm_starts_second_call_f64() {
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use std::cell::Cell;
    use tensor4all_treetci::{
        optimize_with_proposer, optimize_with_proposer_with_rng, to_treetn, TreeTciEvaluationMemo,
        TreeTciTermination,
    };

    for use_rng in [false, true] {
        let capped_opts = TreeTciOptions {
            tolerance: 1e-13,
            max_iter: 12,
            max_bond_dim: Some(4),
            enable_global_pivots: true,
            nsearch: 8,
            seed: Some(7),
            evaluation_cache_bytes: Some(64 * 1024),
            ..Default::default()
        };
        let uncapped_opts = TreeTciOptions {
            max_bond_dim: None,
            ..capped_opts.clone()
        };

        // Standalone path (current behavior): each optimize_* call owns a fresh
        // cache and drops it on return, and to_treetn re-evaluates all pivot tensors.
        let standalone_count = Cell::new(0usize);
        let standalone_eval = make_comb_evaluator(&standalone_count, 1.0_f64);

        let mut standalone_state = make_comb_state(1.0_f64);
        let mut standalone_rng = ChaCha8Rng::seed_from_u64(7);
        let standalone_opt1 = if use_rng {
            optimize_with_proposer_with_rng(
                &mut standalone_state,
                &standalone_eval,
                &capped_opts,
                &DefaultProposer,
                &mut (),
                &mut standalone_rng,
            )
            .unwrap()
        } else {
            optimize_with_proposer(
                &mut standalone_state,
                &standalone_eval,
                &capped_opts,
                &DefaultProposer,
                &AllEdges,
                &mut (),
            )
            .unwrap()
        };
        let standalone_evals_1 = standalone_count.get();
        assert_eq!(
            standalone_opt1.termination,
            TreeTciTermination::MaxBondDimension
        );
        assert_eq!(standalone_state.max_bond_dim(), 4);

        let standalone_opt2 = if use_rng {
            optimize_with_proposer_with_rng(
                &mut standalone_state,
                &standalone_eval,
                &uncapped_opts,
                &DefaultProposer,
                &mut (),
                &mut standalone_rng,
            )
            .unwrap()
        } else {
            optimize_with_proposer(
                &mut standalone_state,
                &standalone_eval,
                &uncapped_opts,
                &DefaultProposer,
                &AllEdges,
                &mut (),
            )
            .unwrap()
        };
        let standalone_evals_2 = standalone_count.get() - standalone_evals_1;
        assert_eq!(standalone_opt2.termination, TreeTciTermination::Converged);
        assert_eq!(standalone_state.max_bond_dim(), 8);

        let standalone_tn_root0 = to_treetn(&standalone_state, &standalone_eval, None).unwrap();
        let standalone_mat_evals_root0 =
            standalone_count.get() - standalone_evals_1 - standalone_evals_2;
        let standalone_tn_root3 = to_treetn(&standalone_state, &standalone_eval, Some(3)).unwrap();
        let standalone_mat_evals_root3 = standalone_count.get()
            - standalone_evals_1
            - standalone_evals_2
            - standalone_mat_evals_root0;

        // Shared caller-owned memo path:
        let mut memo = TreeTciEvaluationMemo::<f64>::new();
        let memo_count = Cell::new(0usize);
        let mut memo_eval = make_comb_evaluator(&memo_count, 1.0_f64);

        let mut memo_state = make_comb_state(1.0_f64);
        let mut memo_rng = ChaCha8Rng::seed_from_u64(7);
        let memo_opt1 = if use_rng {
            memo.optimize_with_proposer_with_rng(
                &mut memo_state,
                &mut memo_eval,
                &capped_opts,
                &DefaultProposer,
                &mut (),
                &mut memo_rng,
            )
            .unwrap()
        } else {
            memo.optimize_with_proposer(
                &mut memo_state,
                &mut memo_eval,
                &capped_opts,
                &DefaultProposer,
                &AllEdges,
                &mut (),
            )
            .unwrap()
        };
        let memo_evals_1 = memo_count.get();

        let memo_opt2 = if use_rng {
            memo.optimize_with_proposer_with_rng(
                &mut memo_state,
                &mut memo_eval,
                &uncapped_opts,
                &DefaultProposer,
                &mut (),
                &mut memo_rng,
            )
            .unwrap()
        } else {
            memo.optimize_with_proposer(
                &mut memo_state,
                &mut memo_eval,
                &uncapped_opts,
                &DefaultProposer,
                &AllEdges,
                &mut (),
            )
            .unwrap()
        };
        let memo_evals_2 = memo_count.get() - memo_evals_1;

        let memo_tn_root0 = memo.to_treetn(&memo_state, &mut memo_eval, None).unwrap();
        let memo_mat_evals_root0 = memo_count.get() - memo_evals_1 - memo_evals_2;
        let memo_tn_root3 = memo
            .to_treetn(&memo_state, &mut memo_eval, Some(3))
            .unwrap();
        let memo_mat_evals_root3 =
            memo_count.get() - memo_evals_1 - memo_evals_2 - memo_mat_evals_root0;

        assert_eq!(standalone_opt1.ranks, vec![4, 4, 4]);
        assert_eq!(standalone_opt1.nglobal_pivots, vec![5, 5, 0]);
        assert_eq!(standalone_opt2.ranks, vec![8, 8, 8]);
        assert_eq!(standalone_opt2.nglobal_pivots, vec![0, 0, 0]);

        assert_eq!(memo_opt1.ranks, standalone_opt1.ranks);
        assert_eq!(
            memo_opt1
                .errors
                .iter()
                .map(|e| e.to_bits())
                .collect::<Vec<_>>(),
            standalone_opt1
                .errors
                .iter()
                .map(|e| e.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(memo_opt1.nglobal_pivots, standalone_opt1.nglobal_pivots);
        assert_eq!(memo_opt1.termination, standalone_opt1.termination);

        assert_eq!(memo_opt2.ranks, standalone_opt2.ranks);
        assert_eq!(
            memo_opt2
                .errors
                .iter()
                .map(|e| e.to_bits())
                .collect::<Vec<_>>(),
            standalone_opt2
                .errors
                .iter()
                .map(|e| e.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(memo_opt2.nglobal_pivots, standalone_opt2.nglobal_pivots);
        assert_eq!(memo_opt2.termination, standalone_opt2.termination);

        // Exact evaluation counts on the fixed 7-site comb fixture (512 grid points).
        // Stage 1 is capped at rank 4 where residuals are O(1) (~1.216 >> early_stop_tol),
        // so every walk stops on sweep 1 and iter 2 skips global search; its 5120 requests
        // and 461 misses are host-independent. Under the non-evicting 64 KiB budget,
        // Stage 2 visits every point of the 512-point grid regardless of Stage-2 walk count
        // (512 standalone misses, 51 new misses in the warm memo), and materialization
        // requests 920 pivot entries (0 misses in the warm memo).
        assert_eq!(standalone_opt1.evaluation.requested_points, 5120);
        assert_eq!(standalone_evals_1, 461);
        assert_eq!(standalone_evals_2, 512);
        assert_eq!(standalone_mat_evals_root0, 920);
        assert_eq!(standalone_mat_evals_root3, 920);

        assert_eq!(memo_evals_1, 461);
        assert_eq!(memo_evals_2, 51);
        assert_eq!(memo_mat_evals_root0, 0);
        assert_eq!(memo_mat_evals_root3, 0);

        assert_treetn_bit_identical::<f64>(&memo_tn_root0, &standalone_tn_root0, 7);
        assert_treetn_bit_identical::<f64>(&memo_tn_root3, &standalone_tn_root3, 7);

        assert_eq!(memo_opt1.evaluation, standalone_opt1.evaluation);
        assert_eq!(
            memo_opt2.evaluation.requested_points,
            standalone_opt2.evaluation.requested_points
        );
        let recorded_stage2_req = if use_rng { 14_283 } else { 14_319 };
        assert_comb_stage2_requested_points(
            standalone_opt2.evaluation.requested_points,
            recorded_stage2_req,
        );
        let expected_requested = standalone_opt1.evaluation.requested_points
            + standalone_opt2.evaluation.requested_points
            + standalone_mat_evals_root0
            + standalone_mat_evals_root3;
        let stats = memo.stats();
        assert_eq!(stats.requested_points, expected_requested);
        assert_eq!(stats.evaluated_points, 512);
        assert_eq!(stats.cache_hits, expected_requested - 512);
        // Fixture property: 64 KiB holds all 512 entries with `dropped_inserts == 0`.
        assert_eq!(stats.cache_misses, 512);
        assert_eq!(stats.cached_entries, 512);
        assert_eq!(stats.evicted_entries, 0);
        assert_eq!(stats.dropped_inserts, 0);
        assert_eq!(stats.retained_bytes, 17_424);
        assert_eq!(stats.retained_byte_limit, Some(64 * 1024));
        assert_eq!(memo_opt1.evaluation.evaluated_points, 461);
        assert_eq!(memo_opt2.evaluation.evaluated_points, 51);
        assert_eq!(
            memo_opt2.evaluation.cache_hits + memo_opt2.evaluation.cache_misses,
            memo_opt2.evaluation.requested_points
        );
    }
}

#[test]
fn continued_memo_matches_standalone_bit_for_bit_for_complex64() {
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use std::cell::Cell;
    use tensor4all_treetci::{
        optimize_with_proposer_with_rng, to_treetn, TreeTciEvaluationMemo, TreeTciTermination,
    };

    let phase = Complex64::new(1.0, -0.25);
    let capped_opts = TreeTciOptions {
        tolerance: 1e-13,
        max_iter: 12,
        max_bond_dim: Some(4),
        enable_global_pivots: true,
        nsearch: 8,
        evaluation_cache_bytes: Some(64 * 1024),
        ..Default::default()
    };
    let uncapped_opts = TreeTciOptions {
        max_bond_dim: None,
        ..capped_opts.clone()
    };

    let standalone_count = Cell::new(0usize);
    let standalone_eval = make_comb_evaluator(&standalone_count, phase);
    let mut standalone_state = make_comb_state(phase);
    let mut standalone_rng = ChaCha8Rng::seed_from_u64(7);
    let s1 = optimize_with_proposer_with_rng(
        &mut standalone_state,
        &standalone_eval,
        &capped_opts,
        &DefaultProposer,
        &mut (),
        &mut standalone_rng,
    )
    .unwrap();
    let s_evals_1 = standalone_count.get();
    let s2 = optimize_with_proposer_with_rng(
        &mut standalone_state,
        &standalone_eval,
        &uncapped_opts,
        &DefaultProposer,
        &mut (),
        &mut standalone_rng,
    )
    .unwrap();
    let s_evals_2 = standalone_count.get() - s_evals_1;
    let standalone_tn = to_treetn(&standalone_state, standalone_eval, None).unwrap();
    let s_mat_evals = standalone_count.get() - s_evals_1 - s_evals_2;
    assert_eq!(s1.termination, TreeTciTermination::MaxBondDimension);
    assert_eq!(s2.termination, TreeTciTermination::Converged);

    let mut memo = TreeTciEvaluationMemo::<Complex64>::new();
    let memo_count = Cell::new(0usize);
    let mut memo_eval = make_comb_evaluator(&memo_count, phase);
    let mut memo_state = make_comb_state(phase);
    let mut memo_rng = ChaCha8Rng::seed_from_u64(7);
    let m1 = memo
        .optimize_with_proposer_with_rng(
            &mut memo_state,
            &mut memo_eval,
            &capped_opts,
            &DefaultProposer,
            &mut (),
            &mut memo_rng,
        )
        .unwrap();
    let m_evals_1 = memo_count.get();
    let m2 = memo
        .optimize_with_proposer_with_rng(
            &mut memo_state,
            &mut memo_eval,
            &uncapped_opts,
            &DefaultProposer,
            &mut (),
            &mut memo_rng,
        )
        .unwrap();
    let m_evals_2 = memo_count.get() - m_evals_1;
    let memo_tn = memo.to_treetn(&memo_state, &mut memo_eval, None).unwrap();
    let m_mat_evals = memo_count.get() - m_evals_1 - m_evals_2;

    assert_eq!(s1.ranks, vec![4, 4, 4]);
    assert_eq!(s1.nglobal_pivots, vec![5, 5, 0]);
    assert_eq!(s2.ranks, vec![8, 8, 8]);
    assert_eq!(s2.nglobal_pivots, vec![0, 0, 0]);
    assert_eq!(m1.termination, TreeTciTermination::MaxBondDimension);
    assert_eq!(m2.termination, TreeTciTermination::Converged);
    assert_eq!(m1.ranks, s1.ranks);
    assert_eq!(m2.ranks, s2.ranks);
    assert_eq!(
        m1.errors.iter().map(|e| e.to_bits()).collect::<Vec<_>>(),
        s1.errors.iter().map(|e| e.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(
        m2.errors.iter().map(|e| e.to_bits()).collect::<Vec<_>>(),
        s2.errors.iter().map(|e| e.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(m1.nglobal_pivots, s1.nglobal_pivots);
    assert_eq!(m2.nglobal_pivots, s2.nglobal_pivots);
    assert_eq!(m1.evaluation, s1.evaluation);
    assert_eq!(
        m2.evaluation.requested_points,
        s2.evaluation.requested_points
    );
    // Stage 1 is capped at rank 4 (O(1) residual, every walk stops on sweep 1);
    // under the non-evicting 64 KiB budget, Stage 2 visits every point of the
    // 512-point grid regardless of Stage-2 walk sweep count, so the 458/512/54/0
    // distinct-evaluation counts are host-independent.
    assert_eq!(s1.evaluation.requested_points, 5112);
    assert_comb_stage2_requested_points(s2.evaluation.requested_points, 14_295);
    assert_eq!(s_evals_1, 458);
    assert_eq!(s_evals_2, 512);
    assert_eq!(s_mat_evals, 920);
    assert_eq!(m_evals_1, 458);
    assert_eq!(m_evals_2, 54);
    assert_eq!(m_mat_evals, 0);
    assert_treetn_bit_identical::<Complex64>(&memo_tn, &standalone_tn, 7);

    let expected_requested =
        s1.evaluation.requested_points + s2.evaluation.requested_points + s_mat_evals;
    let stats = memo.stats();
    assert_eq!(stats.requested_points, expected_requested);
    assert_eq!(stats.evaluated_points, 512);
    assert_eq!(stats.cache_hits, expected_requested - 512);
    assert_eq!(stats.cache_misses, 512);
    assert_eq!(stats.cached_entries, 512);
    assert_eq!(stats.evicted_entries, 0);
    assert_eq!(stats.dropped_inserts, 0);
    assert_eq!(stats.retained_byte_limit, Some(64 * 1024));
}

#[test]
fn continued_memo_with_evicting_budget_reduces_evaluations_and_stays_bit_identical() {
    use std::cell::Cell;
    use tensor4all_treetci::{
        optimize_with_proposer, to_treetn, TreeTciEvaluationMemo, TreeTciTermination,
    };

    // Large enough to retain a subset of the 512-point grid, small enough to evict.
    let tight_budget = COMB_TIGHT_BUDGET_BYTES;
    let capped_opts = TreeTciOptions {
        tolerance: 1e-13,
        max_iter: 12,
        max_bond_dim: Some(4),
        enable_global_pivots: true,
        nsearch: 8,
        seed: Some(7),
        evaluation_cache_bytes: Some(tight_budget),
        ..Default::default()
    };
    let uncapped_opts = TreeTciOptions {
        max_bond_dim: None,
        ..capped_opts.clone()
    };

    let standalone_count = Cell::new(0usize);
    let standalone_eval = make_comb_evaluator(&standalone_count, 1.0_f64);
    let mut standalone_state = make_comb_state(1.0_f64);
    let s1 = optimize_with_proposer(
        &mut standalone_state,
        &standalone_eval,
        &capped_opts,
        &DefaultProposer,
        &AllEdges,
        &mut (),
    )
    .unwrap();
    let s_evals_1 = standalone_count.get();
    let s2 = optimize_with_proposer(
        &mut standalone_state,
        &standalone_eval,
        &uncapped_opts,
        &DefaultProposer,
        &AllEdges,
        &mut (),
    )
    .unwrap();
    let s_evals_2 = standalone_count.get() - s_evals_1;
    let standalone_tn = to_treetn(&standalone_state, &standalone_eval, None).unwrap();
    let s_mat_evals = standalone_count.get() - s_evals_1 - s_evals_2;
    assert_eq!(s1.termination, TreeTciTermination::MaxBondDimension);
    assert_eq!(s2.termination, TreeTciTermination::Converged);

    let mut memo = TreeTciEvaluationMemo::<f64>::new();
    let memo_count = Cell::new(0usize);
    let mut memo_eval = make_comb_evaluator(&memo_count, 1.0_f64);
    let mut memo_state = make_comb_state(1.0_f64);
    let m1 = memo
        .optimize_with_proposer(
            &mut memo_state,
            &mut memo_eval,
            &capped_opts,
            &DefaultProposer,
            &AllEdges,
            &mut (),
        )
        .unwrap();
    let m_evals_1 = memo_count.get();
    let m2 = memo
        .optimize_with_proposer(
            &mut memo_state,
            &mut memo_eval,
            &uncapped_opts,
            &DefaultProposer,
            &AllEdges,
            &mut (),
        )
        .unwrap();
    let m_evals_2 = memo_count.get() - m_evals_1;
    let memo_tn = memo.to_treetn(&memo_state, &mut memo_eval, None).unwrap();
    let m_mat_evals = memo_count.get() - m_evals_1 - m_evals_2;

    assert_eq!(s1.ranks, vec![4, 4, 4]);
    assert_eq!(s1.nglobal_pivots, vec![5, 5, 0]);
    assert_eq!(s2.ranks, vec![8, 8, 8]);
    assert_eq!(s2.nglobal_pivots, vec![0, 0, 0]);
    assert_eq!(m1.termination, TreeTciTermination::MaxBondDimension);
    assert_eq!(m2.termination, TreeTciTermination::Converged);
    assert_eq!(m1.ranks, s1.ranks);
    assert_eq!(m2.ranks, s2.ranks);
    assert_eq!(
        m1.errors.iter().map(|e| e.to_bits()).collect::<Vec<_>>(),
        s1.errors.iter().map(|e| e.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(
        m2.errors.iter().map(|e| e.to_bits()).collect::<Vec<_>>(),
        s2.errors.iter().map(|e| e.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(m1.nglobal_pivots, s1.nglobal_pivots);
    assert_eq!(m2.nglobal_pivots, s2.nglobal_pivots);
    assert_eq!(m1.evaluation, s1.evaluation);
    assert_eq!(
        m2.evaluation.requested_points,
        s2.evaluation.requested_points
    );
    // Stage 1 is capped at rank 4 (O(1) residual, every walk stops on sweep 1),
    // so its 5120 requests, 2177 misses, 273 cached entries, and 1904 evictions
    // are exact on every host.
    assert_eq!(s1.evaluation.requested_points, 5120);
    assert_eq!(s_evals_1, 2177);
    assert_eq!(m_evals_1, s_evals_1);
    assert_tight_budget_f64_memo_accounting(&m1.evaluation, 2177);
    assert_eq!(m1.evaluation.cached_entries, 273);
    assert_eq!(m1.evaluation.evicted_entries, 1904);
    assert_eq!(m1.evaluation.retained_bytes, 5472);
    assert_eq!(s_mat_evals, 920);

    // Stage 2 walk sweeps shift by multiples of 12 across architectures (#1690),
    // which shifts two-generation eviction phase under the 6 KiB budget
    // (x86_64: s_evals_2 = 7139, m_evals_2 = 6642, m_mat_evals = 405;
    //  aarch64 run 48165041500: s_evals_2 = 6936, -2.84%).
    // Pin Stage-2 request congruence + band, band Stage-2 misses, enforce strict
    // warm-start and partial materialization reuse, and pin MemoTable's exact
    // two-generation (224, 56) cached/evicted/retained_bytes accounting.
    assert_comb_stage2_requested_points(s2.evaluation.requested_points, 14_319);
    assert_tight_budget_f64_memo_accounting(&s2.evaluation, s_evals_2);
    assert!(
        (s_evals_2 as f64 - 7139.0).abs() <= COMB_STAGE2_EVICTING_BAND * 7139.0,
        "s_evals_2={s_evals_2} outside ±{COMB_STAGE2_EVICTING_BAND} band around 7139"
    );
    assert!(
        (m_evals_2 as f64 - 6642.0).abs() <= COMB_STAGE2_EVICTING_BAND * 6642.0,
        "m_evals_2={m_evals_2} outside ±{COMB_STAGE2_EVICTING_BAND} band around 6642"
    );
    assert!(
        m_evals_2 < s_evals_2,
        "m_evals_2={m_evals_2}, s_evals_2={s_evals_2}"
    );
    assert!(
        m_mat_evals > 0 && m_mat_evals < s_mat_evals,
        "m_mat_evals={m_mat_evals}, s_mat_evals={s_mat_evals}"
    );
    assert!(memo_count.get() < standalone_count.get());
    assert_treetn_bit_identical::<f64>(&memo_tn, &standalone_tn, 7);

    let expected_requested =
        s1.evaluation.requested_points + s2.evaluation.requested_points + s_mat_evals;
    let stats = memo.stats();
    assert_eq!(stats.requested_points, expected_requested);
    assert_eq!(stats.evaluated_points, m_evals_1 + m_evals_2 + m_mat_evals);
    assert!(stats.cache_hits > 0);
    assert_tight_budget_f64_memo_accounting(&stats, memo_count.get());
}

#[test]
fn continued_memo_without_evaluation_cache_bytes_is_unchanged() {
    use std::cell::Cell;
    use tensor4all_treetci::{
        optimize_with_proposer, to_treetn, TreeTciEvaluationMemo, TreeTciTermination,
    };

    let capped_opts = TreeTciOptions {
        tolerance: 1e-13,
        max_iter: 12,
        max_bond_dim: Some(4),
        enable_global_pivots: true,
        nsearch: 8,
        seed: Some(7),
        evaluation_cache_bytes: None,
        ..Default::default()
    };
    let uncapped_opts = TreeTciOptions {
        max_bond_dim: None,
        ..capped_opts.clone()
    };

    let standalone_count = Cell::new(0usize);
    let standalone_eval = make_comb_evaluator(&standalone_count, 1.0_f64);
    let mut standalone_state = make_comb_state(1.0_f64);
    let s1 = optimize_with_proposer(
        &mut standalone_state,
        &standalone_eval,
        &capped_opts,
        &DefaultProposer,
        &AllEdges,
        &mut (),
    )
    .unwrap();
    let s_evals_1 = standalone_count.get();
    let s2 = optimize_with_proposer(
        &mut standalone_state,
        &standalone_eval,
        &uncapped_opts,
        &DefaultProposer,
        &AllEdges,
        &mut (),
    )
    .unwrap();
    let s_evals_2 = standalone_count.get() - s_evals_1;
    let standalone_tn = to_treetn(&standalone_state, &standalone_eval, None).unwrap();
    let s_mat_evals = standalone_count.get() - s_evals_1 - s_evals_2;

    let mut memo = TreeTciEvaluationMemo::<f64>::new();
    let memo_count = Cell::new(0usize);
    let mut memo_eval = make_comb_evaluator(&memo_count, 1.0_f64);
    let mut memo_state = make_comb_state(1.0_f64);
    let m1 = memo
        .optimize_with_proposer(
            &mut memo_state,
            &mut memo_eval,
            &capped_opts,
            &DefaultProposer,
            &AllEdges,
            &mut (),
        )
        .unwrap();
    let m_evals_1 = memo_count.get();
    let m2 = memo
        .optimize_with_proposer(
            &mut memo_state,
            &mut memo_eval,
            &uncapped_opts,
            &DefaultProposer,
            &AllEdges,
            &mut (),
        )
        .unwrap();
    let m_evals_2 = memo_count.get() - m_evals_1;
    let memo_tn = memo.to_treetn(&memo_state, &mut memo_eval, None).unwrap();
    let m_mat_evals = memo_count.get() - m_evals_1 - m_evals_2;

    assert_eq!(s1.ranks, vec![4, 4, 4]);
    assert_eq!(s1.nglobal_pivots, vec![5, 5, 0]);
    assert_eq!(s2.ranks, vec![8, 8, 8]);
    assert_eq!(s2.nglobal_pivots, vec![0, 0, 0]);
    assert_eq!(s1.termination, TreeTciTermination::MaxBondDimension);
    assert_eq!(s2.termination, TreeTciTermination::Converged);
    assert_eq!(m1.termination, s1.termination);
    assert_eq!(m2.termination, s2.termination);
    assert_eq!(m1.ranks, s1.ranks);
    assert_eq!(m2.ranks, s2.ranks);
    assert_eq!(
        m1.errors.iter().map(|e| e.to_bits()).collect::<Vec<_>>(),
        s1.errors.iter().map(|e| e.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(
        m2.errors.iter().map(|e| e.to_bits()).collect::<Vec<_>>(),
        s2.errors.iter().map(|e| e.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(m1.nglobal_pivots, s1.nglobal_pivots);
    assert_eq!(m2.nglobal_pivots, s2.nglobal_pivots);
    assert_eq!(m1.evaluation, s1.evaluation);
    assert_eq!(m2.evaluation, s2.evaluation);
    assert_eq!(s_evals_1, 5120);
    assert_eq!(s_evals_2, s2.evaluation.requested_points);
    assert_comb_stage2_requested_points(s_evals_2, 14_319);
    assert_eq!(s_mat_evals, 920);
    assert_eq!(m_evals_1, s_evals_1);
    assert_eq!(m_evals_2, s_evals_2);
    assert_eq!(m_mat_evals, s_mat_evals);
    assert_treetn_bit_identical::<f64>(&memo_tn, &standalone_tn, 7);

    let stats = memo.stats();
    assert_eq!(stats.requested_points, s_evals_1 + s_evals_2 + s_mat_evals);
    assert_eq!(stats.requested_points, memo_count.get());
    assert_eq!(stats.evaluated_points, memo_count.get());
    assert_eq!(stats.cache_hits, 0);
    assert_eq!(stats.cache_misses, 0);
    assert_eq!(stats.cached_entries, 0);
    assert_eq!(stats.retained_bytes, 0);
    assert_eq!(stats.retained_byte_limit, None);
}

#[test]
fn evaluation_memo_enforces_invalidation_clear_unbound_and_callback_error_contracts() {
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use std::error::Error as _;
    use tensor4all_treetci::{to_treetn, TreeTCI2, TreeTciError, TreeTciEvaluationMemo};

    #[derive(Debug, PartialEq, Eq)]
    struct CustomEvalError(usize);
    impl std::fmt::Display for CustomEvalError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "custom callback failure {}", self.0)
        }
    }
    impl std::error::Error for CustomEvalError {}

    let make_2x2 = || {
        let mut state =
            TreeTCI2::<f64>::new(vec![2, 2], TreeTciGraph::linear_chain(2).unwrap()).unwrap();
        state.add_global_pivots(&[vec![0, 0]]).unwrap();
        state.set_max_sample_value(2.0);
        state
    };
    let make_3x2 = || {
        let mut state =
            TreeTCI2::<f64>::new(vec![3, 2], TreeTciGraph::linear_chain(2).unwrap()).unwrap();
        state.add_global_pivots(&[vec![0, 0]]).unwrap();
        state.set_max_sample_value(2.0);
        state
    };

    let cached_opts = TreeTciOptions {
        max_iter: 1,
        evaluation_cache_bytes: Some(1024),
        ..Default::default()
    };
    let uncached_opts = TreeTciOptions {
        max_iter: 1,
        evaluation_cache_bytes: None,
        ..Default::default()
    };

    // 1. Unbound memo: out-of-bounds center_site fails without binding; valid
    //    to_treetn runs uncached, matches standalone to_treetn bit-for-bit, and
    //    binds to (local_dims, None).
    let mut memo = TreeTciEvaluationMemo::<f64>::new();
    let state_2x2 = make_2x2();
    let err = memo
        .to_treetn(
            &state_2x2,
            |batch: GlobalIndexBatch<'_>| Ok::<_, anyhow::Error>(vec![2.0; batch.n_points()]),
            Some(2),
        )
        .unwrap_err();
    assert!(matches!(err, TreeTciError::IndexOutOfBounds { .. }));
    assert_eq!(memo.stats().requested_points, 0);

    let mut unbound_evals = 0usize;
    let unbound_tn = memo
        .to_treetn(
            &state_2x2,
            |batch: GlobalIndexBatch<'_>| {
                unbound_evals += batch.n_points();
                Ok::<_, anyhow::Error>(vec![2.0; batch.n_points()])
            },
            None,
        )
        .unwrap();
    let standalone_tn = to_treetn(&state_2x2, |b| Ok(vec![2.0; b.n_points()]), None).unwrap();
    assert_eq!(unbound_evals, 5);
    assert_treetn_bit_identical::<f64>(&unbound_tn, &standalone_tn, 2);
    assert_eq!(memo.stats().requested_points, 5);
    assert_eq!(memo.stats().evaluated_points, 5);
    assert_eq!(memo.stats().retained_byte_limit, None);

    // Now bound to (vec![2, 2], None): switching to Some(1024) or vec![3, 2] fails.
    let mut s = make_2x2();
    let err = memo
        .optimize_with_proposer(
            &mut s,
            |b: GlobalIndexBatch<'_>| Ok::<_, anyhow::Error>(vec![2.0; b.n_points()]),
            &cached_opts,
            &DefaultProposer,
            &AllEdges,
            &mut (),
        )
        .unwrap_err();
    assert!(matches!(err, TreeTciError::InvalidConfiguration { .. }));
    let mut s3 = make_3x2();
    let err = memo
        .optimize_with_proposer(
            &mut s3,
            |b: GlobalIndexBatch<'_>| Ok::<_, anyhow::Error>(vec![2.0; b.n_points()]),
            &uncached_opts,
            &DefaultProposer,
            &AllEdges,
            &mut (),
        )
        .unwrap_err();
    assert!(matches!(err, TreeTciError::InvalidConfiguration { .. }));

    // 2. clear() unbinds, drops retained tables, and resets stats.
    memo.clear();
    assert_eq!(
        memo.stats(),
        tensor4all_treetci::TreeTciEvaluationStats::default()
    );

    let mut s = make_2x2();
    memo.optimize_with_proposer(
        &mut s,
        |b: GlobalIndexBatch<'_>| Ok::<_, anyhow::Error>(vec![2.0; b.n_points()]),
        &cached_opts,
        &DefaultProposer,
        &AllEdges,
        &mut (),
    )
    .unwrap();
    assert_eq!(memo.stats().cached_entries, 4);

    // Mismatched byte limit or local_dims on cached memo returns InvalidConfiguration.
    let other_limit_opts = TreeTciOptions {
        evaluation_cache_bytes: Some(2048),
        ..cached_opts.clone()
    };
    let err = memo
        .optimize_with_proposer(
            &mut s,
            |b: GlobalIndexBatch<'_>| Ok::<_, anyhow::Error>(vec![2.0; b.n_points()]),
            &other_limit_opts,
            &DefaultProposer,
            &AllEdges,
            &mut (),
        )
        .unwrap_err();
    assert!(matches!(err, TreeTciError::InvalidConfiguration { .. }));
    let err = memo
        .optimize_with_proposer(
            &mut s,
            |b: GlobalIndexBatch<'_>| Ok::<_, anyhow::Error>(vec![2.0; b.n_points()]),
            &uncached_opts,
            &DefaultProposer,
            &AllEdges,
            &mut (),
        )
        .unwrap_err();
    assert!(matches!(err, TreeTciError::InvalidConfiguration { .. }));
    let err = memo
        .optimize_with_proposer(
            &mut s3,
            |b: GlobalIndexBatch<'_>| Ok::<_, anyhow::Error>(vec![2.0; b.n_points()]),
            &cached_opts,
            &DefaultProposer,
            &AllEdges,
            &mut (),
        )
        .unwrap_err();
    assert!(matches!(err, TreeTciError::InvalidConfiguration { .. }));
    let err = memo
        .to_treetn(
            &s3,
            |b: GlobalIndexBatch<'_>| Ok::<_, anyhow::Error>(vec![2.0; b.n_points()]),
            None,
        )
        .unwrap_err();
    assert!(matches!(err, TreeTciError::InvalidConfiguration { .. }));

    // After clear(), switching to a different target function on the same index
    // space evaluates the new target instead of returning stale values.
    memo.clear();
    let mut s_new = make_2x2();
    s_new.set_max_sample_value(5.0);
    memo.optimize_with_proposer(
        &mut s_new,
        |b: GlobalIndexBatch<'_>| Ok::<_, anyhow::Error>(vec![5.0; b.n_points()]),
        &cached_opts,
        &DefaultProposer,
        &AllEdges,
        &mut (),
    )
    .unwrap();
    let tn_new = memo
        .to_treetn(
            &s_new,
            |_: GlobalIndexBatch<'_>| -> std::result::Result<Vec<f64>, CustomEvalError> {
                panic!("all points must be served from the refreshed memo")
            },
            None,
        )
        .unwrap();
    assert_eq!(
        tn_new
            .contract_to_tensor()
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        vec![5.0; 4]
    );

    // 3. Setup failure (side-key unsupported) leaves an unbound memo unbound.
    memo.clear();
    let mut wide =
        TreeTCI2::<f64>::new(vec![2; 129], TreeTciGraph::linear_chain(129).unwrap()).unwrap();
    wide.add_global_pivots(&[vec![0; 129]]).unwrap();
    wide.set_max_sample_value(1.0);
    let err = memo
        .optimize_with_proposer(
            &mut wide,
            |b: GlobalIndexBatch<'_>| Ok::<_, anyhow::Error>(vec![1.0; b.n_points()]),
            &cached_opts,
            &DefaultProposer,
            &AllEdges,
            &mut (),
        )
        .unwrap_err();
    assert!(err.to_string().contains("no side-key support"));
    // Because the failed setup did not bind the memo, an uncached call succeeds without clear().
    memo.optimize_with_proposer(
        &mut wide,
        |b: GlobalIndexBatch<'_>| Ok::<_, anyhow::Error>(vec![1.0; b.n_points()]),
        &uncached_opts,
        &DefaultProposer,
        &AllEdges,
        &mut (),
    )
    .unwrap();

    // 4. Custom callback error type survives all three memo entry points.
    memo.clear();
    let mut s_err = make_2x2();
    let err = memo
        .optimize_with_proposer(
            &mut s_err,
            |_: GlobalIndexBatch<'_>| Err::<Vec<f64>, _>(CustomEvalError(1)),
            &cached_opts,
            &DefaultProposer,
            &AllEdges,
            &mut (),
        )
        .unwrap_err();
    assert_eq!(
        err.source()
            .and_then(|s| s.downcast_ref::<CustomEvalError>()),
        Some(&CustomEvalError(1))
    );

    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let err = memo
        .optimize_with_proposer_with_rng(
            &mut s_err,
            |_: GlobalIndexBatch<'_>| Err::<Vec<f64>, _>(CustomEvalError(2)),
            &cached_opts,
            &DefaultProposer,
            &mut (),
            &mut rng,
        )
        .unwrap_err();
    assert_eq!(
        err.source()
            .and_then(|s| s.downcast_ref::<CustomEvalError>()),
        Some(&CustomEvalError(2))
    );

    let err = memo
        .to_treetn(
            &s_err,
            |_: GlobalIndexBatch<'_>| Err::<Vec<f64>, _>(CustomEvalError(3)),
            None,
        )
        .unwrap_err();
    assert_eq!(
        err.source()
            .and_then(|s| s.downcast_ref::<CustomEvalError>()),
        Some(&CustomEvalError(3))
    );
}

/// Options of the hand-driven replay tests: global pivots on, a memo large
/// enough never to evict, and a fixed seed.
fn replay_options() -> TreeTciOptions {
    TreeTciOptions {
        tolerance: 1e-13,
        max_iter: 12,
        enable_global_pivots: true,
        nsearch: 8,
        seed: Some(7),
        evaluation_cache_bytes: Some(1 << 20),
        ..Default::default()
    }
}

/// Three start pivots of the comb fixture: a start batch smaller than any edge's
/// first candidate matrix, so the start points get other batch neighbours there.
fn comb_start_pivots() -> Vec<Vec<usize>> {
    vec![
        vec![0; 7],
        vec![0, 1, 0, 2, 0, 3, 0],
        vec![0, 3, 1, 0, 0, 2, 1],
    ]
}

/// The comb target plus a term of order eps that depends on the composition of
/// the batch a point is evaluated in (its size and its points in order), as a
/// batched contraction may.
fn batch_dependent_comb_value(batch: GlobalIndexBatch<'_>) -> Result<Vec<f64>> {
    let composition: usize = batch.n_points()
        + batch
            .data()
            .chunks_exact(batch.n_sites())
            .enumerate()
            .map(|(position, point)| (position + 1) * point.iter().sum::<usize>())
            .sum::<usize>();
    let term = 1e-15 * (composition % 7 + 1) as f64;
    Ok(batch
        .data()
        .chunks_exact(batch.n_sites())
        .map(|point| comb_value(point, 1.0_f64) + term)
        .collect())
}

/// A hand-driven `crossinterpolate2` through a caller-owned memo:
/// `TreeTCI2::new`, `add_global_pivots`, the start batch, `set_max_sample_value`,
/// `optimize_with_proposer` and `to_treetn`.
///
/// With `start_through_memo` the start batch goes through
/// `TreeTciEvaluationMemo::evaluate_batch`; without it, it is evaluated outside
/// the memo, as was the only option before that method existed.
fn hand_replay(
    target: &dyn Fn(GlobalIndexBatch<'_>) -> Result<Vec<f64>>,
    start_through_memo: bool,
) -> (
    tensor4all_treetn::TreeTN<IdxTensor, usize>,
    tensor4all_treetci::TreeTciOptimizationResult,
    tensor4all_treetci::TreeTciEvaluationStats,
    usize,
) {
    use std::cell::Cell;
    use tensor4all_treetci::{TreeTCI2, TreeTciEvaluationMemo};

    let calls = Cell::new(0usize);
    let evaluate = |batch: GlobalIndexBatch<'_>| {
        calls.set(calls.get() + batch.n_points());
        target(batch)
    };
    let options = replay_options();
    let start = comb_start_pivots();
    let mut state = TreeTCI2::<f64>::new(comb_dims(), comb_graph()).unwrap();
    state.add_global_pivots(&start).unwrap();

    let flat = start.concat();
    let points = GlobalIndexBatch::new(&flat, comb_dims().len(), start.len()).unwrap();
    let mut memo = TreeTciEvaluationMemo::<f64>::new();
    let values = if start_through_memo {
        memo.evaluate_batch(&state, evaluate, points, &options)
            .unwrap()
    } else {
        evaluate(points).unwrap()
    };
    state.set_max_sample_value(values.iter().map(|v| v.abs()).fold(0.0, f64::max));

    let opt = memo
        .optimize_with_proposer(
            &mut state,
            evaluate,
            &options,
            &DefaultProposer,
            &AllEdges,
            &mut (),
        )
        .unwrap();
    let treetn = memo.to_treetn(&state, evaluate, None).unwrap();
    (treetn, opt, memo.stats(), calls.get())
}

/// Assert that the hand-driven replay reproduces `crossinterpolate2` bit for bit:
/// TreeTN, ranks, errors, global pivots, termination, threshold factor,
/// evaluation stats and target calls.
fn assert_replay_matches_crossinterpolate2(
    target: &dyn Fn(GlobalIndexBatch<'_>) -> Result<Vec<f64>>,
) {
    let mut reference_calls = 0usize;
    let reference = crossinterpolate2::<f64, _, _, _, _>(
        |batch: GlobalIndexBatch<'_>| {
            reference_calls += batch.n_points();
            target(batch)
        },
        comb_dims(),
        comb_graph(),
        comb_start_pivots(),
        replay_options(),
        None,
        &DefaultProposer,
        &mut (),
    )
    .unwrap();

    let (treetn, opt, stats, calls) = hand_replay(target, true);
    assert_treetn_bit_identical::<f64>(&treetn, &reference.treetn, comb_dims().len());
    assert_eq!(opt.ranks, reference.ranks);
    let bits = |errors: &[f64]| errors.iter().map(|e| e.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&opt.errors), bits(&reference.errors));
    assert_eq!(opt.nglobal_pivots, reference.nglobal_pivots);
    assert_eq!(opt.termination, reference.termination);
    assert_eq!(
        opt.local_threshold_factor.to_bits(),
        reference.local_threshold_factor.to_bits()
    );
    assert_eq!(stats, reference.evaluation);
    assert_eq!(calls, reference_calls);
}

#[test]
fn memo_evaluate_batch_replays_crossinterpolate2_bitwise_for_a_batch_dependent_target() {
    // Fixture check: the target does depend on its batch, so a replay that
    // evaluates the start batch outside the memo stores other start values and
    // ends on other TreeTN bits.
    let (outside, _, _, _) = hand_replay(&batch_dependent_comb_value, false);
    let (through, _, _, _) = hand_replay(&batch_dependent_comb_value, true);
    let site_bits = |tn: &tensor4all_treetn::TreeTN<IdxTensor, usize>| {
        (0..comb_dims().len())
            .map(|site| {
                tn.tensor(tn.node_index(&site).unwrap())
                    .unwrap()
                    .to_vec::<f64>()
                    .unwrap()
                    .into_iter()
                    .map(f64::to_bits)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    assert_ne!(site_bits(&outside), site_bits(&through));

    assert_replay_matches_crossinterpolate2(&batch_dependent_comb_value);
}

#[test]
fn memo_evaluate_batch_replays_crossinterpolate2_bitwise_for_a_batch_independent_target() {
    let count = std::cell::Cell::new(0usize);
    let comb = make_comb_evaluator(&count, 1.0_f64);
    assert_replay_matches_crossinterpolate2(&comb);
}

#[test]
fn memo_evaluate_batch_binds_like_optimize_and_serves_points_in_order() {
    use std::error::Error as _;
    use tensor4all_treetci::{TreeTCI2, TreeTciError, TreeTciEvaluationMemo};

    #[derive(Debug, PartialEq, Eq)]
    struct CustomEvalError(usize);
    impl std::fmt::Display for CustomEvalError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "custom callback failure {}", self.0)
        }
    }
    impl std::error::Error for CustomEvalError {}

    let make_state = |dims: Vec<usize>| {
        let n = dims.len();
        let mut state = TreeTCI2::<f64>::new(dims, TreeTciGraph::linear_chain(n).unwrap()).unwrap();
        state.add_global_pivots(&[vec![0; n]]).unwrap();
        state.set_max_sample_value(1.0);
        state
    };
    let s22 = make_state(vec![2, 2]);
    let s32 = make_state(vec![3, 2]);
    let cached = TreeTciOptions {
        max_iter: 1,
        evaluation_cache_bytes: Some(1024),
        ..Default::default()
    };
    let uncached = TreeTciOptions {
        evaluation_cache_bytes: None,
        ..cached.clone()
    };
    let other_limit = TreeTciOptions {
        evaluation_cache_bytes: Some(2048),
        ..cached.clone()
    };
    // Target value 1 + i0 + 10 i1, so values identify their points.
    let value = |batch: GlobalIndexBatch<'_>| -> Result<Vec<f64>> {
        Ok(batch
            .data()
            .chunks_exact(batch.n_sites())
            .map(|p| (1 + p[0] + 10 * p[1]) as f64)
            .collect())
    };
    let never = |_: GlobalIndexBatch<'_>| -> Result<Vec<f64>> {
        panic!("this call must not reach the target")
    };
    let p00_p11 = [0, 0, 1, 1];
    let batch_22 = GlobalIndexBatch::new(&p00_p11, 2, 2).unwrap();

    // 1. Invalid input fails before binding: wrong options, wrong site count,
    //    out-of-range coordinate. The memo stays unbound and its stats zero.
    let mut memo = TreeTciEvaluationMemo::<f64>::new();
    let bad_options = TreeTciOptions {
        max_iter: 0,
        ..cached.clone()
    };
    let err = memo
        .evaluate_batch(&s22, never, batch_22, &bad_options)
        .unwrap_err();
    assert!(matches!(err, TreeTciError::InvalidConfiguration { .. }));
    let three_sites = [0, 0, 0];
    let err = memo
        .evaluate_batch(
            &s22,
            never,
            GlobalIndexBatch::new(&three_sites, 3, 1).unwrap(),
            &cached,
        )
        .unwrap_err();
    assert!(matches!(err, TreeTciError::InvalidConfiguration { .. }));
    let out_of_range = [0, 0, 2, 1];
    let err = memo
        .evaluate_batch(
            &s22,
            never,
            GlobalIndexBatch::new(&out_of_range, 2, 2).unwrap(),
            &cached,
        )
        .unwrap_err();
    assert!(matches!(err, TreeTciError::IndexOutOfBounds { .. }));
    assert_eq!(
        memo.stats(),
        tensor4all_treetci::TreeTciEvaluationStats::default()
    );

    // 2. An empty batch binds the memo without calling the target, exactly as
    //    a first optimization call: a later call with another cache limit, cache
    //    mode or index space is refused, by both entry points.
    let empty = GlobalIndexBatch::new(&[], 2, 0).unwrap();
    assert_eq!(
        memo.evaluate_batch(&s22, never, empty, &cached).unwrap(),
        Vec::<f64>::new()
    );
    assert_eq!(memo.stats().requested_points, 0);
    assert_eq!(memo.stats().retained_byte_limit, Some(1024));
    for options in [&other_limit, &uncached] {
        let err = memo
            .evaluate_batch(&s22, never, batch_22, options)
            .unwrap_err();
        assert!(matches!(err, TreeTciError::InvalidConfiguration { .. }));
        let mut s = s22.clone();
        let err = memo
            .optimize_with_proposer(&mut s, never, options, &DefaultProposer, &AllEdges, &mut ())
            .unwrap_err();
        assert!(matches!(err, TreeTciError::InvalidConfiguration { .. }));
    }
    let err = memo
        .evaluate_batch(
            &s32,
            never,
            GlobalIndexBatch::new(&[2, 1], 2, 1).unwrap(),
            &cached,
        )
        .unwrap_err();
    assert!(matches!(err, TreeTciError::InvalidConfiguration { .. }));

    // 3. Hits are served, misses evaluated once and stored, values in input order.
    let mut evaluated = 0usize;
    let values = memo
        .evaluate_batch(
            &s22,
            |b: GlobalIndexBatch<'_>| {
                evaluated += b.n_points();
                value(b)
            },
            batch_22,
            &cached,
        )
        .unwrap();
    assert_eq!(values, vec![1.0, 12.0]);
    assert_eq!(evaluated, 2);
    let mixed = [1, 0, 1, 1, 0, 0, 1, 0];
    let values = memo
        .evaluate_batch(
            &s22,
            |b: GlobalIndexBatch<'_>| {
                evaluated += b.n_points();
                value(b)
            },
            GlobalIndexBatch::new(&mixed, 2, 4).unwrap(),
            &cached,
        )
        .unwrap();
    assert_eq!(values, vec![2.0, 12.0, 1.0, 2.0]);
    assert_eq!(
        evaluated, 3,
        "only the new point [1, 0] reaches the target, once"
    );
    let stats = memo.stats();
    assert_eq!(stats.requested_points, 6);
    assert_eq!(stats.evaluated_points, 3);
    assert_eq!(stats.cached_entries, 3);
    // The optimization call that follows finds the stored points.
    let mut s = s22.clone();
    let opt = memo
        .optimize_with_proposer(&mut s, value, &cached, &DefaultProposer, &AllEdges, &mut ())
        .unwrap();
    assert_eq!(
        opt.evaluation.evaluated_points, 1,
        "only [0, 1] was not stored yet"
    );

    // 4. Without a cache every call evaluates its whole batch.
    memo.clear();
    let mut evaluated = 0usize;
    for _ in 0..2 {
        memo.evaluate_batch(
            &s22,
            |b: GlobalIndexBatch<'_>| {
                evaluated += b.n_points();
                value(b)
            },
            batch_22,
            &uncached,
        )
        .unwrap();
    }
    assert_eq!(evaluated, 4);
    assert_eq!(memo.stats().evaluated_points, 4);
    assert_eq!(memo.stats().retained_byte_limit, None);

    // 5. Callback failures: the custom error type survives, a wrong value count
    //    is refused, with and without a cache.
    for options in [&cached, &uncached] {
        memo.clear();
        let err = memo
            .evaluate_batch(
                &s22,
                |_: GlobalIndexBatch<'_>| Err::<Vec<f64>, _>(CustomEvalError(1)),
                batch_22,
                options,
            )
            .unwrap_err();
        assert_eq!(
            err.source()
                .and_then(|s| s.downcast_ref::<CustomEvalError>()),
            Some(&CustomEvalError(1))
        );
        let err = memo
            .evaluate_batch(
                &s22,
                |_: GlobalIndexBatch<'_>| Ok::<_, anyhow::Error>(vec![1.0]),
                batch_22,
                options,
            )
            .unwrap_err();
        assert!(matches!(err, TreeTciError::Operation { .. }));
        assert!(
            err.to_string()
                .contains("target function returned 1 values"),
            "{err}"
        );
    }

    // 6. A cache that cannot be built leaves the memo unbound, as for optimization.
    memo.clear();
    let wide = make_state(vec![2; 129]);
    let zeros = vec![0; 129];
    let wide_point = GlobalIndexBatch::new(&zeros, 129, 1).unwrap();
    let err = memo
        .evaluate_batch(&wide, never, wide_point, &cached)
        .unwrap_err();
    assert!(err.to_string().contains("no side-key support"));
    let values = memo
        .evaluate_batch(
            &wide,
            |b: GlobalIndexBatch<'_>| Ok::<_, anyhow::Error>(vec![1.0; b.n_points()]),
            wide_point,
            &uncached,
        )
        .unwrap();
    assert_eq!(values, vec![1.0]);
}
