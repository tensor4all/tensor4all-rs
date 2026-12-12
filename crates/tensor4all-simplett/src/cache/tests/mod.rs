use super::*;
use crate::tensortrain::SimpleTensorTrain;
use crate::types::tensor3_zeros;
use num_complex::Complex64;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn two_site_tt() -> SimpleTensorTrain<f64> {
    let mut t0: Tensor3<f64> = tensor3_zeros(1, 2, 2).unwrap();
    t0.set3(0, 0, 0, 1.0);
    t0.set3(0, 0, 1, 0.5);
    t0.set3(0, 1, 0, 2.0);
    t0.set3(0, 1, 1, 1.0);

    let mut t1: Tensor3<f64> = tensor3_zeros(2, 3, 1).unwrap();
    for l in 0..2 {
        for s in 0..3 {
            t1.set3(l, s, 0, (l + s + 1) as f64);
        }
    }

    SimpleTensorTrain::new(vec![t0, t1]).unwrap()
}

#[test]
fn test_ttcache_evaluate() {
    let tt = SimpleTensorTrain::<f64>::constant(&[2, 3, 2], 2.0);
    let mut cache = TTCache::new(&tt);

    // Evaluate at various indices
    let val = cache.evaluate(&[0, 0, 0]).unwrap();
    assert!((val - 2.0).abs() < 1e-10);

    let val = cache.evaluate(&[1, 2, 1]).unwrap();
    assert!((val - 2.0).abs() < 1e-10);
}

#[test]
fn test_ttcache_caching() {
    let tt = two_site_tt();
    let mut cache = TTCache::new(&tt);

    // First evaluation
    let val1 = cache.evaluate(&[0, 1]).unwrap();

    // Should be cached now
    assert!(!cache.cache_left[0].is_empty());

    // Second evaluation should use cache
    let val2 = cache.evaluate(&[0, 1]).unwrap();
    assert!((val1 - val2).abs() < 1e-10);
}

#[test]
fn test_ttcache_clear() {
    let tt = SimpleTensorTrain::<f64>::constant(&[2, 3], 1.0);
    let mut cache = TTCache::new(&tt);

    // Populate cache
    let _ = cache.evaluate(&[0, 0]);
    assert!(!cache.cache_left[0].is_empty());

    // Clear cache
    cache.clear_cache();
    assert!(cache.cache_left[0].is_empty());
    assert!(cache.cache_right[0].is_empty());
}

#[test]
fn test_ttcache_evaluate_many() {
    let tt = SimpleTensorTrain::<f64>::constant(&[2, 3, 2], 2.0);
    let mut cache = TTCache::new(&tt);

    let indices = vec![vec![0, 0, 0], vec![0, 1, 0], vec![1, 2, 1], vec![0, 0, 1]];

    let results = cache.evaluate_many(&indices, None).unwrap();

    // All values should be 2.0 for a constant TT
    assert_eq!(results.len(), 4);
    for val in &results {
        assert!((val - 2.0).abs() < 1e-10);
    }
}

#[test]
fn test_ttcache_evaluate_many_matches_single() {
    // Create a non-trivial TT
    let mut t0: Tensor3<f64> = tensor3_zeros(1, 2, 2).unwrap();
    t0.set3(0, 0, 0, 1.0);
    t0.set3(0, 0, 1, 0.5);
    t0.set3(0, 1, 0, 2.0);
    t0.set3(0, 1, 1, 1.0);

    let mut t1: Tensor3<f64> = tensor3_zeros(2, 3, 2).unwrap();
    for l in 0..2 {
        for s in 0..3 {
            for r in 0..2 {
                t1.set3(l, s, r, ((l + s + r) as f64) * 0.5 + 0.1);
            }
        }
    }

    let mut t2: Tensor3<f64> = tensor3_zeros(2, 2, 1).unwrap();
    for l in 0..2 {
        for s in 0..2 {
            t2.set3(l, s, 0, (l + s + 1) as f64);
        }
    }

    let tt = SimpleTensorTrain::new(vec![t0, t1, t2]).unwrap();
    let mut cache = TTCache::new(&tt);

    // Generate all indices
    let mut indices = Vec::new();
    for i0 in 0..2 {
        for i1 in 0..3 {
            for i2 in 0..2 {
                indices.push(vec![i0, i1, i2]);
            }
        }
    }

    // Evaluate using evaluate_many
    let batch_results = cache.evaluate_many(&indices, None).unwrap();

    // Compare with single evaluations
    for (idx, batch_val) in indices.iter().zip(batch_results.iter()) {
        let single_val = cache.evaluate(idx).unwrap();
        assert!(
            (batch_val - single_val).abs() < 1e-10,
            "Mismatch at {:?}: batch={}, single={}",
            idx,
            batch_val,
            single_val
        );
    }
}

#[test]
fn test_ttcache_evaluate_many_cache_efficiency() {
    let tt = SimpleTensorTrain::<f64>::constant(&[2, 2, 2, 2], 1.0);
    let mut cache = TTCache::new(&tt);

    // Indices with shared prefixes/suffixes
    let indices = vec![
        vec![0, 0, 0, 0],
        vec![0, 0, 0, 1],
        vec![0, 0, 1, 0],
        vec![0, 0, 1, 1],
        vec![1, 1, 0, 0],
        vec![1, 1, 0, 1],
    ];

    let results = cache.evaluate_many(&indices, None).unwrap();
    assert_eq!(results.len(), 6);

    // Check that caches are populated
    // The optimal split should create fewer unique entries than indices.len()
    let total_left_cached: usize = cache.cache_left.iter().map(|c| c.len()).sum();
    let total_right_cached: usize = cache.cache_right.iter().map(|c| c.len()).sum();

    // With shared prefixes/suffixes, we should have fewer cached entries
    // than if we computed each index independently
    assert!(total_left_cached + total_right_cached > 0);
}

#[test]
fn test_ttcache_evaluate_many_empty() {
    let tt = SimpleTensorTrain::<f64>::constant(&[2, 3], 1.0);
    let mut cache = TTCache::new(&tt);

    let results = cache.evaluate_many(&[], None).unwrap();
    assert!(results.is_empty());
}

#[test]
fn test_ttcache_evaluate_wrong_length() {
    let tt = SimpleTensorTrain::<f64>::constant(&[2, 3], 1.0);
    let mut cache = TTCache::new(&tt);
    // Too few indices
    assert!(cache.evaluate(&[0]).is_err());
    // Too many indices
    assert!(cache.evaluate(&[0, 0, 0]).is_err());
}

#[test]
fn test_ttcache_partial_environment_wrong_length_errors() {
    let tt = SimpleTensorTrain::<f64>::constant(&[2, 3], 1.0);
    let mut cache = TTCache::new(&tt);

    assert!(cache.evaluate_left(&[0, 0, 0]).is_err());
    assert!(cache.evaluate_right(&[0, 0, 0]).is_err());
}

#[test]
fn test_ttcache_evaluate_many_invalid_split() {
    let tt = SimpleTensorTrain::<f64>::constant(&[2, 3], 1.0);
    let mut cache = TTCache::new(&tt);
    let indices = vec![vec![0, 0]];
    // split=0 is invalid
    assert!(cache.evaluate_many(&indices, Some(0)).is_err());
    // split > n is invalid
    assert!(cache.evaluate_many(&indices, Some(10)).is_err());
}

#[test]
fn test_ttcache_evaluate_many_wrong_index_length_errors() {
    let tt = SimpleTensorTrain::<f64>::constant(&[2, 3], 1.0);
    let mut cache = TTCache::new(&tt);

    assert!(cache.evaluate_many(&[vec![0]], Some(1)).is_err());
    assert!(cache.evaluate_many(&[vec![0, 0, 0]], Some(1)).is_err());
}

#[test]
fn test_ttcache_evaluate_many_with_explicit_split() {
    let tt = SimpleTensorTrain::<f64>::constant(&[2, 3, 2], 2.0);
    let mut cache = TTCache::new(&tt);
    let indices = vec![vec![0, 0, 0], vec![1, 2, 1]];
    let results = cache.evaluate_many(&indices, Some(1)).unwrap();
    assert_eq!(results.len(), 2);
    for r in &results {
        assert!((*r - 2.0).abs() < 1e-10);
    }
}

#[test]
fn test_with_site_dims_mismatch_length() {
    let tt = SimpleTensorTrain::<f64>::constant(&[2, 3], 1.0);
    // Wrong number of site_dims entries
    assert!(TTCache::with_site_dims(&tt, vec![vec![2]]).is_err());
}

#[test]
fn test_with_site_dims_rejects_empty_site_dimensions() {
    let tt = SimpleTensorTrain::<f64>::constant(&[1], 1.0);
    let error = TTCache::with_site_dims(&tt, vec![Vec::new()]).unwrap_err();
    assert!(error.to_string().contains("at least one dimension"));
}

#[test]
fn test_with_site_dims_mismatch_product() {
    let tt = SimpleTensorTrain::<f64>::constant(&[2, 3], 1.0);
    // Product doesn't match site dim
    assert!(TTCache::with_site_dims(&tt, vec![vec![3], vec![3]]).is_err());
}

#[test]
fn test_with_site_dims_rejects_product_overflow() {
    let tt = SimpleTensorTrain::<f64>::constant(&[2], 1.0);
    let error = TTCache::with_site_dims(&tt, vec![vec![usize::MAX, 2]]).unwrap_err();
    assert!(error.to_string().contains("overflows usize"));
}

#[test]
fn with_site_dims_evaluate_many_expects_one_flat_index_per_site() {
    let mut tensor = tensor3_zeros(1, 6, 1).unwrap();
    for flat in 0..6 {
        tensor.set3(0, flat, 0, (flat + 1) as f64);
    }
    let tt = SimpleTensorTrain::new(vec![tensor]).unwrap();
    let mut cache = TTCache::with_site_dims(&tt, vec![vec![2, 3]]).unwrap();

    // Multi-component logical coordinates for the single physical site are
    // rejected as a length mismatch; callers must pass one flat index per site.
    let error = cache.evaluate_many(&[vec![1, 2]], None).unwrap_err();
    assert!(matches!(
        error,
        SimpleTensorTrainError::IndexLengthMismatch {
            expected: 1,
            got: 2
        }
    ));

    // Passing a single flat index in 0..6 evaluates that site slot directly.
    assert_eq!(cache.evaluate_many(&[vec![5]], None).unwrap(), vec![6.0]);
}

#[test]
fn find_split_heuristic() {
    let tt = SimpleTensorTrain::<f64>::constant(&[2, 2, 2, 2], 1.0);
    let cache = TTCache::new(&tt);

    // Indices where split=1 is optimal:
    // Heuristic checks 1/4=1, 1/2=2, 3/4=3
    // split=1: unique_left=2, unique_right=2, total=4
    // split=2: unique_left=4, unique_right=1, total=5
    // split=3: unique_left=4, unique_right=1, total=5
    let indices = vec![
        vec![0, 0, 0, 0],
        vec![0, 1, 0, 0],
        vec![1, 0, 0, 0],
        vec![1, 1, 0, 0],
    ];

    let split = cache.find_split_heuristic(&indices);
    assert_eq!(split, 1);

    // Indices where split=3 is optimal:
    // split=1: unique_left=1, unique_right=4, total=5
    // split=2: unique_left=1, unique_right=4, total=5
    // split=3: unique_left=2, unique_right=2, total=4
    let indices2 = vec![
        vec![0, 0, 0, 0],
        vec![0, 0, 0, 1],
        vec![0, 0, 1, 0],
        vec![0, 0, 1, 1],
    ];

    let split2 = cache.find_split_heuristic(&indices2);
    assert_eq!(split2, 3);
}

/// The key width must count `ceil(log2(dim))` bits per site, so a binary site
/// costs one bit. 700 and 1024 binary sites were rejected before that fix
/// (700 sites need 1400 bits with the old over-estimate, and the first split
/// candidate of a 700-site space left a 525-site half at 1050 bits).
#[test]
fn test_key_width_boundary_for_binary_sites() {
    for sites in [700usize, 1024] {
        let tt = SimpleTensorTrain::<f64>::constant(&vec![2usize; sites], 3.0);
        let mut cache = TTCache::new(&tt);
        assert_eq!(
            cache.evaluate_many(&[vec![0usize; sites]], None).unwrap(),
            vec![3.0],
            "{sites} binary sites"
        );
        let mut edges = vec![0usize; sites];
        edges[0] = 1;
        edges[sites - 1] = 1;
        assert_eq!(
            cache.evaluate_many(&[edges], None).unwrap(),
            vec![3.0],
            "{sites} binary sites"
        );
    }
}

#[test]
fn batch_cache_supports_keys_wider_than_1024_bits() {
    let n = 1370;
    let mut tensors = Vec::with_capacity(n);
    for site in 0..n {
        let mut tensor = tensor3_zeros(1, 2, 1).unwrap();
        tensor.set3(0, 0, 0, 1.0);
        tensor.set3(
            0,
            1,
            0,
            if site == 0 {
                2.0
            } else if site == 1024 {
                5.0
            } else if site == n - 1 {
                3.0
            } else {
                1.0
            },
        );
        tensors.push(tensor);
    }
    let tt = SimpleTensorTrain::new(tensors).unwrap();
    let mut indices = vec![vec![0; n]; 5];
    indices[1][0] = 1;
    indices[2][1024] = 1;
    indices[3][n - 1] = 1;
    indices[4][0] = 1;
    indices[4][1024] = 1;
    indices[4][n - 1] = 1;
    let mut cache = TTCache::new(&tt);
    for split in [None, Some(1050), Some(n - 1050), Some(n)] {
        assert_eq!(
            cache.evaluate_many(&indices, split).unwrap(),
            vec![1.0, 2.0, 5.0, 3.0, 30.0]
        );
    }
}

#[test]
fn integer_cache_keys_preserve_mixed_dimensions_and_partial_lengths() {
    let tensors = [3, 1, 5, 2]
        .into_iter()
        .map(|dim| {
            let mut tensor = tensor3_zeros(1, dim, 1).unwrap();
            for index in 0..dim {
                tensor.set3(0, index, 0, (index + 1) as f64);
            }
            tensor
        })
        .collect();
    let tt = SimpleTensorTrain::new(tensors).unwrap();
    let mut cache =
        TTCache::with_site_dims(&tt, vec![vec![3], vec![1], vec![5], vec![1, 2]]).unwrap();
    for _ in 0..2 {
        assert_eq!(cache.evaluate_left(&[]).unwrap(), vec![1.0]);
        assert_eq!(cache.evaluate_left(&[2]).unwrap(), vec![3.0]);
        assert_eq!(cache.evaluate_left(&[2, 0]).unwrap(), vec![3.0]);
        assert_eq!(cache.evaluate_left(&[2, 0, 4]).unwrap(), vec![15.0]);
        assert_eq!(cache.evaluate_left(&[2, 0, 4, 1]).unwrap(), vec![30.0]);
        assert_eq!(cache.evaluate_right(&[]).unwrap(), vec![1.0]);
        assert_eq!(cache.evaluate_right(&[1]).unwrap(), vec![2.0]);
        assert_eq!(cache.evaluate_right(&[4, 1]).unwrap(), vec![10.0]);
        assert_eq!(cache.evaluate_right(&[0, 4, 1]).unwrap(), vec![10.0]);
        assert_eq!(cache.evaluate_right(&[2, 0, 4, 1]).unwrap(), vec![30.0]);
        for split in [None, Some(1), Some(2), Some(3), Some(4)] {
            assert_eq!(
                cache
                    .evaluate_many(
                        &[vec![0, 0, 0, 0], vec![2, 0, 4, 1], vec![1, 0, 2, 0]],
                        split
                    )
                    .unwrap(),
                vec![1.0, 30.0, 6.0]
            );
        }
        for (left, index, site, max) in [(true, vec![0, 1], 1, 1), (false, vec![5, 0], 2, 5)] {
            let error = if left {
                cache.evaluate_left(&index)
            } else {
                cache.evaluate_right(&index)
            }
            .unwrap_err();
            assert!(
                matches!(error, SimpleTensorTrainError::IndexOutOfBounds { site: s, index: i, max: m } if s == site && i == index[if left { 1 } else { 0 }] && m == max)
            );
        }
        cache.clear_cache();
        assert!(cache.cache_left.iter().all(|c| c.is_empty()));
        assert!(cache.cache_right.iter().all(|c| c.is_empty()));
    }
}

#[test]
fn cache_allows_partial_evaluation_around_zero_dimension_site() {
    let tt = SimpleTensorTrain::<f64>::zeros(&[2, 0, 3]);
    let mut cache = TTCache::new(&tt);
    assert_eq!(cache.evaluate_left(&[1]).unwrap(), vec![0.0]);
    assert_eq!(cache.evaluate_right(&[2]).unwrap(), vec![0.0]);
    assert!(matches!(
        cache.evaluate_left(&[1, 0]),
        Err(SimpleTensorTrainError::IndexOutOfBounds {
            site: 1,
            max: 0,
            ..
        })
    ));
    assert!(matches!(
        cache.evaluate_right(&[0, 2]),
        Err(SimpleTensorTrainError::IndexOutOfBounds {
            site: 1,
            max: 0,
            ..
        })
    ));
}

#[test]
fn full_left_batch_preserves_order_duplicates_and_arithmetic() {
    fn check<T: TTScalar<Real = f64> + PartialEq + std::fmt::Debug>(value: impl Fn(f64) -> T) {
        let tensors = (0..5)
            .map(|site| {
                let l = if site == 0 { 1 } else { 3 };
                let r = if site == 4 { 1 } else { 3 };
                Tensor3::from_fn([l, 2, r], |[l, s, r]| {
                    value(((1 + site + 3 * l + 5 * s + 7 * r) as f64).sin())
                })
                .unwrap()
            })
            .collect();
        let tt = SimpleTensorTrain::new(tensors).unwrap();
        let indices = vec![
            vec![1, 1, 0, 1, 0],
            vec![0, 1, 0, 0, 0],
            vec![1, 1, 0, 1, 0],
            vec![0, 0, 0, 0, 0],
            vec![1, 1, 0, 1, 1],
        ];
        let expected: Vec<_> = indices
            .iter()
            .map(|i| T::zero() + tt.evaluate(i).unwrap() * T::one())
            .collect();
        let mut cache = TTCache::new(&tt);
        for _ in 0..2 {
            assert_eq!(
                cache.evaluate_many(&indices, Some(tt.len())).unwrap(),
                expected
            );
            assert!(cache.cache_left.iter().all(|c| c.is_empty()));
            assert!(cache.cache_right.iter().all(|c| c.is_empty()));
            cache.evaluate_left(&indices[0][..2]).unwrap();
            assert_eq!(
                cache.evaluate_many(&indices, Some(tt.len())).unwrap(),
                expected
            );
            cache.clear_cache();
        }
    }
    check(|x| x);
    check(|x| num_complex::Complex64::new(x, x * 0.3));
}

#[test]
fn full_left_batch_checks_single_site_and_malformed_bonds() {
    let tt = SimpleTensorTrain::constant(&[3], -2.0_f64);
    assert_eq!(
        TTCache::new(&tt)
            .evaluate_many(&[vec![2], vec![0], vec![2]], Some(1))
            .unwrap(),
        vec![-2.0; 3]
    );
    assert!(TTCache::new(&tt)
        .evaluate_many(&[vec![3]], Some(1))
        .is_err());
    for tensors in [
        vec![
            tensor3_zeros(1, 2, 2).unwrap(),
            tensor3_zeros(3, 2, 1).unwrap(),
        ],
        vec![tensor3_zeros(1, 2, 2).unwrap()],
        vec![tensor3_zeros(2, 2, 1).unwrap()],
    ] {
        let mut tt = SimpleTensorTrain::<f64>::constant(&vec![2; tensors.len()], 1.0);
        tt.site_tensors_mut().clone_from_slice(&tensors);
        let error = TTCache::new(&tt)
            .evaluate_many(&[vec![0; tensors.len()]], Some(tensors.len()))
            .unwrap_err();
        assert!(matches!(
            error,
            SimpleTensorTrainError::InvalidOperation { .. }
        ));
    }
}

/// Reference implementation of `evaluate_many` using per-point recursive
/// `evaluate_left` / `evaluate_right`, matching the pre-BLAS3 behavior.
fn evaluate_many_reference<T: TTScalar>(
    cache: &mut TTCache<T>,
    indices: &[MultiIndex],
    split: Option<usize>,
) -> Result<Vec<T>> {
    if indices.is_empty() {
        return Ok(Vec::new());
    }
    let n = cache.len();
    if n == 0 {
        return Err(SimpleTensorTrainError::Empty);
    }
    let split = match split {
        Some(s) => s,
        None => cache.find_split_heuristic(indices),
    };
    if split == 0 || split > n {
        return Err(SimpleTensorTrainError::InvalidOperation {
            message: format!("Invalid split position: {split} (n_sites={n})"),
        });
    }
    if split == n {
        return cache.evaluate_many_full_left(indices);
    }
    let mut results = Vec::with_capacity(indices.len());
    for idx in indices {
        let left = cache.evaluate_left(&idx[..split])?;
        let right = cache.evaluate_right(&idx[split..])?;
        if left.len() != right.len() {
            return Err(SimpleTensorTrainError::InvalidOperation {
                message: format!(
                    "Final environment has {} left and {} right elements, expected equal lengths",
                    left.len(),
                    right.len()
                ),
            });
        }
        results.push(
            left.iter()
                .zip(right.iter())
                .fold(T::zero(), |acc, (&l, &r)| acc + l * r),
        );
    }
    Ok(results)
}

fn actual_retained_bytes<T: TTScalar>(cache: &TTCache<T>) -> usize {
    let left_elems: usize = cache
        .cache_left
        .iter()
        .flat_map(|m| m.values())
        .map(Vec::len)
        .sum();
    let right_elems: usize = cache
        .cache_right
        .iter()
        .flat_map(|m| m.values())
        .map(Vec::len)
        .sum();
    (left_elems + right_elems) * std::mem::size_of::<T>()
}

#[test]
fn default_budget_matches_treetn_64_mib() {
    let tt = two_site_tt();
    assert_eq!(DEFAULT_TT_CACHE_MAX_BYTES, 64 * 1024 * 1024);
    let cache = TTCache::new(&tt);
    assert_eq!(cache.max_cache_bytes(), DEFAULT_TT_CACHE_MAX_BYTES);
    assert_eq!(cache.cached_bytes(), 0);
    assert_eq!(cache.cached_entries(), 0);

    let custom = TTCache::with_site_dims(&tt, vec![vec![2], vec![3]]).unwrap();
    assert_eq!(custom.max_cache_bytes(), DEFAULT_TT_CACHE_MAX_BYTES);
}

#[test]
fn budget_admits_at_exact_limit_and_refuses_overflow() {
    let tt = two_site_tt();
    let entry_bytes = 2 * std::mem::size_of::<f64>();
    assert_eq!(entry_bytes, 16);
    let mut cache = TTCache::new(&tt).with_max_cache_bytes(entry_bytes);

    let v0 = cache.evaluate_left(&[0]).unwrap();
    assert_eq!(v0, vec![1.0, 0.5]);
    assert_eq!(cache.cached_bytes(), 16);
    assert_eq!(cache.cached_entries(), 1);
    assert_eq!(cache.counters.hits, 0);
    assert_eq!(cache.counters.misses, 1);
    assert_eq!(cache.counters.refused, 0);

    // Second distinct prefix needs 16 more bytes -> exceeds 16-byte budget.
    let v1 = cache.evaluate_left(&[1]).unwrap();
    assert_eq!(v1, vec![2.0, 1.0]);
    assert_eq!(cache.cached_bytes(), 16);
    assert_eq!(cache.cached_entries(), 1);
    assert_eq!(cache.counters.hits, 0);
    assert_eq!(cache.counters.misses, 2);
    assert_eq!(cache.counters.refused, 1);
    assert_eq!(actual_retained_bytes(&cache), cache.cached_bytes());

    // Refused entry is not stored, so repeating it misses and is refused again.
    let v1_again = cache.evaluate_left(&[1]).unwrap();
    assert_eq!(v1_again, vec![2.0, 1.0]);
    assert_eq!(cache.counters.hits, 0);
    assert_eq!(cache.counters.misses, 3);
    assert_eq!(cache.counters.refused, 2);
}

#[test]
fn budget_is_append_only_without_eviction() {
    let tt = two_site_tt();
    let mut cache = TTCache::new(&tt).with_max_cache_bytes(16);

    assert_eq!(cache.evaluate_left(&[0]).unwrap(), vec![1.0, 0.5]);
    assert_eq!(cache.evaluate_left(&[1]).unwrap(), vec![2.0, 1.0]);
    assert_eq!(cache.cached_bytes(), 16);
    assert_eq!(cache.cached_entries(), 1);

    // First entry must still be present (append-only, never evicted).
    assert_eq!(cache.evaluate_left(&[0]).unwrap(), vec![1.0, 0.5]);
    assert_eq!(cache.counters.hits, 1);
    assert_eq!(cache.counters.misses, 2);
    assert_eq!(cache.counters.refused, 1);

    // Lowering the budget keeps already-retained entries and refuses new ones.
    let mut shrunk = cache.with_max_cache_bytes(8);
    assert_eq!(shrunk.cached_bytes(), 16);
    assert_eq!(shrunk.evaluate_left(&[0]).unwrap(), vec![1.0, 0.5]);
    assert_eq!(shrunk.counters.hits, 2);
    assert_eq!(shrunk.evaluate_left(&[1]).unwrap(), vec![2.0, 1.0]);
    assert_eq!(shrunk.counters.refused, 2);
    assert_eq!(shrunk.cached_bytes(), 16);
}

#[test]
fn right_environment_shares_budget_and_admission_gate() {
    let tt = two_site_tt();
    let mut cache = TTCache::new(&tt).with_max_cache_bytes(16);

    let r0 = cache.evaluate_right(&[0]).unwrap();
    assert_eq!(r0, vec![1.0, 2.0]);
    assert_eq!(cache.cached_bytes(), 16);
    assert_eq!(cache.cached_entries(), 1);
    assert_eq!(cache.counters.misses, 1);
    assert_eq!(cache.counters.refused, 0);

    // Second right suffix exceeds the 16-byte budget and is refused.
    let r1 = cache.evaluate_right(&[1]).unwrap();
    assert_eq!(r1, vec![2.0, 3.0]);
    assert_eq!(cache.cached_bytes(), 16);
    assert_eq!(cache.cached_entries(), 1);
    assert_eq!(cache.counters.misses, 2);
    assert_eq!(cache.counters.refused, 1);

    // Left prefix shares the same 16-byte budget and is also refused.
    let l0 = cache.evaluate_left(&[0]).unwrap();
    assert_eq!(l0, vec![1.0, 0.5]);
    assert_eq!(cache.cached_bytes(), 16);
    assert_eq!(cache.cached_entries(), 1);
    assert_eq!(cache.counters.refused, 2);

    // Original right entry is still retained and hits.
    assert_eq!(cache.evaluate_right(&[0]).unwrap(), vec![1.0, 2.0]);
    assert_eq!(cache.counters.hits, 1);
}

#[test]
fn zero_budget_retains_nothing_and_matches_unbounded() {
    let tt = two_site_tt();
    let mut unbounded = TTCache::new(&tt).with_max_cache_bytes(usize::MAX);
    let mut zero = TTCache::new(&tt).with_max_cache_bytes(0);

    assert_eq!(zero.evaluate_left(&[]).unwrap(), vec![1.0]);
    assert_eq!(zero.evaluate_right(&[]).unwrap(), vec![1.0]);
    assert_eq!(zero.counters.hits, 0);
    assert_eq!(zero.counters.misses, 0);
    assert_eq!(zero.counters.refused, 0);

    let all_indices: Vec<MultiIndex> = (0..2)
        .flat_map(|i0| (0..3).map(move |i1| vec![i0, i1]))
        .collect();
    for idx in &all_indices {
        assert_eq!(
            zero.evaluate(idx).unwrap(),
            unbounded.evaluate(idx).unwrap()
        );
    }
    assert_eq!(zero.cached_bytes(), 0);
    assert_eq!(zero.cached_entries(), 0);
    assert_eq!(zero.counters.hits, 0);
    assert!(zero.counters.refused > 0);

    let batch_zero = zero.evaluate_many(&all_indices, Some(1)).unwrap();
    let batch_unbounded = unbounded.evaluate_many(&all_indices, Some(1)).unwrap();
    assert_eq!(batch_zero, batch_unbounded);
    assert_eq!(zero.cached_bytes(), 0);
    assert_eq!(zero.cached_entries(), 0);
}

#[test]
fn clear_cache_resets_cached_bytes_and_preserves_cumulative_counters() {
    let tt = two_site_tt();
    let mut cache = TTCache::new(&tt).with_max_cache_bytes(16);

    assert_eq!(cache.evaluate_left(&[0]).unwrap(), vec![1.0, 0.5]);
    assert_eq!(cache.evaluate_left(&[1]).unwrap(), vec![2.0, 1.0]);
    assert_eq!(cache.cached_bytes(), 16);
    assert_eq!(cache.cached_entries(), 1);
    assert_eq!(cache.counters.misses, 2);
    assert_eq!(cache.counters.refused, 1);

    cache.clear_cache();
    assert_eq!(cache.cached_bytes(), 0);
    assert_eq!(cache.cached_entries(), 0);
    assert_eq!(cache.counters.misses, 2);
    assert_eq!(cache.counters.refused, 1);

    // Budget is now free again, so `[1]` can be admitted.
    assert_eq!(cache.evaluate_left(&[1]).unwrap(), vec![2.0, 1.0]);
    assert_eq!(cache.cached_bytes(), 16);
    assert_eq!(cache.cached_entries(), 1);
    assert_eq!(cache.counters.misses, 3);
    assert_eq!(cache.counters.refused, 1);
    assert_eq!(cache.evaluate_left(&[1]).unwrap(), vec![2.0, 1.0]);
    assert_eq!(cache.counters.hits, 1);
}

#[test]
fn evaluate_many_admits_through_byte_budget_and_counts_hits_misses() {
    let tt = SimpleTensorTrain::<f64>::new(
        (0..4)
            .map(|site| {
                let l = if site == 0 { 1 } else { 3 };
                let r = if site == 3 { 1 } else { 3 };
                Tensor3::from_fn([l, 2, r], |[li, s, ri]| {
                    ((site + 1 + 2 * li + 3 * s + 5 * ri) as f64) * 0.25
                })
                .unwrap()
            })
            .collect(),
    )
    .unwrap();
    let indices = vec![
        vec![0, 0, 0, 0],
        vec![0, 1, 0, 1],
        vec![1, 0, 1, 0],
        vec![1, 1, 1, 1],
        vec![0, 0, 0, 0], // duplicate point in batch
    ];

    // Each retained entry at sites 0..3 has length 3 (24 bytes). Budget for 5 entries = 120 bytes.
    let budget = 5 * 3 * std::mem::size_of::<f64>();
    let mut bounded = TTCache::new(&tt).with_max_cache_bytes(budget);
    let mut reference = TTCache::new(&tt);

    let got = bounded.evaluate_many(&indices, Some(2)).unwrap();
    let expected = evaluate_many_reference(&mut reference, &indices, Some(2)).unwrap();
    for (a, b) in got.iter().zip(&expected) {
        assert!((a - b).abs() < 1e-12, "got {a}, expected {b}");
    }
    assert_eq!(bounded.cached_bytes(), budget);
    assert_eq!(actual_retained_bytes(&bounded), bounded.cached_bytes());
    assert_eq!(bounded.cached_entries(), 5);
    assert!(bounded.counters.refused > 0);
    assert!(bounded.counters.misses > 0);

    // On an unbounded cache, a second identical evaluate_many hits every top-level entry.
    let mut unbounded = TTCache::new(&tt);
    let first = unbounded.evaluate_many(&indices, Some(2)).unwrap();
    let misses_after_first = unbounded.counters.misses;
    let refused_after_first = unbounded.counters.refused;
    let bytes_after_first = unbounded.cached_bytes();
    assert_eq!(actual_retained_bytes(&unbounded), bytes_after_first);
    assert_eq!(refused_after_first, 0);

    let second = unbounded.evaluate_many(&indices, Some(2)).unwrap();
    assert_eq!(first, second);
    assert_eq!(unbounded.counters.misses, misses_after_first);
    assert_eq!(unbounded.counters.refused, 0);
    // 4 unique left prefixes + 4 unique right suffixes -> 8 warm top-level hits.
    assert_eq!(unbounded.counters.hits, 8);
}

fn random_tt<T: TTScalar>(
    site_dims: &[usize],
    bond_dim: usize,
    seed: u64,
    make_scalar: impl Fn(&mut ChaCha8Rng, f64) -> T,
) -> SimpleTensorTrain<T> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n = site_dims.len();
    let tensors = (0..n)
        .map(|site| {
            let l = if site == 0 { 1 } else { bond_dim };
            let r = if site + 1 == n { 1 } else { bond_dim };
            let scale = 1.0 / (l as f64).sqrt();
            Tensor3::from_fn([l, site_dims[site], r], |_| make_scalar(&mut rng, scale)).unwrap()
        })
        .collect();
    SimpleTensorTrain::new(tensors).unwrap()
}

fn assert_gemm_batch_matches_reference<T>(
    label: &str,
    tt: &SimpleTensorTrain<T>,
    indices: &[MultiIndex],
    tol: f64,
) where
    T: TTScalar + std::fmt::Debug,
{
    for split in [
        None,
        Some(1),
        Some(tt.len() / 2),
        Some(tt.len() - 1),
        Some(tt.len()),
    ] {
        let mut ref_cache = TTCache::new(tt);
        let expected = evaluate_many_reference(&mut ref_cache, indices, split).unwrap();

        // 1) Cold cache
        let mut cold = TTCache::new(tt);
        let got_cold = cold.evaluate_many(indices, split).unwrap();
        assert_eq!(got_cold.len(), expected.len());
        let mut max_rel = 0.0f64;
        for (i, (&g, &e)) in got_cold.iter().zip(&expected).enumerate() {
            let diff = (g - e).abs_val();
            let scale = e.abs_val().max(1.0);
            let rel = diff / scale;
            max_rel = max_rel.max(rel);
            assert!(
                rel <= tol,
                "{label} cold split={split:?} idx={i}: got={g:?}, expected={e:?}, rel={rel:.3e}"
            );
        }
        assert_eq!(actual_retained_bytes(&cold), cold.cached_bytes());

        // 2) Warm cache (100% hit on non-full splits)
        let got_warm = cold.evaluate_many(indices, split).unwrap();
        for (i, (&g, &c)) in got_warm.iter().zip(&got_cold).enumerate() {
            let diff = (g - c).abs_val();
            assert!(
                diff <= 1e-15 * c.abs_val().max(1.0),
                "{label} warm split={split:?} idx={i}: warm={g:?}, cold={c:?}"
            );
        }

        // 3) Partial hit cache (pre-warm first half)
        let mut partial = TTCache::new(tt);
        let half = indices.len() / 2;
        let _ = partial.evaluate_many(&indices[..half], split).unwrap();
        let got_partial = partial.evaluate_many(indices, split).unwrap();
        for (i, (&g, &e)) in got_partial.iter().zip(&expected).enumerate() {
            let rel = (g - e).abs_val() / e.abs_val().max(1.0);
            assert!(
                rel <= tol,
                "{label} partial split={split:?} idx={i}: got={g:?}, expected={e:?}, rel={rel:.3e}"
            );
        }
        assert_eq!(actual_retained_bytes(&partial), partial.cached_bytes());

        // 4) Zero-budget cache (no persistent retention)
        let mut zero = TTCache::new(tt).with_max_cache_bytes(0);
        let got_zero = zero.evaluate_many(indices, split).unwrap();
        assert_eq!(zero.cached_bytes(), 0);
        assert_eq!(zero.cached_entries(), 0);
        for (i, (&g, &e)) in got_zero.iter().zip(&expected).enumerate() {
            let rel = (g - e).abs_val() / e.abs_val().max(1.0);
            assert!(
                rel <= tol,
                "{label} zero-budget split={split:?} idx={i}: got={g:?}, expected={e:?}, rel={rel:.3e}"
            );
        }

        // 5) Partial-budget cache (fills mid-sweep on non-full splits)
        if cold.cached_bytes() >= 2 * std::mem::size_of::<T>() {
            let partial_budget = cold.cached_bytes() / 2;
            let mut capped = TTCache::new(tt).with_max_cache_bytes(partial_budget);
            let got_capped = capped.evaluate_many(indices, split).unwrap();
            assert!(capped.cached_bytes() <= partial_budget);
            assert_eq!(actual_retained_bytes(&capped), capped.cached_bytes());
            assert!(capped.counters.refused > 0);
            for (i, (&g, &e)) in got_capped.iter().zip(&expected).enumerate() {
                let rel = (g - e).abs_val() / e.abs_val().max(1.0);
                assert!(
                    rel <= tol,
                    "{label} capped split={split:?} idx={i}: got={g:?}, expected={e:?}, rel={rel:.3e}"
                );
            }
        }
    }
}

#[test]
fn evaluate_many_gemm_matches_reference_f64_and_complex64() {
    let site_dims = [2, 3, 2, 2, 2, 3, 2, 2];
    let bond_dim = 16;
    // Confirm the test fixture crosses the GEMM dispatch threshold.
    assert!(batched::should_use_gemm(16, bond_dim, bond_dim));

    let mut rng = ChaCha8Rng::seed_from_u64(999);
    let mut indices: Vec<MultiIndex> = (0..96)
        .map(|_| site_dims.iter().map(|&d| rng.random_range(0..d)).collect())
        .collect();
    // Add duplicate points to exercise batch-internal deduplication.
    indices.push(indices[0].clone());
    indices.push(indices[17].clone());

    let tt_f64 = random_tt(&site_dims, bond_dim, 627, |r, scale| {
        (r.random::<f64>() * 2.0 - 1.0) * scale
    });
    assert_gemm_batch_matches_reference("f64", &tt_f64, &indices, 1e-12);

    let tt_c64 = random_tt(&site_dims, bond_dim, 628, |r, scale| {
        Complex64::new(
            (r.random::<f64>() * 2.0 - 1.0) * scale,
            (r.random::<f64>() * 2.0 - 1.0) * scale,
        )
    });
    assert_gemm_batch_matches_reference("c64", &tt_c64, &indices, 1e-12);
}

#[test]
fn evaluate_many_large_site_dim_uses_hashmap_grouping() {
    // site_dim = 70 > 64 exercises the FxHashMap grouping branch.
    let site_dims = [2, 70, 70, 2];
    let tt = random_tt(&site_dims, 8, 700, |r, scale| {
        (r.random::<f64>() * 2.0 - 1.0) * scale
    });
    let mut rng = ChaCha8Rng::seed_from_u64(701);
    let indices: Vec<MultiIndex> = (0..40)
        .map(|_| {
            vec![
                rng.random_range(0..2),
                rng.random_range(0..70),
                rng.random_range(0..70),
                rng.random_range(0..2),
            ]
        })
        .collect();
    assert_gemm_batch_matches_reference("large_site_dim", &tt, &indices, 1e-12);
}

#[test]
fn evaluate_many_rejects_malformed_interior_bonds() {
    // Left interior bond mismatch: core 0 has right_dim=16, core 1 has left_dim=15.
    let bad_left = vec![
        tensor3_zeros::<f64>(1, 2, 16).unwrap(),
        tensor3_zeros::<f64>(15, 2, 16).unwrap(),
        tensor3_zeros::<f64>(16, 2, 1).unwrap(),
    ];
    let mut tt_left = SimpleTensorTrain::<f64>::constant(&[2, 2, 2], 1.0);
    tt_left.site_tensors_mut().clone_from_slice(&bad_left);
    let mut cache_left = TTCache::new(&tt_left);
    let err_left = cache_left
        .evaluate_many(&[vec![0, 0, 0], vec![1, 0, 1]], Some(2))
        .unwrap_err();
    match err_left {
        SimpleTensorTrainError::InvalidOperation { message } => {
            assert!(
                message.contains("row vector length mismatch"),
                "unexpected error message: {message}"
            );
        }
        other => panic!("expected InvalidOperation, got {other:?}"),
    }

    // Right interior bond mismatch: core 1 has right_dim=15, core 2 has left_dim=16.
    let bad_right = vec![
        tensor3_zeros::<f64>(1, 2, 16).unwrap(),
        tensor3_zeros::<f64>(16, 2, 15).unwrap(),
        tensor3_zeros::<f64>(16, 2, 1).unwrap(),
    ];
    let mut tt_right = SimpleTensorTrain::<f64>::constant(&[2, 2, 2], 1.0);
    tt_right.site_tensors_mut().clone_from_slice(&bad_right);
    let mut cache_right = TTCache::new(&tt_right);
    let err_right = cache_right
        .evaluate_many(&[vec![0, 0, 0], vec![1, 0, 1]], Some(1))
        .unwrap_err();
    match err_right {
        SimpleTensorTrainError::InvalidOperation { message } => {
            assert!(
                message.contains("column vector length mismatch"),
                "unexpected error message: {message}"
            );
        }
        other => panic!("expected InvalidOperation, got {other:?}"),
    }
}
