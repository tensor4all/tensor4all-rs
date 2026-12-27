//! Overlapping pair outputs retain original-task selection and exact values.
//!
//! The two original groups are `{x=0}` and `{y=0}`, although the operand
//! partitions are disjoint along the contracted `k`. The analytical product is
//! `(3 [x=0] + 2 [y=0]) * (z+1)`, with an optional common complex scale.

use num_complex::Complex64;
use tensor4all_core::{DynIndex, IdxTensor, TensorElement};
use tensor4all_partitionedtreetn::{
    contract_adaptive, contract_adaptive_selected, BudgetAllocation, PartitionedTreeTN,
    PartitionedTreeTNError, PatchSplitStrategy, PatchingOptions, Projector, SubDomainTreeTN,
    AUTOMATIC_REFINEMENT_LIMIT,
};
use tensor4all_treetn::{contraction::ContractionOptions, SumEngine, TreeTN};

struct Fixture {
    left: PartitionedTreeTN,
    right: PartitionedTreeTN,
    x: DynIndex,
    y: DynIndex,
    z: DynIndex,
    output: Vec<DynIndex>,
}

impl Fixture {
    fn new<T: TensorElement + From<f64>>(
        branched: bool,
        x_dim: usize,
        scale: impl Fn(f64) -> T,
    ) -> Self {
        let k = DynIndex::new_dyn(2);
        let x = DynIndex::new_dyn(x_dim);
        // Full identity matters: x and y share an ID but have different primes.
        let y = x.prime();
        let z = DynIndex::new_dyn(2);
        let (left, right, output) = if branched {
            let mut trees = Vec::new();
            let u = DynIndex::new_dyn(1);
            let v = DynIndex::new_dyn(1);
            let w = DynIndex::new_dyn(1);
            for is_left in [true, false] {
                let bonds: Vec<_> = (0..3).map(|_| DynIndex::new_bond(1).unwrap()).collect();
                let mut root_indices = vec![k.clone()];
                root_indices.extend(bonds.iter().cloned());
                let mut tensors = vec![IdxTensor::from_dense(
                    root_indices,
                    if is_left {
                        vec![scale(1.0); 2]
                    } else {
                        vec![T::from(2.0), T::from(3.0)]
                    },
                )
                .unwrap()];
                let sites = if is_left { [&x, &u, &z] } else { [&v, &y, &w] };
                for (bond, site) in bonds.into_iter().zip(sites) {
                    let values = (0..site.dim)
                        .map(|coordinate| {
                            T::from(if site == &z {
                                (coordinate + 1) as f64
                            } else {
                                1.0
                            })
                        })
                        .collect();
                    tensors.push(IdxTensor::from_dense(vec![bond, site.clone()], values).unwrap());
                }
                trees.push(TreeTN::from_tensors(tensors, vec![0usize, 1, 2, 3]).unwrap());
            }
            (
                trees.remove(0),
                trees.remove(0),
                vec![x.clone(), y.clone(), z.clone(), u, v, w],
            )
        } else {
            let left_values = (0..2)
                .flat_map(|z| {
                    let scale = &scale;
                    (0..x_dim).flat_map(move |_| [scale((z + 1) as f64); 2])
                })
                .collect();
            let right_values = (0..x_dim)
                .flat_map(|_| [T::from(2.0), T::from(3.0)])
                .collect();
            (
                TreeTN::from_tensors(
                    vec![
                        IdxTensor::from_dense(vec![k.clone(), x.clone(), z.clone()], left_values)
                            .unwrap(),
                    ],
                    vec![0usize],
                )
                .unwrap(),
                TreeTN::from_tensors(
                    vec![IdxTensor::from_dense(vec![k.clone(), y.clone()], right_values).unwrap()],
                    vec![0usize],
                )
                .unwrap(),
                vec![x.clone(), y.clone(), z.clone()],
            )
        };
        let patch = |tree: &TreeTN<IdxTensor, usize>, entries| {
            SubDomainTreeTN::new(tree.clone(), Projector::from_pairs(entries).unwrap()).unwrap()
        };
        let left = PartitionedTreeTN::from_subdomains(vec![
            patch(&left, vec![(k.clone(), 0)]),
            patch(&left, vec![(k.clone(), 1), (x.clone(), 0)]),
        ])
        .unwrap();
        let right = PartitionedTreeTN::from_subdomains(vec![
            patch(&right, vec![(k.clone(), 0), (y.clone(), 0)]),
            patch(&right, vec![(k, 1)]),
        ])
        .unwrap();
        Self {
            left,
            right,
            x,
            y,
            z,
            output,
        }
    }

    fn key(&self, is_x: bool) -> Projector {
        Projector::from_pairs([(if is_x { &self.x } else { &self.y }.clone(), 0)]).unwrap()
    }

    fn expected<T: TensorElement>(
        &self,
        scale: impl Fn(f64) -> T,
        x_term: bool,
        y_term: bool,
    ) -> IdxTensor {
        let values = (1..=2)
            .flat_map(|z| {
                let scale = &scale;
                (0..self.y.dim).flat_map(move |y| {
                    (0..self.x.dim).map(move |x| {
                        scale(
                            z as f64
                                * (if x_term && x == 0 { 3.0 } else { 0.0 }
                                    + if y_term && y == 0 { 2.0 } else { 0.0 }),
                        )
                    })
                })
            })
            .collect();
        IdxTensor::from_dense(self.output.clone(), values).unwrap()
    }
}

fn options(fixture: &Fixture, cap: Option<usize>, engine: SumEngine) -> PatchingOptions {
    PatchingOptions {
        cutoff: 0.0,
        allocation: BudgetAllocation::Volume,
        max_bond_dim: cap,
        patch_order: vec![fixture.z.clone()],
        split_strategy: PatchSplitStrategy::Sequential,
        sum_engine: engine,
        group_sum_limit_bytes: tensor4all_partitionedtreetn::DEFAULT_GROUP_SUM_LIMIT_BYTES,
    }
}

fn assert_values(actual: &PartitionedTreeTN, expected: &IdxTensor) {
    let dense = actual.to_treetn().unwrap().to_dense().unwrap();
    let error = dense.sub(expected).unwrap().maxabs().unwrap();
    assert!(error < 1e-10, "dense residual {error:e}");
}

fn check_overlap<T: TensorElement + From<f64>>(scale: impl Fn(f64) -> T + Copy) {
    for branched in [false, true] {
        let fixture = Fixture::new(branched, 2, scale);
        let method = ContractionOptions::zipup();
        for engine in [SumEngine::Binary, SumEngine::Nary] {
            for cap in [None, Some(1)] {
                let options = options(&fixture, cap, engine);
                let full = contract_adaptive(&fixture.left, &fixture.right, &0, &method, &options)
                    .unwrap();
                assert_values(&full, &fixture.expected(scale, true, true));
                assert_eq!(full.len(), if cap.is_some() { 6 } else { 3 });
                assert!(full
                    .iter()
                    .all(|(key, _)| key.is_projected_at(&fixture.x)
                        && key.is_projected_at(&fixture.y)));

                let wanted = [fixture.key(true), fixture.key(false)];
                let all = contract_adaptive_selected(
                    &fixture.left,
                    &fixture.right,
                    &0,
                    &method,
                    &options,
                    &wanted,
                )
                .unwrap();
                assert_values(&all, &fixture.expected(scale, true, true));
                assert_eq!(
                    full.iter()
                        .map(|(key, _)| key)
                        .collect::<std::collections::HashSet<_>>(),
                    all.iter().map(|(key, _)| key).collect()
                );

                for select_x in [true, false] {
                    let key = fixture.key(select_x);
                    let selected = contract_adaptive_selected(
                        &fixture.left,
                        &fixture.right,
                        &0,
                        &method,
                        &options,
                        &[key.clone(), key.clone()],
                    )
                    .unwrap();
                    assert_values(&selected, &fixture.expected(scale, select_x, !select_x));
                    assert_eq!(selected.len(), if cap.is_some() { 2 } else { 1 });
                    assert!(selected.iter().all(|(child, _)| child.is_subset_of(&key)));
                }
            }
        }

        let reverse = |partition: &PartitionedTreeTN| {
            let mut patches: Vec<_> = partition.values().cloned().collect();
            patches.reverse();
            PartitionedTreeTN::from_subdomains(patches).unwrap()
        };
        let reversed_left = reverse(&fixture.left);
        let reversed_right = reverse(&fixture.right);
        let options = options(&fixture, None, SumEngine::Binary);
        let reversed =
            contract_adaptive(&reversed_left, &reversed_right, &0, &method, &options).unwrap();
        assert_values(&reversed, &fixture.expected(scale, true, true));
        // A descendant of an original key is not itself an original selected key.
        let descendant = fixture.key(true).intersection(&fixture.key(false)).unwrap();
        let absent = contract_adaptive_selected(
            &fixture.left,
            &fixture.right,
            &0,
            &method,
            &options,
            &[descendant],
        )
        .unwrap();
        assert!(absent.is_empty());
    }
}

#[test]
fn real_overlap_and_selection_match_analytical_values_on_branched_and_edgeless_trees() {
    check_overlap(|value| value);
}

#[test]
fn complex_overlap_and_selection_match_analytical_values_on_branched_and_edgeless_trees() {
    check_overlap(|value| Complex64::new(value, 0.5 * value));
}

#[test]
fn oversized_overlap_grid_returns_typed_error_but_single_selected_key_needs_no_refinement() {
    let fixture = Fixture::new(false, 2049, |value| value);
    let expected_atoms = 2 * fixture.x.dim - 1;
    assert!(expected_atoms > AUTOMATIC_REFINEMENT_LIMIT);
    let method = ContractionOptions::zipup();
    let options = options(&fixture, None, SumEngine::Binary);
    assert!(matches!(
        contract_adaptive(&fixture.left, &fixture.right, &0, &method, &options),
        Err(PartitionedTreeTNError::RefinementTooLarge { atoms, limit })
            if atoms == expected_atoms && limit == AUTOMATIC_REFINEMENT_LIMIT
    ));
    // y has the same dimension as x. Selecting x=0 leaves y free and must
    // exclude the original y=0 group's contribution at x=y=0.
    let selected = contract_adaptive_selected(
        &fixture.left,
        &fixture.right,
        &0,
        &method,
        &options,
        &[fixture.key(true)],
    )
    .unwrap();
    assert_eq!(selected.len(), 1);
    let key = fixture.key(true);
    let patch = selected.get(&key).unwrap();
    assert!((patch.norm_squared().unwrap() - 45.0 * fixture.y.dim as f64).abs() < 1e-7);
}

fn bit_chain(k: &DynIndex, k_values: [f64; 2], bits: &[DynIndex]) -> TreeTN<IdxTensor, usize> {
    let bonds: Vec<DynIndex> = (0..bits.len())
        .map(|_| DynIndex::new_bond(1).unwrap())
        .collect();
    let mut tensors = Vec::with_capacity(bits.len() + 1);
    tensors
        .push(IdxTensor::from_dense(vec![k.clone(), bonds[0].clone()], k_values.to_vec()).unwrap());
    for (i, bit) in bits.iter().enumerate() {
        let mut inds = vec![bonds[i].clone(), bit.clone()];
        if i + 1 < bits.len() {
            inds.push(bonds[i + 1].clone());
        }
        let values = if bit.dim == 1 {
            vec![1.0_f64]
        } else {
            vec![1.0_f64, 2.0]
        };
        tensors.push(IdxTensor::from_dense(inds, values).unwrap());
    }
    TreeTN::from_tensors(tensors, (0..=bits.len()).collect()).unwrap()
}

#[test]
fn adaptive_contract_refines_unequal_depth_ten_bit_partitions() {
    // Outputs are {y0=0, ..., y9=0} and {x0=0, ..., x9=0}. Their common
    // refinement has 21 cells (1 + 10 + 10), while the Cartesian grid over all
    // 20 fixed bits has 2^20 = 1_048_576 > AUTOMATIC_REFINEMENT_LIMIT (4096).
    let n_bits = 10;
    let k = DynIndex::new_dyn(2);
    let x: Vec<DynIndex> = (0..n_bits).map(|_| DynIndex::new_dyn(2)).collect();
    let y: Vec<DynIndex> = (0..n_bits).map(|_| DynIndex::new_dyn(2)).collect();
    let left_tree = bit_chain(&k, [1.0, 2.0], &x);
    let right_tree = bit_chain(&k, [3.0, 5.0], &y);

    let mut l1 = vec![(k.clone(), 1)];
    l1.extend(x.iter().map(|bit| (bit.clone(), 0)));
    let left = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            left_tree.clone(),
            Projector::from_pairs([(k.clone(), 0)]).unwrap(),
        )
        .unwrap(),
        SubDomainTreeTN::new(left_tree, Projector::from_pairs(l1).unwrap()).unwrap(),
    ])
    .unwrap();

    let mut r0 = vec![(k.clone(), 0)];
    r0.extend(y.iter().map(|bit| (bit.clone(), 0)));
    let right = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(right_tree.clone(), Projector::from_pairs(r0).unwrap()).unwrap(),
        SubDomainTreeTN::new(right_tree, Projector::from_pairs([(k.clone(), 1)]).unwrap()).unwrap(),
    ])
    .unwrap();

    let options = PatchingOptions {
        cutoff: 0.0,
        max_bond_dim: None,
        ..PatchingOptions::default()
    };
    let result =
        contract_adaptive(&left, &right, &1, &ContractionOptions::zipup(), &options).unwrap();
    assert_eq!(result.len(), 2 * n_bits + 1);

    let all_zero = Projector::from_pairs(x.iter().chain(&y).map(|bit| (bit.clone(), 0))).unwrap();
    let intersection_norm_sq = result.get(&all_zero).unwrap().norm_squared().unwrap();
    assert!(
        (intersection_norm_sq - 169.0).abs() < 1e-10,
        "expected intersection norm^2 169.0, got {intersection_norm_sq}"
    );
    for (key, patch) in &result {
        if key == &all_zero {
            continue;
        }
        let x_ones = x.iter().filter(|bit| key.get(bit) == Some(1)).count();
        let y_ones = y.iter().filter(|bit| key.get(bit) == Some(1)).count();
        let free_bits = 2 * n_bits - key.len();
        let expected_norm_sq = match (x_ones, y_ones) {
            (1, 0) => 36.0 * 5.0_f64.powi(free_bits as i32),
            (0, 1) => 400.0 * 5.0_f64.powi(free_bits as i32),
            other => panic!("unexpected fixed-one counts {other:?} for key {key:?}"),
        };
        let actual_norm_sq = patch.norm_squared().unwrap();
        assert!(
            (actual_norm_sq - expected_norm_sq).abs() < 1e-10 * expected_norm_sq,
            "expected complement norm^2 {expected_norm_sq}, got {actual_norm_sq}"
        );
    }
}

#[test]
fn adaptive_contract_equal_depth_full_domain_is_bit_identical_to_value_grid() {
    let k = DynIndex::new_dyn(2);
    let x0 = DynIndex::new_dyn(2);
    let x1 = DynIndex::new_dyn(2);
    let left_tree = bit_chain(&k, [1.5, -2.25], &[x0.clone(), x1.clone()]);
    let d0 = DynIndex::new_dyn(1);
    let d1 = DynIndex::new_dyn(1);
    let right_tree = bit_chain(&k, [3.0, 5.0], &[d0, d1]);
    let patch = |tree: &TreeTN<IdxTensor, usize>, pairs: Vec<(DynIndex, usize)>| {
        SubDomainTreeTN::new(tree.clone(), Projector::from_pairs(pairs).unwrap()).unwrap()
    };
    let left = PartitionedTreeTN::from_subdomains(vec![
        patch(&left_tree, vec![(k.clone(), 0), (x0.clone(), 0)]),
        patch(&left_tree, vec![(k.clone(), 0), (x0.clone(), 1)]),
        patch(&left_tree, vec![(k.clone(), 1), (x1.clone(), 0)]),
        patch(&left_tree, vec![(k.clone(), 1), (x1.clone(), 1)]),
    ])
    .unwrap();
    let right = PartitionedTreeTN::from_subdomains(vec![
        patch(&right_tree, vec![(k.clone(), 0)]),
        patch(&right_tree, vec![(k.clone(), 1)]),
    ])
    .unwrap();
    let options = PatchingOptions {
        cutoff: 0.0,
        max_bond_dim: None,
        ..PatchingOptions::default()
    };

    let actual =
        contract_adaptive(&left, &right, &1, &ContractionOptions::zipup(), &options).unwrap();
    let grid = vec![
        Projector::from_pairs([(x0.clone(), 0), (x1.clone(), 0)]).unwrap(),
        Projector::from_pairs([(x0.clone(), 0), (x1.clone(), 1)]).unwrap(),
        Projector::from_pairs([(x0.clone(), 1), (x1.clone(), 0)]).unwrap(),
        Projector::from_pairs([(x0.clone(), 1), (x1.clone(), 1)]).unwrap(),
    ];
    let expected = contract_adaptive(
        &left.refine_to(&grid).unwrap(),
        &right,
        &1,
        &ContractionOptions::zipup(),
        &options,
    )
    .unwrap();

    assert_eq!(actual.len(), expected.len());
    for (key, expected_patch) in &expected {
        let actual_patch = actual.get(key).expect("missing equal-depth output key");
        let actual_vals = actual_patch
            .data()
            .to_dense()
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        let expected_vals = expected_patch
            .data()
            .to_dense()
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_eq!(
            actual_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected_vals
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "bit mismatch on key {key:?}"
        );
    }
}

#[test]
fn adaptive_contract_unequal_depth_within_limit_matches_value_grid_within_rounding() {
    // Same unequal-depth case where patch keys differ (3 common-refinement
    // cells vs 4 Cartesian-grid cells): dense values must match within rounding.
    let k = DynIndex::new_dyn(2);
    let x0 = DynIndex::new_dyn(2);
    let x1 = DynIndex::new_dyn(2);
    let d0 = DynIndex::new_dyn(1);
    let d1 = DynIndex::new_dyn(1);
    let left_tree = bit_chain(&k, [1.5, -2.25], &[x0.clone(), x1.clone()]);
    let right_tree = bit_chain(&k, [3.0, 5.0], &[d0, d1]);
    let patch = |tree: &TreeTN<IdxTensor, usize>, pairs: Vec<(DynIndex, usize)>| {
        SubDomainTreeTN::new(tree.clone(), Projector::from_pairs(pairs).unwrap()).unwrap()
    };
    let left = PartitionedTreeTN::from_subdomains(vec![
        patch(&left_tree, vec![(k.clone(), 0)]),
        patch(
            &left_tree,
            vec![(k.clone(), 1), (x0.clone(), 0), (x1.clone(), 0)],
        ),
    ])
    .unwrap();
    let right = PartitionedTreeTN::from_subdomains(vec![
        patch(&right_tree, vec![(k.clone(), 0)]),
        patch(&right_tree, vec![(k.clone(), 1)]),
    ])
    .unwrap();
    let options = PatchingOptions {
        cutoff: 0.0,
        max_bond_dim: None,
        ..PatchingOptions::default()
    };

    let actual =
        contract_adaptive(&left, &right, &1, &ContractionOptions::zipup(), &options).unwrap();
    let grid = vec![
        Projector::from_pairs([(x0.clone(), 0), (x1.clone(), 0)]).unwrap(),
        Projector::from_pairs([(x0.clone(), 0), (x1.clone(), 1)]).unwrap(),
        Projector::from_pairs([(x0.clone(), 1), (x1.clone(), 0)]).unwrap(),
        Projector::from_pairs([(x0.clone(), 1), (x1.clone(), 1)]).unwrap(),
    ];
    let old = contract_adaptive(
        &left.refine_to(&grid).unwrap(),
        &right,
        &1,
        &ContractionOptions::zipup(),
        &options,
    )
    .unwrap();

    assert_eq!(actual.len(), 3);
    assert_eq!(old.len(), 4);
    let actual_dense = actual.to_treetn().unwrap().to_dense().unwrap();
    let old_dense = old.to_treetn().unwrap().to_dense().unwrap();
    let scale = old_dense.maxabs().unwrap().max(1.0);
    let diff = actual_dense.sub(&old_dense).unwrap().maxabs().unwrap();
    assert!(diff <= 1e-12 * scale, "diff {diff:e} (scale {scale:e})");
}

#[test]
fn adaptive_contract_common_refinement_is_independent_of_index_id_order() {
    let mut idx_a = DynIndex::new_dyn(2);
    let mut idx_b = DynIndex::new_dyn(2);
    assert_ne!(idx_a.id, idx_b.id);
    if idx_a.id > idx_b.id {
        std::mem::swap(&mut idx_a, &mut idx_b);
    }

    let k = DynIndex::new_dyn(2);
    let d0 = DynIndex::new_dyn(1);
    let d1 = DynIndex::new_dyn(1);
    let right_tree = bit_chain(&k, [3.0, 5.0], &[d0, d1]);
    let patch = |tree: &TreeTN<IdxTensor, usize>, pairs: Vec<(DynIndex, usize)>| {
        SubDomainTreeTN::new(tree.clone(), Projector::from_pairs(pairs).unwrap()).unwrap()
    };
    let right = PartitionedTreeTN::from_subdomains(vec![
        patch(&right_tree, vec![(k.clone(), 0)]),
        patch(&right_tree, vec![(k.clone(), 1)]),
    ])
    .unwrap();
    let options = PatchingOptions {
        cutoff: 0.0,
        max_bond_dim: None,
        ..PatchingOptions::default()
    };

    let mut results = Vec::new();
    for (x0, x1) in [(idx_a.clone(), idx_b.clone()), (idx_b, idx_a)] {
        let left_tree = bit_chain(&k, [1.5, -2.25], &[x0.clone(), x1.clone()]);
        let left = PartitionedTreeTN::from_subdomains(vec![
            patch(&left_tree, vec![(k.clone(), 0)]),
            patch(
                &left_tree,
                vec![(k.clone(), 1), (x0.clone(), 0), (x1.clone(), 0)],
            ),
        ])
        .unwrap();
        let result =
            contract_adaptive(&left, &right, &1, &ContractionOptions::zipup(), &options).unwrap();
        assert_eq!(result.len(), 3);
        assert!(result.contains(&Projector::from_pairs([(x0.clone(), 1)]).unwrap()));
        results.push((x0, x1, result));
    }

    let (ref fx0, ref fx1, ref first) = results[0];
    let (ref rx0, ref rx1, ref second) = results[1];
    for (f_pairs, r_pairs) in [
        (
            vec![(fx0.clone(), 0), (fx1.clone(), 0)],
            vec![(rx0.clone(), 0), (rx1.clone(), 0)],
        ),
        (
            vec![(fx0.clone(), 0), (fx1.clone(), 1)],
            vec![(rx0.clone(), 0), (rx1.clone(), 1)],
        ),
        (vec![(fx0.clone(), 1)], vec![(rx0.clone(), 1)]),
    ] {
        let fv = first
            .get(&Projector::from_pairs(f_pairs).unwrap())
            .unwrap()
            .data()
            .to_dense()
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        let rv = second
            .get(&Projector::from_pairs(r_pairs).unwrap())
            .unwrap()
            .data()
            .to_dense()
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_eq!(
            fv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            rv.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}
