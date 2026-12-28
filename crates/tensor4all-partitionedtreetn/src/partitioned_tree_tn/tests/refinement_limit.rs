//! The ceiling on the automatic refinement of `add` and `contract`, at an
//! injected small limit so the boundary case needs only a few atoms.

use super::super::*;
use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_treetn::TreeTN;

#[test]
fn unlimited_grid_budgets_still_reject_overflowing_counts_and_vec_layouts() {
    for indices in [
        vec![DynIndex::new_dyn(usize::MAX), DynIndex::new_dyn(2)],
        vec![DynIndex::new_dyn(usize::MAX)],
        vec![DynIndex::new_dyn(isize::MAX as usize)],
    ] {
        assert!(matches!(
            bounded_value_grid(&indices, usize::MAX),
            Err(PartitionedTreeTNError::LogicalParameterCountOverflow)
        ));
    }
}

fn single_node(indices: &[DynIndex]) -> TreeTN<IdxTensor, usize> {
    let len = indices.iter().map(|index| index.dim).product();
    let values: Vec<f64> = (0..len).map(|value| 1.0 + value as f64).collect();
    TreeTN::from_tensors(
        vec![IdxTensor::from_dense(indices.to_vec(), values).unwrap()],
        vec![0usize],
    )
    .unwrap()
}

fn partition(
    tree: &TreeTN<IdxTensor, usize>,
    projectors: &[Vec<(&DynIndex, usize)>],
) -> PartitionedTreeTN {
    PartitionedTreeTN::from_subdomains(
        projectors
            .iter()
            .map(|pairs| {
                let projector = Projector::from_pairs(
                    pairs
                        .iter()
                        .map(|(index, value)| ((*index).clone(), *value)),
                )
                .unwrap();
                SubDomainTreeTN::new(tree.clone(), projector).unwrap()
            })
            .collect(),
    )
    .unwrap()
}

#[test]
fn add_refines_at_the_limit_and_rejects_one_atom_more() {
    // `{a=0}` against `{}` refines onto one atom per coordinate of `a`.
    let a = DynIndex::new_dyn(3);
    let tree = single_node(std::slice::from_ref(&a));
    let unprojected = partition(&tree, &[vec![]]);
    let projected = partition(&tree, &[vec![(&a, 0)]]);

    let sum = unprojected.add_with(&projected, None, 3).unwrap();
    assert_eq!(sum.len(), 3);
    assert!(matches!(
        unprojected.add_with(&projected, None, 2),
        Err(PartitionedTreeTNError::RefinementTooLarge { atoms: 3, limit: 2 })
    ));
}

#[test]
fn contract_refines_at_the_limit_and_rejects_one_atom_more() {
    // `k` is contracted. The right patches fix the uncontracted `x` and `y`,
    // whose outputs `{x=0}` and `{y=0}` overlap, so the common refinement has
    // 3 atoms (`{x=0, y=0}`, `{x=0, y=1}`, `{x=1, y=0}`), not 4.
    let k = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);
    let y = DynIndex::new_dyn(2);
    let left = partition(
        &single_node(std::slice::from_ref(&k)),
        &[vec![(&k, 0)], vec![(&k, 1)]],
    );
    let right = partition(
        &single_node(&[k.clone(), x.clone(), y.clone()]),
        &[vec![(&k, 0), (&x, 0)], vec![(&k, 1), (&y, 0)]],
    );

    let (refined_left, refined_right) = left
        .refined_for_contract(&right, &0, 3)
        .unwrap()
        .expect("overlapping outputs are refined");
    assert_eq!(refined_left.len(), 2);
    assert_eq!(refined_right.len(), 4);
    assert!(matches!(
        left.refined_for_contract(&right, &0, 2),
        Err(PartitionedTreeTNError::RefinementTooLarge { atoms: 3, limit: 2 })
    ));
}

#[test]
fn common_refinement_of_projectors_stops_before_exponential_expansion() {
    // 20 orthogonal single-coordinate projectors have 2^20 - 1 exact cells;
    // the bounded split must stop as soon as the count passes the limit.
    let projectors: Vec<Projector> = (0..20)
        .map(|_| {
            let bit = DynIndex::new_dyn(2);
            Projector::from_pairs([(bit, 0)]).unwrap()
        })
        .collect();
    assert!(matches!(
        common_refinement_of_projectors(&projectors, Some(16)),
        Err(PartitionedTreeTNError::RefinementTooLarge { atoms, limit: 16 }) if atoms > 16
    ));
}

#[test]
fn common_refinement_of_projectors_avoids_false_positive_for_covered_dim_one_split() {
    // `{x=0..1, y=0..1}` already covers `{y=0, z=0}` when `dim(z) == 1`.
    // The exact common refinement has 4 cells and must not fail at limit 4.
    let x = DynIndex::new_dyn(2);
    let y = DynIndex::new_dyn(2);
    let z = DynIndex::new_dyn(1);
    let projectors = vec![
        Projector::from_pairs([(x.clone(), 0), (y.clone(), 0)]).unwrap(),
        Projector::from_pairs([(x.clone(), 0), (y.clone(), 1)]).unwrap(),
        Projector::from_pairs([(x.clone(), 1), (y.clone(), 0)]).unwrap(),
        Projector::from_pairs([(x, 1), (y.clone(), 1)]).unwrap(),
        Projector::from_pairs([(y, 0), (z, 0)]).unwrap(),
    ];
    let cells = common_refinement_of_projectors(&projectors, Some(4)).unwrap();
    assert_eq!(cells.len(), 4);
}

#[test]
fn cell_counts_before_and_after_for_reproducers_and_three_level_adaptive_partitions() {
    // Reproducer 1 (adaptive, 10+10 bits): {y0..y9=0} and {x0..x9=0}.
    let x10: Vec<DynIndex> = (0..10).map(|_| DynIndex::new_dyn(2)).collect();
    let y10: Vec<DynIndex> = (0..10).map(|_| DynIndex::new_dyn(2)).collect();
    let repro1_outputs = vec![
        Projector::from_pairs(y10.iter().map(|b| (b.clone(), 0))).unwrap(),
        Projector::from_pairs(x10.iter().map(|b| (b.clone(), 0))).unwrap(),
    ];
    let repro1_before = grid_len(&fixed_projector_indices(&repro1_outputs));
    let repro1_after = common_refinement_of_projectors(&repro1_outputs, None)
        .unwrap()
        .len();
    assert_eq!((repro1_before, repro1_after), (1_048_576, 21));

    // Reproducer 2 (plain contract, 13 bits on one side): {} and {x0..x12=0}.
    let x13: Vec<DynIndex> = (0..13).map(|_| DynIndex::new_dyn(2)).collect();
    let repro2_left = vec![
        Projector::new(),
        Projector::from_pairs(x13.iter().map(|b| (b.clone(), 0))).unwrap(),
    ];
    let repro2_before = grid_len(&fixed_projector_indices(&repro2_left));
    let repro2_after = common_refinement_of_projectors(&repro2_left, None)
        .unwrap()
        .len();
    assert_eq!((repro2_before, repro2_after), (8_192, 14));

    // Three-level adaptive bisection: 8 patches on left, 8 on right (4 per k slice).
    let x: Vec<DynIndex> = (0..6).map(|_| DynIndex::new_dyn(2)).collect();
    let y: Vec<DynIndex> = (0..6).map(|_| DynIndex::new_dyn(2)).collect();
    let bisection = |bits: &[DynIndex], keep_zero: bool| -> Vec<Projector> {
        let a = if keep_zero { 0 } else { 1 };
        let b = 1 - a;
        vec![
            Projector::from_pairs([(bits[0].clone(), b)]).unwrap(),
            Projector::from_pairs([(bits[0].clone(), a), (bits[1].clone(), b)]).unwrap(),
            Projector::from_pairs([
                (bits[0].clone(), a),
                (bits[1].clone(), a),
                (bits[2].clone(), b),
            ])
            .unwrap(),
            Projector::from_pairs([
                (bits[0].clone(), a),
                (bits[1].clone(), a),
                (bits[2].clone(), a),
            ])
            .unwrap(),
        ]
    };
    let left_k0 = bisection(&x[0..3], true);
    let left_k1 = bisection(&x[3..6], true);
    let right_k0 = bisection(&y[0..3], false);
    let right_k1 = bisection(&y[3..6], false);
    let mut outputs = Vec::new();
    let mut left_outs = Vec::new();
    let mut right_outs = Vec::new();
    for (ls, rs) in [(&left_k0, &right_k0), (&left_k1, &right_k1)] {
        for l in ls {
            for r in rs {
                outputs.push(l.intersection(r).unwrap());
                left_outs.push(l.clone());
                right_outs.push(r.clone());
            }
        }
    }
    let adaptive_before = grid_len(&fixed_projector_indices(&outputs));
    let adaptive_after = common_refinement_of_projectors(&outputs, None)
        .unwrap()
        .len();
    let side_before = grid_len(&fixed_projector_indices(&left_outs))
        .max(grid_len(&fixed_projector_indices(&right_outs)));
    let side_after = common_refinement_of_projectors(&left_outs, None)
        .unwrap()
        .len()
        .max(
            common_refinement_of_projectors(&right_outs, None)
                .unwrap()
                .len(),
        );
    assert_eq!((adaptive_before, adaptive_after), (4_096, 256));
    assert_eq!((side_before, side_after), (64, 16));
    println!(
        "counts: repro1={repro1_before}->{repro1_after}, repro2={repro2_before}->{repro2_after}, adaptive_3lvl={adaptive_before}->{adaptive_after}, contract_3lvl_per_side={side_before}->{side_after}"
    );
}

#[test]
fn common_refinement_of_projectors_exact_limit_with_dim_one_indices() {
    // Multiple patches covered by unions of earlier cells with dim-1 indices:
    // the exact common refinement has 4 cells and must never be refused at
    // limit 4.
    let w = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);
    let d1 = DynIndex::new_dyn(1);
    let d2 = DynIndex::new_dyn(1);
    let projectors = vec![
        Projector::from_pairs([(w.clone(), 0), (x.clone(), 0)]).unwrap(),
        Projector::from_pairs([(w.clone(), 0), (x.clone(), 1)]).unwrap(),
        Projector::from_pairs([(w.clone(), 1), (x.clone(), 0)]).unwrap(),
        Projector::from_pairs([(w.clone(), 1), (x.clone(), 1)]).unwrap(),
        Projector::from_pairs([(w.clone(), 0), (d1.clone(), 0)]).unwrap(),
        Projector::from_pairs([(x, 0), (d2.clone(), 0)]).unwrap(),
        Projector::from_pairs([(w, 0), (d1, 0), (d2, 0)]).unwrap(),
    ];
    let cells = common_refinement_of_projectors(&projectors, Some(4)).unwrap();
    assert_eq!(cells.len(), 4);
    assert!(matches!(
        common_refinement_of_projectors(&projectors, Some(3)),
        Err(PartitionedTreeTNError::RefinementTooLarge { atoms, limit: 3 }) if atoms > 3
    ));
}

#[test]
fn common_refinement_of_projectors_prunes_compatible_patches() {
    // Full 10-bit grid (1024 patches) plus `{}`: exact common refinement has
    // 1024 cells and must succeed at limit 1024 and fail at limit 1023.
    let bits: Vec<DynIndex> = (0..10).map(|_| DynIndex::new_dyn(2)).collect();
    let mut projectors = vec![Projector::new()];
    for mask in 0usize..(1 << bits.len()) {
        let pairs = bits
            .iter()
            .enumerate()
            .map(|(i, bit)| (bit.clone(), (mask >> i) & 1));
        projectors.push(Projector::from_pairs(pairs).unwrap());
    }
    let cells = common_refinement_of_projectors(&projectors, Some(1024)).unwrap();
    assert_eq!(cells.len(), 1024);
    assert!(matches!(
        common_refinement_of_projectors(&projectors, Some(1023)),
        Err(PartitionedTreeTNError::RefinementTooLarge { atoms, limit: 1023 }) if atoms > 1023
    ));
}

#[test]
fn bounded_output_grid_handles_empty_dimension_one_and_saturating_counts() {
    assert_eq!(bounded_value_grid(&[], 1).unwrap(), vec![Projector::new()]);
    assert!(matches!(
        bounded_value_grid(&[], 0),
        Err(PartitionedTreeTNError::RefinementTooLarge { atoms: 1, limit: 0 })
    ));
    let one = DynIndex::new_dyn(1);
    assert_eq!(
        bounded_value_grid(std::slice::from_ref(&one), 1).unwrap(),
        vec![Projector::from_pairs([(one, 0)]).unwrap()]
    );
    let huge = DynIndex::new_dyn(usize::MAX);
    let two = DynIndex::new_dyn(2);
    assert!(matches!(
        bounded_value_grid(&[huge, two], AUTOMATIC_REFINEMENT_LIMIT),
        Err(PartitionedTreeTNError::RefinementTooLarge {
            atoms: usize::MAX,
            limit: AUTOMATIC_REFINEMENT_LIMIT
        })
    ));
}
