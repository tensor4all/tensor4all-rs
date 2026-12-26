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
