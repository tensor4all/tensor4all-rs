use super::*;
use crate::partitioned_tree_tn::CONTRACTED_PAIRS;
use tensor4all_core::IdxTensor;
use tensor4all_treetn::TreeTN;

fn nested_outputs() -> (PartitionedTreeTN, PartitionedTreeTN, DynIndex, DynIndex) {
    let k = DynIndex::new_dyn(3);
    let x = DynIndex::new_dyn(3);
    let left = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(vec![k.clone(), x.clone()], vec![1.0; 9]).unwrap()],
        vec![0usize],
    )
    .unwrap();
    let right = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(vec![k.clone()], vec![2.0, 3.0, 5.0]).unwrap()],
        vec![0usize],
    )
    .unwrap();
    let patch = |tree: &TreeTN<IdxTensor, usize>, entries| {
        SubDomainTreeTN::new(tree.clone(), Projector::from_pairs(entries).unwrap())
            .unwrap()
            .with_budget_squared(0.25)
            .unwrap()
    };
    (
        PartitionedTreeTN::from_subdomains(vec![
            patch(&left, vec![(k.clone(), 0)]),
            patch(&left, vec![(k.clone(), 1), (x.clone(), 0)]),
            patch(&left, vec![(k.clone(), 2)]),
        ])
        .unwrap(),
        PartitionedTreeTN::from_subdomain(
            SubDomainTreeTN::from_treetn(right)
                .unwrap()
                .with_budget_squared(0.5)
                .unwrap(),
        )
        .unwrap(),
        k,
        x,
    )
}

#[test]
fn grid_limit_precedes_numerical_attempts_and_preserves_original_pair_order() {
    let (left, right, k, x) = nested_outputs();
    CONTRACTED_PAIRS.with(|count| count.set(0));
    assert!(matches!(
        plan_groups(&left, &right, &0, None, 2),
        Err(PartitionedTreeTNError::RefinementTooLarge { atoms: 3, limit: 2 })
    ));
    assert_eq!(CONTRACTED_PAIRS.with(|count| count.get()), 0);
    let groups = plan_groups(&left, &right, &0, None, 3).unwrap();
    assert_eq!(groups.len(), 3);
    assert_eq!(
        groups.iter().map(Vec::len).collect::<Vec<_>>(),
        vec![3, 2, 2]
    );
    assert_eq!(
        groups[0]
            .iter()
            .map(|(a, _)| a.projector().get(&k))
            .collect::<Vec<_>>(),
        vec![Some(0), Some(1), Some(2)]
    );
    for (coordinate, pairs) in groups.iter().enumerate() {
        for (a, b) in pairs {
            assert_eq!(a.projector().get(&x), Some(coordinate));
            assert_eq!(b.projector().get(&x), None);
            assert_eq!(a.budget_squared(), Some(0.25));
            assert_eq!(b.budget_squared(), Some(0.5));
        }
    }
    assert_eq!(CONTRACTED_PAIRS.with(|count| count.get()), 0);
    // Selecting the original empty key admits k=0,2, even where k=1's
    // x=0 output overlaps it. With no selected overlap, no bound applies.
    let wanted: FxHashSet<_> = [Projector::new()].into_iter().collect();
    let selected = plan_groups(&left, &right, &0, Some(&wanted), 0).unwrap();
    assert_eq!(selected.len(), 1);
    assert_eq!(selected[0].len(), 2);
    assert_eq!(selected[0][0].0.projector().get(&k), Some(0));
    assert_eq!(selected[0][1].0.projector().get(&k), Some(2));
}

#[test]
fn nested_output_regions_are_summed_on_disjoint_cells() {
    let (left, right, _, x) = nested_outputs();
    let options = PatchingOptions {
        cutoff: 0.0,
        max_bond_dim: None,
        ..PatchingOptions::default()
    };
    let full =
        contract_adaptive(&left, &right, &0, &ContractionOptions::zipup(), &options).unwrap();
    let expected = IdxTensor::from_dense(vec![x], vec![10.0, 7.0, 7.0]).unwrap();
    assert_eq!(full.len(), 3);
    let actual = full.to_treetn().unwrap().to_dense().unwrap();
    assert!(actual.sub(&expected).unwrap().maxabs().unwrap() < 1e-12);
}

fn bit_chain(k: &DynIndex, bits: &[DynIndex]) -> TreeTN<IdxTensor, usize> {
    let bonds: Vec<DynIndex> = (0..bits.len())
        .map(|_| DynIndex::new_bond(1).unwrap())
        .collect();
    let mut tensors = Vec::with_capacity(bits.len() + 1);
    tensors.push(
        IdxTensor::from_dense(vec![k.clone(), bonds[0].clone()], vec![1.0_f64, 2.0]).unwrap(),
    );
    for (i, bit) in bits.iter().enumerate() {
        let mut inds = vec![bonds[i].clone(), bit.clone()];
        if i + 1 < bits.len() {
            inds.push(bonds[i + 1].clone());
        }
        tensors.push(IdxTensor::from_dense(inds, vec![1.0_f64, 2.0]).unwrap());
    }
    TreeTN::from_tensors(tensors, (0..=bits.len()).collect()).unwrap()
}

#[test]
fn unequal_depth_outputs_use_common_refinement_cells_within_limit() {
    let n_bits = 10;
    let k = DynIndex::new_dyn(2);
    let x: Vec<DynIndex> = (0..n_bits).map(|_| DynIndex::new_dyn(2)).collect();
    let y: Vec<DynIndex> = (0..n_bits).map(|_| DynIndex::new_dyn(2)).collect();
    let left_tree = bit_chain(&k, &x);
    let right_tree = bit_chain(&k, &y);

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

    let groups = plan_groups(&left, &right, &0, None, 21).unwrap();
    assert_eq!(groups.len(), 21);
    assert!(matches!(
        plan_groups(&left, &right, &0, None, 20),
        Err(PartitionedTreeTNError::RefinementTooLarge {
            atoms: 21,
            limit: 20
        })
    ));
}
