//! Slow contraction-refinement witness moved out of the default suite (#1977).

use super::*;

#[test]
#[ignore = "heavy: runs in the scheduled heavy-tests workflow (see CONTRIBUTING.md)"]
fn contract_rejects_an_automatic_refinement_above_the_limit() {
    // `k1` and `a` are contracted. The right patches fix the uncontracted `k2`
    // and `k3`, whose outputs `{k2=0}` and `{k3=0}` overlap, so their common
    // refinement has `1 + (dim - 1) + (dim - 1) = 2 * dim - 1` atoms.
    let dim = 2049;
    let expected_atoms = 2 * dim - 1;
    assert!(dim <= AUTOMATIC_REFINEMENT_LIMIT && expected_atoms > AUTOMATIC_REFINEMENT_LIMIT);
    let k1 = DynIndex::new_dyn(2);
    let k2 = DynIndex::new_dyn(dim);
    let k3 = DynIndex::new_dyn(dim);
    let a = DynIndex::new_dyn(2);
    let left = layout(
        &chain(std::slice::from_ref(&k1), &a, 113),
        &[projector(&[(&k1, 0)]), projector(&[(&k1, 1)])],
    );
    let right = layout(
        &chain(&[k1.clone(), k2.clone(), k3.clone()], &a, 127),
        &[
            projector(&[(&k1, 0), (&k2, 0)]),
            projector(&[(&k1, 1), (&k3, 0)]),
        ],
    );

    let error = left
        .contract(&right, &0, ContractionOptions::default())
        .unwrap_err();
    assert!(
        matches!(
            error,
            PartitionedTreeTNError::RefinementTooLarge { atoms, limit }
                if atoms == expected_atoms && limit == AUTOMATIC_REFINEMENT_LIMIT
        ),
        "{error:?}"
    );
}
