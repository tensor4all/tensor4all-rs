use super::{
    check_product_error, contract_local, contract_local_general, Core, CoreLayout, ProbeNode,
    ProbeTree,
};
use crate::{TreeAciError, TreeAciProductErrorCheck, TreeAciScalar};
use std::collections::BTreeMap;
use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_tensorbackend::ScaledSumSquares;
use tensor4all_treetn::TreeTN;

mod sequential;

fn branch_node<T: TreeAciScalar>(
    make_scalar: impl Fn(f64, f64) -> T + Copy,
) -> ProbeNode<T, usize> {
    let make_core = |dims: Vec<usize>, site_axis: usize, axes: [(usize, usize); 3], salt: usize| {
        let strides = super::column_major_strides(&dims).unwrap();
        let bond_axes = axes.into_iter().collect::<BTreeMap<_, _>>();
        let bond_dims = bond_axes
            .iter()
            .map(|(neighbor, axis)| (*neighbor, dims[*axis]))
            .collect();
        let count = dims.iter().product::<usize>();
        let values = (0..count)
            .map(|flat| {
                let real = 0.3 + ((flat * 7 + salt * 3) % 19) as f64 / 23.0;
                let imaginary = -0.2 + ((flat * 5 + salt * 11) % 13) as f64 / 29.0;
                make_scalar(real, imaginary)
            })
            .collect();
        Core {
            layout: CoreLayout {
                dims,
                strides,
                site_axes: vec![site_axis],
                bond_axes,
                bond_dims,
            },
            values,
        }
    };

    ProbeNode {
        name: 1,
        neighbors: vec![0, 2, 3],
        physical_indices: Vec::new(),
        physical_dims: vec![2],
        physical_strides: vec![1],
        cores: vec![
            make_core(vec![2, 3, 2, 3], 2, [(0, 3), (2, 0), (3, 1)], 0),
            make_core(vec![2, 2, 2, 2], 2, [(0, 0), (2, 3), (3, 1)], 1),
        ],
    }
}

fn assert_branch_matches_general<T: TreeAciScalar + std::fmt::Debug>(
    make_scalar: impl Fn(f64, f64) -> T + Copy,
) {
    let node = branch_node(make_scalar);
    let make_message = |length: usize, salt: usize| {
        (0..length)
            .map(|flat| {
                let real = 0.1 + ((flat * 3 + salt) % 11) as f64 / 17.0;
                let imaginary = 0.15 - ((flat * 5 + salt * 2) % 7) as f64 / 19.0;
                make_scalar(real, imaginary)
            })
            .collect::<Vec<_>>()
    };
    let child_messages = [make_message(4, 0), make_message(6, 1)];
    let weights = [make_scalar(0.75, -0.1), make_scalar(-0.5, 0.2)];
    let children = [2, 3];
    let fast = contract_local(&node, Some(&0), &children, &child_messages, &weights).unwrap();
    let general =
        contract_local_general(&node, Some(&0), &children, &child_messages, &weights).unwrap();
    assert_eq!(fast.len(), general.len());
    for (fast, general) in fast.into_iter().zip(general) {
        assert!(
            (fast - general).abs_val() < 2e-5,
            "optimized and general branch contractions differ: {fast:?} vs {general:?}"
        );
    }
}

fn rank_two_branch_tree(sites: &[DynIndex], input: usize) -> TreeTN<IdxTensor, usize> {
    let parent_dim = if input == 0 { 3 } else { 2 };
    let child0_dim = 2;
    let child1_dim = if input == 0 { 3 } else { 2 };
    let parent = DynIndex::new_dyn(parent_dim);
    let child0 = DynIndex::new_dyn(child0_dim);
    let child1 = DynIndex::new_dyn(child1_dim);
    let values = |count: usize, salt: usize| {
        (0..count)
            .map(|flat| 0.25 + ((flat * 7 + salt * 5) % 17) as f64 / 19.0)
            .collect::<Vec<_>>()
    };
    let root = IdxTensor::from_dense(
        vec![sites[0].clone(), parent.clone()],
        values(2 * parent_dim, input),
    )
    .unwrap();
    let hub = IdxTensor::from_dense(
        vec![sites[1].clone(), parent, child0.clone(), child1.clone()],
        values(2 * parent_dim * child0_dim * child1_dim, input + 1),
    )
    .unwrap();
    let leaf0 = IdxTensor::from_dense(
        vec![child0, sites[2].clone()],
        values(2 * child0_dim, input + 2),
    )
    .unwrap();
    let leaf1 = IdxTensor::from_dense(
        vec![child1, sites[3].clone()],
        values(2 * child1_dim, input + 3),
    )
    .unwrap();
    TreeTN::from_tensors(vec![root, hub, leaf0, leaf1], vec![0, 1, 2, 3]).unwrap()
}

fn rank_two_degree_four_tree(sites: &[DynIndex], input: usize) -> TreeTN<IdxTensor, usize> {
    let dimensions = match input {
        0 => [3, 2, 3, 2],
        _ => [2, 4, 2, 3],
    };
    let bonds = dimensions
        .iter()
        .map(|dim| DynIndex::new_dyn(*dim))
        .collect::<Vec<_>>();
    let values = |count: usize, salt: usize| {
        (0..count)
            .map(|flat| 0.2 + ((flat * 7 + salt * 5) % 23) as f64 / 29.0)
            .collect::<Vec<_>>()
    };
    let root = IdxTensor::from_dense(
        vec![sites[0].clone(), bonds[0].clone()],
        values(2 * dimensions[0], input),
    )
    .unwrap();
    let hub = IdxTensor::from_dense(
        vec![
            sites[1].clone(),
            bonds[0].clone(),
            bonds[1].clone(),
            bonds[2].clone(),
            bonds[3].clone(),
        ],
        values(2 * dimensions.iter().product::<usize>(), input + 1),
    )
    .unwrap();
    let leaves = (0..3)
        .map(|child| {
            IdxTensor::from_dense(
                vec![bonds[child + 1].clone(), sites[child + 2].clone()],
                values(2 * dimensions[child + 1], input + child + 2),
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    TreeTN::from_tensors(
        vec![
            root,
            hub,
            leaves[0].clone(),
            leaves[1].clone(),
            leaves[2].clone(),
        ],
        vec![0, 1, 2, 3, 4],
    )
    .unwrap()
}

#[test]
fn a_nonzero_ratio_that_underflows_still_fails_a_zero_tolerance() {
    let mut residual = ScaledSumSquares::default();
    residual.add_component(1.0e-200);
    let mut product = ScaledSumSquares::default();
    product.add_component(1.0e200);

    assert_eq!(residual.ratio_to(&product), 0.0);
    assert!(!residual.is_at_most_times(0.0, &product));
    assert!(residual.is_at_most_times(f64::MIN_POSITIVE, &product));
}

#[test]
fn two_core_branch_contraction_matches_the_general_path_for_supported_scalars() {
    assert_branch_matches_general(|real, _| real as f32);
    assert_branch_matches_general(|real, _| real);
    assert_branch_matches_general(|real, imaginary| {
        num_complex::Complex32::new(real as f32, imaginary as f32)
    });
    assert_branch_matches_general(num_complex::Complex64::new);
}

#[test]
fn branch_temporary_bytes_are_counted_and_enforced_at_the_workspace_boundary() {
    let sites = (0..4).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let inputs = [
        rank_two_branch_tree(&sites, 0),
        rank_two_branch_tree(&sites, 1),
    ];
    let input_refs = inputs.iter().collect::<Vec<_>>();
    let mut copied_core_bytes = 0;
    let product =
        ProbeTree::<f64, usize>::build(&input_refs, None, &mut copied_core_bytes, usize::MAX)
            .unwrap();
    let output_refs = [&inputs[0]];
    let approximation = ProbeTree::<f64, usize>::build(
        &output_refs,
        Some(&product),
        &mut copied_core_bytes,
        usize::MAX,
    )
    .unwrap();

    let branch_temporary_elements = product.max_branch_temporary_elements().unwrap();
    assert_eq!(branch_temporary_elements, 30);
    assert!(branch_temporary_elements > product.max_chain_temporary_elements().unwrap());
    assert_eq!(
        product.scratch_bytes().unwrap(),
        (product.message_elements().unwrap() + branch_temporary_elements)
            * std::mem::size_of::<f64>()
            + product.max_local_probe_bytes().unwrap()
    );
    let workspace_bytes = copied_core_bytes
        + product
            .scratch_bytes()
            .unwrap()
            .max(approximation.scratch_bytes().unwrap());
    let check = TreeAciProductErrorCheck {
        n_probes: 1,
        relative_tolerance: f64::MAX,
    };

    assert!(matches!(
        check_product_error::<f64, usize>(
            &inputs,
            &inputs[0],
            &check,
            42,
            workspace_bytes - 1,
        ),
        Err(TreeAciError::ResourceLimit {
            resource: "product error check workspace bytes",
            requested,
            limit,
        }) if requested == workspace_bytes && limit == workspace_bytes - 1
    ));
    check_product_error::<f64, usize>(&inputs, &inputs[0], &check, 42, workspace_bytes).unwrap();
}

#[test]
fn sequential_temporary_bytes_are_counted_and_enforced_at_the_workspace_boundary() {
    let sites = (0..5).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let inputs = [
        rank_two_degree_four_tree(&sites, 0),
        rank_two_degree_four_tree(&sites, 1),
    ];
    let input_refs = inputs.iter().collect::<Vec<_>>();
    let mut copied_core_bytes = 0;
    let product =
        ProbeTree::<f64, usize>::build(&input_refs, None, &mut copied_core_bytes, usize::MAX)
            .unwrap();
    let output_refs = [&inputs[0]];
    let approximation = ProbeTree::<f64, usize>::build(
        &output_refs,
        Some(&product),
        &mut copied_core_bytes,
        usize::MAX,
    )
    .unwrap();

    let sequential_temporary_elements = product.max_sequential_temporary_elements().unwrap();
    assert_eq!(sequential_temporary_elements, 240);
    assert!(sequential_temporary_elements > product.max_chain_temporary_elements().unwrap());
    assert!(sequential_temporary_elements > product.max_branch_temporary_elements().unwrap());
    assert_eq!(
        product.scratch_bytes().unwrap(),
        (product.message_elements().unwrap() + sequential_temporary_elements)
            * std::mem::size_of::<f64>()
            + product.max_local_probe_bytes().unwrap()
    );
    let workspace_bytes = copied_core_bytes
        + product
            .scratch_bytes()
            .unwrap()
            .max(approximation.scratch_bytes().unwrap());
    let check = TreeAciProductErrorCheck {
        n_probes: 1,
        relative_tolerance: f64::MAX,
    };

    assert!(matches!(
        check_product_error::<f64, usize>(
            &inputs,
            &inputs[0],
            &check,
            42,
            workspace_bytes - 1,
        ),
        Err(TreeAciError::ResourceLimit {
            resource: "product error check workspace bytes",
            requested,
            limit,
        }) if requested == workspace_bytes && limit == workspace_bytes - 1
    ));
    check_product_error::<f64, usize>(&inputs, &inputs[0], &check, 42, workspace_bytes).unwrap();
}
