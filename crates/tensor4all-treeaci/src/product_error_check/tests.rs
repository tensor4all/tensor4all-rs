use super::{contract_local, contract_local_general, Core, CoreLayout, ProbeNode};
use crate::TreeAciScalar;
use std::collections::BTreeMap;
use tensor4all_tensorbackend::ScaledSumSquares;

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
            make_core(vec![2, 3, 2, 2], 2, [(0, 3), (2, 0), (3, 1)], 0),
            make_core(vec![2, 2, 2, 3], 2, [(0, 0), (2, 3), (3, 1)], 1),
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
    let child_messages = [make_message(6, 0), make_message(6, 1)];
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
