use super::super::{
    checked_product, column_major_strides, contract_local, contract_local_general,
    contract_local_sequential, Core, CoreLayout, ProbeNode,
};
use crate::{TreeAciError, TreeAciScalar};
use criterion::Criterion;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Duration;
use tensor4all_core::DynIndex;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Axis {
    Parent(usize),
    Site,
    Child(usize, usize),
}

fn axis_dim<T, V: crate::TreeAciNode>(
    node: &ProbeNode<T, V>,
    parent: Option<&V>,
    children: &[V],
    local_dim: usize,
    axis: Axis,
) -> crate::Result<usize> {
    match axis {
        Axis::Parent(input) => {
            let parent = parent.ok_or(TreeAciError::InternalInvariant {
                message: "sequential probe axis has a parent without a parent node",
            })?;
            node.cores[input]
                .layout
                .bond_dims
                .get(parent)
                .copied()
                .ok_or(TreeAciError::InternalInvariant {
                    message: "sequential probe parent dimension is missing",
                })
        }
        Axis::Site => Ok(local_dim),
        Axis::Child(child, input) => {
            let child = children.get(child).ok_or(TreeAciError::InternalInvariant {
                message: "sequential probe child index is missing",
            })?;
            node.cores[input]
                .layout
                .bond_dims
                .get(child)
                .copied()
                .ok_or(TreeAciError::InternalInvariant {
                    message: "sequential probe child dimension is missing",
                })
        }
    }
}

fn coordinates(flat: usize, dims: &[usize], strides: &[usize]) -> Vec<usize> {
    dims.iter()
        .zip(strides)
        .map(|(dim, stride)| (flat / stride) % dim)
        .collect()
}

/// Prototype: absorb each child message into input zero, then merge the
/// remaining input cores one at a time.
fn contract_sequential<T, V>(
    node: &ProbeNode<T, V>,
    parent: Option<&V>,
    children: &[V],
    child_messages: &[Vec<T>],
    weights: &[T],
) -> crate::Result<Vec<T>>
where
    T: TreeAciScalar,
    V: crate::TreeAciNode,
{
    if node.cores.is_empty() || children.len() != child_messages.len() {
        return Err(TreeAciError::InternalInvariant {
            message: "sequential probe has inconsistent inputs",
        });
    }
    let input_count = node.cores.len();
    let local_dim = node.local_dim()?;
    if weights.len() != local_dim {
        return Err(TreeAciError::LengthMismatch {
            expected: local_dim,
            actual: weights.len(),
        });
    }

    let mut labels = Vec::with_capacity(2 + children.len());
    if parent.is_some() {
        labels.push(Axis::Parent(0));
    }
    labels.push(Axis::Site);
    labels.extend((0..children.len()).map(|child| Axis::Child(child, 0)));
    let mut dims = labels
        .iter()
        .copied()
        .map(|axis| axis_dim(node, parent, children, local_dim, axis))
        .collect::<crate::Result<Vec<_>>>()?;
    if dims.contains(&0) {
        return Err(TreeAciError::InternalInvariant {
            message: "sequential probe encountered a zero dimension",
        });
    }
    let mut strides = column_major_strides(&dims)?;
    let initial_len = checked_product(dims.iter().copied(), "sequential probe core")?;
    let mut values = vec![T::zero(); initial_len];
    let core = &node.cores[0];
    for (flat, value) in values.iter_mut().enumerate() {
        let coords = coordinates(flat, &dims, &strides);
        let site_axis = labels.iter().position(|axis| *axis == Axis::Site).ok_or(
            TreeAciError::InternalInvariant {
                message: "sequential probe site axis is missing",
            },
        )?;
        let mut offset = node.physical_offset(0, coords[site_axis]);
        if let Some(parent) = parent {
            let parent_axis =
                core.layout
                    .bond_axes
                    .get(parent)
                    .ok_or(TreeAciError::InternalInvariant {
                        message: "sequential probe first parent axis is missing",
                    })?;
            let parent_coord = coords[labels
                .iter()
                .position(|axis| *axis == Axis::Parent(0))
                .ok_or(TreeAciError::InternalInvariant {
                    message: "sequential probe first parent coordinate is missing",
                })?];
            offset += parent_coord * core.layout.strides[*parent_axis];
        }
        for (child_index, child) in children.iter().enumerate() {
            let axis = core
                .layout
                .bond_axes
                .get(child)
                .ok_or(TreeAciError::InternalInvariant {
                    message: "sequential probe first child axis is missing",
                })?;
            let coord = coords[labels
                .iter()
                .position(|candidate| *candidate == Axis::Child(child_index, 0))
                .ok_or(TreeAciError::InternalInvariant {
                    message: "sequential probe first child coordinate is missing",
                })?];
            offset += coord * core.layout.strides[*axis];
        }
        *value = *core
            .values
            .get(offset)
            .ok_or(TreeAciError::InternalInvariant {
                message: "sequential probe first core offset is out of bounds",
            })?;
    }

    for (child_index, message) in child_messages.iter().enumerate() {
        let child = &children[child_index];
        let message_dims =
            node.cores
                .iter()
                .map(|core| {
                    core.layout.bond_dims.get(child).copied().ok_or(
                        TreeAciError::InternalInvariant {
                            message: "sequential probe child message dimension is missing",
                        },
                    )
                })
                .collect::<crate::Result<Vec<_>>>()?;
        let message_len = checked_product(
            message_dims.iter().copied(),
            "sequential probe child message",
        )?;
        if message.len() != message_len {
            return Err(TreeAciError::LengthMismatch {
                expected: message_len,
                actual: message.len(),
            });
        }
        let axis = labels
            .iter()
            .position(|candidate| *candidate == Axis::Child(child_index, 0))
            .ok_or(TreeAciError::InternalInvariant {
                message: "sequential probe child axis is missing before absorption",
            })?;
        let mut new_labels = labels[..axis].to_vec();
        new_labels.extend((1..input_count).map(|input| Axis::Child(child_index, input)));
        new_labels.extend_from_slice(&labels[axis + 1..]);
        let new_dims = new_labels
            .iter()
            .copied()
            .map(|label| axis_dim(node, parent, children, local_dim, label))
            .collect::<crate::Result<Vec<_>>>()?;
        let new_strides = column_major_strides(&new_dims)?;
        let new_len = checked_product(new_dims.iter().copied(), "sequential probe message")?;
        let message_axes = (1..input_count)
            .map(|input| {
                new_labels
                    .iter()
                    .position(|candidate| *candidate == Axis::Child(child_index, input))
                    .ok_or(TreeAciError::InternalInvariant {
                        message: "sequential probe absorbed message axis is missing",
                    })
            })
            .collect::<crate::Result<Vec<_>>>()?;
        let inserted_axes = input_count.saturating_sub(1);
        let mut next = vec![T::zero(); new_len];
        for (new_flat, next_value) in next.iter_mut().enumerate() {
            let new_coords = coordinates(new_flat, &new_dims, &new_strides);
            let mut sum = T::zero();
            for first_state in 0..message_dims[0] {
                let mut old_offset = 0usize;
                for old_axis in 0..dims.len() {
                    let coord = if old_axis < axis {
                        new_coords[old_axis]
                    } else if old_axis == axis {
                        first_state
                    } else {
                        new_coords[old_axis - 1 + inserted_axes]
                    };
                    old_offset += coord * strides[old_axis];
                }
                let mut message_offset = first_state;
                let mut message_stride = message_dims[0];
                for (input, message_axis) in message_axes.iter().copied().enumerate() {
                    message_offset += new_coords[message_axis] * message_stride;
                    message_stride *= message_dims[input + 1];
                }
                sum = sum + values[old_offset] * message[message_offset];
            }
            *next_value = sum;
        }
        values = next;
        labels = new_labels;
        dims = new_dims;
        strides = new_strides;
    }

    for input in 1..input_count {
        let core = &node.cores[input];
        let child_axes = children
            .iter()
            .enumerate()
            .map(|(child_index, _)| {
                labels
                    .iter()
                    .position(|axis| *axis == Axis::Child(child_index, input))
                    .ok_or(TreeAciError::InternalInvariant {
                        message: "sequential probe merge child axis is missing",
                    })
            })
            .collect::<crate::Result<Vec<_>>>()?;
        let mut new_labels = labels
            .iter()
            .copied()
            .filter(|axis| *axis != Axis::Site && !matches!(axis, Axis::Child(_, i) if *i == input))
            .collect::<Vec<_>>();
        if parent.is_some() {
            new_labels.push(Axis::Parent(input));
        }
        new_labels.push(Axis::Site);
        new_labels.extend(
            labels
                .iter()
                .copied()
                .filter(|axis| matches!(axis, Axis::Child(_, i) if *i != input))
                .filter(|axis| !matches!(axis, Axis::Child(_, i) if *i < input)),
        );
        // `labels` starts with prior parent axes and Site, followed by child
        // axes. Preserve remaining child order after the newly appended parent.
        let new_dims = new_labels
            .iter()
            .copied()
            .map(|label| axis_dim(node, parent, children, local_dim, label))
            .collect::<crate::Result<Vec<_>>>()?;
        let new_strides = column_major_strides(&new_dims)?;
        let new_len = checked_product(new_dims.iter().copied(), "sequential probe core merge")?;
        let reduction_dims =
            children
                .iter()
                .map(|child| {
                    core.layout.bond_dims.get(child).copied().ok_or(
                        TreeAciError::InternalInvariant {
                            message: "sequential probe merge core child dimension is missing",
                        },
                    )
                })
                .collect::<crate::Result<Vec<_>>>()?;
        let reduction_len = checked_product(
            reduction_dims.iter().copied(),
            "sequential probe core merge reduction",
        )?;
        let temp_to_output = labels
            .iter()
            .enumerate()
            .map(|(old_axis, label)| {
                if matches!(label, Axis::Child(_, i) if *i == input) {
                    Ok(None)
                } else {
                    new_labels
                        .iter()
                        .position(|candidate| candidate == label)
                        .map(Some)
                        .ok_or(TreeAciError::InternalInvariant {
                            message: "sequential probe merge retained axis is missing",
                        })
                        .map(|mapped| mapped.map(|new_axis| (old_axis, new_axis)))
                }
            })
            .collect::<crate::Result<Vec<_>>>()?;
        let site_axis = new_labels
            .iter()
            .position(|axis| *axis == Axis::Site)
            .ok_or(TreeAciError::InternalInvariant {
                message: "sequential probe merged site axis is missing",
            })?;
        let parent_axis = parent
            .map(|_| {
                new_labels
                    .iter()
                    .position(|axis| *axis == Axis::Parent(input))
                    .ok_or(TreeAciError::InternalInvariant {
                        message: "sequential probe merged parent axis is missing",
                    })
            })
            .transpose()?;
        let core_child_axes =
            children
                .iter()
                .map(|child| {
                    core.layout.bond_axes.get(child).copied().ok_or(
                        TreeAciError::InternalInvariant {
                            message: "sequential probe merged core child axis is missing",
                        },
                    )
                })
                .collect::<crate::Result<Vec<_>>>()?;
        let core_parent_axis =
            parent
                .map(|parent| {
                    core.layout.bond_axes.get(parent).copied().ok_or(
                        TreeAciError::InternalInvariant {
                            message: "sequential probe merged core parent axis is missing",
                        },
                    )
                })
                .transpose()?;
        let mut next = vec![T::zero(); new_len];
        for (new_flat, next_value) in next.iter_mut().enumerate() {
            let new_coords = coordinates(new_flat, &new_dims, &new_strides);
            let site = new_coords[site_axis];
            let mut temp_base = 0usize;
            for mapped in temp_to_output.iter().flatten() {
                let (old_axis, new_axis) = *mapped;
                temp_base += new_coords[new_axis] * strides[old_axis];
            }
            let mut core_base = node.physical_offset(input, site);
            if let (Some(axis), Some(parent_axis)) = (core_parent_axis, parent_axis) {
                core_base += new_coords[parent_axis] * core.layout.strides[axis];
            }
            let mut sum = T::zero();
            for combo in 0..reduction_len {
                let mut remainder = combo;
                let mut temp_offset = temp_base;
                let mut core_offset = core_base;
                for child_index in 0..children.len() {
                    let state = remainder % reduction_dims[child_index];
                    remainder /= reduction_dims[child_index];
                    temp_offset += state * strides[child_axes[child_index]];
                    core_offset += state * core.layout.strides[core_child_axes[child_index]];
                }
                sum = sum + values[temp_offset] * core.values[core_offset];
            }
            *next_value = sum;
        }
        values = next;
        labels = new_labels;
        strides = new_strides;
    }

    let parent_count = checked_product(
        node.cores.iter().map(|core| {
            parent
                .and_then(|parent| core.layout.bond_dims.get(parent).copied())
                .unwrap_or(1)
        }),
        "sequential probe output",
    )?;
    let site_axis = labels.iter().position(|axis| *axis == Axis::Site).ok_or(
        TreeAciError::InternalInvariant {
            message: "sequential probe final site axis is missing",
        },
    )?;
    if site_axis + 1 != labels.len() || values.len() != parent_count * local_dim {
        return Err(TreeAciError::InternalInvariant {
            message: "sequential probe final layout is inconsistent",
        });
    }
    let mut output = vec![T::zero(); parent_count];
    for site in 0..local_dim {
        for parent_state in 0..parent_count {
            output[parent_state] =
                output[parent_state] + weights[site] * values[parent_state + parent_count * site];
        }
    }
    crate::scalar::ensure_finite_values(&output, "sequential probe message")?;
    Ok(output)
}

fn node<T: TreeAciScalar>(
    parent_dims: Option<&[usize]>,
    child_dims: &[Vec<usize>],
    physical_dims: &[usize],
    make_scalar: impl Fn(f64, f64) -> T + Copy,
) -> ProbeNode<T, usize> {
    let input_count = child_dims.len();
    let child_count = child_dims.first().map_or(0, Vec::len);
    let mut neighbors = Vec::new();
    if parent_dims.is_some() {
        neighbors.push(0);
    }
    neighbors.extend((0..child_count).map(|child| child + 1));
    let cores = (0..input_count)
        .map(|input| {
            let mut dims = vec![child_dims[input][0], physical_dims[0]];
            let mut site_axes = vec![1];
            let mut bond_axes = BTreeMap::new();
            bond_axes.insert(1, 0);
            if let Some(parent_dims) = parent_dims {
                bond_axes.insert(0, dims.len());
                dims.push(parent_dims[input]);
            }
            for (child, child_dim) in child_dims[input].iter().copied().enumerate().skip(1) {
                bond_axes.insert(child + 1, dims.len());
                dims.push(child_dim);
            }
            for physical_dim in physical_dims.iter().copied().skip(1) {
                site_axes.push(dims.len());
                dims.push(physical_dim);
            }
            let strides = column_major_strides(&dims).unwrap();
            let bond_dims = bond_axes
                .iter()
                .map(|(neighbor, axis)| (*neighbor, dims[*axis]))
                .collect();
            let count = checked_product(dims.iter().copied(), "test core").unwrap();
            let values = (0..count)
                .map(|flat| {
                    let real = 0.2 + ((flat * 7 + input * 3) % 17) as f64 / 19.0;
                    let imaginary = -0.15 + ((flat * 5 + input * 11) % 13) as f64 / 23.0;
                    make_scalar(real, imaginary)
                })
                .collect();
            Core {
                layout: CoreLayout {
                    dims,
                    strides,
                    site_axes,
                    bond_axes,
                    bond_dims,
                },
                values,
            }
        })
        .collect();
    ProbeNode {
        name: child_count + 1,
        neighbors,
        physical_indices: physical_dims
            .iter()
            .copied()
            .map(DynIndex::new_dyn)
            .collect(),
        physical_dims: physical_dims.to_vec(),
        physical_strides: column_major_strides(physical_dims).unwrap(),
        cores,
    }
}

fn messages<T: TreeAciScalar>(
    child_dims: &[Vec<usize>],
    make_scalar: impl Fn(f64, f64) -> T + Copy,
) -> Vec<Vec<T>> {
    let child_count = child_dims.first().map_or(0, Vec::len);
    (0..child_count)
        .map(|child| {
            let count = checked_product(
                child_dims.iter().map(|input| input[child]),
                "test child message",
            )
            .unwrap();
            (0..count)
                .map(|flat| {
                    let real = 0.1 + ((flat * 3 + child) % 11) as f64 / 17.0;
                    let imaginary = 0.12 - ((flat * 5 + child * 2) % 7) as f64 / 19.0;
                    make_scalar(real, imaginary)
                })
                .collect()
        })
        .collect()
}

fn assert_near<T: TreeAciScalar + std::fmt::Debug>(left: &[T], right: &[T], tolerance: f64) {
    assert_eq!(left.len(), right.len());
    for (left, right) in left.iter().zip(right) {
        let error = (*left - *right).abs_val();
        let bound = tolerance * (1.0 + right.abs_val());
        assert!(
            error <= bound,
            "residual {error:e} exceeds {bound:e}: {left:?} vs {right:?}"
        );
    }
}

fn assert_general_cases<T: TreeAciScalar + std::fmt::Debug>(
    make_scalar: impl Fn(f64, f64) -> T + Copy,
    tolerance: f64,
) {
    for input_count in 1..=3 {
        for child_count in [2, 3] {
            let parent_dims = (0..input_count)
                .map(|input| 2 + input % 2)
                .collect::<Vec<_>>();
            let child_dims = (0..input_count)
                .map(|input| {
                    (0..child_count)
                        .map(|child| 2 + (input + 2 * child) % 3)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let branch = node(Some(&parent_dims), &child_dims, &[2, 3], make_scalar);
            let children = (0..child_count).map(|child| child + 1).collect::<Vec<_>>();
            let child_messages = messages(&child_dims, make_scalar);
            let weights = (0..6)
                .map(|site| make_scalar(0.7 - site as f64 / 13.0, -0.2 + site as f64 / 17.0))
                .collect::<Vec<_>>();
            let sequential =
                contract_sequential(&branch, Some(&0), &children, &child_messages, &weights)
                    .unwrap();
            let production =
                contract_local_sequential(&branch, Some(&0), &children, &child_messages, &weights)
                    .unwrap();
            let general =
                contract_local_general(&branch, Some(&0), &children, &child_messages, &weights)
                    .unwrap();
            assert_near(&sequential, &general, tolerance);
            assert_near(&production, &general, tolerance);
            let dispatched =
                contract_local(&branch, Some(&0), &children, &child_messages, &weights).unwrap();
            assert_near(&dispatched, &general, tolerance);

            let root = node(None, &child_dims, &[2, 3], make_scalar);
            let sequential_root =
                contract_local_sequential(&root, None, &children, &child_messages, &weights)
                    .unwrap();
            let general_root =
                contract_local_general(&root, None, &children, &child_messages, &weights).unwrap();
            assert_near(&sequential_root, &general_root, tolerance);
            let dispatched_root =
                contract_local(&root, None, &children, &child_messages, &weights).unwrap();
            assert_near(&dispatched_root, &general_root, tolerance);
        }
    }
}

#[test]
fn sequential_contraction_matches_general_for_all_supported_scalars() {
    assert_general_cases(|real, _| real as f32, 5e-5);
    assert_general_cases(|real, _| real, 2e-13);
    assert_general_cases(
        |real, imaginary| num_complex::Complex32::new(real as f32, imaginary as f32),
        5e-5,
    );
    assert_general_cases(num_complex::Complex64::new, 2e-13);
}

#[test]
fn sequential_contraction_handles_a_root_with_three_inputs_and_three_children() {
    let child_dims = vec![vec![2, 3, 2], vec![3, 2, 4], vec![4, 2, 3]];
    let make_scalar = num_complex::Complex64::new;
    let node = node(None, &child_dims, &[2, 3], make_scalar);
    let children = vec![1, 2, 3];
    let child_messages = messages(&child_dims, make_scalar);
    let weights = (0..6)
        .map(|site| make_scalar(0.4 + site as f64 / 11.0, -0.1 + site as f64 / 19.0))
        .collect::<Vec<_>>();
    let sequential =
        contract_sequential(&node, None, &children, &child_messages, &weights).unwrap();
    let production =
        contract_local_sequential(&node, None, &children, &child_messages, &weights).unwrap();
    let general =
        contract_local_general(&node, None, &children, &child_messages, &weights).unwrap();
    assert_near(&sequential, &general, 2e-10);
    assert_near(&production, &general, 2e-10);
}

struct UniformCase {
    node: ProbeNode<f64, usize>,
    children: Vec<usize>,
    child_messages: Vec<Vec<f64>>,
    weights: Vec<f64>,
}

fn uniform_case(input_count: usize, child_count: usize, chi: usize) -> UniformCase {
    let parent_dims = vec![chi; input_count];
    let child_dims = vec![vec![chi; child_count]; input_count];
    let node = node(Some(&parent_dims), &child_dims, &[2], |real, _| real);
    let children = (0..child_count).map(|child| child + 1).collect::<Vec<_>>();
    let child_messages = messages(&child_dims, |real, _| real);
    let weights = vec![1.0, -0.7];
    UniformCase {
        node,
        children,
        child_messages,
        weights,
    }
}

#[test]
#[ignore = "manual local contraction benchmark; run on an isolated CPU set"]
fn checked_product_contraction_production_benchmarks() {
    let mut criterion = Criterion::default()
        .sample_size(15)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(3));

    for chi in [2, 4, 8] {
        let case = uniform_case(2, 3, chi);
        criterion.bench_function(&format!("n2_q3_generic_chi{chi}"), |bencher| {
            bencher.iter(|| {
                black_box(
                    contract_local_general(
                        &case.node,
                        Some(&0),
                        &case.children,
                        &case.child_messages,
                        &case.weights,
                    )
                    .unwrap(),
                )
            });
        });
        criterion.bench_function(&format!("n2_q3_production_chi{chi}"), |bencher| {
            bencher.iter(|| {
                black_box(
                    contract_local(
                        &case.node,
                        Some(&0),
                        &case.children,
                        &case.child_messages,
                        &case.weights,
                    )
                    .unwrap(),
                )
            });
        });
    }

    for chi in [2, 4] {
        let case = uniform_case(3, 2, chi);
        criterion.bench_function(&format!("n3_q2_generic_chi{chi}"), |bencher| {
            bencher.iter(|| {
                black_box(
                    contract_local_general(
                        &case.node,
                        Some(&0),
                        &case.children,
                        &case.child_messages,
                        &case.weights,
                    )
                    .unwrap(),
                )
            });
        });
    }
    for chi in [2, 4, 8] {
        let case = uniform_case(3, 2, chi);
        criterion.bench_function(&format!("n3_q2_production_chi{chi}"), |bencher| {
            bencher.iter(|| {
                black_box(
                    contract_local(
                        &case.node,
                        Some(&0),
                        &case.children,
                        &case.child_messages,
                        &case.weights,
                    )
                    .unwrap(),
                )
            });
        });
    }

    for chi in [2, 4, 8] {
        let case = uniform_case(2, 2, chi);
        criterion.bench_function(&format!("n2_q2_existing_special_chi{chi}"), |bencher| {
            bencher.iter(|| {
                black_box(
                    contract_local(
                        &case.node,
                        Some(&0),
                        &case.children,
                        &case.child_messages,
                        &case.weights,
                    )
                    .unwrap(),
                )
            });
        });
        criterion.bench_function(&format!("n2_q2_sequential_chi{chi}"), |bencher| {
            bencher.iter(|| {
                black_box(
                    contract_local_sequential(
                        &case.node,
                        Some(&0),
                        &case.children,
                        &case.child_messages,
                        &case.weights,
                    )
                    .unwrap(),
                )
            });
        });
    }
    criterion.final_summary();
}
