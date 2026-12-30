//! Random-probe validation for explicit Hadamard-product calls.

use std::collections::{BTreeMap, HashMap};
use std::mem::size_of;

use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use tensor4all_core::{DynIndex, IdxTensor, IndexLike};
use tensor4all_tensorbackend::ScaledSumSquares;
use tensor4all_treetn::TreeTN;

use crate::{Result, TreeAciError, TreeAciNode, TreeAciScalar};

const CHECK_SEED_XOR: u64 = 0x9e37_79b9_7f4a_7c15;
type TreeTopology<V> = (Vec<V>, BTreeMap<V, Vec<V>>);

/// Controls the optional random-probe check for [`crate::hadamard_many`].
///
/// The probe estimate is normalized by an estimate of the exact product norm.
/// It is a randomized check, not an error bound; errors spread over many grid
/// points can be underestimated by independent signs.
///
/// # Examples
///
/// ```
/// use tensor4all_treeaci::TreeAciProductErrorCheck;
///
/// let default = TreeAciProductErrorCheck::default();
/// assert_eq!(default.n_probes, 10);
/// let strict = TreeAciProductErrorCheck {
///     n_probes: 32,
///     relative_tolerance: 1.0e-5,
/// };
/// assert!(strict.relative_tolerance < default.relative_tolerance);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeAciProductErrorCheck {
    /// Number of independent random probes. Default: `10`.
    pub n_probes: usize,
    /// Largest estimated relative L2 error accepted. Default: `1e-3`.
    pub relative_tolerance: f64,
}

impl Default for TreeAciProductErrorCheck {
    fn default() -> Self {
        Self {
            n_probes: 10,
            relative_tolerance: 1.0e-3,
        }
    }
}

impl TreeAciProductErrorCheck {
    pub(crate) fn validate(&self) -> Result<()> {
        if self.n_probes == 0 {
            return Err(TreeAciError::InvalidOption {
                option: "product_error_check.n_probes",
                message: "must be nonzero",
            });
        }
        if !self.relative_tolerance.is_finite() || self.relative_tolerance < 0.0 {
            return Err(TreeAciError::InvalidOption {
                option: "product_error_check.relative_tolerance",
                message: "must be finite and nonnegative",
            });
        }
        Ok(())
    }
}

#[derive(Clone)]
struct CoreLayout<V> {
    dims: Vec<usize>,
    strides: Vec<usize>,
    site_axes: Vec<usize>,
    bond_axes: BTreeMap<V, usize>,
    bond_dims: BTreeMap<V, usize>,
}

struct Core<T, V> {
    layout: CoreLayout<V>,
    values: Vec<T>,
}

struct ProbeNode<T, V> {
    name: V,
    neighbors: Vec<V>,
    physical_indices: Vec<DynIndex>,
    physical_dims: Vec<usize>,
    physical_strides: Vec<usize>,
    cores: Vec<Core<T, V>>,
}

impl<T, V: TreeAciNode> ProbeNode<T, V> {
    fn local_dim(&self) -> Result<usize> {
        checked_product(
            self.physical_dims.iter().copied(),
            "product error check site dimension",
        )
    }

    fn physical_offset(&self, core: usize, flat_site: usize) -> usize {
        let layout = &self.cores[core].layout;
        self.physical_dims
            .iter()
            .zip(&self.physical_strides)
            .zip(&layout.site_axes)
            .fold(0usize, |offset, ((dim, site_stride), axis)| {
                let coordinate = (flat_site / site_stride) % dim;
                offset + coordinate * layout.strides[*axis]
            })
    }
}

struct ProbeTree<T, V> {
    nodes: BTreeMap<V, ProbeNode<T, V>>,
    order: Vec<V>,
    adjacency: BTreeMap<V, Vec<V>>,
}

impl<T, V: TreeAciNode> ProbeTree<T, V> {
    fn message_elements(&self) -> Result<usize> {
        let mut elements = 1usize;
        for node in self.nodes.values() {
            for neighbor in &node.neighbors {
                if node.name >= *neighbor {
                    continue;
                }
                let dims = node
                    .cores
                    .iter()
                    .map(|core| {
                        core.layout.bond_dims.get(neighbor).copied().ok_or(
                            TreeAciError::InternalInvariant {
                                message: "product error check node is missing an edge dimension",
                            },
                        )
                    })
                    .collect::<Result<Vec<_>>>()?;
                elements = elements
                    .checked_add(checked_product(
                        dims,
                        "product error check message elements",
                    )?)
                    .ok_or(TreeAciError::SizeOverflow {
                        context: "product error check message elements",
                    })?;
            }
        }
        Ok(elements)
    }

    fn max_local_probe_bytes(&self) -> Result<usize> {
        self.nodes
            .values()
            .map(|node| {
                let weights_bytes = node.local_dim()?.checked_mul(size_of::<T>()).ok_or(
                    TreeAciError::SizeOverflow {
                        context: "product error check local probe bytes",
                    },
                )?;
                let max_axis_dim = node.physical_dims.iter().copied().max().unwrap_or(0);
                let signs_bytes = max_axis_dim.checked_mul(size_of::<f64>()).ok_or(
                    TreeAciError::SizeOverflow {
                        context: "product error check local probe bytes",
                    },
                )?;
                weights_bytes
                    .checked_add(signs_bytes)
                    .ok_or(TreeAciError::SizeOverflow {
                        context: "product error check local probe bytes",
                    })
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .max()
            .ok_or(TreeAciError::InternalInvariant {
                message: "product error check has no nodes",
            })
    }

    fn max_chain_temporary_elements(&self) -> Result<usize> {
        let mut maximum = 0usize;
        for node in self.nodes.values() {
            if node.cores.len() != 2 {
                continue;
            }
            for parent in &node.neighbors {
                for child in &node.neighbors {
                    if parent == child {
                        continue;
                    }
                    let left = node.cores[0].layout.bond_dims.get(parent).copied().ok_or(
                        TreeAciError::InternalInvariant {
                            message: "product error check chain is missing a parent dimension",
                        },
                    )?;
                    let right = node.cores[1].layout.bond_dims.get(child).copied().ok_or(
                        TreeAciError::InternalInvariant {
                            message: "product error check chain is missing a child dimension",
                        },
                    )?;
                    maximum =
                        maximum.max(left.checked_mul(right).ok_or(TreeAciError::SizeOverflow {
                            context: "product error check chain temporary elements",
                        })?);
                }
            }
        }
        Ok(maximum)
    }

    fn max_branch_temporary_elements(&self) -> Result<usize> {
        let Some(root) = self.order.first() else {
            return Err(TreeAciError::InternalInvariant {
                message: "product error check has no root node",
            });
        };
        let mut maximum = 0usize;
        for node in self.nodes.values() {
            if node.name == *root || node.cores.len() != 2 || node.neighbors.len() != 3 {
                continue;
            }
            // A non-root degree-three node has one parent and two children.
            // Check each possible parent here so this bound does not depend on
            // the traversal order used by an individual probe.
            for parent in &node.neighbors {
                let children = node
                    .neighbors
                    .iter()
                    .filter(|neighbor| *neighbor != parent)
                    .collect::<Vec<_>>();
                let parent_a = *node.cores[0].layout.bond_dims.get(parent).ok_or(
                    TreeAciError::InternalInvariant {
                        message: "product error check branch is missing a parent dimension",
                    },
                )?;
                let parent_b = *node.cores[1].layout.bond_dims.get(parent).ok_or(
                    TreeAciError::InternalInvariant {
                        message: "product error check branch is missing a parent dimension",
                    },
                )?;
                let child0_b = *node.cores[1].layout.bond_dims.get(children[0]).ok_or(
                    TreeAciError::InternalInvariant {
                        message: "product error check branch is missing a child dimension",
                    },
                )?;
                let child1_a = *node.cores[0].layout.bond_dims.get(children[1]).ok_or(
                    TreeAciError::InternalInvariant {
                        message: "product error check branch is missing a child dimension",
                    },
                )?;
                let shared_dim =
                    child0_b
                        .checked_mul(child1_a)
                        .ok_or(TreeAciError::SizeOverflow {
                            context: "product error check branch temporary elements",
                        })?;
                let left = parent_a
                    .checked_mul(shared_dim)
                    .ok_or(TreeAciError::SizeOverflow {
                        context: "product error check branch temporary elements",
                    })?;
                let right = parent_b
                    .checked_mul(shared_dim)
                    .ok_or(TreeAciError::SizeOverflow {
                        context: "product error check branch temporary elements",
                    })?;
                maximum =
                    maximum.max(left.checked_add(right).ok_or(TreeAciError::SizeOverflow {
                        context: "product error check branch temporary elements",
                    })?);
            }
        }
        Ok(maximum)
    }

    fn max_sequential_temporary_elements(&self) -> Result<usize> {
        let Some(root) = self.order.first() else {
            return Err(TreeAciError::InternalInvariant {
                message: "product error check has no root node",
            });
        };
        let mut parent_by_node = BTreeMap::new();
        parent_by_node.insert(root.clone(), None::<V>);
        let mut traversal = vec![root.clone()];
        let mut cursor = 0usize;
        while cursor < traversal.len() {
            let name = traversal[cursor].clone();
            let node = self
                .nodes
                .get(&name)
                .ok_or(TreeAciError::InternalInvariant {
                    message: "product error check traversal node is missing",
                })?;
            for neighbor in &node.neighbors {
                if parent_by_node.contains_key(neighbor) {
                    continue;
                }
                parent_by_node.insert(neighbor.clone(), Some(name.clone()));
                traversal.push(neighbor.clone());
            }
            cursor += 1;
        }
        if traversal.len() != self.nodes.len() {
            return Err(TreeAciError::InternalInvariant {
                message: "product error check topology is disconnected",
            });
        }

        let mut maximum = 0usize;
        for name in &traversal {
            let node = self
                .nodes
                .get(name)
                .ok_or(TreeAciError::InternalInvariant {
                    message: "product error check traversal node is missing",
                })?;
            let parent = parent_by_node
                .get(name)
                .ok_or(TreeAciError::InternalInvariant {
                    message: "product error check traversal parent is missing",
                })?
                .as_ref();
            let children = node
                .neighbors
                .iter()
                .filter(|neighbor| {
                    parent_by_node
                        .get(*neighbor)
                        .and_then(Option::as_ref)
                        .is_some_and(|candidate_parent| candidate_parent == name)
                })
                .collect::<Vec<_>>();
            if node.cores.len() == 2
                && parent.is_some()
                && (children.len() == 1 || children.len() == 2)
            {
                // The two-core chain and degree-three branch paths have their
                // own exact temporary estimates above.
                continue;
            }
            maximum = maximum.max(sequential_temporary_peak(node, parent, &children)?);
        }
        Ok(maximum)
    }

    fn scratch_bytes(&self) -> Result<usize> {
        let scalar_size = size_of::<T>();
        // A probe contracts one node at a time. Specialized and sequential
        // contractions cannot be live together, so charge their largest peak.
        let temporary_elements = self
            .max_chain_temporary_elements()?
            .max(self.max_branch_temporary_elements()?)
            .max(self.max_sequential_temporary_elements()?);
        let message_and_temporary_elements = self
            .message_elements()?
            .checked_add(temporary_elements)
            .ok_or(TreeAciError::SizeOverflow {
                context: "product error check scratch elements",
            })?;
        let message_and_temporary_bytes = message_and_temporary_elements
            .checked_mul(scalar_size)
            .ok_or(TreeAciError::SizeOverflow {
            context: "product error check scratch bytes",
        })?;
        message_and_temporary_bytes
            .checked_add(self.max_local_probe_bytes()?)
            .ok_or(TreeAciError::SizeOverflow {
                context: "product error check scratch bytes",
            })
    }
}

/// Check the result of a simultaneous product without constructing a product
/// network. The output norm is not used as the denominator: a nearly zero
/// output could otherwise make a missing product look relatively small.
pub(crate) fn check_product_error<T, V>(
    inputs: &[TreeTN<IdxTensor, V>],
    output: &TreeTN<IdxTensor, V>,
    check: &TreeAciProductErrorCheck,
    seed: u64,
    max_working_bytes: usize,
) -> Result<()>
where
    T: TreeAciScalar,
    V: TreeAciNode,
{
    let input_refs = inputs.iter().collect::<Vec<_>>();
    let mut copied_core_bytes = 0usize;
    let product = ProbeTree::build(&input_refs, None, &mut copied_core_bytes, max_working_bytes)?;
    let output_refs = [output];
    let approximation = ProbeTree::build(
        &output_refs,
        Some(&product),
        &mut copied_core_bytes,
        max_working_bytes,
    )?;
    let scratch_bytes = product.scratch_bytes()?.max(approximation.scratch_bytes()?);
    let workspace_bytes =
        copied_core_bytes
            .checked_add(scratch_bytes)
            .ok_or(TreeAciError::SizeOverflow {
                context: "product error check workspace bytes",
            })?;
    if workspace_bytes > max_working_bytes {
        return Err(TreeAciError::ResourceLimit {
            resource: "product error check workspace bytes",
            requested: workspace_bytes,
            limit: max_working_bytes,
        });
    }

    let mut seed_rng = ChaCha8Rng::seed_from_u64(seed ^ CHECK_SEED_XOR);
    let mut residual_squares = ScaledSumSquares::default();
    let mut product_squares = ScaledSumSquares::default();
    for _ in 0..check.n_probes {
        let probe_seed = seed_rng.next_u64();
        let product_probe = contract_probe::<T, V>(&product, probe_seed)?;
        let output_probe = contract_probe::<T, V>(&approximation, probe_seed)?;
        let difference = product_probe - output_probe;
        let product_magnitude = product_probe.abs_val();
        let difference_magnitude = difference.abs_val();
        if !product_magnitude.is_finite() || !difference_magnitude.is_finite() {
            return Err(TreeAciError::NonFiniteValue {
                context: "product error check probe",
            });
        }
        product_squares.add_component(product_magnitude);
        residual_squares.add_component(difference_magnitude);
    }

    let estimated_product_norm = product_squares.root_mean_square(check.n_probes as f64);
    if !estimated_product_norm.is_finite() || estimated_product_norm == 0.0 {
        return Err(TreeAciError::ProductErrorCheckInvalidProductNorm {
            estimated_norm: estimated_product_norm,
        });
    }
    let estimated_relative_error = residual_squares.ratio_to(&product_squares);
    // `is_at_most_times` requires a positive factor and nonzero norms.
    let within_tolerance = residual_squares.is_zero()
        || (check.relative_tolerance > 0.0
            && residual_squares.is_at_most_times(check.relative_tolerance, &product_squares));
    if !within_tolerance {
        // Preserve a nonzero failure when the ratio underflows to zero.
        let reported_relative_error = if estimated_relative_error == 0.0 {
            f64::from_bits(1)
        } else {
            estimated_relative_error
        };
        return Err(TreeAciError::ProductErrorCheckFailed {
            estimated_relative_error: reported_relative_error,
            relative_tolerance: check.relative_tolerance,
            n_probes: check.n_probes,
        });
    }
    Ok(())
}

impl<T, V: TreeAciNode> ProbeTree<T, V>
where
    T: TreeAciScalar,
{
    fn build(
        trees: &[&TreeTN<IdxTensor, V>],
        reference: Option<&Self>,
        copied_core_bytes: &mut usize,
        max_working_bytes: usize,
    ) -> Result<Self> {
        let Some(first) = trees.first() else {
            return Err(TreeAciError::NoInputs);
        };
        let (mut order, adjacency) = topology(first)?;
        order.sort();
        if let Some(reference) = reference {
            if order != reference.order || adjacency != reference.adjacency {
                return Err(TreeAciError::TopologyMismatch { input: trees.len() });
            }
        }
        for (input, tree) in trees.iter().enumerate().skip(1) {
            let (mut other_order, other_adjacency) = topology(tree)?;
            other_order.sort();
            if order != other_order || adjacency != other_adjacency {
                return Err(TreeAciError::TopologyMismatch { input });
            }
        }

        let mut nodes = BTreeMap::new();
        for name in &order {
            let neighbors =
                adjacency
                    .get(name)
                    .cloned()
                    .ok_or(TreeAciError::InternalInvariant {
                        message: "product error check topology is missing a node",
                    })?;
            let physical_indices = if let Some(reference) = reference {
                reference
                    .nodes
                    .get(name)
                    .ok_or(TreeAciError::TopologyMismatch { input: trees.len() })?
                    .physical_indices
                    .clone()
            } else {
                let tensor = first
                    .tensor_by_name(name)
                    .ok_or(TreeAciError::InternalInvariant {
                        message: "product error check input is missing a node tensor",
                    })?;
                let bond_axes = bond_axes(first, name, &neighbors)?;
                tensor
                    .indices()
                    .iter()
                    .enumerate()
                    .filter(|(axis, _)| !bond_axes.values().any(|bond_axis| bond_axis == axis))
                    .map(|(_, index)| index.clone())
                    .collect()
            };
            let physical_dims = physical_indices
                .iter()
                .map(DynIndex::dim)
                .collect::<Vec<_>>();
            let physical_strides = column_major_strides(&physical_dims)?;
            let mut cores = Vec::with_capacity(trees.len());
            for tree in trees {
                let tensor = tree
                    .tensor_by_name(name)
                    .ok_or(TreeAciError::InternalInvariant {
                        message: "product error check input is missing a node tensor",
                    })?;
                let layout = core_layout(tree, name, &neighbors, &physical_indices)?;
                let elements = checked_product(
                    layout.dims.iter().copied(),
                    "product error check core elements",
                )?;
                let core_bytes =
                    elements
                        .checked_mul(size_of::<T>())
                        .ok_or(TreeAciError::SizeOverflow {
                            context: "product error check core bytes",
                        })?;
                let new_total = copied_core_bytes.checked_add(core_bytes).ok_or(
                    TreeAciError::SizeOverflow {
                        context: "product error check core bytes",
                    },
                )?;
                if new_total > max_working_bytes {
                    return Err(TreeAciError::ResourceLimit {
                        resource: "product error check workspace bytes",
                        requested: new_total,
                        limit: max_working_bytes,
                    });
                }
                let values =
                    tensor
                        .dense_host_values::<T>()
                        .map_err(|error| TreeAciError::Numerical {
                            message: format!("could not read a product error check core: {error}"),
                        })?;
                crate::scalar::ensure_finite_values(&values, "product error check core")?;
                if values.len() != elements {
                    return Err(TreeAciError::LengthMismatch {
                        expected: elements,
                        actual: values.len(),
                    });
                }
                *copied_core_bytes = new_total;
                cores.push(Core { layout, values });
            }
            nodes.insert(
                name.clone(),
                ProbeNode {
                    name: name.clone(),
                    neighbors,
                    physical_indices,
                    physical_dims,
                    physical_strides,
                    cores,
                },
            );
        }
        Ok(Self {
            nodes,
            order,
            adjacency,
        })
    }
}

fn topology<T, V>(tree: &TreeTN<T, V>) -> Result<TreeTopology<V>>
where
    T: tensor4all_core::TensorLike<Index = DynIndex>,
    V: TreeAciNode,
{
    let mut names = tree.node_names();
    names.sort();
    if names.is_empty() || names.len() != tree.node_count() {
        return Err(TreeAciError::InternalInvariant {
            message: "product error check received an empty or inconsistent tree",
        });
    }
    let index_to_name = names
        .iter()
        .filter_map(|name| tree.node_index(name).map(|index| (index, name.clone())))
        .collect::<HashMap<_, _>>();
    let mut adjacency = names
        .iter()
        .cloned()
        .map(|name| (name, Vec::new()))
        .collect::<BTreeMap<_, _>>();
    for name in &names {
        let index = tree
            .node_index(name)
            .ok_or(TreeAciError::InternalInvariant {
                message: "product error check could not resolve a node index",
            })?;
        for (_, neighbor_index) in tree.edges_for_node(index) {
            let neighbor =
                index_to_name
                    .get(&neighbor_index)
                    .ok_or(TreeAciError::InternalInvariant {
                        message: "product error check could not resolve an adjacent node",
                    })?;
            adjacency
                .get_mut(name)
                .ok_or(TreeAciError::InternalInvariant {
                    message: "product error check adjacency is missing a node",
                })?
                .push(neighbor.clone());
        }
    }
    for neighbors in adjacency.values_mut() {
        neighbors.sort();
        neighbors.dedup();
    }
    Ok((names, adjacency))
}

fn bond_axes<V: TreeAciNode>(
    tree: &TreeTN<IdxTensor, V>,
    name: &V,
    neighbors: &[V],
) -> Result<BTreeMap<V, usize>> {
    let tensor = tree
        .tensor_by_name(name)
        .ok_or(TreeAciError::InternalInvariant {
            message: "product error check is missing a node tensor",
        })?;
    let mut axes = BTreeMap::new();
    for neighbor in neighbors {
        let other = tree
            .tensor_by_name(neighbor)
            .ok_or(TreeAciError::InternalInvariant {
                message: "product error check is missing an adjacent tensor",
            })?;
        let shared = tensor
            .indices()
            .iter()
            .enumerate()
            .filter(|(_, index)| other.indices().contains(index))
            .map(|(axis, _)| axis)
            .collect::<Vec<_>>();
        if shared.len() != 1 {
            return Err(TreeAciError::InternalInvariant {
                message: "product error check edge does not have one shared bond index",
            });
        }
        axes.insert(neighbor.clone(), shared[0]);
    }
    Ok(axes)
}

fn core_layout<V: TreeAciNode>(
    tree: &TreeTN<IdxTensor, V>,
    name: &V,
    neighbors: &[V],
    physical_indices: &[DynIndex],
) -> Result<CoreLayout<V>> {
    let tensor = tree
        .tensor_by_name(name)
        .ok_or(TreeAciError::InternalInvariant {
            message: "product error check is missing a node tensor",
        })?;
    let dims = tensor.dims();
    let strides = column_major_strides(&dims)?;
    let bond_axes = bond_axes(tree, name, neighbors)?;
    let mut occupied = std::collections::BTreeSet::new();
    for axis in bond_axes.values() {
        if !occupied.insert(*axis) {
            return Err(TreeAciError::InternalInvariant {
                message: "product error check found duplicate bond axes",
            });
        }
    }
    let mut site_axes = Vec::with_capacity(physical_indices.len());
    for index in physical_indices {
        let matches = tensor
            .indices()
            .iter()
            .enumerate()
            .filter(|(_, candidate)| *candidate == index)
            .map(|(axis, _)| axis)
            .collect::<Vec<_>>();
        if matches.len() != 1 || occupied.contains(&matches[0]) {
            return Err(TreeAciError::PhysicalIndexMismatch {
                input: 0,
                node: format!("{name:?}"),
            });
        }
        site_axes.push(matches[0]);
        occupied.insert(matches[0]);
    }
    if occupied.len() != dims.len() {
        return Err(TreeAciError::PhysicalIndexMismatch {
            input: 0,
            node: format!("{name:?}"),
        });
    }
    let bond_dims = bond_axes
        .iter()
        .map(|(neighbor, axis)| (neighbor.clone(), dims[*axis]))
        .collect();
    Ok(CoreLayout {
        dims,
        strides,
        site_axes,
        bond_axes,
        bond_dims,
    })
}

fn column_major_strides(dims: &[usize]) -> Result<Vec<usize>> {
    let mut strides = Vec::with_capacity(dims.len());
    let mut stride = 1usize;
    for dim in dims {
        strides.push(stride);
        stride = stride.checked_mul(*dim).ok_or(TreeAciError::SizeOverflow {
            context: "product error check tensor strides",
        })?;
    }
    Ok(strides)
}

fn checked_product(
    values: impl IntoIterator<Item = usize>,
    context: &'static str,
) -> Result<usize> {
    values.into_iter().try_fold(1usize, |product, value| {
        product
            .checked_mul(value)
            .ok_or(TreeAciError::SizeOverflow { context })
    })
}

fn sequential_temporary_peak<T, V: TreeAciNode>(
    node: &ProbeNode<T, V>,
    parent: Option<&V>,
    children: &[&V],
) -> Result<usize> {
    let Some(first_core) = node.cores.first() else {
        return Err(TreeAciError::InternalInvariant {
            message: "product error check node has no input cores",
        });
    };
    let mut current = node.local_dim()?;
    if let Some(parent) = parent {
        let parent_dim = first_core.layout.bond_dims.get(parent).copied().ok_or(
            TreeAciError::InternalInvariant {
                message: "product error check sequential parent dimension is missing",
            },
        )?;
        current = current
            .checked_mul(parent_dim)
            .ok_or(TreeAciError::SizeOverflow {
                context: "product error check sequential temporary elements",
            })?;
    }
    for child in children {
        let child_dim = first_core.layout.bond_dims.get(*child).copied().ok_or(
            TreeAciError::InternalInvariant {
                message: "product error check sequential child dimension is missing",
            },
        )?;
        current = current
            .checked_mul(child_dim)
            .ok_or(TreeAciError::SizeOverflow {
                context: "product error check sequential temporary elements",
            })?;
    }

    let mut maximum = current;
    for child in children {
        let first_dim = first_core.layout.bond_dims.get(*child).copied().ok_or(
            TreeAciError::InternalInvariant {
                message: "product error check sequential child dimension is missing",
            },
        )?;
        if first_dim == 0 || current % first_dim != 0 {
            return Err(TreeAciError::InternalInvariant {
                message: "product error check sequential child dimension is inconsistent",
            });
        }
        let other_dims =
            node.cores
                .iter()
                .skip(1)
                .map(|core| {
                    core.layout.bond_dims.get(*child).copied().ok_or(
                        TreeAciError::InternalInvariant {
                            message: "product error check sequential child dimension is missing",
                        },
                    )
                })
                .collect::<Result<Vec<_>>>()?;
        let next = (current / first_dim)
            .checked_mul(checked_product(
                other_dims,
                "product error check sequential temporary elements",
            )?)
            .ok_or(TreeAciError::SizeOverflow {
                context: "product error check sequential temporary elements",
            })?;
        maximum = maximum.max(
            current
                .checked_add(next)
                .ok_or(TreeAciError::SizeOverflow {
                    context: "product error check sequential temporary elements",
                })?,
        );
        current = next;
    }

    for core in node.cores.iter().skip(1) {
        let reduction_dims = children
            .iter()
            .map(|child| {
                core.layout
                    .bond_dims
                    .get(*child)
                    .copied()
                    .ok_or(TreeAciError::InternalInvariant {
                        message: "product error check sequential reduction dimension is missing",
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        let reduction = checked_product(
            reduction_dims,
            "product error check sequential reduction elements",
        )?;
        if reduction == 0 || current % reduction != 0 {
            return Err(TreeAciError::InternalInvariant {
                message: "product error check sequential reduction dimensions are inconsistent",
            });
        }
        let parent_dim =
            if let Some(parent) = parent {
                core.layout.bond_dims.get(parent).copied().ok_or(
                    TreeAciError::InternalInvariant {
                        message: "product error check sequential parent dimension is missing",
                    },
                )?
            } else {
                1
            };
        let next =
            (current / reduction)
                .checked_mul(parent_dim)
                .ok_or(TreeAciError::SizeOverflow {
                    context: "product error check sequential temporary elements",
                })?;
        maximum = maximum.max(
            current
                .checked_add(next)
                .ok_or(TreeAciError::SizeOverflow {
                    context: "product error check sequential temporary elements",
                })?,
        );
        current = next;
    }

    let parent_count = if let Some(parent) = parent {
        let parent_dims =
            node.cores
                .iter()
                .map(|core| {
                    core.layout.bond_dims.get(parent).copied().ok_or(
                        TreeAciError::InternalInvariant {
                            message: "product error check sequential output dimension is missing",
                        },
                    )
                })
                .collect::<Result<Vec<_>>>()?;
        checked_product(
            parent_dims,
            "product error check sequential output elements",
        )?
    } else {
        1
    };
    let expected_current =
        node.local_dim()?
            .checked_mul(parent_count)
            .ok_or(TreeAciError::SizeOverflow {
                context: "product error check sequential temporary elements",
            })?;
    if current != expected_current {
        return Err(TreeAciError::InternalInvariant {
            message: "product error check sequential workspace dimensions are inconsistent",
        });
    }
    Ok(maximum)
}

fn contract_probe<T, V>(tree: &ProbeTree<T, V>, seed: u64) -> Result<T>
where
    T: TreeAciScalar,
    V: TreeAciNode,
{
    let root = tree.order.first().ok_or(TreeAciError::InternalInvariant {
        message: "product error check has no root node",
    })?;
    let mut parent_by_node = BTreeMap::new();
    parent_by_node.insert(root.clone(), None::<V>);
    let mut traversal = vec![root.clone()];
    let mut cursor = 0usize;
    while cursor < traversal.len() {
        let name = traversal[cursor].clone();
        let node = tree
            .nodes
            .get(&name)
            .ok_or(TreeAciError::InternalInvariant {
                message: "product error check traversal node is missing",
            })?;
        for neighbor in &node.neighbors {
            if parent_by_node.contains_key(neighbor) {
                continue;
            }
            parent_by_node.insert(neighbor.clone(), Some(name.clone()));
            traversal.push(neighbor.clone());
        }
        cursor += 1;
    }
    if traversal.len() != tree.nodes.len() {
        return Err(TreeAciError::InternalInvariant {
            message: "product error check topology is disconnected",
        });
    }

    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ CHECK_SEED_XOR);
    let mut messages = BTreeMap::<V, Vec<T>>::new();
    for name in traversal.iter().rev() {
        let node = tree
            .nodes
            .get(name)
            .ok_or(TreeAciError::InternalInvariant {
                message: "product error check traversal node is missing",
            })?;
        let parent = parent_by_node
            .get(name)
            .ok_or(TreeAciError::InternalInvariant {
                message: "product error check traversal parent is missing",
            })?
            .as_ref();
        let children = node
            .neighbors
            .iter()
            .filter(|neighbor| {
                parent_by_node
                    .get(*neighbor)
                    .and_then(Option::as_ref)
                    .is_some_and(|candidate_parent| candidate_parent == name)
            })
            .cloned()
            .collect::<Vec<_>>();
        let child_messages = children
            .iter()
            .map(|child| {
                messages
                    .remove(child)
                    .ok_or(TreeAciError::InternalInvariant {
                        message: "product error check child message is missing",
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        let weights = local_probe_weights::<T, V>(node, &mut rng)?;
        let message = contract_local(node, parent, &children, &child_messages, &weights)?;
        if parent.is_some() {
            messages.insert(name.clone(), message);
        } else {
            return message
                .first()
                .copied()
                .ok_or(TreeAciError::InternalInvariant {
                    message: "product error check root contraction is empty",
                });
        }
    }
    Err(TreeAciError::InternalInvariant {
        message: "product error check traversal did not contract a root",
    })
}

fn local_probe_weights<T, V>(node: &ProbeNode<T, V>, rng: &mut ChaCha8Rng) -> Result<Vec<T>>
where
    T: TreeAciScalar,
    V: TreeAciNode,
{
    let local_dim = node.local_dim()?;
    let mut weights = vec![T::one(); local_dim];
    for (axis, dim) in node.physical_dims.iter().copied().enumerate() {
        let mut signs = vec![0.0; dim];
        tensor4all_core::random_probe::fill_rademacher(rng, &mut signs);
        for (flat, weight) in weights.iter_mut().enumerate() {
            let coordinate = (flat / node.physical_strides[axis]) % dim;
            *weight = *weight * T::from_f64(signs[coordinate]);
        }
    }
    Ok(weights)
}

fn contract_local<T, V>(
    node: &ProbeNode<T, V>,
    parent: Option<&V>,
    children: &[V],
    child_messages: &[Vec<T>],
    weights: &[T],
) -> Result<Vec<T>>
where
    T: TreeAciScalar,
    V: TreeAciNode,
{
    if children.len() != child_messages.len() {
        return Err(TreeAciError::InternalInvariant {
            message: "product error check child IDs and messages have different lengths",
        });
    }
    if node.cores.len() == 2 {
        if let (Some(parent), [child], [child_message]) = (parent, children, child_messages) {
            return contract_two_core_chain_node(node, parent, child, child_message, weights);
        }
        if let (Some(parent), [child0, child1], [message0, message1]) =
            (parent, children, child_messages)
        {
            return contract_two_core_branch_node(
                node, parent, child0, message0, child1, message1, weights,
            );
        }
    }
    contract_local_sequential(node, parent, children, child_messages, weights)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LocalAxis {
    Parent(usize),
    Site,
    Child(usize, usize),
}

fn local_axis_dim<T, V: TreeAciNode>(
    node: &ProbeNode<T, V>,
    parent: Option<&V>,
    children: &[V],
    local_dim: usize,
    axis: LocalAxis,
) -> Result<usize> {
    match axis {
        LocalAxis::Parent(input) => {
            let parent = parent.ok_or(TreeAciError::InternalInvariant {
                message: "product error check sequential axis has no parent node",
            })?;
            node.cores[input]
                .layout
                .bond_dims
                .get(parent)
                .copied()
                .ok_or(TreeAciError::InternalInvariant {
                    message: "product error check sequential parent dimension is missing",
                })
        }
        LocalAxis::Site => Ok(local_dim),
        LocalAxis::Child(child, input) => {
            let child = children.get(child).ok_or(TreeAciError::InternalInvariant {
                message: "product error check sequential child index is missing",
            })?;
            node.cores[input]
                .layout
                .bond_dims
                .get(child)
                .copied()
                .ok_or(TreeAciError::InternalInvariant {
                    message: "product error check sequential child dimension is missing",
                })
        }
    }
}

fn decode_coordinates_into(flat: usize, dims: &[usize], strides: &[usize], coords: &mut [usize]) {
    for ((coordinate, dim), stride) in coords.iter_mut().zip(dims).zip(strides) {
        *coordinate = (flat / stride) % dim;
    }
}

/// Absorb child messages one at a time into the first input core, then merge
/// each remaining input core. The two-core chain and degree-three branch
/// kernels above keep their specialized contraction orders.
fn contract_local_sequential<T, V>(
    node: &ProbeNode<T, V>,
    parent: Option<&V>,
    children: &[V],
    child_messages: &[Vec<T>],
    weights: &[T],
) -> Result<Vec<T>>
where
    T: TreeAciScalar,
    V: TreeAciNode,
{
    if node.cores.is_empty() || children.len() != child_messages.len() {
        return Err(TreeAciError::InternalInvariant {
            message: "product error check sequential inputs are inconsistent",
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
        labels.push(LocalAxis::Parent(0));
    }
    labels.push(LocalAxis::Site);
    labels.extend((0..children.len()).map(|child| LocalAxis::Child(child, 0)));
    let dims = labels
        .iter()
        .copied()
        .map(|axis| local_axis_dim(node, parent, children, local_dim, axis))
        .collect::<Result<Vec<_>>>()?;
    if dims.contains(&0) {
        return Err(TreeAciError::InternalInvariant {
            message: "product error check sequential encountered a zero dimension",
        });
    }
    let mut strides = column_major_strides(&dims)?;
    let initial_len = checked_product(dims.iter().copied(), "product error check sequential core")?;
    let mut values = vec![T::zero(); initial_len];
    let core = &node.cores[0];
    let site_axis = labels
        .iter()
        .position(|axis| *axis == LocalAxis::Site)
        .ok_or(TreeAciError::InternalInvariant {
            message: "product error check sequential site axis is missing",
        })?;
    let parent_axis = parent
        .map(|_| {
            labels
                .iter()
                .position(|axis| *axis == LocalAxis::Parent(0))
                .ok_or(TreeAciError::InternalInvariant {
                    message: "product error check sequential first parent axis is missing",
                })
        })
        .transpose()?;
    let core_parent_axis = parent
        .map(|parent| {
            core.layout
                .bond_axes
                .get(parent)
                .copied()
                .ok_or(TreeAciError::InternalInvariant {
                    message: "product error check sequential first parent bond is missing",
                })
        })
        .transpose()?;
    let core_child_axes = children
        .iter()
        .map(|child| {
            core.layout
                .bond_axes
                .get(child)
                .copied()
                .ok_or(TreeAciError::InternalInvariant {
                    message: "product error check sequential first child bond is missing",
                })
        })
        .collect::<Result<Vec<_>>>()?;
    let first_child_axes = (0..children.len())
        .map(|child_index| {
            labels
                .iter()
                .position(|axis| *axis == LocalAxis::Child(child_index, 0))
                .ok_or(TreeAciError::InternalInvariant {
                    message: "product error check sequential first child axis is missing",
                })
        })
        .collect::<Result<Vec<_>>>()?;
    let mut coords = vec![0usize; dims.len()];
    for (flat, value) in values.iter_mut().enumerate() {
        decode_coordinates_into(flat, &dims, &strides, &mut coords);
        let mut offset = node.physical_offset(0, coords[site_axis]);
        if let (Some(parent_axis), Some(core_axis)) = (parent_axis, core_parent_axis) {
            offset += coords[parent_axis] * core.layout.strides[core_axis];
        }
        for (child_index, core_axis) in core_child_axes.iter().copied().enumerate() {
            offset += coords[first_child_axes[child_index]] * core.layout.strides[core_axis];
        }
        *value = *core
            .values
            .get(offset)
            .ok_or(TreeAciError::InternalInvariant {
                message: "product error check sequential first core offset is out of bounds",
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
                            message:
                                "product error check sequential child message dimension is missing",
                        },
                    )
                })
                .collect::<Result<Vec<_>>>()?;
        let message_len = checked_product(
            message_dims.iter().copied(),
            "product error check sequential child message",
        )?;
        if message.len() != message_len {
            return Err(TreeAciError::LengthMismatch {
                expected: message_len,
                actual: message.len(),
            });
        }
        let axis = labels
            .iter()
            .position(|candidate| *candidate == LocalAxis::Child(child_index, 0))
            .ok_or(TreeAciError::InternalInvariant {
                message: "product error check sequential child axis is missing before absorption",
            })?;
        let mut new_labels = labels[..axis].to_vec();
        new_labels.extend((1..input_count).map(|input| LocalAxis::Child(child_index, input)));
        new_labels.extend_from_slice(&labels[axis + 1..]);
        let new_dims = new_labels
            .iter()
            .copied()
            .map(|label| local_axis_dim(node, parent, children, local_dim, label))
            .collect::<Result<Vec<_>>>()?;
        let new_strides = column_major_strides(&new_dims)?;
        let new_len = checked_product(
            new_dims.iter().copied(),
            "product error check sequential message",
        )?;
        let message_strides = column_major_strides(&message_dims)?;
        let message_axes = (1..input_count)
            .map(|input| {
                new_labels
                    .iter()
                    .position(|candidate| *candidate == LocalAxis::Child(child_index, input))
                    .ok_or(TreeAciError::InternalInvariant {
                        message: "product error check sequential absorbed message axis is missing",
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        let inserted_axes = input_count.saturating_sub(1);
        let mut next = vec![T::zero(); new_len];
        let mut new_coords = vec![0usize; new_dims.len()];
        for (new_flat, next_value) in next.iter_mut().enumerate() {
            decode_coordinates_into(new_flat, &new_dims, &new_strides, &mut new_coords);
            let mut sum = T::zero();
            for first_state in 0..message_dims[0] {
                let mut old_offset = first_state * strides[axis];
                for (old_axis, old_stride) in strides.iter().copied().enumerate() {
                    if old_axis == axis {
                        continue;
                    }
                    let new_axis = if old_axis < axis {
                        old_axis
                    } else {
                        old_axis - 1 + inserted_axes
                    };
                    old_offset += new_coords[new_axis] * old_stride;
                }
                let mut message_offset = first_state;
                for (input, message_axis) in message_axes.iter().copied().enumerate() {
                    message_offset += new_coords[message_axis] * message_strides[input + 1];
                }
                sum = sum + values[old_offset] * message[message_offset];
            }
            *next_value = sum;
        }
        values = next;
        labels = new_labels;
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
                    .position(|axis| *axis == LocalAxis::Child(child_index, input))
                    .ok_or(TreeAciError::InternalInvariant {
                        message: "product error check sequential merge child axis is missing",
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut new_labels = labels
            .iter()
            .copied()
            .filter(|axis| matches!(axis, LocalAxis::Parent(_)))
            .collect::<Vec<_>>();
        if parent.is_some() {
            new_labels.push(LocalAxis::Parent(input));
        }
        new_labels.push(LocalAxis::Site);
        new_labels.extend(
            labels.iter().copied().filter(
                |axis| matches!(axis, LocalAxis::Child(_, axis_input) if *axis_input > input),
            ),
        );
        let new_dims = new_labels
            .iter()
            .copied()
            .map(|label| local_axis_dim(node, parent, children, local_dim, label))
            .collect::<Result<Vec<_>>>()?;
        let new_strides = column_major_strides(&new_dims)?;
        let new_len = checked_product(
            new_dims.iter().copied(),
            "product error check sequential core merge",
        )?;
        let reduction_dims = children
            .iter()
            .map(|child| {
                core.layout
                    .bond_dims
                    .get(child)
                    .copied()
                    .ok_or(TreeAciError::InternalInvariant {
                        message:
                            "product error check sequential merge core child dimension is missing",
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        let reduction_len = checked_product(
            reduction_dims.iter().copied(),
            "product error check sequential core merge reduction",
        )?;
        let temp_to_output = labels
            .iter()
            .enumerate()
            .map(|(old_axis, label)| {
                if matches!(label, LocalAxis::Child(_, axis_input) if *axis_input == input) {
                    Ok(None)
                } else {
                    new_labels
                        .iter()
                        .position(|candidate| candidate == label)
                        .map(|new_axis| Some((old_axis, new_axis)))
                        .ok_or(TreeAciError::InternalInvariant {
                            message:
                                "product error check sequential merge retained axis is missing",
                        })
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let site_axis = new_labels
            .iter()
            .position(|axis| *axis == LocalAxis::Site)
            .ok_or(TreeAciError::InternalInvariant {
                message: "product error check sequential merged site axis is missing",
            })?;
        let parent_axis = parent
            .map(|_| {
                new_labels
                    .iter()
                    .position(|axis| *axis == LocalAxis::Parent(input))
                    .ok_or(TreeAciError::InternalInvariant {
                        message: "product error check sequential merged parent axis is missing",
                    })
            })
            .transpose()?;
        let core_child_axes = children
            .iter()
            .map(|child| {
                core.layout
                    .bond_axes
                    .get(child)
                    .copied()
                    .ok_or(TreeAciError::InternalInvariant {
                        message: "product error check sequential merged core child axis is missing",
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        let core_parent_axis =
            parent
                .map(|parent| {
                    core.layout.bond_axes.get(parent).copied().ok_or(
                        TreeAciError::InternalInvariant {
                            message:
                                "product error check sequential merged core parent axis is missing",
                        },
                    )
                })
                .transpose()?;
        let mut next = vec![T::zero(); new_len];
        let mut new_coords = vec![0usize; new_dims.len()];
        for (new_flat, next_value) in next.iter_mut().enumerate() {
            decode_coordinates_into(new_flat, &new_dims, &new_strides, &mut new_coords);
            let site = new_coords[site_axis];
            let mut temp_base = 0usize;
            for mapped in temp_to_output.iter().flatten() {
                let (old_axis, new_axis) = *mapped;
                temp_base += new_coords[new_axis] * strides[old_axis];
            }
            let mut core_base = node.physical_offset(input, site);
            if let (Some(core_axis), Some(parent_axis)) = (core_parent_axis, parent_axis) {
                core_base += new_coords[parent_axis] * core.layout.strides[core_axis];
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

    let parent_count = if parent.is_some() {
        checked_product(
            node.cores.iter().map(|core| {
                parent
                    .and_then(|parent| core.layout.bond_dims.get(parent).copied())
                    .unwrap_or(0)
            }),
            "product error check sequential output",
        )?
    } else {
        1
    };
    let site_axis = labels
        .iter()
        .position(|axis| *axis == LocalAxis::Site)
        .ok_or(TreeAciError::InternalInvariant {
            message: "product error check sequential final site axis is missing",
        })?;
    let expected_len = parent_count
        .checked_mul(local_dim)
        .ok_or(TreeAciError::SizeOverflow {
            context: "product error check sequential output",
        })?;
    if site_axis + 1 != labels.len() || values.len() != expected_len {
        return Err(TreeAciError::InternalInvariant {
            message: "product error check sequential final layout is inconsistent",
        });
    }
    let mut output = vec![T::zero(); parent_count];
    for site in 0..local_dim {
        for parent_state in 0..parent_count {
            output[parent_state] =
                output[parent_state] + weights[site] * values[parent_state + parent_count * site];
        }
    }
    crate::scalar::ensure_finite_values(&output, "product error check message")?;
    Ok(output)
}

#[cfg(test)]
fn contract_local_general<T, V>(
    node: &ProbeNode<T, V>,
    parent: Option<&V>,
    children: &[V],
    child_messages: &[Vec<T>],
    weights: &[T],
) -> Result<Vec<T>>
where
    T: TreeAciScalar,
    V: TreeAciNode,
{
    let output_dims = if let Some(parent) = parent {
        node.cores
            .iter()
            .map(|core| core.layout.bond_dims.get(parent).copied())
            .collect::<Option<Vec<_>>>()
            .ok_or(TreeAciError::InternalInvariant {
                message: "product error check parent bond dimension is missing",
            })?
    } else {
        Vec::new()
    };
    let output_dim = if parent.is_some() {
        checked_product(
            output_dims.iter().copied(),
            "product error check output message",
        )?
    } else {
        1
    };
    let mut child_combo_count = 1usize;
    for message in child_messages {
        child_combo_count =
            child_combo_count
                .checked_mul(message.len())
                .ok_or(TreeAciError::SizeOverflow {
                    context: "product error check child message combinations",
                })?;
    }
    let mut output = vec![T::zero(); output_dim];
    let mut output_coordinates = vec![0usize; node.cores.len()];
    let mut child_coordinates = vec![vec![0usize; node.cores.len()]; children.len()];
    let mut child_offsets = vec![0usize; node.cores.len()];
    let mut parent_offsets = vec![0usize; node.cores.len()];
    let mut physical_offsets = vec![0usize; node.cores.len()];
    for (output_state, output_value) in output.iter_mut().enumerate() {
        if let Some(parent) = parent {
            decode_bond_state(node, parent, output_state, &mut output_coordinates)?;
        }
        for (input, core) in node.cores.iter().enumerate() {
            parent_offsets[input] =
                if let Some(parent) = parent {
                    let axis = core.layout.bond_axes.get(parent).ok_or(
                        TreeAciError::InternalInvariant {
                            message: "product error check parent bond axis is missing",
                        },
                    )?;
                    output_coordinates[input] * core.layout.strides[*axis]
                } else {
                    0
                };
        }
        for (site, weight) in weights.iter().copied().enumerate() {
            for (input, offset) in physical_offsets.iter_mut().enumerate() {
                *offset = node.physical_offset(input, site);
            }
            let mut sum = T::zero();
            for combo in 0..child_combo_count {
                let mut remainder = combo;
                let mut child_weight = T::one();
                child_offsets.fill(0);
                for child_index in 0..children.len() {
                    let message = &child_messages[child_index];
                    let state = remainder % message.len();
                    remainder /= message.len();
                    child_weight = child_weight * message[state];
                    decode_bond_state(
                        node,
                        &children[child_index],
                        state,
                        &mut child_coordinates[child_index],
                    )?;
                    for (input, core) in node.cores.iter().enumerate() {
                        let axis = core.layout.bond_axes.get(&children[child_index]).ok_or(
                            TreeAciError::InternalInvariant {
                                message: "product error check child bond axis is missing",
                            },
                        )?;
                        child_offsets[input] +=
                            child_coordinates[child_index][input] * core.layout.strides[*axis];
                    }
                }
                let mut core_product = T::one();
                for input in 0..node.cores.len() {
                    let offset =
                        physical_offsets[input] + parent_offsets[input] + child_offsets[input];
                    let value = node.cores[input].values.get(offset).copied().ok_or(
                        TreeAciError::InternalInvariant {
                            message: "product error check core offset is out of bounds",
                        },
                    )?;
                    core_product = core_product * value;
                }
                sum = sum + child_weight * core_product;
            }
            *output_value = *output_value + weight * sum;
        }
    }
    crate::scalar::ensure_finite_values(&output, "product error check message")?;
    Ok(output)
}

// contraction-kernel-ok: the fixed two-core branch layout is contracted in
// place from mixed-radix core storage; materializing a general tensor product
// here would add a larger intermediate than the two reusable transformed
// slices below.
fn contract_two_core_branch_node<T, V>(
    node: &ProbeNode<T, V>,
    parent: &V,
    child0: &V,
    message0: &[T],
    child1: &V,
    message1: &[T],
    weights: &[T],
) -> Result<Vec<T>>
where
    T: TreeAciScalar,
    V: TreeAciNode,
{
    let core_a = &node.cores[0];
    let core_b = &node.cores[1];
    let parent_a = *core_a
        .layout
        .bond_dims
        .get(parent)
        .ok_or(TreeAciError::InternalInvariant {
            message: "product error check first branch parent bond is missing",
        })?;
    let parent_b = *core_b
        .layout
        .bond_dims
        .get(parent)
        .ok_or(TreeAciError::InternalInvariant {
            message: "product error check second branch parent bond is missing",
        })?;
    let child0_a = *core_a
        .layout
        .bond_dims
        .get(child0)
        .ok_or(TreeAciError::InternalInvariant {
            message: "product error check first branch child bond is missing",
        })?;
    let child0_b = *core_b
        .layout
        .bond_dims
        .get(child0)
        .ok_or(TreeAciError::InternalInvariant {
            message: "product error check second branch child bond is missing",
        })?;
    let child1_a = *core_a
        .layout
        .bond_dims
        .get(child1)
        .ok_or(TreeAciError::InternalInvariant {
            message: "product error check first branch child bond is missing",
        })?;
    let child1_b = *core_b
        .layout
        .bond_dims
        .get(child1)
        .ok_or(TreeAciError::InternalInvariant {
            message: "product error check second branch child bond is missing",
        })?;
    let expected_message0 = child0_a
        .checked_mul(child0_b)
        .ok_or(TreeAciError::SizeOverflow {
            context: "product error check branch child message",
        })?;
    if message0.len() != expected_message0 {
        return Err(TreeAciError::LengthMismatch {
            expected: expected_message0,
            actual: message0.len(),
        });
    }
    let expected_message1 = child1_a
        .checked_mul(child1_b)
        .ok_or(TreeAciError::SizeOverflow {
            context: "product error check branch child message",
        })?;
    if message1.len() != expected_message1 {
        return Err(TreeAciError::LengthMismatch {
            expected: expected_message1,
            actual: message1.len(),
        });
    }

    let output_len = parent_a
        .checked_mul(parent_b)
        .ok_or(TreeAciError::SizeOverflow {
            context: "product error check branch parent message",
        })?;
    let shared_len = child0_b
        .checked_mul(child1_a)
        .ok_or(TreeAciError::SizeOverflow {
            context: "product error check branch temporary",
        })?;
    let left_len = parent_a
        .checked_mul(shared_len)
        .ok_or(TreeAciError::SizeOverflow {
            context: "product error check branch temporary",
        })?;
    let right_len = parent_b
        .checked_mul(shared_len)
        .ok_or(TreeAciError::SizeOverflow {
            context: "product error check branch temporary",
        })?;
    let mut output = vec![T::zero(); output_len];
    let mut left = vec![T::zero(); left_len];
    let mut right = vec![T::zero(); right_len];
    let child0_axis_a = core_a.layout.bond_axes[child0];
    let child0_axis_b = core_b.layout.bond_axes[child0];
    let child1_axis_a = core_a.layout.bond_axes[child1];
    let child1_axis_b = core_b.layout.bond_axes[child1];
    let parent_axis_a = core_a.layout.bond_axes[parent];
    let parent_axis_b = core_b.layout.bond_axes[parent];

    for (site, weight) in weights.iter().copied().enumerate() {
        let physical_a = node.physical_offset(0, site);
        let physical_b = node.physical_offset(1, site);
        for parent_a_state in 0..parent_a {
            for child1_a_state in 0..child1_a {
                for child0_b_state in 0..child0_b {
                    let mut sum = T::zero();
                    for child0_a_state in 0..child0_a {
                        let offset = physical_a
                            + child0_a_state * core_a.layout.strides[child0_axis_a]
                            + child1_a_state * core_a.layout.strides[child1_axis_a]
                            + parent_a_state * core_a.layout.strides[parent_axis_a];
                        sum = sum
                            + core_a.values[offset]
                                * message0[child0_a_state + child0_a * child0_b_state];
                    }
                    let index =
                        child0_b_state + child0_b * (child1_a_state + child1_a * parent_a_state);
                    left[index] = sum;
                }
            }
        }
        for parent_b_state in 0..parent_b {
            for child1_a_state in 0..child1_a {
                for child0_b_state in 0..child0_b {
                    let mut sum = T::zero();
                    for child1_b_state in 0..child1_b {
                        let offset = physical_b
                            + child0_b_state * core_b.layout.strides[child0_axis_b]
                            + child1_b_state * core_b.layout.strides[child1_axis_b]
                            + parent_b_state * core_b.layout.strides[parent_axis_b];
                        sum = sum
                            + core_b.values[offset]
                                * message1[child1_a_state + child1_a * child1_b_state];
                    }
                    let index =
                        child0_b_state + child0_b * (child1_a_state + child1_a * parent_b_state);
                    right[index] = sum;
                }
            }
        }
        for parent_b_state in 0..parent_b {
            for parent_a_state in 0..parent_a {
                let mut sum = T::zero();
                let left_base = parent_a_state * shared_len;
                let right_base = parent_b_state * shared_len;
                for shared_state in 0..shared_len {
                    sum = sum + left[left_base + shared_state] * right[right_base + shared_state];
                }
                let output_index = parent_a_state + parent_a * parent_b_state;
                output[output_index] = output[output_index] + weight * sum;
            }
        }
    }
    crate::scalar::ensure_finite_values(&output, "product error check message")?;
    Ok(output)
}

fn contract_two_core_chain_node<T, V>(
    node: &ProbeNode<T, V>,
    parent: &V,
    child: &V,
    child_message: &[T],
    weights: &[T],
) -> Result<Vec<T>>
where
    T: TreeAciScalar,
    V: TreeAciNode,
{
    let core_a = &node.cores[0];
    let core_b = &node.cores[1];
    let child_a = *core_a
        .layout
        .bond_dims
        .get(child)
        .ok_or(TreeAciError::InternalInvariant {
            message: "product error check first child bond is missing",
        })?;
    let child_b = *core_b
        .layout
        .bond_dims
        .get(child)
        .ok_or(TreeAciError::InternalInvariant {
            message: "product error check second child bond is missing",
        })?;
    let parent_a = *core_a
        .layout
        .bond_dims
        .get(parent)
        .ok_or(TreeAciError::InternalInvariant {
            message: "product error check first parent bond is missing",
        })?;
    let parent_b = *core_b
        .layout
        .bond_dims
        .get(parent)
        .ok_or(TreeAciError::InternalInvariant {
            message: "product error check second parent bond is missing",
        })?;
    let expected_child_message =
        child_a
            .checked_mul(child_b)
            .ok_or(TreeAciError::SizeOverflow {
                context: "product error check child message",
            })?;
    if child_message.len() != expected_child_message {
        return Err(TreeAciError::LengthMismatch {
            expected: expected_child_message,
            actual: child_message.len(),
        });
    }
    let mut output = vec![
        T::zero();
        parent_a
            .checked_mul(parent_b)
            .ok_or(TreeAciError::SizeOverflow {
                context: "product error check parent message",
            },)?
    ];
    let mut intermediate = vec![
        T::zero();
        parent_a
            .checked_mul(child_b)
            .ok_or(TreeAciError::SizeOverflow {
                context: "product error check chain intermediate",
            },)?
    ];
    let child_axis_a = core_a.layout.bond_axes[child];
    let child_axis_b = core_b.layout.bond_axes[child];
    let parent_axis_a = core_a.layout.bond_axes[parent];
    let parent_axis_b = core_b.layout.bond_axes[parent];

    for (site, weight) in weights.iter().copied().enumerate() {
        let physical_a = node.physical_offset(0, site);
        let physical_b = node.physical_offset(1, site);
        for child_b_state in 0..child_b {
            for parent_a_state in 0..parent_a {
                let mut sum = T::zero();
                for child_a_state in 0..child_a {
                    let offset = physical_a
                        + child_a_state * core_a.layout.strides[child_axis_a]
                        + parent_a_state * core_a.layout.strides[parent_axis_a];
                    sum = sum
                        + core_a.values[offset]
                            * child_message[child_a_state + child_a * child_b_state];
                }
                intermediate[parent_a_state + parent_a * child_b_state] = sum;
            }
        }
        for parent_b_state in 0..parent_b {
            for parent_a_state in 0..parent_a {
                let mut sum = T::zero();
                for child_b_state in 0..child_b {
                    let offset = physical_b
                        + child_b_state * core_b.layout.strides[child_axis_b]
                        + parent_b_state * core_b.layout.strides[parent_axis_b];
                    sum = sum
                        + intermediate[parent_a_state + parent_a * child_b_state]
                            * core_b.values[offset];
                }
                let output_index = parent_a_state + parent_a * parent_b_state;
                output[output_index] = output[output_index] + weight * sum;
            }
        }
    }
    crate::scalar::ensure_finite_values(&output, "product error check message")?;
    Ok(output)
}

#[cfg(test)]
fn decode_bond_state<T, V>(
    node: &ProbeNode<T, V>,
    neighbor: &V,
    mut state: usize,
    coordinates: &mut [usize],
) -> Result<()>
where
    V: TreeAciNode,
{
    if coordinates.len() != node.cores.len() {
        return Err(TreeAciError::InternalInvariant {
            message: "product error check bond coordinate rank is inconsistent",
        });
    }
    for (input, core) in node.cores.iter().enumerate() {
        let dim = core.layout.bond_dims.get(neighbor).copied().ok_or(
            TreeAciError::InternalInvariant {
                message: "product error check bond dimension is missing",
            },
        )?;
        if dim == 0 {
            return Err(TreeAciError::InternalInvariant {
                message: "product error check encountered a zero bond dimension",
            });
        }
        coordinates[input] = state % dim;
        state /= dim;
    }
    if state != 0 {
        return Err(TreeAciError::InternalInvariant {
            message: "product error check bond state exceeds its dimension",
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests;
