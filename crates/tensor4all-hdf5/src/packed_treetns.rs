//! Packed HDF5 layout: any number of [`TreeTN`]s in one group of 16 datasets.
//!
//! The `TreeTN` v1 schema (see [`crate::treetn`]) makes several HDF5 objects
//! per tensor index, and creating and opening objects dominates the time of
//! saving and loading many trees. Here the number of objects does not depend
//! on the number of trees, nodes, or indices.
//!
//! # HDF5 schema
//!
//! Every dataset is one-dimensional, contiguous, and holds plain integers or
//! `f64`. A "row" is a zero-based position in the table named in brackets. An
//! `*_offsets` dataset has one more entry than its table has rows: row `k` owns
//! the half-open range from entry `k` to entry `k + 1` of the target.
//!
//! ```text
//! <group>/
//!   @type = "PackedTreeTNs"
//!   @version = 1
//!
//!   string table: every distinct text once
//!     string_bytes:             u8    UTF-8, concatenated
//!     string_offsets:           u64   into string_bytes
//!   tree table: one row per tree
//!     tree_names:               u64   [string table]
//!     tree_node_offsets:        u64   into the node table
//!     tree_canonical_forms:     i32   CanonicalForm code, -1 when unset
//!   node table: one row per node, tree after tree
//!     node_names:               u64   [string table]
//!     node_scalar_types:        u8    0 = f64, 1 = Complex64
//!     node_in_canonical_region: u8    0 or 1
//!     node_leg_offsets:         u64   into leg_indices
//!     node_data_offsets:        u64   into data
//!   leg_indices:                u64   [index table], in tensor axis order
//!   index table: every distinct (id, dimension, prime level, tags) once
//!     index_ids:                u64
//!     index_dims:               u64
//!     index_prime_levels:       i64
//!     index_tags:               u64   [string table], comma-separated tags
//!   data:                       f64   column-major node values, node after
//!                                     node; a Complex64 is stored as (re, im)
//! ```
//!
//! As in v1, edges are not stored: [`TreeTN::from_tensors`] recovers them from
//! the indices that two nodes share.

use crate::backend::{Dataset, Group, H5Type};
use crate::{index, schema, treetn};
use anyhow::{anyhow, bail, Context, Result};
use num_complex::Complex64;
use std::collections::{HashMap, HashSet};
use std::fmt::{Debug, Display};
use std::hash::Hash;
use std::ops::Range;
use std::str::FromStr;
use tensor4all_core::index::{DynId, DynIndex, TagSet};
use tensor4all_core::IdxTensor;
use tensor4all_treetn::{CanonicalForm, TreeTN};

const TYPE_NAME: &str = "PackedTreeTNs";
const VERSION: i64 = 1;
const NO_CANONICAL_FORM: i32 = -1;
const F64: u8 = 0;
const COMPLEX64: u8 = 1;

/// All datasets of a packed batch except `data`, as stored.
#[derive(Debug)]
pub(crate) struct PackedTables {
    string_bytes: Vec<u8>,
    string_offsets: Vec<u64>,
    tree_names: Vec<u64>,
    tree_node_offsets: Vec<u64>,
    tree_canonical_forms: Vec<i32>,
    node_names: Vec<u64>,
    node_scalar_types: Vec<u8>,
    node_in_canonical_region: Vec<u8>,
    node_leg_offsets: Vec<u64>,
    node_data_offsets: Vec<u64>,
    leg_indices: Vec<u64>,
    index_ids: Vec<u64>,
    index_dims: Vec<u64>,
    index_prime_levels: Vec<i64>,
    index_tags: Vec<u64>,
}

/// Row of `text` in the string table, appending it when it is new.
fn string_row(tables: &mut PackedTables, rows: &mut HashMap<String, u64>, text: String) -> u64 {
    let next_row = rows.len() as u64;
    *rows.entry(text).or_insert_with_key(|text| {
        tables.string_bytes.extend_from_slice(text.as_bytes());
        tables.string_offsets.push(tables.string_bytes.len() as u64);
        next_row
    })
}

impl PackedTables {
    /// Lay out `entries` without reading any tensor value.
    ///
    /// Fails on duplicate tree names, on scalar types other than `f64` and
    /// `Complex64`, and on tag sets that the stored text cannot represent.
    pub(crate) fn from_trees<V>(entries: &[(&str, &TreeTN<IdxTensor, V>)]) -> Result<Self>
    where
        V: ToString + Clone + Hash + Eq + Send + Sync + Debug,
    {
        let mut tables = Self {
            string_bytes: Vec::new(),
            string_offsets: vec![0],
            tree_names: Vec::with_capacity(entries.len()),
            tree_node_offsets: vec![0],
            tree_canonical_forms: Vec::with_capacity(entries.len()),
            node_names: Vec::new(),
            node_scalar_types: Vec::new(),
            node_in_canonical_region: Vec::new(),
            node_leg_offsets: vec![0],
            node_data_offsets: vec![0],
            leg_indices: Vec::new(),
            index_ids: Vec::new(),
            index_dims: Vec::new(),
            index_prime_levels: Vec::new(),
            index_tags: Vec::new(),
        };
        let mut string_rows: HashMap<String, u64> = HashMap::new();
        // `DynIndex` equality ignores the dimension, so the key adds it.
        let mut index_rows: HashMap<(&DynIndex, usize), u64> = HashMap::new();
        let mut names_so_far = HashSet::new();
        let mut data_len = 0_usize;

        for &(tree_name, tn) in entries {
            if !names_so_far.insert(tree_name) {
                bail!("duplicate tree name {tree_name:?} in one packed TreeTN batch; provide distinct names");
            }
            let name_row = string_row(&mut tables, &mut string_rows, tree_name.to_string());
            tables.tree_names.push(name_row);
            tables.tree_canonical_forms.push(
                tn.canonical_form()
                    .map_or(NO_CANONICAL_FORM, CanonicalForm::to_i32),
            );

            for (node_name, tensor) in treetn::named_tensors(tn)? {
                let name_row = string_row(&mut tables, &mut string_rows, node_name.to_string());
                tables.node_names.push(name_row);
                let in_region = tn.canonical_region().contains(&node_name);
                tables.node_in_canonical_region.push(u8::from(in_region));

                let (scalar_type, numbers_per_element) = if tensor.is_f64() {
                    (F64, 1)
                } else if tensor.is_c64() {
                    (COMPLEX64, 2)
                } else {
                    bail!(
                        "Unsupported storage type for HDF5 serialization: node {node_name:?} of tree {tree_name:?} is neither f64 nor Complex64"
                    );
                };
                tables.node_scalar_types.push(scalar_type);

                let mut number_count = numbers_per_element;
                for index in tensor.indices() {
                    number_count = checked_number_count(number_count, index.dim)?;
                    let row = match index_rows.get(&(index, index.dim)) {
                        Some(&row) => row,
                        None => {
                            let row = tables.index_ids.len() as u64;
                            let tags = index::tagset_to_string(index.tags());
                            if tags.is_empty() && !index.tags().is_empty() {
                                bail!("index {index:?} has an empty tag as its only tag, which HDF5 serialization cannot tell from no tags");
                            }
                            let tags_row = string_row(&mut tables, &mut string_rows, tags);
                            tables.index_ids.push(index.id.value());
                            tables.index_dims.push(index.dim as u64);
                            tables.index_prime_levels.push(index.plev);
                            tables.index_tags.push(tags_row);
                            index_rows.insert((index, index.dim), row);
                            row
                        }
                    };
                    tables.leg_indices.push(row);
                }
                tables
                    .node_leg_offsets
                    .push(tables.leg_indices.len() as u64);
                data_len = data_len
                    .checked_add(number_count)
                    .context("packed TreeTN payload length overflows usize")?;
                tables.node_data_offsets.push(data_len as u64);
            }
            tables
                .tree_node_offsets
                .push(tables.node_names.len() as u64);
        }
        Ok(tables)
    }

    fn write(&self, group: &Group) -> Result<()> {
        write_dataset(group, "string_bytes", &self.string_bytes)?;
        write_dataset(group, "string_offsets", &self.string_offsets)?;
        write_dataset(group, "tree_names", &self.tree_names)?;
        write_dataset(group, "tree_node_offsets", &self.tree_node_offsets)?;
        write_dataset(group, "tree_canonical_forms", &self.tree_canonical_forms)?;
        write_dataset(group, "node_names", &self.node_names)?;
        write_dataset(group, "node_scalar_types", &self.node_scalar_types)?;
        write_dataset(
            group,
            "node_in_canonical_region",
            &self.node_in_canonical_region,
        )?;
        write_dataset(group, "node_leg_offsets", &self.node_leg_offsets)?;
        write_dataset(group, "node_data_offsets", &self.node_data_offsets)?;
        write_dataset(group, "leg_indices", &self.leg_indices)?;
        write_dataset(group, "index_ids", &self.index_ids)?;
        write_dataset(group, "index_dims", &self.index_dims)?;
        write_dataset(group, "index_prime_levels", &self.index_prime_levels)?;
        write_dataset(group, "index_tags", &self.index_tags)
    }

    /// Read every table and check that the columns of each have equal lengths.
    fn read(group: &Group, file_size: u64) -> Result<Self> {
        let tables = Self {
            string_bytes: read_dataset(group, "string_bytes", file_size)?,
            string_offsets: read_dataset(group, "string_offsets", file_size)?,
            tree_names: read_dataset(group, "tree_names", file_size)?,
            tree_node_offsets: read_dataset(group, "tree_node_offsets", file_size)?,
            tree_canonical_forms: read_dataset(group, "tree_canonical_forms", file_size)?,
            node_names: read_dataset(group, "node_names", file_size)?,
            node_scalar_types: read_dataset(group, "node_scalar_types", file_size)?,
            node_in_canonical_region: read_dataset(group, "node_in_canonical_region", file_size)?,
            node_leg_offsets: read_dataset(group, "node_leg_offsets", file_size)?,
            node_data_offsets: read_dataset(group, "node_data_offsets", file_size)?,
            leg_indices: read_dataset(group, "leg_indices", file_size)?,
            index_ids: read_dataset(group, "index_ids", file_size)?,
            index_dims: read_dataset(group, "index_dims", file_size)?,
            index_prime_levels: read_dataset(group, "index_prime_levels", file_size)?,
            index_tags: read_dataset(group, "index_tags", file_size)?,
        };

        let trees = tables.tree_names.len();
        let nodes = tables.node_names.len();
        let indices = tables.index_ids.len();
        for (name, len, expected) in [
            (
                "tree_node_offsets",
                tables.tree_node_offsets.len(),
                trees + 1,
            ),
            (
                "tree_canonical_forms",
                tables.tree_canonical_forms.len(),
                trees,
            ),
            ("node_scalar_types", tables.node_scalar_types.len(), nodes),
            (
                "node_in_canonical_region",
                tables.node_in_canonical_region.len(),
                nodes,
            ),
            ("node_leg_offsets", tables.node_leg_offsets.len(), nodes + 1),
            (
                "node_data_offsets",
                tables.node_data_offsets.len(),
                nodes + 1,
            ),
            ("index_dims", tables.index_dims.len(), indices),
            (
                "index_prime_levels",
                tables.index_prime_levels.len(),
                indices,
            ),
            ("index_tags", tables.index_tags.len(), indices),
        ] {
            if len != expected {
                bail!("packed TreeTN dataset {name:?} has {len} entries, expected {expected}");
            }
        }
        Ok(tables)
    }

    fn strings(&self) -> Result<Vec<&str>> {
        split_by_offsets("string_offsets", &self.string_offsets, &self.string_bytes)?
            .into_iter()
            .map(|bytes| {
                std::str::from_utf8(bytes).map_err(|e| {
                    anyhow!("packed TreeTN dataset \"string_bytes\" is not valid UTF-8: {e}")
                })
            })
            .collect()
    }

    fn indices(&self, strings: &[&str]) -> Result<Vec<DynIndex>> {
        self.index_ids
            .iter()
            .zip(&self.index_dims)
            .zip(&self.index_prime_levels)
            .zip(&self.index_tags)
            .map(|(((&id, &dim), &prime_level), &tags_row)| {
                let dim = usize::try_from(dim)
                    .with_context(|| format!("index dimension {dim} overflows usize"))?;
                let tags = *table_row("index_tags", strings, tags_row)?;
                let tags = if tags.is_empty() {
                    TagSet::new()
                } else {
                    // Not `TagSet::from_str`, which drops the spaces in a tag.
                    TagSet::from_tags(&tags.split(',').collect::<Vec<_>>())
                        .with_context(|| format!("invalid index tags {tags:?}"))?
                };
                Ok(DynIndex::new_with_tags(DynId(id), dim, tags).set_plev(prime_level))
            })
            .collect()
    }

    /// The node table, with every shape checked against its stored values.
    fn nodes<'a>(
        &'a self,
        strings: &[&'a str],
        indices: &'a [DynIndex],
        data_len: usize,
    ) -> Result<Vec<PackedNode<'a>>> {
        let legs = split_by_offsets(
            "node_leg_offsets",
            &self.node_leg_offsets,
            &self.leg_indices,
        )?;
        let data_ranges = offset_ranges("node_data_offsets", &self.node_data_offsets, data_len)?;
        self.node_names
            .iter()
            .zip(&self.node_scalar_types)
            .zip(&self.node_in_canonical_region)
            .zip(legs)
            .zip(data_ranges)
            .map(
                |((((&name_row, &scalar_type), &in_region), legs), data_range)| {
                    let name = *table_row("node_names", strings, name_row)?;
                    let (is_complex, numbers_per_element) = match scalar_type {
                        F64 => (false, 1),
                        COMPLEX64 => (true, 2),
                        code => bail!(
                            "packed TreeTN dataset \"node_scalar_types\" has the undefined code {code}"
                        ),
                    };
                    let in_canonical_region = match in_region {
                        0 => false,
                        1 => true,
                        code => bail!(
                            "packed TreeTN dataset \"node_in_canonical_region\" has the undefined code {code}"
                        ),
                    };
                    let indices = legs
                        .iter()
                        .map(|&row| table_row("leg_indices", indices, row))
                        .collect::<Result<Vec<_>>>()?;
                    let number_count = indices
                        .iter()
                        .try_fold(numbers_per_element, |count, index| {
                            checked_number_count(count, index.dim)
                        })?;
                    if data_range.len() != number_count {
                        bail!(
                            "packed TreeTN node {name:?} stores {} values, but its shape needs {number_count}",
                            data_range.len()
                        );
                    }
                    Ok(PackedNode {
                        name,
                        indices,
                        is_complex,
                        in_canonical_region,
                        data_range,
                    })
                },
            )
            .collect()
    }
}

/// One checked row of the node table.
struct PackedNode<'a> {
    name: &'a str,
    indices: Vec<&'a DynIndex>,
    is_complex: bool,
    in_canonical_region: bool,
    data_range: Range<usize>,
}

fn checked_number_count(count: usize, dim: usize) -> Result<usize> {
    count
        .checked_mul(dim)
        .context("TreeTN node element count overflows usize")
}

/// The ranges that `offsets` cuts a target of length `target_len` into.
fn offset_ranges(name: &str, offsets: &[u64], target_len: usize) -> Result<Vec<Range<usize>>> {
    if offsets.first() != Some(&0) || offsets.last() != Some(&(target_len as u64)) {
        bail!(
            "packed TreeTN dataset {name:?} must hold offsets from 0 to {target_len}, got first {:?} and last {:?}",
            offsets.first(),
            offsets.last()
        );
    }
    offsets
        .windows(2)
        .map(|pair| match *pair {
            [start, end] if start <= end => Ok(usize::try_from(start)?..usize::try_from(end)?),
            _ => bail!("packed TreeTN dataset {name:?} has decreasing offsets {pair:?}"),
        })
        .collect()
}

/// Cut `target` into the slices described by `offsets`.
fn split_by_offsets<'a, T>(name: &str, offsets: &[u64], target: &'a [T]) -> Result<Vec<&'a [T]>> {
    offset_ranges(name, offsets, target.len())?
        .into_iter()
        .map(|range| {
            target.get(range.clone()).ok_or_else(|| {
                anyhow!("packed TreeTN dataset {name:?} has offsets {range:?} out of range")
            })
        })
        .collect()
}

/// Entry `row` of `table`, where `row` was read from the dataset `name`.
fn table_row<'a, T>(name: &str, table: &'a [T], row: u64) -> Result<&'a T> {
    usize::try_from(row)
        .ok()
        .and_then(|row| table.get(row))
        .ok_or_else(|| {
            anyhow!(
                "packed TreeTN dataset {name:?} refers to row {row} of a table with {} rows",
                table.len()
            )
        })
}

fn write_dataset<T: H5Type>(group: &Group, name: &str, values: &[T]) -> Result<()> {
    let dataset = group
        .new_dataset::<T>()
        .shape([values.len()])
        .create(name)?;
    if !values.is_empty() {
        dataset
            .as_writer()
            .write(values)
            .with_context(|| format!("Failed to write packed TreeTN dataset {name:?}"))?;
    }
    Ok(())
}

/// Open a one-dimensional dataset of `T` and return it with its length.
///
/// The length is safe to allocate: a header can declare any length, so it is
/// accepted only when the file, `file_size` bytes long, stores that many bytes
/// for the dataset. This also refuses compressed copies of a batch, whose
/// stored size says nothing about the declared length.
fn open_dataset<T: H5Type>(group: &Group, name: &str, file_size: u64) -> Result<(Dataset, usize)> {
    let dataset = group.dataset(name).with_context(|| {
        format!("packed TreeTN dataset {name:?} is missing or cannot be opened as a dataset")
    })?;
    let shape = dataset.shape();
    let [len] = shape[..] else {
        bail!("packed TreeTN dataset {name:?} must be one-dimensional, got shape {shape:?}");
    };
    let element_type = dataset
        .dtype()?
        .to_descriptor()
        .with_context(|| format!("packed TreeTN dataset {name:?} has an unknown element type"))?;
    if element_type != T::type_descriptor() {
        bail!(
            "packed TreeTN dataset {name:?} has element type {element_type}, expected {}",
            T::type_descriptor()
        );
    }
    let declared_bytes = (len as u64).checked_mul(std::mem::size_of::<T>() as u64);
    let stored_bytes = dataset.storage_size();
    if declared_bytes != Some(stored_bytes) || stored_bytes > file_size {
        bail!(
            "packed TreeTN dataset {name:?} declares {len} elements, but the file ({file_size} bytes) stores {stored_bytes} bytes for it; the file is incomplete, corrupt, or was rewritten with compression"
        );
    }
    Ok((dataset, len))
}

fn read_dataset<T: H5Type>(group: &Group, name: &str, file_size: u64) -> Result<Vec<T>> {
    let (dataset, len) = open_dataset::<T>(group, name, file_size)?;
    if len == 0 {
        return Ok(Vec::new());
    }
    dataset
        .as_reader()
        .read_raw()
        .with_context(|| format!("Failed to read packed TreeTN dataset {name:?}"))
}

/// Append the column-major values of an `f64` or `Complex64` tensor.
fn append_values(tensor: &IdxTensor, values: &mut Vec<f64>) -> Result<()> {
    if tensor.is_f64() {
        tensor
            .with_dense_slice::<f64, _>(|dense| values.extend_from_slice(dense))
            .context("Failed to extract f64 data")
    } else {
        tensor
            .with_dense_slice::<Complex64, _>(|dense| {
                values.extend(dense.iter().flat_map(|value| [value.re, value.im]));
            })
            .context("Failed to extract c64 data")
    }
}

/// Write `entries`, whose layout is `tables`, into the empty `group`.
///
/// The payload is copied and written tree by tree. The `@type` and `@version`
/// attributes come last, so a batch whose writing failed is not readable.
pub(crate) fn write_packed_treetns<V>(
    group: &Group,
    tables: &PackedTables,
    entries: &[(&str, &TreeTN<IdxTensor, V>)],
) -> Result<()>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    tables.write(group)?;

    let data_len = usize::try_from(tables.node_data_offsets.last().copied().unwrap_or(0))?;
    let data = group
        .new_dataset::<f64>()
        .shape([data_len])
        .create("data")?;
    let mut tree_values: Vec<f64> = Vec::new();
    let mut start = 0;
    for &(tree_name, tn) in entries {
        tree_values.clear();
        for (_, tensor) in treetn::named_tensors(tn)? {
            append_values(tensor, &mut tree_values)?;
        }
        let end = start + tree_values.len();
        if !tree_values.is_empty() {
            data.as_writer()
                .write_slice(&tree_values, start..end)
                .with_context(|| format!("Failed to write the values of tree {tree_name:?}"))?;
        }
        start = end;
    }

    schema::write_type_version(group, TYPE_NAME, VERSION)
}

/// Read the trees named in `tree_names`, or every tree when it is `None`.
///
/// Reads and checks all tables, then the values of the requested trees only.
/// `file_size` is the size of the file in bytes.
pub(crate) fn read_packed_treetns<V>(
    group: &Group,
    file_size: u64,
    tree_names: Option<&[&str]>,
) -> Result<Vec<(String, TreeTN<IdxTensor, V>)>>
where
    V: FromStr + Ord + Clone + Hash + Eq + Send + Sync + Debug,
    V::Err: Display,
{
    let version = schema::require_type_version(group, TYPE_NAME, VERSION)?;
    if version != VERSION {
        bail!("Unsupported {TYPE_NAME} version {version} (supported: {VERSION})");
    }

    let tables = PackedTables::read(group, file_size)?;
    let (data, data_len) = open_dataset::<f64>(group, "data", file_size)?;
    let strings = tables.strings()?;
    let indices = tables.indices(&strings)?;
    let nodes = tables.nodes(&strings, &indices, data_len)?;
    let nodes_of_tree = split_by_offsets("tree_node_offsets", &tables.tree_node_offsets, &nodes)?;

    let mut stored_names = Vec::with_capacity(tables.tree_names.len());
    let mut trees = HashMap::with_capacity(tables.tree_names.len());
    for ((&name_row, nodes), &form) in tables
        .tree_names
        .iter()
        .zip(nodes_of_tree)
        .zip(&tables.tree_canonical_forms)
    {
        let name = *table_row("tree_names", &strings, name_row)?;
        let form = match form {
            NO_CANONICAL_FORM => None,
            code => Some(CanonicalForm::from_i32(code).ok_or_else(|| {
                anyhow!(
                    "packed TreeTN dataset \"tree_canonical_forms\" has the undefined code {code}"
                )
            })?),
        };
        stored_names.push(name);
        if trees.insert(name, (nodes, form)).is_some() {
            bail!("packed TreeTN dataset \"tree_names\" holds the name {name:?} twice");
        }
    }

    tree_names
        .unwrap_or(&stored_names)
        .iter()
        .map(|&name| {
            let &(nodes, form) = trees
                .get(name)
                .ok_or_else(|| anyhow!("the packed TreeTN batch has no tree named {name:?}"))?;
            // `Hdf5Error` displays the outermost message only, so it holds the cause.
            let mut tn = read_tree::<V>(&data, nodes).map_err(|error| {
                let message = format!("Failed to rebuild packed tree {name:?}: {error:#}");
                error.context(message)
            })?;
            tn.set_canonical_form(form);
            Ok((name.to_string(), tn))
        })
        .collect()
}

/// Read the values of one tree with a single request and rebuild the tree.
fn read_tree<V>(data: &Dataset, nodes: &[PackedNode<'_>]) -> Result<TreeTN<IdxTensor, V>>
where
    V: FromStr + Ord + Clone + Hash + Eq + Send + Sync + Debug,
    V::Err: Display,
{
    let tree_range = match (nodes.first(), nodes.last()) {
        (Some(first), Some(last)) => first.data_range.start..last.data_range.end,
        _ => 0..0,
    };
    let tree_values = if tree_range.is_empty() {
        Vec::new()
    } else {
        data.as_reader()
            .read_slice_1d::<f64, _>(tree_range)?
            .to_vec()
    };

    let mut names = Vec::with_capacity(nodes.len());
    let mut tensors = Vec::with_capacity(nodes.len());
    let mut canonical_region = Vec::new();
    let mut remaining = tree_values.as_slice();
    for node in nodes {
        let (values, rest) = remaining
            .split_at_checked(node.data_range.len())
            .context("the file returned fewer values than requested")?;
        remaining = rest;
        let indices: Vec<DynIndex> = node.indices.iter().copied().cloned().collect();
        tensors.push(if node.is_complex {
            let values = values
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[re, im]| Complex64::new(re, im))
                .collect();
            IdxTensor::from_dense::<Complex64>(indices, values)?
        } else {
            IdxTensor::from_dense(indices, values.to_vec())?
        });
        let name: V = treetn::parse_node_name(node.name)?;
        if node.in_canonical_region {
            canonical_region.push(name.clone());
        }
        names.push(name);
    }

    let mut tn = TreeTN::from_tensors(tensors, names)?;
    tn.set_canonical_region(canonical_region)?;
    Ok(tn)
}
