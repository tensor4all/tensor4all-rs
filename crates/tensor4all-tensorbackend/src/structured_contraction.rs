//! Contraction of compact (diagonal, copy-tensor and other structured)
//! payloads without building the logical dense tensors (tensor4all-rs#1380).
//!
//! A structured operand stores a compact payload plus `axis_classes`: logical
//! axes with the same class read the same payload axis, so a diagonal matrix
//! has classes `[0, 0]` and a one-dimensional payload. [`StructuredContractionPlan`]
//! merges the payload axes that the contraction labels tie together (a
//! union-find over payload axes), and [`contract_structured`] then runs one
//! einsum over the compact payloads on the caller's engine.
//!
//! This is the single structured-contraction implementation of the workspace.
//! It moved here unchanged from `tensor4all-core`'s
//! `defaults/structured_contraction.rs`; the payload einsum keeps the
//! concrete-plan kernel and summation order that route used.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use tenferro::{ExecutionEngine, Tensor as NativeTensor, TensorRead};
use tenferro_einsum::Subscripts;

use crate::einsum_ids::checked_native_einsum_labels;
use crate::storage::Storage;
use crate::tenferro_bridge::{
    einsum_native_reads_on, storage_payload_native_read_input, NativeTensorReadInput,
};

/// Failure planning or running a structured contraction.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{StructuredContractionError, StructuredLayout};
///
/// // Axis classes must be canonical first-appearance labels.
/// let error = StructuredLayout::new(vec![3, 3], vec![1, 0]).unwrap_err();
/// assert!(matches!(error, StructuredContractionError::Invalid { .. }));
/// assert!(error.to_string().contains("canonical"));
/// ```
#[derive(Debug, Clone, thiserror::Error)]
#[non_exhaustive]
pub enum StructuredContractionError {
    /// The layouts, labels or payloads do not describe one consistent
    /// contraction: a rank or dimension mismatch, non-canonical axis classes,
    /// an output label absent from the inputs, or a payload whose rank differs
    /// from its layout.
    #[error("invalid structured contraction: {message}")]
    Invalid {
        /// What is inconsistent.
        message: String,
    },
    /// Reading a compact payload, a dtype promotion or the payload einsum
    /// failed in the backend.
    #[error("structured contraction failed while {stage}: {source}")]
    Backend {
        /// The step that failed.
        stage: &'static str,
        /// The backend diagnostic.
        #[source]
        source: Arc<dyn std::error::Error + Send + Sync + 'static>,
    },
}

impl StructuredContractionError {
    fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid {
            message: message.into(),
        }
    }

    fn backend(stage: &'static str) -> impl FnOnce(anyhow::Error) -> Self {
        move |error| Self::Backend {
            stage,
            source: Arc::from(Box::<dyn std::error::Error + Send + Sync + 'static>::from(
                error,
            )),
        }
    }
}

type Result<T> = std::result::Result<T, StructuredContractionError>;

macro_rules! ensure_valid {
    ($condition:expr, $($message:tt)+) => {
        if !$condition {
            return Err(StructuredContractionError::invalid(format!($($message)+)));
        }
    };
}

/// The logical layout of one compact operand: its logical dimensions and the
/// payload axis each logical axis reads.
///
/// `axis_classes[k]` is the payload axis of logical axis `k`. Classes are
/// canonical first-appearance labels (`[0, 0]` for a diagonal matrix,
/// `[0, 1, 0]` for a tensor whose first and last axes are tied), and axes of one
/// class have equal dimensions.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::StructuredLayout;
///
/// let diagonal = StructuredLayout::new(vec![4, 4], vec![0, 0])?;
/// assert_eq!(diagonal.logical_dims(), &[4, 4]);
/// assert_eq!(diagonal.axis_classes(), &[0, 0]);
///
/// // Axes of one class must have equal dimensions.
/// assert!(StructuredLayout::new(vec![4, 3], vec![0, 0]).is_err());
/// # Ok::<(), tensor4all_tensorbackend::StructuredContractionError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructuredLayout {
    logical_dims: Vec<usize>,
    axis_classes: Vec<usize>,
}

impl StructuredLayout {
    /// Validate and build a layout.
    ///
    /// # Errors
    ///
    /// Returns [`StructuredContractionError::Invalid`] when the two vectors
    /// have different lengths, when `axis_classes` is not canonical
    /// first-appearance labels, or when two axes of one class have different
    /// dimensions.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::StructuredLayout;
    ///
    /// let dense = StructuredLayout::new(vec![2, 3], vec![0, 1])?;
    /// assert_eq!(dense.axis_classes(), &[0, 1]);
    /// assert!(StructuredLayout::new(vec![2, 3], vec![0]).is_err());
    /// # Ok::<(), tensor4all_tensorbackend::StructuredContractionError>(())
    /// ```
    pub fn new(logical_dims: Vec<usize>, axis_classes: Vec<usize>) -> Result<Self> {
        ensure_valid!(
            logical_dims.len() == axis_classes.len(),
            "logical_dims rank {} does not match axis_classes rank {}",
            logical_dims.len(),
            axis_classes.len()
        );
        validate_axis_classes(&axis_classes)?;

        let mut dims_by_class = HashMap::new();
        for (&dim, &class_id) in logical_dims.iter().zip(axis_classes.iter()) {
            if let Some(&expected) = dims_by_class.get(&class_id) {
                ensure_valid!(
                    expected == dim,
                    "axis class {class_id} has inconsistent dimensions {expected} and {dim}"
                );
            } else {
                dims_by_class.insert(class_id, dim);
            }
        }

        Ok(Self {
            logical_dims,
            axis_classes,
        })
    }

    /// The logical dimensions, one per logical axis.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::StructuredLayout;
    ///
    /// let layout = StructuredLayout::new(vec![5, 5, 2], vec![0, 0, 1])?;
    /// assert_eq!(layout.logical_dims(), &[5, 5, 2]);
    /// # Ok::<(), tensor4all_tensorbackend::StructuredContractionError>(())
    /// ```
    #[must_use]
    pub fn logical_dims(&self) -> &[usize] {
        &self.logical_dims
    }

    /// The payload axis each logical axis reads.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::StructuredLayout;
    ///
    /// let layout = StructuredLayout::new(vec![5, 5, 2], vec![0, 0, 1])?;
    /// assert_eq!(layout.axis_classes(), &[0, 0, 1]);
    /// # Ok::<(), tensor4all_tensorbackend::StructuredContractionError>(())
    /// ```
    #[must_use]
    pub fn axis_classes(&self) -> &[usize] {
        &self.axis_classes
    }

    fn payload_rank(&self) -> Result<usize> {
        match self.axis_classes.iter().copied().max() {
            Some(value) => value
                .checked_add(1)
                .ok_or_else(|| StructuredContractionError::invalid("payload rank overflows usize")),
            None => Ok(0),
        }
    }
}

/// How a structured contraction maps operand payload axes onto merged roots.
///
/// Contraction labels tie logical axes of different operands together. The
/// plan merges the payload axes those labels connect, so each merged root is
/// one einsum label over the compact payloads. It records, per operand, the
/// root of every payload axis, and for the output the roots, their dimensions
/// and the output's axis classes.
///
/// Build one plan per contraction shape and pass it to [`contract_structured`];
/// a caller that runs the payload einsum itself (for example through an eager
/// AD session) reads the roots from the accessors instead.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{StructuredContractionPlan, StructuredLayout};
///
/// // diag(i, k) * diag(k, j): every axis joins one root, the output stays diagonal.
/// let diag = StructuredLayout::new(vec![3, 3], vec![0, 0])?;
/// let plan = StructuredContractionPlan::new(
///     &[diag.clone(), diag],
///     &[vec![0, 1], vec![1, 2]],
///     &[0, 2],
/// )?;
/// assert_eq!(plan.output_axis_classes(), &[0, 0]);
/// assert_eq!(plan.output_payload_dims(), &[3]);
/// assert_eq!(plan.operand_class_roots(0), Some(&[0][..]));
/// # Ok::<(), tensor4all_tensorbackend::StructuredContractionError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructuredContractionPlan {
    operand_class_roots: Vec<Vec<usize>>,
    /// The compact payload shape each operand must have: one extent per class.
    operand_payload_dims: Vec<Vec<usize>>,
    output_axis_classes: Vec<usize>,
    output_payload_roots: Vec<usize>,
    output_payload_dims: Vec<usize>,
}

impl StructuredContractionPlan {
    /// Plan a contraction of `operands` with einsum-style labels.
    ///
    /// `input_labels[n]` labels the logical axes of `operands[n]`; a label
    /// shared by several axes ties them together, and `output_labels` lists the
    /// labels of the result's logical axes in order. Labels absent from
    /// `output_labels` are summed.
    ///
    /// # Errors
    ///
    /// Returns [`StructuredContractionError::Invalid`] when the operand and
    /// label counts differ, when a label list's length differs from its
    /// operand's rank, when one label or one merged root is given two
    /// dimensions, or when an output label is absent from the inputs.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::{StructuredContractionPlan, StructuredLayout};
    ///
    /// // A(i, j) * delta(i, j): a trace, both payload axes of A join one root.
    /// let dense = StructuredLayout::new(vec![4, 4], vec![0, 1])?;
    /// let delta = StructuredLayout::new(vec![4, 4], vec![0, 0])?;
    /// let plan = StructuredContractionPlan::new(&[dense, delta], &[vec![0, 1], vec![0, 1]], &[])?;
    /// assert_eq!(plan.operand_class_roots(0), Some(&[0, 0][..]));
    /// assert!(plan.output_payload_dims().is_empty());
    /// # Ok::<(), tensor4all_tensorbackend::StructuredContractionError>(())
    /// ```
    pub fn new(
        operands: &[StructuredLayout],
        input_labels: &[Vec<usize>],
        output_labels: &[usize],
    ) -> Result<Self> {
        ensure_valid!(
            operands.len() == input_labels.len(),
            "operand count {} does not match input label count {}",
            operands.len(),
            input_labels.len()
        );

        let offsets = node_offsets(operands)?;
        let total_nodes = offsets.last().copied().unwrap_or(0);
        let mut uf = UnionFind::new(total_nodes);
        let mut label_nodes: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut label_dims: HashMap<usize, usize> = HashMap::new();

        for (operand_idx, operand) in operands.iter().enumerate() {
            let labels = &input_labels[operand_idx];
            ensure_valid!(
                labels.len() == operand.logical_dims.len(),
                "input label rank {} does not match operand {operand_idx} rank {}",
                labels.len(),
                operand.logical_dims.len()
            );

            for (axis, (&label, &dim)) in labels.iter().zip(operand.logical_dims.iter()).enumerate()
            {
                if let Some(&expected) = label_dims.get(&label) {
                    ensure_valid!(
                        expected == dim,
                        "label {label} has inconsistent dimensions {expected} and {dim}"
                    );
                } else {
                    label_dims.insert(label, dim);
                }

                let class_id = operand.axis_classes[axis];
                let node = offsets[operand_idx] + class_id;
                label_nodes.entry(label).or_default().push(node);
            }
        }

        for nodes in label_nodes.values() {
            if let Some((&first, rest)) = nodes.split_first() {
                for &node in rest {
                    uf.union(first, node);
                }
            }
        }

        let node_roots = canonical_roots(&mut uf, total_nodes);
        let root_dims = root_dimensions(operands, &offsets, &node_roots)?;

        let mut operand_class_roots = Vec::with_capacity(operands.len());
        let mut operand_payload_dims = Vec::with_capacity(operands.len());
        for (operand_idx, operand) in operands.iter().enumerate() {
            let roots: Vec<usize> = (0..operand.payload_rank()?)
                .map(|class_id| node_roots[offsets[operand_idx] + class_id])
                .collect();
            operand_payload_dims.push(roots.iter().map(|&root| root_dims[root]).collect());
            operand_class_roots.push(roots);
        }

        let mut output_roots = Vec::with_capacity(output_labels.len());
        for &label in output_labels {
            let nodes = label_nodes.get(&label).ok_or_else(|| {
                StructuredContractionError::invalid(format!(
                    "output label {label} is not present in inputs"
                ))
            })?;
            output_roots.push(node_roots[nodes[0]]);
        }

        let output_axis_classes = canonicalize_sequence(&output_roots);
        let output_payload_roots = unique_first_appearance(&output_roots);
        let output_payload_dims = output_payload_roots
            .iter()
            .map(|root| root_dims[*root])
            .collect();

        Ok(Self {
            operand_class_roots,
            operand_payload_dims,
            output_axis_classes,
            output_payload_roots,
            output_payload_dims,
        })
    }

    /// The number of operands the plan was built for.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::{StructuredContractionPlan, StructuredLayout};
    ///
    /// let vector = StructuredLayout::new(vec![3], vec![0])?;
    /// let plan = StructuredContractionPlan::new(&[vector.clone(), vector], &[vec![0], vec![0]], &[])?;
    /// assert_eq!(plan.operand_count(), 2);
    /// # Ok::<(), tensor4all_tensorbackend::StructuredContractionError>(())
    /// ```
    #[must_use]
    pub fn operand_count(&self) -> usize {
        self.operand_class_roots.len()
    }

    /// The merged root of each payload axis of operand `operand`, or `None`
    /// when there is no such operand.
    ///
    /// A root that appears twice means the contraction reads the diagonal of
    /// that payload.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::{StructuredContractionPlan, StructuredLayout};
    ///
    /// let dense = StructuredLayout::new(vec![3, 3], vec![0, 1])?;
    /// let diag = StructuredLayout::new(vec![3, 3], vec![0, 0])?;
    /// let plan = StructuredContractionPlan::new(&[dense, diag], &[vec![0, 1], vec![0, 1]], &[])?;
    /// assert_eq!(plan.operand_class_roots(0), Some(&[0, 0][..]));
    /// assert_eq!(plan.operand_class_roots(2), None);
    /// # Ok::<(), tensor4all_tensorbackend::StructuredContractionError>(())
    /// ```
    #[must_use]
    pub fn operand_class_roots(&self, operand: usize) -> Option<&[usize]> {
        self.operand_class_roots.get(operand).map(Vec::as_slice)
    }

    /// The root of each payload axis of the result, in payload order.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::{StructuredContractionPlan, StructuredLayout};
    ///
    /// let diag = StructuredLayout::new(vec![3, 3], vec![0, 0])?;
    /// let dense = StructuredLayout::new(vec![3, 2], vec![0, 1])?;
    /// let plan = StructuredContractionPlan::new(&[diag, dense], &[vec![0, 1], vec![1, 2]], &[0, 2])?;
    /// assert_eq!(plan.output_payload_roots(), &[0, 1]);
    /// # Ok::<(), tensor4all_tensorbackend::StructuredContractionError>(())
    /// ```
    #[must_use]
    pub fn output_payload_roots(&self) -> &[usize] {
        &self.output_payload_roots
    }

    /// The dimensions of the result's compact payload.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::{StructuredContractionPlan, StructuredLayout};
    ///
    /// let diag = StructuredLayout::new(vec![3, 3], vec![0, 0])?;
    /// let dense = StructuredLayout::new(vec![3, 2], vec![0, 1])?;
    /// let plan = StructuredContractionPlan::new(&[diag, dense], &[vec![0, 1], vec![1, 2]], &[0, 2])?;
    /// assert_eq!(plan.output_payload_dims(), &[3, 2]);
    /// # Ok::<(), tensor4all_tensorbackend::StructuredContractionError>(())
    /// ```
    #[must_use]
    pub fn output_payload_dims(&self) -> &[usize] {
        &self.output_payload_dims
    }

    /// The axis classes of the result, one per output label.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::{StructuredContractionPlan, StructuredLayout};
    ///
    /// let copy = StructuredLayout::new(vec![2, 2, 2], vec![0, 0, 0])?;
    /// let dense = StructuredLayout::new(vec![2, 5], vec![0, 1])?;
    /// let plan =
    ///     StructuredContractionPlan::new(&[copy, dense], &[vec![0, 1, 2], vec![0, 3]], &[1, 2, 3])?;
    /// assert_eq!(plan.output_axis_classes(), &[0, 0, 1]);
    /// # Ok::<(), tensor4all_tensorbackend::StructuredContractionError>(())
    /// ```
    #[must_use]
    pub fn output_axis_classes(&self) -> &[usize] {
        &self.output_axis_classes
    }
}

/// The compact payload of one structured operand.
///
/// The payload's shape is the operand's payload dims (one axis per axis
/// class), column-major. Both variants are read in place when the payload is
/// contiguous; nothing is densified.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{
///     contract_structured, CompactPayload, CpuEngine, Storage, StructuredContractionPlan,
///     StructuredLayout,
/// };
///
/// // diag(1, 2, 3) is stored as its 3 diagonal values, not as a 3 x 3 matrix.
/// let diag = Storage::new_diag(vec![1.0_f64, 2.0, 3.0])?;
/// // Its trace: both logical axes carry one label, which is summed.
/// let plan = StructuredContractionPlan::new(
///     &[StructuredLayout::new(vec![3, 3], vec![0, 0])?],
///     &[vec![0, 0]],
///     &[],
/// )?;
/// let trace = contract_structured(
///     &[CompactPayload::Storage(&diag)],
///     &plan,
///     &mut CpuEngine::serial(),
/// )?;
/// assert_eq!(trace.as_slice::<f64>()?, &[6.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
// A `TensorRead` is large; boxing it would add an allocation per operand on the
// contraction path for little enum-size reduction (as for `NativeTensorReadInput`).
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum CompactPayload<'a> {
    /// A host [`Storage`]; a strided payload is copied once into a compact
    /// tensor, a contiguous one is borrowed.
    Storage(&'a Storage),
    /// A borrowed tensor read of the payload.
    Read(TensorRead<'a>),
}

/// Contract compact payloads on the caller's engine.
///
/// `payloads[n]` is the compact payload of the operand that `plan` was built
/// with at position `n`. Payload axes whose roots repeat are first reduced to
/// their diagonal, then one einsum over the compact payloads produces the
/// result payload. Its shape is [`StructuredContractionPlan::output_payload_dims`]
/// and its logical layout is [`StructuredContractionPlan::output_axis_classes`];
/// no logical dense tensor is built.
///
/// The result dtype is the common dtype of the payloads (`f64` with `c64` gives
/// `c64`). Payloads of one dtype run the cached concrete einsum plan directly;
/// mixed dtypes are widened exactly on `exec` first. Everything runs on `exec`.
///
/// # Errors
///
/// Returns [`StructuredContractionError::Invalid`] when the payload count
/// differs from the plan's operand count, or a payload's rank or shape differs
/// from the payload shape its operand's layout implies; these are checked for
/// every payload before any is read or contracted. Returns
/// [`StructuredContractionError::Backend`] when a [`CompactPayload::Storage`]
/// holds an unsupported scalar type, when the common dtype of the payloads is
/// not `f32`, `f64`, `c32` or `c64` (integer reads widen to `f64` and succeed;
/// `bool` fails), or when the engine fails.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{
///     contract_structured, CpuEngine, Storage, StructuredContractionPlan, StructuredLayout,
///     CompactPayload,
/// };
///
/// // diag(i, k) * A(k, j) with diag = [2, 3] and A = [[1, 2], [3, 4]] (column-major).
/// let diag = Storage::new_diag(vec![2.0_f64, 3.0])?;
/// let dense = Storage::from_dense_col_major(vec![1.0_f64, 3.0, 2.0, 4.0], &[2, 2])?;
/// let plan = StructuredContractionPlan::new(
///     &[
///         StructuredLayout::new(vec![2, 2], vec![0, 0])?,
///         StructuredLayout::new(vec![2, 2], vec![0, 1])?,
///     ],
///     &[vec![0, 1], vec![1, 2]],
///     &[0, 2],
/// )?;
/// let mut exec = CpuEngine::serial();
/// let payload = contract_structured(
///     &[CompactPayload::Storage(&diag), CompactPayload::Storage(&dense)],
///     &plan,
///     &mut exec,
/// )?;
/// assert_eq!(payload.shape(), plan.output_payload_dims());
/// // Row k of A scaled by diag[k]: [[2, 4], [9, 12]].
/// assert_eq!(payload.as_slice::<f64>()?, &[2.0, 9.0, 4.0, 12.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn contract_structured(
    payloads: &[CompactPayload<'_>],
    plan: &StructuredContractionPlan,
    exec: &mut dyn ExecutionEngine,
) -> Result<NativeTensor> {
    ensure_valid!(
        payloads.len() == plan.operand_count(),
        "payload count {} does not match the plan's operand count {}",
        payloads.len(),
        plan.operand_count()
    );
    let exec: &mut dyn tenferro_tensor::Engine = exec;

    // Check every payload's shape against the plan before reading, copying or
    // contracting any of them, so a malformed operand fails with no engine work.
    for (operand, ((payload, roots), dims)) in payloads
        .iter()
        .zip(plan.operand_class_roots.iter())
        .zip(plan.operand_payload_dims.iter())
        .enumerate()
    {
        let shape = match payload {
            CompactPayload::Storage(storage) => storage.payload_dims(),
            CompactPayload::Read(read) => read.shape(),
        };
        ensure_valid!(
            shape.len() == roots.len(),
            "payload {operand} has rank {} but its layout has {} payload axes",
            shape.len(),
            roots.len()
        );
        ensure_valid!(
            shape == dims.as_slice(),
            "payload {operand} has shape {shape:?} but its layout expects {dims:?}"
        );
    }

    let mut normalized = Vec::with_capacity(payloads.len());
    let mut labels = Vec::with_capacity(payloads.len());
    for (payload, roots) in payloads.iter().zip(plan.operand_class_roots.iter()) {
        let input = match payload {
            CompactPayload::Storage(storage) => storage_payload_native_read_input(storage)
                .map_err(|error| {
                    StructuredContractionError::backend("reading a compact payload")(error.into())
                })?,
            CompactPayload::Read(read) => NativeTensorReadInput::Borrowed(read.clone()),
        };
        let (input, roots) = normalize_payload_roots(exec, input, roots)?;
        normalized.push(input);
        labels.push(roots);
    }

    let subscripts = Subscripts {
        inputs: labels
            .iter()
            .map(|roots| checked_native_einsum_labels(roots))
            .collect::<anyhow::Result<Vec<_>>>()
            .map_err(StructuredContractionError::backend(
                "labelling payload axes",
            ))?,
        output: checked_native_einsum_labels(&plan.output_payload_roots).map_err(
            StructuredContractionError::backend("labelling payload axes"),
        )?,
    };
    let reads = normalized
        .iter()
        .map(NativeTensorReadInput::as_read)
        .collect::<Vec<_>>();
    einsum_native_reads_on(exec, &reads, &subscripts)
        .map_err(StructuredContractionError::backend("contracting payloads"))
}

/// Merge repeated root labels of one compact payload by extracting diagonals.
///
/// Each step is a gather (`ii -> i`), so the values are copied exactly.
fn normalize_payload_roots<'a>(
    exec: &mut dyn tenferro_tensor::Engine,
    payload: NativeTensorReadInput<'a>,
    roots: &[usize],
) -> Result<(NativeTensorReadInput<'a>, Vec<usize>)> {
    if unique_first_appearance(roots).len() == roots.len() {
        return Ok((payload, roots.to_vec()));
    }

    let mut current: Option<NativeTensor> = None;
    let mut current_roots = roots.to_vec();
    while let Some((axis_a, axis_b)) = first_duplicate_pair(&current_roots) {
        let mut input_ids: Vec<usize> = (0..current_roots.len()).collect();
        input_ids[axis_b] = input_ids[axis_a];
        let output_ids: Vec<usize> = input_ids
            .iter()
            .enumerate()
            .filter_map(|(axis, &label)| (axis != axis_b).then_some(label))
            .collect();
        let subscripts = Subscripts {
            inputs: vec![checked_native_einsum_labels(&input_ids).map_err(
                StructuredContractionError::backend("labelling payload axes"),
            )?],
            output: checked_native_einsum_labels(&output_ids).map_err(
                StructuredContractionError::backend("labelling payload axes"),
            )?,
        };
        let read = match &current {
            Some(tensor) => TensorRead::from_tensor(tensor),
            None => payload.as_read(),
        };
        current = Some(einsum_native_reads_on(exec, &[read], &subscripts).map_err(
            StructuredContractionError::backend("extracting a payload diagonal"),
        )?);
        current_roots.remove(axis_b);
    }

    match current {
        Some(tensor) => Ok((NativeTensorReadInput::Owned(tensor), current_roots)),
        // Not reached: a payload without repeated roots returned above.
        None => Ok((payload, current_roots)),
    }
}

fn validate_axis_classes(axis_classes: &[usize]) -> Result<()> {
    let mut next = 0usize;
    for &class_id in axis_classes {
        ensure_valid!(
            class_id <= next,
            "axis_classes must be canonical first-appearance labels, got {axis_classes:?}"
        );
        if class_id == next {
            next = next.checked_add(1).ok_or_else(|| {
                StructuredContractionError::invalid("axis-class rank overflows usize")
            })?;
        }
    }
    Ok(())
}

fn node_offsets(operands: &[StructuredLayout]) -> Result<Vec<usize>> {
    let capacity = operands.len().checked_add(1).ok_or_else(|| {
        StructuredContractionError::invalid("operand offset length overflows usize")
    })?;
    let mut offsets = Vec::with_capacity(capacity);
    let mut next = 0usize;
    offsets.push(next);
    for operand in operands {
        next = next.checked_add(operand.payload_rank()?).ok_or_else(|| {
            StructuredContractionError::invalid("operand payload rank sum overflows usize")
        })?;
        offsets.push(next);
    }
    Ok(offsets)
}

fn canonical_roots(uf: &mut UnionFind, total_nodes: usize) -> Vec<usize> {
    let mut root_to_id = HashMap::new();
    let mut next_id = 0usize;
    (0..total_nodes)
        .map(|node| {
            let root = uf.find(node);
            *root_to_id.entry(root).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            })
        })
        .collect()
}

fn root_dimensions(
    operands: &[StructuredLayout],
    offsets: &[usize],
    node_roots: &[usize],
) -> Result<Vec<usize>> {
    let mut dims_by_root = HashMap::new();
    for (operand_idx, operand) in operands.iter().enumerate() {
        for (axis, &dim) in operand.logical_dims.iter().enumerate() {
            let class_id = operand.axis_classes[axis];
            let root = node_roots[offsets[operand_idx] + class_id];
            if let Some(&expected) = dims_by_root.get(&root) {
                ensure_valid!(
                    expected == dim,
                    "merged root {root} has inconsistent dimensions {expected} and {dim}"
                );
            } else {
                dims_by_root.insert(root, dim);
            }
        }
    }

    let len = match dims_by_root.keys().copied().max() {
        Some(root) => root.checked_add(1).ok_or_else(|| {
            StructuredContractionError::invalid("merged root rank overflows usize")
        })?,
        None => 0,
    };
    let mut dims = vec![1; len];
    for (root, dim) in dims_by_root {
        dims[root] = dim;
    }
    Ok(dims)
}

fn unique_first_appearance(values: &[usize]) -> Vec<usize> {
    let mut seen = HashSet::new();
    let mut result = Vec::new();
    for &value in values {
        if seen.insert(value) {
            result.push(value);
        }
    }
    result
}

fn first_duplicate_pair(values: &[usize]) -> Option<(usize, usize)> {
    let mut first_axis_by_value = HashMap::new();
    for (axis, &value) in values.iter().enumerate() {
        if let Some(&first_axis) = first_axis_by_value.get(&value) {
            return Some((first_axis, axis));
        }
        first_axis_by_value.insert(value, axis);
    }
    None
}

fn canonicalize_sequence(values: &[usize]) -> Vec<usize> {
    let mut id_by_value = HashMap::new();
    let mut next = 0usize;
    values
        .iter()
        .map(|value| {
            *id_by_value.entry(*value).or_insert_with(|| {
                let id = next;
                next += 1;
                id
            })
        })
        .collect()
}

#[derive(Debug, Clone)]
struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn new(len: usize) -> Self {
        Self {
            parent: (0..len).collect(),
            rank: vec![0; len],
        }
    }

    fn find(&mut self, value: usize) -> usize {
        if self.parent[value] != value {
            let root = self.find(self.parent[value]);
            self.parent[value] = root;
        }
        self.parent[value]
    }

    fn union(&mut self, lhs: usize, rhs: usize) {
        let lhs_root = self.find(lhs);
        let rhs_root = self.find(rhs);
        if lhs_root == rhs_root {
            return;
        }

        match self.rank[lhs_root].cmp(&self.rank[rhs_root]) {
            std::cmp::Ordering::Less => self.parent[lhs_root] = rhs_root,
            std::cmp::Ordering::Greater => self.parent[rhs_root] = lhs_root,
            std::cmp::Ordering::Equal => {
                self.parent[rhs_root] = lhs_root;
                self.rank[lhs_root] = self.rank[lhs_root].saturating_add(1);
            }
        }
    }
}

#[cfg(test)]
mod tests;
