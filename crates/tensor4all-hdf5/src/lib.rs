//! HDF5 serialization for tensor4all-rs (ITensors.jl compatible format).
//!
//! This crate provides read/write functionality for tensor4all-rs data structures
//! using the HDF5 format compatible with ITensors.jl / ITensorMPS.jl. Files
//! written by this crate can be read by ITensors.jl and vice versa.
//!
//! # Thread safety
//!
//! The HDF5 C library is not thread-safe. Every public
//! [`save_*`](save_itensor) / [`append_*`](append_itensor) / [`load_*`](load_itensor)
//! call is serialized through one process-wide lock (the hdf5 binding's
//! reentrant mutex), so the crate is **safe to call concurrently by
//! construction** — even on distinct files. The lock covers the whole
//! operation (open, read/write, close), not individual HDF5 calls.
//!
//! # File locking (caller's responsibility)
//!
//! The crate never reads or writes the process environment. In particular it
//! does **not** set `HDF5_USE_FILE_LOCKING`; earlier versions did so on first
//! use, which is unsound while other threads read the environment and
//! silently disabled file locking for every other HDF5 user in the process.
//!
//! HDF5 parses `HDF5_USE_FILE_LOCKING` once, when the C library initializes,
//! so it is a **hard precondition the caller sets before the first HDF5 call
//! in the process** (shell, service unit, `cargo` `[env]`, or `main` before
//! any thread starts). It is a precondition rather than a constructor option
//! because there is no per-call switch to expose: the per-file
//! `H5Pset_file_locking` property is not available through `hdf5-rt`
//! (`runtime-loading`) and is version-gated in `hdf5-metno`, and anything
//! applied after library initialization has no effect on the variable.
//!
//! Which value to choose:
//!
//! - `HDF5_USE_FILE_LOCKING=FALSE` — required if you save and then re-open the
//!   **same path** in one process back to back (or from several threads). A
//!   writer's OS lock can outlive `H5Fclose`, so with locking enabled the
//!   reopen can fail with `H5Fopen(): unable to lock file, errno = 35`
//!   (EAGAIN). The crate's process-wide call lock makes this safe.
//! - unset / `TRUE` — keeps HDF5's cross-process write protection, but then
//!   same-path reopen can hit the `errno = 35` window above, so coordinate
//!   access to shared paths yourself.
//!
//! The variable is process-global; setting it affects every HDF5 user in the
//! process, which is why the choice belongs to the application, not to a
//! library.
//!
//! The examples in this crate's documentation save and then reload one path,
//! so they assume `HDF5_USE_FILE_LOCKING=FALSE` (this repository's test
//! harness exports it); copy that setting along with them.
//!
//! New public functions that touch HDF5 MUST wrap their body in
//! `backend::hdf5_sync` — the public boundary is the crate's single
//! thread-safety choke point; internal helpers never lock on their own, they
//! run under the caller's lock. Direct use of the re-exported low-level
//! hdf5-rt passthroughs (`hdf5_init`, ...) bypasses the lock and is outside
//! this guarantee.
//!
//! # Supported types
//!
//! | Rust type | HDF5 schema | Julia equivalent |
//! |-----------|-------------|------------------|
//! | [`IdxTensor`] | `ITensor` | `ITensors.ITensor` |
//! | [`TensorTrain`] | `MPS` | `ITensorMPS.MPS` |
//! | [`TreeTN`] | `TreeTN` (tensor4all-rs schema) | — (no ITensorNetworks.jl equivalent) |
//! | many [`TreeTN`]s | `PackedTreeTNs` (tensor4all-rs schema, [`append_packed_treetns`]) | — |
//!
//! Both `f64` and `Complex64` element types are supported for dense storage.
//!
//! # Data layout
//!
//! tensor4all-rs and ITensors.jl both use column-major dense linearization.
//! This crate therefore preserves dense flat buffers as-is when serializing and
//! deserializing ITensors.jl-compatible payloads.
//!
//! # Backend selection
//!
//! - `link` feature (default): uses `hdf5-metno` with compile-time linking
//! - `runtime-loading` feature: uses `hdf5-rt` with dlopen (for Julia/Python FFI)
//!
//! # Quick start
//!
//! ```
//! use tensor4all_hdf5::{save_itensor, load_itensor, save_mps, load_mps};
//! use tensor4all_core::{Index, IdxTensor};
//! use tensor4all_itensorlike::TensorTrain;
//!
//! # fn main() -> anyhow::Result<()> {
//! // Save and load a single tensor
//! let i = Index::new_dyn(2);
//! let j = Index::new_dyn(3);
//! let tensor = IdxTensor::from_dense(
//!     vec![i, j],
//!     vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
//! )?;
//!
//! let dir = tempfile::tempdir()?;
//! let path = dir.path().join("example.h5");
//! let path = path.to_str().unwrap();
//!
//! save_itensor(path, "my_tensor", &tensor)?;
//! let loaded = load_itensor(path, "my_tensor")?;
//! assert_eq!(loaded.dims(), vec![2, 3]);
//! assert_eq!(loaded.to_vec::<f64>()?, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
//!
//! // Save and load an MPS (TensorTrain)
//! let s0 = Index::new_dyn(2);
//! let bond = Index::new_dyn(1);
//! let s1 = Index::new_dyn(2);
//! let t0 = IdxTensor::from_dense(vec![s0, bond.clone()], vec![1.0, 0.0])?;
//! let t1 = IdxTensor::from_dense(vec![bond, s1], vec![1.0, 0.0])?;
//! let tt = TensorTrain::new(vec![t0, t1])?;
//!
//! let mps_path = dir.path().join("mps.h5");
//! let mps_path = mps_path.to_str().unwrap();
//! save_mps(mps_path, "my_mps", &tt)?;
//! let loaded_mps = load_mps(mps_path, "my_mps")?;
//! assert_eq!(loaded_mps.len(), 2);
//! # Ok(())
//! # }
//! ```

pub(crate) mod backend;
mod compat;
mod index;
mod itensor;
mod mps;
mod packed_treetns;
mod schema;
mod treetn;
/// Error returned by tensor4all-hdf5 save/load operations.
///
/// The full original diagnostic is preserved in [`Hdf5Error::source`].
///
/// # Examples
///
/// ```
/// use tensor4all_hdf5::Hdf5Error;
///
/// let err = Hdf5Error::from(anyhow::anyhow!("file open failed"));
/// assert!(err.to_string().contains("file open failed"));
/// ```
/// # Remedies
/// - File open/read failures: check the file path exists and is a valid HDF5
///   file, and that the requested dataset name is present.
/// - Shape/dtype mismatches: confirm the stored tensor metadata matches the
///   requested element type and dimensions.
#[derive(Debug, thiserror::Error)]
#[error("HDF5 tensor operation failed: {source}")]
pub struct Hdf5Error {
    /// Original HDF5 or tensor diagnostic, preserving the full source chain.
    #[source]
    pub source: anyhow::Error,
}

#[cfg(all(feature = "link", not(feature = "runtime-loading")))]
impl From<hdf5_metno::Error> for Hdf5Error {
    fn from(source: hdf5_metno::Error) -> Self {
        Self {
            source: anyhow::Error::new(source),
        }
    }
}

#[cfg(feature = "runtime-loading")]
impl From<hdf5_rt::Error> for Hdf5Error {
    fn from(source: hdf5_rt::Error) -> Self {
        Self {
            source: anyhow::Error::new(source),
        }
    }
}

impl From<anyhow::Error> for Hdf5Error {
    fn from(source: anyhow::Error) -> Self {
        Self { source }
    }
}

use backend::File;
use std::fmt::Debug;
use std::hash::Hash;
use std::str::FromStr;
use tensor4all_core::IdxTensor;
use tensor4all_itensorlike::TensorTrain;
use tensor4all_treetn::TreeTN;

// Re-export the HDF5 initialization functions (runtime-loading mode only)
#[cfg(feature = "runtime-loading")]
pub use hdf5_rt::sys::{
    init as hdf5_init, is_initialized as hdf5_is_initialized, library_path as hdf5_library_path,
};

/// Save a [`IdxTensor`] as an ITensors.jl-compatible `ITensor` in an HDF5 file.
///
/// Creates the file if it does not exist, or overwrites an existing file.
/// The tensor is stored under a group named `name` within the file.
///
/// Both `f64` and `Complex64` storage types are supported. Index metadata
/// (id, dimension, prime level, tags) is preserved in the HDF5 schema.
///
/// # Errors
///
/// Returns an error if the file cannot be created, or if the tensor uses an
/// unsupported storage type (only `f64` and `Complex64` are supported).
///
/// # Examples
///
/// Save and reload an f64 tensor:
///
/// ```
/// use tensor4all_hdf5::{save_itensor, load_itensor};
/// use tensor4all_core::{Index, IdxTensor};
///
/// # fn main() -> anyhow::Result<()> {
/// let i = Index::new_dyn(2);
/// let j = Index::new_dyn(3);
/// let tensor = IdxTensor::from_dense(
///     vec![i.clone(), j.clone()],
///     vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
/// )?;
///
/// let dir = tempfile::tempdir()?;
/// let path = dir.path().join("save_itensor.h5");
/// let path = path.to_str().unwrap();
///
/// save_itensor(path, "my_tensor", &tensor)?;
/// let loaded = load_itensor(path, "my_tensor")?;
/// assert_eq!(loaded.dims(), vec![2, 3]);
/// assert_eq!(loaded.to_vec::<f64>()?, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
/// # Ok(())
/// # }
/// ```
///
/// Save a complex tensor:
///
/// ```
/// use tensor4all_hdf5::{save_itensor, load_itensor};
/// use tensor4all_core::{Index, IdxTensor};
/// use num_complex::Complex64;
///
/// # fn main() -> anyhow::Result<()> {
/// let i = Index::new_dyn(2);
/// let data = vec![Complex64::new(1.0, 0.5), Complex64::new(2.0, -0.5)];
/// let tensor = IdxTensor::from_dense(vec![i], data.clone())?;
///
/// let dir = tempfile::tempdir()?;
/// let path = dir.path().join("save_itensor_c64.h5");
/// let path = path.to_str().unwrap();
///
/// save_itensor(path, "z_tensor", &tensor)?;
/// let loaded = load_itensor(path, "z_tensor")?;
/// assert_eq!(loaded.to_vec::<Complex64>()?, data);
/// # Ok(())
/// # }
/// ```
pub fn save_itensor(
    filepath: &str,
    name: &str,
    tensor: &IdxTensor,
) -> std::result::Result<(), Hdf5Error> {
    backend::hdf5_sync(|| {
        let file = File::create(filepath)?;
        let group = file.create_group(name)?;
        itensor::write_itensor(&group, tensor).map_err(Hdf5Error::from)
    })
}

/// Append a [`IdxTensor`] as an ITensors.jl-compatible `ITensor` to an HDF5 file.
///
/// Opens `filepath` read/write if it exists, or creates it otherwise, then
/// writes the tensor under `name`. This is useful for files containing multiple
/// tensor objects. The target group must not already exist.
///
/// # Errors
///
/// Returns [`Hdf5Error`] when the file cannot be opened or created, when a
/// group named `name` already exists, or when writing the tensor fails (for
/// example an unsupported storage type; only `f64` and `Complex64` are
/// supported).
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_hdf5::{append_itensor, load_itensor};
///
/// # fn main() -> anyhow::Result<()> {
/// let dir = tempfile::tempdir()?;
/// let path = dir.path().join("append_itensor.h5");
/// let path = path.to_str().unwrap();
/// let a = IdxTensor::from_dense(vec![DynIndex::new_dyn(2)], vec![1.0, 2.0])?;
/// let b = IdxTensor::from_dense(vec![DynIndex::new_dyn(2)], vec![3.0, 4.0])?;
///
/// append_itensor(path, "a", &a)?;
/// append_itensor(path, "b", &b)?;
/// assert_eq!(load_itensor(path, "a")?.to_vec::<f64>()?, vec![1.0, 2.0]);
/// assert_eq!(load_itensor(path, "b")?.to_vec::<f64>()?, vec![3.0, 4.0]);
/// # Ok(())
/// # }
/// ```
pub fn append_itensor(
    filepath: &str,
    name: &str,
    tensor: &IdxTensor,
) -> std::result::Result<(), Hdf5Error> {
    backend::hdf5_sync(|| {
        let file = File::append(filepath)?;
        let group = file.create_group(name)?;
        itensor::write_itensor(&group, tensor).map_err(Hdf5Error::from)
    })
}

/// Load a [`IdxTensor`] from an ITensors.jl-compatible `ITensor` in an HDF5 file.
///
/// Opens the file in read-only mode and reads the tensor from the group named
/// `name`. Index metadata (id, dimension, prime level, tags) is restored from
/// the HDF5 schema.
///
/// This function can read files written by both this crate and ITensors.jl,
/// since the HDF5 schema is compatible.
///
/// # Errors
///
/// Returns an error if:
/// - The file does not exist or cannot be opened
/// - The named group is missing or has an incompatible schema
/// - The storage type is not `Dense{Float64}` or `Dense{ComplexF64}`
///
/// # Examples
///
/// Round-trip save and load, verifying data and index preservation:
///
/// ```
/// use tensor4all_hdf5::{save_itensor, load_itensor};
/// use tensor4all_core::{Index, IdxTensor};
///
/// # fn main() -> anyhow::Result<()> {
/// let i = Index::new_dyn(2);
/// let j = Index::new_dyn(3);
/// let tensor = IdxTensor::from_dense(
///     vec![i.clone(), j.clone()],
///     vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
/// )?;
///
/// let dir = tempfile::tempdir()?;
/// let path = dir.path().join("load_itensor.h5");
/// let path = path.to_str().unwrap();
///
/// save_itensor(path, "tensor", &tensor)?;
/// let loaded = load_itensor(path, "tensor")?;
///
/// // Data is preserved exactly
/// assert_eq!(loaded.to_vec::<f64>()?, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
///
/// // Index dimensions are preserved
/// assert_eq!(loaded.dims(), vec![2, 3]);
///
/// // Index identity and metadata are preserved
/// assert_eq!(loaded.indices(), tensor.indices());
/// # Ok(())
/// # }
/// ```
pub fn load_itensor(filepath: &str, name: &str) -> std::result::Result<IdxTensor, Hdf5Error> {
    backend::hdf5_sync(|| {
        let file = File::open(filepath)?;
        let group = file.group(name)?;
        itensor::read_itensor(&group).map_err(Hdf5Error::from)
    })
}

/// Save a [`TensorTrain`] as an ITensorMPS.jl-compatible `MPS` in an HDF5 file.
///
/// Creates the file if it does not exist, or overwrites an existing file.
/// The MPS is stored under a group named `name`, with each site tensor
/// written as a 1-indexed subgroup (`MPS[1]`, `MPS[2]`, ...).
///
/// Metadata preserved:
/// - `length`: number of sites
/// - `llim`, `rlim`: the orthogonality center, in ITensorMPS.jl's 1-based
///   convention (a center at 0-based site `c` is written as `llim = c`,
///   `rlim = c + 2`; no center as `llim = 0`, `rlim = length + 1`)
/// - `canonical_form` (if set): tensor4all-rs extension attribute
/// - Per-site tensor data and index metadata
///
/// # Errors
///
/// Returns an error if the file cannot be created, or if any site tensor
/// uses an unsupported storage type.
///
/// # Examples
///
/// Save a 2-site MPS and reload it:
///
/// ```
/// use tensor4all_hdf5::{save_mps, load_mps};
/// use tensor4all_core::{Index, IdxTensor};
/// use tensor4all_itensorlike::TensorTrain;
///
/// # fn main() -> anyhow::Result<()> {
/// let s0 = Index::new_dyn(2);
/// let bond = Index::new_dyn(1);
/// let s1 = Index::new_dyn(2);
/// let t0 = IdxTensor::from_dense(vec![s0, bond.clone()], vec![1.0, 0.0])?;
/// let t1 = IdxTensor::from_dense(vec![bond, s1], vec![1.0, 0.0])?;
/// let tt = TensorTrain::new(vec![t0, t1])?;
///
/// let dir = tempfile::tempdir()?;
/// let path = dir.path().join("save_mps.h5");
/// let path = path.to_str().unwrap();
///
/// save_mps(path, "my_mps", &tt)?;
/// let loaded = load_mps(path, "my_mps")?;
/// assert_eq!(loaded.len(), 2);
///
/// // Site tensor data is preserved
/// let orig_data = tt.tensors()[0].to_vec::<f64>()?;
/// let loaded_data = loaded.tensors()[0].to_vec::<f64>()?;
/// assert_eq!(orig_data, loaded_data);
/// # Ok(())
/// # }
/// ```
pub fn save_mps(
    filepath: &str,
    name: &str,
    tt: &TensorTrain,
) -> std::result::Result<(), Hdf5Error> {
    backend::hdf5_sync(|| {
        let file = File::create(filepath)?;
        let group = file.create_group(name)?;
        mps::write_mps(&group, tt).map_err(Hdf5Error::from)
    })
}

/// Append a [`TensorTrain`] as an ITensorMPS.jl-compatible `MPS` to an HDF5 file.
///
/// Opens `filepath` read/write if it exists, or creates it otherwise, then
/// writes the MPS under `name`. This keeps the same `MPS` v1 schema as
/// [`save_mps`] while allowing multiple named MPS objects in a single file.
/// The target group must not already exist.
///
/// # Errors
///
/// Returns [`Hdf5Error`] when the file cannot be opened or created, when a
/// group named `name` already exists, or when writing an MPS site tensor
/// fails (for example an unsupported storage type; only `f64` and `Complex64`
/// are supported).
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_hdf5::{append_mps, load_mps};
/// use tensor4all_itensorlike::TensorTrain;
///
/// # fn main() -> anyhow::Result<()> {
/// let dir = tempfile::tempdir()?;
/// let path = dir.path().join("append_mps.h5");
/// let path = path.to_str().unwrap();
/// let s0 = DynIndex::new_dyn(2);
/// let s1 = DynIndex::new_dyn(2);
/// let a = TensorTrain::new(vec![IdxTensor::from_dense(vec![s0], vec![1.0, 2.0])?])?;
/// let b = TensorTrain::new(vec![IdxTensor::from_dense(vec![s1], vec![3.0, 4.0])?])?;
///
/// append_mps(path, "a", &a)?;
/// append_mps(path, "b", &b)?;
/// assert_eq!(load_mps(path, "a")?.len(), 1);
/// assert_eq!(load_mps(path, "b")?.site_indices()[0][0].size(), 2);
/// # Ok(())
/// # }
/// ```
pub fn append_mps(
    filepath: &str,
    name: &str,
    tt: &TensorTrain,
) -> std::result::Result<(), Hdf5Error> {
    backend::hdf5_sync(|| {
        let file = File::append(filepath)?;
        let group = file.create_group(name)?;
        mps::write_mps(&group, tt).map_err(Hdf5Error::from)
    })
}

/// Load a [`TensorTrain`] from an ITensorMPS.jl-compatible `MPS` in an HDF5 file.
///
/// Opens the file in read-only mode and reads the MPS from the group named
/// `name`. Site tensors, bond structure, orthogonality limits, and canonical
/// form (if present) are all restored.
///
/// This function can read files written by both this crate and ITensorMPS.jl.
///
/// # Errors
///
/// Returns an error if:
/// - The file does not exist or cannot be opened
/// - The named group is missing or has an incompatible schema
/// - The type/version metadata does not match `MPS` v1
///
/// # Examples
///
/// Round-trip an MPS, verifying structure and orthogonality limits:
///
/// ```
/// use tensor4all_hdf5::{save_mps, load_mps};
/// use tensor4all_core::{Index, IdxTensor};
/// use tensor4all_itensorlike::TensorTrain;
///
/// # fn main() -> anyhow::Result<()> {
/// let s0 = Index::new_dyn(2);
/// let bond = Index::new_dyn(1);
/// let s1 = Index::new_dyn(2);
/// let t0 = IdxTensor::from_dense(vec![s0, bond.clone()], vec![1.0, 0.0])?;
/// let t1 = IdxTensor::from_dense(vec![bond, s1], vec![1.0, 0.0])?;
/// let tt = TensorTrain::new(vec![t0, t1])?;
///
/// let dir = tempfile::tempdir()?;
/// let path = dir.path().join("load_mps.h5");
/// let path = path.to_str().unwrap();
///
/// save_mps(path, "my_mps", &tt)?;
/// let loaded = load_mps(path, "my_mps")?;
///
/// assert_eq!(loaded.len(), 2);
/// assert_eq!(loaded.llim(), tt.llim());
/// assert_eq!(loaded.rlim(), tt.rlim());
///
/// // Each site tensor's dimensions are preserved
/// for (orig, loaded_t) in tt.tensors().iter().zip(loaded.tensors().iter()) {
///     assert_eq!(orig.dims(), loaded_t.dims());
/// }
/// # Ok(())
/// # }
/// ```
pub fn load_mps(filepath: &str, name: &str) -> std::result::Result<TensorTrain, Hdf5Error> {
    backend::hdf5_sync(|| {
        let file = File::open(filepath)?;
        let group = file.group(name)?;
        mps::read_mps(&group).map_err(Hdf5Error::from)
    })
}

/// Save a [`TreeTN`] as a tensor4all-rs `TreeTN` in an HDF5 file.
///
/// Creates the file if it does not exist, or overwrites an existing file.
/// The tree is stored under a group named `name`, with each node tensor
/// written as a 1-indexed subgroup (`node_1/`, `node_2/`, ...) using the
/// ITensor schema, plus a `node_name` attribute per node. Topology is not
/// stored explicitly; on load it is recovered from shared index identity via
/// [`TreeTN::from_tensors`].
///
/// The node name type `V` is serialized via [`ToString`] and restored via
/// [`FromStr`]; any type supporting both round-trips exactly (e.g. `String`
/// or `usize`) can be stored.
///
/// # Errors
///
/// Returns an error if the file cannot be created, if any node tensor uses
/// an unsupported storage type (only `f64` and `Complex64` are supported),
/// or if the tree is internally inconsistent.
///
/// # Examples
///
/// Round-trip a small tree with `String` node names:
///
/// ```
/// use tensor4all_hdf5::{load_treetn, save_treetn};
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_treetn::TreeTN;
///
/// # fn main() -> anyhow::Result<()> {
/// let s0 = DynIndex::new_dyn(2);
/// let s1 = DynIndex::new_dyn(2);
/// let b01 = DynIndex::new_dyn(4);
/// let t0 = IdxTensor::from_dense(vec![s0, b01.clone()], vec![1.0; 8])?;
/// let t1 = IdxTensor::from_dense(vec![b01, s1], vec![1.0; 8])?;
/// let tn = TreeTN::<IdxTensor, String>::from_tensors(
///     vec![t0, t1],
///     vec!["left".to_string(), "right".to_string()],
/// )?;
///
/// let dir = tempfile::tempdir()?;
/// let path = dir.path().join("treetn.h5");
/// let path = path.to_str().unwrap();
///
/// save_treetn(path, "tn", &tn)?;
/// let loaded = load_treetn::<String>(path, "tn")?;
///
/// assert_eq!(loaded.node_count(), 2);
/// assert_eq!(loaded.edge_count(), 1);
/// assert_eq!(loaded.node_names(), vec!["left".to_string(), "right".to_string()]);
/// # Ok(())
/// # }
/// ```
pub fn save_treetn<V>(
    filepath: &str,
    name: &str,
    tn: &TreeTN<IdxTensor, V>,
) -> std::result::Result<(), Hdf5Error>
where
    V: ToString + Clone + Hash + Eq + Send + Sync + Debug,
{
    backend::hdf5_sync(|| {
        let file = File::create(filepath)?;
        let group = file.create_group(name)?;
        treetn::write_treetn(&group, tn).map_err(Hdf5Error::from)
    })
}

/// Append a [`TreeTN`] to an HDF5 file.
///
/// Opens `filepath` read/write if it exists, or creates it otherwise, then
/// writes the tree under `name`. This keeps the same `TreeTN` v1 schema as
/// [`save_treetn`] while allowing multiple named trees in a single file.
/// The target group must not already exist.
///
/// # Errors
///
/// Returns [`Hdf5Error`] when the file cannot be opened or created, when a
/// group named `name` already exists, or when writing a node tensor or the
/// tree structure fails (for example an unsupported storage type; only `f64`
/// and `Complex64` are supported).
pub fn append_treetn<V>(
    filepath: &str,
    name: &str,
    tn: &TreeTN<IdxTensor, V>,
) -> std::result::Result<(), Hdf5Error>
where
    V: ToString + Clone + Hash + Eq + Send + Sync + Debug,
{
    backend::hdf5_sync(|| {
        let file = File::append(filepath)?;
        let group = file.create_group(name)?;
        treetn::write_treetn(&group, tn).map_err(Hdf5Error::from)
    })
}

/// Normalize an HDF5 group path into its non-empty path segments, stripping
/// leading/trailing `/` and `.` segments. Rejects empty, root, or `..` paths.
fn normalize_group_path(raw: &str) -> std::result::Result<Vec<&str>, Hdf5Error> {
    let mut segments = Vec::new();
    for seg in raw.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return Err(Hdf5Error::from(anyhow::anyhow!(
                "HDF5 group path {raw:?} contains unsupported parent-directory segment \"..\"; provide a normalized group path"
            )));
        }
        segments.push(seg);
    }
    if segments.is_empty() {
        return Err(Hdf5Error::from(anyhow::anyhow!(
            "HDF5 group path {raw:?} is empty or refers to the root group; provide a non-empty group path"
        )));
    }
    Ok(segments)
}

/// Validate that all batch group paths are non-empty, distinct, and pairwise
/// non-overlapping (no path is an ancestor of another).
fn validate_batch_group_paths<'a>(
    names: impl Iterator<Item = &'a str>,
) -> std::result::Result<Vec<Vec<&'a str>>, Hdf5Error> {
    let mut normalized = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for raw in names {
        let segments = normalize_group_path(raw)?;
        if !seen.insert(segments.clone()) {
            let joined = segments.join("/");
            return Err(Hdf5Error::from(anyhow::anyhow!(
                "duplicate HDF5 group path {joined:?} in batch; provide distinct group paths"
            )));
        }
        normalized.push(segments);
    }
    for segments in &normalized {
        for depth in 1..segments.len() {
            if seen.contains(&segments[..depth]) {
                let ancestor = segments[..depth].join("/");
                let child = segments.join("/");
                return Err(Hdf5Error::from(anyhow::anyhow!(
                    "HDF5 group path {child:?} overlaps with ancestor {ancestor:?} in the same batch; use disjoint group paths"
                )));
            }
        }
    }
    Ok(normalized)
}

/// Require that the group path `segments` can be created in `file`: it does not
/// exist, and no existing ancestor holds a serialized object.
fn require_free_group_path(
    file: &File,
    filepath: &str,
    segments: &[&str],
) -> std::result::Result<(), Hdf5Error> {
    let joined = segments.join("/");
    if file.link_exists(&joined) {
        return Err(Hdf5Error::from(anyhow::anyhow!(
            "HDF5 group {joined:?} already exists in {filepath:?}; choose a distinct group name"
        )));
    }
    for depth in 1..segments.len() {
        let ancestor_path = segments[..depth].join("/");
        if file.link_exists(&ancestor_path) {
            let ancestor = file.group(&ancestor_path)?;
            if backend::attribute_exists(&ancestor, "type").map_err(Hdf5Error::from)? {
                return Err(Hdf5Error::from(anyhow::anyhow!(
                    "HDF5 ancestor group {ancestor_path:?} already holds a serialized object (has @type attribute); refusing to nest {joined:?} inside it"
                )));
            }
        }
    }
    Ok(())
}

/// Append multiple [`TreeTN`] objects to an HDF5 file using a single file handle.
///
/// Opens `filepath` read/write once under a single `backend::hdf5_sync` lock
/// acquisition (creating the file if it does not exist), then writes each
/// `(name, tn)` entry under its group path using the same `TreeTN` v1 schema
/// as [`save_treetn`] and [`append_treetn`]. Intermediate groups in nested
/// paths (such as `"group/child"`) are created automatically, matching
/// [`append_treetn`].
///
/// Holding one file handle and one lock acquisition avoids repeated open/close
/// cycles and OS file-lock churn across a batch. Note, however, that on
/// write-heavy multi-hundred-tree workloads under the `TreeTN` v1 schema,
/// single-handle batching measured ~11% slower on save (`0.90x`) due to
/// per-node HDF5 metadata cache pressure, whereas [`load_treetns`] measured
/// `1.65x` faster on read; write-heavy callers should prefer [`append_treetn`],
/// or [`append_packed_treetns`] when the trees need no group of their own.
///
/// Calling `append_treetns(filepath, &[])` with an empty slice still opens
/// (and creates if absent) `filepath` to validate path accessibility
/// consistently with [`append_treetn`].
///
/// # Arguments
///
/// - `filepath`: path to the HDF5 file to open or create.
/// - `entries`: slice of `(group_name, treetn)` pairs to write in order.
///
/// # Returns
///
/// `Ok(())` once all entries have been written.
///
/// # Errors
///
/// Returns [`Hdf5Error`] when:
/// - Any group path in `entries` is empty, refers to the root group, contains
///   a `..` segment, is duplicated, or overlaps as an ancestor/descendant of
///   another path in `entries` (checked before opening or mutating `filepath`).
/// - The file cannot be opened or created.
/// - Any target group already exists in `filepath`, or an existing ancestor
///   group along a nested path already carries a serialized `@type` attribute
///   (checked before creating any groups in `filepath`).
/// - Writing a node tensor or tree structure fails (for example an unsupported
///   storage type; only `f64` and `Complex64` are supported). Note that HDF5
///   writes are not transactional: if an I/O or tensor-serialization error
///   occurs mid-batch after pre-validation succeeds, earlier entries or
///   partially created groups may remain in `filepath`.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_hdf5::{append_treetns, load_treetns};
/// use tensor4all_treetn::TreeTN;
///
/// # fn main() -> anyhow::Result<()> {
/// let s0 = DynIndex::new_dyn(2);
/// let s1 = DynIndex::new_dyn(2);
/// let b01 = DynIndex::new_dyn(2);
/// let t0 = IdxTensor::from_dense(vec![s0, b01.clone()], vec![1.0, 2.0, 3.0, 4.0])?;
/// let t1 = IdxTensor::from_dense(vec![b01, s1], vec![5.0, 6.0, 7.0, 8.0])?;
/// let tn = TreeTN::<IdxTensor, String>::from_tensors(
///     vec![t0, t1],
///     vec!["left".to_string(), "right".to_string()],
/// )?;
///
/// let dir = tempfile::tempdir()?;
/// let path = dir.path().join("batch_treetn.h5");
/// let path = path.to_str().ok_or_else(|| anyhow::anyhow!("non-UTF-8 path"))?;
///
/// append_treetns(path, &[("trees/a", &tn), ("trees/b", &tn)])?;
/// let loaded = load_treetns::<String>(path, &["trees/a", "trees/b"])?;
/// assert_eq!(loaded.len(), 2);
/// assert_eq!(loaded[0].node_names(), vec!["left".to_string(), "right".to_string()]);
/// let left_idx = loaded[0].node_index(&"left".to_string()).unwrap();
/// assert_eq!(loaded[0].tensor(left_idx).unwrap().to_vec::<f64>()?, vec![1.0, 2.0, 3.0, 4.0]);
/// assert_eq!(loaded[1].edge_count(), 1);
/// # Ok(())
/// # }
/// ```
pub fn append_treetns<V>(
    filepath: &str,
    entries: &[(&str, &TreeTN<IdxTensor, V>)],
) -> std::result::Result<(), Hdf5Error>
where
    V: ToString + Clone + Hash + Eq + Send + Sync + Debug,
{
    let normalized = validate_batch_group_paths(entries.iter().map(|&(name, _)| name))?;

    backend::hdf5_sync(|| {
        let file = File::append(filepath)?;

        // Pre-validate against existing file contents before mutating anything.
        for segments in &normalized {
            require_free_group_path(&file, filepath, segments)?;
        }

        for (segments, &(_, tn)) in normalized.iter().zip(entries) {
            let group = file.create_group(&segments.join("/"))?;
            treetn::write_treetn(&group, tn).map_err(Hdf5Error::from)?;
        }
        Ok(())
    })
}

/// Append many [`TreeTN`] objects to an HDF5 file as one packed group.
///
/// Opens `filepath` read/write if it exists, or creates it otherwise, and
/// writes all `entries` into the new group `name`. The group holds 16 flat
/// datasets however many trees, nodes, and indices there are, whereas the
/// `TreeTN` v1 schema of [`append_treetns`] creates several HDF5 objects per
/// tensor index. Prefer this function for tens of trees or more; prefer
/// [`append_treetn`] when each tree must be a group of its own. The schema is
/// specific to tensor4all-rs, like `TreeTN` v1.
///
/// Index ids, dimensions, prime levels and tags, node names, the canonical
/// region and form, and the bits of every `f64` and `Complex64` value are
/// restored exactly by [`load_packed_treetns`].
///
/// A packed group cannot grow: append another batch under another `name`. One
/// file can hold any number of batches beside other objects.
///
/// # Arguments
///
/// - `filepath`: path to the HDF5 file to open or create.
/// - `name`: path of the group to create, such as `"trees"` or
///   `"step_3/trees"`; missing parent groups are created. The root group is
///   not allowed.
/// - `entries`: `(tree_name, treetn)` pairs. A tree name is any text, not an
///   HDF5 path, and must be unique within `entries`. An empty slice writes an
///   empty batch.
///
/// # Returns
///
/// `Ok(())` once the whole batch has been written.
///
/// # Errors
///
/// Returns [`Hdf5Error`] when:
/// - `name` is empty, refers to the root group, or contains a `..` segment; a
///   tree name occurs twice; a node tensor is neither `f64` nor `Complex64`; or
///   the only tag of an index is the empty string (all checked before
///   `filepath` is opened).
/// - The file cannot be opened or created.
/// - The group `name` already exists, or one of its parent groups holds a
///   serialized object (checked before the file is changed).
/// - Reading a tensor or writing to the file fails. HDF5 writes are not
///   transactional: an incomplete group can then remain in the file, and
///   [`load_packed_treetns`] refuses it.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_hdf5::{append_packed_treetns, load_packed_treetns};
/// use tensor4all_treetn::TreeTN;
///
/// # fn main() -> anyhow::Result<()> {
/// let bond = DynIndex::new_dyn(2);
/// let left = IdxTensor::from_dense(vec![DynIndex::new_dyn(1), bond.clone()], vec![1.0, 2.0])?;
/// let right = IdxTensor::from_dense(vec![bond, DynIndex::new_dyn(1)], vec![3.0, 4.0])?;
/// let tn = TreeTN::<IdxTensor, usize>::from_tensors(vec![left, right], vec![0, 1])?;
///
/// let dir = tempfile::tempdir()?;
/// let path = dir.path().join("packed.h5");
/// let path = path.to_str().ok_or_else(|| anyhow::anyhow!("non-UTF-8 path"))?;
///
/// append_packed_treetns(path, "step_1/trees", &[("a", &tn), ("b", &tn)])?;
/// append_packed_treetns(path, "step_2/trees", &[("a", &tn)])?;
///
/// let step_1 = load_packed_treetns::<usize>(path, "step_1/trees", None)?;
/// assert_eq!(step_1.len(), 2);
/// let (name, tree) = &step_1[1];
/// assert_eq!(name, "b");
/// assert_eq!(tree.edge_count(), 1);
/// let node = tree.node_index(&1).unwrap();
/// assert_eq!(tree.tensor(node).unwrap().to_vec::<f64>()?, vec![3.0, 4.0]);
/// # Ok(())
/// # }
/// ```
pub fn append_packed_treetns<V>(
    filepath: &str,
    name: &str,
    entries: &[(&str, &TreeTN<IdxTensor, V>)],
) -> std::result::Result<(), Hdf5Error>
where
    V: ToString + Clone + Hash + Eq + Send + Sync + Debug,
{
    let segments = normalize_group_path(name)?;
    let tables = packed_treetns::PackedTables::from_trees(entries)?;

    backend::hdf5_sync(|| {
        let file = File::append(filepath)?;
        require_free_group_path(&file, filepath, &segments)?;
        let group = file.create_group(&segments.join("/"))?;
        packed_treetns::write_packed_treetns(&group, &tables, entries).map_err(Hdf5Error::from)
    })
}

/// Load a [`TreeTN`] from a tensor4all-rs `TreeTN` in an HDF5 file.
///
/// Opens the file in read-only mode and reads the tree from the group named
/// `name`. Node tensors, node names, and the tree topology (recovered from
/// shared index identity) are all restored.
///
/// # Errors
///
/// Returns an error if:
/// - The file does not exist or cannot be opened
/// - The named group is missing or has an incompatible schema
/// - The type/version metadata does not match `TreeTN` v1
/// - A `node_name` attribute fails to parse as `V`
/// - The stored tensors do not form a consistent tree (e.g. a bond index
///   shared by more than two nodes)
pub fn load_treetn<V>(
    filepath: &str,
    name: &str,
) -> std::result::Result<TreeTN<IdxTensor, V>, Hdf5Error>
where
    V: FromStr + Ord + Clone + Hash + Eq + Send + Sync + Debug,
    V::Err: std::fmt::Display,
{
    backend::hdf5_sync(|| {
        let file = File::open(filepath)?;
        let group = file.group(name)?;
        treetn::read_treetn(&group).map_err(Hdf5Error::from)
    })
}

/// Load multiple [`TreeTN`] objects from an HDF5 file using a single file handle.
///
/// Opens `filepath` once in read-only mode and reads each group in `names`
/// using the `TreeTN` v1 schema, returning the loaded trees in the exact order
/// of `names`.
///
/// Prefer this over calling [`load_treetn`] in a loop when reading many trees
/// from the same file, as it avoids reopening the HDF5 file on every entry.
///
/// # Arguments
///
/// - `filepath`: path to the HDF5 file to open.
/// - `names`: slice of group paths to load in order.
///
/// # Returns
///
/// A [`Vec`] of loaded [`TreeTN`] objects in the same order as `names`.
///
/// # Errors
///
/// Returns [`Hdf5Error`] if:
/// - The file does not exist or cannot be opened
/// - Any named group is missing or has an incompatible schema
/// - Any group's type/version metadata does not match `TreeTN` v1
/// - Any `node_name` attribute fails to parse as `V`
/// - Any stored set of tensors does not form a consistent tree
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_hdf5::{append_treetns, load_treetns};
/// use tensor4all_treetn::TreeTN;
///
/// # fn main() -> anyhow::Result<()> {
/// let t_first = IdxTensor::from_dense(vec![DynIndex::new_dyn(2)], vec![1.0, 2.0])?;
/// let tn_first = TreeTN::<IdxTensor, usize>::from_tensors(vec![t_first], vec![0])?;
/// let t_second = IdxTensor::from_dense(vec![DynIndex::new_dyn(2)], vec![3.0, 4.0])?;
/// let tn_second = TreeTN::<IdxTensor, usize>::from_tensors(vec![t_second], vec![1])?;
///
/// let dir = tempfile::tempdir()?;
/// let path = dir.path().join("load_treetns.h5");
/// let path = path.to_str().ok_or_else(|| anyhow::anyhow!("non-UTF-8 path"))?;
///
/// append_treetns(path, &[("first", &tn_first), ("second", &tn_second)])?;
/// let loaded = load_treetns::<usize>(path, &["second", "first"])?;
/// assert_eq!(loaded.len(), 2);
/// assert_eq!(loaded[0].node_names(), vec![1]);
/// assert_eq!(loaded[1].node_names(), vec![0]);
/// let idx0 = loaded[0].node_index(&1).unwrap();
/// let idx1 = loaded[1].node_index(&0).unwrap();
/// assert_eq!(loaded[0].tensor(idx0).unwrap().to_vec::<f64>()?, vec![3.0, 4.0]);
/// assert_eq!(loaded[1].tensor(idx1).unwrap().to_vec::<f64>()?, vec![1.0, 2.0]);
/// # Ok(())
/// # }
/// ```
pub fn load_treetns<V>(
    filepath: &str,
    names: &[&str],
) -> std::result::Result<Vec<TreeTN<IdxTensor, V>>, Hdf5Error>
where
    V: FromStr + Ord + Clone + Hash + Eq + Send + Sync + Debug,
    V::Err: std::fmt::Display,
{
    backend::hdf5_sync(|| {
        let file = File::open(filepath)?;
        let mut result = Vec::with_capacity(names.len());
        for &name in names {
            let group = file.group(name)?;
            result.push(treetn::read_treetn(&group).map_err(Hdf5Error::from)?);
        }
        Ok(result)
    })
}

/// Load trees from a packed group written by [`append_packed_treetns`].
///
/// Opens `filepath` once in read-only mode. The tables that describe the batch
/// are read and checked in full; tensor values are read for the requested
/// trees only, with one read per tree.
///
/// # Arguments
///
/// - `filepath`: path to the HDF5 file to open.
/// - `name`: path of the packed group.
/// - `tree_names`: names of the trees to load, or `None` for every tree.
///
/// # Returns
///
/// `(tree_name, treetn)` pairs: in the order of `tree_names`, or in the order
/// in which the batch was written when `tree_names` is `None`.
///
/// # Errors
///
/// Returns [`Hdf5Error`] when:
/// - The file or the group cannot be opened, or the group is not a
///   `PackedTreeTNs` group of version 1.
/// - The batch has no tree of a requested name.
/// - The group is incomplete or inconsistent: a dataset is missing, has another
///   element type, or is longer than what the file stores; an offset or a row
///   number is out of range; or a shape does not match its stored values. These
///   checks precede any allocation of the declared size. Copies rewritten with
///   compression fail them too.
/// - A stored node name fails to parse as `V`, or the stored tensors do not
///   form a consistent tree.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_hdf5::{append_packed_treetns, load_packed_treetns};
/// use tensor4all_treetn::TreeTN;
///
/// # fn main() -> anyhow::Result<()> {
/// let one_node_tree = |value: f64| -> anyhow::Result<TreeTN<IdxTensor, usize>> {
///     let tensor = IdxTensor::from_dense(vec![DynIndex::new_dyn(1)], vec![value])?;
///     Ok(TreeTN::from_tensors(vec![tensor], vec![0])?)
/// };
/// let (a, b, c) = (one_node_tree(1.0)?, one_node_tree(2.0)?, one_node_tree(3.0)?);
///
/// let dir = tempfile::tempdir()?;
/// let path = dir.path().join("load_packed.h5");
/// let path = path.to_str().ok_or_else(|| anyhow::anyhow!("non-UTF-8 path"))?;
/// append_packed_treetns(path, "trees", &[("a", &a), ("b", &b), ("c", &c)])?;
///
/// let chosen = load_packed_treetns::<usize>(path, "trees", Some(&["c", "a"]))?;
/// let mut values = Vec::new();
/// for (name, tree) in &chosen {
///     let node = tree.node_index(&0).unwrap();
///     values.push((name.as_str(), tree.tensor(node).unwrap().to_vec::<f64>()?));
/// }
/// assert_eq!(values, vec![("c", vec![3.0]), ("a", vec![1.0])]);
/// # Ok(())
/// # }
/// ```
#[allow(clippy::type_complexity)]
pub fn load_packed_treetns<V>(
    filepath: &str,
    name: &str,
    tree_names: Option<&[&str]>,
) -> std::result::Result<Vec<(String, TreeTN<IdxTensor, V>)>, Hdf5Error>
where
    V: FromStr + Ord + Clone + Hash + Eq + Send + Sync + Debug,
    V::Err: std::fmt::Display,
{
    backend::hdf5_sync(|| {
        let file = File::open(filepath)?;
        let group = file.group(name)?;
        packed_treetns::read_packed_treetns(&group, file.size(), tree_names)
            .map_err(Hdf5Error::from)
    })
}
