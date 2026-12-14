use approx::assert_abs_diff_eq;
use hdf5_metno::types::VarLenUnicode;
use hdf5_metno::File;
use num_complex::Complex64;
use std::str::FromStr;
use tensor4all_core::index::{DynId, DynIndex, Index, TagSet};
use tensor4all_core::IdxTensor;
use tensor4all_hdf5::{
    append_itensor, append_mps, append_treetn, append_treetns, load_itensor, load_mps, load_treetn,
    load_treetns, save_itensor, save_mps, save_treetn,
};
use tensor4all_itensorlike::{CanonicalForm, TensorTrain};

fn temp_path(name: &str) -> String {
    let dir = std::env::temp_dir();
    dir.join(format!("tensor4all_hdf5_test_{}.h5", name))
        .to_string_lossy()
        .to_string()
}

struct TempHdf5Path(String);

impl TempHdf5Path {
    fn new(name: &str) -> Self {
        let path = temp_path(name);
        std::fs::remove_file(&path).ok();
        Self(path)
    }

    fn as_str(&self) -> &str {
        &self.0
    }
}

impl Drop for TempHdf5Path {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).ok();
    }
}

fn itensor_error(name: &str, mutate: impl FnOnce(&hdf5_metno::Group)) -> String {
    let path = temp_path(name);
    save_itensor(&path, "tensor", &make_test_tensor_f64()).unwrap();
    let file = File::open_rw(&path).unwrap();
    mutate(&file.group("tensor").unwrap());
    drop(file);

    let error = load_itensor(&path, "tensor").unwrap_err().to_string();
    std::fs::remove_file(path).ok();
    error
}

fn mps_error(name: &str, mutate: impl FnOnce(&hdf5_metno::Group)) -> String {
    let path = temp_path(name);
    save_mps(&path, "mps", &make_test_mps()).unwrap();
    let file = File::open_rw(&path).unwrap();
    mutate(&file.group("mps").unwrap());
    drop(file);

    let error = load_mps(&path, "mps").unwrap_err().to_string();
    std::fs::remove_file(path).ok();
    error
}

/// Create a simple 2x3 f64 tensor with known data.
fn make_test_tensor_f64() -> IdxTensor {
    let i1 = Index::new_dyn_with_tags(2, TagSet::from_str("Site,n=1").unwrap()).set_plev(1);
    let i2 = Index::new_dyn_with_tags(3, TagSet::from_str("Link,l=1").unwrap()).set_plev(2);
    let data: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    IdxTensor::from_dense(vec![i1, i2], data).unwrap()
}

/// Create a simple 2x3 complex tensor with known data.
fn make_test_tensor_c64() -> IdxTensor {
    let i1 = Index::new_dyn_with_tags(2, TagSet::from_str("Site,n=1").unwrap()).set_plev(1);
    let i2 = Index::new_dyn_with_tags(3, TagSet::from_str("Link,l=1").unwrap()).set_plev(2);
    let data: Vec<Complex64> = vec![
        Complex64::new(1.0, 0.1),
        Complex64::new(2.0, 0.2),
        Complex64::new(3.0, 0.3),
        Complex64::new(4.0, 0.4),
        Complex64::new(5.0, 0.5),
        Complex64::new(6.0, 0.6),
    ];
    IdxTensor::from_dense(vec![i1, i2], data).unwrap()
}

#[test]
fn test_itensor_f64_roundtrip() {
    let path = temp_path("itensor_f64");
    let tensor = make_test_tensor_f64();

    save_itensor(&path, "tensor", &tensor).unwrap();
    let loaded = load_itensor(&path, "tensor").unwrap();

    // Check dimensions
    assert_eq!(tensor.dims(), loaded.dims());

    // Check index properties
    let orig_indices = tensor.indices();
    let loaded_indices = loaded.indices();
    assert_eq!(orig_indices.len(), loaded_indices.len());
    for (orig, loaded) in orig_indices.iter().zip(loaded_indices.iter()) {
        assert_eq!(orig.id.0, loaded.id.0);
        assert_eq!(orig.dim, loaded.dim);
        assert_eq!(orig.plev, loaded.plev);
        assert_eq!(orig.tags, loaded.tags);
    }

    // Check data
    let orig_data = tensor.to_vec::<f64>().unwrap();
    let loaded_data = loaded.to_vec::<f64>().unwrap();
    for (a, b) in orig_data.iter().zip(loaded_data.iter()) {
        assert_abs_diff_eq!(a, b, epsilon = 1e-15);
    }

    std::fs::remove_file(&path).ok();
}

#[test]
fn test_itensor_f64_storage_dataset_uses_column_major_linearization() {
    let path = temp_path("itensor_f64_storage_column_major");
    let tensor = make_test_tensor_f64();

    save_itensor(&path, "tensor", &tensor).unwrap();

    let file = File::open(&path).unwrap();
    let storage_group = file.group("tensor").unwrap().group("storage").unwrap();
    let stored: Vec<f64> = storage_group
        .dataset("data")
        .unwrap()
        .as_reader()
        .read_1d()
        .unwrap()
        .to_vec();

    assert_eq!(stored, tensor.to_vec::<f64>().unwrap());

    std::fs::remove_file(&path).ok();
}

#[test]
fn test_itensor_narrow_floats_are_refused_instead_of_widened() {
    // The ITensor schema stores f64/Complex64 only. A compact `f32`/`c32` payload must be refused
    // rather than silently widened into the serialized dtype.
    let path = temp_path("itensor_narrow_float_refusal");
    let i = Index::new_dyn(2);
    let f32_tensor = IdxTensor::from_dense(vec![i.clone()], vec![1.5_f32, -2.5]).unwrap();
    let error = save_itensor(&path, "tensor", &f32_tensor).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Unsupported storage type for HDF5 serialization"),
        "{error}"
    );

    let c32_tensor = IdxTensor::from_dense(
        vec![i],
        vec![
            num_complex::Complex32::new(1.0, -1.0),
            num_complex::Complex32::new(0.5, 0.0),
        ],
    )
    .unwrap();
    // A narrow complex payload takes the complex branch (as it did as an eager payload) and fails the
    // strict Complex64 read instead of being converted.
    let error = save_itensor(&path, "tensor", &c32_tensor).unwrap_err();
    assert!(
        error.to_string().contains("Failed to extract c64 data"),
        "{error}"
    );

    std::fs::remove_file(&path).ok();
}

#[test]
fn test_itensor_c64_roundtrip() {
    let path = temp_path("itensor_c64");
    let tensor = make_test_tensor_c64();

    save_itensor(&path, "tensor", &tensor).unwrap();
    let loaded = load_itensor(&path, "tensor").unwrap();

    // Check dimensions
    assert_eq!(tensor.dims(), loaded.dims());

    // Check data
    let orig_data = tensor.to_vec::<Complex64>().unwrap();
    let loaded_data = loaded.to_vec::<Complex64>().unwrap();
    for (a, b) in orig_data.iter().zip(loaded_data.iter()) {
        assert_abs_diff_eq!(a.re, b.re, epsilon = 1e-15);
        assert_abs_diff_eq!(a.im, b.im, epsilon = 1e-15);
    }

    std::fs::remove_file(&path).ok();
}

#[test]
fn test_append_itensor_keeps_multiple_named_objects() {
    let path = temp_path("append_itensor_multiple");
    std::fs::remove_file(&path).ok();
    let first = IdxTensor::from_dense(vec![DynIndex::new_dyn(2)], vec![1.0, 2.0]).unwrap();
    let second = IdxTensor::from_dense(vec![DynIndex::new_dyn(2)], vec![3.0, 4.0]).unwrap();

    append_itensor(&path, "first", &first).unwrap();
    append_itensor(&path, "second", &second).unwrap();

    assert_eq!(
        load_itensor(&path, "first")
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        vec![1.0, 2.0]
    );
    assert_eq!(
        load_itensor(&path, "second")
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        vec![3.0, 4.0]
    );

    std::fs::remove_file(&path).ok();
}

#[test]
fn test_itensor_c64_storage_dataset_uses_column_major_linearization() {
    let path = temp_path("itensor_c64_storage_column_major");
    let tensor = make_test_tensor_c64();

    save_itensor(&path, "tensor", &tensor).unwrap();

    let file = File::open(&path).unwrap();
    let storage_group = file.group("tensor").unwrap().group("storage").unwrap();
    let stored: Vec<Complex64> = storage_group
        .dataset("data")
        .unwrap()
        .as_reader()
        .read_1d()
        .unwrap()
        .to_vec();

    assert_eq!(stored, tensor.to_vec::<Complex64>().unwrap());

    std::fs::remove_file(&path).ok();
}

#[test]
fn test_itensor_3d_roundtrip() {
    let path = temp_path("itensor_3d");
    let i1 = Index::new_dyn_with_tags(2, TagSet::from_str("Link,l=0").unwrap());
    let i2 = Index::new_dyn_with_tags(3, TagSet::from_str("Site,n=1").unwrap());
    let i3 = Index::new_dyn_with_tags(4, TagSet::from_str("Link,l=1").unwrap());
    let n = 2 * 3 * 4;
    let data: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let tensor = IdxTensor::from_dense(vec![i1, i2, i3], data.clone()).unwrap();

    save_itensor(&path, "tensor3d", &tensor).unwrap();
    let loaded = load_itensor(&path, "tensor3d").unwrap();

    assert_eq!(tensor.dims(), loaded.dims());
    let loaded_data = loaded.to_vec::<f64>().unwrap();
    for (a, b) in data.iter().zip(loaded_data.iter()) {
        assert_abs_diff_eq!(a, b, epsilon = 1e-15);
    }

    std::fs::remove_file(&path).ok();
}

#[test]
fn negative_index_dimension_is_rejected() {
    let path = temp_path("negative_index_dim");
    save_itensor(&path, "tensor", &make_test_tensor_f64()).unwrap();
    let file = File::open_rw(&path).unwrap();
    file.group("tensor/inds/index_1")
        .unwrap()
        .dataset("dim")
        .unwrap()
        .as_writer()
        .write_scalar(&-1_i64)
        .unwrap();
    drop(file);

    let error = load_itensor(&path, "tensor").unwrap_err().to_string();
    assert!(error.contains("dim"));
    assert!(error.contains("-1"));
    std::fs::remove_file(path).ok();
}

#[test]
fn negative_index_set_length_is_rejected() {
    let path = temp_path("negative_index_set_length");
    save_itensor(&path, "tensor", &make_test_tensor_f64()).unwrap();
    let file = File::open_rw(&path).unwrap();
    file.group("tensor/inds")
        .unwrap()
        .dataset("length")
        .unwrap()
        .as_writer()
        .write_scalar(&-1_i64)
        .unwrap();
    drop(file);

    let error = load_itensor(&path, "tensor").unwrap_err().to_string();
    assert!(error.contains("length"));
    assert!(error.contains("-1"));
    std::fs::remove_file(path).ok();
}

#[test]
fn index_set_length_exceeding_child_groups_is_rejected() {
    let path = temp_path("index_set_length_exceeds_groups");
    save_itensor(&path, "tensor", &make_test_tensor_f64()).unwrap();
    let file = File::open_rw(&path).unwrap();
    file.group("tensor/inds")
        .unwrap()
        .dataset("length")
        .unwrap()
        .as_writer()
        .write_scalar(&3_i64)
        .unwrap();
    drop(file);

    let error = load_itensor(&path, "tensor").unwrap_err().to_string();
    assert!(error.contains("length"));
    assert!(error.contains("3"));
    assert!(error.contains("child groups"));
    std::fs::remove_file(path).ok();
}

#[test]
fn index_set_excess_child_group_is_rejected() {
    let error = itensor_error("index_set_excess_child_group", |tensor| {
        tensor
            .group("inds")
            .unwrap()
            .create_group("index_3")
            .unwrap();
    });
    assert!(error.contains("index_3"));
    assert!(error.contains("declared range"), "{error}");
}

#[test]
fn index_set_misleading_prefix_child_is_rejected() {
    let error = itensor_error("index_set_misleading_prefix", |tensor| {
        tensor
            .group("inds")
            .unwrap()
            .create_group("index_stale")
            .unwrap();
    });
    assert!(error.contains("index_stale"));
}

#[test]
fn index_set_expected_dataset_is_rejected() {
    let error = itensor_error("index_set_expected_dataset", |tensor| {
        let inds = tensor.group("inds").unwrap();
        inds.unlink("index_1").unwrap();
        inds.new_dataset::<i64>()
            .shape(())
            .create("index_1")
            .unwrap();
    });
    assert!(error.contains("index_1"));
}

#[test]
fn index_set_noncanonical_child_names_are_rejected() {
    for (case, replacement) in [("leading_zero", "index_01"), ("ordinal_zero", "index_0")] {
        let name = format!("index_set_noncanonical_{case}");
        let error = itensor_error(&name, |tensor| {
            tensor
                .group("inds")
                .unwrap()
                .relink("index_1", replacement)
                .unwrap();
        });
        assert!(error.contains(replacement), "{case}: {error}");
    }
}

#[test]
fn index_set_expected_soft_link_is_rejected() {
    let path = temp_path("index_set_expected_soft_link");
    save_itensor(&path, "tensor", &make_test_tensor_f64()).unwrap();
    let file = File::open_rw(&path).unwrap();
    let tensor = file.group("tensor").unwrap();
    let inds = tensor.group("inds").unwrap();
    tensor.link_hard("inds/index_1", "target_index").unwrap();
    inds.unlink("index_1").unwrap();
    inds.link_soft("/tensor/target_index", "index_1").unwrap();
    drop(file);

    let error = load_itensor(&path, "tensor").unwrap_err().to_string();
    assert!(error.contains("index_1"), "{error}");
    std::fs::remove_file(path).ok();
}

#[test]
fn index_set_zero_length_with_children_is_rejected() {
    let error = itensor_error("index_set_zero_length_with_children", |tensor| {
        tensor
            .group("inds")
            .unwrap()
            .dataset("length")
            .unwrap()
            .as_writer()
            .write_scalar(&0_i64)
            .unwrap();
    });
    assert!(error.contains("index_1") || error.contains("length"));
}

#[test]
fn index_set_zero_length_with_many_unrelated_members_is_rejected_without_panic() {
    let path = TempHdf5Path::new("index_set_zero_length_many_unrelated");
    save_itensor(path.as_str(), "tensor", &make_test_tensor_f64()).unwrap();
    {
        let file = File::open_rw(path.as_str()).unwrap();
        let inds = file.group("tensor/inds").unwrap();
        inds.dataset("length")
            .unwrap()
            .as_writer()
            .write_scalar(&0_i64)
            .unwrap();
        for n in 0..64 {
            let name = format!("unrelated_{n}");
            inds.new_dataset::<u8>()
                .shape(())
                .create(name.as_str())
                .unwrap()
                .as_writer()
                .write_scalar(&0_u8)
                .unwrap();
        }
    }

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        load_itensor(path.as_str(), "tensor")
    }));
    assert!(result.is_ok(), "reader panicked: {:?}", result.err());
    let error = result.unwrap().unwrap_err().to_string();
    assert!(error.contains("length"), "{error}");
}

/// Create a simple 3-site MPS for testing.
fn make_test_mps() -> TensorTrain {
    // Site 0: (1, d0=2, chi01=3) → indices: [link_left_dummy, site0, link01]
    // Site 1: (chi01=3, d1=2, chi12=4) → indices: [link01, site1, link12]
    // Site 2: (chi12=4, d2=2, 1) → indices: [link12, site2, link_right_dummy]

    let site_tags: Vec<TagSet> = (0..3)
        .map(|n| TagSet::from_str(&format!("Site,n={}", n)).unwrap())
        .collect();

    // Link indices (shared between adjacent sites)
    let link01_id = 100u64;
    let link12_id = 200u64;

    let link_tags_01 = TagSet::from_str("Link,l=1").unwrap();
    let link_tags_12 = TagSet::from_str("Link,l=2").unwrap();

    // Dummy bond indices for boundary (dim=1)
    let left_dummy = DynIndex::new_dyn(1);
    let right_dummy = DynIndex::new_dyn(1);

    // Site indices
    let site0 = Index::new_dyn_with_tags(2, site_tags[0].clone());
    let site1 = Index::new_dyn_with_tags(2, site_tags[1].clone());
    let site2 = Index::new_dyn_with_tags(2, site_tags[2].clone());

    // Link indices (same id for shared bond)
    let link01_left = Index::new_with_tags(DynId(link01_id), 3, link_tags_01.clone());
    let link01_right = link01_left.clone();
    let link12_left = Index::new_with_tags(DynId(link12_id), 4, link_tags_12.clone());
    let link12_right = link12_left.clone();

    // Tensor 0: shape (1, 2, 3) = 6 elements
    let data0: Vec<f64> = (0..6).map(|i| i as f64 * 0.1).collect();
    let t0 = IdxTensor::from_dense(vec![left_dummy, site0, link01_left], data0).unwrap();

    // Tensor 1: shape (3, 2, 4) = 24 elements
    let data1: Vec<f64> = (0..24).map(|i| i as f64 * 0.01).collect();
    let t1 = IdxTensor::from_dense(vec![link01_right, site1, link12_left], data1).unwrap();

    // Tensor 2: shape (4, 2, 1) = 8 elements
    let data2: Vec<f64> = (0..8).map(|i| i as f64 * 0.05).collect();
    let t2 = IdxTensor::from_dense(vec![link12_right, site2, right_dummy], data2).unwrap();

    TensorTrain::new(vec![t0, t1, t2]).unwrap()
}

#[test]
fn negative_mps_length_is_rejected() {
    let path = temp_path("negative_mps_length");
    save_mps(&path, "mps", &make_test_mps()).unwrap();
    let file = File::open_rw(&path).unwrap();
    file.group("mps")
        .unwrap()
        .dataset("length")
        .unwrap()
        .as_writer()
        .write_scalar(&-1_i64)
        .unwrap();
    drop(file);

    let error = load_mps(&path, "mps").unwrap_err().to_string();
    assert!(error.contains("length"));
    assert!(error.contains("-1"));
    std::fs::remove_file(path).ok();
}

#[test]
fn oversized_mps_limits_are_rejected() {
    let path = temp_path("oversized_mps_limits");
    save_mps(&path, "mps", &make_test_mps()).unwrap();
    let file = File::open_rw(&path).unwrap();
    let group = file.group("mps").unwrap();
    group
        .dataset("llim")
        .unwrap()
        .as_writer()
        .write_scalar(&i64::MAX)
        .unwrap();
    group
        .dataset("rlim")
        .unwrap()
        .as_writer()
        .write_scalar(&i64::MIN)
        .unwrap();
    drop(file);

    let error = load_mps(&path, "mps").unwrap_err().to_string();
    assert!(error.contains("llim") || error.contains("rlim"));
    assert!(error.contains("9223372036854775807") || error.contains("-9223372036854775808"));
    std::fs::remove_file(path).ok();
}

#[test]
fn mps_length_exceeding_child_groups_is_rejected() {
    let path = temp_path("mps_length_exceeds_groups");
    save_mps(&path, "mps", &make_test_mps()).unwrap();
    let file = File::open_rw(&path).unwrap();
    let group = file.group("mps").unwrap();
    group
        .dataset("length")
        .unwrap()
        .as_writer()
        .write_scalar(&4_i64)
        .unwrap();
    group
        .dataset("rlim")
        .unwrap()
        .as_writer()
        .write_scalar(&5_i64)
        .unwrap();
    drop(file);

    let error = load_mps(&path, "mps").unwrap_err().to_string();
    assert!(error.contains("length"));
    assert!(error.contains("4"));
    assert!(
        error.contains("MPS[4]") || error.contains("expected child groups"),
        "{error}"
    );
    std::fs::remove_file(path).ok();
}

#[test]
fn mps_i32_max_limits_are_rejected() {
    for field in ["llim", "rlim"] {
        let name = format!("mps_i32_max_{field}");
        let error = mps_error(&name, |group| {
            group
                .dataset(field)
                .unwrap()
                .as_writer()
                .write_scalar(&(i32::MAX as i64))
                .unwrap();
        });
        assert!(error.contains(field), "{field}: {error}");
        assert!(error.contains("2147483647"), "{field}: {error}");
        assert!(error.contains("length"), "{field}: {error}");
    }
}

#[test]
fn mps_in_range_invalid_orthogonality_limits_are_rejected() {
    for (name, llim, rlim) in [
        // ITensorMPS 1-based limits for length 3: valid iff 0 <= llim < rlim <= 4
        ("negative_llim", -1_i64, 2_i64),
        ("negative_llim_with_range", -1_i64, 3_i64),
        ("past_right_boundary", 0, 5),
        ("empty_range", 2, 2),
        ("reversed", 3, 1),
    ] {
        let name = format!("mps_invalid_ortho_{name}");
        let error = mps_error(&name, |group| {
            group
                .dataset("llim")
                .unwrap()
                .as_writer()
                .write_scalar(&llim)
                .unwrap();
            group
                .dataset("rlim")
                .unwrap()
                .as_writer()
                .write_scalar(&rlim)
                .unwrap();
        });
        assert!(error.contains("llim"), "{llim}, {rlim}: {error}");
        assert!(error.contains("rlim"), "{llim}, {rlim}: {error}");
        assert!(error.contains(&llim.to_string()), "{llim}, {rlim}: {error}");
        assert!(error.contains(&rlim.to_string()), "{llim}, {rlim}: {error}");
        assert!(error.contains("length"), "{llim}, {rlim}: {error}");
    }
}

/// Read the `(llim, rlim)` datasets of an MPS group as written to the file.
fn file_limits(path: &str, name: &str) -> (i64, i64) {
    let file = File::open(path).unwrap();
    let group = file.group(name).unwrap();
    let read = |field: &str| -> i64 {
        group
            .dataset(field)
            .unwrap()
            .as_reader()
            .read_scalar()
            .unwrap()
    };
    (read("llim"), read("rlim"))
}

/// Load the test MPS after overwriting its file limits with ITensorMPS values.
fn load_with_file_limits(name: &str, llim: i64, rlim: i64) -> TensorTrain {
    let path = temp_path(name);
    save_mps(&path, "mps", &make_test_mps()).unwrap();
    let file = File::open_rw(&path).unwrap();
    let group = file.group("mps").unwrap();
    for (field, value) in [("llim", llim), ("rlim", rlim)] {
        group
            .dataset(field)
            .unwrap()
            .as_writer()
            .write_scalar(&value)
            .unwrap();
    }
    drop(file);
    let loaded = load_mps(&path, "mps").unwrap();
    std::fs::remove_file(path).ok();
    loaded
}

// tensor4all-rs#1041: the file holds ITensorMPS's 1-based limits, the TensorTrain a
// 0-based center. Length 3 throughout.
#[test]
fn itensormps_limits_load_as_zero_based_center() {
    for (llim, rlim, center) in [
        (0_i64, 4_i64, None), // ITensorMPS without a center: llim = 0, rlim = length + 1
        (-1_i64, 4_i64, None), // no center spelled llim = -1, rlim = length + 1
        (0, 2, Some(0)),      // 1-based site 1
        (1, 3, Some(1)),      // 1-based site 2
        (2, 4, Some(2)),      // 1-based site 3, the last site
        (0, 3, None),         // sites 1..=2 may be non-orthogonal: no single center
        (1, 4, None),
    ] {
        let name = format!("mps_itensor_limits_{llim}_{rlim}");
        let loaded = load_with_file_limits(&name, llim, rlim);
        assert_eq!(loaded.ortho_center(), center, "llim={llim}, rlim={rlim}");
    }
}

#[test]
fn zero_based_center_is_written_as_itensormps_limits() {
    let source = make_test_mps();
    for (center, limits) in [
        (None, (0_i64, 4_i64)),
        (Some(0_usize), (0, 2)),
        (Some(1), (1, 3)),
        (Some(2), (2, 4)),
    ] {
        let tensors = source.tensors().into_iter().cloned().collect();
        let (llim, rlim) = match center {
            Some(c) => (c as i32 - 1, c as i32 + 1),
            None => (-1, 4),
        };
        let mps = TensorTrain::with_ortho(tensors, llim, rlim, None).unwrap();
        assert_eq!(mps.ortho_center(), center);

        let path = temp_path(&format!("mps_write_limits_{center:?}"));
        save_mps(&path, "mps", &mps).unwrap();
        assert_eq!(file_limits(&path, "mps"), limits, "center {center:?}");
        // and back: tensor4all -> HDF5 -> tensor4all keeps the center
        assert_eq!(load_mps(&path, "mps").unwrap().ortho_center(), center);
        std::fs::remove_file(path).ok();
    }
}

/// MPS groups written by ITensorMPS.jl 0.3.45 (ITensors 0.9.30) through
/// `tests/fixtures/itensormps_ortho_lims.jl`: 4 sites.
#[test]
fn itensormps_written_file_loads_with_its_center() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/itensormps_ortho_lims.h5"
    );
    for (name, limits, center) in [
        ("noortho", (0_i64, 5_i64), None),
        ("center1", (0, 2), Some(0_usize)),
        ("center3", (2, 4), Some(2)),
        ("center4", (3, 5), Some(3)),
    ] {
        assert_eq!(file_limits(path, name), limits, "{name}");
        let loaded = load_mps(path, name).unwrap();
        assert_eq!(loaded.len(), 4, "{name}");
        assert_eq!(loaded.ortho_center(), center, "{name}");

        // written back, the limits are the ones ITensorMPS wrote
        let out = temp_path(&format!("mps_itensormps_rewrite_{name}"));
        save_mps(&out, name, &loaded).unwrap();
        assert_eq!(file_limits(&out, name), limits, "{name}");
        std::fs::remove_file(out).ok();
    }
}

#[test]
fn valid_mps_orthogonality_boundaries_roundtrip() {
    for (name, llim, rlim) in [("first", -1, 1), ("last", 1, 3)] {
        let path = temp_path(&format!("mps_valid_ortho_{name}"));
        let source = make_test_mps();
        let tensors = source.tensors().into_iter().cloned().collect();
        let mps =
            TensorTrain::with_ortho(tensors, llim, rlim, Some(CanonicalForm::Unitary)).unwrap();

        save_mps(&path, "mps", &mps).unwrap();
        let loaded = load_mps(&path, "mps").unwrap();
        assert_eq!(loaded.llim(), llim);
        assert_eq!(loaded.rlim(), rlim);
        std::fs::remove_file(path).ok();
    }
}

#[test]
fn mps_excess_child_group_is_rejected() {
    let error = mps_error("mps_excess_child_group", |group| {
        group.create_group("MPS[4]").unwrap();
    });
    assert!(error.contains("MPS[4]"));
    assert!(error.contains("declared range"), "{error}");
}

#[test]
fn mps_misleading_prefix_child_is_rejected() {
    let error = mps_error("mps_misleading_prefix", |group| {
        group.create_group("MPS[stale]").unwrap();
    });
    assert!(error.contains("MPS[stale]"));
}

#[test]
fn mps_expected_dataset_is_rejected() {
    let error = mps_error("mps_expected_dataset", |group| {
        group.unlink("MPS[1]").unwrap();
        group
            .new_dataset::<i64>()
            .shape(())
            .create("MPS[1]")
            .unwrap();
    });
    assert!(error.contains("MPS[1]"));
}

#[test]
fn mps_noncanonical_child_names_are_rejected() {
    for (case, replacement) in [
        ("missing_closing_bracket", "MPS[1"),
        ("leading_zero", "MPS[01]"),
        ("ordinal_zero", "MPS[0]"),
    ] {
        let name = format!("mps_noncanonical_{case}");
        let error = mps_error(&name, |group| {
            group.relink("MPS[1]", replacement).unwrap();
        });
        assert!(error.contains(replacement), "{case}: {error}");
    }
}

#[test]
fn mps_expected_soft_link_is_rejected() {
    let path = temp_path("mps_expected_soft_link");
    save_mps(&path, "mps", &make_test_mps()).unwrap();
    let file = File::open_rw(&path).unwrap();
    let group = file.group("mps").unwrap();
    file.link_hard("mps/MPS[1]", "mps_target").unwrap();
    group.unlink("MPS[1]").unwrap();
    group.link_soft("/mps_target", "MPS[1]").unwrap();
    drop(file);

    let error = load_mps(&path, "mps").unwrap_err().to_string();
    assert!(error.contains("MPS[1]"));
    std::fs::remove_file(path).ok();
}

#[test]
fn mps_zero_length_with_children_is_rejected() {
    let path = TempHdf5Path::new("mps_zero_length_with_children");
    let mps = TensorTrain::new(Vec::new()).unwrap();
    save_mps(path.as_str(), "mps", &mps).unwrap();
    {
        let file = File::open_rw(path.as_str()).unwrap();
        file.group("mps").unwrap().create_group("MPS[1]").unwrap();
    }

    let error = load_mps(path.as_str(), "mps").unwrap_err().to_string();
    assert!(error.contains("MPS[1]"));
}

#[test]
fn mps_zero_length_with_many_unrelated_members_is_rejected_without_panic() {
    let path = TempHdf5Path::new("mps_zero_length_many_unrelated");
    save_mps(path.as_str(), "mps", &TensorTrain::new(Vec::new()).unwrap()).unwrap();
    {
        let file = File::open_rw(path.as_str()).unwrap();
        let group = file.group("mps").unwrap();
        for n in 0..64 {
            let name = format!("unrelated_{n}");
            group
                .new_dataset::<u8>()
                .shape(())
                .create(name.as_str())
                .unwrap()
                .as_writer()
                .write_scalar(&0_u8)
                .unwrap();
        }
    }

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        load_mps(path.as_str(), "mps")
    }));
    assert!(result.is_ok(), "reader panicked: {:?}", result.err());
    let error = result.unwrap().unwrap_err().to_string();
    assert!(error.contains("length"), "{error}");
}

#[test]
fn test_mps_roundtrip() {
    let path = temp_path("mps");
    let mps = make_test_mps();

    save_mps(&path, "mps", &mps).unwrap();
    let loaded = load_mps(&path, "mps").unwrap();

    // Check length
    assert_eq!(mps.len(), loaded.len());

    // Check each tensor
    let orig_tensors = mps.tensors();
    let loaded_tensors = loaded.tensors();
    for (i, (orig, loaded_t)) in orig_tensors.iter().zip(loaded_tensors.iter()).enumerate() {
        assert_eq!(orig.dims(), loaded_t.dims(), "Dims mismatch at site {}", i);

        // Check index IDs are preserved
        let orig_inds = orig.indices();
        let loaded_inds = loaded_t.indices();
        for (oi, li) in orig_inds.iter().zip(loaded_inds.iter()) {
            assert_eq!(oi.id.0, li.id.0, "Index ID mismatch at site {}", i);
            assert_eq!(oi.dim, li.dim, "Index dim mismatch at site {}", i);
            assert_eq!(oi.plev, li.plev, "Index plev mismatch at site {}", i);
        }

        // Check data
        let orig_data = orig.to_vec::<f64>().unwrap();
        let loaded_data = loaded_t.to_vec::<f64>().unwrap();
        for (a, b) in orig_data.iter().zip(loaded_data.iter()) {
            assert_abs_diff_eq!(a, b, epsilon = 1e-15);
        }
    }

    std::fs::remove_file(&path).ok();
}

#[test]
fn test_mps_load_preserves_site_tensor_index_order() {
    let path = temp_path("mps_preserve_index_order");

    let site0 = Index::new_with_size(DynId(10), 2);
    let link = Index::new_with_size(DynId(11), 3);
    let site1 = Index::new_with_size(DynId(12), 2);
    let left = IdxTensor::from_dense(
        vec![link.clone(), site0.clone()],
        vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
    )
    .unwrap();
    let right = IdxTensor::from_dense(
        vec![site1.clone(), link.clone()],
        vec![6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
    )
    .unwrap();
    let mps = TensorTrain::new(vec![left, right]).unwrap();

    save_mps(&path, "mps", &mps).unwrap();
    let loaded = load_mps(&path, "mps").unwrap();

    assert_eq!(loaded.tensor(0).unwrap().indices(), &[link.clone(), site0]);
    assert_eq!(loaded.tensor(1).unwrap().indices(), &[site1, link]);

    std::fs::remove_file(&path).ok();
}

#[test]
fn test_append_mps_keeps_multiple_named_objects() {
    let path = temp_path("append_mps_multiple");
    std::fs::remove_file(&path).ok();
    let first = TensorTrain::new(vec![IdxTensor::from_dense(
        vec![DynIndex::new_dyn(2)],
        vec![1.0, 2.0],
    )
    .unwrap()])
    .unwrap();
    let second = TensorTrain::new(vec![IdxTensor::from_dense(
        vec![DynIndex::new_dyn(2)],
        vec![3.0, 4.0],
    )
    .unwrap()])
    .unwrap();

    append_mps(&path, "first", &first).unwrap();
    append_mps(&path, "second", &second).unwrap();

    assert_eq!(
        load_mps(&path, "first").unwrap().site_indices()[0][0].size(),
        2
    );
    assert_eq!(
        load_mps(&path, "second").unwrap().tensors()[0]
            .to_vec::<f64>()
            .unwrap(),
        vec![3.0, 4.0]
    );

    std::fs::remove_file(&path).ok();
}

#[test]
fn test_mps_ortho_roundtrip() {
    let path = temp_path("mps_ortho");
    let mps = make_test_mps();

    // Check that llim/rlim survive roundtrip
    let llim = mps.llim();
    let rlim = mps.rlim();

    save_mps(&path, "mps", &mps).unwrap();
    let loaded = load_mps(&path, "mps").unwrap();

    assert_eq!(loaded.llim(), llim);
    assert_eq!(loaded.rlim(), rlim);

    std::fs::remove_file(&path).ok();
}

#[test]
fn test_mps_canonical_form_roundtrip() {
    let path = temp_path("mps_canonical_form");
    let mut mps = make_test_mps();
    mps.orthogonalize_with(0, CanonicalForm::LU).unwrap();

    save_mps(&path, "mps", &mps).unwrap();
    let loaded = load_mps(&path, "mps").unwrap();

    assert_eq!(loaded.canonical_form(), Some(CanonicalForm::LU));
    assert_eq!(loaded.llim(), mps.llim());
    assert_eq!(loaded.rlim(), mps.rlim());

    std::fs::remove_file(&path).ok();
}

#[test]
fn mps_missing_canonical_form_ignores_many_unrelated_attributes() {
    let path = TempHdf5Path::new("mps_missing_canonical_form_many_attributes");
    save_mps(path.as_str(), "mps", &make_test_mps()).unwrap();
    {
        let file = File::open_rw(path.as_str()).unwrap();
        let group = file.group("mps").unwrap();
        for n in 0..64 {
            let name = format!("unrelated_{n}");
            group
                .new_attr::<i32>()
                .shape(())
                .create(name.as_str())
                .unwrap()
                .as_writer()
                .write_scalar(&n)
                .unwrap();
        }
    }

    let loaded = load_mps(path.as_str(), "mps").unwrap();
    assert_eq!(loaded.canonical_form(), None);
}

#[test]
fn mps_invalid_canonical_form_value_is_rejected_with_context() {
    let error = mps_error("mps_invalid_canonical_form_value", |group| {
        let attr = group
            .new_attr::<i32>()
            .shape(())
            .create("canonical_form")
            .unwrap();
        attr.as_writer().write_scalar(&999_i32).unwrap();
    });
    assert!(error.contains("canonical_form"), "{error}");
    assert!(error.contains("999"), "{error}");
}

#[test]
fn mps_invalid_canonical_form_type_is_rejected_with_context() {
    let error = mps_error("mps_invalid_canonical_form_type", |group| {
        let attr = group
            .new_attr::<VarLenUnicode>()
            .shape(())
            .create("canonical_form")
            .unwrap();
        attr.as_writer()
            .write_scalar(&VarLenUnicode::from_str("LU").unwrap())
            .unwrap();
    });
    assert!(error.contains("canonical_form"), "{error}");
    assert!(error.contains("read"), "{error}");
}

#[test]
fn mps_attribute_lookup_does_not_enumerate_attribute_names() {
    for (path, source) in [
        ("src/mps.rs", include_str!("../src/mps.rs")),
        ("src/backend.rs", include_str!("../src/backend.rs")),
    ] {
        assert!(
            !source.contains("attr_names("),
            "{path} must use constant-space attribute lookup"
        );
    }
}

#[test]
fn test_roundtrip_preserves_same_id_distinct_metadata_indices() -> anyhow::Result<()> {
    use tensor4all_core::{DynId, IdxTensor, Index, TagSet};
    use tensor4all_hdf5::{load_itensor, save_itensor};

    let tags_a = TagSet::from_str("Site,A")?;
    let tags_b = TagSet::from_str("Site,B")?;
    let i = Index::new_with_tags(DynId(7), 2, tags_a);
    let j = Index::new_with_tags(DynId(7), 3, tags_b).set_plev(1);
    assert_ne!(i, j);

    let tensor = IdxTensor::from_dense(
        vec![i.clone(), j.clone()],
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    )?;

    let dir = tempfile::tempdir()?;
    let path = dir.path().join("same_id_metadata.h5");
    let path = path.to_str().unwrap();

    save_itensor(path, "tensor", &tensor)?;
    let loaded = load_itensor(path, "tensor")?;

    assert_eq!(loaded.indices(), tensor.indices());
    assert_eq!(loaded.to_vec::<f64>()?, tensor.to_vec::<f64>()?);
    Ok(())
}

#[test]
fn test_type_mismatch_error() {
    // Write an ITensor, then try to load it as MPS → should get a clear error
    let path = temp_path("type_mismatch");
    let tensor = make_test_tensor_f64();
    save_itensor(&path, "obj", &tensor).unwrap();

    let err = load_mps(&path, "obj").unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("Expected HDF5 type 'MPS'"),
        "Expected type mismatch error, got: {}",
        msg
    );

    std::fs::remove_file(&path).ok();
}

use tensor4all_treetn::TreeTN;

/// A 3-node tree (root connected to two leaves) with known data.
fn make_test_treetn() -> TreeTN<IdxTensor, String> {
    let s_left = DynIndex::new_dyn(2);
    let s_root = DynIndex::new_dyn(3);
    let s_right = DynIndex::new_dyn(2);
    let b_left = DynIndex::new_dyn(4);
    let b_right = DynIndex::new_dyn(5);

    let left = IdxTensor::from_dense(vec![s_left, b_left.clone()], vec![1.0; 8]).unwrap();
    let root = IdxTensor::from_dense(vec![b_left, s_root, b_right.clone()], vec![2.0; 60]).unwrap();
    let right = IdxTensor::from_dense(vec![b_right, s_right], vec![3.0; 10]).unwrap();

    TreeTN::from_tensors(
        vec![left, root, right],
        vec!["left".to_string(), "root".to_string(), "right".to_string()],
    )
    .unwrap()
}

fn treetn_node_tensors(tn: &TreeTN<IdxTensor, String>) -> Vec<IdxTensor> {
    tn.node_indices()
        .iter()
        .map(|idx| tn.tensor(*idx).unwrap().clone())
        .collect()
}

#[test]
fn test_treetn_roundtrip() {
    let path = TempHdf5Path::new("treetn_roundtrip");
    let tn = make_test_treetn();

    save_treetn(path.as_str(), "tn", &tn).unwrap();
    let loaded = load_treetn::<String>(path.as_str(), "tn").unwrap();

    // Structural equality: same node count, same edges, same names in order.
    assert_eq!(loaded.node_count(), tn.node_count());
    assert_eq!(loaded.edge_count(), tn.edge_count());
    assert_eq!(loaded.node_names(), tn.node_names());

    // Numerical equality: each node tensor is identical (index identity and
    // data), so the reconstructed topology matches the original exactly.
    let orig = treetn_node_tensors(&tn);
    let reloaded = treetn_node_tensors(&loaded);
    assert_eq!(orig.len(), reloaded.len());
    for (a, b) in orig.iter().zip(&reloaded) {
        assert_eq!(a.indices(), b.indices());
        assert!(a.distance(b).unwrap() < 1e-15);
    }
}

/// 4-node star (centre `c`, three leaves, bond dimension 3) with
/// deterministic non-trivial data.
fn make_star_treetn() -> TreeTN<IdxTensor, String> {
    let bonds: Vec<DynIndex> = (0..3).map(|_| DynIndex::new_dyn(3)).collect();
    let s_c = DynIndex::new_dyn(2);
    let data = |n: usize| -> Vec<f64> { (0..n).map(|i| ((i * 7 + 3) % 11) as f64 - 5.0).collect() };

    let mut tensors = vec![IdxTensor::from_dense(
        vec![bonds[0].clone(), bonds[1].clone(), bonds[2].clone(), s_c],
        data(54),
    )
    .unwrap()];
    let mut names = vec!["c".to_string()];
    for (i, b) in bonds.iter().enumerate() {
        tensors.push(
            IdxTensor::from_dense(
                vec![b.clone(), DynIndex::new_dyn(2)],
                data(6 + i)[..6].to_vec(),
            )
            .unwrap(),
        );
        names.push(format!("leaf{i}"));
    }
    TreeTN::from_tensors(tensors, names).unwrap()
}

fn assert_treetn_bitwise_equal(a: &TreeTN<IdxTensor, String>, b: &TreeTN<IdxTensor, String>) {
    let (ta, tb) = (treetn_node_tensors(a), treetn_node_tensors(b));
    assert_eq!(ta.len(), tb.len());
    for (x, y) in ta.iter().zip(&tb) {
        assert_eq!(x.indices(), y.indices());
        assert_eq!(x.distance(y).unwrap(), 0.0);
    }
}

#[test]
fn test_treetn_canonical_roundtrip() {
    use tensor4all_treetn::CanonicalizationOptions;
    let path = TempHdf5Path::new("treetn_canonical_roundtrip");
    let tn = make_star_treetn()
        .canonicalize(["c".to_string()], CanonicalizationOptions::default())
        .unwrap();
    assert_eq!(tn.canonical_form(), Some(CanonicalForm::Unitary));

    save_treetn(path.as_str(), "tn", &tn).unwrap();
    let loaded = load_treetn::<String>(path.as_str(), "tn").unwrap();

    assert_eq!(loaded.canonical_region(), tn.canonical_region());
    assert_eq!(loaded.canonical_form(), Some(CanonicalForm::Unitary));
    assert_treetn_bitwise_equal(&tn, &loaded);

    // Canonicalizing to the saved region must be a no-op on the loaded tree.
    let again = loaded
        .canonicalize(["c".to_string()], CanonicalizationOptions::default())
        .unwrap();
    assert_treetn_bitwise_equal(&tn, &again);
}

#[test]
fn test_treetn_canonical_roundtrip_two_nodes_and_lu() {
    use tensor4all_treetn::CanonicalizationOptions;
    let path = TempHdf5Path::new("treetn_canonical_two_nodes");
    let (s0, s1, b) = (
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
    );
    let tn = TreeTN::<IdxTensor, String>::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0, b.clone()], vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            IdxTensor::from_dense(vec![b, s1], vec![5.0, 6.0, 7.0, 8.0]).unwrap(),
        ],
        vec!["a".to_string(), "b".to_string()],
    )
    .unwrap()
    .canonicalize(["a".to_string()], CanonicalizationOptions::default())
    .unwrap();
    save_treetn(path.as_str(), "tn", &tn).unwrap();
    let loaded = load_treetn::<String>(path.as_str(), "tn").unwrap();
    assert_eq!(loaded.canonical_region(), tn.canonical_region());
    assert_eq!(loaded.canonical_form(), Some(CanonicalForm::Unitary));

    // Non-default form and a two-node region are preserved too.
    let mut tn = make_test_treetn();
    tn.set_canonical_region(["left".to_string(), "root".to_string()])
        .unwrap();
    tn.set_canonical_form(Some(CanonicalForm::LU));
    save_treetn(path.as_str(), "tn_lu", &tn).unwrap();
    let loaded = load_treetn::<String>(path.as_str(), "tn_lu").unwrap();
    assert_eq!(loaded.canonical_region(), tn.canonical_region());
    assert_eq!(loaded.canonical_form(), Some(CanonicalForm::LU));
}

#[test]
fn test_treetn_without_canonical_attrs() {
    use tensor4all_treetn::CanonicalizationOptions;
    // A tree that was never canonicalized writes neither attribute.
    let path = TempHdf5Path::new("treetn_no_canonical");
    save_treetn(path.as_str(), "tn", &make_test_treetn()).unwrap();
    {
        let file = File::open(path.as_str()).unwrap();
        let group = file.group("tn").unwrap();
        assert!(group.attr("canonical_region").is_err());
        assert!(group.attr("canonical_form").is_err());
    }
    let loaded = load_treetn::<String>(path.as_str(), "tn").unwrap();
    assert!(loaded.canonical_region().is_empty());
    assert_eq!(loaded.canonical_form(), None);

    // A legacy file (canonical tree, attributes stripped) loads as before.
    let path = TempHdf5Path::new("treetn_stripped_canonical");
    let tn = make_star_treetn()
        .canonicalize(["c".to_string()], CanonicalizationOptions::default())
        .unwrap();
    save_treetn(path.as_str(), "tn", &tn).unwrap();
    {
        let file = File::open_rw(path.as_str()).unwrap();
        let group = file.group("tn").unwrap();
        group.delete_attr("canonical_region").unwrap();
        group.delete_attr("canonical_form").unwrap();
    }
    let loaded = load_treetn::<String>(path.as_str(), "tn").unwrap();
    assert!(loaded.canonical_region().is_empty());
    assert_eq!(loaded.canonical_form(), None);
    assert_treetn_bitwise_equal(&tn, &loaded);
}

#[test]
fn test_treetn_invalid_canonical_attrs_rejected() {
    use tensor4all_treetn::CanonicalizationOptions;
    let path = TempHdf5Path::new("treetn_invalid_canonical");
    let tn = make_star_treetn()
        .canonicalize(["c".to_string()], CanonicalizationOptions::default())
        .unwrap();
    save_treetn(path.as_str(), "tn", &tn).unwrap();

    {
        let file = File::open_rw(path.as_str()).unwrap();
        let group = file.group("tn").unwrap();
        group.delete_attr("canonical_form").unwrap();
        group
            .new_attr::<i32>()
            .shape(())
            .create("canonical_form")
            .unwrap()
            .as_writer()
            .write_scalar(&99)
            .unwrap();
    }
    let err = load_treetn::<String>(path.as_str(), "tn").unwrap_err();
    assert!(err.to_string().contains("canonical_form"), "{err}");

    {
        let file = File::open_rw(path.as_str()).unwrap();
        let group = file.group("tn").unwrap();
        group.delete_attr("canonical_form").unwrap();
        group.delete_attr("canonical_region").unwrap();
        group
            .new_attr::<VarLenUnicode>()
            .shape(1)
            .create("canonical_region")
            .unwrap()
            .as_writer()
            .write(&[VarLenUnicode::from_str("nope").unwrap()])
            .unwrap();
    }
    let err = load_treetn::<String>(path.as_str(), "tn").unwrap_err();
    assert!(format!("{err:#}").contains("canonical_region"), "{err:#}");
}

#[test]
fn test_treetn_append_multiple() {
    let path = TempHdf5Path::new("treetn_append");
    let tn = make_test_treetn();

    save_treetn(path.as_str(), "a", &tn).unwrap();
    append_treetn(path.as_str(), "b", &tn).unwrap();

    let a = load_treetn::<String>(path.as_str(), "a").unwrap();
    let b = load_treetn::<String>(path.as_str(), "b").unwrap();
    assert_eq!(a.node_count(), 3);
    assert_eq!(b.node_count(), 3);
    assert_eq!(a.node_names(), b.node_names());
}

#[test]
fn test_treetn_usize_node_names_roundtrip() {
    let path = TempHdf5Path::new("treetn_usize");
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let b01 = DynIndex::new_dyn(4);
    let t0 = IdxTensor::from_dense(vec![s0, b01.clone()], vec![1.0; 8]).unwrap();
    let t1 = IdxTensor::from_dense(vec![b01, s1], vec![1.0; 8]).unwrap();
    let tn = TreeTN::<IdxTensor, usize>::from_tensors(vec![t0, t1], vec![0, 1]).unwrap();

    save_treetn(path.as_str(), "tn", &tn).unwrap();
    let loaded = load_treetn::<usize>(path.as_str(), "tn").unwrap();
    assert_eq!(loaded.node_names(), vec![0, 1]);
    assert_eq!(loaded.edge_count(), 1);
}

#[test]
fn test_treetn_bad_node_name_parse_error() {
    // Save with String names, then request usize: parsing must fail loudly.
    let path = TempHdf5Path::new("treetn_bad_name");
    let tn = make_test_treetn();
    save_treetn(path.as_str(), "tn", &tn).unwrap();

    let err = load_treetn::<usize>(path.as_str(), "tn").unwrap_err();
    assert!(
        err.to_string().contains("Failed to parse TreeTN node name"),
        "Expected node-name parse error, got: {}",
        err
    );
}

#[test]
fn test_treetn_missing_child_group_error() {
    // Corrupt the file: remove a node group, then loading must fail with a
    // child-count mismatch rather than reading a partial tree.
    let path = temp_path("treetn_missing_child");
    save_treetn(&path, "tn", &make_test_treetn()).unwrap();

    {
        let file = File::open_rw(&path).unwrap();
        let group = file.group("tn").unwrap();
        group.unlink("node_3").unwrap();
    }

    let err = load_treetn::<String>(&path, "tn").unwrap_err();
    assert!(
        err.to_string().contains("declares 3 TreeTN children"),
        "Expected child-count mismatch error, got: {}",
        err
    );

    std::fs::remove_file(&path).ok();
}

/// Regression for #606: the HDF5 C library is not thread-safe and its OS
/// file locks can outlive H5Fclose, so concurrent crate calls used to fail
/// intermittently with `H5Fopen(): unable to lock file, errno = 35`.
/// The crate serializes every public call through one process-wide lock; the
/// test harness (`.cargo/config.toml` `[env]`) disables HDF5 file locking, as
/// the crate itself no longer touches the environment (#1386).
#[test]
fn concurrent_save_load_roundtrips() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().to_path_buf();

    let thread_count = 4;
    let iterations = 5;
    let handles: Vec<_> = (0..thread_count)
        .map(|t| {
            let path = path.clone();
            std::thread::spawn(move || {
                for i in 0..iterations {
                    let file = path.join(format!("thread{t}_iter{i}.h5"));
                    let file = file.to_str().unwrap();
                    let data: Vec<f64> = (0..4).map(|k| (t * 100 + i * 10 + k) as f64).collect();
                    let tensor = IdxTensor::from_dense(
                        vec![DynIndex::new_dyn(2), DynIndex::new_dyn(2)],
                        data.clone(),
                    )
                    .unwrap();

                    // save then immediately load the SAME path: the
                    // errno-35 window that serialization alone did not cover.
                    save_itensor(file, "t", &tensor).unwrap();
                    let loaded = load_itensor(file, "t").unwrap();
                    let roundtrip = loaded.to_vec::<f64>().unwrap();
                    assert_eq!(roundtrip, data, "thread {t} iteration {i} roundtrip");
                }
            })
        })
        .collect();

    for handle in handles {
        handle.join().unwrap();
    }
}

fn make_complex_treetn(scale: f64) -> tensor4all_treetn::TreeTN<IdxTensor, String> {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let b01 = DynIndex::new_dyn(2);
    let t0 = IdxTensor::from_dense(
        vec![s0, b01.clone()],
        vec![
            Complex64::new(1.0 * scale, 0.5 * scale),
            Complex64::new(2.0 * scale, -0.5 * scale),
            Complex64::new(3.0 * scale, 1.0 * scale),
            Complex64::new(4.0 * scale, -scale),
        ],
    )
    .unwrap();
    let t1 = IdxTensor::from_dense(
        vec![b01, s1],
        vec![
            Complex64::new(-scale, 0.25 * scale),
            Complex64::new(0.5 * scale, 1.5 * scale),
            Complex64::new(2.5 * scale, -0.75 * scale),
            Complex64::new(-3.0 * scale, 2.0 * scale),
        ],
    )
    .unwrap();
    tensor4all_treetn::TreeTN::from_tensors(
        vec![t0, t1],
        vec!["left".to_string(), "right".to_string()],
    )
    .unwrap()
}

#[test]
fn test_treetn_batch_empty_and_single() {
    let path = TempHdf5Path::new("treetn_batch_empty_single");

    append_treetns::<String>(path.as_str(), &[]).unwrap();
    let empty = load_treetns::<String>(path.as_str(), &[]).unwrap();
    assert!(empty.is_empty());

    let tn = make_test_treetn();
    append_treetns(path.as_str(), &[("only", &tn)]).unwrap();
    let loaded = load_treetns::<String>(path.as_str(), &["only"]).unwrap();
    assert_eq!(loaded.len(), 1);
    assert_treetn_bitwise_equal(&tn, &loaded[0]);
}

#[test]
fn test_treetn_batch_multi_f64_complex_and_nested_paths() {
    let path = TempHdf5Path::new("treetn_batch_multi");
    let tn_f64 = make_test_treetn();
    let tn_c1 = make_complex_treetn(1.0);
    let tn_c2 = make_complex_treetn(3.5);

    append_treetns(
        path.as_str(),
        &[
            ("group/f64", &tn_f64),
            ("group/c1", &tn_c1),
            ("deep/nested/c2", &tn_c2),
        ],
    )
    .unwrap();

    // Load in a different order to verify exact output ordering matches `names`.
    let loaded =
        load_treetns::<String>(path.as_str(), &["deep/nested/c2", "group/f64", "group/c1"])
            .unwrap();
    assert_eq!(loaded.len(), 3);
    assert_eq!(loaded[0].node_names(), tn_c2.node_names());
    assert_treetn_bitwise_equal(&tn_f64, &loaded[1]);
    assert_eq!(loaded[2].node_names(), tn_c1.node_names());

    let orig_c2_left = tn_c2
        .tensor(tn_c2.node_index(&"left".to_string()).unwrap())
        .unwrap();
    let load_c2_left = loaded[0]
        .tensor(loaded[0].node_index(&"left".to_string()).unwrap())
        .unwrap();
    assert_eq!(
        load_c2_left.to_vec::<Complex64>().unwrap(),
        orig_c2_left.to_vec::<Complex64>().unwrap()
    );

    let orig_c1_right = tn_c1
        .tensor(tn_c1.node_index(&"right".to_string()).unwrap())
        .unwrap();
    let load_c1_right = loaded[2]
        .tensor(loaded[2].node_index(&"right".to_string()).unwrap())
        .unwrap();
    assert_eq!(
        load_c1_right.to_vec::<Complex64>().unwrap(),
        orig_c1_right.to_vec::<Complex64>().unwrap()
    );
}

#[test]
fn test_treetn_batch_interoperability() {
    let path = TempHdf5Path::new("treetn_batch_interop");
    let tn_a = make_test_treetn();
    let tn_b = make_complex_treetn(2.0);

    // Written via append_treetns, read via single load_treetn.
    append_treetns(path.as_str(), &[("batch_a", &tn_a), ("batch_b", &tn_b)]).unwrap();
    let single_a = load_treetn::<String>(path.as_str(), "batch_a").unwrap();
    let single_b = load_treetn::<String>(path.as_str(), "batch_b").unwrap();
    assert_treetn_bitwise_equal(&tn_a, &single_a);
    assert_eq!(single_b.node_names(), tn_b.node_names());

    // Written via single append_treetn, read via batch load_treetns.
    append_treetn(path.as_str(), "single_c", &tn_a).unwrap();
    let batch = load_treetns::<String>(path.as_str(), &["single_c", "batch_b"]).unwrap();
    assert_eq!(batch.len(), 2);
    assert_treetn_bitwise_equal(&tn_a, &batch[0]);
    assert_eq!(batch[1].node_names(), tn_b.node_names());
}

#[test]
fn test_treetn_batch_errors() {
    let path = TempHdf5Path::new("treetn_batch_errors");
    let tn = make_test_treetn();

    // Missing file (both non-empty and empty `names`).
    assert!(load_treetns::<String>(path.as_str(), &["a"]).is_err());
    assert!(load_treetns::<String>(path.as_str(), &[]).is_err());

    // Empty or root paths rejected before creating the file.
    for bad in ["", "/", ".", "///./"] {
        assert!(append_treetns(path.as_str(), &[(bad, &tn)]).is_err());
        assert!(!std::path::Path::new(path.as_str()).exists());
    }

    // Duplicate group name within one call (exact and normalized) rejected with zero partial write.
    assert!(append_treetns(path.as_str(), &[("dup", &tn), ("dup", &tn)]).is_err());
    assert!(!std::path::Path::new(path.as_str()).exists());
    assert!(append_treetns(path.as_str(), &[("dup/", &tn), ("/dup", &tn)]).is_err());
    assert!(!std::path::Path::new(path.as_str()).exists());

    // Prefix-overlapping paths in the same batch (both orders) rejected with zero partial write.
    assert!(append_treetns(path.as_str(), &[("p", &tn), ("p/child", &tn)]).is_err());
    assert!(!std::path::Path::new(path.as_str()).exists());
    assert!(append_treetns(path.as_str(), &[("p/child", &tn), ("p", &tn)]).is_err());
    assert!(!std::path::Path::new(path.as_str()).exists());

    // Write a valid initial tree at "p".
    append_treetns(path.as_str(), &[("p", &tn)]).unwrap();

    // Mid-batch collision against an existing group must fail with zero partial writes.
    assert!(append_treetns(path.as_str(), &[("fresh", &tn), ("p", &tn)]).is_err());
    assert!(load_treetn::<String>(path.as_str(), "fresh").is_err());

    // Nesting under an existing serialized TreeTN group must fail without corrupting "p".
    assert!(append_treetns(path.as_str(), &[("p/child", &tn)]).is_err());
    let reloaded_p = load_treetn::<String>(path.as_str(), "p").unwrap();
    assert_treetn_bitwise_equal(&tn, &reloaded_p);

    // Missing group name in an existing file.
    assert!(load_treetns::<String>(path.as_str(), &["p", "nonexistent"]).is_err());
}
