//! On-disk layout of a packed `TreeTN` batch, and what the loader says about
//! files that break it. Every case edits a valid file through the link-time
//! binding, so this file needs the `link` backend.

use hdf5_metno::types::VarLenUnicode;
use hdf5_metno::{File, Group, H5Type};
use num_complex::Complex64;
use std::str::FromStr;
use tensor4all_core::index::DynIndex;
use tensor4all_core::IdxTensor;
use tensor4all_hdf5::{append_packed_treetns, load_packed_treetns};
use tensor4all_treetn::TreeTN;

const DATASETS: [&str; 16] = [
    "data",
    "index_dims",
    "index_ids",
    "index_prime_levels",
    "index_tags",
    "leg_indices",
    "node_data_offsets",
    "node_in_canonical_region",
    "node_leg_offsets",
    "node_names",
    "node_scalar_types",
    "string_bytes",
    "string_offsets",
    "tree_canonical_forms",
    "tree_names",
    "tree_node_offsets",
];

/// Trees "a" (nodes "l", "r" joined by a bond of dimension 2) and "b" (one
/// `Complex64` node "z" of dimension 2).
///
/// Strings in the order of first use: "a", "l", "" (no tags), "r", "b", "z".
/// Values per node: 6 = 3 * 2, 2 = 2 * 1, 4 = two complex numbers.
fn write_valid_batch(path: &str) {
    let bond = DynIndex::new_dyn(2);
    let a = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(
                vec![DynIndex::new_dyn(3), bond.clone()],
                vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            )
            .unwrap(),
            IdxTensor::from_dense(vec![bond, DynIndex::new_dyn(1)], vec![7.0, 8.0]).unwrap(),
        ],
        vec!["l".to_string(), "r".to_string()],
    )
    .unwrap();
    let z = IdxTensor::from_dense(
        vec![DynIndex::new_dyn(2)],
        vec![Complex64::new(9.0, 10.0), Complex64::new(11.0, 12.0)],
    )
    .unwrap();
    let b = TreeTN::from_tensors(vec![z], vec!["z".to_string()]).unwrap();
    append_packed_treetns(path, "batch", &[("a", &a), ("b", &b)]).unwrap();
}

fn in_valid_batch<R>(edit: impl FnOnce(&Group) -> R) -> (tempfile::TempDir, String, R) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("batch.h5").to_str().unwrap().to_string();
    write_valid_batch(&path);
    let result = {
        let file = File::open_rw(&path).unwrap();
        edit(&file.group("batch").unwrap())
    };
    (dir, path, result)
}

/// Message of the error that loading an edited batch returns.
fn error_after(edit: impl FnOnce(&Group)) -> String {
    let (_dir, path, ()) = in_valid_batch(edit);
    load_packed_treetns::<String>(&path, "batch", None)
        .unwrap_err()
        .to_string()
}

fn replace<T: H5Type>(group: &Group, name: &str, values: &[T]) {
    group.unlink(name).unwrap();
    let dataset = group
        .new_dataset::<T>()
        .shape([values.len()])
        .create(name)
        .unwrap();
    if !values.is_empty() {
        dataset.as_writer().write_raw(values).unwrap();
    }
}

fn read<T: H5Type>(group: &Group, name: &str) -> Vec<T> {
    group.dataset(name).unwrap().read_raw().unwrap()
}

fn replace_version(group: &Group, version: i64) {
    group.delete_attr("version").unwrap();
    let attr = group.new_attr::<i64>().shape(()).create("version").unwrap();
    attr.as_writer().write_scalar(&version).unwrap();
}

#[test]
fn a_batch_is_one_group_of_sixteen_flat_datasets() {
    let (_dir, _path, ()) = in_valid_batch(|group| {
        let mut members = group.member_names().unwrap();
        members.sort();
        assert_eq!(members, DATASETS);
        let mut attributes = group.attr_names().unwrap();
        attributes.sort();
        assert_eq!(attributes, ["type", "version"]);

        assert_eq!(read::<u8>(group, "string_bytes"), b"alrbz");
        assert_eq!(read::<u64>(group, "string_offsets"), [0, 1, 2, 2, 3, 4, 5]);
        assert_eq!(read::<u64>(group, "tree_names"), [0, 4]);
        assert_eq!(read::<u64>(group, "tree_node_offsets"), [0, 2, 3]);
        assert_eq!(read::<i32>(group, "tree_canonical_forms"), [-1, -1]);
        assert_eq!(read::<u64>(group, "node_names"), [1, 3, 5]);
        assert_eq!(read::<u8>(group, "node_scalar_types"), [0, 0, 1]);
        assert_eq!(read::<u8>(group, "node_in_canonical_region"), [0, 0, 0]);
        assert_eq!(read::<u64>(group, "node_leg_offsets"), [0, 2, 4, 5]);
        assert_eq!(read::<u64>(group, "node_data_offsets"), [0, 6, 8, 12]);
        // The bond, row 1, is stored once and used by both of its nodes.
        assert_eq!(read::<u64>(group, "leg_indices"), [0, 1, 1, 2, 3]);
        assert_eq!(read::<u64>(group, "index_dims"), [3, 2, 1, 2]);
        assert_eq!(read::<i64>(group, "index_prime_levels"), [0; 4]);
        assert_eq!(read::<u64>(group, "index_tags"), [2; 4]);
        assert_eq!(read::<u64>(group, "index_ids").len(), 4);
        let expected: Vec<f64> = (1..=12).map(f64::from).collect();
        assert_eq!(read::<f64>(group, "data"), expected);
    });
}

#[test]
fn an_unknown_type_or_version_is_refused() {
    for version in [i64::MIN, 0, 2, i64::MAX] {
        let error = error_after(|group| replace_version(group, version));
        assert!(error.contains("version"), "{error}");
        assert!(error.contains(&version.to_string()), "{error}");
    }
    // `error_after` itself asserts that a batch without a version is refused;
    // the text is the HDF5 library's own.
    error_after(|group| group.delete_attr("version").unwrap());
    let error = error_after(|group| {
        group.delete_attr("type").unwrap();
        let attr = group
            .new_attr::<VarLenUnicode>()
            .shape(())
            .create("type")
            .unwrap();
        attr.as_writer()
            .write_scalar(&VarLenUnicode::from_str("Unknown").unwrap())
            .unwrap();
    });
    assert!(error.contains("found 'Unknown'"), "{error}");
}

#[test]
fn a_missing_dataset_is_named() {
    for name in DATASETS {
        let error = error_after(|group| group.unlink(name).unwrap());
        assert!(error.contains(&format!("{name:?}")), "{name}: {error}");
        assert!(error.contains("missing"), "{name}: {error}");
    }
}

#[test]
fn a_dataset_of_another_kind_is_refused() {
    let error = error_after(|group| replace(group, "node_names", &[1_i64, 3, 5]));
    assert!(error.contains("\"node_names\""), "{error}");
    assert!(error.contains("element type"), "{error}");
    let error = error_after(|group| replace(group, "data", &[0.0_f32; 12]));
    assert!(error.contains("\"data\""), "{error}");
    assert!(error.contains("element type"), "{error}");

    let error = error_after(|group| {
        group.unlink("data").unwrap();
        group
            .new_dataset::<f64>()
            .shape([3, 4])
            .create("data")
            .unwrap();
    });
    assert!(error.contains("one-dimensional"), "{error}");
    let error = error_after(|group| {
        group.unlink("tree_names").unwrap();
        group
            .new_dataset::<u64>()
            .shape(())
            .create("tree_names")
            .unwrap();
    });
    assert!(error.contains("one-dimensional"), "{error}");
    let error = error_after(|group| {
        group.unlink("index_ids").unwrap();
        group.create_group("index_ids").unwrap();
    });
    assert!(error.contains("\"index_ids\""), "{error}");
}

/// The declared length alone would ask for 8 TiB. Nothing is written, so the
/// file stays small and the loader must refuse before it allocates.
#[test]
fn a_length_the_file_does_not_hold_is_refused_before_allocation() {
    const DECLARED: usize = 1 << 40;
    for name in ["string_offsets", "tree_names", "leg_indices"] {
        let error = error_after(|group| {
            group.unlink(name).unwrap();
            group
                .new_dataset::<u64>()
                .shape([DECLARED])
                .create(name)
                .unwrap();
        });
        assert!(error.contains(&format!("{name:?}")), "{error}");
        assert!(error.contains(&DECLARED.to_string()), "{error}");
    }
    let error = error_after(|group| {
        group.unlink("data").unwrap();
        group
            .new_dataset::<f64>()
            .shape([DECLARED])
            .create("data")
            .unwrap();
    });
    assert!(error.contains("\"data\""), "{error}");
    assert!(error.contains(&DECLARED.to_string()), "{error}");
}

#[test]
fn offsets_that_do_not_partition_their_table_are_refused() {
    // Valid: strings [0,1,2,2,3,4,5], trees [0,2,3], legs [0,2,4,5],
    // data [0,6,8,12]. Row counts stay valid, so only the values are at fault.
    let cases: [(&str, &[u64]); 10] = [
        ("string_offsets", &[0, 1, 2, 2, 3, 4, 6]),
        ("string_offsets", &[1, 1, 2, 2, 3, 4, 5]),
        ("tree_node_offsets", &[0, 2, u64::MAX]),
        ("tree_node_offsets", &[0, 4, 3]),
        ("tree_node_offsets", &[1, 2, 3]),
        ("node_leg_offsets", &[0, 2, 4, 6]),
        ("node_leg_offsets", &[0, 5, 4, 5]),
        ("node_data_offsets", &[0, 6, 8, 13]),
        ("node_data_offsets", &[0, 6, 8, 11]),
        ("node_data_offsets", &[0, u64::MAX, 8, 12]),
    ];
    for (name, offsets) in cases {
        let error = error_after(|group| replace(group, name, offsets));
        assert!(error.contains(&format!("{name:?}")), "{offsets:?}: {error}");
        assert!(error.contains("offset"), "{offsets:?}: {error}");
    }
    let error = error_after(|group| replace::<u64>(group, "string_offsets", &[]));
    assert!(error.contains("\"string_offsets\""), "{error}");
}

#[test]
fn rows_outside_the_target_table_are_refused() {
    let cases: [(&str, &[u64]); 5] = [
        ("tree_names", &[0, 6]),
        ("node_names", &[1, 3, u64::MAX]),
        ("index_tags", &[2, 2, 2, 6]),
        ("leg_indices", &[0, 1, 1, 2, 4]),
        ("leg_indices", &[u64::MAX, 1, 1, 2, 3]),
    ];
    for (name, rows) in cases {
        let error = error_after(|group| replace(group, name, rows));
        assert!(error.contains(&format!("{name:?}")), "{rows:?}: {error}");
        assert!(error.contains("row"), "{rows:?}: {error}");
    }
}

#[test]
fn columns_of_one_table_must_have_equal_lengths() {
    let error = error_after(|group| replace(group, "tree_canonical_forms", &[-1_i32]));
    assert!(error.contains("\"tree_canonical_forms\""), "{error}");
    for name in ["node_scalar_types", "node_in_canonical_region"] {
        let error = error_after(|group| replace(group, name, &[0_u8; 4]));
        assert!(error.contains(&format!("{name:?}")), "{error}");
    }
    for name in ["index_dims", "index_tags"] {
        let error = error_after(|group| replace(group, name, &[1_u64; 3]));
        assert!(error.contains(&format!("{name:?}")), "{error}");
    }
    let error = error_after(|group| replace(group, "index_prime_levels", &[0_i64; 5]));
    assert!(error.contains("\"index_prime_levels\""), "{error}");
    for name in ["tree_node_offsets", "node_leg_offsets", "node_data_offsets"] {
        let error = error_after(|group| replace(group, name, &[0_u64]));
        assert!(error.contains(&format!("{name:?}")), "{error}");
    }
}

#[test]
fn a_shape_that_does_not_match_the_stored_values_is_refused() {
    // Node "l" is 3 x 2 = 6 values; the offsets still partition the payload.
    let error = error_after(|group| replace(group, "node_data_offsets", &[0_u64, 5, 8, 12]));
    assert!(error.contains("node \"l\""), "{error}");
    assert!(error.contains("stores 5 values"), "{error}");
    assert!(error.contains("needs 6"), "{error}");
    // A Complex64 node needs two stored numbers per element.
    let error = error_after(|group| replace(group, "node_scalar_types", &[0_u8, 0, 0]));
    assert!(error.contains("node \"z\""), "{error}");
    assert!(error.contains("needs 2"), "{error}");
    // Dimension products that overflow, alone or by the factor 2 for complex.
    for dims in [[1_u64 << 40, 1 << 40, 1, 2], [3, 2, 1, 1 << 63]] {
        let error = error_after(|group| replace(group, "index_dims", &dims));
        assert!(error.contains("overflow"), "{dims:?}: {error}");
    }
}

#[test]
fn undefined_codes_are_refused() {
    let error = error_after(|group| replace(group, "node_scalar_types", &[0_u8, 7, 1]));
    assert!(error.contains("\"node_scalar_types\""), "{error}");
    assert!(error.contains('7'), "{error}");
    let error = error_after(|group| replace(group, "node_in_canonical_region", &[0_u8, 2, 0]));
    assert!(error.contains("\"node_in_canonical_region\""), "{error}");
    for form in [-2_i32, 3] {
        let error = error_after(|group| replace(group, "tree_canonical_forms", &[-1, form]));
        assert!(error.contains("\"tree_canonical_forms\""), "{error}");
        assert!(error.contains(&form.to_string()), "{error}");
    }
}

#[test]
fn invalid_strings_are_refused() {
    let error = error_after(|group| replace(group, "string_bytes", b"al\xffbz"));
    assert!(error.contains("UTF-8"), "{error}");
    let error = error_after(|group| replace(group, "tree_names", &[0_u64, 0]));
    assert!(error.contains("twice"), "{error}");
}

#[test]
fn legs_that_do_not_form_a_tree_are_refused() {
    let error = error_after(|group| replace(group, "leg_indices", &[0_u64, 1, 0, 2, 3]));
    // Node "r" now has shape 3 x 1 but still stores 2 values.
    assert!(error.contains("node \"r\""), "{error}");
    let error = error_after(|group| {
        // Same shapes, but the two nodes of "a" no longer share an index.
        replace(group, "leg_indices", &[0_u64, 1, 3, 2, 3]);
    });
    assert!(error.contains("tree \"a\""), "{error}");
}
