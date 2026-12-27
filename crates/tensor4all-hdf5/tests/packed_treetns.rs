//! Round trips of the packed `TreeTN` layout through the public API only, so
//! this file runs with both HDF5 backends (`link` and `runtime-loading`).

use num_complex::Complex64;
use std::fmt::Debug;
use std::hash::Hash;
use tensor4all_core::index::{DynId, DynIndex, TagSet};
use tensor4all_core::tagset::TagSetLike;
use tensor4all_core::IdxTensor;
use tensor4all_hdf5::{
    append_itensor, append_packed_treetns, append_treetn, append_treetns, load_itensor,
    load_packed_treetns, load_treetn, load_treetns, save_itensor,
};
use tensor4all_treetn::{CanonicalForm, TreeTN};

type Tree = TreeTN<IdxTensor, String>;

/// One tensor as stored: index (id, dimension, prime level, tags) in leg
/// order, then the bits of every value. `DynIndex` equality ignores the
/// dimension and `f64` equality ignores the sign of zero, so neither is used.
#[derive(Debug, PartialEq)]
struct TensorRecord {
    indices: Vec<(u64, usize, i64, Vec<String>)>,
    is_complex: bool,
    value_bits: Vec<u64>,
}

fn tensor_record(tensor: &IdxTensor) -> TensorRecord {
    let value_bits = if tensor.is_complex() {
        tensor
            .to_vec::<Complex64>()
            .unwrap()
            .iter()
            .flat_map(|value| [value.re.to_bits(), value.im.to_bits()])
            .collect()
    } else {
        tensor
            .to_vec::<f64>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect()
    };
    TensorRecord {
        indices: tensor
            .indices()
            .iter()
            .map(|index| {
                let tags = TagSetLike::iter(index.tags()).collect();
                (index.id.value(), index.dim, index.plev, tags)
            })
            .collect(),
        is_complex: tensor.is_complex(),
        value_bits,
    }
}

fn assert_same_tree<V>(actual: &TreeTN<IdxTensor, V>, expected: &TreeTN<IdxTensor, V>)
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    let records = |tree: &TreeTN<IdxTensor, V>| -> Vec<TensorRecord> {
        tree.node_indices()
            .into_iter()
            .map(|node| tensor_record(tree.tensor(node).unwrap()))
            .collect()
    };
    assert_eq!(actual.node_names(), expected.node_names());
    assert_eq!(records(actual), records(expected));
    assert_eq!(actual.edge_count(), expected.edge_count());
    assert_eq!(actual.canonical_region(), expected.canonical_region());
    assert_eq!(actual.canonical_form(), expected.canonical_form());
}

/// Two-node tree with the given bond index and first node values `values`.
fn two_node_tree(bond: DynIndex, values: Vec<f64>) -> Tree {
    let left = IdxTensor::from_dense(
        vec![DynIndex::new_dyn(values.len() / bond.dim), bond.clone()],
        values,
    )
    .unwrap();
    let right_len = 3 * bond.dim;
    let right = IdxTensor::from_dense(
        vec![bond, DynIndex::new_dyn(3)],
        (0..right_len).map(|k| 0.5 - k as f64).collect(),
    )
    .unwrap();
    TreeTN::from_tensors(
        vec![left, right],
        vec!["left".to_string(), "right".to_string()],
    )
    .unwrap()
}

fn real_tree() -> Tree {
    two_node_tree(DynIndex::new_dyn(2), vec![1.0, 2.0, 3.0, 4.0])
}

/// Star with an `f64` centre and one `Complex64` leaf: both scalar types in
/// one tree.
fn mixed_tree() -> Tree {
    let (bond_a, bond_b) = (DynIndex::new_dyn(2), DynIndex::new_dyn(1));
    let centre =
        IdxTensor::from_dense(vec![bond_a.clone(), bond_b.clone()], vec![1.5, -2.5]).unwrap();
    let complex_leaf = IdxTensor::from_dense(
        vec![DynIndex::new_dyn(1), bond_a],
        vec![Complex64::new(1.0, -0.5), Complex64::new(0.25, 4.0)],
    )
    .unwrap();
    let real_leaf =
        IdxTensor::from_dense(vec![bond_b, DynIndex::new_dyn(2)], vec![7.0, 8.0]).unwrap();
    TreeTN::from_tensors(
        vec![centre, complex_leaf, real_leaf],
        vec!["c".to_string(), "z".to_string(), "x".to_string()],
    )
    .unwrap()
}

/// A path in a fresh temporary directory; the directory lives as long as the
/// returned guard.
fn fresh_path() -> (tempfile::TempDir, String) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("packed.h5").to_str().unwrap().to_string();
    (dir, path)
}

/// Write `entries` as one packed batch, load all of it, compare every tree.
fn assert_roundtrip(entries: &[(&str, &Tree)]) {
    let (_dir, path) = fresh_path();
    append_packed_treetns(&path, "batch", entries).unwrap();
    let loaded = load_packed_treetns::<String>(&path, "batch", None).unwrap();
    assert_eq!(loaded.len(), entries.len());
    for ((loaded_name, loaded_tree), (name, tree)) in loaded.iter().zip(entries) {
        assert_eq!(loaded_name, name);
        assert_same_tree(loaded_tree, tree);
    }
}

#[test]
fn f64_and_complex64_trees_round_trip_in_one_batch() {
    let (real, mixed) = (real_tree(), mixed_tree());
    assert_roundtrip(&[("real", &real), ("mixed", &mixed), ("real again", &real)]);
}

#[test]
fn special_float_values_keep_their_bits() {
    let payload_nan = f64::from_bits(0x7ff8_0000_dead_beef);
    let tree = two_node_tree(
        DynIndex::new_dyn(2),
        vec![
            -0.0,
            payload_nan,
            f64::NEG_INFINITY,
            f64::MIN_POSITIVE / 4.0,
        ],
    );
    assert_roundtrip(&[("special", &tree)]);
}

#[test]
fn index_metadata_round_trips() {
    // Same id everywhere: the indices differ only by prime level or tags.
    let id = DynId(u64::MAX);
    let plain = DynIndex::new_with_size(id, 2);
    let primed = plain.set_plev(-3);
    let tagged = DynIndex::new_with_tags(id, 2, TagSet::from_str("Site,n=1").unwrap());
    // A tag may hold spaces and non-ASCII text.
    let spaced = DynIndex::new_with_tags(id, 1, TagSet::from_tags(&["left lead", "ω"]).unwrap());
    let tensor = IdxTensor::from_dense(
        vec![tagged, spaced, plain, primed],
        (0..8).map(f64::from).collect(),
    )
    .unwrap();
    let tree = TreeTN::from_tensors(vec![tensor], vec!["only".to_string()]).unwrap();
    assert_roundtrip(&[("metadata", &tree)]);
}

#[test]
fn trees_sharing_an_index_with_different_dimensions_keep_both() {
    // `DynIndex` equality ignores the dimension, so these two bonds are equal.
    let id = DynId(7);
    let narrow = two_node_tree(DynIndex::new_with_size(id, 1), vec![1.0, 2.0]);
    let wide = two_node_tree(DynIndex::new_with_size(id, 2), vec![1.0, 2.0, 3.0, 4.0]);
    assert_roundtrip(&[("narrow", &narrow), ("wide", &wide)]);
}

#[test]
fn canonical_state_round_trips() {
    let mut two_centres = mixed_tree();
    two_centres
        .set_canonical_region(["c".to_string(), "x".to_string()])
        .unwrap();
    two_centres.set_canonical_form(Some(CanonicalForm::LU));
    let mut form_only = real_tree();
    form_only.set_canonical_form(Some(CanonicalForm::CI));
    let mut region_only = real_tree();
    region_only
        .set_canonical_region(["right".to_string()])
        .unwrap();
    let mut unitary = real_tree();
    unitary.set_canonical_form(Some(CanonicalForm::Unitary));
    assert_roundtrip(&[
        ("two centres", &two_centres),
        ("form only", &form_only),
        ("region only", &region_only),
        ("unitary", &unitary),
        ("neither", &real_tree()),
    ]);
}

#[test]
fn scalars_empty_trees_and_an_empty_batch_round_trip() {
    let real_scalar = IdxTensor::from_dense(vec![], vec![-4.5]).unwrap();
    let real_scalar = TreeTN::from_tensors(vec![real_scalar], vec!["s".to_string()]).unwrap();
    let complex_scalar = IdxTensor::from_dense(vec![], vec![Complex64::new(1.0, 2.0)]).unwrap();
    let complex_scalar = TreeTN::from_tensors(vec![complex_scalar], vec!["s".to_string()]).unwrap();
    let empty: Tree = TreeTN::from_tensors(vec![], vec![]).unwrap();

    assert_roundtrip(&[
        ("before", &empty),
        ("real", &real_scalar),
        ("between", &empty),
        ("complex", &complex_scalar),
        ("after", &empty),
    ]);
    assert_roundtrip(&[("only an empty tree", &empty)]);
    assert_roundtrip(&[]);
}

#[test]
fn tree_and_node_names_are_free_text() {
    let tensor = IdxTensor::from_dense(vec![], vec![1.0]).unwrap();
    let node = |name: &str| -> Tree {
        TreeTN::from_tensors(vec![tensor.clone()], vec![name.to_string()]).unwrap()
    };
    let (empty_name, nul_name, unicode_name) = (node(""), node("a\0b"), node("Σ<"));
    assert_roundtrip(&[
        ("", &empty_name),
        ("a/b/../c", &nul_name),
        ("k=π/2", &unicode_name),
    ]);
}

#[test]
fn integer_node_names_round_trip() {
    let (_dir, path) = fresh_path();
    let bond = DynIndex::new_dyn(2);
    let tree = TreeTN::<IdxTensor, usize>::from_tensors(
        vec![
            IdxTensor::from_dense(vec![bond.clone()], vec![1.0, 2.0]).unwrap(),
            IdxTensor::from_dense(vec![bond], vec![3.0, 4.0]).unwrap(),
        ],
        vec![10, 2],
    )
    .unwrap();
    append_packed_treetns(&path, "batch", &[("t", &tree)]).unwrap();

    let loaded = load_packed_treetns::<usize>(&path, "batch", None).unwrap();
    assert_same_tree(&loaded[0].1, &tree);

    append_packed_treetns(&path, "strings", &[("t", &real_tree())]).unwrap();
    let error = load_packed_treetns::<usize>(&path, "strings", None).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Failed to parse TreeTN node name \"left\""),
        "{error}"
    );
}

#[test]
fn a_chosen_subset_loads_in_the_requested_order() {
    let (_dir, path) = fresh_path();
    let trees: Vec<Tree> = (0..5)
        .map(|k| two_node_tree(DynIndex::new_dyn(1), vec![f64::from(k); 2]))
        .collect();
    let names: Vec<String> = (0..5).map(|k| format!("t{k}")).collect();
    let entries: Vec<(&str, &Tree)> = names.iter().map(String::as_str).zip(&trees).collect();
    append_packed_treetns(&path, "batch", &entries).unwrap();

    let loaded = load_packed_treetns::<String>(&path, "batch", Some(&["t3", "t0", "t3"])).unwrap();
    let loaded_names: Vec<&str> = loaded.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(loaded_names, ["t3", "t0", "t3"]);
    assert_same_tree(&loaded[0].1, &trees[3]);
    assert_same_tree(&loaded[1].1, &trees[0]);
    assert_same_tree(&loaded[2].1, &trees[3]);

    let none = load_packed_treetns::<String>(&path, "batch", Some(&[])).unwrap();
    assert!(none.is_empty());

    let error = load_packed_treetns::<String>(&path, "batch", Some(&["t0", "t9"])).unwrap_err();
    assert!(error.to_string().contains("\"t9\""), "{error}");
}

#[test]
fn batches_live_beside_other_objects_in_one_file() {
    let (_dir, path) = fresh_path();
    let (real, mixed) = (real_tree(), mixed_tree());
    let tensor = IdxTensor::from_dense(vec![DynIndex::new_dyn(2)], vec![1.0, 2.0]).unwrap();

    save_itensor(&path, "tensor", &tensor).unwrap();
    append_treetns(&path, &[("function/v1/a", &real)]).unwrap();
    append_packed_treetns(&path, "function/packed", &[("a", &real), ("b", &mixed)]).unwrap();
    append_packed_treetns(&path, "/other/packed/", &[("a", &mixed)]).unwrap();
    append_treetn(&path, "late", &mixed).unwrap();
    append_itensor(&path, "late tensor", &tensor).unwrap();

    let first = load_packed_treetns::<String>(&path, "function/packed", None).unwrap();
    assert_eq!(first.len(), 2);
    assert_same_tree(&first[0].1, &real);
    assert_same_tree(&first[1].1, &mixed);
    let second = load_packed_treetns::<String>(&path, "other/packed", None).unwrap();
    assert_eq!(second.len(), 1);
    assert_same_tree(&second[0].1, &mixed);

    let v1 = load_treetns::<String>(&path, &["function/v1/a", "late"]).unwrap();
    assert_same_tree(&v1[0], &real);
    assert_same_tree(&v1[1], &mixed);
    for name in ["tensor", "late tensor"] {
        let loaded = load_itensor(&path, name).unwrap();
        assert_eq!(tensor_record(&loaded), tensor_record(&tensor), "{name}");
    }
}

#[test]
fn each_loader_names_the_layout_it_refuses() {
    let (_dir, path) = fresh_path();
    let tree = real_tree();
    append_treetn(&path, "single", &tree).unwrap();
    append_packed_treetns(&path, "packed", &[("t", &tree)]).unwrap();

    let error = load_treetn::<String>(&path, "packed").unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Expected HDF5 type 'TreeTN', found 'PackedTreeTNs'"),
        "{error}"
    );
    let error = load_packed_treetns::<String>(&path, "single", None).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Expected HDF5 type 'PackedTreeTNs', found 'TreeTN'"),
        "{error}"
    );
}

#[test]
fn refused_input_leaves_no_file_behind() {
    let (_dir, path) = fresh_path();
    let tree = real_tree();
    let narrow = IdxTensor::from_dense(vec![DynIndex::new_dyn(1)], vec![1.0_f32]).unwrap();
    let narrow = TreeTN::from_tensors(vec![narrow], vec!["f32".to_string()]).unwrap();

    let error = append_packed_treetns(&path, "batch", &[("t", &tree), ("t", &tree)]).unwrap_err();
    assert!(error.to_string().contains("duplicate"), "{error}");
    let error = append_packed_treetns(&path, "batch", &[("t", &tree), ("n", &narrow)]).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Unsupported storage type for HDF5 serialization"),
        "{error}"
    );
    for root_or_parent in ["", "/", ".", "a/../b"] {
        assert!(append_packed_treetns(&path, root_or_parent, &[("t", &tree)]).is_err());
    }
    // A lone empty tag would be stored as the same text as no tag at all.
    let empty_tag = DynIndex::new_with_tags(DynId(1), 1, TagSet::from_tags(&[""]).unwrap());
    let empty_tag = IdxTensor::from_dense(vec![empty_tag], vec![1.0]).unwrap();
    let empty_tag = TreeTN::from_tensors(vec![empty_tag], vec!["t".to_string()]).unwrap();
    let error = append_packed_treetns(&path, "batch", &[("t", &empty_tag)]).unwrap_err();
    assert!(error.to_string().contains("empty tag"), "{error}");

    assert!(!std::path::Path::new(&path).exists());
    assert!(load_packed_treetns::<String>(&path, "batch", None).is_err());
}

#[test]
fn an_occupied_group_path_is_refused_and_left_unchanged() {
    let (_dir, path) = fresh_path();
    let (real, mixed) = (real_tree(), mixed_tree());
    append_packed_treetns(&path, "batch", &[("t", &real)]).unwrap();

    for occupied in ["batch", "batch/inner"] {
        let error = append_packed_treetns(&path, occupied, &[("t", &mixed)]).unwrap_err();
        assert!(error.to_string().contains("already"), "{occupied}: {error}");
    }
    assert!(append_treetns(&path, &[("batch/inner", &mixed)]).is_err());

    let loaded = load_packed_treetns::<String>(&path, "batch", None).unwrap();
    assert_eq!(loaded.len(), 1);
    assert_same_tree(&loaded[0].1, &real);
}
