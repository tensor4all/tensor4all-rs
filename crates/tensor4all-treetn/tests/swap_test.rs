//! Integration tests for site index swap (swap_site_indices).

use std::collections::HashMap;

use num_complex::Complex64;
use tensor4all_core::{IdxTensor, TensorElement};
use tensor4all_treetn::{SwapOptions, TreeTN};

// ============================================================================
// Generic helper functions
// ============================================================================

/// 2-node chain: A -- B with one site index each. Returns (tn, site_at_A, site_at_B).
fn two_node_chain<T: TensorElement + From<f64>>() -> (
    TreeTN<IdxTensor, String>,
    tensor4all_core::DynIndex,
    tensor4all_core::DynIndex,
) {
    let mut tn = TreeTN::<IdxTensor, String>::new();
    let s0 = tensor4all_core::DynIndex::new_dyn(2);
    let s1 = tensor4all_core::DynIndex::new_dyn(2);
    let bond = tensor4all_core::DynIndex::new_dyn(3);
    let t0 = IdxTensor::from_dense(
        vec![s0.clone(), bond.clone()],
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
            .into_iter()
            .map(T::from)
            .collect(),
    )
    .unwrap();
    let t1 = IdxTensor::from_dense(
        vec![bond.clone(), s1.clone()],
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
            .into_iter()
            .map(T::from)
            .collect(),
    )
    .unwrap();
    tn.add_tensor("A".to_string(), t0).unwrap();
    tn.add_tensor("B".to_string(), t1).unwrap();
    let na = tn.node_index(&"A".to_string()).unwrap();
    let nb = tn.node_index(&"B".to_string()).unwrap();
    tn.connect(na, &bond, nb, &bond).unwrap();
    (tn, s0, s1)
}

/// 3-node chain: "0" -- "1" -- "2" with one site index each.
fn three_node_chain<T: TensorElement + From<f64>>() -> (
    TreeTN<IdxTensor, String>,
    tensor4all_core::DynIndex,
    tensor4all_core::DynIndex,
    tensor4all_core::DynIndex,
) {
    let mut tn = TreeTN::<IdxTensor, String>::new();
    let s0 = tensor4all_core::DynIndex::new_dyn(2);
    let s1 = tensor4all_core::DynIndex::new_dyn(2);
    let s2 = tensor4all_core::DynIndex::new_dyn(2);
    let b01 = tensor4all_core::DynIndex::new_dyn(3);
    let b12 = tensor4all_core::DynIndex::new_dyn(3);
    let t0 = IdxTensor::from_dense(
        vec![s0.clone(), b01.clone()],
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
            .into_iter()
            .map(T::from)
            .collect(),
    )
    .unwrap();
    let t1 = IdxTensor::from_dense(
        vec![b01.clone(), s1.clone(), b12.clone()],
        vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
            17.0, 18.0,
        ]
        .into_iter()
        .map(T::from)
        .collect(),
    )
    .unwrap();
    let t2 = IdxTensor::from_dense(
        vec![b12.clone(), s2.clone()],
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
            .into_iter()
            .map(T::from)
            .collect(),
    )
    .unwrap();
    tn.add_tensor("0".to_string(), t0).unwrap();
    tn.add_tensor("1".to_string(), t1).unwrap();
    tn.add_tensor("2".to_string(), t2).unwrap();
    let n0 = tn.node_index(&"0".to_string()).unwrap();
    let n1 = tn.node_index(&"1".to_string()).unwrap();
    let n2 = tn.node_index(&"2".to_string()).unwrap();
    tn.connect(n0, &b01, n1, &b01).unwrap();
    tn.connect(n1, &b12, n2, &b12).unwrap();
    (tn, s0, s1, s2)
}

/// 4-node chain: "0" -- "1" -- "2" -- "3" with one site index each.
fn four_node_chain<T: TensorElement + From<f64>>() -> (
    TreeTN<IdxTensor, String>,
    tensor4all_core::DynIndex,
    tensor4all_core::DynIndex,
    tensor4all_core::DynIndex,
    tensor4all_core::DynIndex,
) {
    let mut tn = TreeTN::<IdxTensor, String>::new();
    let s0 = tensor4all_core::DynIndex::new_dyn(2);
    let s1 = tensor4all_core::DynIndex::new_dyn(2);
    let s2 = tensor4all_core::DynIndex::new_dyn(2);
    let s3 = tensor4all_core::DynIndex::new_dyn(2);
    let b01 = tensor4all_core::DynIndex::new_dyn(2);
    let b12 = tensor4all_core::DynIndex::new_dyn(2);
    let b23 = tensor4all_core::DynIndex::new_dyn(2);
    let t0 = IdxTensor::from_dense(
        vec![s0.clone(), b01.clone()],
        vec![1.0, 2.0, 3.0, 4.0].into_iter().map(T::from).collect(),
    )
    .unwrap();
    let t1 = IdxTensor::from_dense(
        vec![b01.clone(), s1.clone(), b12.clone()],
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
            .into_iter()
            .map(T::from)
            .collect(),
    )
    .unwrap();
    let t2 = IdxTensor::from_dense(
        vec![b12.clone(), s2.clone(), b23.clone()],
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
            .into_iter()
            .map(T::from)
            .collect(),
    )
    .unwrap();
    let t3 = IdxTensor::from_dense(
        vec![b23.clone(), s3.clone()],
        vec![1.0, 2.0, 3.0, 4.0].into_iter().map(T::from).collect(),
    )
    .unwrap();
    tn.add_tensor("0".to_string(), t0).unwrap();
    tn.add_tensor("1".to_string(), t1).unwrap();
    tn.add_tensor("2".to_string(), t2).unwrap();
    tn.add_tensor("3".to_string(), t3).unwrap();
    let n0 = tn.node_index(&"0".to_string()).unwrap();
    let n1 = tn.node_index(&"1".to_string()).unwrap();
    let n2 = tn.node_index(&"2".to_string()).unwrap();
    let n3 = tn.node_index(&"3".to_string()).unwrap();
    tn.connect(n0, &b01, n1, &b01).unwrap();
    tn.connect(n1, &b12, n2, &b12).unwrap();
    tn.connect(n2, &b23, n3, &b23).unwrap();
    (tn, s0, s1, s2, s3)
}

/// 4-node chain with sites x0,x1 at nodes "0","1" and y0,y1 at nodes "2","3". R=2.
fn chain_2r_interleave<T: TensorElement + From<f64>>() -> (
    TreeTN<IdxTensor, String>,
    tensor4all_core::DynIndex, // x0
    tensor4all_core::DynIndex, // x1
    tensor4all_core::DynIndex, // y0
    tensor4all_core::DynIndex, // y1
) {
    let mut tn = TreeTN::<IdxTensor, String>::new();
    let x0 = tensor4all_core::DynIndex::new_dyn(2);
    let x1 = tensor4all_core::DynIndex::new_dyn(2);
    let y0 = tensor4all_core::DynIndex::new_dyn(2);
    let y1 = tensor4all_core::DynIndex::new_dyn(2);
    let b01 = tensor4all_core::DynIndex::new_dyn(2);
    let b12 = tensor4all_core::DynIndex::new_dyn(2);
    let b23 = tensor4all_core::DynIndex::new_dyn(2);
    let t0 = IdxTensor::from_dense(
        vec![x0.clone(), b01.clone()],
        vec![1.0, 0.0, 0.0, 1.0].into_iter().map(T::from).collect(),
    )
    .unwrap();
    let t1 = IdxTensor::from_dense(
        vec![b01.clone(), x1.clone(), b12.clone()],
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
            .into_iter()
            .map(T::from)
            .collect(),
    )
    .unwrap();
    let t2 = IdxTensor::from_dense(
        vec![b12.clone(), y0.clone(), b23.clone()],
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
            .into_iter()
            .map(T::from)
            .collect(),
    )
    .unwrap();
    let t3 = IdxTensor::from_dense(
        vec![b23.clone(), y1.clone()],
        vec![1.0, 0.0, 0.0, 1.0].into_iter().map(T::from).collect(),
    )
    .unwrap();
    tn.add_tensor("0".to_string(), t0).unwrap();
    tn.add_tensor("1".to_string(), t1).unwrap();
    tn.add_tensor("2".to_string(), t2).unwrap();
    tn.add_tensor("3".to_string(), t3).unwrap();
    let n0 = tn.node_index(&"0".to_string()).unwrap();
    let n1 = tn.node_index(&"1".to_string()).unwrap();
    let n2 = tn.node_index(&"2".to_string()).unwrap();
    let n3 = tn.node_index(&"3".to_string()).unwrap();
    tn.connect(n0, &b01, n1, &b01).unwrap();
    tn.connect(n1, &b12, n2, &b12).unwrap();
    tn.connect(n2, &b23, n3, &b23).unwrap();
    (tn, x0, x1, y0, y1)
}

/// Y-shape: center "C", leaves "L0", "L1", "L2". Each leaf has one site index.
fn y_shape_tree<T: TensorElement + From<f64>>() -> (
    TreeTN<IdxTensor, String>,
    tensor4all_core::DynIndex,
    tensor4all_core::DynIndex,
    tensor4all_core::DynIndex,
) {
    let mut tn = TreeTN::<IdxTensor, String>::new();
    let s0 = tensor4all_core::DynIndex::new_dyn(2);
    let s1 = tensor4all_core::DynIndex::new_dyn(2);
    let s2 = tensor4all_core::DynIndex::new_dyn(2);
    let bc0 = tensor4all_core::DynIndex::new_dyn(2);
    let bc1 = tensor4all_core::DynIndex::new_dyn(2);
    let bc2 = tensor4all_core::DynIndex::new_dyn(2);
    let t_center = IdxTensor::from_dense(
        vec![bc0.clone(), bc1.clone(), bc2.clone()],
        vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            .into_iter()
            .map(T::from)
            .collect(),
    )
    .unwrap();
    let t0 = IdxTensor::from_dense(
        vec![bc0.clone(), s0.clone()],
        vec![1.0, 0.0, 0.0, 1.0].into_iter().map(T::from).collect(),
    )
    .unwrap();
    let t1 = IdxTensor::from_dense(
        vec![bc1.clone(), s1.clone()],
        vec![1.0, 0.0, 0.0, 1.0].into_iter().map(T::from).collect(),
    )
    .unwrap();
    let t2 = IdxTensor::from_dense(
        vec![bc2.clone(), s2.clone()],
        vec![1.0, 0.0, 0.0, 1.0].into_iter().map(T::from).collect(),
    )
    .unwrap();
    tn.add_tensor("C".to_string(), t_center).unwrap();
    tn.add_tensor("L0".to_string(), t0).unwrap();
    tn.add_tensor("L1".to_string(), t1).unwrap();
    tn.add_tensor("L2".to_string(), t2).unwrap();
    let nc = tn.node_index(&"C".to_string()).unwrap();
    let n0 = tn.node_index(&"L0".to_string()).unwrap();
    let n1 = tn.node_index(&"L1".to_string()).unwrap();
    let n2 = tn.node_index(&"L2".to_string()).unwrap();
    tn.connect(nc, &bc0, n0, &bc0).unwrap();
    tn.connect(nc, &bc1, n1, &bc1).unwrap();
    tn.connect(nc, &bc2, n2, &bc2).unwrap();
    (tn, s0, s1, s2)
}

// ============================================================================
// Generic test functions
// ============================================================================

fn test_swap_two_node_chain_generic<T: TensorElement + From<f64>>() {
    let (mut tn, s0, s1) = two_node_chain::<T>();
    let net = tn.site_index_network();
    assert_eq!(net.find_node_by_index(&s0).map(|n| n.as_str()), Some("A"));
    assert_eq!(net.find_node_by_index(&s1).map(|n| n.as_str()), Some("B"));

    let mut target = HashMap::new();
    target.insert(s0.clone(), "B".to_string());
    target.insert(s1.clone(), "A".to_string());

    tn.swap_site_indices(&target, &SwapOptions::default())
        .unwrap();

    let net = tn.site_index_network();
    assert_eq!(net.find_node_by_index(&s0).map(|n| n.as_str()), Some("B"));
    assert_eq!(net.find_node_by_index(&s1).map(|n| n.as_str()), Some("A"));
}

fn test_swap_three_node_chain_generic<T: TensorElement + From<f64>>() {
    let (mut tn, s0, s1, s2) = three_node_chain::<T>();
    let net = tn.site_index_network();
    assert_eq!(net.find_node_by_index(&s0).map(|n| n.as_str()), Some("0"));
    assert_eq!(net.find_node_by_index(&s1).map(|n| n.as_str()), Some("1"));
    assert_eq!(net.find_node_by_index(&s2).map(|n| n.as_str()), Some("2"));

    // Swap so that s0->"2", s1->"0", s2->"1"
    let mut target = HashMap::new();
    target.insert(s0.clone(), "2".to_string());
    target.insert(s1.clone(), "0".to_string());
    target.insert(s2.clone(), "1".to_string());

    tn.swap_site_indices(&target, &SwapOptions::default())
        .unwrap();

    let net = tn.site_index_network();
    assert_eq!(net.find_node_by_index(&s0).map(|n| n.as_str()), Some("2"));
    assert_eq!(net.find_node_by_index(&s1).map(|n| n.as_str()), Some("0"));
    assert_eq!(net.find_node_by_index(&s2).map(|n| n.as_str()), Some("1"));
}

fn test_swap_four_node_chain_generic<T: TensorElement + From<f64>>() {
    let (mut tn, s0, s1, s2, s3) = four_node_chain::<T>();
    // Swap adjacent pairs: (0,1) and (2,3) so s0<->s1, s2<->s3
    let mut target = HashMap::new();
    target.insert(s0.clone(), "1".to_string());
    target.insert(s1.clone(), "0".to_string());
    target.insert(s2.clone(), "3".to_string());
    target.insert(s3.clone(), "2".to_string());

    tn.swap_site_indices(&target, &SwapOptions::default())
        .unwrap();

    let net = tn.site_index_network();
    assert_eq!(net.find_node_by_index(&s0).map(|n| n.as_str()), Some("1"));
    assert_eq!(net.find_node_by_index(&s1).map(|n| n.as_str()), Some("0"));
    assert_eq!(net.find_node_by_index(&s2).map(|n| n.as_str()), Some("3"));
    assert_eq!(net.find_node_by_index(&s3).map(|n| n.as_str()), Some("2"));
}

fn test_swap_2r_interleave_generic<T: TensorElement + From<f64>>() {
    let (mut tn, x0, x1, y0, y1) = chain_2r_interleave::<T>();
    let before = tn.contract_to_tensor().unwrap();

    // Target: x0 at "0", y0 at "1", x1 at "2", y1 at "3" (interleaved)
    let mut target = HashMap::new();
    target.insert(x0.clone(), "0".to_string());
    target.insert(y0.clone(), "1".to_string());
    target.insert(x1.clone(), "2".to_string());
    target.insert(y1.clone(), "3".to_string());

    tn.swap_site_indices(&target, &SwapOptions::default())
        .unwrap();

    let net = tn.site_index_network();
    assert_eq!(net.find_node_by_index(&x0).map(|n| n.as_str()), Some("0"));
    assert_eq!(net.find_node_by_index(&y0).map(|n| n.as_str()), Some("1"));
    assert_eq!(net.find_node_by_index(&x1).map(|n| n.as_str()), Some("2"));
    assert_eq!(net.find_node_by_index(&y1).map(|n| n.as_str()), Some("3"));

    let after = tn.contract_to_tensor().unwrap();
    let diff = before.distance(&after).unwrap();
    assert!(
        diff < 1e-10,
        "contract_to_tensor must match before and after swap, diff={}",
        diff
    );
}

fn test_swap_y_shape_generic<T: TensorElement + From<f64>>() {
    let (mut tn, s0, s1, s2) = y_shape_tree::<T>();
    // Swap s0 and s1 between L0 and L1 (path crosses center)
    let mut target = HashMap::new();
    target.insert(s0.clone(), "L1".to_string());
    target.insert(s1.clone(), "L0".to_string());

    tn.swap_site_indices(&target, &SwapOptions::default())
        .unwrap();

    let net = tn.site_index_network();
    assert_eq!(net.find_node_by_index(&s0).map(|n| n.as_str()), Some("L1"));
    assert_eq!(net.find_node_by_index(&s1).map(|n| n.as_str()), Some("L0"));
    assert_eq!(net.find_node_by_index(&s2).map(|n| n.as_str()), Some("L2"));
}

fn test_swap_y_shape_contract_and_canonical_form_generic<T: TensorElement + From<f64>>() {
    let (mut tn, s0, s1, _s2) = y_shape_tree::<T>();
    let before = tn.contract_to_tensor().unwrap();

    let mut target = HashMap::new();
    target.insert(s0.clone(), "L1".to_string());
    target.insert(s1.clone(), "L0".to_string());

    tn.swap_site_indices(&target, &SwapOptions::default())
        .unwrap();

    let after = tn.contract_to_tensor().unwrap();
    let diff = before.distance(&after).unwrap();
    assert!(
        diff < 1e-10,
        "contract_to_tensor must match before and after Y-shape swap, diff={}",
        diff
    );
    assert!(tn.is_canonicalized());
}

fn test_swap_correctness_contract_generic<T: TensorElement + From<f64>>() {
    let (mut tn, s0, s1) = two_node_chain::<T>();
    let before = tn.contract_to_tensor().unwrap();

    let mut target = HashMap::new();
    target.insert(s0.clone(), "B".to_string());
    target.insert(s1.clone(), "A".to_string());
    tn.swap_site_indices(&target, &SwapOptions::default())
        .unwrap();

    let after = tn.contract_to_tensor().unwrap();
    let diff = before.distance(&after).unwrap();
    assert!(
        diff < 1e-10,
        "contract_to_tensor must match before and after swap, diff={}",
        diff
    );
}

fn test_swap_by_index_alias_matches_swap_site_indices_generic<T: TensorElement + From<f64>>() {
    let (tn, s0, s1, s2) = three_node_chain::<T>();
    let mut tn_primary = tn.clone();
    let mut tn_by_index = tn;

    let mut target_by_index = HashMap::new();
    target_by_index.insert(s0.clone(), "2".to_string());
    target_by_index.insert(s1.clone(), "0".to_string());
    target_by_index.insert(s2.clone(), "1".to_string());

    let options = SwapOptions::default();
    tn_primary
        .swap_site_indices(&target_by_index, &options)
        .unwrap();
    tn_by_index
        .swap_site_indices_by_index(&target_by_index, &options)
        .unwrap();

    assert!(tn_primary.same_appearance(&tn_by_index));

    let net = tn_by_index.site_index_network();
    assert_eq!(net.find_node_by_index(&s0).map(|n| n.as_str()), Some("2"));
    assert_eq!(net.find_node_by_index(&s1).map(|n| n.as_str()), Some("0"));
    assert_eq!(net.find_node_by_index(&s2).map(|n| n.as_str()), Some("1"));
}

#[test]
fn test_swap_by_index_distinguishes_same_id_prime_pair() {
    let mut tn = TreeTN::<IdxTensor, String>::new();
    let s = tensor4all_core::DynIndex::new_dyn(2);
    let s_prime = s.prime();
    let t = tensor4all_core::DynIndex::new_dyn(2);
    let bond = tensor4all_core::DynIndex::new_dyn(1);
    let a = IdxTensor::from_dense(
        vec![s.clone(), s_prime.clone(), bond.clone()],
        vec![1.0, 2.0, 3.0, 4.0],
    )
    .unwrap();
    let b = IdxTensor::from_dense(vec![bond.clone(), t.clone()], vec![1.0, 1.0]).unwrap();
    tn.add_tensor("A".to_string(), a).unwrap();
    tn.add_tensor("B".to_string(), b).unwrap();
    let na = tn.node_index(&"A".to_string()).unwrap();
    let nb = tn.node_index(&"B".to_string()).unwrap();
    tn.connect(na, &bond, nb, &bond).unwrap();

    let mut target = HashMap::new();
    target.insert(s_prime.clone(), "B".to_string());
    tn.swap_site_indices_by_index(&target, &SwapOptions::default())
        .unwrap();

    let net = tn.site_index_network();
    assert_eq!(net.find_node_by_index(&s).map(|n| n.as_str()), Some("A"));
    assert_eq!(
        net.find_node_by_index(&s_prime).map(|n| n.as_str()),
        Some("B")
    );
}

// ============================================================================
// f64 tests
// ============================================================================

#[test]
fn test_swap_two_node_chain() {
    test_swap_two_node_chain_generic::<f64>();
}

#[test]
fn test_swap_empty_target_no_op() {
    let (mut tn, _s0, _s1) = two_node_chain::<f64>();
    let target: HashMap<_, _> = HashMap::new();
    tn.swap_site_indices(&target, &SwapOptions::default())
        .unwrap();
}

#[test]
fn test_swap_partial() {
    let (mut tn, s0, s1) = two_node_chain::<f64>();
    // Only move s0 to B; s1 is not targeted and stays on its current side.
    let mut target = HashMap::new();
    target.insert(s0.clone(), "B".to_string());
    tn.swap_site_indices(&target, &SwapOptions::default())
        .unwrap();
    let net = tn.site_index_network();
    assert_eq!(net.find_node_by_index(&s0).map(|n| n.as_str()), Some("B"));
    assert_eq!(net.find_node_by_index(&s1).map(|n| n.as_str()), Some("B"));
}

#[test]
fn test_swap_three_node_chain() {
    test_swap_three_node_chain_generic::<f64>();
}

#[test]
fn test_swap_four_node_chain() {
    test_swap_four_node_chain_generic::<f64>();
}

#[test]
fn test_swap_2r_interleave() {
    test_swap_2r_interleave_generic::<f64>();
}

#[test]
fn test_swap_y_shape() {
    test_swap_y_shape_generic::<f64>();
}

#[test]
fn test_swap_correctness_contract() {
    test_swap_correctness_contract_generic::<f64>();
}

#[test]
fn test_swap_by_index_alias_matches_swap_site_indices() {
    test_swap_by_index_alias_matches_swap_site_indices_generic::<f64>();
}

#[test]
fn test_swap_y_shape_contract_and_canonical_form() {
    test_swap_y_shape_contract_and_canonical_form_generic::<f64>();
}

// ============================================================================
// Complex64 tests
// ============================================================================

#[test]
fn test_swap_two_node_chain_c64() {
    test_swap_two_node_chain_generic::<Complex64>();
}

#[test]
fn test_swap_three_node_chain_c64() {
    test_swap_three_node_chain_generic::<Complex64>();
}

#[test]
fn test_swap_four_node_chain_c64() {
    test_swap_four_node_chain_generic::<Complex64>();
}

#[test]
fn test_swap_2r_interleave_c64() {
    test_swap_2r_interleave_generic::<Complex64>();
}

#[test]
fn test_swap_y_shape_c64() {
    test_swap_y_shape_generic::<Complex64>();
}

#[test]
fn test_swap_correctness_contract_c64() {
    test_swap_correctness_contract_generic::<Complex64>();
}

#[test]
fn test_swap_y_shape_contract_and_canonical_form_c64() {
    test_swap_y_shape_contract_and_canonical_form_generic::<Complex64>();
}

// ============================================================================
// Invalid target: swap_site_indices returns Err
// ============================================================================

#[test]
fn test_swap_invalid_target_nonexistent_node() {
    let (mut tn, s0, _s1) = two_node_chain::<f64>();
    let mut target = HashMap::new();
    target.insert(s0.clone(), "Z".to_string()); // "Z" does not exist
    let result = tn.swap_site_indices(&target, &SwapOptions::default());
    assert!(
        result.is_err(),
        "swap_site_indices must fail for unknown node"
    );
}

#[test]
fn test_swap_invalid_target_unknown_index() {
    let (mut tn, _s0, _s1) = two_node_chain::<f64>();
    let unknown_index = tensor4all_core::DynIndex::new_dyn(2);
    let mut target = HashMap::new();
    target.insert(unknown_index, "A".to_string());
    let result = tn.swap_site_indices(&target, &SwapOptions::default());
    assert!(
        result.is_err(),
        "swap_site_indices must fail for unknown index"
    );
}

// ============================================================================
// Non-bunching schedule execution tests (chains, general trees, count transfers)
// ============================================================================

#[test]
fn test_swap_interleaved_to_split_chain_preserves_dense_tensor() {
    use rand_chacha::rand_core::{RngCore, SeedableRng};
    use tensor4all_core::{DynIndex, IdxTensor, IndexLike};

    let bits = 4usize;
    let n = 2 * bits;
    let bond_dim = 2usize;
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1662);

    let sites: Vec<DynIndex> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let bonds: Vec<DynIndex> = (0..n - 1).map(|_| DynIndex::new_dyn(bond_dim)).collect();
    let mut tensors = Vec::with_capacity(n);
    for node in 0..n {
        let mut indices = Vec::with_capacity(3);
        if node > 0 {
            indices.push(bonds[node - 1].clone());
        }
        indices.push(sites[node].clone());
        if node + 1 < n {
            indices.push(bonds[node].clone());
        }
        let len: usize = indices.iter().map(IndexLike::dim).product();
        let data: Vec<f64> = (0..len)
            .map(|_| (rng.next_u64() as f64) / (u64::MAX as f64) - 0.5)
            .collect();
        tensors.push(IdxTensor::from_dense(indices, data).unwrap());
    }
    let names: Vec<usize> = (0..n).collect();
    let mut tn = TreeTN::<IdxTensor, usize>::from_tensors(tensors, names).unwrap();
    let before = tn.contract_to_tensor().unwrap();

    let mut target = HashMap::new();
    for (node, site) in sites.iter().enumerate() {
        let dst = if node % 2 == 0 {
            bits - 1 - node / 2
        } else {
            bits + node / 2
        };
        target.insert(site.clone(), dst);
    }

    tn.swap_site_indices(&target, &SwapOptions::default())
        .unwrap();

    for (site, expected_node) in &target {
        assert_eq!(
            tn.site_index_network().find_node_by_index(site),
            Some(expected_node)
        );
    }
    let after = tn.contract_to_tensor().unwrap();
    let err = before.sub(&after).unwrap().maxabs().unwrap();
    assert!(
        err < 1e-10,
        "dense tensor error after chain swap: {err:.3e}"
    );
}

#[test]
fn test_swap_star_occupied_center_preserves_dense_tensor() {
    use rand_chacha::rand_core::{RngCore, SeedableRng};
    use tensor4all_core::{DynIndex, IdxTensor, IndexLike};

    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1663);
    let sc = DynIndex::new_dyn(2);
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let s2 = DynIndex::new_dyn(2);
    let b0 = DynIndex::new_dyn(2);
    let b1 = DynIndex::new_dyn(2);
    let b2 = DynIndex::new_dyn(2);

    let make = |indices: Vec<DynIndex>, rng: &mut rand_chacha::ChaCha8Rng| {
        let len: usize = indices.iter().map(IndexLike::dim).product();
        let data: Vec<f64> = (0..len)
            .map(|_| (rng.next_u64() as f64) / (u64::MAX as f64) - 0.5)
            .collect();
        IdxTensor::from_dense(indices, data).unwrap()
    };

    let tc = make(
        vec![sc.clone(), b0.clone(), b1.clone(), b2.clone()],
        &mut rng,
    );
    let t0 = make(vec![b0, s0.clone()], &mut rng);
    let t1 = make(vec![b1, s1.clone()], &mut rng);
    let t2 = make(vec![b2, s2.clone()], &mut rng);

    let mut tn = TreeTN::<IdxTensor, String>::from_tensors(
        vec![tc, t0, t1, t2],
        vec!["C".into(), "L0".into(), "L1".into(), "L2".into()],
    )
    .unwrap();
    let before = tn.contract_to_tensor().unwrap();

    // Rotate leaves cyclically while center site stays at C (exercises leaf-peeling).
    let target = HashMap::from([
        (sc.clone(), "C".to_string()),
        (s0.clone(), "L1".to_string()),
        (s1.clone(), "L2".to_string()),
        (s2.clone(), "L0".to_string()),
    ]);

    tn.swap_site_indices(&target, &SwapOptions::default())
        .unwrap();

    for (site, expected) in &target {
        assert_eq!(
            tn.site_index_network().find_node_by_index(site),
            Some(expected)
        );
    }
    let after = tn.contract_to_tensor().unwrap();
    let err = before.sub(&after).unwrap().maxabs().unwrap();
    assert!(err < 1e-10, "dense tensor error after star swap: {err:.3e}");
}

#[test]
fn test_swap_binary_tree_and_count_transfer_preserves_dense_tensor() {
    use rand_chacha::rand_core::{RngCore, SeedableRng};
    use tensor4all_core::{DynIndex, IdxTensor, IndexLike};

    // 7-node binary tree: 0 -> {1, 2}, 1 -> {3, 4}, 2 -> {5, 6}
    let n = 7usize;
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1664);
    let sites: Vec<DynIndex> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let edges = [(0usize, 1usize), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)];
    let bonds: Vec<DynIndex> = (0..edges.len()).map(|_| DynIndex::new_dyn(2)).collect();

    let mut node_indices: Vec<Vec<DynIndex>> = sites.iter().map(|s| vec![s.clone()]).collect();
    for (ei, &(u, v)) in edges.iter().enumerate() {
        node_indices[u].push(bonds[ei].clone());
        node_indices[v].push(bonds[ei].clone());
    }

    let tensors: Vec<IdxTensor> = node_indices
        .into_iter()
        .map(|indices| {
            let len: usize = indices.iter().map(IndexLike::dim).product();
            let data: Vec<f64> = (0..len)
                .map(|_| (rng.next_u64() as f64) / (u64::MAX as f64) - 0.5)
                .collect();
            IdxTensor::from_dense(indices, data).unwrap()
        })
        .collect();

    let mut tn =
        TreeTN::<IdxTensor, usize>::from_tensors(tensors, (0..n).collect::<Vec<_>>()).unwrap();
    let before = tn.contract_to_tensor().unwrap();

    // Non-bijective count transfer + permutation: move sites[0], sites[1] to node 6,
    // sites[6] to node 3, leaving node 0 empty and node 6 holding 2 sites.
    let target = HashMap::from([
        (sites[0].clone(), 6usize),
        (sites[1].clone(), 6usize),
        (sites[6].clone(), 3usize),
        (sites[3].clone(), 1usize),
        (sites[4].clone(), 2usize),
        (sites[2].clone(), 4usize),
        (sites[5].clone(), 5usize),
    ]);

    tn.swap_site_indices(&target, &SwapOptions::default())
        .unwrap();

    for (site, expected) in &target {
        assert_eq!(
            tn.site_index_network().find_node_by_index(site),
            Some(expected)
        );
    }
    let after = tn.contract_to_tensor().unwrap();
    let err = before.sub(&after).unwrap().maxabs().unwrap();
    assert!(
        err < 1e-10,
        "dense tensor error after binary tree swap: {err:.3e}"
    );
}

#[test]
fn test_swap_same_id_different_prime_levels_distinguished() {
    use tensor4all_core::{DynIndex, IdxTensor, IndexLike};

    let s0 = DynIndex::new_dyn(2);
    let s1 = s0.prime();
    assert_eq!(s0.id(), s1.id());
    assert_ne!(s0, s1);

    let bond = DynIndex::new_dyn(2);
    let t0 =
        IdxTensor::from_dense(vec![s0.clone(), bond.clone()], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let t1 = IdxTensor::from_dense(vec![bond, s1.clone()], vec![5.0, 6.0, 7.0, 8.0]).unwrap();
    let mut tn =
        TreeTN::<IdxTensor, String>::from_tensors(vec![t0, t1], vec!["A".into(), "B".into()])
            .unwrap();
    let before = tn.contract_to_tensor().unwrap();

    let target = HashMap::from([(s0.clone(), "B".to_string()), (s1.clone(), "A".to_string())]);
    tn.swap_site_indices(&target, &SwapOptions::default())
        .unwrap();

    assert_eq!(
        tn.site_index_network()
            .find_node_by_index(&s0)
            .map(String::as_str),
        Some("B")
    );
    assert_eq!(
        tn.site_index_network()
            .find_node_by_index(&s1)
            .map(String::as_str),
        Some("A")
    );
    let after = tn.contract_to_tensor().unwrap();
    let err = before.sub(&after).unwrap().maxabs().unwrap();
    assert!(err < 1e-10, "same-ID prime swap error: {err:.3e}");
}
