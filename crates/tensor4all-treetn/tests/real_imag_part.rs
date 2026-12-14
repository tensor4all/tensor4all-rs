use num_complex::Complex64;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use tensor4all_core::{
    AnyScalar, DynIndex, IdxTensor, IndexLike, SvdTruncationPolicy, TagSet, TensorContractionLike,
    TensorIndex,
};
use tensor4all_treetn::{TreeTN, TruncationOptions};

fn random_complex_tensor(rng: &mut StdRng, indices: Vec<DynIndex>) -> IdxTensor {
    let len: usize = indices.iter().map(|idx| idx.dim).product();
    let data: Vec<Complex64> = (0..len)
        .map(|_| Complex64::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0)))
        .collect();
    IdxTensor::from_dense(indices, data).unwrap()
}

fn random_real_tensor_f64(rng: &mut StdRng, indices: Vec<DynIndex>) -> IdxTensor {
    let len: usize = indices.iter().map(|idx| idx.dim).product();
    let data: Vec<f64> = (0..len).map(|_| rng.random_range(-1.0..1.0)).collect();
    IdxTensor::from_dense(indices, data).unwrap()
}

fn make_random_complex_chain(seed: u64, bond_dim: usize) -> TreeTN<IdxTensor, usize> {
    let mut rng = StdRng::seed_from_u64(seed);
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(3);
    let s2 = DynIndex::new_dyn(2);
    let b01 = DynIndex::new_dyn(bond_dim);
    let b12 = DynIndex::new_dyn(bond_dim);

    let t0 = random_complex_tensor(&mut rng, vec![s0, b01.clone()]);
    let t1 = random_complex_tensor(&mut rng, vec![b01, s1, b12.clone()]);
    let t2 = random_complex_tensor(&mut rng, vec![b12, s2]);
    TreeTN::from_tensors(vec![t0, t1, t2], vec![0, 1, 2]).unwrap()
}

fn make_random_complex_tree(seed: u64, bond_dim: usize) -> TreeTN<IdxTensor, usize> {
    // Star / Y-shaped tree: center node 0 connected to leaves 1, 2, 3.
    let mut rng = StdRng::seed_from_u64(seed);
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let s2 = DynIndex::new_dyn(3);
    let s3 = DynIndex::new_dyn(2);
    let b01 = DynIndex::new_dyn(bond_dim);
    let b02 = DynIndex::new_dyn(bond_dim);
    let b03 = DynIndex::new_dyn(bond_dim);

    let t0 = random_complex_tensor(&mut rng, vec![s0, b01.clone(), b02.clone(), b03.clone()]);
    let t1 = random_complex_tensor(&mut rng, vec![b01, s1]);
    let t2 = random_complex_tensor(&mut rng, vec![b02, s2]);
    let t3 = random_complex_tensor(&mut rng, vec![b03, s3]);
    TreeTN::from_tensors(vec![t0, t1, t2, t3], vec![0, 1, 2, 3]).unwrap()
}

#[test]
fn treetn_conj_conjugates_entries_on_chain_and_tree() {
    for tn in [
        make_random_complex_chain(101, 2),
        make_random_complex_tree(202, 2),
    ] {
        let dense = tn.to_dense().unwrap();
        let conj_dense = tn
            .conj()
            .to_dense()
            .unwrap()
            .permuteinds(&dense.external_indices())
            .unwrap();
        let orig_vals = dense.to_vec::<Complex64>().unwrap();
        let conj_vals = conj_dense.to_vec::<Complex64>().unwrap();
        assert_eq!(orig_vals.len(), conj_vals.len());
        for (z, zc) in orig_vals.iter().zip(conj_vals.iter()) {
            assert!((zc - z.conj()).norm() < 1e-12);
        }
    }
}

#[test]
fn treetn_real_and_imag_part_reconstruct_random_complex_chain_and_tree() {
    let options = TruncationOptions::default().with_svd_policy(SvdTruncationPolicy::new(1e-12));

    for tn in [
        make_random_complex_chain(303, 3),
        make_random_complex_tree(404, 2),
    ] {
        let re = tn.real_part([0], options).unwrap();
        let im = tn.imag_part([0], options).unwrap();

        let dense_x = tn.to_dense().unwrap();
        let order = dense_x.external_indices();
        let dense_re = re.to_dense().unwrap().permuteinds(&order).unwrap();
        let dense_im = im.to_dense().unwrap().permuteinds(&order).unwrap();

        let x_vals = dense_x.to_vec::<Complex64>().unwrap();
        let re_vals = dense_re.to_vec::<Complex64>().unwrap();
        let im_vals = dense_im.to_vec::<Complex64>().unwrap();

        for ((&z, &r), &i) in x_vals.iter().zip(re_vals.iter()).zip(im_vals.iter()) {
            assert!((r - Complex64::new(z.re, 0.0)).norm() < 1e-10);
            assert!((i - Complex64::new(z.im, 0.0)).norm() < 1e-10);
            let reconstructed = r + Complex64::new(0.0, 1.0) * i;
            assert!((reconstructed - z).norm() < 1e-10);
        }

        // Also check network-level reconstruction: re + i * im == x.
        let combined = re
            .axpby(
                AnyScalar::new_real(1.0),
                &im,
                AnyScalar::new_complex(0.0, 1.0),
            )
            .unwrap();
        let dense_combined = combined.to_dense().unwrap().permuteinds(&order).unwrap();
        assert!(dense_combined.distance(&dense_x).unwrap() < 1e-10);
    }
}

#[test]
fn treetn_real_storage_shortcut_returns_unchanged_and_exact_zero() {
    let mut rng = StdRng::seed_from_u64(505);
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(3);
    let b01 = DynIndex::new_dyn(2);
    let t0 = random_real_tensor_f64(&mut rng, vec![s0, b01.clone()]);
    let t1 = random_real_tensor_f64(&mut rng, vec![b01, s1]);
    let tn = TreeTN::from_tensors(vec![t0, t1], vec![0usize, 1]).unwrap();

    let options = TruncationOptions::default().with_max_bond_dim(1);
    let re = tn.real_part([0], options).unwrap();
    let im = tn.imag_part([0], options).unwrap();

    // real_part returns unchanged (no direct sum, no truncation applied to real storage).
    let dense_x = tn.to_dense().unwrap();
    let order = dense_x.external_indices();
    let dense_re = re.to_dense().unwrap().permuteinds(&order).unwrap();
    let dense_im = im.to_dense().unwrap().permuteinds(&order).unwrap();

    assert!(!dense_re.is_complex());
    assert!(!dense_im.is_complex());
    assert_eq!(
        dense_re.to_vec::<f64>().unwrap(),
        dense_x.to_vec::<f64>().unwrap()
    );
    assert!(dense_im.to_vec::<f64>().unwrap().iter().all(|&v| v == 0.0));
}

#[test]
fn treetn_real_and_imag_part_apply_max_bond_dim_truncation_on_complex_input() {
    let tn = make_random_complex_chain(606, 3);
    assert!(tn.link_dims().iter().all(|&d| d == 3));

    let capped = TruncationOptions::default().with_max_bond_dim(1);
    let re = tn.real_part([0], capped).unwrap();
    let im = tn.imag_part([0], capped).unwrap();

    assert_eq!(re.link_dims().len(), 2);
    assert!(
        re.link_dims().iter().all(|&d| d <= 1),
        "expected real_part bond dims <= 1, got {:?}",
        re.link_dims()
    );
    assert_eq!(im.link_dims().len(), 2);
    assert!(
        im.link_dims().iter().all(|&d| d <= 1),
        "expected imag_part bond dims <= 1, got {:?}",
        im.link_dims()
    );
}

#[test]
fn treetn_real_and_imag_part_reject_empty_network() {
    let empty = TreeTN::<IdxTensor, usize>::new();
    assert!(empty.real_part([0], TruncationOptions::default()).is_err());
    assert!(empty.imag_part([0], TruncationOptions::default()).is_err());
}

#[test]
fn treetn_real_and_imag_part_validate_options_and_region_on_real_storage() {
    let mut rng = StdRng::seed_from_u64(707);
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let b01 = DynIndex::new_dyn(2);
    let t0 = random_real_tensor_f64(&mut rng, vec![s0, b01.clone()]);
    let t1 = random_real_tensor_f64(&mut rng, vec![b01, s1]);
    let tn = TreeTN::from_tensors(vec![t0, t1], vec![0usize, 1]).unwrap();

    let invalid_options = [
        TruncationOptions::default().with_max_bond_dim(0),
        TruncationOptions::default().with_svd_policy(SvdTruncationPolicy::new(f64::NAN)),
        TruncationOptions::default().with_svd_policy(SvdTruncationPolicy::new(-1.0)),
    ];
    for opts in invalid_options {
        assert!(tn.real_part([0], opts).is_err());
        assert!(tn.imag_part([0], opts).is_err());
    }

    // Unknown node name.
    assert!(tn.real_part([99], TruncationOptions::default()).is_err());
    assert!(tn.imag_part([99], TruncationOptions::default()).is_err());

    // Multi-node canonical region.
    assert!(tn.real_part([0, 1], TruncationOptions::default()).is_err());
    assert!(tn.imag_part([0, 1], TruncationOptions::default()).is_err());
}

#[test]
fn treetn_conj_handles_empty_network() {
    let empty = TreeTN::<IdxTensor, usize>::new();
    let conj = empty.conj();
    assert_eq!(conj.node_count(), 0);
    assert!(conj.canonical_region().is_empty());
}

#[test]
fn treetn_conj_preserves_canonical_region() {
    let tn = make_random_complex_chain(808, 2)
        .canonicalize([1], Default::default())
        .unwrap();
    assert!(!tn.canonical_region().is_empty());
    assert!(tn.canonical_form().is_some());

    let conj = tn.conj();
    assert_eq!(conj.canonical_region(), tn.canonical_region());
    assert_eq!(conj.canonical_form(), tn.canonical_form());
}

#[test]
fn treetn_conj_and_parts_preserve_same_id_indices_with_distinct_prime_and_tags() {
    let mut rng = StdRng::seed_from_u64(909);
    let base = DynIndex::new_dyn(2);
    let primed = base.prime();
    let tagged = DynIndex::new_with_tags(*base.id(), base.dim, TagSet::from_str("out").unwrap());
    let b01 = DynIndex::new_dyn(2);

    let t0 = random_complex_tensor(&mut rng, vec![base.clone(), primed.clone(), b01.clone()]);
    let t1 = random_complex_tensor(&mut rng, vec![b01, tagged.clone()]);
    let tn = TreeTN::from_tensors(vec![t0, t1], vec![0usize, 1]).unwrap();

    let dense_x = tn.to_dense().unwrap();
    let order = dense_x.external_indices();
    assert_eq!(order.len(), 3);

    let conj_dense = tn.conj().to_dense().unwrap().permuteinds(&order).unwrap();
    let x_vals = dense_x.to_vec::<Complex64>().unwrap();
    let conj_vals = conj_dense.to_vec::<Complex64>().unwrap();
    for (z, zc) in x_vals.iter().zip(conj_vals.iter()) {
        assert!((zc - z.conj()).norm() < 1e-12);
    }

    let options = TruncationOptions::default().with_svd_policy(SvdTruncationPolicy::new(1e-12));
    let re_dense = tn
        .real_part([0], options)
        .unwrap()
        .to_dense()
        .unwrap()
        .permuteinds(&order)
        .unwrap();
    let im_dense = tn
        .imag_part([0], options)
        .unwrap()
        .to_dense()
        .unwrap()
        .permuteinds(&order)
        .unwrap();
    for ((&z, &r), &i) in x_vals
        .iter()
        .zip(re_dense.to_vec::<Complex64>().unwrap().iter())
        .zip(im_dense.to_vec::<Complex64>().unwrap().iter())
    {
        assert!((r - Complex64::new(z.re, 0.0)).norm() < 1e-10);
        assert!((i - Complex64::new(z.im, 0.0)).norm() < 1e-10);
    }
}
