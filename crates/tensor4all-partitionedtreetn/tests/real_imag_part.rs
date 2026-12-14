use hataori_tenferro::TenferroLanes;
use num_complex::Complex64;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use tenferro_cpu::CpuEngine;
use tensor4all_core::{
    AnyScalar, DynIndex, IdxTensor, SvdTruncationPolicy, TensorContractionLike, TensorIndex,
};
use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
use tensor4all_treetn::{TreeTN, TruncationOptions};

fn random_complex_tensor(rng: &mut StdRng, indices: Vec<DynIndex>) -> IdxTensor {
    let len: usize = indices.iter().map(|idx| idx.dim).product();
    let data: Vec<Complex64> = (0..len)
        .map(|_| Complex64::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0)))
        .collect();
    IdxTensor::from_dense(indices, data).unwrap()
}

fn random_real_tensor(rng: &mut StdRng, indices: Vec<DynIndex>) -> IdxTensor {
    let len: usize = indices.iter().map(|idx| idx.dim).product();
    let data: Vec<f64> = (0..len).map(|_| rng.random_range(-1.0..1.0)).collect();
    IdxTensor::from_dense(indices, data).unwrap()
}

fn make_complex_partitioned_chain(seed: u64) -> (PartitionedTreeTN<usize>, DynIndex) {
    let mut rng = StdRng::seed_from_u64(seed);
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(3);
    let s2 = DynIndex::new_dyn(2);

    let mut patches = Vec::new();
    for val in 0..2 {
        let b01 = DynIndex::new_dyn(2);
        let b12 = DynIndex::new_dyn(2);
        let t0 = random_complex_tensor(&mut rng, vec![s0.clone(), b01.clone()]);
        let t1 = random_complex_tensor(&mut rng, vec![b01, s1.clone(), b12.clone()]);
        let t2 = random_complex_tensor(&mut rng, vec![b12, s2.clone()]);
        let tree = TreeTN::from_tensors(vec![t0, t1, t2], vec![0, 1, 2]).unwrap();
        let proj = Projector::from_pairs([(s0.clone(), val)]).unwrap();
        patches.push(SubDomainTreeTN::new(tree, proj).unwrap());
    }
    let ptn = PartitionedTreeTN::from_subdomains(patches)
        .unwrap()
        .with_coverage(vec![Projector::new()])
        .unwrap();
    (ptn, s0)
}

fn make_real_partitioned_chain(seed: u64) -> PartitionedTreeTN<usize> {
    let mut rng = StdRng::seed_from_u64(seed);
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);

    let mut patches = Vec::new();
    for val in 0..2 {
        let b01 = DynIndex::new_dyn(2);
        let t0 = random_real_tensor(&mut rng, vec![s0.clone(), b01.clone()]);
        let t1 = random_real_tensor(&mut rng, vec![b01, s1.clone()]);
        let tree = TreeTN::from_tensors(vec![t0, t1], vec![0, 1]).unwrap();
        let proj = Projector::from_pairs([(s0.clone(), val)]).unwrap();
        patches.push(SubDomainTreeTN::new(tree, proj).unwrap());
    }
    PartitionedTreeTN::from_subdomains(patches)
        .unwrap()
        .with_coverage(vec![Projector::new()])
        .unwrap()
}

#[test]
fn partitioned_real_and_imag_part_reconstruct_complex_chain_and_preserve_metadata() {
    let (ptn, _s0) = make_complex_partitioned_chain(707);
    let options = TruncationOptions::default().with_svd_policy(SvdTruncationPolicy::new(1e-12));

    let re = ptn.real_part(&0, options).unwrap();
    let im = ptn.imag_part(&0, options).unwrap();

    // Coverage and patch keys preserved.
    let expected_keys: Vec<_> = ptn.iter().map(|(k, _)| k.clone()).collect();
    assert_eq!(re.coverage(), ptn.coverage());
    assert_eq!(im.coverage(), ptn.coverage());
    assert_eq!(
        re.iter().map(|(k, _)| k.clone()).collect::<Vec<_>>(),
        expected_keys
    );
    assert_eq!(
        im.iter().map(|(k, _)| k.clone()).collect::<Vec<_>>(),
        expected_keys
    );

    // Entrywise check against to_dense.
    let dense_x = ptn.to_treetn().unwrap().to_dense().unwrap();
    let order = dense_x.external_indices();
    let dense_re = re
        .to_treetn()
        .unwrap()
        .to_dense()
        .unwrap()
        .permuteinds(&order)
        .unwrap();
    let dense_im = im
        .to_treetn()
        .unwrap()
        .to_dense()
        .unwrap()
        .permuteinds(&order)
        .unwrap();

    let x_vals = dense_x.to_vec::<Complex64>().unwrap();
    let re_vals = dense_re.to_vec::<Complex64>().unwrap();
    let im_vals = dense_im.to_vec::<Complex64>().unwrap();
    for ((&z, &r), &i) in x_vals.iter().zip(re_vals.iter()).zip(im_vals.iter()) {
        assert!((r - Complex64::new(z.re, 0.0)).norm() < 1e-10);
        assert!((i - Complex64::new(z.im, 0.0)).norm() < 1e-10);
        let reconstructed = r + Complex64::new(0.0, 1.0) * i;
        assert!((reconstructed - z).norm() < 1e-10);
    }

    // Partition-level reconstruction: re + i * im == x.
    let combined = re
        .axpby_truncated(
            AnyScalar::new_real(1.0),
            &im,
            AnyScalar::new_complex(0.0, 1.0),
            &0,
            options,
        )
        .unwrap();
    let dense_combined = combined
        .to_treetn()
        .unwrap()
        .to_dense()
        .unwrap()
        .permuteinds(&order)
        .unwrap();
    assert!(dense_combined.distance(&dense_x).unwrap() < 1e-10);
}

#[test]
fn partitioned_real_storage_shortcut_and_lanes_bit_identical() {
    let ptn = make_real_partitioned_chain(808);
    let options = TruncationOptions::default().with_max_bond_dim(1);

    let re = ptn.real_part(&0, options).unwrap();
    let im = ptn.imag_part(&0, options).unwrap();

    assert_eq!(re.coverage(), ptn.coverage());
    assert_eq!(im.coverage(), ptn.coverage());

    let dense_x = ptn.to_treetn().unwrap().to_dense().unwrap();
    let order = dense_x.external_indices();
    let dense_re = re
        .to_treetn()
        .unwrap()
        .to_dense()
        .unwrap()
        .permuteinds(&order)
        .unwrap();
    let dense_im = im
        .to_treetn()
        .unwrap()
        .to_dense()
        .unwrap()
        .permuteinds(&order)
        .unwrap();
    assert!(!dense_re.is_complex());
    assert!(!dense_im.is_complex());
    assert_eq!(
        dense_re.to_vec::<f64>().unwrap(),
        dense_x.to_vec::<f64>().unwrap()
    );
    assert!(dense_im.to_vec::<f64>().unwrap().iter().all(|&v| v == 0.0));

    // _on_lanes bit-identical across 1 and 2 lanes.
    let mut lanes1 = TenferroLanes::new(vec![CpuEngine::serial()]).unwrap();
    let mut lanes2 = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let re1 = ptn.real_part_on_lanes(&0, options, &mut lanes1).unwrap();
    let re2 = ptn.real_part_on_lanes(&0, options, &mut lanes2).unwrap();
    let im1 = ptn.imag_part_on_lanes(&0, options, &mut lanes1).unwrap();
    let im2 = ptn.imag_part_on_lanes(&0, options, &mut lanes2).unwrap();

    assert_eq!(
        re1.to_treetn()
            .unwrap()
            .to_dense()
            .unwrap()
            .permuteinds(&order)
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        re2.to_treetn()
            .unwrap()
            .to_dense()
            .unwrap()
            .permuteinds(&order)
            .unwrap()
            .to_vec::<f64>()
            .unwrap()
    );
    assert_eq!(
        im1.to_treetn()
            .unwrap()
            .to_dense()
            .unwrap()
            .permuteinds(&order)
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        im2.to_treetn()
            .unwrap()
            .to_dense()
            .unwrap()
            .permuteinds(&order)
            .unwrap()
            .to_vec::<f64>()
            .unwrap()
    );
}

#[test]
fn partitioned_complex_on_lanes_is_bit_identical_across_lane_counts() {
    let (ptn, _s0) = make_complex_partitioned_chain(909);
    let options = TruncationOptions::default().with_svd_policy(SvdTruncationPolicy::new(1e-12));

    let mut lanes1 = TenferroLanes::new(vec![CpuEngine::serial()]).unwrap();
    let mut lanes2 = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let mut lanes4 = TenferroLanes::new(vec![
        CpuEngine::serial(),
        CpuEngine::serial(),
        CpuEngine::serial(),
        CpuEngine::serial(),
    ])
    .unwrap();

    let re1 = ptn.real_part_on_lanes(&0, options, &mut lanes1).unwrap();
    let re2 = ptn.real_part_on_lanes(&0, options, &mut lanes2).unwrap();
    let re4 = ptn.real_part_on_lanes(&0, options, &mut lanes4).unwrap();

    let im1 = ptn.imag_part_on_lanes(&0, options, &mut lanes1).unwrap();
    let im2 = ptn.imag_part_on_lanes(&0, options, &mut lanes2).unwrap();
    let im4 = ptn.imag_part_on_lanes(&0, options, &mut lanes4).unwrap();

    let dense_x = ptn.to_treetn().unwrap().to_dense().unwrap();
    let order = dense_x.external_indices();
    let expected_keys: Vec<_> = ptn.iter().map(|(k, _)| k.clone()).collect();
    let dense_vals = |p: &PartitionedTreeTN<usize>| -> Vec<Complex64> {
        p.to_treetn()
            .unwrap()
            .to_dense()
            .unwrap()
            .permuteinds(&order)
            .unwrap()
            .to_vec::<Complex64>()
            .unwrap()
    };
    let dense_bits = |p: &PartitionedTreeTN<usize>| -> Vec<(u64, u64)> {
        dense_vals(p)
            .into_iter()
            .map(|c| (c.re.to_bits(), c.im.to_bits()))
            .collect()
    };

    // Compare output values against the complex dense reference and check patch keys & coverage.
    let x_vals = dense_x.to_vec::<Complex64>().unwrap();
    let re1_vals = dense_vals(&re1);
    let im1_vals = dense_vals(&im1);
    for ((&z, &r), &i) in x_vals.iter().zip(re1_vals.iter()).zip(im1_vals.iter()) {
        assert!((r - Complex64::new(z.re, 0.0)).norm() < 1e-10);
        assert!((i - Complex64::new(z.im, 0.0)).norm() < 1e-10);
    }
    for out in [&re1, &re2, &re4, &im1, &im2, &im4] {
        assert_eq!(out.coverage(), ptn.coverage());
        assert_eq!(
            out.iter().map(|(k, _)| k.clone()).collect::<Vec<_>>(),
            expected_keys
        );
    }

    assert_eq!(dense_bits(&re1), dense_bits(&re2));
    assert_eq!(dense_bits(&re1), dense_bits(&re4));
    assert_eq!(dense_bits(&im1), dense_bits(&im2));
    assert_eq!(dense_bits(&im1), dense_bits(&im4));
}

#[test]
fn partitioned_real_and_imag_part_apply_max_bond_dim_truncation_on_complex_input() {
    let (ptn, _s0) = make_complex_partitioned_chain(1111);
    let capped = TruncationOptions::default().with_max_bond_dim(1);

    let re = ptn.real_part(&0, capped).unwrap();
    let im = ptn.imag_part(&0, capped).unwrap();
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let re_lanes = ptn.real_part_on_lanes(&0, capped, &mut lanes).unwrap();
    let im_lanes = ptn.imag_part_on_lanes(&0, capped, &mut lanes).unwrap();

    for out in [&re, &im, &re_lanes, &im_lanes] {
        for (_, patch) in out.iter() {
            assert!(
                patch.data().link_dims().iter().all(|&d| d <= 1),
                "expected patch bond dims <= 1, got {:?}",
                patch.data().link_dims()
            );
        }
    }
}

#[test]
fn partitioned_real_and_imag_part_reject_empty_and_unknown_center() {
    let empty = PartitionedTreeTN::<usize>::new();
    assert!(empty.real_part(&0, TruncationOptions::default()).is_err());
    assert!(empty.imag_part(&0, TruncationOptions::default()).is_err());

    let (ptn, _s0) = make_complex_partitioned_chain(1010);
    assert!(ptn.real_part(&99, TruncationOptions::default()).is_err());
    assert!(ptn.imag_part(&99, TruncationOptions::default()).is_err());
}
