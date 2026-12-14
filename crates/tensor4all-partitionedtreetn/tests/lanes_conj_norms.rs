use std::sync::mpsc;
use std::time::Duration;

use hataori_tenferro::TenferroLanes;
use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tensor4all_core::{DynIndex, IdxTensor, IndexLike};
use tensor4all_partitionedtreetn::{
    PartitionedTreeTN, PartitionedTreeTNError, Projector, SubDomainTreeTN,
};
use tensor4all_tensorbackend::explicit::Session;
use tensor4all_tensorbackend::with_default_backend;
use tensor4all_treetn::TreeTN;

fn make_lanes(count: usize) -> TenferroLanes {
    TenferroLanes::new((0..count).map(|_| CpuEngine::serial()).collect())
        .expect("construct TenferroLanes")
}

fn make_chain_patch_f64(
    s0: &DynIndex,
    s1: &DynIndex,
    s2: &DynIndex,
    bond_dim: usize,
    coord: usize,
    scale: f64,
) -> SubDomainTreeTN<usize> {
    let b01 = DynIndex::new_dyn(bond_dim);
    let b12 = DynIndex::new_dyn(bond_dim);
    let d0 = s0.dim();
    let d1 = s1.dim();
    let d2 = s2.dim();

    let v0: Vec<f64> = (0..(d0 * bond_dim))
        .map(|i| scale * ((i as f64 + 1.0) * 0.37 + (coord as f64) * 0.13).sin())
        .collect();
    let v1: Vec<f64> = (0..(bond_dim * d1 * bond_dim))
        .map(|i| ((i as f64 + 2.0) * 0.29 - (coord as f64) * 0.17).cos())
        .collect();
    let v2: Vec<f64> = (0..(bond_dim * d2))
        .map(|i| ((i as f64 + 3.0) * 0.41 + (coord as f64) * 0.11).sin())
        .collect();

    let tree = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0.clone(), b01.clone()], v0).unwrap(),
            IdxTensor::from_dense(vec![b01, s1.clone(), b12.clone()], v1).unwrap(),
            IdxTensor::from_dense(vec![b12, s2.clone()], v2).unwrap(),
        ],
        vec![0usize, 1, 2],
    )
    .unwrap();
    let projector = Projector::from_pairs([(s0.clone(), coord)]).unwrap();
    SubDomainTreeTN::new(tree, projector).unwrap()
}

fn make_chain_patch_c64(
    s0: &DynIndex,
    s1: &DynIndex,
    s2: &DynIndex,
    bond_dim: usize,
    coord: usize,
    scale: f64,
) -> SubDomainTreeTN<usize> {
    let b01 = DynIndex::new_dyn(bond_dim);
    let b12 = DynIndex::new_dyn(bond_dim);
    let d0 = s0.dim();
    let d1 = s1.dim();
    let d2 = s2.dim();

    let v0: Vec<Complex64> = (0..(d0 * bond_dim))
        .map(|i| {
            let re = scale * ((i as f64 + 1.0) * 0.37 + (coord as f64) * 0.13).sin();
            let im = scale * ((i as f64 + 1.5) * 0.23 - (coord as f64) * 0.19).cos();
            Complex64::new(re, im)
        })
        .collect();
    let v1: Vec<Complex64> = (0..(bond_dim * d1 * bond_dim))
        .map(|i| {
            let re = ((i as f64 + 2.0) * 0.29 - (coord as f64) * 0.17).cos();
            let im = ((i as f64 + 2.5) * 0.31 + (coord as f64) * 0.07).sin();
            Complex64::new(re, im)
        })
        .collect();
    let v2: Vec<Complex64> = (0..(bond_dim * d2))
        .map(|i| {
            let re = ((i as f64 + 3.0) * 0.41 + (coord as f64) * 0.11).sin();
            let im = ((i as f64 + 3.5) * 0.19 - (coord as f64) * 0.23).cos();
            Complex64::new(re, im)
        })
        .collect();

    let tree = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0.clone(), b01.clone()], v0).unwrap(),
            IdxTensor::from_dense(vec![b01, s1.clone(), b12.clone()], v1).unwrap(),
            IdxTensor::from_dense(vec![b12, s2.clone()], v2).unwrap(),
        ],
        vec![0usize, 1, 2],
    )
    .unwrap();
    let projector = Projector::from_pairs([(s0.clone(), coord)]).unwrap();
    SubDomainTreeTN::new(tree, projector).unwrap()
}

fn make_patch_f32(site: &DynIndex, coord: usize, vals: Vec<f32>) -> SubDomainTreeTN<usize> {
    let tree = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(vec![site.clone()], vals).unwrap()],
        vec![0usize],
    )
    .unwrap();
    SubDomainTreeTN::new(
        tree,
        Projector::from_pairs([(site.clone(), coord)]).unwrap(),
    )
    .unwrap()
}

fn make_patch_c32(site: &DynIndex, coord: usize, vals: Vec<Complex32>) -> SubDomainTreeTN<usize> {
    let tree = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(vec![site.clone()], vals).unwrap()],
        vec![0usize],
    )
    .unwrap();
    SubDomainTreeTN::new(
        tree,
        Projector::from_pairs([(site.clone(), coord)]).unwrap(),
    )
    .unwrap()
}

fn assert_partitions_bit_identical_f64(
    left: &PartitionedTreeTN<usize>,
    right: &PartitionedTreeTN<usize>,
) {
    assert_eq!(left.len(), right.len());
    assert_eq!(left.coverage(), right.coverage());
    for ((lp, lpatch), (rp, rpatch)) in left.iter().zip(right.iter()) {
        assert_eq!(lp, rp);
        let lv: Vec<u64> = lpatch
            .data()
            .to_dense()
            .unwrap()
            .to_vec::<f64>()
            .unwrap()
            .into_iter()
            .map(f64::to_bits)
            .collect();
        let rv: Vec<u64> = rpatch
            .data()
            .to_dense()
            .unwrap()
            .to_vec::<f64>()
            .unwrap()
            .into_iter()
            .map(f64::to_bits)
            .collect();
        assert_eq!(lv, rv);
    }
}

fn assert_partitions_bit_identical_c64(
    left: &PartitionedTreeTN<usize>,
    right: &PartitionedTreeTN<usize>,
) {
    assert_eq!(left.len(), right.len());
    assert_eq!(left.coverage(), right.coverage());
    for ((lp, lpatch), (rp, rpatch)) in left.iter().zip(right.iter()) {
        assert_eq!(lp, rp);
        let lv: Vec<(u64, u64)> = lpatch
            .data()
            .to_dense()
            .unwrap()
            .to_vec::<Complex64>()
            .unwrap()
            .into_iter()
            .map(|z| (z.re.to_bits(), z.im.to_bits()))
            .collect();
        let rv: Vec<(u64, u64)> = rpatch
            .data()
            .to_dense()
            .unwrap()
            .to_vec::<Complex64>()
            .unwrap()
            .into_iter()
            .map(|z| (z.re.to_bits(), z.im.to_bits()))
            .collect();
        assert_eq!(lv, rv);
    }
}

fn assert_patch_scalars_bit_identical(left: &[(Projector, f64)], right: &[(Projector, f64)]) {
    assert_eq!(left.len(), right.len());
    for ((lp, lv), (rp, rv)) in left.iter().zip(right.iter()) {
        assert_eq!(lp, rp);
        assert_eq!(lv.to_bits(), rv.to_bits());
    }
}

#[test]
fn bit_identical_across_serial_and_lanes_f64_uneven_cost() {
    let s0 = DynIndex::new_dyn(4);
    let s1 = DynIndex::new_dyn(3);
    let s2 = DynIndex::new_dyn(2);

    // Deliberately uneven bond dimensions (1 vs 8) and non-canonical insertion order.
    let bond_dims = [8usize, 1, 6, 2];
    let left = PartitionedTreeTN::from_subdomains(vec![
        make_chain_patch_f64(&s0, &s1, &s2, bond_dims[3], 3, 1.5),
        make_chain_patch_f64(&s0, &s1, &s2, bond_dims[0], 0, 2.0),
        make_chain_patch_f64(&s0, &s1, &s2, bond_dims[2], 2, 0.75),
        make_chain_patch_f64(&s0, &s1, &s2, bond_dims[1], 1, 1.25),
    ])
    .unwrap();
    let right = PartitionedTreeTN::from_subdomains(vec![
        make_chain_patch_f64(&s0, &s1, &s2, bond_dims[2], 2, 0.5),
        make_chain_patch_f64(&s0, &s1, &s2, bond_dims[1], 1, 1.1),
        make_chain_patch_f64(&s0, &s1, &s2, bond_dims[3], 3, 0.9),
        make_chain_patch_f64(&s0, &s1, &s2, bond_dims[0], 0, 1.7),
    ])
    .unwrap();

    let serial_conj = left.conj().unwrap();
    let serial_norm_sq = left.norm_squared().unwrap();
    let serial_norm = left.norm().unwrap();
    let serial_patch_norms = left.patch_norms().unwrap();
    let serial_patch_distances = left.patch_distances(&right).unwrap();

    for lane_count in [1usize, 2, 4] {
        let mut lanes = make_lanes(lane_count);
        let lanes_conj = left.conj_on_lanes(&mut lanes).unwrap();
        let lanes_norm_sq = left.norm_squared_on_lanes(&mut lanes).unwrap();
        let lanes_norm = left.norm_on_lanes(&mut lanes).unwrap();
        let lanes_patch_norms = left.patch_norms_on_lanes(&mut lanes).unwrap();
        let lanes_patch_distances = left.patch_distances_on_lanes(&right, &mut lanes).unwrap();

        assert_partitions_bit_identical_f64(&serial_conj, &lanes_conj);
        assert_eq!(serial_norm_sq.to_bits(), lanes_norm_sq.to_bits());
        assert_eq!(serial_norm.to_bits(), lanes_norm.to_bits());
        assert_patch_scalars_bit_identical(&serial_patch_norms, &lanes_patch_norms);
        assert_patch_scalars_bit_identical(&serial_patch_distances, &lanes_patch_distances);
    }
}

#[test]
fn bit_identical_across_serial_and_lanes_c64_uneven_cost() {
    let s0 = DynIndex::new_dyn(4);
    let s1 = DynIndex::new_dyn(3);
    let s2 = DynIndex::new_dyn(2);

    let bond_dims = [7usize, 1, 5, 2];
    let left = PartitionedTreeTN::from_subdomains(vec![
        make_chain_patch_c64(&s0, &s1, &s2, bond_dims[2], 2, 1.3),
        make_chain_patch_c64(&s0, &s1, &s2, bond_dims[0], 0, 2.1),
        make_chain_patch_c64(&s0, &s1, &s2, bond_dims[3], 3, 0.8),
        make_chain_patch_c64(&s0, &s1, &s2, bond_dims[1], 1, 1.6),
    ])
    .unwrap();
    let right = PartitionedTreeTN::from_subdomains(vec![
        make_chain_patch_c64(&s0, &s1, &s2, bond_dims[1], 1, 1.0),
        make_chain_patch_c64(&s0, &s1, &s2, bond_dims[3], 3, 0.4),
        make_chain_patch_c64(&s0, &s1, &s2, bond_dims[0], 0, 1.9),
        make_chain_patch_c64(&s0, &s1, &s2, bond_dims[2], 2, 0.6),
    ])
    .unwrap();

    let serial_conj = left.conj().unwrap();
    let serial_norm_sq = left.norm_squared().unwrap();
    let serial_norm = left.norm().unwrap();
    let serial_patch_norms = left.patch_norms().unwrap();
    let serial_patch_distances = left.patch_distances(&right).unwrap();

    for lane_count in [1usize, 2, 4] {
        let mut lanes = make_lanes(lane_count);
        let lanes_conj = left.conj_on_lanes(&mut lanes).unwrap();
        let lanes_norm_sq = left.norm_squared_on_lanes(&mut lanes).unwrap();
        let lanes_norm = left.norm_on_lanes(&mut lanes).unwrap();
        let lanes_patch_norms = left.patch_norms_on_lanes(&mut lanes).unwrap();
        let lanes_patch_distances = left.patch_distances_on_lanes(&right, &mut lanes).unwrap();

        assert_partitions_bit_identical_c64(&serial_conj, &lanes_conj);
        assert_eq!(serial_norm_sq.to_bits(), lanes_norm_sq.to_bits());
        assert_eq!(serial_norm.to_bits(), lanes_norm.to_bits());
        assert_patch_scalars_bit_identical(&serial_patch_norms, &lanes_patch_norms);
        assert_patch_scalars_bit_identical(&serial_patch_distances, &lanes_patch_distances);
    }
}

#[test]
fn bit_identical_for_f32_and_c32() {
    let site = DynIndex::new_dyn(2);

    let left_f32 = PartitionedTreeTN::from_subdomains(vec![
        make_patch_f32(&site, 0, vec![3.0, 0.0]),
        make_patch_f32(&site, 1, vec![0.0, 4.0]),
    ])
    .unwrap();
    let right_f32 = PartitionedTreeTN::from_subdomains(vec![
        make_patch_f32(&site, 0, vec![1.0, 0.0]),
        make_patch_f32(&site, 1, vec![0.0, 1.0]),
    ])
    .unwrap();

    let left_c32 = PartitionedTreeTN::from_subdomains(vec![
        make_patch_c32(
            &site,
            0,
            vec![Complex32::new(3.0, -2.0), Complex32::new(0.0, 0.0)],
        ),
        make_patch_c32(
            &site,
            1,
            vec![Complex32::new(0.0, 0.0), Complex32::new(-1.0, 4.0)],
        ),
    ])
    .unwrap();
    let right_c32 = PartitionedTreeTN::from_subdomains(vec![
        make_patch_c32(
            &site,
            0,
            vec![Complex32::new(1.0, 1.0), Complex32::new(0.0, 0.0)],
        ),
        make_patch_c32(
            &site,
            1,
            vec![Complex32::new(0.0, 0.0), Complex32::new(2.0, -1.0)],
        ),
    ])
    .unwrap();

    let mut lanes = make_lanes(2);

    assert_eq!(
        left_f32
            .conj()
            .unwrap()
            .to_treetn()
            .unwrap()
            .to_dense()
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        left_f32
            .conj_on_lanes(&mut lanes)
            .unwrap()
            .to_treetn()
            .unwrap()
            .to_dense()
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    );
    assert_eq!(
        left_f32.norm_squared().unwrap().to_bits(),
        left_f32
            .norm_squared_on_lanes(&mut lanes)
            .unwrap()
            .to_bits()
    );
    assert_eq!(
        left_f32.norm().unwrap().to_bits(),
        left_f32.norm_on_lanes(&mut lanes).unwrap().to_bits()
    );
    assert_patch_scalars_bit_identical(
        &left_f32.patch_norms().unwrap(),
        &left_f32.patch_norms_on_lanes(&mut lanes).unwrap(),
    );
    assert_patch_scalars_bit_identical(
        &left_f32.patch_distances(&right_f32).unwrap(),
        &left_f32
            .patch_distances_on_lanes(&right_f32, &mut lanes)
            .unwrap(),
    );

    assert_eq!(
        left_c32
            .conj()
            .unwrap()
            .to_treetn()
            .unwrap()
            .to_dense()
            .unwrap()
            .to_vec::<Complex32>()
            .unwrap(),
        left_c32
            .conj_on_lanes(&mut lanes)
            .unwrap()
            .to_treetn()
            .unwrap()
            .to_dense()
            .unwrap()
            .to_vec::<Complex32>()
            .unwrap()
    );
    assert_eq!(
        left_c32.norm_squared().unwrap().to_bits(),
        left_c32
            .norm_squared_on_lanes(&mut lanes)
            .unwrap()
            .to_bits()
    );
    assert_eq!(
        left_c32.norm().unwrap().to_bits(),
        left_c32.norm_on_lanes(&mut lanes).unwrap().to_bits()
    );
    assert_patch_scalars_bit_identical(
        &left_c32.patch_norms().unwrap(),
        &left_c32.patch_norms_on_lanes(&mut lanes).unwrap(),
    );
    assert_patch_scalars_bit_identical(
        &left_c32.patch_distances(&right_c32).unwrap(),
        &left_c32
            .patch_distances_on_lanes(&right_c32, &mut lanes)
            .unwrap(),
    );
}

#[test]
fn empty_partitions_and_coverage_preservation() {
    let empty_a = PartitionedTreeTN::<usize>::new();
    let empty_b = PartitionedTreeTN::<usize>::new();
    let mut lanes = make_lanes(2);

    assert!(empty_a.conj_on_lanes(&mut lanes).unwrap().is_empty());
    assert_eq!(
        empty_a.norm_squared_on_lanes(&mut lanes).unwrap().to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        empty_a.norm_on_lanes(&mut lanes).unwrap().to_bits(),
        0.0_f64.to_bits()
    );
    assert!(empty_a.patch_norms_on_lanes(&mut lanes).unwrap().is_empty());
    assert!(empty_a
        .patch_distances_on_lanes(&empty_b, &mut lanes)
        .unwrap()
        .is_empty());

    // Partial coverage: conj_on_lanes preserves coverage; norm_on_lanes / norm_squared_on_lanes
    // reject partial coverage with OutsideCoverage; patch_norms_on_lanes succeeds.
    let site = DynIndex::new_dyn(2);
    let p0 = Projector::from_pairs([(site.clone(), 0)]).unwrap();
    let tree = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(
            vec![site.clone()],
            vec![Complex64::new(3.0, 4.0), Complex64::new(0.0, 0.0)],
        )
        .unwrap()],
        vec![0usize],
    )
    .unwrap();
    let partial =
        PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(tree, p0.clone()).unwrap())
            .unwrap()
            .with_coverage(vec![p0.clone()])
            .unwrap();

    let conj_partial = partial.conj_on_lanes(&mut lanes).unwrap();
    assert_eq!(conj_partial.coverage(), partial.coverage());
    assert_partitions_bit_identical_c64(&partial.conj().unwrap(), &conj_partial);

    assert!(matches!(
        partial.norm_squared_on_lanes(&mut lanes),
        Err(PartitionedTreeTNError::OutsideCoverage { .. })
    ));
    assert!(matches!(
        partial.norm_on_lanes(&mut lanes),
        Err(PartitionedTreeTNError::OutsideCoverage { .. })
    ));
    assert_patch_scalars_bit_identical(
        &partial.patch_norms().unwrap(),
        &partial.patch_norms_on_lanes(&mut lanes).unwrap(),
    );
}

#[test]
fn patch_distances_on_lanes_preserves_canonical_typed_errors() {
    let s0 = DynIndex::new_dyn(4);
    let s1 = DynIndex::new_dyn(2);
    let s2 = DynIndex::new_dyn(2);

    // 1. LayoutMismatch when both operands have exclusive keys: canonical earliest key wins.
    let p0 = Projector::from_pairs([(s0.clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(s0.clone(), 1)]).unwrap();
    let p2 = Projector::from_pairs([(s0.clone(), 2)]).unwrap();
    let p3 = Projector::from_pairs([(s0.clone(), 3)]).unwrap();

    let left_layout = PartitionedTreeTN::from_subdomains(vec![
        make_chain_patch_f64(&s0, &s1, &s2, 1, 0, 1.0),
        make_chain_patch_f64(&s0, &s1, &s2, 1, 2, 1.0),
    ])
    .unwrap();
    let right_layout = PartitionedTreeTN::from_subdomains(vec![
        make_chain_patch_f64(&s0, &s1, &s2, 1, 1, 1.0),
        make_chain_patch_f64(&s0, &s1, &s2, 1, 3, 1.0),
    ])
    .unwrap();
    let serial_err = left_layout.patch_distances(&right_layout).unwrap_err();
    let expected_proj = match serial_err {
        PartitionedTreeTNError::LayoutMismatch { projector } => projector,
        other => panic!("expected LayoutMismatch, got {other:?}"),
    };
    assert_eq!(expected_proj, p0);

    // Also test when right has the earlier exclusive key (p1 vs p2).
    let left_later = PartitionedTreeTN::from_subdomains(vec![
        make_chain_patch_f64(&s0, &s1, &s2, 1, 2, 1.0),
        make_chain_patch_f64(&s0, &s1, &s2, 1, 3, 1.0),
    ])
    .unwrap();
    let right_earlier = PartitionedTreeTN::from_subdomains(vec![
        make_chain_patch_f64(&s0, &s1, &s2, 1, 1, 1.0),
        make_chain_patch_f64(&s0, &s1, &s2, 1, 3, 1.0),
    ])
    .unwrap();

    for lane_count in [1usize, 2, 4] {
        let mut lanes = make_lanes(lane_count);
        let err = left_layout
            .patch_distances_on_lanes(&right_layout, &mut lanes)
            .unwrap_err();
        assert!(matches!(
            err,
            PartitionedTreeTNError::LayoutMismatch { projector } if projector == p0
        ));
        let err2 = left_later
            .patch_distances_on_lanes(&right_earlier, &mut lanes)
            .unwrap_err();
        assert!(matches!(
            err2,
            PartitionedTreeTNError::LayoutMismatch { projector } if projector == p1
        ));
    }

    // 2. DTypeMismatch
    let site = DynIndex::new_dyn(2);
    let f64_part = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(
            TreeTN::from_tensors(
                vec![IdxTensor::from_dense(vec![site.clone()], vec![1.0_f64, 2.0]).unwrap()],
                vec![0usize],
            )
            .unwrap(),
            Projector::from_pairs([(site.clone(), 0)]).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    let c64_part = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(
            TreeTN::from_tensors(
                vec![IdxTensor::from_dense(
                    vec![site.clone()],
                    vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)],
                )
                .unwrap()],
                vec![0usize],
            )
            .unwrap(),
            Projector::from_pairs([(site.clone(), 0)]).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();

    // 3. TopologyMismatch (different node names)
    let topo_other = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(
            TreeTN::from_tensors(
                vec![IdxTensor::from_dense(vec![site.clone()], vec![1.0_f64, 2.0]).unwrap()],
                vec![99usize],
            )
            .unwrap(),
            Projector::from_pairs([(site.clone(), 0)]).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();

    // 4. SiteIndexMismatch (same projector on s0, different unprojected site index)
    let alt_site = DynIndex::new_dyn(2);
    let site_left = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(
            TreeTN::from_tensors(
                vec![
                    IdxTensor::from_dense(vec![site.clone(), s1.clone()], vec![1.0_f64; 4])
                        .unwrap(),
                ],
                vec![0usize],
            )
            .unwrap(),
            Projector::from_pairs([(site.clone(), 0)]).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    let site_right = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(
            TreeTN::from_tensors(
                vec![
                    IdxTensor::from_dense(vec![site.clone(), alt_site], vec![1.0_f64; 4]).unwrap(),
                ],
                vec![0usize],
            )
            .unwrap(),
            Projector::from_pairs([(site.clone(), 0)]).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();

    let mut lanes = make_lanes(2);
    assert!(matches!(
        f64_part.patch_distances_on_lanes(&c64_part, &mut lanes),
        Err(PartitionedTreeTNError::DTypeMismatch { .. })
    ));
    assert!(matches!(
        f64_part.patch_distances_on_lanes(&topo_other, &mut lanes),
        Err(PartitionedTreeTNError::TopologyMismatch)
    ));
    assert!(matches!(
        site_left.patch_distances_on_lanes(&site_right, &mut lanes),
        Err(PartitionedTreeTNError::SiteIndexMismatch)
    ));
    let _ = (p2, p3);
}

#[test]
fn all_five_methods_never_enter_default_backend() {
    let s0 = DynIndex::new_dyn(4);
    let s1 = DynIndex::new_dyn(2);
    let s2 = DynIndex::new_dyn(2);

    let left = PartitionedTreeTN::from_subdomains(vec![
        make_chain_patch_c64(&s0, &s1, &s2, 3, 0, 1.0),
        make_chain_patch_c64(&s0, &s1, &s2, 1, 1, 2.0),
        make_chain_patch_c64(&s0, &s1, &s2, 2, 2, 0.5),
        make_chain_patch_c64(&s0, &s1, &s2, 1, 3, 1.5),
    ])
    .unwrap();
    let right = PartitionedTreeTN::from_subdomains(vec![
        make_chain_patch_c64(&s0, &s1, &s2, 2, 0, 0.8),
        make_chain_patch_c64(&s0, &s1, &s2, 1, 1, 1.2),
        make_chain_patch_c64(&s0, &s1, &s2, 3, 2, 0.3),
        make_chain_patch_c64(&s0, &s1, &s2, 1, 3, 1.1),
    ])
    .unwrap();

    let expected_conj = left.conj().unwrap();
    let expected_norm_sq = left.norm_squared().unwrap();
    let expected_norm = left.norm().unwrap();
    let expected_patch_norms = left.patch_norms().unwrap();
    let expected_patch_distances = left.patch_distances(&right).unwrap();

    // Hold the process-global default backend lock on a background thread and run
    // all 5 `_on_lanes` methods on a worker thread bounded by a 5s deadline so
    // any accidental global-backend entry fails promptly instead of deadlocking.
    let (locked_tx, locked_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let holder = std::thread::spawn(move || {
        with_default_backend(|_global| {
            let _ = locked_tx.send(());
            let _ = release_rx.recv();
        });
    });

    locked_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("timed out acquiring process-global default backend lock");

    let (done_tx, done_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let mut lanes = make_lanes(2);
        let conj = left.conj_on_lanes(&mut lanes).unwrap();
        let norm_sq = left.norm_squared_on_lanes(&mut lanes).unwrap();
        let norm = left.norm_on_lanes(&mut lanes).unwrap();
        let patch_norms = left.patch_norms_on_lanes(&mut lanes).unwrap();
        let patch_distances = left.patch_distances_on_lanes(&right, &mut lanes).unwrap();
        let _ = done_tx.send((conj, norm_sq, norm, patch_norms, patch_distances));
    });

    let result = done_rx.recv_timeout(Duration::from_secs(5));
    let _ = release_tx.send(());
    holder.join().expect("backend holder thread panicked");
    worker.join().expect("lanes worker thread panicked");

    let (conj, norm_sq, norm, patch_norms, patch_distances) =
        result.expect("one of the 5 _on_lanes methods blocked on the process-global backend");

    assert_partitions_bit_identical_c64(&expected_conj, &conj);
    assert_eq!(expected_norm_sq.to_bits(), norm_sq.to_bits());
    assert_eq!(expected_norm.to_bits(), norm.to_bits());
    assert_patch_scalars_bit_identical(&expected_patch_norms, &patch_norms);
    assert_patch_scalars_bit_identical(&expected_patch_distances, &patch_distances);
}

/// Build a two-node patch on site `k`: node 0 carries the site index and a
/// dim-1 bond, node 1 carries only the dim-1 bond. With `implicit_tail`, node 1 is
/// an implicit-identity node, so the patch exercises the private
/// implicit-identity path of the `_on_lanes` / `_on_session` forms.
fn make_two_node_patch_c64(
    k: &DynIndex,
    coord: usize,
    implicit_tail: bool,
    seed: f64,
) -> SubDomainTreeTN<usize> {
    let bond = DynIndex::new_dyn(1);
    let head: Vec<Complex64> = (0..k.dim())
        .map(|i| Complex64::new(seed + i as f64, 0.5 * i as f64 - seed))
        .collect();
    let tail = if implicit_tail {
        vec![Complex64::new(1.0, 0.0)]
    } else {
        vec![Complex64::new(-0.25, seed)]
    };
    let tree = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![k.clone(), bond.clone()], head).unwrap(),
            IdxTensor::from_dense(vec![bond], tail).unwrap(),
        ],
        vec![0usize, 1],
    )
    .unwrap();
    let projector = Projector::from_pairs([(k.clone(), coord)]).unwrap();
    if implicit_tail {
        SubDomainTreeTN::with_implicit_identity_nodes(tree, projector, [1usize]).unwrap()
    } else {
        SubDomainTreeTN::new(tree, projector).unwrap()
    }
}

/// A partition with several patches, one of them an implicit-identity patch,
/// and with coverage attached.
fn make_mixed_covered_partition() -> (PartitionedTreeTN<usize>, Projector, Projector) {
    let k = DynIndex::new_dyn(2);
    let p0 = Projector::from_pairs([(k.clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(k.clone(), 1)]).unwrap();
    let partition = PartitionedTreeTN::from_subdomains(vec![
        make_two_node_patch_c64(&k, 0, false, 1.0),
        make_two_node_patch_c64(&k, 1, true, 2.0),
    ])
    .unwrap()
    .with_coverage(vec![p0.clone(), p1.clone()])
    .unwrap();
    (partition, p0, p1)
}

#[test]
fn conj_on_session_matches_conj_with_implicit_identity_and_coverage() {
    let (partition, p0, p1) = make_mixed_covered_partition();
    assert!(partition.get(&p1).unwrap().has_implicit_identity_nodes());

    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let conj_session = partition.conj_on_session(&mut session).unwrap();

    assert_eq!(conj_session.coverage(), partition.coverage());
    assert!(conj_session.get(&p1).unwrap().has_implicit_identity_nodes());
    assert_partitions_bit_identical_c64(&partition.conj().unwrap(), &conj_session);

    // An empty partition returns an empty partition with its coverage.
    let empty = PartitionedTreeTN::<usize>::new()
        .with_coverage(vec![p0.clone()])
        .unwrap();
    let empty_conj = empty.conj_on_session(&mut session).unwrap();
    assert!(empty_conj.is_empty());
    assert_eq!(empty_conj.coverage(), empty.coverage());
}

#[test]
fn conj_on_session_inside_a_lane_item_never_enters_default_backend() {
    let (left, _p0, _p1) = make_mixed_covered_partition();
    let expected_conj = left.conj().unwrap();

    // Hold the process-global default backend lock on a background thread and run
    // conj_on_session inside a lane item on a worker thread bounded by a 5s
    // deadline, so any accidental global-backend entry fails promptly instead
    // of deadlocking (the lane-scope guard of #1665 panics on such an entry).
    let (locked_tx, locked_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let holder = std::thread::spawn(move || {
        with_default_backend(|_global| {
            let _ = locked_tx.send(());
            let _ = release_rx.recv();
        });
    });

    locked_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("timed out acquiring process-global default backend lock");

    let (done_tx, done_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let mut lanes = make_lanes(2);
        let inner = left.clone();
        // Inside a lane item the item's Session is the only admissible backend:
        // a dependent conj_on_session on it must not trip the lane-scope guard.
        let mapped = left
            .try_map_patches_on_lanes(
                |patch, session| {
                    let conj = inner.conj_on_session(session)?;
                    Ok(conj.get(patch.projector()).unwrap().clone())
                },
                &mut lanes,
            )
            .unwrap();
        let _ = done_tx.send(mapped);
    });

    let result = done_rx.recv_timeout(Duration::from_secs(5));
    let _ = release_tx.send(());
    holder.join().expect("backend holder thread panicked");
    worker.join().expect("lanes worker thread panicked");

    let mapped =
        result.expect("conj_on_session blocked on the process-global backend inside a lane item");
    assert_partitions_bit_identical_c64(&expected_conj, &mapped);
}
