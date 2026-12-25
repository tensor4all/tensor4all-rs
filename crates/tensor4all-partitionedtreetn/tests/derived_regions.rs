//! Integration tests for derived-region metadata and refusal-by-default (#1517).

use hataori_tenferro::TenferroLanes;
use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tensor4all_core::{AnyScalar, ColMajorArrayRef, DynIndex, IdxTensor, TensorIndex};
use tensor4all_partitionedtreetn::reconstruction::ReconstructionTarget;
use tensor4all_partitionedtreetn::{
    DerivationKind, DerivedRegion, DerivedTag, PartitionedContractionOptions, PartitionedTreeTN,
    PartitionedTreeTNError, Projector, SubDomainTreeTN,
};
use tensor4all_treetn::{SumEngine, TreeTN, TruncationOptions};

fn make_single_site_partition(
    site: &DynIndex,
    values: Vec<f64>,
    coord: usize,
) -> PartitionedTreeTN<usize> {
    let tree = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(vec![site.clone()], values).unwrap()],
        vec![0usize],
    )
    .unwrap();
    let patch = SubDomainTreeTN::new(
        tree,
        Projector::from_pairs([(site.clone(), coord)]).unwrap(),
    )
    .unwrap();
    PartitionedTreeTN::from_subdomain(patch).unwrap()
}

fn make_two_site_partition(
    s0: &DynIndex,
    s1: &DynIndex,
    values: Vec<f64>,
    fixed: &[(DynIndex, usize)],
) -> PartitionedTreeTN<usize> {
    let tree = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(vec![s0.clone(), s1.clone()], values).unwrap()],
        vec![0usize],
    )
    .unwrap();
    let patch =
        SubDomainTreeTN::new(tree, Projector::from_pairs(fixed.iter().cloned()).unwrap()).unwrap();
    PartitionedTreeTN::from_subdomain(patch).unwrap()
}

fn lanes() -> TenferroLanes {
    TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap()
}

fn assert_derived_err<T: std::fmt::Debug>(
    res: tensor4all_partitionedtreetn::Result<T>,
    expected_proj: &Projector,
    expected_tag: DerivedTag,
    expected_name: &str,
    expected_kind: DerivationKind,
) {
    let err = res.expect_err("expected DerivedRegion error");
    let msg = err.to_string();
    assert!(
        msg.contains(expected_name),
        "Display message should contain tag_name {expected_name:?}: {msg}"
    );
    match err {
        PartitionedTreeTNError::DerivedRegion {
            projector,
            tag,
            tag_name,
            kind,
        } => {
            assert_eq!(&projector, expected_proj);
            assert_eq!(tag, expected_tag);
            assert_eq!(tag_name, expected_name);
            assert_eq!(kind, expected_kind);
        }
        other => panic!("expected DerivedRegion, got {other:?}"),
    }
}

#[test]
fn empty_derived_regions_is_bit_for_bit_identical() {
    let s0 = DynIndex::new_dyn(2);
    let base = make_single_site_partition(&s0, vec![3.0, 4.0], 0);
    let with_empty = base.clone().with_derived_regions(vec![]).unwrap();

    assert!(base.derived_regions().is_empty());
    assert!(with_empty.derived_regions().is_empty());

    assert_eq!(
        base.norm().unwrap().to_bits(),
        with_empty.norm().unwrap().to_bits()
    );
    assert_eq!(
        base.norm_squared().unwrap().to_bits(),
        with_empty.norm_squared().unwrap().to_bits()
    );

    let mut l = lanes();
    assert_eq!(
        base.norm_on_lanes(&mut l).unwrap().to_bits(),
        with_empty.norm_on_lanes(&mut l).unwrap().to_bits()
    );

    let dense_base = base.to_dense::<f64>().unwrap().to_vec::<f64>().unwrap();
    let dense_empty = with_empty
        .to_dense::<f64>()
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    assert_eq!(
        dense_base.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        dense_empty.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn with_derived_regions_canonicalizes_and_rejects_overlaps() {
    let s0 = DynIndex::new_dyn(4);
    let p0 = Projector::from_pairs([(s0.clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(s0.clone(), 1)]).unwrap();
    let p2 = Projector::from_pairs([(s0.clone(), 2)]).unwrap();
    let p3 = Projector::from_pairs([(s0.clone(), 3)]).unwrap();

    let base = make_single_site_partition(&s0, vec![1.0, 2.0, 3.0, 4.0], 0);

    // Overlap with stored patch p0 -> rejected
    let err = base
        .clone()
        .with_derived_regions(vec![DerivedRegion {
            target: p0.clone(),
            sources: vec![p1.clone()],
            tag: DerivedTag(1),
            tag_name: "overlap_stored".to_string(),
            kind: DerivationKind::Exact,
        }])
        .unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::OverlappingProjectors));

    // Overlap between two derived targets -> rejected
    let err = base
        .clone()
        .with_derived_regions(vec![
            DerivedRegion {
                target: p1.clone(),
                sources: vec![p0.clone()],
                tag: DerivedTag(1),
                tag_name: "a".to_string(),
                kind: DerivationKind::Exact,
            },
            DerivedRegion {
                target: p1.clone(),
                sources: vec![p0.clone()],
                tag: DerivedTag(2),
                tag_name: "b".to_string(),
                kind: DerivationKind::Approximate,
            },
        ])
        .unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::OverlappingProjectors));

    // Overlap with region outside coverage -> rejected
    let covered = base
        .clone()
        .with_coverage(vec![p0.clone(), p1.clone()])
        .unwrap();
    let err = covered
        .with_derived_regions(vec![DerivedRegion {
            target: p2.clone(),
            sources: vec![p0.clone()],
            tag: DerivedTag(1),
            tag_name: "outside_cov".to_string(),
            kind: DerivationKind::Exact,
        }])
        .unwrap_err();
    assert!(matches!(
        err,
        PartitionedTreeTNError::OutsideCoverage { .. }
    ));

    // Multiple coexisting tags (Exact + Approximate) canonicalized in order
    let with_two = base
        .with_derived_regions(vec![
            DerivedRegion {
                target: p3.clone(),
                sources: vec![p2.clone(), p0.clone()],
                tag: DerivedTag(20),
                tag_name: "approx_rule".to_string(),
                kind: DerivationKind::Approximate,
            },
            DerivedRegion {
                target: p1.clone(),
                sources: vec![p0.clone()],
                tag: DerivedTag(10),
                tag_name: "exact_rule".to_string(),
                kind: DerivationKind::Exact,
            },
        ])
        .unwrap();
    assert_eq!(with_two.derived_regions().len(), 2);
    assert_eq!(with_two.derived_regions()[0].target, p1);
    assert_eq!(with_two.derived_regions()[0].tag, DerivedTag(10));
    assert_eq!(with_two.derived_regions()[0].kind, DerivationKind::Exact);
    assert_eq!(with_two.derived_regions()[1].target, p3);
    assert_eq!(with_two.derived_regions()[1].tag, DerivedTag(20));
    assert_eq!(
        with_two.derived_regions()[1].kind,
        DerivationKind::Approximate
    );
    // Sources canonicalized
    assert_eq!(with_two.derived_regions()[1].sources, vec![p0.clone(), p2]);

    // without_derived_tag removes only the matching tag
    let only_approx = with_two.without_derived_tag(DerivedTag(10));
    assert_eq!(only_approx.derived_regions().len(), 1);
    assert_eq!(only_approx.derived_regions()[0].tag, DerivedTag(20));
}

#[test]
fn refuses_norm_and_summary_reads() {
    let s0 = DynIndex::new_dyn(2);
    let p0 = Projector::from_pairs([(s0.clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(s0.clone(), 1)]).unwrap();
    let clean = make_single_site_partition(&s0, vec![3.0, 4.0], 0);
    let derived = clean
        .clone()
        .with_derived_regions(vec![DerivedRegion {
            target: p1.clone(),
            sources: vec![p0],
            tag: DerivedTag(7),
            tag_name: "mirror".to_string(),
            kind: DerivationKind::Exact,
        }])
        .unwrap();
    let mut l = lanes();

    assert_derived_err(
        derived.norm(),
        &p1,
        DerivedTag(7),
        "mirror",
        DerivationKind::Exact,
    );
    assert_derived_err(
        derived.norm_squared(),
        &p1,
        DerivedTag(7),
        "mirror",
        DerivationKind::Exact,
    );
    assert_derived_err(
        derived.norm_on_lanes(&mut l),
        &p1,
        DerivedTag(7),
        "mirror",
        DerivationKind::Exact,
    );
    assert_derived_err(
        derived.norm_squared_on_lanes(&mut l),
        &p1,
        DerivedTag(7),
        "mirror",
        DerivationKind::Exact,
    );
    assert_derived_err(
        derived.patch_norms(),
        &p1,
        DerivedTag(7),
        "mirror",
        DerivationKind::Exact,
    );
    assert_derived_err(
        derived.patch_norms_on_lanes(&mut l),
        &p1,
        DerivedTag(7),
        "mirror",
        DerivationKind::Exact,
    );
    assert_derived_err(
        derived.patch_distances(&clean),
        &p1,
        DerivedTag(7),
        "mirror",
        DerivationKind::Exact,
    );
    assert_derived_err(
        clean.patch_distances(&derived),
        &p1,
        DerivedTag(7),
        "mirror",
        DerivationKind::Exact,
    );
    assert_derived_err(
        derived.patch_distances_on_lanes(&clean, &mut l),
        &p1,
        DerivedTag(7),
        "mirror",
        DerivationKind::Exact,
    );
    // Input untouched
    assert_eq!(derived.len(), 1);
    assert_eq!(derived.derived_regions().len(), 1);
}

#[test]
fn refuses_add_and_axpby() {
    let s0 = DynIndex::new_dyn(2);
    let p0 = Projector::from_pairs([(s0.clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(s0.clone(), 1)]).unwrap();
    let clean = make_single_site_partition(&s0, vec![1.0, 2.0], 0);
    let derived = clean
        .clone()
        .with_derived_regions(vec![DerivedRegion {
            target: p1.clone(),
            sources: vec![p0],
            tag: DerivedTag(3),
            tag_name: "extrap".to_string(),
            kind: DerivationKind::Approximate,
        }])
        .unwrap();
    let mut l = lanes();
    let trunc = TruncationOptions::default();

    assert_derived_err(
        derived.add(&clean),
        &p1,
        DerivedTag(3),
        "extrap",
        DerivationKind::Approximate,
    );
    assert_derived_err(
        clean.add(&derived),
        &p1,
        DerivedTag(3),
        "extrap",
        DerivationKind::Approximate,
    );
    assert_derived_err(
        derived.add_on_lanes(&clean, None, &mut l),
        &p1,
        DerivedTag(3),
        "extrap",
        DerivationKind::Approximate,
    );
    assert_derived_err(
        derived.add_truncated(&clean, &0usize, trunc),
        &p1,
        DerivedTag(3),
        "extrap",
        DerivationKind::Approximate,
    );
    assert_derived_err(
        derived.add_truncated_on_lanes(&clean, &0usize, trunc, None, &mut l),
        &p1,
        DerivedTag(3),
        "extrap",
        DerivationKind::Approximate,
    );
    assert_derived_err(
        derived.axpby_truncated(
            AnyScalar::new_real(1.0),
            &clean,
            AnyScalar::new_real(1.0),
            &0usize,
            trunc,
        ),
        &p1,
        DerivedTag(3),
        "extrap",
        DerivationKind::Approximate,
    );
    assert_derived_err(
        derived.axpby_truncated_on_lanes(
            AnyScalar::new_real(1.0),
            &clean,
            AnyScalar::new_real(1.0),
            &0usize,
            trunc,
            None,
            &mut l,
        ),
        &p1,
        DerivedTag(3),
        "extrap",
        DerivationKind::Approximate,
    );
}

#[test]
fn refuses_contract_and_contract_selected() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let p0 = Projector::from_pairs([(s0.clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(s0.clone(), 1)]).unwrap();
    let left = make_two_site_partition(&s0, &s1, vec![1.0, 2.0, 3.0, 4.0], &[(s0.clone(), 0)])
        .with_derived_regions(vec![DerivedRegion {
            target: p1.clone(),
            sources: vec![p0.clone()],
            tag: DerivedTag(9),
            tag_name: "sym".to_string(),
            kind: DerivationKind::Exact,
        }])
        .unwrap();
    let right = make_single_site_partition(&s1, vec![1.0, 1.0], 0);
    let opts = PartitionedContractionOptions::default();
    let mut l = lanes();

    assert_derived_err(
        left.contract(&right, &0usize, opts.clone()),
        &p1,
        DerivedTag(9),
        "sym",
        DerivationKind::Exact,
    );
    assert_derived_err(
        left.contract_on_lanes(&right, &0usize, opts.clone(), None, &mut l),
        &p1,
        DerivedTag(9),
        "sym",
        DerivationKind::Exact,
    );
    assert_derived_err(
        left.contract_selected(&right, &0usize, opts.clone(), std::slice::from_ref(&p1)),
        &p1,
        DerivedTag(9),
        "sym",
        DerivationKind::Exact,
    );
    assert_derived_err(
        left.contract_selected_on_lanes(
            &right,
            &0usize,
            opts.clone(),
            std::slice::from_ref(&p1),
            None,
            &mut l,
        ),
        &p1,
        DerivedTag(9),
        "sym",
        DerivationKind::Exact,
    );
    // Disjoint wanted projector succeeds
    let ok = left
        .contract_selected(&right, &0usize, opts, &[p0])
        .unwrap();
    assert_eq!(ok.len(), 1);
}

#[test]
fn refuses_evaluate_batched_on_derived_point() {
    let s0 = DynIndex::new_dyn(2);
    let p0 = Projector::from_pairs([(s0.clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(s0.clone(), 1)]).unwrap();
    let derived = make_single_site_partition(&s0, vec![5.0, 6.0], 0)
        .with_derived_regions(vec![DerivedRegion {
            target: p1.clone(),
            sources: vec![p0],
            tag: DerivedTag(11),
            tag_name: "eval_derived".to_string(),
            kind: DerivationKind::Exact,
        }])
        .unwrap();

    // Point in stored patch succeeds
    let pt_stored = [0usize];
    let shape = [1usize, 1usize];
    let vals = derived
        .evaluate_batched(
            std::slice::from_ref(&s0),
            ColMajorArrayRef::new(&pt_stored, &shape).unwrap(),
        )
        .unwrap();
    assert_eq!(vals, vec![AnyScalar::new_real(5.0)]);

    // Point in derived region refuses
    let pt_derived = [1usize];
    assert_derived_err(
        derived.evaluate_batched(
            std::slice::from_ref(&s0),
            ColMajorArrayRef::new(&pt_derived, &shape).unwrap(),
        ),
        &p1,
        DerivedTag(11),
        "eval_derived",
        DerivationKind::Exact,
    );

    // evaluate_batched_on_lanes mirrors evaluate_batched
    let mut l = lanes();
    let vals_lanes = derived
        .evaluate_batched_on_lanes(
            std::slice::from_ref(&s0),
            ColMajorArrayRef::new(&pt_stored, &shape).unwrap(),
            &mut l,
        )
        .unwrap();
    assert_eq!(vals_lanes, vec![AnyScalar::new_real(5.0)]);
    assert_derived_err(
        derived.evaluate_batched_on_lanes(
            std::slice::from_ref(&s0),
            ColMajorArrayRef::new(&pt_derived, &shape).unwrap(),
            &mut l,
        ),
        &p1,
        DerivedTag(11),
        "eval_derived",
        DerivationKind::Exact,
    );
}

#[test]
fn refuses_to_dense_and_to_treetn() {
    let s0 = DynIndex::new_dyn(2);
    let p0 = Projector::from_pairs([(s0.clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(s0.clone(), 1)]).unwrap();
    let derived = make_single_site_partition(&s0, vec![1.0, 2.0], 0)
        .with_derived_regions(vec![DerivedRegion {
            target: p1.clone(),
            sources: vec![p0],
            tag: DerivedTag(12),
            tag_name: "mat_derived".to_string(),
            kind: DerivationKind::Exact,
        }])
        .unwrap();

    assert_derived_err(
        derived.to_dense::<f64>(),
        &p1,
        DerivedTag(12),
        "mat_derived",
        DerivationKind::Exact,
    );
    assert_derived_err(
        derived.to_treetn(),
        &p1,
        DerivedTag(12),
        "mat_derived",
        DerivationKind::Exact,
    );
    assert_derived_err(
        derived.to_treetn_with(SumEngine::Binary),
        &p1,
        DerivedTag(12),
        "mat_derived",
        DerivationKind::Exact,
    );
}

#[test]
fn refuses_reconstruction_target_for_schedule_merge_refine() {
    let s0 = DynIndex::new_dyn(2);
    let p0 = Projector::from_pairs([(s0.clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(s0.clone(), 1)]).unwrap();
    let derived = make_single_site_partition(&s0, vec![1.0, 2.0], 0)
        .with_derived_regions(vec![DerivedRegion {
            target: p1.clone(),
            sources: vec![p0],
            tag: DerivedTag(13),
            tag_name: "fourier_derived".to_string(),
            kind: DerivationKind::Exact,
        }])
        .unwrap();
    let mut l = lanes();

    assert_derived_err(
        ReconstructionTarget::from_partition(&derived, &mut CpuEngine::serial()),
        &p1,
        DerivedTag(13),
        "fourier_derived",
        DerivationKind::Exact,
    );
    assert_derived_err(
        ReconstructionTarget::from_partition_on_lanes(&mut l, &derived),
        &p1,
        DerivedTag(13),
        "fourier_derived",
        DerivationKind::Exact,
    );
}

#[test]
fn carries_derived_regions_on_conj_scale_and_projector_preserving_map() {
    let s0 = DynIndex::new_dyn(2);
    let p0 = Projector::from_pairs([(s0.clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(s0.clone(), 1)]).unwrap();
    let tree = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(
            vec![s0.clone()],
            vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -4.0)],
        )
        .unwrap()],
        vec![0usize],
    )
    .unwrap();
    let base = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(tree, p0.clone()).unwrap())
        .unwrap()
        .with_derived_regions(vec![DerivedRegion {
            target: p1.clone(),
            sources: vec![p0.clone()],
            tag: DerivedTag(42),
            tag_name: "carried".to_string(),
            kind: DerivationKind::Exact,
        }])
        .unwrap();
    let mut l = lanes();

    assert_eq!(
        base.conj().unwrap().derived_regions(),
        base.derived_regions()
    );
    assert_eq!(
        base.conj_on_lanes(&mut l).unwrap().derived_regions(),
        base.derived_regions()
    );
    assert_eq!(
        base.scale(AnyScalar::new_real(2.0))
            .unwrap()
            .derived_regions(),
        base.derived_regions()
    );
    assert_eq!(
        base.scale_on_lanes(AnyScalar::new_real(2.0), &mut l)
            .unwrap()
            .derived_regions(),
        base.derived_regions()
    );

    // Projector-preserving try_map_patches carries derived_regions
    let mapped = base.try_map_patches(|patch| Ok(patch.clone())).unwrap();
    assert_eq!(mapped.derived_regions(), base.derived_regions());
    let mapped_lanes = base
        .try_map_patches_on_lanes(|patch, _| Ok(patch.clone()), &mut l)
        .unwrap();
    assert_eq!(mapped_lanes.derived_regions(), base.derived_regions());
    let mapped_partitions = PartitionedTreeTN::try_map_partitions_on_lanes(
        &[
            base.clone(),
            base.clone().without_derived_tag(DerivedTag(42)),
        ],
        |_, patch, _| Ok(patch.clone()),
        &mut l,
    )
    .unwrap();
    assert_eq!(
        mapped_partitions[0].derived_regions(),
        base.derived_regions()
    );
    assert!(mapped_partitions[1].derived_regions().is_empty());

    // Projector-changing try_map_patches refuses rather than silently dropping
    let new_s0 = DynIndex::new_dyn(2);
    let err = base.try_map_patches(|patch| {
        let data = patch
            .data()
            .replaceind(&s0, &new_s0)
            .map_err(PartitionedTreeTNError::from)?;
        SubDomainTreeTN::new(data, Projector::from_pairs([(new_s0.clone(), 0)])?)
    });
    assert_derived_err(err, &p1, DerivedTag(42), "carried", DerivationKind::Exact);

    // refine_to / restrict refuse if intersecting derived region, succeed if disjoint
    assert_derived_err(
        base.refine_to(&[p0.clone(), p1.clone()]),
        &p1,
        DerivedTag(42),
        "carried",
        DerivationKind::Exact,
    );
    assert_derived_err(
        base.restrict(std::slice::from_ref(&p1)),
        &p1,
        DerivedTag(42),
        "carried",
        DerivationKind::Exact,
    );
    assert_derived_err(
        base.restrict_on_lanes(std::slice::from_ref(&p1), &mut l),
        &p1,
        DerivedTag(42),
        "carried",
        DerivationKind::Exact,
    );
    assert_eq!(base.restrict(std::slice::from_ref(&p0)).unwrap().len(), 1);
    let refined = base.refine_to(std::slice::from_ref(&p0)).unwrap();
    assert_eq!(refined.len(), 1);
    // With coverage: None, refine_to onto a disjoint layout preserves derived_regions
    // so p1 cannot silently become zero.
    assert_eq!(refined.derived_regions(), base.derived_regions());
    assert_eq!(base.refine_to(&[p0]).unwrap().len(), 1);
}

#[test]
fn rejects_partial_derived_overlap_and_insert_append_into_derived() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let p0 = Projector::from_pairs([(s0.clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(s0.clone(), 1)]).unwrap();
    let p1_s10 = Projector::from_pairs([(s0.clone(), 1), (s1.clone(), 0)]).unwrap();

    let base = make_two_site_partition(&s0, &s1, vec![1.0, 2.0, 3.0, 4.0], &[(s0.clone(), 0)]);

    // Partial overlap between two derived targets: {s0:1} vs {s0:1, s1:0}
    let err = base
        .clone()
        .with_derived_regions(vec![
            DerivedRegion {
                target: p1.clone(),
                sources: vec![p0.clone()],
                tag: DerivedTag(1),
                tag_name: "coarse".to_string(),
                kind: DerivationKind::Exact,
            },
            DerivedRegion {
                target: p1_s10,
                sources: vec![p0.clone()],
                tag: DerivedTag(2),
                tag_name: "fine".to_string(),
                kind: DerivationKind::Approximate,
            },
        ])
        .unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::OverlappingProjectors));

    // insert / append / append_subdomains into a derived target are rejected
    let mut with_derived = base
        .with_derived_regions(vec![DerivedRegion {
            target: p1.clone(),
            sources: vec![p0],
            tag: DerivedTag(5),
            tag_name: "derived_p1".to_string(),
            kind: DerivationKind::Exact,
        }])
        .unwrap();
    let other_p1 = make_two_site_partition(&s0, &s1, vec![1.0, 2.0, 3.0, 4.0], &[(s0.clone(), 1)]);
    let patch_p1 = other_p1.get(&p1).unwrap().clone();

    assert!(matches!(
        with_derived.insert(patch_p1.clone()),
        Err(PartitionedTreeTNError::OverlappingProjectors)
    ));
    assert!(matches!(
        with_derived.append(other_p1),
        Err(PartitionedTreeTNError::OverlappingProjectors)
    ));
    assert!(matches!(
        with_derived.append_subdomains(vec![patch_p1]),
        Err(PartitionedTreeTNError::OverlappingProjectors)
    ));
}

#[test]
fn refuses_inner_adaptive_groups_map_rename_and_linsolve() {
    use tensor4all_partitionedtreetn::{
        contract_adaptive, contract_adaptive_selected, linsolve_route, partitioned_linsolve,
        partitioned_linsolve_on_lanes, truncate_adaptive, truncate_adaptive_on_lanes,
        BudgetAllocation, PatchingOptions,
    };
    use tensor4all_treetn::contraction::ContractionOptions;

    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let p0 = Projector::from_pairs([(s0.clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(s0.clone(), 1)]).unwrap();
    let p1_s10 = Projector::from_pairs([(s0.clone(), 1), (s1.clone(), 0)]).unwrap();

    let clean = make_two_site_partition(&s0, &s1, vec![1.0, 2.0, 3.0, 4.0], &[(s0.clone(), 0)]);
    let derived = clean
        .clone()
        .with_derived_regions(vec![DerivedRegion {
            target: p1_s10.clone(),
            sources: vec![p0.clone()],
            tag: DerivedTag(88),
            tag_name: "extra_holes".to_string(),
            kind: DerivationKind::Exact,
        }])
        .unwrap();
    let mut l = lanes();

    // 1. inner (both left and right)
    assert_derived_err(
        derived.inner(&clean),
        &p1_s10,
        DerivedTag(88),
        "extra_holes",
        DerivationKind::Exact,
    );
    assert_derived_err(
        clean.inner(&derived),
        &p1_s10,
        DerivedTag(88),
        "extra_holes",
        DerivationKind::Exact,
    );

    // 2. truncate_adaptive & truncate_adaptive_on_lanes
    assert_derived_err(
        truncate_adaptive(&derived, &0usize, 1e-12, BudgetAllocation::Norm, None),
        &p1_s10,
        DerivedTag(88),
        "extra_holes",
        DerivationKind::Exact,
    );
    assert_derived_err(
        truncate_adaptive_on_lanes(
            &mut l,
            &derived,
            &0usize,
            1e-12,
            BudgetAllocation::Norm,
            None,
            None,
        ),
        &p1_s10,
        DerivedTag(88),
        "extra_holes",
        DerivationKind::Exact,
    );

    // 3. try_map_patch_groups & try_map_patch_groups_on_lanes
    assert_derived_err(
        derived.try_map_patch_groups(std::slice::from_ref(&s0), |_, ps| {
            Ok(ps.iter().map(|p| (*p).clone()).collect())
        }),
        &p1_s10,
        DerivedTag(88),
        "extra_holes",
        DerivationKind::Exact,
    );
    assert_derived_err(
        derived.try_map_patch_groups_on_lanes(
            std::slice::from_ref(&s0),
            |_, ps, _| Ok(ps.iter().map(|p| (*p).clone()).collect()),
            &mut l,
        ),
        &p1_s10,
        DerivedTag(88),
        "extra_holes",
        DerivationKind::Exact,
    );

    // 4. contract_adaptive & contract_adaptive_selected
    let right = make_single_site_partition(&s1, vec![1.0, 1.0], 0);
    assert_derived_err(
        contract_adaptive(
            &derived,
            &right,
            &0usize,
            &ContractionOptions::default(),
            &PatchingOptions::default(),
        ),
        &p1_s10,
        DerivedTag(88),
        "extra_holes",
        DerivationKind::Exact,
    );
    assert_derived_err(
        contract_adaptive_selected(
            &derived,
            &right,
            &0usize,
            &ContractionOptions::default(),
            &PatchingOptions::default(),
            std::slice::from_ref(&p1),
        ),
        &p1_s10,
        DerivedTag(88),
        "extra_holes",
        DerivationKind::Exact,
    );

    // 5. try_map_patches(_on_lanes) renaming a non-projected site index fixed by a derived target
    let s1_new = DynIndex::new_dyn(2);
    let err = derived.try_map_patches(|patch| {
        let data = patch
            .data()
            .replaceind(&s1, &s1_new)
            .map_err(PartitionedTreeTNError::from)?;
        SubDomainTreeTN::new(data, patch.projector().clone())
    });
    assert_derived_err(
        err,
        &p1_s10,
        DerivedTag(88),
        "extra_holes",
        DerivationKind::Exact,
    );
    let err_lanes = derived.try_map_patches_on_lanes(
        |patch, session| {
            let data = patch
                .data()
                .replaceind(&s1, &s1_new)
                .map_err(PartitionedTreeTNError::from)?;
            SubDomainTreeTN::new_on_session(data, patch.projector().clone(), session)
        },
        &mut l,
    );
    assert_derived_err(
        err_lanes,
        &p1_s10,
        DerivedTag(88),
        "extra_holes",
        DerivationKind::Exact,
    );

    // 6. linsolve_route, partitioned_linsolve & partitioned_linsolve_on_lanes (operator-derived
    // and rhs-derived)
    for (operator, rhs) in [(&derived, &clean), (&clean, &derived)] {
        assert_derived_err(
            linsolve_route(operator, rhs, None, None),
            &p1_s10,
            DerivedTag(88),
            "extra_holes",
            DerivationKind::Exact,
        );
    }
    assert_derived_err(
        partitioned_linsolve(
            &derived,
            &clean,
            clean.clone(),
            &0usize,
            tensor4all_treetn::LinsolveOptions::default(),
            None,
            None,
        ),
        &p1_s10,
        DerivedTag(88),
        "extra_holes",
        DerivationKind::Exact,
    );
    assert_derived_err(
        partitioned_linsolve(
            &clean,
            &derived,
            clean.clone(),
            &0usize,
            tensor4all_treetn::LinsolveOptions::default(),
            None,
            None,
        ),
        &p1_s10,
        DerivedTag(88),
        "extra_holes",
        DerivationKind::Exact,
    );
    assert_derived_err(
        partitioned_linsolve_on_lanes(
            &mut l,
            &derived,
            &clean,
            clean.clone(),
            &0usize,
            tensor4all_treetn::LinsolveOptions::default(),
            None,
            None,
            None,
        ),
        &p1_s10,
        DerivedTag(88),
        "extra_holes",
        DerivationKind::Exact,
    );
    assert_derived_err(
        partitioned_linsolve_on_lanes(
            &mut l,
            &clean,
            &derived,
            clean.clone(),
            &0usize,
            tensor4all_treetn::LinsolveOptions::default(),
            None,
            None,
            None,
        ),
        &p1_s10,
        DerivedTag(88),
        "extra_holes",
        DerivationKind::Exact,
    );

    // 7. merge_sibling_patches refuses derived regions
    use tensor4all_partitionedtreetn::adaptive_interpolation::{
        merge_sibling_patches, PatchErrorBound, PatchedInterpolationError, SiblingPatchMergeOptions,
    };
    let merge_err = merge_sibling_patches(
        derived.clone(),
        vec![PatchErrorBound::new(p0.clone(), 0.0)],
        std::slice::from_ref(&s0),
        1e-6,
        &0usize,
        &SiblingPatchMergeOptions::new(4),
    )
    .expect_err("expected DerivedRegion refusal from merge_sibling_patches");
    assert!(matches!(
        merge_err,
        PatchedInterpolationError::Partition {
            source: PartitionedTreeTNError::DerivedRegion {
                tag: DerivedTag(88),
                kind: DerivationKind::Exact,
                ..
            }
        }
    ));

    // 8. patched_elementwise_on_lanes & merge_siblings refuse derived regions
    use tensor4all_partitionedtreetn::adaptive_interpolation::{
        merge_siblings, patched_elementwise_on_lanes, PatchedInterpolationOptions,
        SiblingMergeOptions,
    };
    use tensor4all_treetci::TreeTciInterpolator;
    use tensor4all_treetn::interpolation::{PointwiseElementwise, Product};

    let engine = TreeTciInterpolator::default();
    let mut interp_opts = PatchedInterpolationOptions::new(4);
    interp_opts.patch_order = vec![s0.clone()];
    interp_opts.tolerance.rtol = 0.0;
    interp_opts.tolerance.atol = 1e-6;
    let elem_err = patched_elementwise_on_lanes::<f64, _, _, _, _>(
        &mut l,
        &PointwiseElementwise(engine.clone()),
        &engine,
        &[&derived, &clean],
        &Product,
        &interp_opts,
    )
    .expect_err("expected DerivedRegion refusal from patched_elementwise_on_lanes");
    assert!(matches!(
        elem_err,
        PatchedInterpolationError::Partition {
            source: PartitionedTreeTNError::DerivedRegion {
                tag: DerivedTag(88),
                kind: DerivationKind::Exact,
                ..
            }
        }
    ));

    let mut interp_res = patched_elementwise_on_lanes::<f64, _, _, _, _>(
        &mut l,
        &PointwiseElementwise(engine.clone()),
        &engine,
        &[&clean, &clean],
        &Product,
        &interp_opts,
    )
    .unwrap();
    interp_res.partition = derived.clone();
    let merge_sib_err = merge_siblings(interp_res, &0usize, &SiblingMergeOptions::default())
        .expect_err("expected DerivedRegion refusal from merge_siblings");
    assert!(matches!(
        merge_sib_err,
        PatchedInterpolationError::Partition {
            source: PartitionedTreeTNError::DerivedRegion {
                tag: DerivedTag(88),
                kind: DerivationKind::Exact,
                ..
            }
        }
    ));
}

#[test]
fn validates_site_space_empty_attach_replaceind_and_remaining_refusals() {
    use tensor4all_partitionedtreetn::{contract_adaptive_with_report, PatchingOptions};
    use tensor4all_treetn::contraction::ContractionOptions;

    let x = DynIndex::new_dyn(2);
    let y = DynIndex::new_dyn(2);
    let px0 = Projector::from_pairs([(x.clone(), 0)]).unwrap();
    let px1 = Projector::from_pairs([(x.clone(), 1)]).unwrap();
    let py0 = Projector::from_pairs([(y.clone(), 0)]).unwrap();
    let py1 = Projector::from_pairs([(y.clone(), 1)]).unwrap();

    // 1. Empty-partition attach + mismatching insert/append/append_subdomains -> ProjectorIndexNotFound
    let empty_with_x = PartitionedTreeTN::<usize>::new()
        .with_derived_regions(vec![DerivedRegion {
            target: px1.clone(),
            sources: vec![px0.clone()],
            tag: DerivedTag(1),
            tag_name: "empty_x".to_string(),
            kind: DerivationKind::Exact,
        }])
        .unwrap();
    let y_part = make_single_site_partition(&y, vec![1.0, 2.0], 0);
    let y_patch = y_part.get(&py0).unwrap().clone();

    assert!(matches!(
        empty_with_x.clone().insert(y_patch.clone()),
        Err(PartitionedTreeTNError::ProjectorIndexNotFound { .. })
    ));
    assert!(matches!(
        empty_with_x.clone().append(y_part),
        Err(PartitionedTreeTNError::ProjectorIndexNotFound { .. })
    ));
    assert!(matches!(
        empty_with_x.clone().append_subdomains(vec![y_patch]),
        Err(PartitionedTreeTNError::ProjectorIndexNotFound { .. })
    ));

    // Matching insert succeeds and preserves derived_regions
    let x_part = make_single_site_partition(&x, vec![3.0, 4.0], 0);
    let x_patch = x_part.get(&px0).unwrap().clone();
    let mut matched = empty_with_x;
    matched.insert(x_patch).unwrap();
    assert_eq!(matched.len(), 1);
    assert_eq!(matched.derived_regions().len(), 1);

    // 2. Site-space validation errors on target and sources
    let err_missing_target = x_part
        .clone()
        .with_derived_regions(vec![DerivedRegion {
            target: py1.clone(),
            sources: vec![px0.clone()],
            tag: DerivedTag(2),
            tag_name: "bad_target".to_string(),
            kind: DerivationKind::Exact,
        }])
        .unwrap_err();
    assert!(matches!(
        err_missing_target,
        PartitionedTreeTNError::ProjectorIndexNotFound { .. }
    ));

    let err_missing_source = x_part
        .clone()
        .with_derived_regions(vec![DerivedRegion {
            target: px1.clone(),
            sources: vec![py0],
            tag: DerivedTag(3),
            tag_name: "bad_source".to_string(),
            kind: DerivationKind::Exact,
        }])
        .unwrap_err();
    assert!(matches!(
        err_missing_source,
        PartitionedTreeTNError::ProjectorIndexNotFound { .. }
    ));

    // Out-of-bounds coordinate is rejected at Projector construction
    assert!(matches!(
        Projector::from_pairs([(x.clone(), 2)]),
        Err(PartitionedTreeTNError::ProjectorCoordinateOutOfBounds {
            value: 2,
            dim: 2,
            ..
        })
    ));

    // Appending a partition that carries derived regions is rejected
    let mut target_part = x_part.clone();
    assert_derived_err(
        target_part.append(matched.clone()),
        &px1,
        DerivedTag(1),
        "empty_x",
        DerivationKind::Exact,
    );

    // 3. replaceind carries and renames derived regions
    let z = DynIndex::new_dyn(2);
    let replaced = matched.replaceind(&x, &z).unwrap();
    assert_eq!(replaced.derived_regions().len(), 1);
    assert_eq!(
        replaced.derived_regions()[0].target,
        Projector::from_pairs([(z.clone(), 1)]).unwrap()
    );
    assert_eq!(
        replaced.derived_regions()[0].sources,
        vec![Projector::from_pairs([(z, 0)]).unwrap()]
    );

    // 4. refine_to_on_lanes refusal
    let mut l = lanes();
    assert_derived_err(
        matched.refine_to_on_lanes(&[px0.clone(), px1.clone()], &mut l),
        &px1,
        DerivedTag(1),
        "empty_x",
        DerivationKind::Exact,
    );

    // 5. contract_adaptive_with_report refusal
    assert_derived_err(
        contract_adaptive_with_report(
            &matched,
            &x_part,
            &0usize,
            &ContractionOptions::default(),
            &PatchingOptions::default(),
        ),
        &px1,
        DerivedTag(1),
        "empty_x",
        DerivationKind::Exact,
    );
}
