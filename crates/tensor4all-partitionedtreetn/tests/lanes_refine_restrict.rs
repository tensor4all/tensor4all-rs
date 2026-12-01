use std::time::Duration;

use hataori_tenferro::TenferroLanes;
use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tensor4all_core::{DynIndex, IdxTensor, TensorElement};
use tensor4all_partitionedtreetn::{
    PartitionedTreeTN, PartitionedTreeTNError, Projector, SubDomainTreeTN,
};
use tensor4all_tensorbackend::with_default_backend;
use tensor4all_treetn::TreeTN;

fn make_lanes(count: usize) -> TenferroLanes {
    TenferroLanes::new((0..count).map(|_| CpuEngine::serial()).collect())
        .expect("lane pool construction must succeed")
}

fn dense_bits(tensor: &IdxTensor) -> Vec<u64> {
    if let Ok(v) = tensor.to_vec::<f64>() {
        return v.into_iter().map(f64::to_bits).collect();
    }
    if let Ok(v) = tensor.to_vec::<Complex64>() {
        return v
            .into_iter()
            .flat_map(|c| [c.re.to_bits(), c.im.to_bits()])
            .collect();
    }
    if let Ok(v) = tensor.to_vec::<f32>() {
        return v.into_iter().map(|x| u64::from(x.to_bits())).collect();
    }
    if let Ok(v) = tensor.to_vec::<Complex32>() {
        return v
            .into_iter()
            .flat_map(|c| [u64::from(c.re.to_bits()), u64::from(c.im.to_bits())])
            .collect();
    }
    panic!("unsupported tensor dtype in test helper");
}

fn assert_partitions_bit_identical(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
) {
    assert_eq!(actual.len(), expected.len());
    assert_eq!(actual.coverage(), expected.coverage());

    let actual_entries: Vec<_> = actual.iter().collect();
    let expected_entries: Vec<_> = expected.iter().collect();
    assert_eq!(actual_entries.len(), expected_entries.len());

    for ((act_proj, act_patch), (exp_proj, exp_patch)) in
        actual_entries.into_iter().zip(expected_entries)
    {
        assert_eq!(act_proj, exp_proj);
        assert_eq!(act_patch.projector(), exp_patch.projector());
        assert_eq!(act_patch.data().link_dims(), exp_patch.data().link_dims());

        let act_dense = act_patch
            .data()
            .to_dense()
            .expect("actual patch dense conversion");
        let exp_dense = exp_patch
            .data()
            .to_dense()
            .expect("expected patch dense conversion");
        assert_eq!(act_dense.indices(), exp_dense.indices());
        assert_eq!(dense_bits(&act_dense), dense_bits(&exp_dense));
    }
}

/// Build a 2-site TreeTN over `(s0, s1)` with bond dimension `bond_dim`.
fn make_two_site_tree<T: TensorElement>(
    s0: &DynIndex,
    s1: &DynIndex,
    bond_dim: usize,
    left_vals: Vec<T>,
    right_vals: Vec<T>,
) -> TreeTN<IdxTensor, usize> {
    let bond = DynIndex::new_dyn(bond_dim);
    TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0.clone(), bond.clone()], left_vals).unwrap(),
            IdxTensor::from_dense(vec![bond, s1.clone()], right_vals).unwrap(),
        ],
        vec![0usize, 1usize],
    )
    .unwrap()
}

/// Build a partition with uneven-cost patches (different bond dims: 1, 3, 2)
/// so lanes experience asymmetric work per patch.
fn make_uneven_partition<T: TensorElement>(
    s0: &DynIndex,
    s1: &DynIndex,
    make_val: impl Fn(usize) -> T,
) -> PartitionedTreeTN<usize> {
    let d0 = s0.dim;
    let d1 = s1.dim;
    let build_patch = |proj: Projector, bond_dim: usize, offset: usize| {
        let left: Vec<T> = (0..(d0 * bond_dim)).map(|i| make_val(offset + i)).collect();
        let right: Vec<T> = (0..(bond_dim * d1))
            .map(|i| make_val(offset + 100 + i))
            .collect();
        let tree = make_two_site_tree(s0, s1, bond_dim, left, right);
        SubDomainTreeTN::new(tree, proj).unwrap()
    };

    // Patch 0: s0=0 (coarse on s1, bond_dim=3)
    // Patch 1: s0=1, s1=0 (fine, bond_dim=1)
    // Patch 2: s0=1, s1=1 (fine, bond_dim=2)
    // Patch 3: s0=2 (coarse on s1, bond_dim=4)
    PartitionedTreeTN::from_subdomains(vec![
        build_patch(Projector::from_pairs([(s0.clone(), 0)]).unwrap(), 3, 1),
        build_patch(
            Projector::from_pairs([(s0.clone(), 1), (s1.clone(), 0)]).unwrap(),
            1,
            20,
        ),
        build_patch(
            Projector::from_pairs([(s0.clone(), 1), (s1.clone(), 1)]).unwrap(),
            2,
            40,
        ),
        build_patch(Projector::from_pairs([(s0.clone(), 2)]).unwrap(), 4, 60),
    ])
    .unwrap()
}

fn check_refine_and_restrict_parity<T: TensorElement>(make_val: impl Fn(usize) -> T) {
    let s0 = DynIndex::new_dyn(3);
    let s1 = DynIndex::new_dyn(2);
    let partition = make_uneven_partition(&s0, &s1, &make_val);

    // Refine layout: splits s0=0 into two fine patches, keeps s0=1, s1=0, drops s0=1, s1=1,
    // splits s0=2 into two fine patches.
    let refine_layout = vec![
        Projector::from_pairs([(s0.clone(), 0), (s1.clone(), 0)]).unwrap(),
        Projector::from_pairs([(s0.clone(), 0), (s1.clone(), 1)]).unwrap(),
        Projector::from_pairs([(s0.clone(), 1), (s1.clone(), 0)]).unwrap(),
        Projector::from_pairs([(s0.clone(), 2), (s1.clone(), 0)]).unwrap(),
        Projector::from_pairs([(s0.clone(), 2), (s1.clone(), 1)]).unwrap(),
    ];
    let serial_refined = partition.refine_to(&refine_layout).unwrap();
    assert_eq!(serial_refined.len(), 5);

    // Restrict selection: splits s0=0 on s1, selects s0=1 coarsely (keeps both fine patches),
    // drops s0=2.
    let restrict_selection = vec![
        Projector::from_pairs([(s0.clone(), 0), (s1.clone(), 0)]).unwrap(),
        Projector::from_pairs([(s0.clone(), 0), (s1.clone(), 1)]).unwrap(),
        Projector::from_pairs([(s0.clone(), 1)]).unwrap(),
    ];
    let serial_restricted = partition.restrict(&restrict_selection).unwrap();
    assert_eq!(serial_restricted.len(), 4);

    for lane_count in [1usize, 2, 4] {
        let mut lanes = make_lanes(lane_count);
        let lanes_refined = partition
            .refine_to_on_lanes(&refine_layout, &mut lanes)
            .unwrap();
        assert_partitions_bit_identical(&lanes_refined, &serial_refined);

        let lanes_restricted = partition
            .restrict_on_lanes(&restrict_selection, &mut lanes)
            .unwrap();
        assert_partitions_bit_identical(&lanes_restricted, &serial_restricted);
    }
}

#[test]
fn refine_and_restrict_on_lanes_bit_identical_f64() {
    check_refine_and_restrict_parity(|i| (i as f64) * 0.375 - 1.25);
}

#[test]
fn refine_and_restrict_on_lanes_bit_identical_c64() {
    check_refine_and_restrict_parity(|i| {
        Complex64::new((i as f64) * 0.25 - 1.0, -(i as f64) * 0.125 + 0.5)
    });
}

#[test]
fn refine_and_restrict_on_lanes_bit_identical_f32() {
    check_refine_and_restrict_parity(|i| (i as f32) * 0.375 - 1.25);
}

#[test]
fn refine_and_restrict_on_lanes_bit_identical_c32() {
    check_refine_and_restrict_parity(|i| {
        Complex32::new((i as f32) * 0.25 - 1.0, -(i as f32) * 0.125 + 0.5)
    });
}

#[test]
fn refine_to_on_lanes_empty_non_intersecting_overlapping_and_coverage() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let mut lanes = make_lanes(2);

    // Empty partition
    let empty: PartitionedTreeTN<usize> = PartitionedTreeTN::new();
    let p00 = Projector::from_pairs([(s0.clone(), 0), (s1.clone(), 0)]).unwrap();
    let p01 = Projector::from_pairs([(s0.clone(), 0), (s1.clone(), 1)]).unwrap();
    let p10 = Projector::from_pairs([(s0.clone(), 1), (s1.clone(), 0)]).unwrap();
    assert_partitions_bit_identical(
        &empty
            .refine_to_on_lanes(std::slice::from_ref(&p00), &mut lanes)
            .unwrap(),
        &empty.refine_to(std::slice::from_ref(&p00)).unwrap(),
    );

    // Non-empty partition with explicit coverage
    let tree = make_two_site_tree(
        &s0,
        &s1,
        2,
        vec![1.0_f64, 2.0, 3.0, 4.0],
        vec![0.5_f64, -1.0, 2.0, 1.5],
    );
    let p0 = Projector::from_pairs([(s0.clone(), 0)]).unwrap();
    let partition =
        PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(tree, p0.clone()).unwrap())
            .unwrap()
            .with_coverage(vec![p0.clone()])
            .unwrap();

    // Empty layout
    assert_partitions_bit_identical(
        &partition.refine_to_on_lanes(&[], &mut lanes).unwrap(),
        &partition.refine_to(&[]).unwrap(),
    );

    // Non-intersecting layout drops patches
    let dropped_lanes = partition
        .refine_to_on_lanes(std::slice::from_ref(&p10), &mut lanes)
        .unwrap();
    let dropped_serial = partition.refine_to(std::slice::from_ref(&p10)).unwrap();
    assert!(dropped_lanes.is_empty());
    assert_partitions_bit_identical(&dropped_lanes, &dropped_serial);

    // Coarse-to-fine splitting with coverage preserved
    let layout = vec![p00.clone(), p01.clone()];
    let split_lanes = partition.refine_to_on_lanes(&layout, &mut lanes).unwrap();
    let split_serial = partition.refine_to(&layout).unwrap();
    assert_eq!(split_lanes.len(), 2);
    assert_partitions_bit_identical(&split_lanes, &split_serial);

    // Overlapping / duplicate layout rejected
    let dup = vec![p00.clone(), p00];
    assert!(matches!(
        partition.refine_to_on_lanes(&dup, &mut lanes),
        Err(PartitionedTreeTNError::OverlappingProjectors)
    ));
    let overlap = vec![p0, p01];
    assert!(matches!(
        partition.refine_to_on_lanes(&overlap, &mut lanes),
        Err(PartitionedTreeTNError::OverlappingProjectors)
    ));
}

#[test]
fn restrict_on_lanes_validation_order_coverage_empty_and_splitting() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let foreign = DynIndex::new_dyn(2);
    let mut lanes = make_lanes(2);

    let tree = make_two_site_tree(
        &s0,
        &s1,
        2,
        vec![1.0_f64, 2.0, 3.0, 4.0],
        vec![0.5_f64, -1.0, 2.0, 1.5],
    );
    let p0 = Projector::from_pairs([(s0.clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(s0.clone(), 1)]).unwrap();
    let p00 = Projector::from_pairs([(s0.clone(), 0), (s1.clone(), 0)]).unwrap();
    let p01 = Projector::from_pairs([(s0.clone(), 0), (s1.clone(), 1)]).unwrap();

    let partial =
        PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(tree.clone(), p0.clone()).unwrap())
            .unwrap()
            .with_coverage(vec![p0.clone()])
            .unwrap();

    // Site-space validation (ProjectorIndexNotFound) MUST happen BEFORE coverage check (OutsideCoverage).
    let foreign_proj = Projector::from_pairs([(foreign, 0)]).unwrap();
    assert!(matches!(
        partial.restrict_on_lanes(std::slice::from_ref(&foreign_proj), &mut lanes),
        Err(PartitionedTreeTNError::ProjectorIndexNotFound { .. })
    ));
    assert!(matches!(
        partial.restrict(&[foreign_proj]),
        Err(PartitionedTreeTNError::ProjectorIndexNotFound { .. })
    ));

    // OutsideCoverage when site index is valid but outside coverage
    assert!(matches!(
        partial.restrict_on_lanes(std::slice::from_ref(&p1), &mut lanes),
        Err(PartitionedTreeTNError::OutsideCoverage { .. })
    ));

    // Overlapping selection rejected
    assert!(matches!(
        partial.restrict_on_lanes(&[p0.clone(), p00.clone()], &mut lanes),
        Err(PartitionedTreeTNError::OverlappingProjectors)
    ));

    // Empty selection -> empty partition with Some([]) coverage
    let empty_sel_lanes = partial.restrict_on_lanes(&[], &mut lanes).unwrap();
    let empty_sel_serial = partial.restrict(&[]).unwrap();
    assert!(empty_sel_lanes.is_empty());
    assert_eq!(empty_sel_lanes.coverage().map(<[_]>::len), Some(0));
    assert_partitions_bit_identical(&empty_sel_lanes, &empty_sel_serial);

    // Empty partition
    let empty: PartitionedTreeTN<usize> = PartitionedTreeTN::new();
    assert_partitions_bit_identical(
        &empty
            .restrict_on_lanes(std::slice::from_ref(&p0), &mut lanes)
            .unwrap(),
        &empty.restrict(std::slice::from_ref(&p0)).unwrap(),
    );

    // Whole-domain selection on full-coverage partition keeps coverage == None
    let full =
        PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(tree, p0.clone()).unwrap()).unwrap();
    let all_lanes = full
        .restrict_on_lanes(&[Projector::new()], &mut lanes)
        .unwrap();
    let all_serial = full.restrict(&[Projector::new()]).unwrap();
    assert_eq!(all_lanes.coverage(), None);
    assert_partitions_bit_identical(&all_lanes, &all_serial);

    // Splitting: one patch coarser on s1 split by fine selection
    let split_lanes = partial.restrict_on_lanes(&[p00, p01], &mut lanes).unwrap();
    let split_serial = partial
        .restrict(&[
            Projector::from_pairs([(s0.clone(), 0), (s1.clone(), 0)]).unwrap(),
            Projector::from_pairs([(s0, 0), (s1, 1)]).unwrap(),
        ])
        .unwrap();
    assert_eq!(split_lanes.len(), 2);
    assert_partitions_bit_identical(&split_lanes, &split_serial);
}

#[test]
fn refine_to_on_lanes_preserves_canonical_first_error_order_across_lane_counts() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let foreign_a = DynIndex::new_dyn(2);
    let wrong_dim_s0 = DynIndex::new(s0.id, 3);
    let tree = make_two_site_tree(
        &s0,
        &s1,
        2,
        vec![1.0_f64, 2.0, 3.0, 4.0],
        vec![0.5_f64, -1.0, 2.0, 1.5],
    );
    let partition = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            tree.clone(),
            Projector::from_pairs([(s0.clone(), 0)]).unwrap(),
        )
        .unwrap(),
        SubDomainTreeTN::new(tree, Projector::from_pairs([(s0.clone(), 1)]).unwrap()).unwrap(),
    ])
    .unwrap();

    // Pairwise-disjoint layout where entry 0 is valid, entry 1 has ProjectorIndexNotFound,
    // and entry 2 has SiteIndexMismatch. Canonical first error must be ProjectorIndexNotFound.
    let layout_a = vec![
        Projector::from_pairs([(s0.clone(), 0), (s1.clone(), 0)]).unwrap(),
        Projector::from_pairs([(s0.clone(), 0), (s1.clone(), 1), (foreign_a.clone(), 0)]).unwrap(),
        Projector::from_pairs([(wrong_dim_s0.clone(), 1)]).unwrap(),
    ];
    assert!(matches!(
        partition.refine_to(&layout_a),
        Err(PartitionedTreeTNError::ProjectorIndexNotFound { .. })
    ));
    for lane_count in [1usize, 2, 4] {
        let mut lanes = make_lanes(lane_count);
        assert!(matches!(
            partition.refine_to_on_lanes(&layout_a, &mut lanes),
            Err(PartitionedTreeTNError::ProjectorIndexNotFound { .. })
        ));
    }

    // Reverse error order: SiteIndexMismatch before ProjectorIndexNotFound.
    let layout_b = vec![
        Projector::from_pairs([(wrong_dim_s0, 0)]).unwrap(),
        Projector::from_pairs([(s0, 1), (foreign_a, 0)]).unwrap(),
    ];
    assert!(matches!(
        partition.refine_to(&layout_b),
        Err(PartitionedTreeTNError::SiteIndexMismatch)
    ));
    for lane_count in [1usize, 2, 4] {
        let mut lanes = make_lanes(lane_count);
        assert!(matches!(
            partition.refine_to_on_lanes(&layout_b, &mut lanes),
            Err(PartitionedTreeTNError::SiteIndexMismatch)
        ));
    }
}

#[test]
fn refine_and_restrict_on_lanes_never_enter_global_default_backend() {
    let s0 = DynIndex::new_dyn(3);
    let s1 = DynIndex::new_dyn(2);
    let partition = make_uneven_partition(&s0, &s1, |i| (i as f64) * 0.5 + 1.0);

    let refine_layout = vec![
        Projector::from_pairs([(s0.clone(), 0), (s1.clone(), 0)]).unwrap(),
        Projector::from_pairs([(s0.clone(), 0), (s1.clone(), 1)]).unwrap(),
        Projector::from_pairs([(s0.clone(), 1), (s1.clone(), 0)]).unwrap(),
        Projector::from_pairs([(s0.clone(), 2), (s1.clone(), 0)]).unwrap(),
    ];
    let restrict_selection = vec![
        Projector::from_pairs([(s0.clone(), 0), (s1.clone(), 0)]).unwrap(),
        Projector::from_pairs([(s0.clone(), 1)]).unwrap(),
    ];

    let serial_refined = partition.refine_to(&refine_layout).unwrap();
    let serial_restricted = partition.restrict(&restrict_selection).unwrap();

    let (locked_tx, locked_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let holder = std::thread::spawn(move || {
        with_default_backend(|_global| {
            let _ = locked_tx.send(());
            let _ = release_rx.recv();
        });
    });
    locked_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("timed out acquiring process-global default backend lock");

    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let worker_partition = partition.clone();
    let worker_refine_layout = refine_layout.clone();
    let worker_restrict_selection = restrict_selection.clone();
    let worker = std::thread::spawn(move || {
        let mut lanes = make_lanes(2);
        let refined = worker_partition
            .refine_to_on_lanes(&worker_refine_layout, &mut lanes)
            .unwrap();
        let restricted = worker_partition
            .restrict_on_lanes(&worker_restrict_selection, &mut lanes)
            .unwrap();
        let _ = done_tx.send((refined, restricted));
    });

    let recv_result = done_rx.recv_timeout(Duration::from_secs(5));
    let _ = release_tx.send(());
    holder
        .join()
        .expect("default-backend holder thread panicked");
    let (lanes_refined, lanes_restricted) = recv_result.expect(
        "timed out waiting for lane dispatch while process-global default backend was held",
    );
    worker.join().expect("lane worker thread panicked");

    assert_partitions_bit_identical(&lanes_refined, &serial_refined);
    assert_partitions_bit_identical(&lanes_restricted, &serial_restricted);
}

#[test]
fn refine_and_restrict_on_lanes_sparse_grid_and_non_intersecting_error_parity() {
    let s0 = DynIndex::new_dyn(8);
    let s1 = DynIndex::new_dyn(8);
    let foreign = DynIndex::new_dyn(2);
    let tree = make_two_site_tree(
        &s0,
        &s1,
        1,
        (0..8).map(|i| (i as f64) + 1.0).collect(),
        (0..8).map(|i| (i as f64) * 0.5 + 0.25).collect(),
    );

    // 64 disjoint patches (8 x 8), refined/restricted against 64 disjoint projectors
    // (only 64 intersecting pairs out of 4,096 total pairs).
    let mut patches = Vec::with_capacity(64);
    let mut layout = Vec::with_capacity(64);
    for i in 0..8 {
        for j in 0..8 {
            let proj = Projector::from_pairs([(s0.clone(), i), (s1.clone(), j)]).unwrap();
            patches.push(SubDomainTreeTN::new(tree.clone(), proj.clone()).unwrap());
            layout.push(proj);
        }
    }
    let partition = PartitionedTreeTN::from_subdomains(patches).unwrap();
    let serial_refined = partition.refine_to(&layout).unwrap();
    let serial_restricted = partition.restrict(&layout).unwrap();

    let mut lanes = make_lanes(4);
    let lanes_refined = partition.refine_to_on_lanes(&layout, &mut lanes).unwrap();
    let lanes_restricted = partition.restrict_on_lanes(&layout, &mut lanes).unwrap();
    assert_eq!(lanes_refined.len(), 64);
    assert_eq!(lanes_restricted.len(), 64);
    assert_partitions_bit_identical(&lanes_refined, &serial_refined);
    assert_partitions_bit_identical(&lanes_restricted, &serial_restricted);

    // Non-intersecting invalid projector still fails identically to serial `refine_to`.
    let invalid_non_intersecting = vec![
        Projector::from_pairs([(s0.clone(), 0), (s1.clone(), 0)]).unwrap(),
        Projector::from_pairs([(s0.clone(), 7), (s1.clone(), 7), (foreign, 0)]).unwrap(),
    ];
    assert!(matches!(
        partition.refine_to(&invalid_non_intersecting),
        Err(PartitionedTreeTNError::ProjectorIndexNotFound { .. })
    ));
    assert!(matches!(
        partition.refine_to_on_lanes(&invalid_non_intersecting, &mut lanes),
        Err(PartitionedTreeTNError::ProjectorIndexNotFound { .. })
    ));

    // Also test against a partition that has NO `(7, 7)` patch so the invalid
    // projector is strictly disjoint from every stored patch.
    let only_00 = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(tree, Projector::from_pairs([(s0, 0), (s1, 0)]).unwrap()).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        only_00.refine_to(&invalid_non_intersecting),
        Err(PartitionedTreeTNError::ProjectorIndexNotFound { .. })
    ));
    assert!(matches!(
        only_00.refine_to_on_lanes(&invalid_non_intersecting, &mut lanes),
        Err(PartitionedTreeTNError::ProjectorIndexNotFound { .. })
    ));
}
