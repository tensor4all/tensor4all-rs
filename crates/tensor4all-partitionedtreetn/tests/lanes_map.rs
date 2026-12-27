//! Tests for `PartitionedTreeTN::try_map_patches_on_lanes`,
//! `PartitionedTreeTN::try_map_patch_groups_on_lanes` (#1495, #1498) and
//! `PartitionedTreeTN::try_map_partitions_on_lanes` (#1736):
//! bit-for-bit parity with serial `try_map_patches` and
//! `try_map_patch_groups` across 1 and multiple lanes, intra-group sequential
//! canonical order, coverage preservation / rejection / drop, and typed error
//! preservation leaving `self` untouched.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use hataori_tenferro::TenferroLanes;
use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tensor4all_core::{
    diag_idx_tensor, AnyScalar, DynIndex, IdxTensor, IdxTensorError, TensorContractionLike,
    TensorIndex,
};
use tensor4all_partitionedtreetn::{
    truncate_adaptive_on_lanes, truncate_adaptive_on_session, BudgetAllocation, PartitionedTreeTN,
    PartitionedTreeTNError, Projector, SubDomainTreeTN,
};
use tensor4all_tensorbackend::{explicit::Session, with_default_backend};
use tensor4all_treetn::{TreeTN, TruncationOptions};

fn make_lanes(count: usize) -> TenferroLanes {
    let engines = (0..count).map(|_| CpuEngine::serial()).collect();
    TenferroLanes::new(engines).expect("one serial CpuEngine per lane")
}

/// Build a 3-node complex chain `(0 -- 1 -- 2)` with site indices `k` (node 0),
/// `s` (node 1), and `x` (node 2), and bond dimension `bond_dim`.
fn make_complex_chain(
    k: &DynIndex,
    s: &DynIndex,
    x: &DynIndex,
    bond_dim: usize,
    seed: f64,
) -> TreeTN<IdxTensor, usize> {
    let b01 = DynIndex::new_dyn(bond_dim);
    let b12 = DynIndex::new_dyn(bond_dim);

    let mut d0 = Vec::with_capacity(k.dim * bond_dim);
    for b in 0..bond_dim {
        for ik in 0..k.dim {
            let re = seed + 0.13 * (ik as f64) + 0.37 * (b as f64);
            let im = -0.21 * seed + 0.19 * (ik as f64) - 0.11 * (b as f64);
            d0.push(Complex64::new(re, im));
        }
    }

    let mut d1 = Vec::with_capacity(bond_dim * s.dim * bond_dim);
    for br in 0..bond_dim {
        for is in 0..s.dim {
            for bl in 0..bond_dim {
                let re = 0.5 + 0.07 * seed + 0.29 * (is as f64) + 0.17 * (bl as f64)
                    - 0.23 * (br as f64);
                let im = 0.11 * (is as f64) - 0.05 * (bl as f64) + 0.13 * (br as f64);
                d1.push(Complex64::new(re, im));
            }
        }
    }

    let mut d2 = Vec::with_capacity(bond_dim * x.dim);
    for ix in 0..x.dim {
        for b in 0..bond_dim {
            let re = 0.3 * seed - 0.41 * (ix as f64) + 0.31 * (b as f64);
            let im = 0.27 * (ix as f64) + 0.09 * (b as f64) - 0.15 * seed;
            d2.push(Complex64::new(re, im));
        }
    }

    let t0 = IdxTensor::from_dense(vec![k.clone(), b01.clone()], d0).unwrap();
    let t1 = IdxTensor::from_dense(vec![b01, s.clone(), b12.clone()], d1).unwrap();
    let t2 = IdxTensor::from_dense(vec![b12, x.clone()], d2).unwrap();
    TreeTN::from_tensors(vec![t0, t1, t2], vec![0usize, 1, 2]).unwrap()
}

/// Assert two partitions are bit-for-bit identical in keys, canonical order,
/// coverage, link dims, and every complex tensor entry across all nodes.
fn assert_partitions_bit_identical(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
) {
    assert_eq!(actual.coverage(), expected.coverage(), "coverage mismatch");
    assert_eq!(actual.len(), expected.len(), "patch count mismatch");

    let expected_keys: Vec<Projector> = expected.projectors().cloned().collect();
    let actual_keys: Vec<Projector> = actual.projectors().cloned().collect();
    assert_eq!(actual_keys, expected_keys, "projector keys mismatch");

    for key in &expected_keys {
        let a_patch = actual.get(key).expect("missing actual patch");
        let e_patch = expected.get(key).expect("missing expected patch");
        assert_eq!(
            a_patch.data().link_dims(),
            e_patch.data().link_dims(),
            "link_dims mismatch for {key:?}"
        );
        let mut nodes = e_patch.data().node_names();
        nodes.sort();
        for node in nodes {
            let a_idx = a_patch.data().node_index(&node).unwrap();
            let e_idx = e_patch.data().node_index(&node).unwrap();
            let a_vals = a_patch
                .data()
                .tensor(a_idx)
                .unwrap()
                .to_vec::<Complex64>()
                .unwrap();
            let e_vals = e_patch
                .data()
                .tensor(e_idx)
                .unwrap()
                .to_vec::<Complex64>()
                .unwrap();
            assert_eq!(a_vals.len(), e_vals.len(), "tensor len mismatch");
            for (i, (av, ev)) in a_vals.iter().zip(e_vals.iter()).enumerate() {
                assert_eq!(
                    av.re.to_bits(),
                    ev.re.to_bits(),
                    "real bit mismatch at patch {key:?} node {node} entry {i}"
                );
                assert_eq!(
                    av.im.to_bits(),
                    ev.im.to_bits(),
                    "imag bit mismatch at patch {key:?} node {node} entry {i}"
                );
            }
        }
    }
}

fn make_uneven_grouped_partition(
    k: &DynIndex,
    s: &DynIndex,
    x: &DynIndex,
    specs: &[(usize, usize, usize, f64)],
) -> PartitionedTreeTN<usize> {
    let patches = specs
        .iter()
        .map(|&(ik, is, bond_dim, seed)| {
            let proj = Projector::from_pairs([(k.clone(), ik), (s.clone(), is)]).unwrap();
            SubDomainTreeTN::new(make_complex_chain(k, s, x, bond_dim, seed), proj).unwrap()
        })
        .collect();
    PartitionedTreeTN::from_subdomains(patches).unwrap()
}

// ============================================================================
// try_map_patches_on_lanes
// ============================================================================

#[test]
fn try_map_patches_on_lanes_matches_serial_with_truncate_on_session() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(3);
    let x = DynIndex::new_dyn(2);

    // Uneven patch costs (bond_dim 1..=5) in scrambled insertion order.
    let specs = [
        (1, 2, 5, 6.0),
        (0, 1, 4, 2.0),
        (1, 0, 1, 4.0),
        (0, 0, 2, 1.0),
        (1, 1, 3, 5.0),
        (0, 2, 1, 3.0),
    ];
    let partition = make_uneven_grouped_partition(&k, &s, &x, &specs);
    let trunc_opts = TruncationOptions::default().with_max_bond_dim(2);

    let serial = partition
        .try_map_patches(|patch| {
            let mut engine = CpuEngine::serial();
            let mut session = Session::new(&mut engine);
            let mut out = patch.clone();
            out.truncate_on_session(&0, trunc_opts, &mut session)?;
            Ok(out)
        })
        .unwrap();

    for lane_count in [1usize, 2, 4] {
        let mut lanes = make_lanes(lane_count);
        let mapped = partition
            .try_map_patches_on_lanes(
                |patch, session| {
                    let mut out = patch.clone();
                    out.truncate_on_session(&0, trunc_opts, session)?;
                    Ok(out)
                },
                &mut lanes,
            )
            .unwrap();
        assert_partitions_bit_identical(&mapped, &serial);
    }

    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let on_session = partition
        .try_map_patches_on_session(
            |patch, session| {
                let mut out = patch.clone();
                out.truncate_on_session(&0, trunc_opts, session)?;
                Ok(out)
            },
            &mut session,
        )
        .unwrap();
    assert_partitions_bit_identical(&on_session, &serial);
}

#[test]
fn try_map_patches_on_lanes_empty_partition_and_coverage() {
    let site = DynIndex::new_dyn(2);
    let cov = vec![Projector::from_pairs([(site, 0)]).unwrap()];

    for lane_count in [1usize, 2] {
        let mut lanes = make_lanes(lane_count);

        let empty: PartitionedTreeTN<usize> = PartitionedTreeTN::new();
        let mapped = empty
            .try_map_patches_on_lanes(
                |_, _| Err(PartitionedTreeTNError::InvalidCenter),
                &mut lanes,
            )
            .unwrap();
        assert!(mapped.is_empty());
        assert_eq!(mapped.coverage(), None);

        let empty_cov: PartitionedTreeTN<usize> =
            PartitionedTreeTN::new().with_coverage(cov.clone()).unwrap();
        let mapped_cov = empty_cov
            .try_map_patches_on_lanes(
                |_, _| Err(PartitionedTreeTNError::InvalidCenter),
                &mut lanes,
            )
            .unwrap();
        assert!(mapped_cov.is_empty());
        assert_eq!(mapped_cov.coverage(), empty_cov.coverage());
    }
}

#[test]
fn try_map_patches_on_lanes_coverage_preservation_rejection_and_drop() {
    let site_a = DynIndex::new_dyn(2);
    let site_b = DynIndex::new_dyn(3);
    let bond = DynIndex::new_dyn(1);
    let make_patch = |proj: Projector| -> SubDomainTreeTN<usize> {
        let t0 = IdxTensor::from_dense(
            vec![site_a.clone(), bond.clone()],
            vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)],
        )
        .unwrap();
        let t1 = IdxTensor::from_dense(
            vec![bond.clone(), site_b.clone()],
            vec![
                Complex64::new(1.0, 0.0),
                Complex64::new(2.0, 0.0),
                Complex64::new(3.0, 0.0),
            ],
        )
        .unwrap();
        let tree = TreeTN::from_tensors(vec![t0, t1], vec![0usize, 1usize]).unwrap();
        SubDomainTreeTN::new(tree, proj).unwrap()
    };

    // Partial coverage omits (site_a = 1, site_b = 2).
    let partial_cov = vec![
        Projector::from_pairs([(site_a.clone(), 0), (site_b.clone(), 0)]).unwrap(),
        Projector::from_pairs([(site_a.clone(), 0), (site_b.clone(), 1)]).unwrap(),
        Projector::from_pairs([(site_a.clone(), 0), (site_b.clone(), 2)]).unwrap(),
        Projector::from_pairs([(site_a.clone(), 1), (site_b.clone(), 0)]).unwrap(),
        Projector::from_pairs([(site_a.clone(), 1), (site_b.clone(), 1)]).unwrap(),
    ];
    let omitted = Projector::from_pairs([(site_a.clone(), 1), (site_b.clone(), 2)]).unwrap();
    let partition = PartitionedTreeTN::from_subdomains(vec![
        make_patch(Projector::from_pairs([(site_a.clone(), 0), (site_b.clone(), 0)]).unwrap()),
        make_patch(Projector::from_pairs([(site_a.clone(), 1), (site_b.clone(), 0)]).unwrap()),
    ])
    .unwrap()
    .with_coverage(partial_cov)
    .unwrap();
    let expected_cov = partition.coverage().unwrap().to_vec();

    let mut lanes = make_lanes(2);

    // 1. Coarsening within cov preserves cov and keeps omitted cell outside coverage.
    let coarsened = partition
        .try_map_patches_on_lanes(
            |patch, session| {
                if patch.projector().get(&site_a) == Some(0) {
                    SubDomainTreeTN::new_on_session(
                        patch.data().clone(),
                        Projector::from_pairs([(site_a.clone(), 0)])?,
                        session,
                    )
                } else {
                    Ok(patch.clone())
                }
            },
            &mut lanes,
        )
        .unwrap();
    assert_eq!(coarsened.coverage(), Some(expected_cov.as_slice()));
    let dense_err = coarsened.to_dense::<Complex64>().unwrap_err();
    assert!(
        matches!(
            dense_err,
            PartitionedTreeTNError::OutsideCoverage { ref projector } if projector == &omitted
        ),
        "expected OutsideCoverage on omitted cell (1, 2), got {dense_err:?}"
    );

    // 2. Widening outside cov fails with OutsideCoverage.
    let widen_err = partition
        .try_map_patches_on_lanes(
            |patch, session| {
                if patch.projector().get(&site_a) == Some(1) {
                    SubDomainTreeTN::new_on_session(
                        patch.data().clone(),
                        Projector::from_pairs([(site_a.clone(), 1)])?,
                        session,
                    )
                } else {
                    Ok(patch.clone())
                }
            },
            &mut lanes,
        )
        .unwrap_err();
    assert!(
        matches!(
            widen_err,
            PartitionedTreeTNError::OutsideCoverage { ref projector } if projector == &omitted
        ),
        "expected OutsideCoverage on omitted cell (1, 2), got {widen_err:?}"
    );

    // 3. Relabeling a site referenced by cov returns CoverageSiteSpaceChanged.
    let new_site_a = DynIndex::new_dyn(2);
    let relabeled_err = partition
        .try_map_patches_on_lanes(
            |patch, session| {
                let data = patch
                    .data()
                    .replaceind(&site_a, &new_site_a)
                    .map_err(PartitionedTreeTNError::from)?;
                let a_val = patch.projector().get(&site_a).unwrap();
                let b_val = patch.projector().get(&site_b).unwrap();
                SubDomainTreeTN::new_on_session(
                    data,
                    Projector::from_pairs([(new_site_a.clone(), a_val), (site_b.clone(), b_val)])?,
                    session,
                )
            },
            &mut lanes,
        )
        .unwrap_err();
    assert!(
        matches!(
            relabeled_err,
            PartitionedTreeTNError::CoverageSiteSpaceChanged
        ),
        "expected CoverageSiteSpaceChanged, got {relabeled_err:?}"
    );

    // 4. Contracting out an unprojected site referenced by cov returns CoverageSiteSpaceChanged.
    let ones_b = IdxTensor::from_dense(
        vec![site_b.clone()],
        vec![
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
        ],
    )
    .unwrap();
    let partial_unprojected = PartitionedTreeTN::from_subdomains(vec![make_patch(
        Projector::from_pairs([(site_a.clone(), 0)]).unwrap(),
    )])
    .unwrap()
    .with_coverage(vec![
        Projector::from_pairs([(site_a.clone(), 0)]).unwrap(),
        Projector::from_pairs([(site_a.clone(), 1), (site_b.clone(), 0)]).unwrap(),
    ])
    .unwrap();
    let reduced_tree = {
        let dense = partial_unprojected
            .values()
            .next()
            .unwrap()
            .data()
            .to_dense()
            .unwrap();
        let contracted = dense.contract_pair(&ones_b).unwrap();
        TreeTN::from_tensors(vec![contracted], vec![0usize]).unwrap()
    };
    let reduced_err = partial_unprojected
        .try_map_patches_on_lanes(
            |patch, session| {
                SubDomainTreeTN::new_on_session(
                    reduced_tree.clone(),
                    patch.projector().clone(),
                    session,
                )
            },
            &mut lanes,
        )
        .unwrap_err();
    assert!(
        matches!(
            reduced_err,
            PartitionedTreeTNError::CoverageSiteSpaceChanged
        ),
        "expected CoverageSiteSpaceChanged, got {reduced_err:?}"
    );
}

#[test]
fn try_map_patches_on_lanes_preserves_first_typed_error_and_leaves_input_untouched() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);
    let specs = [
        (0, 0, 2, 1.0),
        (0, 1, 2, 2.0),
        (1, 0, 2, 3.0),
        (1, 1, 2, 4.0),
    ];
    let original = make_uneven_grouped_partition(&k, &s, &x, &specs);
    let snapshot = original.clone();

    for lane_count in [1usize, 4] {
        let mut lanes = make_lanes(lane_count);

        // Two distinct callback errors on different patches: canonical first wins.
        let cb_err = original
            .try_map_patches_on_lanes(
                |patch, _session| {
                    if patch.projector().get(&k) == Some(0) && patch.projector().get(&s) == Some(0)
                    {
                        Err(PartitionedTreeTNError::InvalidCenter)
                    } else if patch.projector().get(&k) == Some(1) {
                        Err(PartitionedTreeTNError::Empty)
                    } else {
                        Ok(patch.clone())
                    }
                },
                &mut lanes,
            )
            .unwrap_err();
        assert!(
            matches!(cb_err, PartitionedTreeTNError::InvalidCenter),
            "expected first canonical error InvalidCenter, got {cb_err:?}"
        );

        // Validation errors from from_subdomains.
        let topo_err = original
            .try_map_patches_on_lanes(
                |patch, session| {
                    if patch.projector().get(&k) == Some(1) && patch.projector().get(&s) == Some(1)
                    {
                        let single = IdxTensor::from_dense(
                            vec![k.clone()],
                            vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)],
                        )
                        .unwrap();
                        let tree = TreeTN::from_tensors(vec![single], vec![0usize]).unwrap();
                        SubDomainTreeTN::new_on_session(
                            tree,
                            Projector::from_pairs([(k.clone(), 1)])?,
                            session,
                        )
                    } else {
                        Ok(patch.clone())
                    }
                },
                &mut lanes,
            )
            .unwrap_err();
        assert!(
            matches!(topo_err, PartitionedTreeTNError::TopologyMismatch),
            "expected TopologyMismatch, got {topo_err:?}"
        );

        let other_x = DynIndex::new_dyn(2);
        let site_err = original
            .try_map_patches_on_lanes(
                |patch, session| {
                    if patch.projector().get(&k) == Some(1) && patch.projector().get(&s) == Some(1)
                    {
                        let new_tree = patch
                            .data()
                            .replaceind(&x, &other_x)
                            .map_err(PartitionedTreeTNError::from)?;
                        SubDomainTreeTN::new_on_session(
                            new_tree,
                            patch.projector().clone(),
                            session,
                        )
                    } else {
                        Ok(patch.clone())
                    }
                },
                &mut lanes,
            )
            .unwrap_err();
        assert!(
            matches!(site_err, PartitionedTreeTNError::SiteIndexMismatch),
            "expected SiteIndexMismatch, got {site_err:?}"
        );

        let overlap_err = original
            .try_map_patches_on_lanes(
                |patch, session| {
                    if patch.projector().get(&k) == Some(1) && patch.projector().get(&s) == Some(1)
                    {
                        SubDomainTreeTN::new_on_session(
                            patch.data().clone(),
                            Projector::new(),
                            session,
                        )
                    } else {
                        Ok(patch.clone())
                    }
                },
                &mut lanes,
            )
            .unwrap_err();
        assert!(
            matches!(overlap_err, PartitionedTreeTNError::OverlappingProjectors),
            "expected OverlappingProjectors, got {overlap_err:?}"
        );
    }

    assert_partitions_bit_identical(&original, &snapshot);
}

// ============================================================================
// try_map_patch_groups_on_lanes
// ============================================================================

#[test]
fn try_map_patch_groups_on_lanes_matches_serial_merge_and_truncate() {
    let k = DynIndex::new_dyn(4);
    let s = DynIndex::new_dyn(3);
    let x = DynIndex::new_dyn(2);

    // Four groups on `k` with uneven patch counts (1, 3, 2, 2) and uneven bond dims,
    // inserted in scrambled order.
    let specs = [
        (3, 1, 4, 8.0),
        (1, 2, 5, 4.0),
        (2, 0, 1, 5.0),
        (0, 0, 3, 1.0),
        (1, 0, 2, 2.0),
        (3, 0, 2, 7.0),
        (2, 1, 4, 6.0),
        (1, 1, 3, 3.0),
    ];
    let partition = make_uneven_grouped_partition(&k, &s, &x, &specs);
    let trunc_opts = TruncationOptions::default().with_max_bond_dim(2);

    let serial = partition
        .try_map_patch_groups(std::slice::from_ref(&k), |group_proj, group| {
            let mut engine = CpuEngine::serial();
            let mut session = Session::new(&mut engine);
            let mut sum = group[0].data().clone();
            for patch in &group[1..] {
                sum = sum
                    .add(patch.data())
                    .map_err(PartitionedTreeTNError::from)?;
            }
            let mut merged = SubDomainTreeTN::new(sum, group_proj.clone())?;
            merged.truncate_on_session(&0, trunc_opts, &mut session)?;
            Ok(vec![merged])
        })
        .unwrap();

    for lane_count in [1usize, 2, 4] {
        let mut lanes = make_lanes(lane_count);
        let mapped = partition
            .try_map_patch_groups_on_lanes(
                std::slice::from_ref(&k),
                |group_proj, group, session| {
                    let mut sum = group[0].data().clone();
                    for patch in &group[1..] {
                        sum = sum
                            .add(patch.data())
                            .map_err(PartitionedTreeTNError::from)?;
                    }
                    let mut merged =
                        SubDomainTreeTN::new_on_session(sum, group_proj.clone(), session)?;
                    merged.truncate_on_session(&0, trunc_opts, session)?;
                    Ok(vec![merged])
                },
                &mut lanes,
            )
            .unwrap();
        assert_partitions_bit_identical(&mapped, &serial);
    }

    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let on_session = partition
        .try_map_patch_groups_on_session(
            std::slice::from_ref(&k),
            |group_proj, group, session| {
                let mut sum = group[0].data().clone();
                for patch in &group[1..] {
                    sum = sum
                        .add(patch.data())
                        .map_err(PartitionedTreeTNError::from)?;
                }
                let mut merged = SubDomainTreeTN::new_on_session(sum, group_proj.clone(), session)?;
                merged.truncate_on_session(&0, trunc_opts, session)?;
                Ok(vec![merged])
            },
            &mut session,
        )
        .unwrap();
    assert_partitions_bit_identical(&on_session, &serial);
}

#[test]
fn try_map_patch_groups_on_lanes_empty_group_by_empty_output_and_multi_output() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(3);
    let x = DynIndex::new_dyn(2);
    let specs = [
        (1, 2, 3, 5.0),
        (0, 1, 2, 2.0),
        (1, 0, 1, 3.0),
        (0, 0, 4, 1.0),
        (1, 1, 2, 4.0),
    ];
    let partition = make_uneven_grouped_partition(&k, &s, &x, &specs);
    let expected_order: Vec<Projector> = partition.iter().map(|(p, _)| p.clone()).collect();
    let trunc_opts = TruncationOptions::default().with_max_bond_dim(2);

    // 1. group_by = &[] puts all patches into one single group in canonical order.
    for lane_count in [1usize, 4] {
        let mut lanes = make_lanes(lane_count);
        let calls: Mutex<Vec<(Projector, Vec<Projector>)>> = Mutex::new(Vec::new());
        let out = partition
            .try_map_patch_groups_on_lanes(
                &[],
                |group_proj, group, session| {
                    calls.lock().unwrap().push((
                        group_proj.clone(),
                        group.iter().map(|p| p.projector().clone()).collect(),
                    ));
                    let mut results = Vec::with_capacity(group.len());
                    for &patch in group {
                        let mut p = patch.clone();
                        p.truncate_on_session(&0, trunc_opts, session)?;
                        results.push(p);
                    }
                    Ok(results)
                },
                &mut lanes,
            )
            .unwrap();

        let recorded = calls.into_inner().unwrap();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].0, Projector::new());
        assert_eq!(recorded[0].1, expected_order);

        let serial = partition
            .try_map_patch_groups(&[], |_, group| {
                let mut engine = CpuEngine::serial();
                let mut session = Session::new(&mut engine);
                let mut results = Vec::with_capacity(group.len());
                for &patch in group {
                    let mut p = patch.clone();
                    p.truncate_on_session(&0, trunc_opts, &mut session)?;
                    results.push(p);
                }
                Ok(results)
            })
            .unwrap();
        assert_partitions_bit_identical(&out, &serial);
    }

    // 2. Empty return drops a group; multi-output group preserves all returned patches.
    let serial_filtered = partition
        .try_map_patch_groups(std::slice::from_ref(&k), |group_proj, group| {
            if group_proj.get(&k) == Some(0) {
                Ok(Vec::new())
            } else {
                let mut engine = CpuEngine::serial();
                let mut session = Session::new(&mut engine);
                let mut results = Vec::with_capacity(group.len());
                for &patch in group {
                    let mut p = patch.clone();
                    p.truncate_on_session(&0, trunc_opts, &mut session)?;
                    results.push(p);
                }
                Ok(results)
            }
        })
        .unwrap();

    for lane_count in [1usize, 2, 4] {
        let mut lanes = make_lanes(lane_count);
        let filtered = partition
            .try_map_patch_groups_on_lanes(
                std::slice::from_ref(&k),
                |group_proj, group, session| {
                    if group_proj.get(&k) == Some(0) {
                        Ok(Vec::new())
                    } else {
                        let mut results = Vec::with_capacity(group.len());
                        for &patch in group {
                            let mut p = patch.clone();
                            p.truncate_on_session(&0, trunc_opts, session)?;
                            results.push(p);
                        }
                        Ok(results)
                    }
                },
                &mut lanes,
            )
            .unwrap();
        assert_partitions_bit_identical(&filtered, &serial_filtered);
        assert_eq!(filtered.len(), 3);

        let all_dropped = partition
            .try_map_patch_groups_on_lanes(
                std::slice::from_ref(&k),
                |_, _, _| Ok(Vec::new()),
                &mut lanes,
            )
            .unwrap();
        assert!(all_dropped.is_empty());

        // Empty input partition: callback not called, coverage preserved.
        let cov = vec![Projector::from_pairs([(k.clone(), 0)]).unwrap()];
        let empty_cov: PartitionedTreeTN<usize> =
            PartitionedTreeTN::new().with_coverage(cov).unwrap();
        let empty_out = empty_cov
            .try_map_patch_groups_on_lanes(
                std::slice::from_ref(&k),
                |_, _, _| Err(PartitionedTreeTNError::InvalidCenter),
                &mut lanes,
            )
            .unwrap();
        assert!(empty_out.is_empty());
        assert_eq!(empty_out.coverage(), empty_cov.coverage());
    }
}

#[test]
fn try_map_patch_groups_on_lanes_intra_group_sequential_fixed_order() {
    let k = DynIndex::new_dyn(3);
    let s = DynIndex::new_dyn(3);
    let x = DynIndex::new_dyn(2);

    let specs_fwd = [
        (0, 0, 2, 1.0),
        (0, 1, 2, 2.0),
        (0, 2, 2, 3.0),
        (1, 0, 2, 4.0),
        (1, 1, 2, 5.0),
        (2, 0, 2, 6.0),
        (2, 1, 2, 7.0),
        (2, 2, 2, 8.0),
    ];
    let specs_scrambled = [
        (2, 2, 2, 8.0),
        (0, 2, 2, 3.0),
        (1, 1, 2, 5.0),
        (2, 0, 2, 6.0),
        (0, 0, 2, 1.0),
        (2, 1, 2, 7.0),
        (1, 0, 2, 4.0),
        (0, 1, 2, 2.0),
    ];

    let p_fwd = make_uneven_grouped_partition(&k, &s, &x, &specs_fwd);
    let p_scr = make_uneven_grouped_partition(&k, &s, &x, &specs_scrambled);

    for lane_count in [1usize, 3] {
        let mut lanes = make_lanes(lane_count);
        let record = |p: &PartitionedTreeTN<usize>,
                      lanes: &mut TenferroLanes|
         -> HashMap<Projector, Vec<Projector>> {
            let seen: Mutex<HashMap<Projector, Vec<Projector>>> = Mutex::new(HashMap::new());
            let _ = p
                .try_map_patch_groups_on_lanes(
                    std::slice::from_ref(&k),
                    |group_proj, group, _session| {
                        // Each group is invoked once sequentially on one lane with all
                        // its member patches in fixed canonical order.
                        let member_projs: Vec<Projector> = group
                            .iter()
                            .map(|patch| patch.projector().clone())
                            .collect();
                        let prev = seen
                            .lock()
                            .unwrap()
                            .insert(group_proj.clone(), member_projs);
                        assert!(
                            prev.is_none(),
                            "group {group_proj:?} was dispatched more than once"
                        );
                        Ok(group.iter().map(|&patch| patch.clone()).collect())
                    },
                    lanes,
                )
                .unwrap();
            seen.into_inner().unwrap()
        };

        let fwd_map = record(&p_fwd, &mut lanes);
        let scr_map = record(&p_scr, &mut lanes);
        assert_eq!(fwd_map, scr_map);
        assert_eq!(fwd_map.len(), 3);

        let g0 = Projector::from_pairs([(k.clone(), 0)]).unwrap();
        assert_eq!(
            fwd_map[&g0],
            vec![
                Projector::from_pairs([(k.clone(), 0), (s.clone(), 0)]).unwrap(),
                Projector::from_pairs([(k.clone(), 0), (s.clone(), 1)]).unwrap(),
                Projector::from_pairs([(k.clone(), 0), (s.clone(), 2)]).unwrap(),
            ]
        );
        let g1 = Projector::from_pairs([(k.clone(), 1)]).unwrap();
        assert_eq!(
            fwd_map[&g1],
            vec![
                Projector::from_pairs([(k.clone(), 1), (s.clone(), 0)]).unwrap(),
                Projector::from_pairs([(k.clone(), 1), (s.clone(), 1)]).unwrap(),
            ]
        );
        let g2 = Projector::from_pairs([(k.clone(), 2)]).unwrap();
        assert_eq!(
            fwd_map[&g2],
            vec![
                Projector::from_pairs([(k.clone(), 2), (s.clone(), 0)]).unwrap(),
                Projector::from_pairs([(k.clone(), 2), (s.clone(), 1)]).unwrap(),
                Projector::from_pairs([(k.clone(), 2), (s.clone(), 2)]).unwrap(),
            ]
        );
    }
}

#[test]
fn try_map_patch_groups_on_lanes_coverage_preservation_rejection_and_drop() {
    let site_g = DynIndex::new_dyn(2);
    let site_s = DynIndex::new_dyn(3);
    let site_x = DynIndex::new_dyn(2);
    let specs = [
        (0, 0, 1, 1.0),
        (0, 1, 1, 2.0),
        (1, 0, 1, 3.0),
        (1, 1, 1, 4.0),
        (1, 2, 1, 5.0),
    ];

    let mut full_cov = Vec::new();
    for g in 0..2 {
        for s in 0..3 {
            full_cov
                .push(Projector::from_pairs([(site_g.clone(), g), (site_s.clone(), s)]).unwrap());
        }
    }
    let partition = make_uneven_grouped_partition(&site_g, &site_s, &site_x, &specs)
        .with_coverage(full_cov)
        .unwrap();
    let expected_cov = partition.coverage().unwrap().to_vec();

    let mut lanes = make_lanes(2);

    // 1. Merging within full_cov preserves coverage.
    let merged = partition
        .try_map_patch_groups_on_lanes(
            std::slice::from_ref(&site_g),
            |group_proj, group, session| {
                let mut sum = group[0].data().clone();
                for patch in &group[1..] {
                    sum = sum
                        .add(patch.data())
                        .map_err(PartitionedTreeTNError::from)?;
                }
                Ok(vec![SubDomainTreeTN::new_on_session(
                    sum,
                    group_proj.clone(),
                    session,
                )?])
            },
            &mut lanes,
        )
        .unwrap();
    assert_eq!(merged.coverage(), Some(expected_cov.as_slice()));

    // 2. Dropping a group retains coverage.
    let dropped = partition
        .try_map_patch_groups_on_lanes(
            std::slice::from_ref(&site_g),
            |group_proj, group, _session| {
                if group_proj.get(&site_g) == Some(0) {
                    Ok(Vec::new())
                } else {
                    Ok(group.iter().map(|&p| p.clone()).collect())
                }
            },
            &mut lanes,
        )
        .unwrap();
    assert_eq!(dropped.coverage(), Some(expected_cov.as_slice()));

    // 3. Merging a partially covered group into a wider projector reaching outside cov
    // fails with OutsideCoverage.
    let partial_g0_cov = vec![
        Projector::from_pairs([(site_g.clone(), 0), (site_s.clone(), 0)]).unwrap(),
        Projector::from_pairs([(site_g.clone(), 0), (site_s.clone(), 1)]).unwrap(),
    ];
    let partial_g0 = make_uneven_grouped_partition(&site_g, &site_s, &site_x, &specs[..2])
        .with_coverage(partial_g0_cov)
        .unwrap();
    let widen_err = partial_g0
        .try_map_patch_groups_on_lanes(
            std::slice::from_ref(&site_g),
            |group_proj, group, session| {
                let sum = group[0]
                    .data()
                    .add(group[1].data())
                    .map_err(PartitionedTreeTNError::from)?;
                Ok(vec![SubDomainTreeTN::new_on_session(
                    sum,
                    group_proj.clone(),
                    session,
                )?])
            },
            &mut lanes,
        )
        .unwrap_err();
    assert!(
        matches!(widen_err, PartitionedTreeTNError::OutsideCoverage { .. }),
        "expected OutsideCoverage when merged projector widens cov, got {widen_err:?}"
    );

    // 4. Contracting out an unprojected site referenced by coverage returns CoverageSiteSpaceChanged.
    let bond = DynIndex::new_dyn(1);
    let t0 = IdxTensor::from_dense(
        vec![site_g.clone(), bond.clone()],
        vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)],
    )
    .unwrap();
    let t1 = IdxTensor::from_dense(
        vec![bond, site_s.clone()],
        vec![
            Complex64::new(1.0, 0.0),
            Complex64::new(2.0, 0.0),
            Complex64::new(3.0, 0.0),
        ],
    )
    .unwrap();
    let tree = TreeTN::from_tensors(vec![t0, t1], vec![0usize, 1usize]).unwrap();
    let partial = PartitionedTreeTN::from_subdomains(vec![SubDomainTreeTN::new(
        tree,
        Projector::from_pairs([(site_g.clone(), 0)]).unwrap(),
    )
    .unwrap()])
    .unwrap()
    .with_coverage(vec![
        Projector::from_pairs([(site_g.clone(), 0)]).unwrap(),
        Projector::from_pairs([(site_g.clone(), 1), (site_s.clone(), 0)]).unwrap(),
    ])
    .unwrap();
    let ones_s = IdxTensor::from_dense(
        vec![site_s.clone()],
        vec![
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
        ],
    )
    .unwrap();
    let reduced_group_tree = {
        let dense = partial.values().next().unwrap().data().to_dense().unwrap();
        let contracted = dense.contract_pair(&ones_s).unwrap();
        TreeTN::from_tensors(vec![contracted], vec![0usize]).unwrap()
    };
    let reduced_err = partial
        .try_map_patch_groups_on_lanes(
            std::slice::from_ref(&site_g),
            |_, group, session| {
                Ok(vec![SubDomainTreeTN::new_on_session(
                    reduced_group_tree.clone(),
                    group[0].projector().clone(),
                    session,
                )?])
            },
            &mut lanes,
        )
        .unwrap_err();
    assert!(
        matches!(
            reduced_err,
            PartitionedTreeTNError::CoverageSiteSpaceChanged
        ),
        "expected CoverageSiteSpaceChanged, got {reduced_err:?}"
    );
}

#[test]
fn try_map_patch_groups_on_lanes_preserves_typed_errors_and_leaves_input_untouched() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(3);
    let x = DynIndex::new_dyn(2);
    let specs = [
        (0, 0, 2, 1.0),
        (0, 1, 2, 2.0),
        (1, 0, 2, 3.0),
        (1, 1, 2, 4.0),
        (1, 2, 2, 5.0),
    ];
    let partition = make_uneven_grouped_partition(&k, &s, &x, &specs);
    let snapshot = partition.clone();

    for lane_count in [1usize, 4] {
        let mut lanes = make_lanes(lane_count);

        // 1. Returned patch disagrees with group_proj on group_by -> ProjectorMismatch.
        let disagree_err = partition
            .try_map_patch_groups_on_lanes(
                std::slice::from_ref(&k),
                |group_proj, group, session| {
                    if group_proj.get(&k) == Some(0) {
                        let wrong =
                            Projector::from_pairs([(k.clone(), 1), (s.clone(), 0)]).unwrap();
                        Ok(vec![SubDomainTreeTN::new_on_session(
                            group[0].data().clone(),
                            wrong,
                            session,
                        )?])
                    } else {
                        Ok(group.iter().map(|&p| p.clone()).collect())
                    }
                },
                &mut lanes,
            )
            .unwrap_err();
        assert!(
            matches!(disagree_err, PartitionedTreeTNError::ProjectorMismatch),
            "expected ProjectorMismatch, got {disagree_err:?}"
        );

        // 2. Group 0 has ProjectorMismatch while group 1 raises InvalidCenter:
        // canonical group 0 error wins, matching serial precedence.
        let precedence_err = partition
            .try_map_patch_groups_on_lanes(
                std::slice::from_ref(&k),
                |group_proj, group, session| {
                    if group_proj.get(&k) == Some(0) {
                        let wrong =
                            Projector::from_pairs([(k.clone(), 1), (s.clone(), 0)]).unwrap();
                        Ok(vec![SubDomainTreeTN::new_on_session(
                            group[0].data().clone(),
                            wrong,
                            session,
                        )?])
                    } else {
                        Err(PartitionedTreeTNError::InvalidCenter)
                    }
                },
                &mut lanes,
            )
            .unwrap_err();
        assert!(
            matches!(precedence_err, PartitionedTreeTNError::ProjectorMismatch),
            "expected ProjectorMismatch precedence over later group error, got {precedence_err:?}"
        );

        // 3. Duplicate projector returned -> OverlappingProjectors.
        let dup_err = partition
            .try_map_patch_groups_on_lanes(
                std::slice::from_ref(&k),
                |_, group, _session| Ok(vec![group[0].clone(), group[0].clone()]),
                &mut lanes,
            )
            .unwrap_err();
        assert!(
            matches!(dup_err, PartitionedTreeTNError::OverlappingProjectors),
            "expected OverlappingProjectors, got {dup_err:?}"
        );

        // 4. TopologyMismatch across groups.
        let topo_err = partition
            .try_map_patch_groups_on_lanes(
                std::slice::from_ref(&k),
                |group_proj, group, session| {
                    if group_proj.get(&k) == Some(1) {
                        let single = IdxTensor::from_dense(
                            vec![k.clone()],
                            vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)],
                        )
                        .unwrap();
                        let tree = TreeTN::from_tensors(vec![single], vec![0usize]).unwrap();
                        Ok(vec![SubDomainTreeTN::new_on_session(
                            tree,
                            group_proj.clone(),
                            session,
                        )?])
                    } else {
                        Ok(group.iter().map(|&p| p.clone()).collect())
                    }
                },
                &mut lanes,
            )
            .unwrap_err();
        assert!(
            matches!(topo_err, PartitionedTreeTNError::TopologyMismatch),
            "expected TopologyMismatch, got {topo_err:?}"
        );

        // 5. SiteIndexMismatch across groups.
        let other_x = DynIndex::new_dyn(2);
        let site_err = partition
            .try_map_patch_groups_on_lanes(
                std::slice::from_ref(&k),
                |group_proj, group, session| {
                    if group_proj.get(&k) == Some(1) {
                        let new_tree = group[0]
                            .data()
                            .replaceind(&x, &other_x)
                            .map_err(PartitionedTreeTNError::from)?;
                        Ok(vec![SubDomainTreeTN::new_on_session(
                            new_tree,
                            group_proj.clone(),
                            session,
                        )?])
                    } else {
                        Ok(group.iter().map(|&p| p.clone()).collect())
                    }
                },
                &mut lanes,
            )
            .unwrap_err();
        assert!(
            matches!(site_err, PartitionedTreeTNError::SiteIndexMismatch),
            "expected SiteIndexMismatch, got {site_err:?}"
        );

        // 6. Callback errors on multiple groups: first canonical group's error wins.
        let cb_err = partition
            .try_map_patch_groups_on_lanes(
                std::slice::from_ref(&k),
                |group_proj, _, _session| {
                    if group_proj.get(&k) == Some(0) {
                        Err(PartitionedTreeTNError::InvalidCenter)
                    } else {
                        Err(PartitionedTreeTNError::Empty)
                    }
                },
                &mut lanes,
            )
            .unwrap_err();
        assert!(
            matches!(cb_err, PartitionedTreeTNError::InvalidCenter),
            "expected first canonical group error InvalidCenter, got {cb_err:?}"
        );
    }

    // Input partition is completely untouched after all error cases.
    let seen_keys: HashSet<Projector> = partition.projectors().cloned().collect();
    assert_eq!(seen_keys.len(), 5);
    assert_partitions_bit_identical(&partition, &snapshot);
}

/// Early group returns the same patch twice (serial: `OverlappingProjectors`),
/// later group returns a patch failing centre validation (serial:
/// `InvalidCenter`). The first fault in group order wins on every path (#1555).
fn assert_first_fault_in_group_order_matches_serial(lane_count: usize) {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(3);
    let x = DynIndex::new_dyn(2);
    let specs = [
        (0, 0, 2, 1.0),
        (0, 1, 2, 2.0),
        (1, 0, 2, 3.0),
        (1, 1, 2, 4.0),
        (1, 2, 2, 5.0),
    ];
    let partition = make_uneven_grouped_partition(&k, &s, &x, &specs);
    let snapshot = partition.clone();
    let group_by = std::slice::from_ref(&k);

    // Group k=0 (first): double patch. Group k=1 (later): centre validation fails.
    let serial = partition
        .try_map_patch_groups(group_by, |group_proj, group| {
            if group_proj.get(&k) == Some(0) {
                Ok(vec![group[0].clone(), group[0].clone()])
            } else {
                let mut bad = group[0].clone();
                bad.truncate(&usize::MAX, TruncationOptions::default())?;
                Ok(vec![bad])
            }
        })
        .unwrap_err();
    assert!(
        matches!(serial, PartitionedTreeTNError::OverlappingProjectors),
        "serial: expected OverlappingProjectors, got {serial:?}"
    );

    let mut lanes = make_lanes(lane_count);
    // Make the later group finish first when there are several lanes.
    let lane_err = partition
        .try_map_patch_groups_on_lanes(
            group_by,
            |group_proj, group, _session| {
                if group_proj.get(&k) == Some(0) {
                    std::thread::sleep(std::time::Duration::from_millis(100));
                    Ok(vec![group[0].clone(), group[0].clone()])
                } else {
                    let mut bad = group[0].clone();
                    bad.truncate(&usize::MAX, TruncationOptions::default())?;
                    Ok(vec![bad])
                }
            },
            &mut lanes,
        )
        .unwrap_err();
    assert!(
        matches!(lane_err, PartitionedTreeTNError::OverlappingProjectors),
        "{lane_count} lane(s): expected OverlappingProjectors, got {lane_err:?}"
    );
    assert_partitions_bit_identical(&partition, &snapshot);
}

#[test]
fn try_map_patch_groups_on_lanes_first_fault_in_group_order_one_lane() {
    assert_first_fault_in_group_order_matches_serial(1);
}

#[test]
fn try_map_patch_groups_on_lanes_first_fault_in_group_order_four_lanes() {
    assert_first_fault_in_group_order_matches_serial(4);
}

// ============================================================================
// try_map_partitions_on_lanes
// ============================================================================

/// Rename site `source` of `patch` to `target` in its network and projector,
/// then truncate to bond dimension 2, all on `session`.
fn rename_and_truncate(
    patch: &SubDomainTreeTN<usize>,
    source: &DynIndex,
    target: &DynIndex,
    session: &mut Session<'_>,
) -> tensor4all_partitionedtreetn::Result<SubDomainTreeTN<usize>> {
    let data = patch
        .data()
        .replaceind(source, target)
        .map_err(PartitionedTreeTNError::from)?;
    let projector = Projector::from_pairs(patch.projector().iter().map(|(index, &value)| {
        let renamed = if index == source { target } else { index };
        (renamed.clone(), value)
    }))?;
    let mut out = SubDomainTreeTN::new_on_session(data, projector, session)?;
    out.truncate_on_session(
        &0,
        TruncationOptions::default().with_max_bond_dim(2),
        session,
    )?;
    Ok(out)
}

#[test]
fn try_map_partitions_on_lanes_matches_one_call_per_partition() {
    // One source site per input, all renamed to `target`, so patches of the
    // first and last input end on the same projectors. The input between them
    // has no patches.
    let sources = [
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
    ];
    let target = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(3);
    let x = DynIndex::new_dyn(2);
    let first_specs = [(1, 2, 5, 6.0), (0, 1, 4, 2.0), (1, 0, 1, 4.0)];
    let last_specs = [(0, 1, 3, 1.0), (1, 0, 2, 5.0), (0, 0, 4, 3.0)];
    let inputs = [
        make_uneven_grouped_partition(&sources[0], &s, &x, &first_specs),
        PartitionedTreeTN::new(),
        make_uneven_grouped_partition(&sources[2], &s, &x, &last_specs),
    ];

    let expected: Vec<PartitionedTreeTN<usize>> = inputs
        .iter()
        .zip(&sources)
        .map(|(input, source)| {
            input
                .try_map_patches_on_lanes(
                    |patch, session| rename_and_truncate(patch, source, &target, session),
                    &mut make_lanes(1),
                )
                .unwrap()
        })
        .collect();

    // One partition would keep only the last patch of each shared projector.
    let shared = expected[0]
        .projectors()
        .filter(|projector| expected[2].contains(projector))
        .count();
    assert_eq!(shared, 2);

    for lane_count in [1usize, 2, 4] {
        let mapped = PartitionedTreeTN::try_map_partitions_on_lanes(
            &inputs,
            |position, patch, session| {
                rename_and_truncate(patch, &sources[position], &target, session)
            },
            &mut make_lanes(lane_count),
        )
        .unwrap();
        assert_eq!(mapped.len(), inputs.len());
        for (actual, expected) in mapped.iter().zip(&expected) {
            assert_partitions_bit_identical(actual, expected);
        }
    }
}

#[test]
fn try_map_partitions_on_lanes_of_no_partitions_is_empty() {
    let inputs: [PartitionedTreeTN<usize>; 0] = [];
    let mapped = PartitionedTreeTN::try_map_partitions_on_lanes(
        &inputs,
        |_, _, _| Err(PartitionedTreeTNError::InvalidCenter),
        &mut make_lanes(2),
    )
    .unwrap();
    assert!(mapped.is_empty());
}

#[test]
fn try_map_partitions_on_lanes_checks_coverage_per_partition() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);
    let cell =
        |ik: usize, is: usize| Projector::from_pairs([(k.clone(), ik), (s.clone(), is)]).unwrap();
    let make_input = |coverage: Vec<Projector>| {
        make_uneven_grouped_partition(&k, &s, &x, &[(0, 0, 2, 1.0)])
            .with_coverage(coverage)
            .unwrap()
    };
    // The first input covers both `s` cells at `k = 0`, the second only one.
    let inputs = [
        make_input(vec![cell(0, 0), cell(0, 1)]),
        make_input(vec![cell(0, 0)]),
        make_uneven_grouped_partition(&k, &s, &x, &[(0, 0, 2, 1.0)]),
    ];
    let mut lanes = make_lanes(2);

    let mapped = PartitionedTreeTN::try_map_partitions_on_lanes(
        &inputs,
        |_, patch, _| Ok(patch.clone()),
        &mut lanes,
    )
    .unwrap();
    for (actual, input) in mapped.iter().zip(&inputs) {
        assert_partitions_bit_identical(actual, input);
    }

    // Widening every patch to `k = 0` stays inside the first coverage only.
    let widen = |_: usize,
                 patch: &SubDomainTreeTN<usize>,
                 session: &mut Session<'_>|
     -> tensor4all_partitionedtreetn::Result<SubDomainTreeTN<usize>> {
        SubDomainTreeTN::new_on_session(
            patch.data().clone(),
            Projector::from_pairs([(k.clone(), 0)])?,
            session,
        )
    };
    let widened =
        PartitionedTreeTN::try_map_partitions_on_lanes(&inputs[..1], widen, &mut lanes).unwrap();
    assert_eq!(widened[0].coverage(), inputs[0].coverage());
    let err =
        PartitionedTreeTN::try_map_partitions_on_lanes(&inputs, widen, &mut lanes).unwrap_err();
    assert!(
        matches!(
            err,
            PartitionedTreeTNError::OutsideCoverage { ref projector } if projector == &cell(0, 1)
        ),
        "expected OutsideCoverage on the cell missing from the second input, got {err:?}"
    );
}

#[test]
fn try_map_partitions_on_lanes_reports_the_first_fault_in_input_order() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);
    // The second input is heavier, so several lanes start with its patches.
    let inputs = [
        make_uneven_grouped_partition(&k, &s, &x, &[(0, 0, 1, 1.0), (1, 1, 1, 2.0)]),
        make_uneven_grouped_partition(&k, &s, &x, &[(0, 0, 4, 3.0), (1, 1, 4, 4.0)]),
    ];
    let snapshot = inputs.clone();
    let last = Projector::from_pairs([(k.clone(), 1), (s.clone(), 1)]).unwrap();

    for lane_count in [1usize, 4] {
        let mut lanes = make_lanes(lane_count);

        // Callback errors in both inputs: the first input wins.
        let err = PartitionedTreeTN::try_map_partitions_on_lanes(
            &inputs,
            |position, patch, _| match position {
                0 if patch.projector() == &last => Err(PartitionedTreeTNError::InvalidCenter),
                0 => Ok(patch.clone()),
                _ => Err(PartitionedTreeTNError::Empty),
            },
            &mut lanes,
        )
        .unwrap_err();
        assert!(
            matches!(err, PartitionedTreeTNError::InvalidCenter),
            "expected the first input's callback error, got {err:?}"
        );

        // The mapped patches of the first input overlap, and the callback
        // fails on the second input: the first input still wins, as it does
        // when the inputs are mapped one call after another.
        let err = PartitionedTreeTN::try_map_partitions_on_lanes(
            &inputs,
            |position, patch, session| match position {
                0 if patch.projector() == &last => {
                    SubDomainTreeTN::new_on_session(patch.data().clone(), Projector::new(), session)
                }
                0 => Ok(patch.clone()),
                _ => Err(PartitionedTreeTNError::Empty),
            },
            &mut lanes,
        )
        .unwrap_err();
        assert!(
            matches!(err, PartitionedTreeTNError::OverlappingProjectors),
            "expected the first input's validation error, got {err:?}"
        );

        // A fault in the last input alone still fails the whole call.
        let err = PartitionedTreeTN::try_map_partitions_on_lanes(
            &inputs,
            |position, patch, _| match position {
                0 => Ok(patch.clone()),
                _ => Err(PartitionedTreeTNError::Empty),
            },
            &mut lanes,
        )
        .unwrap_err();
        assert!(
            matches!(err, PartitionedTreeTNError::Empty),
            "expected the second input's callback error, got {err:?}"
        );
    }

    for (input, before) in inputs.iter().zip(&snapshot) {
        assert_partitions_bit_identical(input, before);
    }
}

// ============================================================================
// Equal output projectors
// ============================================================================

/// Two patches at `k = 0` whose coverage is that region, and two projectors
/// to send both patches to: one inside the coverage and one outside it.
fn partition_and_shared_targets() -> (PartitionedTreeTN<usize>, [Projector; 2]) {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);
    let targets = [0, 1].map(|ik| Projector::from_pairs([(k.clone(), ik)]).unwrap());
    let partition = make_uneven_grouped_partition(&k, &s, &x, &[(0, 0, 2, 1.0), (0, 1, 3, 2.0)])
        .with_coverage(vec![targets[0].clone()])
        .unwrap();
    (partition, targets)
}

fn move_to(
    patch: &SubDomainTreeTN<usize>,
    target: &Projector,
    session: &mut Session<'_>,
) -> tensor4all_partitionedtreetn::Result<SubDomainTreeTN<usize>> {
    SubDomainTreeTN::new_on_session(patch.data().clone(), target.clone(), session)
}

#[test]
fn try_map_patches_on_lanes_refuses_equal_output_projectors() {
    let (partition, targets) = partition_and_shared_targets();
    for lane_count in [1usize, 2, 4] {
        let mut lanes = make_lanes(lane_count);
        for target in &targets {
            let err = partition
                .try_map_patches_on_lanes(
                    |patch, session| move_to(patch, target, session),
                    &mut lanes,
                )
                .unwrap_err();
            assert!(
                matches!(err, PartitionedTreeTNError::OverlappingProjectors),
                "expected OverlappingProjectors for {target:?}, got {err:?}"
            );
        }
    }
}

#[test]
fn try_map_patches_on_session_refuses_equal_output_projectors() {
    let (partition, targets) = partition_and_shared_targets();
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    for target in &targets {
        let err = partition
            .try_map_patches_on_session(
                |patch, session| move_to(patch, target, session),
                &mut session,
            )
            .unwrap_err();
        assert!(
            matches!(err, PartitionedTreeTNError::OverlappingProjectors),
            "expected OverlappingProjectors for {target:?}, got {err:?}"
        );
    }
}

#[test]
fn try_map_partitions_on_lanes_refuses_equal_output_projectors_within_one_partition_only() {
    let (partition, [target, _]) = partition_and_shared_targets();
    let halves: Vec<PartitionedTreeTN<usize>> = partition
        .values()
        .map(|patch| PartitionedTreeTN::from_subdomain(patch.clone()).unwrap())
        .collect();

    for lane_count in [1usize, 2, 4] {
        let mut lanes = make_lanes(lane_count);

        // One output on the shared projector per partition.
        let mapped = PartitionedTreeTN::try_map_partitions_on_lanes(
            &halves,
            |_, patch, session| move_to(patch, &target, session),
            &mut lanes,
        )
        .unwrap();
        assert_eq!(mapped.len(), 2);
        for (output, input) in mapped.iter().zip(&halves) {
            let expected = input
                .try_map_patches_on_lanes(
                    |patch, session| move_to(patch, &target, session),
                    &mut lanes,
                )
                .unwrap();
            assert!(output.contains(&target));
            assert_partitions_bit_identical(output, &expected);
        }

        // Two outputs on it in the last partition.
        let err = PartitionedTreeTN::try_map_partitions_on_lanes(
            &[halves[0].clone(), partition.clone()],
            |_, patch, session| move_to(patch, &target, session),
            &mut lanes,
        )
        .unwrap_err();
        assert!(
            matches!(err, PartitionedTreeTNError::OverlappingProjectors),
            "expected OverlappingProjectors, got {err:?}"
        );
    }
}

// ============================================================================
// SubDomainTreeTN::new_on_session and SubDomainTreeTN::project_on_session
// ============================================================================

#[test]
fn subdomain_new_and_project_on_session_parity_and_errors() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(3);
    let x = DynIndex::new_dyn(2);
    let absent = DynIndex::new_dyn(2);

    // 1. f64 parity: new_on_session + project_on_session + conflicting projector -> Ok(None)
    let f64_tensor = IdxTensor::from_dense(
        vec![k.clone(), s.clone()],
        vec![1.0_f64, -2.5, 3.25, 4.0, -5.5, 6.75],
    )
    .unwrap();
    let f64_tree = TreeTN::from_tensors(vec![f64_tensor], vec![0usize]).unwrap();
    let proj_k0 = Projector::from_pairs([(k.clone(), 0)]).unwrap();
    let proj_s2 = Projector::from_pairs([(s.clone(), 2)]).unwrap();
    let proj_k1 = Projector::from_pairs([(k.clone(), 1)]).unwrap();

    let expected_new_f64 = SubDomainTreeTN::new(f64_tree.clone(), proj_k0.clone()).unwrap();
    let expected_proj_f64 = expected_new_f64.project(&proj_s2).unwrap().unwrap();
    assert!(expected_new_f64.project(&proj_k1).unwrap().is_none());

    // 2. Complex64 3-node chain parity
    let c64_tree = make_complex_chain(&k, &s, &x, 3, 1.5);
    let expected_new_c64 = SubDomainTreeTN::new(c64_tree.clone(), proj_k0.clone()).unwrap();
    let expected_proj_c64 = expected_new_c64.project(&proj_s2).unwrap().unwrap();

    // 3. Diagonal tensor constructed outside the held default backend.
    let diag_a = DynIndex::new_dyn(2);
    let diag_b = DynIndex::new_dyn(2);
    let diag_tensor =
        diag_idx_tensor(vec![diag_a.clone(), diag_b.clone()], vec![1.0_f64, 2.0]).unwrap();
    let diag_tree = TreeTN::from_tensors(vec![diag_tensor], vec![0usize]).unwrap();
    let diag_proj_a = Projector::from_pairs([(diag_a.clone(), 0)]).unwrap();
    let expected_new_diag = SubDomainTreeTN::new(diag_tree.clone(), diag_proj_a.clone()).unwrap();

    // Run all on_session paths while holding the process-global default backend.
    let (
        actual_new_f64,
        actual_proj_f64,
        actual_new_c64,
        actual_proj_c64,
        actual_new_diag,
        actual_proj_diag,
    ) = with_default_backend(|_global| {
        let mut engine = CpuEngine::serial();
        let mut session = Session::new(&mut engine);

        let actual_new_f64 =
            SubDomainTreeTN::new_on_session(f64_tree.clone(), proj_k0.clone(), &mut session)
                .unwrap();
        let actual_proj_f64 = actual_new_f64
            .project_on_session(&proj_s2, &mut session)
            .unwrap()
            .unwrap();

        // Conflicting projector returns Ok(None).
        assert!(actual_new_f64
            .project_on_session(&proj_k1, &mut session)
            .unwrap()
            .is_none());

        // Complex64 multi-node parity.
        let actual_new_c64 =
            SubDomainTreeTN::new_on_session(c64_tree.clone(), proj_k0.clone(), &mut session)
                .unwrap();
        let actual_proj_c64 = actual_new_c64
            .project_on_session(&proj_s2, &mut session)
            .unwrap()
            .unwrap();

        // Error paths on session: Empty tree, ProjectorIndexNotFound, and session-refused diagonal tensor.
        let empty_tree: TreeTN<IdxTensor, usize> = TreeTN::new();
        let empty_err = SubDomainTreeTN::new_on_session(empty_tree, Projector::new(), &mut session)
            .unwrap_err();
        assert!(matches!(empty_err, PartitionedTreeTNError::Empty));

        let absent_proj = Projector::from_pairs([(absent.clone(), 0)]).unwrap();
        let missing_new_err =
            SubDomainTreeTN::new_on_session(f64_tree.clone(), absent_proj.clone(), &mut session)
                .unwrap_err();
        assert!(matches!(
            missing_new_err,
            PartitionedTreeTNError::ProjectorIndexNotFound { .. }
        ));
        let missing_proj_err = actual_new_f64
            .project_on_session(&absent_proj, &mut session)
            .unwrap_err();
        assert!(matches!(
            missing_proj_err,
            PartitionedTreeTNError::ProjectorIndexNotFound { .. }
        ));

        // Structured diagonal tensors work on_session without entering the default backend.
        let actual_new_diag =
            SubDomainTreeTN::new_on_session(diag_tree.clone(), diag_proj_a.clone(), &mut session)
                .unwrap();
        let diag_unprojected =
            SubDomainTreeTN::new_on_session(diag_tree, Projector::new(), &mut session).unwrap();
        let actual_proj_diag = diag_unprojected
            .project_on_session(&diag_proj_a, &mut session)
            .unwrap()
            .unwrap();

        (
            actual_new_f64,
            actual_proj_f64,
            actual_new_c64,
            actual_proj_c64,
            actual_new_diag,
            actual_proj_diag,
        )
    });

    assert_eq!(actual_new_diag.projector(), expected_new_diag.projector());
    assert_eq!(actual_proj_diag.projector(), expected_new_diag.projector());
    let expected_diag_bits: Vec<u64> = expected_new_diag
        .data()
        .tensor(expected_new_diag.data().node_index(&0).unwrap())
        .unwrap()
        .to_vec::<f64>()
        .unwrap()
        .into_iter()
        .map(f64::to_bits)
        .collect();
    for actual in [&actual_new_diag, &actual_proj_diag] {
        let actual_bits: Vec<u64> = actual
            .data()
            .tensor(actual.data().node_index(&0).unwrap())
            .unwrap()
            .to_vec::<f64>()
            .unwrap()
            .into_iter()
            .map(f64::to_bits)
            .collect();
        assert_eq!(actual_bits, expected_diag_bits);
    }

    assert_eq!(actual_new_f64.projector(), expected_new_f64.projector());
    let actual_f64_vals = actual_new_f64
        .data()
        .tensor(actual_new_f64.data().node_index(&0).unwrap())
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    let expected_f64_vals = expected_new_f64
        .data()
        .tensor(expected_new_f64.data().node_index(&0).unwrap())
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    assert_eq!(
        actual_f64_vals
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        expected_f64_vals
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
    );

    assert_eq!(actual_proj_f64.projector(), expected_proj_f64.projector());
    let actual_proj_f64_vals = actual_proj_f64
        .data()
        .tensor(actual_proj_f64.data().node_index(&0).unwrap())
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    let expected_proj_f64_vals = expected_proj_f64
        .data()
        .tensor(expected_proj_f64.data().node_index(&0).unwrap())
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    assert_eq!(
        actual_proj_f64_vals
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        expected_proj_f64_vals
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
    );

    assert_partitions_bit_identical(
        &PartitionedTreeTN::from_subdomains(vec![actual_new_c64]).unwrap(),
        &PartitionedTreeTN::from_subdomains(vec![expected_new_c64]).unwrap(),
    );
    assert_partitions_bit_identical(
        &PartitionedTreeTN::from_subdomains(vec![actual_proj_c64]).unwrap(),
        &PartitionedTreeTN::from_subdomains(vec![expected_proj_c64]).unwrap(),
    );
}

#[test]
fn try_map_patches_groups_and_partitions_on_lanes_never_enter_default_backend() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(3);
    let x = DynIndex::new_dyn(2);
    let specs = [
        (0, 0, 2, 1.0),
        (0, 1, 3, 2.0),
        (1, 0, 2, 3.0),
        (1, 1, 3, 4.0),
    ];
    let partition = make_uneven_grouped_partition(&k, &s, &x, &specs);
    let proj_x0 = Projector::from_pairs([(x.clone(), 0)]).unwrap();
    let scale = AnyScalar::new_complex(1.5, -0.25);

    let serial_patches = partition
        .try_map_patches(|patch| {
            let mut engine = CpuEngine::serial();
            let mut session = Session::new(&mut engine);
            let mut scaled = patch.data().clone();
            scaled
                .scale_mut_on_session(scale.clone(), &mut session)
                .map_err(PartitionedTreeTNError::from)?;
            let rebuilt = SubDomainTreeTN::new(scaled, patch.projector().clone())?;
            Ok(rebuilt.project(&proj_x0)?.expect("compatible projector"))
        })
        .unwrap();

    let serial_groups = partition
        .try_map_patch_groups(std::slice::from_ref(&k), |group_proj, group| {
            let mut engine = CpuEngine::serial();
            let mut session = Session::new(&mut engine);
            let mut sum = group[0].data().clone();
            for patch in &group[1..] {
                sum = sum
                    .add(patch.data())
                    .map_err(PartitionedTreeTNError::from)?;
            }
            sum.scale_mut_on_session(scale.clone(), &mut session)
                .map_err(PartitionedTreeTNError::from)?;
            let rebuilt = SubDomainTreeTN::new(sum, group_proj.clone())?;
            Ok(vec![rebuilt
                .project(&proj_x0)?
                .expect("compatible projector")])
        })
        .unwrap();

    // Hold the process-global default backend lock on a background thread and run
    // the lane dispatches on a worker thread with a bounded deadline so any
    // accidental global-backend entry fails promptly instead of deadlocking CI.
    let (locked_tx, locked_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let holder = std::thread::spawn(move || {
        with_default_backend(|_global| {
            let _ = locked_tx.send(());
            let _ = release_rx.recv();
        });
    });
    locked_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("timed out acquiring process-global default backend lock");

    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let worker_partition = partition.clone();
    let worker_k = k.clone();
    let worker_proj_x0 = proj_x0.clone();
    let worker_scale = scale.clone();
    let worker = std::thread::spawn(move || {
        let mut lanes = make_lanes(2);
        let mapped_patches = worker_partition
            .try_map_patches_on_lanes(
                |patch, session| {
                    let mut scaled = patch.data().clone();
                    scaled
                        .scale_mut_on_session(worker_scale.clone(), session)
                        .map_err(PartitionedTreeTNError::from)?;
                    let rebuilt = SubDomainTreeTN::new_on_session(
                        scaled,
                        patch.projector().clone(),
                        session,
                    )?;
                    Ok(rebuilt
                        .project_on_session(&worker_proj_x0, session)?
                        .expect("compatible projector"))
                },
                &mut lanes,
            )
            .unwrap();

        let mapped_groups = worker_partition
            .try_map_patch_groups_on_lanes(
                std::slice::from_ref(&worker_k),
                |group_proj, group, session| {
                    let mut sum = group[0].data().clone();
                    for patch in &group[1..] {
                        sum = sum
                            .add(patch.data())
                            .map_err(PartitionedTreeTNError::from)?;
                    }
                    sum.scale_mut_on_session(worker_scale.clone(), session)
                        .map_err(PartitionedTreeTNError::from)?;
                    let rebuilt =
                        SubDomainTreeTN::new_on_session(sum, group_proj.clone(), session)?;
                    Ok(vec![rebuilt
                        .project_on_session(&worker_proj_x0, session)?
                        .expect("compatible projector")])
                },
                &mut lanes,
            )
            .unwrap();

        let mapped_partitions = PartitionedTreeTN::try_map_partitions_on_lanes(
            &[worker_partition.clone(), worker_partition],
            |_, patch, session| {
                let scaled = patch
                    .data()
                    .scale_on_session(worker_scale.clone(), session)
                    .map_err(PartitionedTreeTNError::from)?;
                let rebuilt =
                    SubDomainTreeTN::new_on_session(scaled, patch.projector().clone(), session)?;
                Ok(rebuilt
                    .project_on_session(&worker_proj_x0, session)?
                    .expect("compatible projector"))
            },
            &mut lanes,
        )
        .unwrap();

        let _ = done_tx.send((mapped_patches, mapped_groups, mapped_partitions));
    });

    let recv_result = done_rx.recv_timeout(std::time::Duration::from_secs(5));
    let _ = release_tx.send(());
    holder
        .join()
        .expect("default-backend holder thread panicked");
    let (lanes_patches, lanes_groups, lanes_partitions) = recv_result.expect(
        "timed out waiting for lane dispatch while process-global default backend was held",
    );
    worker.join().expect("lane worker thread panicked");

    assert_partitions_bit_identical(&lanes_patches, &serial_patches);
    assert_partitions_bit_identical(&lanes_groups, &serial_groups);
    for mapped in &lanes_partitions {
        assert_partitions_bit_identical(mapped, &serial_patches);
    }
}

#[test]
fn subdomain_new_and_project_on_session_c32_parity_and_ad_refusal() {
    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(3);
    let c32_tensor = IdxTensor::from_dense(
        vec![k.clone(), s.clone()],
        vec![
            Complex32::new(1.0, -0.5),
            Complex32::new(-2.25, 0.75),
            Complex32::new(3.5, 1.25),
            Complex32::new(-4.0, -1.5),
            Complex32::new(5.25, 0.25),
            Complex32::new(6.0, -2.0),
        ],
    )
    .unwrap();
    let c32_tree = TreeTN::from_tensors(vec![c32_tensor], vec![0usize]).unwrap();
    let proj_k0 = Projector::from_pairs([(k.clone(), 0)]).unwrap();
    let proj_s2 = Projector::from_pairs([(s.clone(), 2)]).unwrap();

    let expected_new_c32 = SubDomainTreeTN::new(c32_tree.clone(), proj_k0.clone()).unwrap();
    let expected_proj_c32 = expected_new_c32.project(&proj_s2).unwrap().unwrap();

    // AD-tracked tensor constructed outside the held default backend.
    let ad_a = DynIndex::new_dyn(2);
    let ad_tensor = IdxTensor::from_dense(vec![ad_a.clone()], vec![1.0_f64, 2.0])
        .unwrap()
        .enable_grad()
        .unwrap();
    let ad_tree = TreeTN::from_tensors(vec![ad_tensor], vec![0usize]).unwrap();
    let ad_proj = Projector::from_pairs([(ad_a.clone(), 0)]).unwrap();

    let (actual_new_c32, actual_proj_c32) = with_default_backend(|_global| {
        let mut engine = CpuEngine::serial();
        let mut session = Session::new(&mut engine);

        let actual_new_c32 =
            SubDomainTreeTN::new_on_session(c32_tree.clone(), proj_k0.clone(), &mut session)
                .unwrap();
        let actual_proj_c32 = actual_new_c32
            .project_on_session(&proj_s2, &mut session)
            .unwrap()
            .unwrap();

        let ad_new_err =
            SubDomainTreeTN::new_on_session(ad_tree.clone(), ad_proj.clone(), &mut session)
                .unwrap_err();
        assert!(
            matches!(
                ad_new_err,
                PartitionedTreeTNError::TensorConstruction { ref source }
                    if source.downcast_ref::<IdxTensorError>().is_some()
            ),
            "expected TensorConstruction with IdxTensorError source for AD-tracked new_on_session, got {ad_new_err:?}"
        );

        let ad_unprojected =
            SubDomainTreeTN::new_on_session(ad_tree, Projector::new(), &mut session).unwrap();
        let ad_proj_err = ad_unprojected
            .project_on_session(&ad_proj, &mut session)
            .unwrap_err();
        assert!(
            matches!(
                ad_proj_err,
                PartitionedTreeTNError::TensorConstruction { ref source }
                    if source.downcast_ref::<IdxTensorError>().is_some()
            ),
            "expected TensorConstruction with IdxTensorError source for AD-tracked project_on_session, got {ad_proj_err:?}"
        );

        (actual_new_c32, actual_proj_c32)
    });

    let actual_new_tensor = actual_new_c32
        .data()
        .tensor(actual_new_c32.data().node_index(&0).unwrap())
        .unwrap();
    assert!(actual_new_tensor.is_c32(), "expected exact C32 dtype");
    let expected_new_vals = expected_new_c32
        .data()
        .tensor(expected_new_c32.data().node_index(&0).unwrap())
        .unwrap()
        .to_vec::<Complex32>()
        .unwrap();
    let actual_new_vals = actual_new_tensor.to_vec::<Complex32>().unwrap();
    assert_eq!(
        actual_new_vals
            .iter()
            .map(|v| (v.re.to_bits(), v.im.to_bits()))
            .collect::<Vec<_>>(),
        expected_new_vals
            .iter()
            .map(|v| (v.re.to_bits(), v.im.to_bits()))
            .collect::<Vec<_>>(),
    );

    let actual_proj_tensor = actual_proj_c32
        .data()
        .tensor(actual_proj_c32.data().node_index(&0).unwrap())
        .unwrap();
    assert!(actual_proj_tensor.is_c32(), "expected exact C32 dtype");
    let expected_proj_vals = expected_proj_c32
        .data()
        .tensor(expected_proj_c32.data().node_index(&0).unwrap())
        .unwrap()
        .to_vec::<Complex32>()
        .unwrap();
    let actual_proj_vals = actual_proj_tensor.to_vec::<Complex32>().unwrap();
    assert_eq!(
        actual_proj_vals
            .iter()
            .map(|v| (v.re.to_bits(), v.im.to_bits()))
            .collect::<Vec<_>>(),
        expected_proj_vals
            .iter()
            .map(|v| (v.re.to_bits(), v.im.to_bits()))
            .collect::<Vec<_>>(),
    );
}

#[test]
fn lane_callback_entering_global_backend_panics_and_normal_paths_succeed() {
    use tensor4all_tensorbackend::default_eager_ctx;

    fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
        if let Some(msg) = payload.downcast_ref::<String>() {
            msg.clone()
        } else if let Some(msg) = payload.downcast_ref::<&str>() {
            (*msg).to_owned()
        } else {
            String::new()
        }
    }

    let k = DynIndex::new_dyn(2);
    let s = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);
    let p0 = Projector::from_pairs([(k.clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(k.clone(), 1)]).unwrap();
    let sub0 = SubDomainTreeTN::new(make_complex_chain(&k, &s, &x, 2, 0.4), p0).unwrap();
    let sub1 = SubDomainTreeTN::new(make_complex_chain(&k, &s, &x, 2, 1.1), p1).unwrap();
    let partition = PartitionedTreeTN::from_subdomains(vec![sub0, sub1]).unwrap();

    for lane_count in [1usize, 2usize] {
        // (a) Calling `with_default_backend` inside a lane callback must panic immediately.
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut lanes = make_lanes(lane_count);
            let _ = partition.try_map_patches_on_lanes(
                |patch, _session| {
                    let _ = with_default_backend(|backend| backend.num_threads());
                    Ok(patch.clone())
                },
                &mut lanes,
            );
        }))
        .expect_err("lane callback calling with_default_backend must panic");
        let msg = panic_message(err);
        assert!(
            msg.contains("lane worker thread")
                && msg.contains("with_default_backend")
                && msg.contains("*_on_session"),
            "unexpected panic message for lane_count={lane_count}: {msg}"
        );

        // (b) Calling `default_eager_ctx` inside a lane callback does NOT panic
        // because it is a lock-free `OnceLock` read.
        let mut lanes = make_lanes(lane_count);
        let eager_mapped = partition
            .try_map_patches_on_lanes(
                |patch, _session| {
                    assert!(default_eager_ctx().is_ok());
                    Ok(patch.clone())
                },
                &mut lanes,
            )
            .expect("lane callback calling default_eager_ctx must succeed");
        assert_partitions_bit_identical(&eager_mapped, &partition);

        // (c) Normal non-lane calls still succeed after unwinding.
        assert!(with_default_backend(|backend| backend.num_threads()) >= 1);
        assert!(default_eager_ctx().is_ok());

        // (d) Normal lane path using the explicit Session still passes.
        let mut lanes = make_lanes(lane_count);
        let mapped = partition
            .try_map_patches_on_lanes(
                |patch, session| {
                    let scaled = patch
                        .data()
                        .scale_on_session(AnyScalar::new_real(1.0), session)
                        .map_err(PartitionedTreeTNError::from)?;
                    SubDomainTreeTN::new_on_session(scaled, patch.projector().clone(), session)
                },
                &mut lanes,
            )
            .expect("normal lane path must succeed");
        assert_partitions_bit_identical(&mapped, &partition);
    }
}

// ============================================================================
// Dependent chains on the item session (`_on_session` forms)
// ============================================================================

/// Deterministic splitmix64 generator for reproducible full-rank test tensors
/// (same generator as `truncate_budget_sites.rs`).
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    }
}

/// A 4-node complex chain `(k -- x1 -- x2 -- s)` with pseudo-random entries
/// and two free site indices `x1`, `x2` (created once by the caller and shared
/// by every patch) between the projected `k` and `s`, so the middle bond
/// carries rank up to `min(dim(x1), dim(x2), bond_dim)` once the patch is
/// masked to its projector and a rank cap genuinely discards weight. The two
/// outer bonds have only the projected site on their far side, so they
/// compress to rank 1 in any exact rebuild.
fn make_full_rank_chain(
    k: &DynIndex,
    s: &DynIndex,
    x1: &DynIndex,
    x2: &DynIndex,
    bond_dim: usize,
    seed: f64,
) -> TreeTN<IdxTensor, usize> {
    let b01 = DynIndex::new_dyn(bond_dim);
    let b12 = DynIndex::new_dyn(bond_dim);
    let b23 = DynIndex::new_dyn(bond_dim);
    let mut rng = SplitMix64::new(seed.to_bits());
    let random = |rng: &mut SplitMix64, len: usize| -> Vec<Complex64> {
        (0..len)
            .map(|_| Complex64::new(rng.next_f64(), rng.next_f64()))
            .collect()
    };
    let d0 = random(&mut rng, k.dim * bond_dim);
    let d1 = random(&mut rng, bond_dim * x1.dim * bond_dim);
    let d2 = random(&mut rng, bond_dim * x2.dim * bond_dim);
    let d3 = random(&mut rng, bond_dim * s.dim);

    let t0 = IdxTensor::from_dense(vec![k.clone(), b01.clone()], d0).unwrap();
    let t1 = IdxTensor::from_dense(vec![b01, x1.clone(), b12.clone()], d1).unwrap();
    let t2 = IdxTensor::from_dense(vec![b12, x2.clone(), b23.clone()], d2).unwrap();
    let t3 = IdxTensor::from_dense(vec![b23, s.clone()], d3).unwrap();
    TreeTN::from_tensors(vec![t0, t1, t2, t3], vec![0usize, 1, 2, 3]).unwrap()
}

/// [`make_uneven_grouped_partition`] with full-rank bonds: same projectors and
/// uneven bond dims, pseudo-random entries (see [`make_full_rank_chain`] for
/// the site layout).
fn make_uneven_full_rank_partition(
    k: &DynIndex,
    s: &DynIndex,
    x1: &DynIndex,
    x2: &DynIndex,
    specs: &[(usize, usize, usize, f64)],
) -> PartitionedTreeTN<usize> {
    let patches = specs
        .iter()
        .map(|&(ik, is, bond_dim, seed)| {
            let proj = Projector::from_pairs([(k.clone(), ik), (s.clone(), is)]).unwrap();
            SubDomainTreeTN::new(make_full_rank_chain(k, s, x1, x2, bond_dim, seed), proj).unwrap()
        })
        .collect();
    PartitionedTreeTN::from_subdomains(patches).unwrap()
}

/// Each patch group of `partition` runs a two-step dependent chain inside one
/// `try_map_patch_groups_on_lanes` item, using only the item's session: a
/// truncated linear combination, then an adaptive truncation of its result.
fn chain_per_group_on_item_sessions(
    partition: &PartitionedTreeTN<usize>,
    group_by: &DynIndex,
    lane_count: usize,
) -> PartitionedTreeTN<usize> {
    let combine_opts = TruncationOptions::default().with_max_bond_dim(3);
    let mut lanes = make_lanes(lane_count);
    partition
        .try_map_patch_groups_on_lanes(
            std::slice::from_ref(group_by),
            |_group_proj, group, session| {
                let group_part = PartitionedTreeTN::from_subdomains(
                    group.iter().map(|p| (*p).clone()).collect(),
                )?;
                let combined = group_part.axpby_truncated_on_session(
                    AnyScalar::new_real(2.0),
                    &group_part,
                    AnyScalar::new_complex(-0.5, 0.25),
                    &0,
                    combine_opts,
                    session,
                )?;
                let truncated = truncate_adaptive_on_session(
                    session,
                    &combined,
                    &0,
                    1e-8,
                    BudgetAllocation::Norm,
                    Some(2),
                )?;
                Ok(truncated.values().cloned().collect())
            },
            &mut lanes,
        )
        .unwrap()
}

#[test]
fn dependent_chain_per_group_on_item_session_matches_whole_partition_chain() {
    let k = DynIndex::new_dyn(4);
    let s = DynIndex::new_dyn(3);
    let x1 = DynIndex::new_dyn(4);
    let x2 = DynIndex::new_dyn(4);
    let specs = [
        (3, 1, 4, 8.0),
        (1, 2, 5, 4.0),
        (2, 0, 1, 5.0),
        (0, 0, 3, 1.0),
        (1, 0, 2, 2.0),
        (3, 0, 2, 7.0),
        (2, 1, 4, 6.0),
        (1, 1, 3, 3.0),
    ];
    let partition = make_uneven_full_rank_partition(&k, &s, &x1, &x2, &specs);

    // The same chain, step by step over the whole partition.
    let mut lanes = make_lanes(2);
    let combined = partition
        .axpby_truncated_on_lanes(
            AnyScalar::new_real(2.0),
            &partition,
            AnyScalar::new_complex(-0.5, 0.25),
            &0,
            TruncationOptions::default().with_max_bond_dim(3),
            None,
            &mut lanes,
        )
        .unwrap();
    let expected = truncate_adaptive_on_lanes(
        &mut lanes,
        &combined,
        &0,
        1e-8,
        BudgetAllocation::Norm,
        Some(2),
        None,
    )
    .unwrap();
    assert!(
        expected.values().any(|p| p.data().link_dims().contains(&2)),
        "the bond cap must be active for the chain to test truncation"
    );

    // Holding the process-global backend makes any entry to it from a lane
    // deadlock; the lane-scope guard turns it into a panic.
    let worker_partition = partition.clone();
    let worker_k = k.clone();
    let per_group = with_default_backend(|_global| {
        let (tx, rx) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            let results: Vec<_> = [1usize, 3]
                .into_iter()
                .map(|lanes| chain_per_group_on_item_sessions(&worker_partition, &worker_k, lanes))
                .collect();
            let _ = tx.send(results);
        });
        let received = rx
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("a dependent chain on an item session entered the process-global backend");
        handle.join().expect("worker thread panicked");
        received
    });
    for actual in &per_group {
        assert_partitions_bit_identical(actual, &expected);
    }
}
