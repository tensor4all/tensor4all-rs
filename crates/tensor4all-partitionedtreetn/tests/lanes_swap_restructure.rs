//! Multi-lane `try_map_patches_on_lanes` parity and global-backend-isolation
//! tests for `TreeTN::swap_site_indices_on_session` and
//! `TreeTN::restructure_to_on_session`.

use std::collections::{HashMap, HashSet};
use std::sync::mpsc;
use std::time::Duration;

use hataori_tenferro::TenferroLanes;
use tenferro_cpu::CpuEngine;
use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
use tensor4all_tensorbackend::with_default_backend;
use tensor4all_treetn::{RestructureOptions, SiteIndexNetwork, SwapOptions, TreeTN};

fn make_four_patch_partition(p: &DynIndex, a: &DynIndex, b: &DynIndex) -> PartitionedTreeTN<usize> {
    let mut patches = Vec::new();
    for patch_id in 0..4usize {
        let bond_pa = DynIndex::new_dyn(2);
        let bond_ab = DynIndex::new_dyn(2);
        let scale = (patch_id + 1) as f64;
        let tp = IdxTensor::from_dense_compact(
            vec![p.clone(), bond_pa.clone()],
            vec![
                scale,
                0.2 * scale,
                -0.3 * scale,
                0.7 * scale,
                0.4 * scale,
                -0.1 * scale,
                0.6 * scale,
                0.5 * scale,
            ],
        )
        .unwrap();
        let ta = IdxTensor::from_dense_compact(
            vec![bond_pa, a.clone(), bond_ab.clone()],
            vec![0.5, -0.1, 0.3, 0.8, -0.2, 0.4, 0.6, 0.9],
        )
        .unwrap();
        let tb =
            IdxTensor::from_dense_compact(vec![bond_ab, b.clone()], vec![1.0, -0.5, 0.25, 0.75])
                .unwrap();
        let tree =
            TreeTN::<IdxTensor, usize>::from_tensors(vec![tp, ta, tb], vec![0, 1, 2]).unwrap();
        let projector = Projector::from_pairs([(p.clone(), patch_id)]).unwrap();
        patches.push(SubDomainTreeTN::new(tree, projector).unwrap());
    }
    PartitionedTreeTN::from_subdomains(patches).unwrap()
}

#[test]
fn try_map_patches_on_lanes_swap_and_restructure_matches_serial_without_global_backend() {
    let p = DynIndex::new_dyn(4);
    let a = DynIndex::new_dyn(2);
    let b = DynIndex::new_dyn(2);
    let partition = make_four_patch_partition(&p, &a, &b);

    // Swap `a` and `b` between nodes 1 and 2 on every patch.
    let mut swap_target = HashMap::new();
    swap_target.insert(a.clone(), 2usize);
    swap_target.insert(b.clone(), 1usize);

    let serial_swapped = partition
        .try_map_patches(|patch| {
            let mut tree = patch.data().clone();
            tree.swap_site_indices(&swap_target, &SwapOptions::default())?;
            SubDomainTreeTN::new(tree, patch.projector().clone())
        })
        .unwrap();

    // Restructure: swap `a` and `b` into target node names (0 -> 0, 1 -> 1 with b, 2 -> 2 with a).
    let mut restructure_target = SiteIndexNetwork::new();
    restructure_target
        .add_node(0usize, HashSet::from([p.clone()]))
        .unwrap();
    restructure_target
        .add_node(1usize, HashSet::from([b.clone()]))
        .unwrap();
    restructure_target
        .add_node(2usize, HashSet::from([a.clone()]))
        .unwrap();
    restructure_target.add_edge(&0usize, &1usize).unwrap();
    restructure_target.add_edge(&1usize, &2usize).unwrap();

    let serial_restructured = partition
        .try_map_patches(|patch| {
            let tree = patch
                .data()
                .restructure_to(&restructure_target, &RestructureOptions::default())?;
            SubDomainTreeTN::new(tree, patch.projector().clone())
        })
        .unwrap();

    let mut ref_swapped_1_lane: Option<PartitionedTreeTN<usize>> = None;
    let mut ref_restructured_1_lane: Option<PartitionedTreeTN<usize>> = None;

    for lane_count in [1usize, 2, 4] {
        let (lanes_swapped, lanes_restructured) = with_default_backend(|_global| {
            let (done_tx, done_rx) = mpsc::channel();
            let partition_clone = partition.clone();
            let swap_target_clone = swap_target.clone();
            let restructure_target_clone = restructure_target.clone();
            let worker = std::thread::spawn(move || {
                let mut lanes =
                    TenferroLanes::new((0..lane_count).map(|_| CpuEngine::serial()).collect())
                        .unwrap();

                let swapped = partition_clone
                    .try_map_patches_on_lanes(
                        |patch, session| {
                            let mut tree = patch.data().clone();
                            tree.swap_site_indices_on_session(
                                &swap_target_clone,
                                &SwapOptions::default(),
                                session,
                            )?;
                            SubDomainTreeTN::new_on_session(
                                tree,
                                patch.projector().clone(),
                                session,
                            )
                        },
                        &mut lanes,
                    )
                    .unwrap();

                let restructured = partition_clone
                    .try_map_patches_on_lanes(
                        |patch, session| {
                            let tree = patch.data().restructure_to_on_session(
                                &restructure_target_clone,
                                &RestructureOptions::default(),
                                session,
                            )?;
                            SubDomainTreeTN::new_on_session(
                                tree,
                                patch.projector().clone(),
                                session,
                            )
                        },
                        &mut lanes,
                    )
                    .unwrap();

                done_tx.send((swapped, restructured)).unwrap();
            });
            let res = done_rx
                .recv_timeout(Duration::from_secs(15))
                .expect("multi-lane swap/restructure blocked on the process-global backend");
            worker.join().unwrap();
            res
        });

        assert_eq!(lanes_swapped.len(), serial_swapped.len());
        for key in serial_swapped.projectors() {
            let da = lanes_swapped
                .get(key)
                .unwrap()
                .data()
                .contract_to_tensor()
                .unwrap();
            let db = serial_swapped
                .get(key)
                .unwrap()
                .data()
                .contract_to_tensor()
                .unwrap();
            assert!(da.distance(&db).unwrap() < 1e-12);
        }

        assert_eq!(lanes_restructured.len(), serial_restructured.len());
        for key in serial_restructured.projectors() {
            let da = lanes_restructured
                .get(key)
                .unwrap()
                .data()
                .contract_to_tensor()
                .unwrap();
            let db = serial_restructured
                .get(key)
                .unwrap()
                .data()
                .contract_to_tensor()
                .unwrap();
            assert!(da.distance(&db).unwrap() < 1e-12);
        }

        // Bit-identity across 1, 2, and 4 lanes.
        if let Some(ref base) = ref_swapped_1_lane {
            for key in base.projectors() {
                let va = lanes_swapped
                    .get(key)
                    .unwrap()
                    .data()
                    .contract_to_tensor()
                    .unwrap()
                    .to_vec::<f64>()
                    .unwrap();
                let vb = base
                    .get(key)
                    .unwrap()
                    .data()
                    .contract_to_tensor()
                    .unwrap()
                    .to_vec::<f64>()
                    .unwrap();
                assert_eq!(va.len(), vb.len());
                for (x, y) in va.iter().zip(&vb) {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "lane_count={lane_count} swap not bit-identical to 1-lane"
                    );
                }
            }
        } else {
            ref_swapped_1_lane = Some(lanes_swapped);
        }

        if let Some(ref base) = ref_restructured_1_lane {
            for key in base.projectors() {
                let va = lanes_restructured
                    .get(key)
                    .unwrap()
                    .data()
                    .contract_to_tensor()
                    .unwrap()
                    .to_vec::<f64>()
                    .unwrap();
                let vb = base
                    .get(key)
                    .unwrap()
                    .data()
                    .contract_to_tensor()
                    .unwrap()
                    .to_vec::<f64>()
                    .unwrap();
                assert_eq!(va.len(), vb.len());
                for (x, y) in va.iter().zip(&vb) {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "lane_count={lane_count} restructure not bit-identical to 1-lane"
                    );
                }
            }
        } else {
            ref_restructured_1_lane = Some(lanes_restructured);
        }
    }
}
