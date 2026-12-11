//! Deterministic work-count tests proving that `from_disjoint_subdomains`,
//! projector-preserving `try_map_patches*`, and `replace_selected` skip the
//! whole-partition overlap check (and that `replace_selected` validates only
//! the replaced patches).

use hataori_tenferro::TenferroLanes;
use tenferro_cpu::CpuEngine;
use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_treetn::TreeTN;

use crate::projector::index::OVERLAP_CHECK_CALLS;
use crate::subdomain_tree_tn::VALIDATE_INVARIANTS_CALLS;
use crate::{PartitionedTreeTN, Projector, SubDomainTreeTN};

fn make_n_bit_patches(num_bits: usize) -> Vec<SubDomainTreeTN<usize>> {
    let sites: Vec<DynIndex> = (0..num_bits).map(|_| DynIndex::new_dyn(2)).collect();
    let count = 1usize << num_bits;
    let mut patches = Vec::with_capacity(count);
    for idx in 0..count {
        let mut pairs = Vec::with_capacity(num_bits);
        let mut tensors = Vec::with_capacity(num_bits);
        let mut prev_bond: Option<DynIndex> = None;
        for (bit, site) in sites.iter().enumerate() {
            let coord = (idx >> bit) & 1;
            pairs.push((site.clone(), coord));
            let next_bond = if bit + 1 < num_bits {
                Some(DynIndex::new_dyn(1))
            } else {
                None
            };
            let mut inds = Vec::new();
            if let Some(ref b) = prev_bond {
                inds.push(b.clone());
            }
            inds.push(site.clone());
            if let Some(ref b) = next_bond {
                inds.push(b.clone());
            }
            let mut data = vec![0.0_f64; 2];
            data[coord] = if bit == 0 { (idx + 1) as f64 } else { 1.0 };
            tensors.push(IdxTensor::from_dense(inds, data).expect("tensor"));
            prev_bond = next_bond;
        }
        let names: Vec<usize> = (0..num_bits).collect();
        let tree = TreeTN::from_tensors(tensors, names).expect("tree");
        let proj = Projector::from_pairs(pairs).expect("proj");
        patches.push(SubDomainTreeTN::new(tree, proj).expect("subdomain"));
    }
    patches
}

fn measure_validation_work<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    OVERLAP_CHECK_CALLS.with(|count| count.set(0));
    VALIDATE_INVARIANTS_CALLS.with(|count| count.set(0));
    let result = f();
    let overlap_checks = OVERLAP_CHECK_CALLS.with(std::cell::Cell::get);
    let invariant_checks = VALIDATE_INVARIANTS_CALLS.with(std::cell::Cell::get);
    (result, overlap_checks, invariant_checks)
}

#[test]
fn certified_disjoint_and_replace_selected_skip_overlap_check_and_whole_partition_validation() {
    // 10 bits => N = 1024 disjoint patches.
    let patches = make_n_bit_patches(10);
    let n = patches.len();
    assert_eq!(n, 1024);

    let (base, overlap_subdomains, invariants_subdomains) =
        measure_validation_work(|| PartitionedTreeTN::from_subdomains(patches.clone()).unwrap());
    assert_eq!(overlap_subdomains, 1);
    assert_eq!(invariants_subdomains, n);

    let (disjoint, overlap_disjoint, invariants_disjoint) = measure_validation_work(|| {
        PartitionedTreeTN::from_disjoint_subdomains(patches.clone()).unwrap()
    });
    assert_eq!(disjoint.len(), n);
    assert_eq!(overlap_disjoint, 0);
    assert_eq!(invariants_disjoint, n);

    let (mapped_serial, overlap_map_serial, invariants_map_serial) =
        measure_validation_work(|| base.try_map_patches(|patch| Ok(patch.clone())).unwrap());
    assert_eq!(mapped_serial.len(), n);
    assert_eq!(overlap_map_serial, 0);
    assert_eq!(invariants_map_serial, n);

    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let (mapped_lanes, overlap_map_lanes, invariants_map_lanes) = measure_validation_work(|| {
        base.try_map_patches_on_lanes(|patch, _session| Ok(patch.clone()), &mut lanes)
            .unwrap()
    });
    assert_eq!(mapped_lanes.len(), n);
    assert_eq!(overlap_map_lanes, 0);
    assert_eq!(invariants_map_lanes, n);

    let k = 4usize;
    let updates: Vec<(Projector, SubDomainTreeTN<usize>)> = patches
        .iter()
        .take(k)
        .map(|p| (p.projector().clone(), p.clone()))
        .collect();
    let (replaced, overlap_replace, invariants_replace) =
        measure_validation_work(|| base.replace_selected(updates).unwrap());
    assert_eq!(replaced.len(), n);
    assert_eq!(overlap_replace, 0);
    assert_eq!(invariants_replace, k);
}

#[test]
fn non_projector_preserving_map_still_runs_overlap_check() {
    let site = DynIndex::new_dyn(2);
    let make = |coord: usize| {
        let mut data = vec![0.0_f64; 2];
        data[coord] = (coord + 1) as f64;
        let tree = TreeTN::from_tensors(
            vec![IdxTensor::from_dense(vec![site.clone()], data).unwrap()],
            vec![0usize],
        )
        .unwrap();
        SubDomainTreeTN::new(
            tree,
            Projector::from_pairs([(site.clone(), coord)]).unwrap(),
        )
        .unwrap()
    };
    let p0 = make(0);
    let p1 = make(1);
    let base = PartitionedTreeTN::from_subdomains(vec![p0.clone(), p1.clone()]).unwrap();

    // Swapping projectors breaks projector preservation, so try_map_patches
    // must fall back to `from_subdomains` and run the overlap check.
    let (_swapped, overlap_calls, _) = measure_validation_work(|| {
        base.try_map_patches(|patch| {
            let flipped = if patch.projector() == p0.projector() {
                p1.clone()
            } else {
                p0.clone()
            };
            Ok(flipped)
        })
        .unwrap()
    });
    assert_eq!(overlap_calls, 1);
}
