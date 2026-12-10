//! Equivalence, rejection, and scaling tests for `PartitionedTreeTN::from_disjoint_subdomains`
//! and `PartitionedTreeTN::replace_selected`.

use std::time::Instant;

use hataori_tenferro::TenferroLanes;
use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_partitionedtreetn::{
    PartitionedTreeTN, PartitionedTreeTNError, Projector, SubDomainTreeTN,
};
use tensor4all_treetn::TreeTN;

fn make_two_site_patch(
    s0: &DynIndex,
    s1: &DynIndex,
    val0: usize,
    scale: f64,
) -> SubDomainTreeTN<usize> {
    let bond = DynIndex::new_dyn(1);
    let tree = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0.clone(), bond.clone()], vec![scale, 2.0 * scale])
                .expect("t0"),
            IdxTensor::from_dense(vec![bond, s1.clone()], vec![3.0, 4.0]).expect("t1"),
        ],
        vec![0usize, 1usize],
    )
    .expect("tree");
    let proj = Projector::from_pairs([(s0.clone(), val0)]).expect("proj");
    SubDomainTreeTN::new(tree, proj).expect("subdomain")
}

fn make_n_bit_patches(num_bits: usize) -> (Vec<DynIndex>, Vec<SubDomainTreeTN<usize>>) {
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
    (sites, patches)
}

#[test]
fn from_disjoint_subdomains_matches_from_subdomains() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let p0 = make_two_site_patch(&s0, &s1, 0, 1.0);
    let p1 = make_two_site_patch(&s0, &s1, 1, 2.0);

    let via_general = PartitionedTreeTN::from_subdomains(vec![p0.clone(), p1.clone()]).unwrap();
    let via_disjoint = PartitionedTreeTN::from_disjoint_subdomains(vec![p0, p1]).unwrap();

    assert_eq!(via_disjoint.len(), via_general.len());
    for (proj, patch) in via_general.iter() {
        let other = via_disjoint.get(proj).expect("present");
        assert_eq!(other.projector(), patch.projector());
        assert_eq!(
            other.data().to_dense().unwrap().to_vec::<f64>().unwrap(),
            patch.data().to_dense().unwrap().to_vec::<f64>().unwrap()
        );
    }

    let empty = PartitionedTreeTN::<usize>::from_disjoint_subdomains(vec![]).unwrap();
    assert!(empty.is_empty());
}

#[test]
fn from_disjoint_subdomains_rejects_invalid_inputs() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let p0 = make_two_site_patch(&s0, &s1, 0, 1.0);

    // DType mismatch (f64 vs Complex64)
    let bond = DynIndex::new_dyn(1);
    let complex_tree = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(
                vec![s0.clone(), bond.clone()],
                vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)],
            )
            .unwrap(),
            IdxTensor::from_dense(
                vec![bond, s1.clone()],
                vec![Complex64::new(3.0, 0.0), Complex64::new(4.0, 0.0)],
            )
            .unwrap(),
        ],
        vec![0usize, 1usize],
    )
    .unwrap();
    let complex_patch = SubDomainTreeTN::new(
        complex_tree,
        Projector::from_pairs([(s0.clone(), 1)]).unwrap(),
    )
    .unwrap();
    let err =
        PartitionedTreeTN::from_disjoint_subdomains(vec![p0.clone(), complex_patch]).unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::DTypeMismatch { .. }));

    // Site-index mismatch
    let other_s1 = DynIndex::new_dyn(2);
    let wrong_site = make_two_site_patch(&s0, &other_s1, 1, 1.0);
    let err =
        PartitionedTreeTN::from_disjoint_subdomains(vec![p0.clone(), wrong_site]).unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::SiteIndexMismatch));

    // Topology mismatch (1 node vs 2 nodes)
    let one_node = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0.clone(), s1.clone()], vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
        ],
        vec![0usize],
    )
    .unwrap();
    let one_node_patch =
        SubDomainTreeTN::new(one_node, Projector::from_pairs([(s0.clone(), 1)]).unwrap()).unwrap();
    let err = PartitionedTreeTN::from_disjoint_subdomains(vec![p0, one_node_patch]).unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::TopologyMismatch));
}

#[test]
fn replace_selected_matches_rebuild_and_preserves_coverage() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let p0 = make_two_site_patch(&s0, &s1, 0, 1.0);
    let p1 = make_two_site_patch(&s0, &s1, 1, 2.0);
    let k0 = p0.projector().clone();
    let k1 = p1.projector().clone();

    let base = PartitionedTreeTN::from_subdomains(vec![p0.clone(), p1.clone()])
        .unwrap()
        .with_coverage(vec![k0.clone(), k1.clone()])
        .unwrap();

    // Empty replacement is a no-op
    let unchanged = base.replace_selected(std::iter::empty()).unwrap();
    assert_eq!(unchanged.len(), 2);
    assert_eq!(unchanged.coverage(), base.coverage());

    // Replace one patch
    let p0_new = make_two_site_patch(&s0, &s1, 0, 7.0);
    let replaced = base
        .replace_selected([(k0.clone(), p0_new.clone())])
        .unwrap();
    let expected = PartitionedTreeTN::from_subdomains(vec![p0_new, p1])
        .unwrap()
        .with_coverage(vec![k0.clone(), k1.clone()])
        .unwrap();

    assert_eq!(replaced.len(), expected.len());
    assert_eq!(replaced.coverage(), expected.coverage());
    for (proj, patch) in expected.iter() {
        let got = replaced.get(proj).expect("present");
        assert_eq!(
            got.data().to_dense().unwrap().to_vec::<f64>().unwrap(),
            patch.data().to_dense().unwrap().to_vec::<f64>().unwrap()
        );
    }
}

#[test]
fn replace_selected_rejects_invalid_inputs() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let p0 = make_two_site_patch(&s0, &s1, 0, 1.0);
    let k0 = p0.projector().clone();
    let base = PartitionedTreeTN::from_subdomains(vec![p0.clone()]).unwrap();

    // 1. Unknown key
    let p1 = make_two_site_patch(&s0, &s1, 1, 2.0);
    let k1 = p1.projector().clone();
    let err = base
        .replace_selected([(k1.clone(), p1.clone())])
        .unwrap_err();
    assert!(matches!(
        err,
        PartitionedTreeTNError::LayoutMismatch { ref projector } if projector == &k1
    ));

    // 2. Duplicate key in changed
    let err = base
        .replace_selected([(k0.clone(), p0.clone()), (k0.clone(), p0.clone())])
        .unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::OverlappingProjectors));

    // 3. Patch projector != key
    let err = base.replace_selected([(k0.clone(), p1)]).unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::ProjectorMismatch));

    // 4. DType mismatch
    let bond = DynIndex::new_dyn(1);
    let complex_tree = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(
                vec![s0.clone(), bond.clone()],
                vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)],
            )
            .unwrap(),
            IdxTensor::from_dense(
                vec![bond, s1.clone()],
                vec![Complex64::new(3.0, 0.0), Complex64::new(4.0, 0.0)],
            )
            .unwrap(),
        ],
        vec![0usize, 1usize],
    )
    .unwrap();
    let complex_patch = SubDomainTreeTN::new(complex_tree, k0.clone()).unwrap();
    let err = base
        .replace_selected([(k0.clone(), complex_patch)])
        .unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::DTypeMismatch { .. }));

    // 5. Site-index mismatch
    let other_s1 = DynIndex::new_dyn(2);
    let wrong_site = make_two_site_patch(&s0, &other_s1, 0, 1.0);
    let err = base
        .replace_selected([(k0.clone(), wrong_site)])
        .unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::SiteIndexMismatch));

    // 6. Topology mismatch
    let one_node = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0.clone(), s1.clone()], vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
        ],
        vec![0usize],
    )
    .unwrap();
    let one_node_patch = SubDomainTreeTN::new(one_node, k0.clone()).unwrap();
    let err = base.replace_selected([(k0, one_node_patch)]).unwrap_err();
    assert!(matches!(err, PartitionedTreeTNError::TopologyMismatch));
}

#[test]
fn scaling_certified_disjoint_and_replace_selected_avoid_quadratic_overlap_check() {
    // 10 bits => N = 1024 disjoint patches.
    let (_sites, patches) = make_n_bit_patches(10);
    assert_eq!(patches.len(), 1024);

    let t0 = Instant::now();
    let base = PartitionedTreeTN::from_subdomains(patches.clone()).unwrap();
    let dt_from_subdomains = t0.elapsed();

    let t1 = Instant::now();
    let disjoint = PartitionedTreeTN::from_disjoint_subdomains(patches.clone()).unwrap();
    let dt_from_disjoint = t1.elapsed();
    assert_eq!(disjoint.len(), base.len());

    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let t2 = Instant::now();
    let mapped = base
        .try_map_patches_on_lanes(|patch, _session| Ok(patch.clone()), &mut lanes)
        .unwrap();
    let dt_map_lanes = t2.elapsed();
    assert_eq!(mapped.len(), base.len());

    let updates: Vec<(Projector, SubDomainTreeTN<usize>)> = patches
        .iter()
        .take(4)
        .map(|p| (p.projector().clone(), p.clone()))
        .collect();
    let t3 = Instant::now();
    let replaced = base.replace_selected(updates).unwrap();
    let dt_replace = t3.elapsed();
    assert_eq!(replaced.len(), base.len());

    eprintln!(
        "N=1024 timings: from_subdomains={:?}, from_disjoint_subdomains={:?}, \
         try_map_patches_on_lanes={:?}, replace_selected(k=4)={:?}",
        dt_from_subdomains, dt_from_disjoint, dt_map_lanes, dt_replace
    );

    assert!(
        dt_from_disjoint < dt_from_subdomains,
        "expected from_disjoint_subdomains ({dt_from_disjoint:?}) < from_subdomains ({dt_from_subdomains:?})"
    );
    assert!(
        dt_replace < dt_from_subdomains,
        "expected replace_selected ({dt_replace:?}) < from_subdomains ({dt_from_subdomains:?})"
    );
}
