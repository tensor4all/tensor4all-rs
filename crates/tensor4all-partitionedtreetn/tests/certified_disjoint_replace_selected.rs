//! Equivalence, rejection, and scaling tests for `PartitionedTreeTN::from_disjoint_subdomains`
//! and `PartitionedTreeTN::replace_selected`.

use std::time::Instant;

use num_complex::Complex64;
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
    fn best_of<F: FnMut() -> std::time::Duration>(mut f: F) -> std::time::Duration {
        (0..5).map(|_| f()).min().unwrap()
    }

    fn measure(
        bits: usize,
    ) -> (
        std::time::Duration,
        std::time::Duration,
        std::time::Duration,
    ) {
        let (_sites, patches) = make_n_bit_patches(bits);
        // Warm the allocator and the code paths once before timing.
        let _ = PartitionedTreeTN::from_subdomains(patches.clone()).unwrap();
        let from_subdomains = best_of(|| {
            let p = patches.clone();
            let t = Instant::now();
            let _ = PartitionedTreeTN::from_subdomains(p).unwrap();
            t.elapsed()
        });
        let from_disjoint = best_of(|| {
            let p = patches.clone();
            let t = Instant::now();
            let _ = PartitionedTreeTN::from_disjoint_subdomains(p).unwrap();
            t.elapsed()
        });
        let base = PartitionedTreeTN::from_disjoint_subdomains(patches.clone()).unwrap();
        let updates: Vec<(Projector, SubDomainTreeTN<usize>)> = patches
            .iter()
            .take(4)
            .map(|p| (p.projector().clone(), p.clone()))
            .collect();
        let replace_selected = best_of(|| {
            let t = Instant::now();
            let replaced = base.replace_selected(updates.clone()).unwrap();
            assert_eq!(replaced.len(), base.len());
            t.elapsed()
        });
        (from_subdomains, from_disjoint, replace_selected)
    }

    // 9 bits => N = 512 and 10 bits => N = 1024. Doubling the patch count
    // doubles a linear pass and quadruples a quadratic one, so a generous
    // 3.2x bound separates the two without depending on absolute wall-clock.
    // The old direct `disjoint < from_subdomains` comparison had only a ~10%
    // margin and flipped on a noisy macOS runner (tensor4all-rs#1730).
    let (sub_512, disjoint_512, _) = measure(9);
    let (sub_1024, disjoint_1024, replace_1024) = measure(10);

    eprintln!(
        "N=1024: from_subdomains={sub_1024:?} (N=512: {sub_512:?}), \
         from_disjoint_subdomains={disjoint_1024:?} (N=512: {disjoint_512:?}), \
         replace_selected(k=4)={replace_1024:?}"
    );

    let growth = |small: std::time::Duration, large: std::time::Duration| {
        large.as_secs_f64() / small.as_secs_f64()
    };
    assert!(
        growth(sub_512, sub_1024) < 3.2,
        "from_subdomains grew {:.2}x when N doubled (512 -> 1024): {sub_512:?} -> {sub_1024:?}",
        growth(sub_512, sub_1024)
    );
    assert!(
        growth(disjoint_512, disjoint_1024) < 3.2,
        "from_disjoint_subdomains grew {:.2}x when N doubled (512 -> 1024): {disjoint_512:?} -> {disjoint_1024:?}",
        growth(disjoint_512, disjoint_1024)
    );
    // `replace_selected` changes only 4 patches, so it must not rebuild the
    // 1024-patch partition it is given.
    assert!(
        replace_1024 < sub_1024,
        "expected replace_selected ({replace_1024:?}) < from_subdomains ({sub_1024:?})"
    );
}
