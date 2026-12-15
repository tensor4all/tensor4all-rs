use std::time::Instant;

use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN, TenferroLanes};
use tensor4all_tensorbackend::CpuEngine;
use tensor4all_treetn::TreeTN;

fn graded_1d_axis(sites: &[DynIndex]) -> Vec<Projector> {
    let d_max = sites.len();
    let mut out = Vec::with_capacity(d_max + 1);
    for k in 0..d_max {
        let mut pairs = Vec::with_capacity(k + 1);
        for site in &sites[..k] {
            pairs.push((site.clone(), 0));
        }
        pairs.push((sites[k].clone(), 1));
        out.push(Projector::from_pairs(pairs).unwrap());
    }
    let deepest: Vec<(DynIndex, usize)> = sites.iter().map(|s| (s.clone(), 0)).collect();
    out.push(Projector::from_pairs(deepest).unwrap());
    out
}

fn build_rank1_product_tree(sites: &[DynIndex]) -> TreeTN<IdxTensor, usize> {
    let n = sites.len();
    let bonds: Vec<DynIndex> = (0..n.saturating_sub(1))
        .map(|_| DynIndex::new_dyn(1))
        .collect();
    let mut tensors = Vec::with_capacity(n);
    let mut nodes = Vec::with_capacity(n);
    for i in 0..n {
        let mut inds = Vec::new();
        if i > 0 {
            inds.push(bonds[i - 1].clone());
        }
        inds.push(sites[i].clone());
        if i + 1 < n {
            inds.push(bonds[i].clone());
        }
        let dim = sites[i].dim;
        let data: Vec<f64> = (0..dim).map(|v| (v + 1) as f64).collect();
        tensors.push(IdxTensor::from_dense(inds, data).unwrap());
        nodes.push(i);
    }
    TreeTN::from_tensors(tensors, nodes).unwrap()
}

#[test]
fn restrict_and_restrict_on_lanes_deep_graded_selection() {
    let d_max = 21;
    let x_sites: Vec<DynIndex> = (0..d_max).map(|_| DynIndex::new_dyn(2)).collect();
    let y_sites: Vec<DynIndex> = (0..d_max).map(|_| DynIndex::new_dyn(2)).collect();
    let mut all_sites = Vec::with_capacity(2 * d_max);
    all_sites.extend(x_sites.iter().cloned());
    all_sites.extend(y_sites.iter().cloned());

    // Build a single-patch partition covering only the deepest cell so patch
    // projection itself is O(1) while `selection` has 484 variable-depth projectors.
    let xs = graded_1d_axis(&x_sites);
    let ys = graded_1d_axis(&y_sites);
    let mut selection = Vec::with_capacity(xs.len() * ys.len());
    for px in &xs {
        for py in &ys {
            selection.push(px.intersection(py).unwrap());
        }
    }
    assert_eq!(selection.len(), 484);

    let deepest = selection.last().unwrap().clone();
    let tree = build_rank1_product_tree(&all_sites);
    let partition =
        PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(tree, deepest.clone()).unwrap())
            .unwrap();
    assert_eq!(partition.coverage(), None);

    // Full graded selection -> coverage remains None.
    let t0 = Instant::now();
    let restricted_full = partition.restrict(&selection).unwrap();
    let dt_serial = t0.elapsed();
    assert_eq!(restricted_full.coverage(), None);
    assert_eq!(restricted_full.len(), 1);
    assert!(restricted_full.contains(&deepest));

    // Partial graded selection (missing deepest cell) -> coverage is Some(...).
    let partial = &selection[..selection.len() - 1];
    let restricted_partial = partition.restrict(partial).unwrap();
    assert_eq!(restricted_partial.coverage().map(<[_]>::len), Some(483));
    assert!(restricted_partial.is_empty());

    // Parity with restrict_on_lanes for L = 1, 2, 4.
    for n_lanes in [1usize, 2, 4] {
        let engines: Vec<CpuEngine> = (0..n_lanes).map(|_| CpuEngine::serial()).collect();
        let mut lanes = TenferroLanes::new(engines).unwrap();

        let lanes_full = partition.restrict_on_lanes(&selection, &mut lanes).unwrap();
        assert_eq!(lanes_full.coverage(), None);
        assert_eq!(lanes_full.len(), 1);
        assert!(lanes_full.contains(&deepest));

        let lanes_partial = partition.restrict_on_lanes(partial, &mut lanes).unwrap();
        assert_eq!(lanes_partial.coverage().map(<[_]>::len), Some(483));
        assert!(lanes_partial.is_empty());
    }

    eprintln!("restrict on 484 graded projectors (d_max=21): {dt_serial:?}");
}

#[test]
fn restrict_mixed_dim_1_and_3_parity() {
    let s1 = DynIndex::new_dyn(1);
    let s3 = DynIndex::new_dyn(3);
    let tree = build_rank1_product_tree(&[s1.clone(), s3.clone()]);
    let partition = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::new(tree, Projector::from_pairs([(s3.clone(), 0)]).unwrap()).unwrap(),
    )
    .unwrap();

    let full_sel = [
        Projector::from_pairs([(s1.clone(), 0), (s3.clone(), 0)]).unwrap(),
        Projector::from_pairs([(s1.clone(), 0), (s3.clone(), 1)]).unwrap(),
        Projector::from_pairs([(s1.clone(), 0), (s3.clone(), 2)]).unwrap(),
    ];
    let partial_sel = &full_sel[..2];

    let r_full = partition.restrict(&full_sel).unwrap();
    assert_eq!(r_full.coverage(), None);
    let r_part = partition.restrict(partial_sel).unwrap();
    assert_eq!(r_part.coverage().map(<[_]>::len), Some(2));

    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let l_full = partition.restrict_on_lanes(&full_sel, &mut lanes).unwrap();
    assert_eq!(l_full.coverage(), None);
    let l_part = partition
        .restrict_on_lanes(partial_sel, &mut lanes)
        .unwrap();
    assert_eq!(l_part.coverage().map(<[_]>::len), Some(2));
}
