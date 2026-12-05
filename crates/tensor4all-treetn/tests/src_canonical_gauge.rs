//! Regression test for #1635: SRC results must carry a true canonical gauge.

use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_treetn::{
    contraction::{contract, ContractionOptions, SrcOptions},
    TreeTN,
};

fn chain(n: usize, sites: &[Vec<DynIndex>], offset: f64) -> TreeTN<IdxTensor, usize> {
    let mut indices = sites.to_vec();
    for a in 0..n - 1 {
        let bond = DynIndex::new_dyn(2);
        indices[a].push(bond.clone());
        indices[a + 1].push(bond);
    }
    let tensors = indices
        .into_iter()
        .enumerate()
        .map(|(node, idx)| {
            let len: usize = idx.iter().map(|i| i.dim).product();
            let values = (0..len)
                .map(|i| ((i as f64 + offset + 1.7 * node as f64) * 0.37).sin() * 0.5)
                .collect();
            IdxTensor::from_dense(idx, values).unwrap()
        })
        .collect();
    TreeTN::from_tensors(tensors, (0..n).collect()).unwrap()
}

#[test]
fn src_chain_norm_matches_dense_norm() {
    for n in [2usize, 3, 4] {
        for fixed in [true, false] {
            let shared: Vec<DynIndex> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
            let outs: Vec<DynIndex> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
            let a = chain(
                n,
                &shared.iter().map(|s| vec![s.clone()]).collect::<Vec<_>>(),
                0.3,
            );
            let b = chain(
                n,
                &shared
                    .iter()
                    .zip(&outs)
                    .map(|(s, o)| vec![s.clone(), o.clone()])
                    .collect::<Vec<_>>(),
                1.1,
            );
            for center in [0usize, n - 1] {
                let src = if fixed {
                    SrcOptions::fixed()
                } else {
                    SrcOptions::adaptive(1e-12, 8)
                }
                .with_seed(7);
                let options = ContractionOptions::src()
                    .with_max_bond_dim(8)
                    .with_src_options(src);
                let mut result = contract(&a, &b, &center, options).unwrap();
                let dense_norm = result.to_dense().unwrap().norm().unwrap();
                let norm = result.norm().unwrap();
                assert!(
                    (norm - dense_norm).abs() <= 1e-10 * dense_norm.max(1.0),
                    "n={n} fixed={fixed} center={center}: norm {norm} vs dense {dense_norm}"
                );
            }
        }
    }
}
