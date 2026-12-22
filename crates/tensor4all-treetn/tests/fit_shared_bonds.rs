use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tensor4all_core::{DynIndex, IdxTensor, IndexLike, TensorContractionLike, TensorIndex};
use tensor4all_tensorbackend::explicit::Session;
use tensor4all_treetn::contraction::{contract, contract_on_session, ContractionOptions};
use tensor4all_treetn::{
    contract_fit_from_initial, contract_fit_from_initial_on_session, FitOptions, TreeTN,
};

fn make_chain_tn(sites: &[DynIndex], bond_dim: usize) -> TreeTN<IdxTensor, usize> {
    let n = sites.len();
    let bonds: Vec<DynIndex> = (0..n - 1).map(|_| DynIndex::new_dyn(bond_dim)).collect();
    let mut tensors = Vec::with_capacity(n);
    for k in 0..n {
        let mut inds = Vec::new();
        if k > 0 {
            inds.push(bonds[k - 1].clone());
        }
        inds.push(sites[k].clone());
        if k + 1 < n {
            inds.push(bonds[k].clone());
        }
        let total: usize = inds.iter().map(IndexLike::dim).product();
        let data: Vec<Complex64> = (0..total)
            .map(|i| {
                let x = ((i + 1 + 7 * k) as f64) * 0.13;
                Complex64::new(x.sin(), x.cos())
            })
            .collect();
        tensors.push(IdxTensor::from_dense(inds, data).unwrap());
    }
    TreeTN::from_tensors(tensors, (0..n).collect()).unwrap()
}

fn apply_copy_tensor(tensor: &IdxTensor, site: &DynIndex, copy_idx: &DynIndex) -> IdxTensor {
    let inds = tensor.external_indices();
    let site_pos = inds.iter().position(|i| i == site).unwrap();
    let dim = site.dim();
    let mut new_inds = inds.clone();
    new_inds.push(copy_idx.clone());

    let outer: usize = inds[..site_pos].iter().map(IndexLike::dim).product();
    let inner: usize = inds[site_pos + 1..].iter().map(IndexLike::dim).product();
    let src = tensor.to_vec::<Complex64>().unwrap();
    let mut dst = vec![Complex64::new(0.0, 0.0); src.len() * dim];
    for o in 0..outer {
        for s in 0..dim {
            for inn in 0..inner {
                let src_idx = (o * dim + s) * inner + inn;
                let dst_idx = ((o * dim + s) * inner + inn) * dim + s;
                dst[dst_idx] = src[src_idx];
            }
        }
    }
    IdxTensor::from_dense(new_inds, dst).unwrap()
}

fn dense_rel_err(a: &TreeTN<IdxTensor, usize>, b: &TreeTN<IdxTensor, usize>) -> f64 {
    let da = a.to_dense().unwrap();
    let db = b.to_dense().unwrap();
    let db = db.permuteinds(&da.external_indices()).unwrap();
    let va = da.to_vec::<Complex64>().unwrap();
    let vb = db.to_vec::<Complex64>().unwrap();
    let num: f64 = va
        .iter()
        .zip(vb.iter())
        .map(|(x, y)| (*x - *y).norm_sqr())
        .sum::<f64>()
        .sqrt();
    let den: f64 = va.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
    num / den
}

#[test]
fn fit_contraction_handles_shared_internal_bonds_between_operands() {
    let sites: Vec<DynIndex> = vec![
        DynIndex::new_dyn(3),
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(3),
    ];
    let mids: Vec<DynIndex> = sites.iter().map(DynIndex::sim).collect();
    let base = make_chain_tn(&sites, 3);

    // Build tn_a (copy tensor on each site) and tn_b (site -> mid) directly from `base`,
    // so `tn_a` and `tn_b` share the exact same internal bond index IDs.
    let mut a_tensors = Vec::with_capacity(sites.len());
    let mut b_tensors = Vec::with_capacity(sites.len());
    for (k, (site, mid)) in sites.iter().zip(mids.iter()).enumerate() {
        let t = base.tensor(base.node_index(&k).unwrap()).unwrap();
        a_tensors.push(apply_copy_tensor(t, site, mid));
        b_tensors.push(t.replaceind(site, mid).unwrap());
    }
    let tn_a = TreeTN::from_tensors(a_tensors, (0..sites.len()).collect()).unwrap();
    let tn_b = TreeTN::from_tensors(b_tensors, (0..sites.len()).collect()).unwrap();

    let center = 0usize;
    let mut zipup = contract(
        &tn_a,
        &tn_b,
        &center,
        ContractionOptions::zipup().with_max_bond_dim(16),
    )
    .unwrap();
    let zipup_norm = zipup.norm().unwrap();
    assert!(zipup_norm > 0.1, "expected nontrivial reference norm");

    let mut fit_global = contract(
        &tn_a,
        &tn_b,
        &center,
        ContractionOptions::fit()
            .with_nfullsweeps(2)
            .with_max_bond_dim(16),
    )
    .unwrap();
    let rel_global = dense_rel_err(&zipup, &fit_global);
    assert!(
        rel_global < 1e-12,
        "global Fit diverged from Zipup when operands share internal bond IDs: rel={rel_global:.3e}, fit_norm={:.3e}, zipup_norm={zipup_norm:.3e}",
        fit_global.norm().unwrap()
    );

    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let mut fit_session = contract_on_session(
        &tn_a,
        &tn_b,
        &center,
        ContractionOptions::fit()
            .with_nfullsweeps(2)
            .with_max_bond_dim(16),
        &mut session,
    )
    .unwrap();
    let rel_session = dense_rel_err(&zipup, &fit_session);
    assert!(
        rel_session < 1e-12,
        "session Fit diverged from Zipup when operands share internal bond IDs: rel={rel_session:.3e}, fit_norm={:.3e}, zipup_norm={zipup_norm:.3e}",
        fit_session.norm().unwrap()
    );

    // Also test contract_fit_from_initial when `initial` shares internal bond IDs with `tn_a`/`tn_b`.
    let fit_from_init = contract_fit_from_initial(
        &tn_a,
        &tn_b,
        &center,
        FitOptions::new(2).with_max_bond_dim(16),
        base.clone(),
    )
    .unwrap();
    let rel_from_init = dense_rel_err(&zipup, &fit_from_init);
    assert!(
        rel_from_init < 1e-12,
        "contract_fit_from_initial diverged from Zipup when initial shares internal bond IDs: rel={rel_from_init:.3e}"
    );

    // The same start on a caller-owned session.
    let fit_from_init_session = contract_fit_from_initial_on_session(
        &tn_a,
        &tn_b,
        &center,
        FitOptions::new(2).with_max_bond_dim(16),
        base.clone(),
        &mut session,
    )
    .unwrap();
    let rel_from_init_session = dense_rel_err(&zipup, &fit_from_init_session);
    assert!(
        rel_from_init_session < 1e-12,
        "contract_fit_from_initial_on_session diverged from Zipup when initial shares internal bond IDs: rel={rel_from_init_session:.3e}"
    );
}
