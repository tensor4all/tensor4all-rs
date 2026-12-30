//! Adaptive SRC must not take a dropped probe column for an exhausted range
//! (tensor4all-rs#1968).
//!
//! The entries are uniform in [-0.5, 1], as for Fig. 4 of arXiv:2504.06475. Their
//! mean makes one direction dominate a long network, so the norms of the probe
//! columns differ by orders of magnitude and show the rest only weakly.

use num_complex::Complex64;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use tensor4all_core::{
    AnyScalar, DynIndex, IdxTensor, IndexLike, TensorContractionLike, TensorElement,
};
use tensor4all_tensorbackend::{explicit::Session, CpuEngine};
use tensor4all_treetn::{
    contraction::{contract, contract_on_session, ContractionOptions, SrcOptions},
    TreeTN,
};

type Network = TreeTN<IdxTensor, usize>;

/// A network with one leg per entry of `sites[node]`, rooted at node 0.
fn network<T: TensorElement>(
    sites: Vec<Vec<DynIndex>>,
    parents: &[usize],
    bond: usize,
    rng: &mut ChaCha8Rng,
    value: fn(f64, f64) -> T,
) -> Network {
    let bonds: Vec<_> = sites.iter().map(|_| DynIndex::new_dyn(bond)).collect();
    let tensors = sites
        .into_iter()
        .enumerate()
        .map(|(node, mut legs)| {
            let children = (1..parents.len()).filter(|&child| parents[child] == node);
            let children: Vec<_> = children.map(|child| bonds[child].clone()).collect();
            // The mean entry is 1/4; this keeps the whole product near one.
            let scale = 4.0 / (bond.pow(children.len() as u32) * legs.len()) as f64;
            if node > 0 {
                legs.push(bonds[node].clone());
            }
            legs.extend(children);
            let len = legs.iter().map(IndexLike::dim).product::<usize>();
            let data = (0..len)
                .map(|_| {
                    let [re, im] = [(); 2].map(|()| scale * rng.random_range(-0.5..1.0));
                    value(re, im)
                })
                .collect::<Vec<T>>();
            IdxTensor::from_dense(legs, data).unwrap()
        })
        .collect();
    TreeTN::from_tensors(tensors, (0..parents.len()).collect()).unwrap()
}

/// Largest entry of `Q^H Q - 1` over the nodes other than the center 0.
fn orthogonality_error(network: &Network, parents: &[usize]) -> f64 {
    let mut worst = 0.0_f64;
    for (node, parent) in parents.iter().enumerate().skip(1) {
        let q = network.tensor(network.node_index(&node).unwrap()).unwrap();
        let edge = network.edge_between(parent, &node).unwrap();
        let bond = network.bond_index(edge).unwrap();
        let bra = q.conj().replaceind(bond, &bond.prime()).unwrap();
        let gram = IdxTensor::contract(&[&bra, q]).unwrap();
        let one = IdxTensor::diagonal(bond, &bond.prime()).unwrap();
        let difference = gram.axpby(AnyScalar::new_real(1.0), &one, AnyScalar::new_real(-1.0));
        worst = worst.max(difference.unwrap().maxabs().unwrap());
    }
    worst
}

/// With each of these seeds, SRC failed one of the checks before #1968 was fixed.
fn check<T: TensorElement>(
    parents: &[usize],
    bond: usize,
    seeds: &[u64],
    rtols: &[f64],
    session_route: bool,
    value: fn(f64, f64) -> T,
) {
    for seed in seeds {
        let mut rng = ChaCha8Rng::seed_from_u64(*seed);
        let [input, output] =
            [(); 2].map(|()| -> Vec<_> { parents.iter().map(|_| DynIndex::new_dyn(2)).collect() });
        let sites = input.iter().map(|i| vec![i.clone()]).collect();
        let state = network(sites, parents, bond, &mut rng, value);
        let sites = input.iter().zip(&output);
        let sites = sites.map(|(i, o)| vec![i.clone(), o.clone()]).collect();
        let operator = network(sites, parents, bond, &mut rng, value);

        // The product has bonds of dimension `bond^2`, so this rank is exact.
        let exact = ContractionOptions::src().with_max_bond_dim(bond * bond);
        let exact = contract(&state, &operator, &0, exact).unwrap();
        let norm = exact.clone().norm().unwrap();
        for rtol in rtols {
            let options = ContractionOptions::src()
                .with_max_bond_dim(bond * bond)
                .with_src_options(SrcOptions::adaptive(*rtol, bond * bond).with_seed(*seed));
            let mut engine = CpuEngine::serial();
            let mut session = Session::new(&mut engine);
            let mut results = vec![(
                "global context",
                contract(&state, &operator, &0, options.clone()).unwrap(),
            )];
            if session_route {
                results.push((
                    "session",
                    contract_on_session(&state, &operator, &0, options, &mut session).unwrap(),
                ));
            }
            for (route, result) in results {
                let case = format!("seed {seed}, rtol {rtol:e}, {route}");
                let error = result.axpby(1.0, &exact, -1.0).unwrap().norm().unwrap() / norm;
                assert!(error < 100.0 * rtol, "{case}: relative error {error:e}");
                let orthogonality = orthogonality_error(&result, parents);
                assert!(orthogonality < 1e-13, "{case}: {orthogonality:e}");
                let growth = result.clone().norm().unwrap() / norm - 1.0;
                assert!(growth < 1e-12, "{case}: norm grows by {growth:e}");
            }
        }
    }
}

#[test]
fn adaptive_src_reaches_its_tolerance_on_a_long_chain() {
    // The 100-node bond-5 chain is the shortest fixture that shows the
    // dropped-column failure with these seeds; 80 and 90 nodes and bond 4
    // pass the pre-#1968 behavior. Seed 9 is the seed that fails the
    // column-relative threshold; the other seeds and defects are covered by
    // the SRC unit tests added with #1968.
    let parents: Vec<usize> = (0..100_usize).map(|node| node.saturating_sub(1)).collect();
    check(&parents, 5, &[9], &[1e-10], false, |re, _| re);
    check(&parents, 5, &[9], &[1e-10], false, Complex64::new);
}

#[test]
fn adaptive_src_reaches_its_tolerance_on_long_arms() {
    // Three arms of 30 nodes that meet in node 0. The looser tolerance and the
    // explicit session route stay here; the long chain above only needs the
    // strict tolerance, where the dropped-column threshold shows up.
    let parents: Vec<usize> = (0..91_usize).map(|node| node.saturating_sub(3)).collect();
    check(&parents, 4, &[3, 8, 11], &[1e-6, 1e-10], true, |re, _| re);
}
