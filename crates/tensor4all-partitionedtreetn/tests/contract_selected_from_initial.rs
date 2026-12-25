//! Warm-started Fit for `PartitionedTreeTN::contract_selected_from_initial`
//! and its `_on_session` and `_on_lanes` counterparts: each wanted output with
//! one contributing pair starts its Fit from the matching patch of `initial`
//! instead of the zip-up start.

use hataori_tenferro::TenferroLanes;
use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tensor4all_core::{DynIndex, IdxTensor, IndexLike, SvdTruncationPolicy};
use tensor4all_partitionedtreetn::{
    PartitionedTreeTN, PartitionedTreeTNError, Projector, SubDomainTreeTN,
};
use tensor4all_tensorbackend::explicit::Session;
use tensor4all_treetn::contraction::ContractionOptions;
use tensor4all_treetn::{
    low_rank_initializer_tree_tn, ResidualCheck, TreeTN, TreeTNOperationError,
};

const NODES: usize = 3;
const CENTER: usize = 1;

/// A chain whose node `k` carries `sites[k]` and fresh bonds of `bond_dim`.
fn chain(
    sites: &[Vec<DynIndex>],
    bond_dim: usize,
    offset: usize,
    complex: bool,
) -> TreeTN<IdxTensor, usize> {
    let n = sites.len();
    let bonds: Vec<DynIndex> = (0..n - 1).map(|_| DynIndex::new_dyn(bond_dim)).collect();
    let mut tensors = Vec::with_capacity(n);
    for (k, node_sites) in sites.iter().enumerate() {
        let mut indices = Vec::new();
        if k > 0 {
            indices.push(bonds[k - 1].clone());
        }
        indices.extend(node_sites.iter().cloned());
        if k + 1 < n {
            indices.push(bonds[k].clone());
        }
        let len: usize = indices.iter().map(IndexLike::dim).product();
        let value = |i: usize| (((i + 5 * k + offset) as f64) * 0.29).sin();
        let tensor = if complex {
            let data: Vec<Complex64> = (0..len)
                .map(|i| Complex64::new(value(i), value(i + 1)))
                .collect();
            IdxTensor::from_dense(indices, data)
        } else {
            IdxTensor::from_dense(indices, (0..len).map(value).collect::<Vec<f64>>())
        };
        tensors.push(tensor.unwrap());
    }
    TreeTN::from_tensors(tensors, (0..n).collect()).unwrap()
}

/// `A` (sites `x`, `k`) times `B` (sites `k`, `y`), contracted over `k`.
struct Product {
    a: TreeTN<IdxTensor, usize>,
    b: TreeTN<IdxTensor, usize>,
    x: Vec<DynIndex>,
    k: Vec<DynIndex>,
}

fn product() -> Product {
    let x: Vec<DynIndex> = (0..NODES).map(|_| DynIndex::new_dyn(2)).collect();
    let k: Vec<DynIndex> = (0..NODES).map(|_| DynIndex::new_dyn(2)).collect();
    let y: Vec<DynIndex> = (0..NODES).map(|_| DynIndex::new_dyn(2)).collect();
    let a_sites: Vec<Vec<DynIndex>> = (0..NODES)
        .map(|n| vec![x[n].clone(), k[n].clone()])
        .collect();
    let b_sites: Vec<Vec<DynIndex>> = (0..NODES)
        .map(|n| vec![k[n].clone(), y[n].clone()])
        .collect();
    Product {
        a: chain(&a_sites, 2, 0, false),
        b: chain(&b_sites, 2, 13, false),
        x,
        k,
    }
}

fn split_on(tree: &TreeTN<IdxTensor, usize>, index: &DynIndex) -> PartitionedTreeTN<usize> {
    PartitionedTreeTN::from_subdomains(
        (0..index.dim())
            .map(|value| {
                SubDomainTreeTN::new(
                    tree.clone(),
                    Projector::from_pairs([(index.clone(), value)]).unwrap(),
                )
                .unwrap()
            })
            .collect(),
    )
    .unwrap()
}

fn whole(tree: &TreeTN<IdxTensor, usize>) -> PartitionedTreeTN<usize> {
    PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(tree.clone()).unwrap()).unwrap()
}

fn on(index: &DynIndex, value: usize) -> Projector {
    Projector::from_pairs([(index.clone(), value)]).unwrap()
}

/// Rank-1 seeds of the product's output for each projector in `keys`.
fn rank_one_seeds(product: &Product, keys: &[Projector]) -> PartitionedTreeTN<usize> {
    PartitionedTreeTN::from_subdomains(
        keys.iter()
            .enumerate()
            .map(|(seed, key)| {
                let start =
                    low_rank_initializer_tree_tn(&product.a, &product.b, 1, seed as u64).unwrap();
                SubDomainTreeTN::new(start, key.clone()).unwrap()
            })
            .collect(),
    )
    .unwrap()
}

fn patch_distance(left: &SubDomainTreeTN<usize>, right: &SubDomainTreeTN<usize>) -> f64 {
    left.data()
        .to_dense()
        .unwrap()
        .distance(&right.data().to_dense().unwrap())
        .unwrap()
}

fn assert_same_patch_bits(left: &SubDomainTreeTN<usize>, right: &SubDomainTreeTN<usize>) {
    assert_eq!(left.data().link_dims(), right.data().link_dims());
    for node in 0..NODES {
        let tensor = |patch: &SubDomainTreeTN<usize>| {
            let data = patch.data();
            data.tensor(data.node_index(&node).unwrap())
                .unwrap()
                .to_vec::<f64>()
                .unwrap()
        };
        let (l, r) = (tensor(left), tensor(right));
        assert_eq!(l.len(), r.len());
        for (lv, rv) in l.iter().zip(&r) {
            assert_eq!(lv.to_bits(), rv.to_bits(), "node {node} differs");
        }
    }
}

fn with_session<R>(run: impl FnOnce(&mut Session<'_>) -> R) -> R {
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    run(&mut session)
}

fn lanes(count: usize) -> TenferroLanes {
    TenferroLanes::new((0..count).map(|_| CpuEngine::serial()).collect()).unwrap()
}

/// With no bond cap and no SVD policy a Fit keeps the ranks of its start, so a
/// rank-1 seed shows that the seed, not the zip-up start, was swept.
#[test]
fn rank_one_seed_replaces_the_zip_up_start() {
    let product = product();
    let left = split_on(&product.a, &product.x[0]);
    let right = whole(&product.b);
    let wanted = [on(&product.x[0], 0), on(&product.x[0], 1)];
    let options = ContractionOptions::fit().with_nfullsweeps(1);
    let initial = rank_one_seeds(&product, &wanted);

    let cold = left
        .contract_selected(&right, &CENTER, options.clone(), &wanted)
        .unwrap();
    let warm = left
        .contract_selected_from_initial(&right, &CENTER, options.clone(), &wanted, &initial)
        .unwrap();
    let warm_session = with_session(|session| {
        left.contract_selected_from_initial_on_session(
            &right, &CENTER, options, &wanted, &initial, session,
        )
        .unwrap()
    });

    for key in &wanted {
        let cold_dims = cold.get(key).unwrap().data().link_dims();
        assert!(
            cold_dims.iter().any(|&dim| dim > 1),
            "the zip-up start should have bonds above 1: {cold_dims:?}"
        );
        assert_eq!(warm.get(key).unwrap().data().link_dims(), vec![1, 1]);
        assert_eq!(
            warm_session.get(key).unwrap().data().link_dims(),
            vec![1, 1]
        );
    }
}

/// Starting from the converged result of an earlier call gives that result back.
#[test]
fn warm_start_from_the_cold_result_reproduces_it() {
    let product = product();
    let left = split_on(&product.a, &product.x[0]);
    let right = whole(&product.b);
    let wanted = [on(&product.x[0], 0), on(&product.x[0], 1)];
    let options = ContractionOptions::fit()
        .with_nfullsweeps(2)
        .with_svd_policy(SvdTruncationPolicy::new(1e-12));

    let cold = left
        .contract_selected(&right, &CENTER, options.clone(), &wanted)
        .unwrap();
    let warm = left
        .contract_selected_from_initial(&right, &CENTER, options.clone(), &wanted, &cold)
        .unwrap();
    let warm_session = with_session(|session| {
        left.contract_selected_from_initial_on_session(
            &right,
            &CENTER,
            options.clone(),
            &wanted,
            &cold,
            session,
        )
        .unwrap()
    });
    let warm_lanes = left
        .contract_selected_from_initial_on_lanes(
            &right,
            &CENTER,
            options,
            &wanted,
            &cold,
            None,
            &mut lanes(2),
        )
        .unwrap();

    assert_eq!(warm.len(), wanted.len());
    for key in &wanted {
        let reference = cold.get(key).unwrap();
        for (route, result) in [("global", &warm), ("session", &warm_session)] {
            let distance = patch_distance(result.get(key).unwrap(), reference);
            assert!(
                distance < 1e-10,
                "{route} warm start at {key:?}: {distance:.3e}"
            );
        }
        // The lane executor runs the session route item by item.
        assert_same_patch_bits(warm_lanes.get(key).unwrap(), warm_session.get(key).unwrap());
    }
}

/// An output without a seed, and an output summed from several pairs, keep the
/// zip-up start: their patches equal those of `contract_selected` bit for bit.
#[test]
fn outputs_without_a_usable_seed_start_cold() {
    let product = product();
    let options = ContractionOptions::fit().with_nfullsweeps(1);

    // Only the output x0 = 0 has a seed.
    let left = split_on(&product.a, &product.x[0]);
    let right = whole(&product.b);
    let wanted = [on(&product.x[0], 0), on(&product.x[0], 1)];
    let initial = rank_one_seeds(&product, &wanted[..1]);
    let cold = left
        .contract_selected(&right, &CENTER, options.clone(), &wanted)
        .unwrap();
    let warm = left
        .contract_selected_from_initial(&right, &CENTER, options.clone(), &wanted, &initial)
        .unwrap();
    assert_eq!(warm.get(&wanted[0]).unwrap().data().link_dims(), vec![1, 1]);
    assert_same_patch_bits(warm.get(&wanted[1]).unwrap(), cold.get(&wanted[1]).unwrap());

    // Splitting the contracted index k0 gives one output summed from two pairs.
    let left = split_on(&product.a, &product.k[0]);
    let wanted = [Projector::new()];
    let initial = rank_one_seeds(&product, &wanted);
    let cold = left
        .contract_selected(&right, &CENTER, options.clone(), &wanted)
        .unwrap();
    let warm = left
        .contract_selected_from_initial(&right, &CENTER, options.clone(), &wanted, &initial)
        .unwrap();
    let warm_session = with_session(|session| {
        left.contract_selected_from_initial_on_session(
            &right, &CENTER, options, &wanted, &initial, session,
        )
        .unwrap()
    });
    assert_same_patch_bits(warm.get(&wanted[0]).unwrap(), cold.get(&wanted[0]).unwrap());
    assert_eq!(
        warm_session.get(&wanted[0]).unwrap().data().link_dims(),
        cold.get(&wanted[0]).unwrap().data().link_dims()
    );
}

/// A patch is checked only where a Fit starts from it: under an exactly
/// contracted output, and under an output summed from several pairs, a patch
/// that no Fit could start from is ignored, and the output equals that of
/// `contract_selected` bit for bit.
#[test]
fn patches_that_no_fit_starts_from_are_not_checked() {
    let product = product();
    let options = ContractionOptions::fit().with_nfullsweeps(1);
    let right = whole(&product.b);
    let a_sites: Vec<Vec<DynIndex>> = (0..NODES)
        .map(|n| vec![product.x[n].clone(), product.k[n].clone()])
        .collect();
    let unit_bond_a = chain(&a_sites, 1, 0, false);
    // A patch on two nodes, which the Fit of a three-node product refuses.
    let two_node_patch = |key: &Projector| {
        let sites: Vec<Vec<DynIndex>> = (0..2).map(|n| vec![product.x[n].clone()]).collect();
        PartitionedTreeTN::from_subdomain(
            SubDomainTreeTN::new(chain(&sites, 1, 0, false), key.clone()).unwrap(),
        )
        .unwrap()
    };
    let cases = [
        // Unit bonds in A make each pair an exact contraction.
        (split_on(&unit_bond_a, &product.x[0]), on(&product.x[0], 0)),
        // Splitting the contracted index k0 sums two pairs into one output.
        (split_on(&product.a, &product.k[0]), Projector::new()),
    ];

    for (left, key) in cases {
        let wanted = [key.clone()];
        let initial = two_node_patch(&key);
        let cold = left
            .contract_selected(&right, &CENTER, options.clone(), &wanted)
            .unwrap();
        let warm = left
            .contract_selected_from_initial(&right, &CENTER, options.clone(), &wanted, &initial)
            .unwrap();
        assert_same_patch_bits(warm.get(&key).unwrap(), cold.get(&key).unwrap());
        let (cold_session, warm_session) = with_session(|session| {
            let cold = left
                .contract_selected_on_session(&right, &CENTER, options.clone(), &wanted, session)
                .unwrap();
            let warm = left
                .contract_selected_from_initial_on_session(
                    &right,
                    &CENTER,
                    options.clone(),
                    &wanted,
                    &initial,
                    session,
                )
                .unwrap();
            (cold, warm)
        });
        assert_same_patch_bits(
            warm_session.get(&key).unwrap(),
            cold_session.get(&key).unwrap(),
        );
    }
}

#[test]
fn warm_start_requires_the_fit_method() {
    let product = product();
    let left = split_on(&product.a, &product.x[0]);
    let right = whole(&product.b);
    let wanted = [on(&product.x[0], 0)];
    let initial = rank_one_seeds(&product, &wanted);
    let options = ContractionOptions::zipup();

    let global =
        left.contract_selected_from_initial(&right, &CENTER, options.clone(), &wanted, &initial);
    assert!(
        matches!(global, Err(PartitionedTreeTNError::InvalidOptions { .. })),
        "unexpected result: {global:?}"
    );
    let on_session = with_session(|session| {
        left.contract_selected_from_initial_on_session(
            &right, &CENTER, options, &wanted, &initial, session,
        )
    });
    assert!(
        matches!(
            on_session,
            Err(PartitionedTreeTNError::InvalidOptions { .. })
        ),
        "unexpected result: {on_session:?}"
    );
}

#[test]
fn incompatible_seeds_are_refused() {
    let product = product();
    let left = split_on(&product.a, &product.x[0]);
    let right = whole(&product.b);
    let key = on(&product.x[0], 0);
    let wanted = [key.clone()];
    let options = ContractionOptions::fit().with_nfullsweeps(1);
    let start = low_rank_initializer_tree_tn(&product.a, &product.b, 1, 0).unwrap();
    let seeded = |tree: TreeTN<IdxTensor, usize>| {
        PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(tree, key.clone()).unwrap()).unwrap()
    };
    let run = |initial: &PartitionedTreeTN<usize>| {
        let global =
            left.contract_selected_from_initial(&right, &CENTER, options.clone(), &wanted, initial);
        let on_session = with_session(|session| {
            left.contract_selected_from_initial_on_session(
                &right,
                &CENTER,
                options.clone(),
                &wanted,
                initial,
                session,
            )
        });
        (global, on_session)
    };

    // A complex seed for a real product.
    let output_sites: Vec<Vec<DynIndex>> = (0..NODES)
        .map(|n| {
            start
                .site_index_network()
                .site_space(&n)
                .unwrap()
                .iter()
                .cloned()
                .collect()
        })
        .collect();
    let (global, on_session) = run(&seeded(chain(&output_sites, 1, 0, true)));
    for result in [global, on_session] {
        assert!(
            matches!(result, Err(PartitionedTreeTNError::DTypeMismatch { .. })),
            "unexpected result: {result:?}"
        );
    }

    // A seed on two nodes for a three-node product.
    let (global, on_session) = run(&seeded(chain(&output_sites[..2], 1, 0, false)));
    for result in [global, on_session] {
        assert!(
            matches!(result, Err(PartitionedTreeTNError::TopologyMismatch)),
            "unexpected result: {result:?}"
        );
    }

    // A seed whose site index on node 2 differs from the output by its prime
    // level only, so it shares the output index's id.
    let mut primed_sites = output_sites.clone();
    primed_sites[2][0] = primed_sites[2][0].prime();
    let (global, on_session) = run(&seeded(chain(&primed_sites, 1, 0, false)));
    for result in [global, on_session] {
        let Err(error) = result else {
            panic!("a seed with other site indices was accepted");
        };
        let mut message = error.to_string();
        let mut source = std::error::Error::source(&error);
        while let Some(cause) = source {
            message.push_str(&format!(": {cause}"));
            source = cause.source();
        }
        assert!(
            message.contains("site indices"),
            "unexpected error: {message}"
        );
    }
}

/// A pair whose Fit fails the residual check names its output patch in the
/// error, on every route.
#[test]
fn a_failed_residual_check_names_the_output_patch() {
    let product = product();
    let left = split_on(&product.a, &product.x[0]);
    let right = whole(&product.b);
    let wanted = [on(&product.x[0], 0), on(&product.x[0], 1)];
    let initial = rank_one_seeds(&product, &wanted);
    // Without truncation options a sweep keeps the rank-1 seeds at rank 1, far
    // from the product.
    let options = ContractionOptions::fit()
        .with_nfullsweeps(1)
        .with_residual_check(ResidualCheck::random_probe(2, 4, 17, 1.0e-8));

    let global =
        left.contract_selected_from_initial(&right, &CENTER, options.clone(), &wanted, &initial);
    let on_session = with_session(|session| {
        left.contract_selected_from_initial_on_session(
            &right,
            &CENTER,
            options.clone(),
            &wanted,
            &initial,
            session,
        )
    });
    let on_lanes = left.contract_selected_from_initial_on_lanes(
        &right,
        &CENTER,
        options,
        &wanted,
        &initial,
        None,
        &mut lanes(2),
    );
    for (route, result) in [
        ("global", global),
        ("session", on_session),
        ("lanes", on_lanes),
    ] {
        match result.err() {
            Some(PartitionedTreeTNError::FitResidualCheckFailed {
                output,
                source: TreeTNOperationError::FitResidualCheckFailed { report, .. },
            }) => {
                assert!(wanted.contains(&*output), "{route}: {output:?}");
                assert!(!report.passed, "{route}: {report:?}");
            }
            other => panic!("{route}: expected a failed check naming its patch, got {other:?}"),
        }
    }
}

/// A check that passes leaves every patch as it is without the check.
#[test]
fn a_passing_residual_check_leaves_the_patches_unchanged() {
    let product = product();
    let left = split_on(&product.a, &product.x[0]);
    let right = whole(&product.b);
    let wanted = [on(&product.x[0], 0), on(&product.x[0], 1)];
    let options = ContractionOptions::fit().with_nfullsweeps(2);

    let off = left
        .contract_selected(&right, &CENTER, options.clone(), &wanted)
        .unwrap();
    let checked = left
        .contract_selected(
            &right,
            &CENTER,
            options.with_residual_check(ResidualCheck::random_probe(2, 4, 17, 1.0e-6)),
            &wanted,
        )
        .unwrap();
    for key in &wanted {
        assert_same_patch_bits(checked.get(key).unwrap(), off.get(key).unwrap());
    }
}
