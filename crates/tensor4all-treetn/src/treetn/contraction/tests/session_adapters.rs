//! `SessionViewLeaves` and `SharedSessionLeaves` differ only in how they hold the caller's
//! session: every shared operation must give the same result on both, without the global engine.

use std::cell::RefCell;

use super::{
    src_session::{max_difference, with_global_backend_held},
    *,
};
use tensor4all_core::{structured_identity_tensor, AnyScalar};
use tensor4all_tensorbackend::{explicit::Session, CpuEngine};

/// Run `run` on each adapter over one session while another thread holds the global backend.
pub(super) fn on_both_adapters<R>(
    run: impl Fn(&dyn LeafOps<IdxTensor>, &dyn ZipupCenterOps<IdxTensor, usize>) -> R,
) -> [R; 2] {
    with_global_backend_held(|| {
        let mut engine = CpuEngine::serial();
        let mut session = Session::new(&mut engine);
        let view = {
            let leaves = SessionViewLeaves::new(&mut session);
            run(&leaves, &leaves)
        };
        let cell = RefCell::new(&mut session);
        let leaves = SharedSessionLeaves::new(&cell);
        [view, run(&leaves, &leaves)]
    })
}

fn host_tensor(complex: bool, indices: Vec<DynIndex>, values: Vec<f64>) -> IdxTensor {
    if complex {
        let values: Vec<_> = values
            .into_iter()
            .map(|value| Complex64::new(value, value.cos()))
            .collect();
        IdxTensor::from_dense_compact(indices, values).unwrap()
    } else {
        IdxTensor::from_dense_compact(indices, values).unwrap()
    }
}

fn host_values(tensor: &IdxTensor) -> Vec<Complex64> {
    if tensor.is_complex() {
        tensor.to_vec::<Complex64>().unwrap()
    } else {
        let values = tensor.to_vec::<f64>().unwrap();
        values.into_iter().map(Complex64::from).collect()
    }
}

/// `a[i, j]`, `b[j, k]` and `c[k]` with pairwise different dimensions.
fn operands(complex: bool) -> [IdxTensor; 3] {
    let [i, j, k] = [2, 3, 4].map(DynIndex::new_dyn);
    let fill = |indices: Vec<DynIndex>, start: f64| {
        let len = indices.iter().map(IndexLike::dim).product::<usize>();
        let values = (0..len).map(|n| (start + n as f64).sin()).collect();
        host_tensor(complex, indices, values)
    };
    [
        fill(vec![i, j.clone()], 1.0),
        fill(vec![j, k.clone()], 7.0),
        fill(vec![k], 23.0),
    ]
}

#[track_caller]
fn assert_close(actual: &IdxTensor, expected: &IdxTensor) {
    let error = max_difference(actual, expected);
    assert!(error < 1e-12, "max difference {error:e}");
}

#[test]
fn both_adapters_run_every_tensor_leaf_on_the_session() {
    for complex in [false, true] {
        let [a, b, c] = operands(complex);
        let i = a.indices()[0].clone();
        let new = DynIndex::new_dyn(1);
        let delta = structured_identity_tensor(
            std::slice::from_ref(&i),
            std::slice::from_ref(&i.prime()),
            complex,
        )
        .unwrap();
        // Global references, computed before the global backend is held.
        let ab = a.contract_pair(&b).unwrap();
        let abc = ab.contract_pair(&c).unwrap();
        let ac = a.outer_product(&c).unwrap();
        let norm = a.norm().unwrap();
        let combination = a
            .axpby(
                AnyScalar::new_real(2.0),
                &a.conj(),
                AnyScalar::new_real(-3.0),
            )
            .unwrap();

        for observed in on_both_adapters(|leaves, center_ops| {
            let stacked = leaves.stack_new_index(&a, new.clone(), 0).unwrap();
            assert_eq!(stacked.indices()[0], new);
            let conj = leaves.conj(&a).unwrap();
            let square = leaves.contract_pair(&conj, &a).unwrap();
            let doubled = leaves.scale(&a, AnyScalar::new_real(2.0)).unwrap();
            [
                (leaves.contract_pair(&a, &b).unwrap(), &ab),
                (center_ops.contract_root_pair(&a, &b).unwrap(), &ab),
                (leaves.contract_refs(&[&a, &b, &c]).unwrap(), &abc),
                (
                    leaves
                        .contract_list(&[a.clone(), b.clone(), c.clone()])
                        .unwrap(),
                    &abc,
                ),
                (leaves.outer_product(&a, &c).unwrap(), &ac),
                (leaves.select_position(&stacked, &new, 0).unwrap(), &a),
                (
                    leaves
                        .axpby(
                            &doubled,
                            AnyScalar::new_real(1.0),
                            &conj,
                            AnyScalar::new_real(-3.0),
                        )
                        .unwrap(),
                    &combination,
                ),
            ]
            .into_iter()
            .for_each(|(actual, expected)| assert_close(&actual, expected));

            assert!((leaves.tensor_norm(&a).unwrap() - norm).abs() < 1e-12);
            let square = leaves.read_scalar(&square).unwrap();
            assert!((square.real() - norm * norm).abs() < 1e-12);
            let error = leaves.read_scalar(&a).unwrap_err();
            assert_eq!(error.to_string(), "expected a rank-zero tensor, got rank 2");

            assert!(leaves.structured_delta_classes(&a).is_none());
            leaves.structured_delta_classes(&delta)
        }) {
            assert_eq!(observed.unwrap(), vec![vec![i.clone(), i.prime()]]);
        }

        let ones = on_both_adapters(|leaves, _| {
            let values = if complex {
                DenseValues::Complex(vec![Complex64::new(1.0, 0.0); 2])
            } else {
                DenseValues::Real(vec![1.0; 2])
            };
            let dense = leaves.dense_from_values(vec![i.clone()], values).unwrap();
            (leaves.ones(std::slice::from_ref(&i)).unwrap(), dense)
        });
        for (ones, dense) in ones {
            assert_eq!(ones.to_vec::<f64>().unwrap(), vec![1.0; 2]);
            assert_eq!(dense.is_complex(), complex);
            assert_close(&dense, &ones);
        }
    }
}

#[test]
fn both_adapters_factorize_alike_and_replay_a_seeded_stream() {
    const SEED: u64 = 1991;
    for complex in [false, true] {
        let [a, b, _] = operands(complex);
        let left = [a.indices()[0].clone()];
        let foreign = [DynIndex::new_dyn(5)];
        let [view, shared] = on_both_adapters(|leaves, _| {
            let block = leaves.contract_pair(&a, &b).unwrap();
            assert_eq!(block.is_complex(), complex);
            let mut rng = ChaCha8Rng::seed_from_u64(SEED);
            let factors = [
                leaves.factorize(&block, &left, &FactorizeOptions::qr()),
                leaves.factorize_auto(&block, &left, &FactorizeOptions::svd()),
                leaves.factorize_with_rng(&block, &left, &FactorizeOptions::rsvd(2), &mut rng),
            ]
            .map(Result::unwrap);
            for factor in &factors {
                assert_eq!(factor.rank, 2);
                let product = leaves.contract_pair(&factor.left, &factor.right).unwrap();
                assert_close(&product, &block);
            }
            let error = leaves
                .factorize(&block, &foreign, &FactorizeOptions::qr())
                .unwrap_err();
            (factors, rng.get_word_pos(), error.to_string())
        });
        assert!(view.1 > 0, "RSVD must draw from the caller's stream");
        assert_eq!(view.1, shared.1);
        assert!(
            view.2.starts_with("session factorization failed: "),
            "{}",
            view.2
        );
        // Bond identities are fresh in every factorization, so compare the factors' values.
        for (view, shared) in view.0.iter().zip(&shared.0) {
            assert_eq!(view.singular_values, shared.singular_values);
            for (view, shared) in [(&view.left, &shared.left), (&view.right, &shared.right)] {
                assert_eq!(host_values(view), host_values(shared));
            }
        }
    }
}

#[test]
fn both_adapters_zip_up_canonicalize_and_truncate_the_same_network() {
    const CENTER: usize = 2;
    for complex in [false, true] {
        let (a, b) = make_random_chain_pair_with(3, 2, 1991, &|indices, values| {
            host_tensor(complex, indices, values)
        });
        let exact = a.contract_naive(&b).unwrap();
        let scale = exact.maxabs().unwrap();
        let state = a.to_dense().unwrap();
        let first = a.tensor(a.node_index(&0).unwrap()).unwrap().clone();
        let identity_nodes = IdentityNodes::from([(0, Vec::new())]);

        for (product, plain, skipped, truncated) in on_both_adapters(|leaves, center_ops| {
            let product = a
                .contract_zipup_impl_with_center_ops(
                    &b,
                    &CENTER,
                    CanonicalForm::Unitary,
                    Some(SvdTruncationPolicy::new(0.0)),
                    None,
                    ContractionTopology::PruneScalarSubtrees,
                    &IdentityNodes::new(),
                    leaves,
                    center_ops,
                )
                .unwrap();
            let canonicalize = |identity_nodes: &IdentityNodes<DynIndex, usize>| {
                let mut tree = a.clone();
                center_ops
                    .canonicalize_unitary_with_identity_nodes(
                        &mut tree,
                        CENTER,
                        identity_nodes,
                        "adapter test",
                    )
                    .unwrap();
                tree
            };
            let plain = canonicalize(&IdentityNodes::new());
            let skipped = canonicalize(&identity_nodes);
            let mut truncated = a.clone();
            center_ops
                .truncate_unitary(&mut truncated, CENTER, None, Some(1), "adapter test", None)
                .unwrap();
            (product, plain, skipped, truncated)
        }) {
            let error = max_difference(&product.to_dense().unwrap(), &exact) / scale;
            assert!(error < 1e-12, "zip-up relative error {error:e}");

            for tree in [&plain, &skipped] {
                assert_close(&tree.to_dense().unwrap(), &state);
            }
            assert_eq!(plain.canonical_region().len(), 1);
            assert!(plain.canonical_region().contains(&CENTER));
            // An identity node is passed through; every other node becomes an isometry.
            let node = |tree: &TreeTN<IdxTensor, usize>| {
                tree.tensor(tree.node_index(&0).unwrap()).unwrap().clone()
            };
            assert_eq!(max_difference(&node(&skipped), &first), 0.0);
            assert!((node(&plain).norm().unwrap().powi(2) - 2.0).abs() < 1e-12);

            assert_eq!(truncated.link_dims(), vec![1, 1]);
        }
    }
}
