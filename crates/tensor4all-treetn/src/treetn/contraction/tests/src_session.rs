use std::{sync::mpsc, thread, time::Duration};

use tensor4all_tensorbackend::{explicit::Session, with_default_backend, CpuEngine};

use super::*;
use crate::TruncationOptions;
use std::collections::HashMap;

// This guard detects operations that try to acquire the global backend lock.
pub(super) fn with_global_backend_held<T>(run: impl FnOnce() -> T) -> T {
    let (ready, held) = mpsc::channel();
    let (release, stop) = mpsc::channel();
    let holder = thread::spawn(move || {
        with_default_backend(|_| {
            ready.send(()).unwrap();
            stop.recv_timeout(Duration::from_secs(8)).is_ok()
        })
    });
    held.recv_timeout(Duration::from_secs(20)).unwrap();
    let result = run();
    let _ = release.send(());
    assert!(
        holder.join().unwrap(),
        "a session operation waited for the global backend"
    );
    result
}

pub(super) fn max_difference(left: &IdxTensor, right: &IdxTensor) -> f64 {
    use tensor4all_core::{axpby_on_session, AnyScalar};
    axpby_on_session(
        &mut Session::new(&mut CpuEngine::serial()),
        left,
        AnyScalar::new_real(1.0),
        right,
        AnyScalar::new_real(-1.0),
    )
    .unwrap()
    .maxabs()
    .unwrap()
}

fn in_context(
    context: &ExecutionContext,
    complex: bool,
    indices: Vec<DynIndex>,
    values: Vec<f64>,
) -> IdxTensor {
    if complex {
        let values = values
            .into_iter()
            .map(|value| Complex64::new(value, value.cos()))
            .collect();
        IdxTensor::from_dense_in(context, indices, values).unwrap()
    } else {
        IdxTensor::from_dense_in(context, indices, values).unwrap()
    }
}

#[test]
fn chain_src_session_agrees_with_context_for_the_same_seed() {
    let context = cpu_context();
    for complex in [false, true] {
        let (a, b) = make_random_chain_pair_with(4, 2, 119, &|indices, values| {
            in_context(&context, complex, indices, values)
        });
        assert_src_parity(&a, &b, 3, &context);
    }
}

#[test]
fn rooted_src_session_agrees_with_context_for_the_same_seed() {
    let context = cpu_context();
    for complex in [false, true] {
        let (path_a, path_b) = make_random_chain_pair_with(4, 2, 119, &|indices, values| {
            in_context(&context, complex, indices, values)
        });
        // Request an interior center on a path to exercise the rooted dispatch.
        assert_src_parity(&path_a, &path_b, 1, &context);

        let (tree_a, tree_b) = rooted_pair_with_site_free_leaf(&context, complex);
        assert_src_parity(&tree_a, &tree_b, 0, &context);
    }
}

#[test]
fn rooted_adaptive_src_session_replays_misaligned_environment_segments() {
    // Unequal site dimensions cap the sketches at different widths. The
    // rooted sweep reuses a cached probe range that crosses segment boundaries.
    let site_dims = [2, 3, 2, 4, 2, 3, 2];
    let edges = [(0, 1), (1, 2), (2, 3), (2, 4), (4, 5), (4, 6)];
    let context = cpu_context();
    let mut rng = ChaCha8Rng::seed_from_u64(77);
    let shared: Vec<_> = site_dims
        .iter()
        .map(|&dim| DynIndex::new_dyn(dim))
        .collect();
    let mut make_tree = || {
        let bonds = edges.map(|_| DynIndex::new_dyn(3));
        let tensors = shared
            .iter()
            .enumerate()
            .map(|(node, site)| {
                let mut indices = vec![site.clone(), site.sim()];
                indices.extend(
                    edges
                        .iter()
                        .zip(&bonds)
                        .filter(|&(&(left, right), _)| node == left || node == right)
                        .map(|(_, bond)| bond.clone()),
                );
                let len = indices.iter().map(IndexLike::dim).product();
                let values = (0..len).map(|_| rng.random_range(-1.0..1.0)).collect();
                in_context(&context, true, indices, values)
            })
            .collect();
        TreeTN::from_tensors(tensors, (0..shared.len()).collect()).unwrap()
    };
    let (a, b) = (make_tree(), make_tree());
    let scale = a.contract_naive(&b).unwrap().maxabs().unwrap();
    let options = ContractionOptions::src()
        .with_max_bond_dim(24)
        .with_src_options(
            SrcOptions::adaptive(1e-3, 24)
                .with_min_rank(1)
                .with_rank_increment(3)
                .with_final_svd(true)
                .with_seed(9),
        );
    assert_same_seed_src_session_result(&a, &b, 2, options, &context, scale);
}

/// The degree-three root has two ordinary leaves and one site-free leaf.
/// The latter's independent bond operands exercise scalar bridges and batch
/// broadcasting without any physical leg to receive a probe.
fn rooted_pair_with_site_free_leaf(
    context: &ExecutionContext,
    complex: bool,
) -> (TreeTN<IdxTensor, usize>, TreeTN<IdxTensor, usize>) {
    let mut rng = ChaCha8Rng::seed_from_u64(79);
    let shared = (0..3).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let mut build = || {
        let bonds = (0..3).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
        let tensors = (0..4)
            .map(|node| {
                let mut indices = match node {
                    0 => bonds.clone(),
                    leaf => vec![bonds[leaf - 1].clone()],
                };
                if node < 3 {
                    indices.extend([shared[node].clone(), DynIndex::new_dyn(2)]);
                }
                let length = indices.iter().map(IndexLike::dim).product();
                let values = (0..length).map(|_| rng.random_range(-1.0..1.0)).collect();
                in_context(context, complex, indices, values)
            })
            .collect();
        TreeTN::from_tensors(tensors, vec![0, 1, 2, 3]).unwrap()
    };
    (build(), build())
}

fn assert_src_parity(
    a: &TreeTN<IdxTensor, usize>,
    b: &TreeTN<IdxTensor, usize>,
    center: usize,
    context: &ExecutionContext,
) {
    let exact = a.contract_naive(b).unwrap();
    let seed = 25;
    for (options, cap, exact_support) in [
        (SrcOptions::fixed().with_final_svd(false), 2, false),
        (SrcOptions::fixed().with_final_svd(true), 4, true),
        (
            SrcOptions::adaptive(1e-10, 4)
                .with_min_rank(1)
                .with_rank_increment(1)
                .with_final_svd(false),
            4,
            true,
        ),
    ] {
        let options = ContractionOptions::src()
            .with_max_bond_dim(cap)
            .with_src_options(options.with_seed(seed));
        let scale = exact.maxabs().unwrap();
        let actual = assert_same_seed_src_session_result(a, b, center, options, context, scale);
        let approximation_error = max_difference(&actual, &exact) / scale;
        if exact_support {
            assert!(
                approximation_error < 1e-10,
                "full-support dense residual: {approximation_error:e}"
            );
        } else {
            assert!(
                approximation_error > 1e-8,
                "the low-rank case must exercise SRC approximation"
            );
        }
    }
}

fn assert_same_seed_src_session_result(
    a: &TreeTN<IdxTensor, usize>,
    b: &TreeTN<IdxTensor, usize>,
    center: usize,
    options: ContractionOptions,
    context: &ExecutionContext,
    scale: f64,
) -> IdxTensor {
    let cap = options.max_bond_dim.unwrap();
    let seed = options.src_options.seed;
    let reference = contract_src_with_rng_in(
        a,
        b,
        &center,
        options.clone(),
        &mut ChaCha8Rng::seed_from_u64(seed),
        context,
    )
    .unwrap();
    let result = with_global_backend_held(|| {
        contract_on_session(
            a,
            b,
            &center,
            options,
            &mut Session::new(&mut CpuEngine::serial()),
        )
    });
    let result = result.unwrap();
    assert_eq!(result.link_dims(), reference.link_dims());
    assert!(all_bonds_at_most(&result, cap));
    let actual = result.to_dense().unwrap();
    let reference = reference.to_dense().unwrap();
    // Route parity is a numerical whole-result comparison, independent of
    // the SRC approximation error. A change of gauge can alter site tensors.
    let parity_error = max_difference(&actual, &reference) / scale;
    assert!(
        parity_error < 1e-11,
        "same-seed session/context drift: {parity_error:e}"
    );
    actual
}

#[test]
fn rooted_src_operator_application_uses_the_supplied_session() {
    use crate::{
        apply_linear_operator_to_indices_on_session, ApplyOptions, IndexMapping, LinearOperator,
    };

    let context = cpu_context();
    let (state, mut mpo) = rooted_pair_with_site_free_leaf(&context, true);
    let exact = state.contract_naive(&mpo).unwrap();
    let mut inputs = HashMap::new();
    let mut outputs = HashMap::new();
    for node in 0..3 {
        let state_sites = state.node_site_indices(&node).unwrap();
        let sites = mpo.node_site_indices(&node).unwrap();
        let input = sites
            .iter()
            .find(|index| state_sites.contains(index))
            .unwrap();
        let output = sites
            .iter()
            .find(|index| !state_sites.contains(index))
            .unwrap();
        let mapped_input = input.sim();
        let mapped_output = output.sim();
        mpo = mpo.replaceind(input, &mapped_input).unwrap();
        mpo = mpo.replaceind(output, &mapped_output).unwrap();
        inputs.insert(
            node,
            IndexMapping {
                true_index: input.clone(),
                internal_index: mapped_input,
            },
        );
        outputs.insert(
            node,
            IndexMapping {
                true_index: output.clone(),
                internal_index: mapped_output,
            },
        );
    }
    let operator = LinearOperator::new(mpo, inputs, outputs).unwrap();
    let result = with_global_backend_held(|| {
        apply_linear_operator_to_indices_on_session(
            &operator,
            &state,
            &[],
            &[],
            ApplyOptions {
                center: Some(0),
                ..ApplyOptions::src().with_max_bond_dim(4)
            },
            &mut Session::new(&mut CpuEngine::serial()),
        )
    })
    .unwrap()
    .to_dense()
    .unwrap();
    let error = max_difference(&result, &exact) / exact.maxabs().unwrap();
    assert!(
        error < 1e-10,
        "full-support operator application residual: {error:e}"
    );
}

#[test]
fn chain_src_session_preserves_option_errors_and_naive_refusal() {
    let (a, b) = make_random_chain_pair(2, 2, 13);
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let options = ContractionOptions::src();
    let expected = TreeTNOperationError::from(validate_contract_options(&options).unwrap_err());
    let actual = contract_on_session(&a, &b, &0, options, &mut session).unwrap_err();
    assert_eq!(
        std::mem::discriminant(&actual),
        std::mem::discriminant(&expected)
    );
    assert_eq!(format!("{actual:#}"), format!("{expected:#}"));
    let naive = contract_on_session(
        &a,
        &b,
        &0,
        ContractionOptions::new(ContractionMethod::Naive),
        &mut session,
    )
    .unwrap_err();
    assert!(matches!(
        naive,
        TreeTNOperationError::InvalidConfiguration { .. }
    ));
    assert!(naive
        .to_string()
        .contains("does not support ContractionMethod::Naive"));
}

#[test]
fn rooted_src_session_preserves_missing_center_error_precedence() {
    let context = cpu_context();
    let dense = |indices, values| in_context(&context, false, indices, values);
    let (a, b) = make_random_chain_pair_with(3, 2, 13, &dense);
    let (_, short) = make_random_chain_pair_with(2, 2, 13, &dense);
    let valid = ContractionOptions::src().with_max_bond_dim(2);

    for (right, options, diagnostic) in [
        (&b, valid.clone(), "contract_src: center node is missing"),
        (
            &short,
            valid,
            "contract_src: networks have incompatible topologies",
        ),
        (&b, ContractionOptions::src(), "invalid SRC options"),
    ] {
        let expected = contract_in(&a, right, &99, options.clone(), &context).unwrap_err();
        let actual = with_global_backend_held(|| {
            contract_on_session(
                &a,
                right,
                &99,
                options,
                &mut Session::new(&mut CpuEngine::serial()),
            )
        })
        .unwrap_err();
        assert!(
            format!("{expected:#}").contains(diagnostic),
            "expected {diagnostic}, got {expected:#}"
        );
        assert_eq!(
            std::mem::discriminant(&actual),
            std::mem::discriminant(&expected)
        );
        assert_eq!(format!("{actual:#}"), format!("{expected:#}"));
    }
}

/// The first site has no output leg and both operands are diagonal there, so
/// the cached prefix is a structured tensor. A request that is not one segment
/// must still get its columns (#1883).
#[test]
fn chain_src_session_splits_a_structured_prefix_segment() {
    for complex in [false, true] {
        let mut rng = ChaCha8Rng::seed_from_u64(31);
        let shared = [4, 6, 6].map(DynIndex::new_dyn);
        let output = [6, 6].map(DynIndex::new_dyn);
        let mut network = |with_output: bool| {
            let bonds = [4, 4].map(DynIndex::new_dyn);
            let mut dense = |mut legs: Vec<DynIndex>, site: usize| {
                if with_output {
                    legs.push(output[site - 1].clone());
                }
                let len = legs.iter().map(IndexLike::dim).product();
                let values: Vec<f64> = (0..len).map(|_| rng.random_range(-1.0..1.0)).collect();
                if complex {
                    let values = values.into_iter().map(|v| Complex64::new(v, v.cos()));
                    IdxTensor::from_dense(legs, values.collect()).unwrap()
                } else {
                    IdxTensor::from_dense(legs, values).unwrap()
                }
            };
            let last = dense(vec![bonds[1].clone(), shared[2].clone()], 2);
            let middle = dense(
                vec![bonds[0].clone(), shared[1].clone(), bonds[1].clone()],
                1,
            );
            let legs = vec![shared[0].clone(), bonds[0].clone()];
            let values = [1.0, -0.5, 2.0, 0.25];
            let first = if complex {
                IdxTensor::from_diag(legs, values.map(|v| Complex64::new(v, -v)).to_vec())
            } else {
                IdxTensor::from_diag(legs, values.to_vec())
            };
            TreeTN::from_tensors(vec![first.unwrap(), middle, last], vec![0, 1, 2]).unwrap()
        };
        let (a, b) = (network(true), network(false));
        let exact = a.contract_naive(&b).unwrap();
        // One segment holds the request in part; or it spans several.
        for (min_rank, increment) in [(4, 5), (5, 2)] {
            let options = ContractionOptions::src()
                .with_max_bond_dim(6)
                .with_src_options(
                    SrcOptions::adaptive(1e-10, 6)
                        .with_min_rank(min_rank)
                        .with_rank_increment(increment)
                        .with_final_svd(false)
                        .with_seed(3),
                );
            let mut engine = CpuEngine::serial();
            let result =
                contract_on_session(&a, &b, &0, options, &mut Session::new(&mut engine)).unwrap();
            let error = max_difference(&result.to_dense().unwrap(), &exact);
            assert!(error < 1e-10 * exact.maxabs().unwrap(), "{error:e}");
        }
    }
}

/// The factors of SRC are isometric already, so its final SVD must not repeat
/// their QRs (#1888). Then the result is that of a separate truncation of the
/// SRC result without a final SVD, bit for bit.
#[test]
fn src_final_svd_runs_no_qr_before_its_truncation_sweep() {
    let context = cpu_context();
    // Without a rank tolerance the sketch is the same with and without final SVD.
    let adaptive = SrcOptions::adaptive(0.0, 4).with_min_rank(1);
    let (path_a, path_b) = make_random_chain_pair_with(5, 2, 119, &|indices, values| {
        in_context(&context, true, indices, values)
    });
    let (tree_a, tree_b) = rooted_pair_with_site_free_leaf(&context, true);
    // An end of the path uses the chain schedule, a node inside it the tree one.
    for (a, b, center) in [
        (&path_a, &path_b, 4),
        (&path_a, &path_b, 1),
        (&tree_a, &tree_b, 0),
    ] {
        // A fixed rank of 4 saturates every cut, with or without oversampling.
        for sketch in [adaptive.clone(), SrcOptions::fixed()] {
            let options = |cap, final_svd| {
                ContractionOptions::src()
                    .with_max_bond_dim(cap)
                    .with_src_options(sketch.clone().with_seed(3).with_final_svd(final_svd))
            };
            let truncation = TruncationOptions::default().with_max_bond_dim(2);
            let mut engine = CpuEngine::serial();
            let mut session = Session::new(&mut engine);
            let on_session = [
                contract_on_session(a, b, &center, options(2, true), &mut session).unwrap(),
                contract_on_session(a, b, &center, options(4, false), &mut session)
                    .unwrap()
                    .truncate_on_session([center], truncation, &mut session)
                    .unwrap(),
            ];
            let in_context = [
                contract_in(a, b, &center, options(2, true), &context).unwrap(),
                contract_in(a, b, &center, options(4, false), &context)
                    .unwrap()
                    .truncate_in([center], truncation, &context)
                    .unwrap(),
            ];
            for [actual, expected] in [on_session, in_context] {
                assert_eq!(actual.link_dims(), expected.link_dims());
                assert!(all_bonds_at_most(&actual, 2));
                assert_eq!(actual.canonical_form(), Some(CanonicalForm::Unitary));
                for node in expected.node_names() {
                    let values = |network: &TreeTN<IdxTensor, usize>| {
                        let tensor = network.tensor(network.node_index(&node).unwrap());
                        tensor.unwrap().to_compact().unwrap().to_vec::<Complex64>()
                    };
                    assert_eq!(
                        values(&actual).unwrap(),
                        values(&expected).unwrap(),
                        "center {center}, node {node}: a sweep ran before the truncation"
                    );
                }
            }
        }
    }
}
