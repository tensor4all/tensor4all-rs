use std::{sync::mpsc, thread, time::Duration};

use tensor4all_tensorbackend::{explicit::Session, with_default_backend, CpuEngine};

use super::*;

fn with_global_backend_held<T>(run: impl FnOnce() -> T) -> T {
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
    assert!(holder.join().unwrap(), "SRC waited for the global backend");
    result
}

fn max_difference(left: &IdxTensor, right: &IdxTensor) -> f64 {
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
        let scale = exact.maxabs().unwrap();
        // Route parity is a numerical whole-result comparison, independent of
        // the SRC approximation error. A change of gauge can alter site tensors.
        let parity_error = max_difference(&actual, &reference) / scale;
        assert!(
            parity_error < 1e-11,
            "same-seed session/context drift: {parity_error:e}"
        );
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
    let operator = LinearOperator::new(mpo, inputs, outputs);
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
fn rooted_src_session_preserves_missing_center_error() {
    let context = cpu_context();
    let (a, b) = make_random_chain_pair_with(3, 2, 13, &|indices, values| {
        in_context(&context, false, indices, values)
    });
    let options = ContractionOptions::src().with_max_bond_dim(2);
    let expected = contract_in(&a, &b, &99, options.clone(), &context).unwrap_err();
    let actual = with_global_backend_held(|| {
        contract_on_session(
            &a,
            &b,
            &99,
            options,
            &mut Session::new(&mut CpuEngine::serial()),
        )
    })
    .unwrap_err();
    assert!(format!("{expected:#}").contains("contract_src: center node is missing"));
    assert_eq!(
        std::mem::discriminant(&actual),
        std::mem::discriminant(&expected)
    );
    assert_eq!(format!("{actual:#}"), format!("{expected:#}"));
}
