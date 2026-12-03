use std::{sync::mpsc, thread, time::Duration};

use tensor4all_tensorbackend::{explicit::Session, with_default_backend, CpuEngine};

use super::*;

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

#[test]
fn chain_src_session_agrees_with_context_for_the_same_seed() {
    let context = cpu_context();
    for complex in [false, true] {
        let (a, b) = make_random_chain_pair_with(4, 2, 119, &|indices, values| {
            if complex {
                let values = values
                    .into_iter()
                    .map(|value| Complex64::new(value, value.cos()))
                    .collect();
                IdxTensor::from_dense_in(&context, indices, values).unwrap()
            } else {
                IdxTensor::from_dense_in(&context, indices, values).unwrap()
            }
        });
        assert_chain_parity(&a, &b, &context);
    }
}

fn assert_chain_parity(
    a: &TreeTN<IdxTensor, usize>,
    b: &TreeTN<IdxTensor, usize>,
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
            &3,
            options.clone(),
            &mut ChaCha8Rng::seed_from_u64(seed),
            context,
        )
        .unwrap();
        let (ready, held) = mpsc::channel();
        let (release, stop) = mpsc::channel();
        let holder = thread::spawn(move || {
            with_default_backend(|_| {
                ready.send(()).unwrap();
                stop.recv_timeout(Duration::from_secs(8)).is_ok()
            })
        });
        held.recv_timeout(Duration::from_secs(20)).unwrap();
        let result = contract_on_session(
            a,
            b,
            &3,
            options,
            &mut Session::new(&mut CpuEngine::serial()),
        );
        let _ = release.send(());
        assert!(
            holder.join().unwrap(),
            "chain SRC waited for the global backend"
        );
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
