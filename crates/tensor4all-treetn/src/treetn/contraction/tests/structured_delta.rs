use super::{session_adapters::on_both_adapters, *};
use tensor4all_core::{structured_identity_tensor, structured_outer_product_ones};

fn compact_identity(input: &DynIndex, output: &DynIndex, complex: bool) -> IdxTensor {
    structured_identity_tensor(
        std::slice::from_ref(input),
        std::slice::from_ref(output),
        complex,
    )
    .unwrap()
}

fn dense_identity(input: &DynIndex, output: &DynIndex, complex: bool) -> IdxTensor {
    if complex {
        IdxTensor::from_dense(
            vec![input.clone(), output.clone()],
            vec![
                Complex64::new(1.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(1.0, 0.0),
            ],
        )
        .unwrap()
    } else {
        IdxTensor::from_dense(
            vec![input.clone(), output.clone()],
            vec![1.0, 0.0, 0.0, 1.0],
        )
        .unwrap()
    }
}

fn apply_delta(
    remainders: Vec<IdxTensor>,
    state: &IdxTensor,
    delta: &IdxTensor,
    orphan_legs: &[DynIndex],
) -> IdxTensor {
    let [view, shared] = on_both_adapters(|leaves, _| {
        let classes = leaves.structured_delta_classes(delta).unwrap();
        apply_structured_delta_block(
            remainders.clone(),
            state.clone(),
            delta,
            &classes,
            orphan_legs,
            None,
            leaves,
        )
        .unwrap()
    });
    assert_eq!(view.indices(), shared.indices());
    assert_eq!(view.sub(&shared).unwrap().maxabs().unwrap(), 0.0);
    view
}

#[test]
fn structured_delta_renames_either_leg_of_a_same_id_prime_pair() {
    let site = DynIndex::new_dyn(2);
    let primed = site.prime();
    for complex in [false, true] {
        let delta = compact_identity(&site, &primed, complex);
        let reference = dense_identity(&site, &primed, complex);
        for (input, output) in [(&site, &primed), (&primed, &site)] {
            let state = if complex {
                IdxTensor::from_dense(
                    vec![input.clone()],
                    vec![Complex64::new(2.0, -1.5), Complex64::new(-3.0, 0.5)],
                )
                .unwrap()
            } else {
                IdxTensor::from_dense(vec![input.clone()], vec![2.0, -3.0]).unwrap()
            };
            let actual = apply_delta(Vec::new(), &state, &delta, &[]);
            let expected = state.contract_pair(&reference).unwrap();
            assert_eq!(actual.indices(), std::slice::from_ref(output));
            assert_eq!(actual.sub(&expected).unwrap().maxabs().unwrap(), 0.0);
        }
    }
}

#[test]
fn structured_delta_routes_past_same_id_legs_to_the_exact_remainder_leg() {
    let input = DynIndex::new_dyn(2);
    let output = DynIndex::new_dyn(2);
    let state_bond = DynIndex::new_dyn(2);
    let remainder_bond = DynIndex::new_dyn(2);
    let state = IdxTensor::from_dense(
        vec![input.prime(), state_bond.clone()],
        vec![1.0, 2.0, 3.0, 4.0],
    )
    .unwrap();
    let earlier = IdxTensor::from_dense(
        vec![input.prime().prime(), state_bond, remainder_bond.clone()],
        vec![0.0, 1.0, 1.0, 0.0, 2.0, 0.0, 0.0, 3.0],
    )
    .unwrap();
    let matching = IdxTensor::from_dense(
        vec![input.clone(), remainder_bond],
        vec![-3.0, 5.0, 7.0, -2.0],
    )
    .unwrap();

    for (first, second) in [(&input, &output), (&output, &input)] {
        let delta = compact_identity(first, second, false);
        let actual = apply_delta(vec![earlier.clone(), matching.clone()], &state, &delta, &[]);
        let renamed = matching
            .contract_pair(&dense_identity(first, second, false))
            .unwrap();
        let expected = earlier
            .contract_pair(&renamed)
            .unwrap()
            .contract_pair(&state)
            .unwrap();
        assert!(actual.indices().contains(&output));
        assert_eq!(actual.sub(&expected).unwrap().maxabs().unwrap(), 0.0);
    }
}

#[test]
fn structured_delta_keeps_a_dummy_leg_distinct_from_primed_legs() {
    let input = DynIndex::new_dyn(2);
    let output = DynIndex::new_dyn(2);
    let dummy = DynIndex::new_dyn(1);
    let primed = dummy.prime();
    let unrelated = DynIndex::new_dyn(1);
    let ones = IdxTensor::from_dense_compact(vec![dummy.clone()], vec![1.0_f64]).unwrap();
    let delta =
        structured_outer_product_ones(&compact_identity(&input, &output, false), &ones).unwrap();
    let dense_site_identity = dense_identity(&input, &output, false);
    let dense_delta = dense_site_identity.outer_product(&ones).unwrap();

    for (state_leg, orphans, reference, keeps_dummy) in [
        (&primed, vec![dummy.clone()], &dense_site_identity, false),
        (&unrelated, vec![primed.clone()], &dense_delta, true),
        (&dummy, Vec::new(), &dense_delta, false),
    ] {
        let state =
            IdxTensor::from_dense(vec![input.clone(), state_leg.clone()], vec![2.0, -3.0]).unwrap();
        let actual = apply_delta(Vec::new(), &state, &delta, &orphans);
        let expected = state.contract_pair(reference).unwrap();
        assert_eq!(actual.indices().contains(&dummy), keeps_dummy);
        assert_eq!(actual.sub(&expected).unwrap().maxabs().unwrap(), 0.0);
    }
}
