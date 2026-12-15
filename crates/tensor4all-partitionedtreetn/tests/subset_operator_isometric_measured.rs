//! `OperatorApplication::isometric_measured` (#1797): every leaf and pass
//! measures `||A x||^2` and is charged `||A x - y||` for the stored operator,
//! with no defect term. The defect only bounds the amplification between the
//! factors of a product. Uses the scaled Householder reflections `c H` of
//! [`crate::subset_operator_isometric`], whose defect `c^2 - 1` is known.

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use tensor4all_partitionedtreetn::{reconstruction::*, TenferroLanes, TreeTN};
use tensor4all_tensorbackend::CpuEngine;
use tensor4all_treetn::ApplyOptions;

use crate::subset_operator_exact::{dense_reference, real};
use crate::subset_operator_isometric::{
    case, dense_bits, dense_result, householder, leaf_norms, options, scaled_householder,
    untruncated_fit, DEFECT, SCALE, UNITARY,
};

fn loose() -> ReconstructionTolerance {
    ReconstructionTolerance {
        rtol: 0.9,
        atol: 0.0,
    }
}

#[test]
fn a_measured_norm_charges_no_defect_term() {
    let case = case(real);
    let mut random = ChaCha8Rng::seed_from_u64(0x189);
    let operator = scaled_householder::<f64>(&case.selection, &mut random, SCALE);
    let expected = dense_reference(&operator, &case.state, &case.selection);
    let run = |application| {
        schedule_merge_refine(
            &case.preimage,
            &0,
            &operator,
            &case.selection,
            &UNITARY,
            loose(),
            &options(application),
            &mut CpuEngine::serial(),
        )
        .unwrap()
    };

    // The defect charge is sqrt(defect) ||x_l|| per leaf for exact fits
    // (`a_scaled_operator_is_charged_its_defect_term`). Measuring ||A x||^2
    // charges ||A x - y||, here only the roundoff floor.
    let charged = run(OperatorApplication::isometric_with_defect(
        untruncated_fit(),
        1.0,
        DEFECT,
    ));
    let measured = run(OperatorApplication::isometric_measured(
        untruncated_fit(),
        1.0,
        DEFECT,
    ));
    let [x0, x1] = leaf_norms(&case);
    let charged_bound = charged.report().application_error_bound.unwrap();
    let measured_bound = measured.report().application_error_bound.unwrap();
    assert!(charged_bound >= DEFECT.sqrt() * (x0 + x1) * (1.0 - 1e-9));
    // The floor is sqrt(64 eps (||A x||^2 + ||y||^2 + 2 |<y|A|x>|)) per leaf,
    // with all three about c^2 ||x_l||^2.
    let floor = (64.0 * f64::EPSILON * 4.0).sqrt() * SCALE * (x0 + x1);
    assert!(
        measured_bound <= 1.01 * floor,
        "measured {measured_bound:e} above the roundoff floor {floor:e}"
    );
    let error = dense_result(&measured, &case.state)
        .sub(&expected)
        .unwrap()
        .norm()
        .unwrap();
    assert!(error <= measured_bound, "{error:e} > {measured_bound:e}");
}

#[test]
fn a_measured_norm_bounds_a_truncated_fit_without_any_defect() {
    // With `defect = 0` the default charge cannot see `||A x|| > ||x||`; the
    // measured one is `||A x - y||` itself, so it bounds the true error of a
    // truncated fit even though the caller asserts nothing.
    let case = case(real);
    for (scale, seed) in [(SCALE, 0x18c), (0.995, 0x18d)] {
        let mut random = ChaCha8Rng::seed_from_u64(seed);
        let operator = scaled_householder::<f64>(&case.selection, &mut random, scale);
        let expected = dense_reference(&operator, &case.state, &case.selection);
        let result = schedule_merge_refine(
            &case.preimage,
            &0,
            &operator,
            &case.selection,
            &UNITARY,
            ReconstructionTolerance {
                rtol: 0.6,
                atol: 0.0,
            },
            &options(OperatorApplication::isometric_measured(
                ApplyOptions::fit(),
                1.0,
                0.0,
            )),
            &mut CpuEngine::serial(),
        )
        .unwrap();
        let report = result.report();
        let bound = report.application_error_bound.unwrap();
        let error = dense_result(&result, &case.state)
            .sub(&expected)
            .unwrap()
            .norm()
            .unwrap();
        let scale_norm = expected.norm().unwrap();
        // The fit truncated, far above the roundoff floor.
        assert!(
            error > 1e-6 * scale_norm,
            "c = {scale}: no truncation, {error:e}"
        );
        assert!(error <= bound, "c = {scale}: {error:e} > {bound:e}");
        assert!(bound <= report.absolute_tolerance);
    }
}

#[test]
fn a_measured_product_amplifies_by_the_defect_only() {
    let case = case(real);
    let mut random = ChaCha8Rng::seed_from_u64(0x18a);
    let left = scaled_householder::<f64>(&case.selection[..2], &mut random, SCALE);
    let right = scaled_householder::<f64>(&case.selection[2..], &mut random, SCALE);
    let factors = [
        (&left, &case.selection[..2]),
        (&right, &case.selection[2..]),
    ];
    let partial = dense_reference(&left, &case.state, &case.selection[..2]);
    let partial = TreeTN::from_tensors(vec![partial], vec![0]).unwrap();
    let expected = dense_reference(&right, &partial, &case.selection[2..]);
    let result = schedule_merge_refine_product(
        &case.preimage,
        &0,
        &factors,
        &case.selection,
        &UNITARY,
        loose(),
        &options(OperatorApplication::isometric_measured(
            untruncated_fit(),
            1.0,
            DEFECT,
        )),
        &mut CpuEngine::serial(),
    )
    .unwrap();
    let report = result.report();
    // The defect charge gives 2 c sqrt(defect) ||x_l|| per leaf here
    // (`a_product_of_defective_factors_follows_the_conservative_recurrence`).
    // Measured, pass 1 (input x_l, image c x_l) and pass 2 (input c x_l,
    // image c^2 x_l) are charged their roundoff floors c f and c^2 f only,
    // with f = sqrt(256 eps) ||x_l||, and the second factor amplifies the
    // first by c: 2 c^2 f per leaf.
    let [x0, x1] = leaf_norms(&case);
    let floor = (64.0 * f64::EPSILON * 4.0).sqrt() * (x0 + x1);
    let bound = report.application_error_bound.unwrap();
    assert!(
        bound <= 1.01 * 2.0 * SCALE * SCALE * floor,
        "{bound:e} above the amplified floors {floor:e}"
    );
    assert!(bound < 1e-3 * 2.0 * SCALE * DEFECT.sqrt() * (x0 + x1));
    let error = dense_result(&result, &case.state)
        .sub(&expected)
        .unwrap()
        .norm()
        .unwrap();
    assert!(error <= bound, "{error:e} > {bound:e}");
}

#[test]
fn over_the_memory_limit_the_defect_is_charged_bit_for_bit() {
    let case = case(real);
    let mut random = ChaCha8Rng::seed_from_u64(0x18e);
    let operator = scaled_householder::<f64>(&case.selection, &mut random, SCALE);
    let left = scaled_householder::<f64>(&case.selection[..2], &mut random, SCALE);
    let right = scaled_householder::<f64>(&case.selection[2..], &mut random, SCALE);
    let factors = [
        (&left, &case.selection[..2]),
        (&right, &case.selection[2..]),
    ];
    let run = |norm| {
        let options = options(OperatorApplication::Isometric {
            options: untruncated_fit(),
            share: 1.0,
            defect: DEFECT,
            norm,
        });
        let single = schedule_merge_refine(
            &case.preimage,
            &0,
            &operator,
            &case.selection,
            &UNITARY,
            loose(),
            &options,
            &mut CpuEngine::serial(),
        )
        .unwrap();
        let product = schedule_merge_refine_product(
            &case.preimage,
            &0,
            &factors,
            &case.selection,
            &UNITARY,
            loose(),
            &options,
            &mut CpuEngine::serial(),
        )
        .unwrap();
        [single, product].map(|result| {
            let report = result.report();
            (
                dense_bits(&dense_result(&result, &case.state)),
                report.error_bound.to_bits(),
                report.application_error_bound.unwrap().to_bits(),
            )
        })
    };
    let defect = run(IsometricNorm::Defect);
    let fallback = run(IsometricNorm::Measured { memory_limit: 0 });
    assert!(
        defect == fallback,
        "a refused measurement changed the result"
    );
    let measured = run(IsometricNorm::measured());
    assert!(defect != measured, "the measurement was not used");
}

#[test]
fn measured_lane_schedules_are_bitwise_identical_to_the_serial_one() {
    let case = case(real);
    let mut random = ChaCha8Rng::seed_from_u64(0x185);
    let left = householder::<f64>(&case.selection[..2], &mut random);
    let right = householder::<f64>(&case.selection[2..], &mut random);
    let factors = [
        (&left, &case.selection[..2]),
        (&right, &case.selection[2..]),
    ];
    let tolerance = ReconstructionTolerance {
        rtol: 0.3,
        atol: 0.0,
    };
    let options = options(OperatorApplication::isometric_measured(
        ApplyOptions::fit(),
        0.5,
        0.0,
    ));
    let mut serial = Vec::new();
    for lane_count in [1, 3] {
        let engines = (0..lane_count).map(|_| CpuEngine::serial()).collect();
        let mut lanes = TenferroLanes::new(engines).unwrap();
        let preimage =
            ReconstructionTarget::from_partition_on_lanes(&mut lanes, &case.patches).unwrap();
        let single = schedule_merge_refine_on_lanes(
            &mut lanes,
            &preimage,
            &0,
            &case.operator,
            &case.selection,
            &UNITARY,
            tolerance,
            &options,
        )
        .unwrap();
        let product = schedule_merge_refine_product_on_lanes(
            &mut lanes,
            &preimage,
            &0,
            &factors,
            &case.selection,
            &UNITARY,
            tolerance,
            &options,
        )
        .unwrap();
        let signature: Vec<(Vec<u64>, u64)> = [single, product]
            .iter()
            .map(|result| {
                let report = result.report();
                assert!(report.application_error_bound.unwrap() <= 0.5 * report.absolute_tolerance);
                (
                    dense_bits(&dense_result(result, &case.state)),
                    report.error_bound.to_bits(),
                )
            })
            .collect();
        if lane_count == 1 {
            serial = signature;
        } else {
            assert!(
                signature == serial,
                "{lane_count} lanes differ from one lane"
            );
        }
    }
}
