//! The isometric operator application of `schedule_merge_refine` (#184).
//!
//! `OperatorApplication::Isometric` fits every input leaf and charges the error
//! measured from the overlap `<y | A | x>`, which equals `||A x - y||` when `A`
//! is an isometry. These tests apply a Householder reflection
//! `I - 2 v v^H / |v|^2` with a product vector `v`, a unitary chain operator of
//! bond 2, and compare the scheduled result with the dense product, check that
//! the lane schedules are bitwise identical to the serial one, and check the
//! option validation and the budget failure. A scaled reflection `c H`, with
//! isometry defect `||A^H A - I||_2 = c^2 - 1`, checks the caller-supplied
//! defect term (#1772).

use std::collections::HashMap;

use num_complex::Complex64;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use tensor4all_core::{
    AnyScalar, DynIndex, IdxTensor, IndexLike, SvdTruncationPolicy, TensorElement,
};
use tensor4all_partitionedtreetn::{
    reconstruction::*, PartitionedTreeTN, PartitionedTreeTNError, Projector, SubDomainTreeTN,
    TenferroLanes, TreeTN,
};
use tensor4all_tensorbackend::CpuEngine;
use tensor4all_treetn::{ApplyOptions, IndexMapping, LinearOperator};

use crate::subset_operator_exact::{complex, dense_reference, random_tree, real};

/// A scalar type the Householder operator can be written in.
pub(crate) trait Entry: TensorElement + Copy {
    fn from_complex(value: Complex64) -> Self;
    fn random_vector_entry(random: &mut ChaCha8Rng) -> Complex64;
}

impl Entry for f64 {
    fn from_complex(value: Complex64) -> Self {
        value.re
    }
    fn random_vector_entry(random: &mut ChaCha8Rng) -> Complex64 {
        Complex64::new(random.random_range(-1.0..1.0), 0.0)
    }
}

impl Entry for Complex64 {
    fn from_complex(value: Complex64) -> Self {
        value
    }
    fn random_vector_entry(random: &mut ChaCha8Rng) -> Complex64 {
        Complex64::new(
            random.random_range(-1.0..1.0),
            random.random_range(-1.0..1.0),
        )
    }
}

/// The Householder reflection `I - 2 P` on the sites `selection.len()` nodes
/// act on, where `P = p_1 (x) ... (x) p_m` and `p_k` projects onto a random
/// unit vector. Node `k` acts on `selection[k]`; true indices are fresh, as for
/// `random_operator`, and bound by the scheduler's selection.
pub(crate) fn householder<T: Entry>(
    selection: &[DynIndex],
    random: &mut ChaCha8Rng,
) -> LinearOperator<IdxTensor, usize> {
    scaled_householder::<T>(selection, random, 1.0)
}

/// The reflection of [`householder`] times `factor`, written into the first
/// node, so `A^H A = factor^2 I`.
pub(crate) fn scaled_householder<T: Entry>(
    selection: &[DynIndex],
    random: &mut ChaCha8Rng,
    factor: f64,
) -> LinearOperator<IdxTensor, usize> {
    let count = selection.len();
    assert!(count >= 2, "the chain form needs two nodes");
    let internal: Vec<(DynIndex, DynIndex)> = (0..count)
        .map(|_| (DynIndex::new_dyn(2), DynIndex::new_dyn(2)))
        .collect();
    let bonds: Vec<DynIndex> = (1..count).map(|_| DynIndex::new_dyn(2)).collect();
    let tensors = internal
        .iter()
        .enumerate()
        .map(|(node, (input, output))| {
            let vector: Vec<Complex64> = (0..2).map(|_| T::random_vector_entry(random)).collect();
            let norm_sq: f64 = vector.iter().map(Complex64::norm_sqr).sum();
            // Column-major [input, output, left?, right?].
            let identity = |i: usize, o: usize| Complex64::new(f64::from(u8::from(i == o)), 0.0);
            let projector = |i: usize, o: usize| vector[o] * vector[i].conj() / norm_sq;
            let mut indices = vec![input.clone(), output.clone()];
            let left = node.checked_sub(1).map(|left| bonds[left].clone());
            let right = bonds.get(node).cloned();
            indices.extend(left.clone());
            indices.extend(right.clone());
            let mut data = Vec::new();
            let left_dim = if left.is_some() { 2 } else { 1 };
            let right_dim = if right.is_some() { 2 } else { 1 };
            for r in 0..right_dim {
                for l in 0..left_dim {
                    for o in 0..2 {
                        for i in 0..2 {
                            let value = match (node, left.is_some(), right.is_some()) {
                                // First node: row (I, -2 p).
                                (_, false, true) => {
                                    if r == 0 {
                                        identity(i, o)
                                    } else {
                                        -2.0 * projector(i, o)
                                    }
                                }
                                // Last node: column (I, p).
                                (_, true, false) => {
                                    if l == 0 {
                                        identity(i, o)
                                    } else {
                                        projector(i, o)
                                    }
                                }
                                // Middle node: diag(I, p).
                                _ => match (l, r) {
                                    (0, 0) => identity(i, o),
                                    (1, 1) => projector(i, o),
                                    _ => Complex64::new(0.0, 0.0),
                                },
                            };
                            let value = if node == 0 { value * factor } else { value };
                            data.push(T::from_complex(value));
                        }
                    }
                }
            }
            IdxTensor::from_dense(indices, data).unwrap()
        })
        .collect();
    let mpo = TreeTN::from_tensors(tensors, (0..count).collect()).unwrap();
    let mut inputs = HashMap::new();
    let mut outputs = HashMap::new();
    for (node, (input, output)) in internal.into_iter().enumerate() {
        inputs.insert(
            node,
            IndexMapping {
                true_index: DynIndex::new_dyn(input.dim()),
                internal_index: input,
            },
        );
        outputs.insert(
            node,
            IndexMapping {
                true_index: DynIndex::new_dyn(output.dim()),
                internal_index: output,
            },
        );
    }
    LinearOperator::new(mpo, inputs, outputs).unwrap()
}

/// A six-node binary chain, a random state of bond 3 split into two prefix
/// patches on the first selected site, and a Householder reflection on the
/// first four sites.
pub(crate) struct Case {
    pub(crate) state: TreeTN<IdxTensor, usize>,
    pub(crate) patches: PartitionedTreeTN<usize>,
    pub(crate) preimage: ReconstructionTarget,
    pub(crate) operator: LinearOperator<IdxTensor, usize>,
    pub(crate) selection: Vec<DynIndex>,
}

pub(crate) fn case<T: Entry>(entry: fn(&mut ChaCha8Rng) -> T) -> Case {
    let mut random = ChaCha8Rng::seed_from_u64(0x184);
    let sites: Vec<Vec<DynIndex>> = (0..6).map(|_| vec![DynIndex::new_dyn(2)]).collect();
    let edges: Vec<(usize, usize)> = (1..6).map(|node| (node - 1, node)).collect();
    let state = random_tree(&sites, &edges, entry, &mut random);
    let selection: Vec<DynIndex> = sites[..4].iter().map(|site| site[0].clone()).collect();
    let operator = householder::<T>(&selection, &mut random);
    let patch = |value| {
        SubDomainTreeTN::new(
            state.clone(),
            Projector::from_pairs([(selection[0].clone(), value)]).unwrap(),
        )
        .unwrap()
    };
    let patches = PartitionedTreeTN::from_subdomains(vec![patch(0), patch(1)]).unwrap();
    let preimage =
        ReconstructionTarget::from_partition(&patches, &mut CpuEngine::serial()).unwrap();
    Case {
        state,
        patches,
        preimage,
        operator,
        selection,
    }
}

pub(crate) fn options(application: OperatorApplication<usize>) -> MergeRefineOptions<usize> {
    MergeRefineOptions {
        application,
        ..Default::default()
    }
}

pub(crate) fn schedule(
    case: &Case,
    rtol: f64,
    subset: SubsetOperatorOptions,
    application: OperatorApplication<usize>,
) -> Result<MergeRefineResult<usize>, PartitionedTreeTNError> {
    schedule_merge_refine(
        &case.preimage,
        &0,
        &case.operator,
        &case.selection,
        &subset,
        ReconstructionTolerance { rtol, atol: 0.0 },
        &options(application),
        &mut CpuEngine::serial(),
    )
}

pub(crate) const UNITARY: SubsetOperatorOptions = SubsetOperatorOptions { unitary: true };

/// The sum of every retained term, as one dense tensor.
pub(crate) fn dense_result(
    result: &MergeRefineResult<usize>,
    template: &TreeTN<IdxTensor, usize>,
) -> IdxTensor {
    let mut sum = template.scale(AnyScalar::new_real(0.0)).unwrap();
    for (_, terms) in result.regions() {
        for term in terms {
            sum = sum.add(term.data()).unwrap();
        }
    }
    sum.to_dense().unwrap()
}

pub(crate) fn dense_bits(tensor: &IdxTensor) -> Vec<u64> {
    if let Ok(values) = tensor.to_vec::<f64>() {
        return values.into_iter().map(f64::to_bits).collect();
    }
    tensor
        .to_vec::<Complex64>()
        .unwrap()
        .into_iter()
        .flat_map(|value| [value.re.to_bits(), value.im.to_bits()])
        .collect()
}

fn isometric_matches_the_dense_reference<T: Entry>(entry: fn(&mut ChaCha8Rng) -> T) {
    let case = case(entry);
    let expected = dense_reference(&case.operator, &case.state, &case.selection);
    let scale = expected.norm().unwrap();
    // The reflection is unitary, and the reference scale says so.
    let input_norm = case.patches.norm().unwrap();
    assert!((scale - input_norm).abs() <= 1e-12 * input_norm);
    let exact = schedule(&case, 0.0, UNITARY, OperatorApplication::Exact).unwrap();

    // A loose tolerance truncates; a tight one keeps the error near the floor.
    for (rtol, share, truncates) in [(0.6, 1.0, true), (1e-5, 1.0, false)] {
        let application = OperatorApplication::isometric(ApplyOptions::fit(), share);
        let result = schedule(&case, rtol, UNITARY, application).unwrap();
        let report = result.report();
        assert_eq!(report.applied_operator_count, 2);
        // No rank goal: the application error is the whole bound, and the
        // leaves' measured errors stay within the application's share.
        let application_error = report.application_error_bound.unwrap();
        assert_eq!(application_error, report.error_bound);
        assert!(
            report.error_bound <= share * report.absolute_tolerance,
            "bound {:e} above {share} of {:e}",
            report.error_bound,
            report.absolute_tolerance
        );
        let error = dense_result(&result, &case.state)
            .sub(&expected)
            .unwrap()
            .norm()
            .unwrap();
        // The measurement is exact up to its charged roundoff, so the true
        // error never exceeds it.
        assert!(
            error <= report.error_bound + 1e-12 * scale,
            "true error {error:e} above the measured error {:e}",
            report.error_bound
        );
        if truncates {
            // The fit truncated, far above the roundoff charge. (The bound is
            // the sum of the two leaves' measured errors, so it is compared
            // with the true error only as an upper bound; the overlap itself
            // is checked against the exact image in tensor4all-treetn.)
            assert!(
                error > 1e-6 * scale,
                "the loose fit did not truncate: {error:e}, bound {:e}",
                report.error_bound
            );
            assert!(
                report.max_bond_dim < exact.report().max_bond_dim,
                "isometric bond {} not below the exact {}",
                report.max_bond_dim,
                exact.report().max_bond_dim
            );
        }
    }
}

#[test]
fn isometric_schedule_stays_within_its_share_real() {
    isometric_matches_the_dense_reference(real);
}

#[test]
fn isometric_schedule_stays_within_its_share_complex() {
    isometric_matches_the_dense_reference(complex);
}

#[test]
fn isometric_lane_schedules_are_bitwise_identical_to_the_serial_one() {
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
    // The default exact policy, and the tolerance policy whose shallow-split and
    // merge-only levels run on the level-wide pair pool.
    for (merge_policy, output_split_depth) in [
        (MergePolicy::Exact, None),
        (MergePolicy::Tolerance, None),
        (MergePolicy::Tolerance, Some(1)),
    ] {
        let options = MergeRefineOptions {
            merge_policy,
            output_split_depth,
            ..options(OperatorApplication::isometric(ApplyOptions::fit(), 0.5))
        };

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
            let signature: Vec<(Vec<u64>, u64, u64)> = [single, product]
                .iter()
                .map(|result| {
                    let report = result.report();
                    // The leaves spend at most their share; exact merges
                    // add nothing, tolerance merges at most the rest.
                    let application = report.application_error_bound.unwrap();
                    assert!(application <= 0.5 * report.absolute_tolerance);
                    if merge_policy == MergePolicy::Exact {
                        assert_eq!(report.error_bound, application);
                    }
                    assert!(report.error_bound <= report.absolute_tolerance);
                    (
                        dense_bits(&dense_result(result, &case.state)),
                        report.error_bound.to_bits(),
                        report.application_error_bound.unwrap().to_bits(),
                    )
                })
                .collect();
            if lane_count == 1 {
                serial = signature;
            } else {
                assert!(
                signature == serial,
                "{merge_policy:?}, split {output_split_depth:?}: {lane_count} lanes differ from one lane"
            );
            }
        }
    }
}

#[test]
fn isometric_product_matches_the_sequential_dense_reference() {
    let case = case(real);
    let mut random = ChaCha8Rng::seed_from_u64(0x186);
    let left = householder::<f64>(&case.selection[..2], &mut random);
    let right = householder::<f64>(&case.selection[2..], &mut random);
    let factors = [
        (&left, &case.selection[..2]),
        (&right, &case.selection[2..]),
    ];
    let partial = dense_reference(&left, &case.state, &case.selection[..2]);
    let partial = TreeTN::from_tensors(vec![partial], vec![0]).unwrap();
    let expected = dense_reference(&right, &partial, &case.selection[2..]);
    let scale = expected.norm().unwrap();
    let result = schedule_merge_refine_product(
        &case.preimage,
        &0,
        &factors,
        &case.selection,
        &UNITARY,
        ReconstructionTolerance {
            rtol: 0.3,
            atol: 0.0,
        },
        &options(OperatorApplication::isometric(ApplyOptions::fit(), 0.5)),
        &mut CpuEngine::serial(),
    )
    .unwrap();
    let report = result.report();
    assert!(report.error_bound <= 0.5 * report.absolute_tolerance);
    let error = dense_result(&result, &case.state)
        .sub(&expected)
        .unwrap()
        .norm()
        .unwrap();
    // The pass errors add for isometries, so their sum bounds the true error.
    assert!(
        error <= report.error_bound + 1e-12 * scale,
        "true error {error:e} above the summed pass errors {:e}",
        report.error_bound
    );
}

#[test]
fn isometric_application_rejects_invalid_options_before_application() {
    let case = case(real);
    let fit = || ApplyOptions::fit();
    let cases = [
        (
            UNITARY,
            OperatorApplication::isometric(ApplyOptions::zipup(), 0.5),
            "ApplyOptions::fit()",
        ),
        (
            SubsetOperatorOptions { unitary: false },
            OperatorApplication::isometric(fit(), 0.5),
            "unitary = true",
        ),
        (
            UNITARY,
            OperatorApplication::isometric(fit(), 0.0),
            "(0, 1]",
        ),
        (
            UNITARY,
            OperatorApplication::isometric(fit(), 1.5),
            "(0, 1]",
        ),
        (
            UNITARY,
            OperatorApplication::isometric(fit(), f64::NAN),
            "(0, 1]",
        ),
        (
            UNITARY,
            OperatorApplication::isometric_with_defect(fit(), 0.5, -1e-12),
            "nonnegative defect",
        ),
        (
            UNITARY,
            OperatorApplication::isometric_with_defect(fit(), 0.5, f64::NAN),
            "nonnegative defect",
        ),
        (
            UNITARY,
            OperatorApplication::isometric_with_defect(fit(), 0.5, f64::INFINITY),
            "nonnegative defect",
        ),
    ];
    for (subset, application, needle) in cases {
        let error = schedule(&case, 1e-3, subset, application).unwrap_err();
        assert!(
            matches!(&error, PartitionedTreeTNError::InvalidOptions { reason, .. }
                if reason.contains(needle)),
            "expected {needle:?}: {error}"
        );
    }

    // Truncation settings that the fit would reject are rejected up front,
    // although the retries rewrite the start cap and the SVD policy.
    let truncations = [
        fit().with_max_bond_dim(0),
        fit().with_initial_max_bond_dim(0),
        fit().with_svd_policy(SvdTruncationPolicy::new(f64::NAN)),
        fit().with_svd_policy(SvdTruncationPolicy::new(-1.0)),
    ];
    for apply in truncations {
        let error = schedule(
            &case,
            1e-3,
            UNITARY,
            OperatorApplication::isometric(apply.clone(), 0.5),
        )
        .unwrap_err();
        assert!(
            matches!(&error, PartitionedTreeTNError::TreeTN { .. }),
            "{apply:?}: {error}"
        );
    }

    // The product scheduler checks the same assertion.
    let mut random = ChaCha8Rng::seed_from_u64(0x187);
    let left = householder::<f64>(&case.selection[..2], &mut random);
    let right = householder::<f64>(&case.selection[2..], &mut random);
    let factors = [
        (&left, &case.selection[..2]),
        (&right, &case.selection[2..]),
    ];
    let error = schedule_merge_refine_product(
        &case.preimage,
        &0,
        &factors,
        &case.selection,
        &SubsetOperatorOptions { unitary: false },
        ReconstructionTolerance {
            rtol: 1e-3,
            atol: 0.0,
        },
        &options(OperatorApplication::isometric(fit(), 0.5)),
        &mut CpuEngine::serial(),
    )
    .unwrap_err();
    assert!(
        matches!(&error, PartitionedTreeTNError::InvalidOptions { reason, .. }
            if reason.contains("unitary = true")),
        "{error}"
    );
}

#[test]
fn a_budget_below_the_measurement_floor_is_refused() {
    let case = case(real);
    // The overlap cannot resolve errors below about sqrt(eps) ||x||, so a
    // 1e-12 relative budget is never met, even by an untruncated fit.
    let error = schedule(
        &case,
        1e-12,
        UNITARY,
        OperatorApplication::isometric(ApplyOptions::fit(), 1.0),
    )
    .unwrap_err();
    assert!(
        matches!(
            error,
            PartitionedTreeTNError::IsometricBudgetUnreachable {
                residual,
                budget,
                attempts: 7,
                ..
            } if residual > budget
        ),
        "{error}"
    );
}

#[test]
fn a_zero_leaf_with_a_large_budget_is_applied() {
    // Without an SVD policy the default relative threshold is
    // budget / ||x|| / sqrt(edges). For a zero leaf and a budget of a few
    // units it overflowed to infinity, which the fit rejected.
    let base = case(real);
    let zero = base.state.scale(AnyScalar::new_real(0.0)).unwrap();
    let patch = |value| {
        SubDomainTreeTN::new(
            zero.clone(),
            Projector::from_pairs([(base.selection[0].clone(), value)]).unwrap(),
        )
        .unwrap()
    };
    let patches = PartitionedTreeTN::from_subdomains(vec![patch(0), patch(1)]).unwrap();
    let preimage =
        ReconstructionTarget::from_partition(&patches, &mut CpuEngine::serial()).unwrap();
    let result = schedule_merge_refine(
        &preimage,
        &0,
        &base.operator,
        &base.selection,
        &UNITARY,
        ReconstructionTolerance {
            rtol: 0.0,
            atol: 10.0,
        },
        &options(OperatorApplication::isometric(ApplyOptions::fit(), 1.0)),
        &mut CpuEngine::serial(),
    )
    .unwrap();
    let report = result.report();
    assert_eq!(report.applied_operator_count, 2);
    assert_eq!(report.error_bound, 0.0);
    assert_eq!(dense_result(&result, &base.state).norm().unwrap(), 0.0);
}

/// Fit options that keep the whole spectrum, so every fit is the exact image
/// up to roundoff.
pub(crate) fn untruncated_fit() -> ApplyOptions<usize> {
    ApplyOptions::fit()
        .with_initial_max_bond_dim(64)
        .with_svd_policy(SvdTruncationPolicy::new(0.0))
}

/// The norms `||x_l||` of the two input leaves of [`case`].
pub(crate) fn leaf_norms(case: &Case) -> [f64; 2] {
    [0, 1].map(|value| {
        SubDomainTreeTN::new(
            case.state.clone(),
            Projector::from_pairs([(case.selection[0].clone(), value)]).unwrap(),
        )
        .unwrap()
        .data()
        .to_dense()
        .unwrap()
        .norm()
        .unwrap()
    })
}

pub(crate) fn assert_close(actual: f64, expected: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= 1e-9 * expected,
        "{what}: {actual:e}, expected {expected:e}"
    );
}

/// Scale of the deliberately defective reflections, and their isometry
/// defect `||(c H)^H (c H) - I||_2 = c^2 - 1`.
pub(crate) const SCALE: f64 = 1.01;
pub(crate) const DEFECT: f64 = SCALE * SCALE - 1.0;

#[test]
fn a_zero_defect_gives_the_isometric_numbers() {
    let case = case(real);
    let mut random = ChaCha8Rng::seed_from_u64(0x188);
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
    let run = |application: OperatorApplication<usize>| {
        let options = options(application);
        let single = schedule_merge_refine(
            &case.preimage,
            &0,
            &case.operator,
            &case.selection,
            &UNITARY,
            tolerance,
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
            tolerance,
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
    let plain = run(OperatorApplication::isometric(ApplyOptions::fit(), 0.5));
    let explicit = run(OperatorApplication::isometric_with_defect(
        ApplyOptions::fit(),
        0.5,
        0.0,
    ));
    assert!(plain == explicit, "defect 0 changed the isometric result");
}

#[test]
fn a_scaled_operator_is_charged_its_defect_term() {
    let case = case(real);
    let mut random = ChaCha8Rng::seed_from_u64(0x189);
    let operator = scaled_householder::<f64>(&case.selection, &mut random, SCALE);
    let expected = dense_reference(&operator, &case.state, &case.selection);
    let run = |defect| {
        schedule_merge_refine(
            &case.preimage,
            &0,
            &operator,
            &case.selection,
            &UNITARY,
            ReconstructionTolerance {
                rtol: 0.9,
                atol: 0.0,
            },
            &options(OperatorApplication::isometric_with_defect(
                untruncated_fit(),
                1.0,
                defect,
            )),
            &mut CpuEngine::serial(),
        )
        .unwrap()
    };

    // The fit is exact, so `m^2 = ||A x - y||^2 + (1 - c^2) ||x||^2` is
    // negative and clamped: without a defect only the roundoff is charged.
    let blind = run(0.0);
    let blind_bound = blind.report().application_error_bound.unwrap();
    assert!(
        blind_bound <= 1e-6 * expected.norm().unwrap(),
        "{blind_bound:e}"
    );

    // With the defect, each leaf is charged sqrt(m^2 + defect ||x_l||^2),
    // here sqrt(defect) ||x_l|| up to the roundoff term.
    let charged = run(DEFECT);
    let report = charged.report();
    let [x0, x1] = leaf_norms(&case);
    let formula = DEFECT.sqrt() * (x0 + x1);
    assert_close(
        report.application_error_bound.unwrap(),
        formula,
        "single-operator application error",
    );
    assert_eq!(report.error_bound, report.application_error_bound.unwrap());
    let error = dense_result(&charged, &case.state)
        .sub(&expected)
        .unwrap()
        .norm()
        .unwrap();
    assert!(error <= report.error_bound, "{error:e}");
}

#[test]
fn a_product_of_defective_factors_follows_the_conservative_recurrence() {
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
        ReconstructionTolerance {
            rtol: 0.9,
            atol: 0.0,
        },
        &options(OperatorApplication::isometric_with_defect(
            untruncated_fit(),
            1.0,
            DEFECT,
        )),
        &mut CpuEngine::serial(),
    )
    .unwrap();
    let report = result.report();

    // Exact fits: pass 1 is charged e1 = sqrt(defect) ||x_l|| and pass 2,
    // whose input A_1 x_l has norm c ||x_l||, e2 = sqrt(defect) c ||x_l||.
    // The second factor amplifies e1 by sqrt(1 + defect) = c, so each leaf
    // is charged c e1 + e2 = 2 c sqrt(defect) ||x_l||.
    let [x0, x1] = leaf_norms(&case);
    let formula = 2.0 * SCALE * DEFECT.sqrt() * (x0 + x1);
    assert_close(
        report.application_error_bound.unwrap(),
        formula,
        "product application error",
    );
    let error = dense_result(&result, &case.state)
        .sub(&expected)
        .unwrap()
        .norm()
        .unwrap();
    assert!(error <= report.error_bound, "{error:e}");
}

#[test]
fn a_contractive_operator_with_default_fits_stays_within_its_charge() {
    // A contraction `c H` with `c < 1` has `defect = 1 - c^2`. Its measured
    // `m^2 = ||A x - y||^2 + (1 - c^2) ||x||^2` is not clamped, so each leaf
    // is charged at least `sqrt(2 defect) ||x_l||`. The default fit threshold
    // is derived from what the defect term leaves of the budget.
    const CONTRACTION: f64 = 0.995;
    let defect = 1.0 - CONTRACTION * CONTRACTION;
    let case = case(real);
    let [x0, x1] = leaf_norms(&case);
    let tolerance = ReconstructionTolerance {
        rtol: 0.9,
        atol: 0.0,
    };
    let application =
        || OperatorApplication::isometric_with_defect(ApplyOptions::fit(), 1.0, defect);

    let mut random = ChaCha8Rng::seed_from_u64(0x18b);
    let operator = scaled_householder::<f64>(&case.selection, &mut random, CONTRACTION);
    let expected = dense_reference(&operator, &case.state, &case.selection);
    let single = schedule_merge_refine(
        &case.preimage,
        &0,
        &operator,
        &case.selection,
        &UNITARY,
        tolerance,
        &options(application()),
        &mut CpuEngine::serial(),
    )
    .unwrap();
    let report = single.report();
    let charged = report.application_error_bound.unwrap();
    assert!(
        charged >= (2.0 * defect).sqrt() * (x0 + x1) * (1.0 - 1e-9),
        "{charged:e}"
    );
    let error = dense_result(&single, &case.state)
        .sub(&expected)
        .unwrap()
        .norm()
        .unwrap();
    assert!(error <= report.error_bound, "{error:e}");

    let left = scaled_householder::<f64>(&case.selection[..2], &mut random, CONTRACTION);
    let right = scaled_householder::<f64>(&case.selection[2..], &mut random, CONTRACTION);
    let factors = [
        (&left, &case.selection[..2]),
        (&right, &case.selection[2..]),
    ];
    let partial = dense_reference(&left, &case.state, &case.selection[..2]);
    let partial = TreeTN::from_tensors(vec![partial], vec![0]).unwrap();
    let expected = dense_reference(&right, &partial, &case.selection[2..]);
    let product = schedule_merge_refine_product(
        &case.preimage,
        &0,
        &factors,
        &case.selection,
        &UNITARY,
        tolerance,
        &options(application()),
        &mut CpuEngine::serial(),
    )
    .unwrap();
    let report = product.report();
    let error = dense_result(&product, &case.state)
        .sub(&expected)
        .unwrap()
        .norm()
        .unwrap();
    assert!(error <= report.error_bound, "{error:e}");
}

#[test]
fn a_defect_term_above_the_budget_is_refused_before_any_fit() {
    let case = case(real);
    // sqrt(100) ||x_l|| exceeds every leaf budget at rtol 0.5.
    let error = schedule(
        &case,
        0.5,
        UNITARY,
        OperatorApplication::isometric_with_defect(ApplyOptions::fit(), 1.0, 100.0),
    )
    .unwrap_err();
    assert!(
        matches!(
            error,
            PartitionedTreeTNError::IsometricBudgetUnreachable {
                residual,
                budget,
                attempts: 0,
                ..
            } if residual > budget
        ),
        "{error}"
    );
    // The serial schedule refuses the first leaf, charged its defect term alone.
    let PartitionedTreeTNError::IsometricBudgetUnreachable { residual, .. } = error else {
        unreachable!()
    };
    assert_close(
        residual,
        100.0_f64.sqrt() * leaf_norms(&case)[0],
        "defect term",
    );
}
