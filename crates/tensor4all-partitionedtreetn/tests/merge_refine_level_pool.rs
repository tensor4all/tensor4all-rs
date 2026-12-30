//! The level-wide sibling-pair pool of `schedule_merge_refine_on_lanes`
//! (tensor4all-meta#184 Stage 2).
//!
//! Under `MergePolicy::Tolerance`, a level whose regions need no adaptive probe
//! is merged on all lanes at once. The pool must reproduce the serial schedule
//! bit for bit, for every `output_split_depth` and lane count, and the result
//! must stay within its bound of the dense product.

use std::num::NonZeroUsize;

use hataori_tenferro::TenferroLanes;
use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use tensor4all_core::{AnyScalar, DynIndex, IdxTensor, TensorElement};
use tensor4all_partitionedtreetn::{
    reconstruction::{
        schedule_merge_refine, schedule_merge_refine_on_lanes, CoordinateGroup, MergePolicy,
        MergeRefineOptions, MergeRefineResult, ReconstructionTarget, ReconstructionTolerance,
        SubsetOperatorOptions,
    },
    PartitionedTreeTN, Projector, SubDomainTreeTN, TreeTN,
};
use tensor4all_tensorbackend::CpuEngine;
use tensor4all_treetn::LinearOperator;

use crate::subset_operator_exact::{complex, dense_reference, random_operator, random_tree, real};

mod heavy_slow;

/// An eight-site chain of bond 3, a random bond-2 operator on its first six
/// sites, two interleaved three-bit coordinate groups, and sixteen input
/// leaves split on the first two bits of each group.
struct Case {
    state: TreeTN<IdxTensor, usize>,
    preimage: ReconstructionTarget,
    operator: LinearOperator<IdxTensor, usize>,
    selection: Vec<DynIndex>,
    groups: Vec<CoordinateGroup>,
}

fn case<T: TensorElement>(entry: fn(&mut ChaCha8Rng) -> T) -> Case {
    let mut random = ChaCha8Rng::seed_from_u64(0x1842);
    let sites: Vec<Vec<DynIndex>> = (0..8).map(|_| vec![DynIndex::new_dyn(2)]).collect();
    let edges: Vec<(usize, usize)> = (1..8).map(|node| (node - 1, node)).collect();
    let state = random_tree(&sites, &edges, entry, &mut random);
    let selection: Vec<DynIndex> = sites[..6].iter().map(|site| site[0].clone()).collect();
    let operator = random_operator(&selection, entry, &mut random);
    let groups = vec![
        CoordinateGroup::new(vec![
            selection[0].clone(),
            selection[2].clone(),
            selection[4].clone(),
        ]),
        CoordinateGroup::new(vec![
            selection[1].clone(),
            selection[3].clone(),
            selection[5].clone(),
        ]),
    ];
    let full = SubDomainTreeTN::from_treetn(state.clone()).unwrap();
    let leaves = (0..16)
        .map(|bits: usize| {
            let projector = Projector::from_pairs(
                [0, 2, 1, 3]
                    .into_iter()
                    .zip([bits >> 3 & 1, bits >> 2 & 1, bits >> 1 & 1, bits & 1])
                    .map(|(site, value)| (selection[site].clone(), value)),
            )
            .unwrap();
            full.project(&projector)
                .unwrap()
                .expect("a random state has every prefix")
        })
        .collect();
    let preimage = ReconstructionTarget::from_partition(
        &PartitionedTreeTN::from_subdomains(leaves).unwrap(),
        &mut CpuEngine::serial(),
    )
    .unwrap();
    Case {
        state,
        preimage,
        operator,
        selection,
        groups,
    }
}

/// A smaller six-site chain, four selected sites in two two-bit groups, and
/// four input leaves split on the first bit of each group; the default-suite
/// witness of the pool's bit-for-bit parity (#1977).
fn small_case<T: TensorElement>(entry: fn(&mut ChaCha8Rng) -> T) -> Case {
    let mut random = ChaCha8Rng::seed_from_u64(0x1843);
    let sites: Vec<Vec<DynIndex>> = (0..6).map(|_| vec![DynIndex::new_dyn(2)]).collect();
    let edges: Vec<(usize, usize)> = (1..6).map(|node| (node - 1, node)).collect();
    let state = random_tree(&sites, &edges, entry, &mut random);
    let selection: Vec<DynIndex> = sites[..4].iter().map(|site| site[0].clone()).collect();
    let operator = random_operator(&selection, entry, &mut random);
    let groups = vec![
        CoordinateGroup::new(vec![selection[0].clone(), selection[2].clone()]),
        CoordinateGroup::new(vec![selection[1].clone(), selection[3].clone()]),
    ];
    let full = SubDomainTreeTN::from_treetn(state.clone()).unwrap();
    let leaves = (0..4)
        .map(|bits: usize| {
            let projector = Projector::from_pairs(
                [0, 1]
                    .into_iter()
                    .zip([bits >> 1 & 1, bits & 1])
                    .map(|(site, value)| (selection[site].clone(), value)),
            )
            .unwrap();
            full.project(&projector)
                .unwrap()
                .expect("a random state has every prefix")
        })
        .collect();
    let preimage = ReconstructionTarget::from_partition(
        &PartitionedTreeTN::from_subdomains(leaves).unwrap(),
        &mut CpuEngine::serial(),
    )
    .unwrap();
    Case {
        state,
        preimage,
        operator,
        selection,
        groups,
    }
}

fn dense_result(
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

fn dense_bits(tensor: &IdxTensor) -> Vec<u64> {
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

/// Everything the schedule reports, with floating-point fields as bits, and the
/// regions' terms as dense bits in region order.
fn signature(result: &MergeRefineResult<usize>) -> (String, Vec<u64>, Vec<Vec<u64>>) {
    let report = result.report();
    let floats = [
        report.reference_scale,
        report.absolute_tolerance,
        report.error_bound,
        report.dropped_error,
    ]
    .into_iter()
    .map(f64::to_bits)
    .chain(report.application_error_bound.map(f64::to_bits))
    .collect();
    let terms = result
        .regions()
        .flat_map(|(_, terms)| terms.iter())
        .map(|term| dense_bits(&term.data().to_dense().unwrap()))
        .collect();
    (format!("{report:?}"), floats, terms)
}

fn pool_matches_serial(case: &Case, split_depths: &[Option<usize>]) {
    let expected = dense_reference(&case.operator, &case.state, &case.selection);
    let scale = expected.norm().unwrap();
    let tolerance = ReconstructionTolerance {
        rtol: 1e-3,
        atol: 0.0,
    };
    let mut saw_compression = false;
    for &split_depth in split_depths {
        let options = MergeRefineOptions {
            merge_policy: MergePolicy::Tolerance,
            coordinate_groups: Some(case.groups.clone()),
            output_split_depth: split_depth,
            ..Default::default()
        };
        let serial = schedule_merge_refine(
            &case.preimage,
            &0,
            &case.operator,
            &case.selection,
            &SubsetOperatorOptions::default(),
            tolerance,
            &options,
            &mut CpuEngine::serial(),
        )
        .unwrap();
        let report = serial.report();
        assert!(report.error_bound <= report.absolute_tolerance);
        saw_compression |= report.compressions > 0;
        let error = dense_result(&serial, &case.state)
            .sub(&expected)
            .unwrap()
            .norm()
            .unwrap();
        assert!(
            error <= report.error_bound + 1e-12 * scale,
            "split {split_depth:?}: error {error:e} above the bound {:e}",
            report.error_bound
        );
        let expected_signature = signature(&serial);

        for (lane_count, limit) in [(1, None), (2, None), (4, None), (4, Some(2))] {
            let mut lanes =
                TenferroLanes::new((0..lane_count).map(|_| CpuEngine::serial()).collect()).unwrap();
            let options = MergeRefineOptions {
                max_parallel_leaf_applications: limit.and_then(NonZeroUsize::new),
                ..options.clone()
            };
            let pooled = schedule_merge_refine_on_lanes(
                &mut lanes,
                &case.preimage,
                &0,
                &case.operator,
                &case.selection,
                &SubsetOperatorOptions::default(),
                tolerance,
                &options,
            )
            .unwrap();
            assert!(
                signature(&pooled) == expected_signature,
                "split {split_depth:?}, {lane_count} lanes, limit {limit:?}: differs from serial"
            );
        }
    }
    assert!(
        saw_compression,
        "the tolerance must compress some merges, or the pool's residual accounting is not exercised"
    );
}

#[test]
fn small_level_pool_matches_the_serial_schedule_real() {
    pool_matches_serial(&small_case(real), &[None, Some(0), Some(1), Some(2)]);
}

#[test]
fn small_level_pool_matches_the_serial_schedule_complex() {
    pool_matches_serial(&small_case(complex), &[None, Some(0), Some(1), Some(2)]);
}
