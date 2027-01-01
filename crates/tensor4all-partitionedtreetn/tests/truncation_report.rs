//! The reports of a patch truncation and of an adaptive partition truncation:
//! which patches the bond cap cut, and by how much (#1937).

use hataori_tenferro::TenferroLanes;
use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tensor4all_core::{DiscardedNorm, DynIndex, IdxTensor, SvdTruncationPolicy, TensorElement};
use tensor4all_partitionedtreetn::{
    patch_distances_borrowed, truncate_adaptive_with_budget_sites_on_lanes,
    truncate_adaptive_with_budget_sites_on_session, truncate_adaptive_with_report_on_lanes,
    truncate_adaptive_with_report_on_session, BudgetAllocation, KeySet, PartitionTruncationReport,
    PartitionedTreeTN, PartitionedTreeTNError, Projector, SubDomainTreeTN,
};
use tensor4all_tensorbackend::explicit::Session;
use tensor4all_treetn::{TreeTN, TruncationOptions};

const DIM: usize = 4;
/// Singular values of the patches: the cap of two cuts the first one, the second
/// one has the exact rank two, and the third one is negligible.
const SINGULAR_VALUES: [[f64; DIM]; 3] = [
    [1.0, 0.5, 0.1, 1e-4],
    [2.0, 1.0, 0.0, 0.0],
    [1e-6, 0.0, 0.0, 0.0],
];
const CAP: usize = 2;
/// Between the squares of 1e-4 and 0.1, relative to every squared norm here.
const CUTOFF: f64 = 1e-5;

/// Run `body` on a session of its own; no session is open outside of it, so the
/// checks around it may use the process-global engine.
fn on_session<R>(body: impl FnOnce(&mut Session<'_>) -> R) -> R {
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    body(&mut session)
}

/// `[patch, row, bond] -- [bond, column]`: in patch `p` the matrix over (row,
/// column) is diagonal with the singular values of the patch.
fn partition<T: TensorElement>(
    scalar: fn(f64, usize) -> T,
) -> (DynIndex, PartitionedTreeTN<usize>) {
    let patch_site = DynIndex::new_dyn(SINGULAR_VALUES.len());
    let (row, column) = (DynIndex::new_dyn(DIM), DynIndex::new_dyn(DIM));
    let patches = SINGULAR_VALUES
        .iter()
        .enumerate()
        .map(|(coordinate, singular_values)| {
            let bond = DynIndex::new_dyn(DIM);
            let patch_count = SINGULAR_VALUES.len();
            let left = (0..patch_count * DIM * DIM)
                .map(|flat| {
                    let matrix_entry = flat / patch_count;
                    let on_diagonal = matrix_entry % (DIM + 1) == 0;
                    scalar(if on_diagonal { 1.0 } else { 0.0 }, 0)
                })
                .collect();
            let mut right = vec![scalar(0.0, 0); DIM * DIM];
            for (k, &value) in singular_values.iter().enumerate() {
                right[k * (DIM + 1)] = scalar(value, k);
            }
            let left_indices = vec![patch_site.clone(), row.clone(), bond.clone()];
            let left = IdxTensor::from_dense(left_indices, left).unwrap();
            let right = IdxTensor::from_dense(vec![bond, column.clone()], right).unwrap();
            let tree = TreeTN::from_tensors(vec![left, right], vec![0, 1]).unwrap();
            let projector = Projector::from_pairs([(patch_site.clone(), coordinate)]).unwrap();
            SubDomainTreeTN::new(tree, projector).unwrap()
        })
        .collect();
    let partition = PartitionedTreeTN::from_subdomains(patches).unwrap();
    (patch_site, partition)
}

fn node_values<T: TensorElement>(patch: &SubDomainTreeTN<usize>) -> [Vec<T>; 2] {
    [0, 1].map(|node| {
        let tree = patch.data();
        let tensor = tree.tensor(tree.node_index(&node).unwrap()).unwrap();
        tensor.to_vec::<T>().unwrap()
    })
}

fn assert_same_partition<T: TensorElement + PartialEq + std::fmt::Debug>(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
) {
    assert_eq!(actual.len(), expected.len());
    for (projector, patch) in expected.iter() {
        let actual = actual.get(projector).unwrap();
        assert_eq!(node_values::<T>(actual), node_values::<T>(patch));
    }
}

/// The records follow the patch coordinate, bound the error of every patch, and
/// attribute to the cap only what the cap cut.
fn assert_report(
    report: &PartitionTruncationReport<usize>,
    exact: &PartitionedTreeTN<usize>,
    truncated: &PartitionedTreeTN<usize>,
    patch_site: &DynIndex,
    negligible_patch_is_dropped: bool,
) {
    // The first patch loses 1e-4 to the cutoff and 0.1 to the cap.
    let expected = [
        (0.1_f64.hypot(1e-4), 0.1),
        (0.0, 0.0),
        (
            if negligible_patch_is_dropped {
                1e-6
            } else {
                0.0
            },
            0.0,
        ),
    ];
    let distances =
        patch_distances_borrowed(exact.iter(), truncated.iter(), KeySet::Union).unwrap();
    assert_eq!(report.patches.len(), expected.len());
    for (coordinate, (record, (total, by_max_bond_dim))) in
        report.patches.iter().zip(expected).enumerate()
    {
        let projector = Projector::from_pairs([(patch_site.clone(), coordinate)]).unwrap();
        assert_eq!(record.projector, projector);
        let norm = SINGULAR_VALUES[coordinate]
            .iter()
            .fold(0.0, |norm: f64, &value| norm.hypot(value));
        assert!((record.input_norm - norm).abs() < 1e-13 * norm);

        let bound = record.error_bound();
        assert!(
            (bound.total - total).abs() < 1e-13
                && (bound.by_max_bond_dim - by_max_bond_dim).abs() < 1e-13,
            "patch {coordinate}: {bound:?}"
        );
        assert_eq!(bound.by_max_bond_dim > 0.0, coordinate == 0);
        let relative = record.relative_error_bound();
        assert!((relative.total * norm - bound.total).abs() < 1e-13);
        let (_, distance) = distances
            .iter()
            .find(|(candidate, _)| *candidate == projector)
            .unwrap();
        assert!(
            (bound.total - distance).abs() < 1e-12,
            "patch {coordinate}: bound {bound:?}, distance {distance}"
        );
    }
    assert_eq!(
        report.patches[2].truncation.is_none(),
        negligible_patch_is_dropped
    );

    // Disjoint patches: the squares add up over the partition.
    let total = expected[0].0.hypot(expected[2].0);
    let input_norm = 6.260_000_010_001_f64.sqrt();
    let bound = report.error_bound();
    assert!((bound.total - total).abs() < 1e-13);
    assert!((bound.by_max_bond_dim - 0.1).abs() < 1e-13);
    let relative = report.relative_error_bound();
    assert!((relative.total - total / input_norm).abs() < 1e-13);
}

fn assert_adaptive_truncation_reports<T>(scalar: fn(f64, usize) -> T)
where
    T: TensorElement + PartialEq + std::fmt::Debug,
{
    let (patch_site, exact) = partition(scalar);
    let sites = std::slice::from_ref(&patch_site);
    // An empty list of item sites puts all patches into one lane item.
    let no_sites: &[DynIndex] = &[];
    // With a budget of its own the negligible patch is kept.
    let cases = [
        (BudgetAllocation::Volume, None, true),
        (BudgetAllocation::Volume, Some(sites), false),
        (BudgetAllocation::Norm, None, false),
    ];
    for (allocation, budget_sites, dropped) in cases {
        let plain = on_session(|session| {
            truncate_adaptive_with_budget_sites_on_session(
                session,
                &exact,
                &0,
                CUTOFF,
                allocation,
                Some(CAP),
                budget_sites,
            )
        })
        .unwrap();
        let (truncated, report) = on_session(|session| {
            truncate_adaptive_with_report_on_session(
                session,
                &exact,
                &0,
                CUTOFF,
                allocation,
                Some(CAP),
                budget_sites,
            )
        })
        .unwrap();
        assert_same_partition::<T>(&truncated, &plain);
        assert_report(&report, &exact, &truncated, &patch_site, dropped);

        for lane_count in 1..=3 {
            let engines = (0..lane_count).map(|_| CpuEngine::serial()).collect();
            let mut lanes = TenferroLanes::new(engines).unwrap();
            for item_sites in [None, Some(sites), Some(no_sites)] {
                let plain_on_lanes = truncate_adaptive_with_budget_sites_on_lanes(
                    &mut lanes,
                    &exact,
                    &0,
                    CUTOFF,
                    allocation,
                    Some(CAP),
                    item_sites,
                    budget_sites,
                )
                .unwrap();
                let (on_lanes, lanes_report) = truncate_adaptive_with_report_on_lanes(
                    &mut lanes,
                    &exact,
                    &0,
                    CUTOFF,
                    allocation,
                    Some(CAP),
                    item_sites,
                    budget_sites,
                )
                .unwrap();
                assert_same_partition::<T>(&on_lanes, &plain_on_lanes);
                assert_eq!(lanes_report, report, "{lane_count} lanes");
            }
        }
    }
}

#[test]
fn adaptive_truncation_reports_the_patch_that_the_cap_cut() {
    assert_adaptive_truncation_reports::<f64>(|value, _| value);
    assert_adaptive_truncation_reports::<Complex64>(|value, k| {
        Complex64::from_polar(value, 0.7 * k as f64)
    });
}

#[test]
fn a_patch_truncation_with_a_report_stores_the_same_patch() {
    let (patch_site, exact) = partition::<f64>(|value, _| value);
    let options = TruncationOptions::default()
        .with_svd_policy(SvdTruncationPolicy::new(1e-2))
        .with_max_bond_dim(CAP);
    for patch in exact.values() {
        let mut plain = patch.clone();
        plain.truncate(&0, options).unwrap();
        let mut reported = patch.clone();
        let report = reported.truncate_with_report(&0, options).unwrap();
        assert_eq!(node_values::<f64>(&reported), node_values::<f64>(&plain));

        let mut plain = patch.clone();
        on_session(|session| plain.truncate_on_session(&0, options, session)).unwrap();
        let mut reported = patch.clone();
        let session_report =
            on_session(|session| reported.truncate_with_report_on_session(&0, options, session))
                .unwrap();
        assert_eq!(node_values::<f64>(&reported), node_values::<f64>(&plain));

        // The cap cuts 0.1 from the first patch and nothing from the others.
        let is_first = patch.projector().get(&patch_site) == Some(0);
        let cut = if is_first { 0.1 } else { 0.0 };
        for report in [report, session_report] {
            assert!((report.error_bound().by_max_bond_dim - cut).abs() < 1e-14);
        }
    }
}

#[test]
fn an_empty_partition_has_an_empty_report() {
    let empty = PartitionedTreeTN::<usize>::new();
    for allocation in [BudgetAllocation::Volume, BudgetAllocation::Norm] {
        let (truncated, report) = on_session(|session| {
            truncate_adaptive_with_report_on_session(
                session,
                &empty,
                &0,
                CUTOFF,
                allocation,
                Some(CAP),
                None,
            )
        })
        .unwrap();
        assert!(truncated.is_empty());
        assert!(report.patches.is_empty());
        assert_eq!(report.error_bound(), DiscardedNorm::default());
        assert_eq!(report.relative_error_bound(), DiscardedNorm::default());
    }
}

/// The norm of an implicit identity depends on site dimensions that the patch
/// does not store, so a report would be wrong.
#[test]
fn an_implicit_identity_patch_refuses_a_report() {
    let (site, bond) = (DynIndex::new_dyn(2), DynIndex::new_dyn(1));
    let explicit = IdxTensor::from_dense(vec![site, bond.clone()], vec![3.0_f64, 4.0]).unwrap();
    let implicit = IdxTensor::from_dense(vec![bond], vec![1.0_f64]).unwrap();
    let tree = TreeTN::from_tensors(vec![explicit, implicit], vec![0usize, 1]).unwrap();
    let mut patch =
        SubDomainTreeTN::with_implicit_identity_nodes(tree, Projector::new(), [1]).unwrap();
    let partition = PartitionedTreeTN::from_subdomain(patch.clone()).unwrap();

    let options = TruncationOptions::default();
    let eager = patch.truncate_with_report(&0, options).map(drop);
    let session =
        on_session(|session| patch.truncate_with_report_on_session(&0, options, session)).map(drop);
    let adaptive = on_session(|session| {
        truncate_adaptive_with_report_on_session(
            session,
            &partition,
            &0,
            0.0,
            BudgetAllocation::Norm,
            None,
            None,
        )
    })
    .map(drop);
    for result in [eager, session, adaptive] {
        assert!(matches!(
            result,
            Err(PartitionedTreeTNError::ImplicitIdentityUnsupported { .. })
        ));
    }
}

/// A patch whose norm is ~1e-170 has `norm_squared == 0.0` in f64. Taking
/// `input_norm` from `TruncationReport::input_norm` keeps the relative error
/// bounds finite and accurate for swept patches instead of returning `inf`/`NaN`.
#[test]
fn tiny_patch_relative_bounds_stay_finite() {
    let scale = 1e-170_f64;
    let (s0, s1, bond) = (
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
    );
    let left = IdxTensor::from_dense(vec![s0, bond.clone()], vec![1.0, 0.0, 0.0, 1.0]).unwrap();
    let right =
        IdxTensor::from_dense(vec![bond, s1], vec![4.0 * scale, 0.0, 0.0, 3.0 * scale]).unwrap();
    let tree = TreeTN::from_tensors(vec![left, right], vec![0usize, 1]).unwrap();
    let patch = SubDomainTreeTN::from_treetn(tree).unwrap();
    assert_eq!(patch.norm_squared().unwrap(), 0.0);
    let partition = PartitionedTreeTN::from_subdomain(patch).unwrap();

    // Swept under Norm: `report.input_norm` recovers 5e-170 without squaring.
    let (_, session_report) = on_session(|session| {
        truncate_adaptive_with_report_on_session(
            session,
            &partition,
            &0,
            0.0,
            BudgetAllocation::Norm,
            Some(1),
            None,
        )
    })
    .unwrap();
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial()]).unwrap();
    let (_, lanes_report) = truncate_adaptive_with_report_on_lanes(
        &mut lanes,
        &partition,
        &0,
        0.0,
        BudgetAllocation::Norm,
        Some(1),
        None,
        None,
    )
    .unwrap();
    for report in [session_report, lanes_report] {
        let record = &report.patches[0];
        assert!(
            (record.input_norm - 5.0 * scale).abs() <= 1e-13 * (5.0 * scale),
            "input_norm = {:e}",
            record.input_norm
        );
        let patch_rel = record.relative_error_bound();
        let total_rel = report.relative_error_bound();
        for rel in [patch_rel, total_rel] {
            assert!(
                rel.total.is_finite() && rel.by_max_bond_dim.is_finite(),
                "{rel:?}"
            );
            assert!((rel.total - 0.6).abs() < 1e-13, "{rel:?}");
            // `with_squared_values()` underflows both squares to `0.0`, so the
            // policy itself already keeps rank 1 before `max_bond_dim` applies.
            assert_eq!(rel.by_max_bond_dim, 0.0, "{rel:?}");
        }
    }

    // Under Volume, the squared norm underflows to 0.0 so the existing
    // keep/drop decision still drops the patch, while the report records its
    // true unsquared norm (5e-170) instead of 0.0.
    let (dropped_session, vol_session) = on_session(|session| {
        truncate_adaptive_with_report_on_session(
            session,
            &partition,
            &0,
            0.0,
            BudgetAllocation::Volume,
            Some(1),
            None,
        )
    })
    .unwrap();
    let (dropped_lanes, vol_lanes) = truncate_adaptive_with_report_on_lanes(
        &mut lanes,
        &partition,
        &0,
        0.0,
        BudgetAllocation::Volume,
        Some(1),
        None,
        None,
    )
    .unwrap();
    assert!(dropped_session.is_empty());
    assert!(dropped_lanes.is_empty());
    for vol_report in [vol_session, vol_lanes] {
        assert!(
            (vol_report.patches[0].input_norm - 5.0 * scale).abs() <= 1e-13 * (5.0 * scale),
            "input_norm = {:e}",
            vol_report.patches[0].input_norm
        );
        assert!(
            (vol_report.patches[0].relative_error_bound().total - 1.0).abs() <= 1e-13,
            "patch rel = {:?}",
            vol_report.patches[0].relative_error_bound()
        );
        assert_eq!(
            vol_report.patches[0].relative_error_bound().by_max_bond_dim,
            0.0
        );
        assert!(
            (vol_report.relative_error_bound().total - 1.0).abs() <= 1e-13,
            "total rel = {:?}",
            vol_report.relative_error_bound()
        );
        assert_eq!(vol_report.relative_error_bound().by_max_bond_dim, 0.0);
    }
}
