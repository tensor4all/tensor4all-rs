//! Tests for per-group `Volume` budgets via `budget_sites` (#1714).

use std::collections::BTreeMap;

use hataori_tenferro::TenferroLanes;
use tenferro_cpu::CpuEngine;
use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_partitionedtreetn::{
    truncate_adaptive, truncate_adaptive_on_lanes, truncate_adaptive_with_budget_sites,
    truncate_adaptive_with_budget_sites_on_lanes, BudgetAllocation, PartitionedTreeTN,
    PartitionedTreeTNError, Projector, SubDomainTreeTN,
};
use tensor4all_treetn::TreeTN;

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    }
}

#[allow(clippy::too_many_arguments)]
fn make_random_patch(
    outer: &DynIndex,
    inner: &DynIndex,
    free_left: &DynIndex,
    free_right: &DynIndex,
    outer_coord: usize,
    inner_coord: usize,
    scale: f64,
    rng: &mut SplitMix64,
) -> SubDomainTreeTN<usize> {
    let bond = DynIndex::new_dyn(4);
    let left_len = outer.dim * inner.dim * free_left.dim * bond.dim;
    let right_len = bond.dim * free_right.dim;
    let left_vals: Vec<f64> = (0..left_len).map(|_| rng.next_f64() * scale).collect();
    let right_vals: Vec<f64> = (0..right_len).map(|_| rng.next_f64()).collect();
    let left = IdxTensor::from_dense(
        vec![
            outer.clone(),
            inner.clone(),
            free_left.clone(),
            bond.clone(),
        ],
        left_vals,
    )
    .unwrap();
    let right = IdxTensor::from_dense(vec![bond, free_right.clone()], right_vals).unwrap();
    let tree = TreeTN::from_tensors(vec![left, right], vec![0usize, 1]).unwrap();
    let projector =
        Projector::from_pairs([(outer.clone(), outer_coord), (inner.clone(), inner_coord)])
            .unwrap();
    SubDomainTreeTN::new(tree, projector).unwrap()
}

fn assert_partitions_bit_identical(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
    label: &str,
) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: patch count mismatch"
    );
    assert_eq!(
        actual.coverage(),
        expected.coverage(),
        "{label}: coverage mismatch"
    );
    for (proj, exp_patch) in expected.iter() {
        let act_patch = actual
            .get(proj)
            .unwrap_or_else(|| panic!("{label}: missing projector {proj:?}"));
        assert_eq!(
            act_patch.max_bond_dim(),
            exp_patch.max_bond_dim(),
            "{label}: max_bond_dim differs for {proj:?}"
        );
        let act_dense: Vec<f64> = act_patch
            .data()
            .to_dense()
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        let exp_dense: Vec<f64> = exp_patch
            .data()
            .to_dense()
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_eq!(
            act_dense.len(),
            exp_dense.len(),
            "{label}: dense length differs for {proj:?}"
        );
        for (idx, (a, e)) in act_dense.iter().zip(exp_dense.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "{label}: dense[{idx}] differs for {proj:?}: actual={a} expected={e}"
            );
        }
    }
}

fn split_truncate_join(
    partition: &PartitionedTreeTN<usize>,
    group_site: &DynIndex,
    center: &usize,
    cutoff: f64,
    max_bond_dim: Option<usize>,
) -> PartitionedTreeTN<usize> {
    let mut by_group: BTreeMap<usize, Vec<SubDomainTreeTN<usize>>> = BTreeMap::new();
    for (proj, patch) in partition.iter() {
        let coord = proj.get(group_site).unwrap();
        by_group.entry(coord).or_default().push(patch.clone());
    }
    let mut joined = Vec::new();
    for patches in by_group.into_values() {
        let piece = PartitionedTreeTN::from_subdomains(patches).unwrap();
        let truncated = truncate_adaptive(
            &piece,
            center,
            cutoff,
            BudgetAllocation::Volume,
            max_bond_dim,
        )
        .unwrap();
        joined.extend(truncated.values().cloned());
    }
    PartitionedTreeTN::from_subdomains(joined).unwrap()
}

fn run_multi_group_parity_case(group_scales: &[f64], seed: u64) {
    let outer = DynIndex::new_dyn(group_scales.len());
    let inner = DynIndex::new_dyn(3);
    let free_left = DynIndex::new_dyn(2);
    let free_right = DynIndex::new_dyn(2);
    let mut rng = SplitMix64::new(seed);

    let mut patches = Vec::new();
    for (g, &group_scale) in group_scales.iter().enumerate() {
        // Within each group, make one patch tiny relative to the group so Volume drops it,
        // and two patches significant so they are retained and truncated.
        let inner_factors = [1.0, 0.5, 1e-4];
        for (i, &factor) in inner_factors.iter().enumerate() {
            patches.push(make_random_patch(
                &outer,
                &inner,
                &free_left,
                &free_right,
                g,
                i,
                group_scale * factor,
                &mut rng,
            ));
        }
    }
    let partition = PartitionedTreeTN::from_subdomains(patches).unwrap();
    let cutoff = 1e-2;
    let max_bond_dim = Some(3);

    // Reference: split by `outer`, call `truncate_adaptive(..., Volume)` on each piece, join.
    let expected = split_truncate_join(&partition, &outer, &0, cutoff, max_bond_dim);
    // Sanity check: every group should have retained at least one patch and dropped the tiny one.
    assert_eq!(expected.len(), group_scales.len() * 2);

    // Global Volume without budget_sites would drop the entire smallest group.
    let global = truncate_adaptive(
        &partition,
        &0,
        cutoff,
        BudgetAllocation::Volume,
        max_bond_dim,
    )
    .unwrap();
    assert!(
        global.len() < expected.len(),
        "test setup must distinguish global vs per-group Volume budgets"
    );

    let outer_slice = std::slice::from_ref(&outer);
    let inner_slice = std::slice::from_ref(&inner);
    let serial = truncate_adaptive_with_budget_sites(
        &partition,
        &0,
        cutoff,
        BudgetAllocation::Volume,
        max_bond_dim,
        Some(outer_slice),
    )
    .unwrap();
    assert_partitions_bit_identical(
        &serial,
        &expected,
        &format!("serial {} groups", group_scales.len()),
    );

    // On-lanes parity across lane counts and item_sites groupings.
    let item_groupings: [(&str, Option<&[DynIndex]>); 4] = [
        ("None", None),
        ("Some(&[])", Some(&[])),
        ("item==budget", Some(outer_slice)),
        ("item==inner", Some(inner_slice)),
    ];
    for lane_count in [1usize, 2, 4] {
        let mut lanes =
            TenferroLanes::new((0..lane_count).map(|_| CpuEngine::serial()).collect()).unwrap();
        for (item_label, item_sites) in item_groupings {
            let on_lanes = truncate_adaptive_with_budget_sites_on_lanes(
                &mut lanes,
                &partition,
                &0,
                cutoff,
                BudgetAllocation::Volume,
                max_bond_dim,
                item_sites,
                Some(outer_slice),
            )
            .unwrap();
            assert_partitions_bit_identical(
                &on_lanes,
                &expected,
                &format!(
                    "on_lanes {} groups lanes={lane_count} item_sites={item_label}",
                    group_scales.len()
                ),
            );
        }
    }
}

#[test]
fn budget_sites_matches_split_truncate_join_two_groups() {
    run_multi_group_parity_case(&[1e4, 1e-4], 0x1714_0002);
}

#[test]
fn budget_sites_matches_split_truncate_join_three_groups() {
    run_multi_group_parity_case(&[1e5, 1.0, 1e-5], 0x1714_0003);
}

#[test]
fn budget_sites_none_and_empty_match_global_and_norm_is_unaffected() {
    let outer = DynIndex::new_dyn(2);
    let inner = DynIndex::new_dyn(2);
    let free_left = DynIndex::new_dyn(2);
    let free_right = DynIndex::new_dyn(2);
    let mut rng = SplitMix64::new(0x1714_0004);

    let mut patches = Vec::new();
    for (g, scale) in [(0, 1e3), (1, 1e-3)] {
        for i in 0..2 {
            patches.push(make_random_patch(
                &outer,
                &inner,
                &free_left,
                &free_right,
                g,
                i,
                scale,
                &mut rng,
            ));
        }
    }
    let partition = PartitionedTreeTN::from_subdomains(patches).unwrap();
    let outer_slice = std::slice::from_ref(&outer);
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();

    // Volume: budget_sites = None and Some(&[]) both match global truncate_adaptive.
    let global_serial =
        truncate_adaptive(&partition, &0, 1e-2, BudgetAllocation::Volume, Some(3)).unwrap();
    let none_serial = truncate_adaptive_with_budget_sites(
        &partition,
        &0,
        1e-2,
        BudgetAllocation::Volume,
        Some(3),
        None,
    )
    .unwrap();
    let empty_serial = truncate_adaptive_with_budget_sites(
        &partition,
        &0,
        1e-2,
        BudgetAllocation::Volume,
        Some(3),
        Some(&[]),
    )
    .unwrap();
    assert_partitions_bit_identical(&none_serial, &global_serial, "Volume budget_sites=None");
    assert_partitions_bit_identical(
        &empty_serial,
        &global_serial,
        "Volume budget_sites=Some(&[])",
    );

    let global_lanes = truncate_adaptive_on_lanes(
        &mut lanes,
        &partition,
        &0,
        1e-2,
        BudgetAllocation::Volume,
        Some(3),
        None,
    )
    .unwrap();
    let none_lanes = truncate_adaptive_with_budget_sites_on_lanes(
        &mut lanes,
        &partition,
        &0,
        1e-2,
        BudgetAllocation::Volume,
        Some(3),
        Some(outer_slice),
        None,
    )
    .unwrap();
    assert_partitions_bit_identical(&none_lanes, &global_lanes, "lanes Volume budget_sites=None");
    let empty_lanes = truncate_adaptive_with_budget_sites_on_lanes(
        &mut lanes,
        &partition,
        &0,
        1e-2,
        BudgetAllocation::Volume,
        Some(3),
        Some(outer_slice),
        Some(&[]),
    )
    .unwrap();
    assert_partitions_bit_identical(
        &empty_lanes,
        &global_lanes,
        "lanes Volume budget_sites=Some(&[])",
    );

    // Norm: unaffected by budget_sites.
    let norm_global =
        truncate_adaptive(&partition, &0, 1e-2, BudgetAllocation::Norm, Some(3)).unwrap();
    let norm_grouped = truncate_adaptive_with_budget_sites(
        &partition,
        &0,
        1e-2,
        BudgetAllocation::Norm,
        Some(3),
        Some(outer_slice),
    )
    .unwrap();
    assert_partitions_bit_identical(&norm_grouped, &norm_global, "serial Norm unaffected");

    let norm_lanes = truncate_adaptive_with_budget_sites_on_lanes(
        &mut lanes,
        &partition,
        &0,
        1e-2,
        BudgetAllocation::Norm,
        Some(3),
        Some(outer_slice),
        Some(outer_slice),
    )
    .unwrap();
    assert_partitions_bit_identical(&norm_lanes, &norm_global, "lanes Norm unaffected");
}

#[test]
fn budget_sites_validation_errors_match_item_sites() {
    let outer = DynIndex::new_dyn(2);
    let inner = DynIndex::new_dyn(2);
    let free_left = DynIndex::new_dyn(2);
    let free_right = DynIndex::new_dyn(2);
    let foreign = DynIndex::new_dyn(2);
    let mut rng = SplitMix64::new(0x1714_0005);

    let partition = PartitionedTreeTN::from_subdomains(vec![
        make_random_patch(&outer, &inner, &free_left, &free_right, 0, 0, 1.0, &mut rng),
        make_random_patch(&outer, &inner, &free_left, &free_right, 1, 0, 1.0, &mut rng),
    ])
    .unwrap();
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();

    for allocation in [BudgetAllocation::Volume, BudgetAllocation::Norm] {
        // Foreign site outside layout -> InvalidItemSites.
        let err = truncate_adaptive_with_budget_sites(
            &partition,
            &0,
            1e-2,
            allocation,
            None,
            Some(std::slice::from_ref(&foreign)),
        )
        .unwrap_err();
        assert!(
            matches!(err, PartitionedTreeTNError::InvalidItemSites { .. }),
            "expected InvalidItemSites for foreign site, got {err:?}"
        );

        let err = truncate_adaptive_with_budget_sites_on_lanes(
            &mut lanes,
            &partition,
            &0,
            1e-2,
            allocation,
            None,
            None,
            Some(std::slice::from_ref(&foreign)),
        )
        .unwrap_err();
        assert!(
            matches!(err, PartitionedTreeTNError::InvalidItemSites { .. }),
            "expected InvalidItemSites for foreign site on lanes, got {err:?}"
        );

        // Site in layout but not projected by every patch -> InvalidItemSites.
        let err = truncate_adaptive_with_budget_sites(
            &partition,
            &0,
            1e-2,
            allocation,
            None,
            Some(std::slice::from_ref(&free_left)),
        )
        .unwrap_err();
        assert!(
            matches!(err, PartitionedTreeTNError::InvalidItemSites { .. }),
            "expected InvalidItemSites for unprojected site, got {err:?}"
        );

        let err = truncate_adaptive_with_budget_sites_on_lanes(
            &mut lanes,
            &partition,
            &0,
            1e-2,
            allocation,
            None,
            None,
            Some(std::slice::from_ref(&free_left)),
        )
        .unwrap_err();
        assert!(
            matches!(err, PartitionedTreeTNError::InvalidItemSites { .. }),
            "expected InvalidItemSites for unprojected site on lanes, got {err:?}"
        );
    }
}
