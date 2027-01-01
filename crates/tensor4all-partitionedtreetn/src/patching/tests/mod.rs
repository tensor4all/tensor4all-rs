use super::*;
mod layouts;
mod lazy_contraction;
use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_treetn::TreeTN;

#[test]
fn adaptive_budgets_are_volume_proportional() {
    // One two-site node; projected sites contribute volume 1 and
    // unprojected sites contribute their dimension. Patch A fixes s0
    // (volume 1 * 3 = 3), patch B fixes s1 (volume 2 * 1 = 2).
    let site0 = DynIndex::new_dyn(2);
    let site1 = DynIndex::new_dyn(3);
    let make = |projector: Projector| {
        SubDomainTreeTN::new(
            TreeTN::from_tensors(
                vec![
                    IdxTensor::from_dense(vec![site0.clone(), site1.clone()], vec![1.0_f64; 6])
                        .unwrap(),
                ],
                vec![0usize],
            )
            .unwrap(),
            projector,
        )
        .unwrap()
    };
    let a = make(Projector::from_pairs([(site0.clone(), 0)]).unwrap());
    let b = make(Projector::from_pairs([(site1.clone(), 1)]).unwrap());

    let budgets = assign_volume_budgets(vec![a, b], 0.1, 25.0, 5.0).unwrap();
    let a_budget = budgets[0].budget_squared().unwrap();
    let b_budget = budgets[1].budget_squared().unwrap();

    // local_cutoff_p = cutoff * ||F||^2 * volume_p / total_volume.
    assert!((a_budget - 0.1 * 25.0 * 3.0 / 5.0).abs() < 1.0e-12);
    assert!((b_budget - 0.1 * 25.0 * 2.0 / 5.0).abs() < 1.0e-12);
    assert!((a_budget / b_budget - 1.5).abs() < 1.0e-12);
}

#[test]
fn local_cutoff_budget_of_zero_leaves_only_the_hard_cap() {
    let site = DynIndex::new_dyn(2);
    let tensor = IdxTensor::from_dense(vec![site.clone()], vec![1.0_f64, 0.5]).unwrap();
    let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).unwrap();
    let subdomain = SubDomainTreeTN::from_treetn(tree).unwrap();

    let budgets = assign_volume_budgets(vec![subdomain], 0.0, 1.25, 2.0).unwrap();
    assert_eq!(budgets[0].budget_squared(), Some(0.0));
}

#[test]
fn checked_product_reports_its_overflow_callback() {
    let volume = checked_product([Ok(usize::MAX), Ok(2)], || {
        PartitionedTreeTNError::VolumeOverflow
    });
    assert!(matches!(
        volume,
        Err(PartitionedTreeTNError::VolumeOverflow)
    ));

    let parameters = checked_product([Ok(usize::MAX), Ok(2)], || {
        PartitionedTreeTNError::LogicalParameterCountOverflow
    });
    assert!(matches!(
        parameters,
        Err(PartitionedTreeTNError::LogicalParameterCountOverflow)
    ));
}

#[test]
fn logical_parameter_count_uses_structured_logical_dimensions() {
    let site = DynIndex::new_dyn(3);
    let auxiliary = DynIndex::new_dyn(3);
    let tensor = IdxTensor::from_diag(vec![site, auxiliary], vec![2.0, 3.0, 5.0]).unwrap();
    let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).unwrap();
    let subdomain = SubDomainTreeTN::from_treetn(tree).unwrap();

    assert_eq!(logical_parameter_count(&subdomain).unwrap(), 9);
}

#[test]
fn projection_removes_exact_zero_bond_space_without_error_budget() {
    let site0 = DynIndex::new_dyn(2);
    let site1 = DynIndex::new_dyn(2);
    let bond = DynIndex::new_bond(2).unwrap();
    let left =
        IdxTensor::from_dense(vec![site0.clone(), bond.clone()], vec![1.0, 0.0, 0.0, 1.0]).unwrap();
    let right = IdxTensor::from_dense(vec![bond, site1], vec![1.0, 0.0, 0.0, 1.0]).unwrap();
    let subdomain = SubDomainTreeTN::from_treetn(
        TreeTN::from_tensors(vec![left, right], vec![0usize, 1]).unwrap(),
    )
    .unwrap();
    let projector = Projector::from_pairs([(site0.clone(), 0)]).unwrap();
    let projected = subdomain.project(&projector).unwrap().unwrap();
    let compressed = project_if_present(&subdomain, &site0, 0, &0)
        .unwrap()
        .unwrap();

    assert_eq!(projected.max_bond_dim(), 2);
    assert_eq!(compressed.max_bond_dim(), 1);
    assert!(
        (compressed.norm_squared().unwrap() - projected.norm_squared().unwrap()).abs() < 1.0e-12
    );
}

#[test]
fn adaptive_add_projects_original_addends_before_retrying() {
    let site0 = DynIndex::new_dyn(2);
    let site1 = DynIndex::new_dyn(2);
    let product_patch = |left_values: Vec<f64>, right_values: Vec<f64>| {
        let bond = DynIndex::new_bond(1).unwrap();
        let left = IdxTensor::from_dense(vec![site0.clone(), bond.clone()], left_values).unwrap();
        let right = IdxTensor::from_dense(vec![bond, site1.clone()], right_values).unwrap();
        SubDomainTreeTN::from_treetn(
            TreeTN::from_tensors(vec![left, right], vec![0usize, 1]).unwrap(),
        )
        .unwrap()
    };
    let contributions = vec![
        product_patch(vec![1.0, 0.0], vec![1.0, 0.0]),
        product_patch(vec![0.0, 1.0], vec![0.0, 1.0]),
    ];
    let patching = PatchingOptions {
        cutoff: 0.0,
        allocation: BudgetAllocation::Volume,
        max_bond_dim: Some(1),
        patch_order: vec![site0.clone()],
        split_strategy: PatchSplitStrategy::Sequential,
        sum_engine: SumEngine::Binary,
        group_sum_limit_bytes: crate::DEFAULT_GROUP_SUM_LIMIT_BYTES,
    };

    let result = add_with_patching(contributions, &0, &patching).unwrap();

    assert_eq!(result.len(), 2);
    assert!(result.values().all(|patch| patch.max_bond_dim() == 1));
    assert!(result
        .values()
        .all(|patch| patch.projector().get(&site0).is_some()));
    assert!(
        (result
            .values()
            .map(|patch| patch.norm_squared().unwrap())
            .sum::<f64>()
            - 2.0)
            .abs()
            < 1.0e-12
    );
}

#[test]
fn exact_parameter_gain_can_choose_a_later_candidate() {
    let site0 = DynIndex::new_dyn(4);
    let site1 = DynIndex::new_dyn(2);
    let site2 = DynIndex::new_dyn(2);
    let bond01 = DynIndex::new_dyn(2);
    let bond12 = DynIndex::new_dyn(2);
    let left =
        IdxTensor::from_dense(vec![site0.clone(), bond01.clone()], vec![1.0_f64; 8]).unwrap();
    let mut center_values = vec![0.0_f64; 8];
    for channel in 0..2 {
        center_values[channel + 2 * channel + 4 * channel] = 1.0;
    }
    let center =
        IdxTensor::from_dense(vec![bond01, site1.clone(), bond12.clone()], center_values).unwrap();
    let right = IdxTensor::from_dense(vec![bond12, site2], vec![1.0_f64; 4]).unwrap();
    let tree = TreeTN::from_tensors(vec![left, center, right], vec![0usize, 1, 2]).unwrap();
    let subdomain = SubDomainTreeTN::from_treetn(tree)
        .unwrap()
        .with_budget_squared(1.0e-20)
        .unwrap();
    let options = PatchingOptions {
        cutoff: 1.0e-24,
        allocation: BudgetAllocation::Volume,
        max_bond_dim: Some(1),
        patch_order: vec![site0.clone(), site1.clone()],
        split_strategy: PatchSplitStrategy::ExactParameterGain,
        sum_engine: SumEngine::Binary,
        group_sum_limit_bytes: crate::DEFAULT_GROUP_SUM_LIMIT_BYTES,
    };

    assert_eq!(
        choose_split_index(&subdomain, &1, &options).unwrap(),
        Some(site1)
    );
    let sequential = PatchingOptions {
        split_strategy: PatchSplitStrategy::Sequential,
        ..options
    };
    assert_eq!(
        choose_split_index(&subdomain, &1, &sequential).unwrap(),
        Some(site0)
    );
}

/// A contraction group of two pairs `(L, R_q)`, `q = 0, 1`, where
/// `L = delta(x, c2)` and `R_q` is `delta(c2, y)` restricted to `c1 = q`,
/// times unit vectors on the remaining sites. Each contribution is
/// `delta(x, y)` (rank two across every edge between `x` and `y`), both
/// share the empty output projector, and fixing `x` makes them rank one.
struct SaturatedGroup {
    pairs: Vec<(SubDomainTreeTN, SubDomainTreeTN)>,
    center: usize,
    x: DynIndex,
    c1: DynIndex,
    /// Dense value of the whole group sum.
    expected: IdxTensor,
}

fn delta_values(dims: &[usize], equal: (usize, usize)) -> Vec<f64> {
    // Column-major: the first index varies fastest.
    let len: usize = dims.iter().product();
    (0..len)
        .map(|mut flat| {
            let mut coords = Vec::with_capacity(dims.len());
            for &dim in dims {
                coords.push(flat % dim);
                flat /= dim;
            }
            if coords[equal.0] == coords[equal.1] {
                1.0
            } else {
                0.0
            }
        })
        .collect()
}

fn right_patches(right: &TreeTN<IdxTensor, usize>, c1: &DynIndex) -> Vec<SubDomainTreeTN> {
    (0..2)
        .map(|q| {
            SubDomainTreeTN::new(
                right.clone(),
                Projector::from_pairs([(c1.clone(), q)]).unwrap(),
            )
            .unwrap()
        })
        .collect()
}

/// Chain `0 - 1`: `x` at node 0 and `y` at node 1.
fn chain_saturated_group() -> SaturatedGroup {
    let x = DynIndex::new_dyn(2);
    let e = DynIndex::new_dyn(2);
    let y = DynIndex::new_dyn(2);
    let c1 = DynIndex::new_dyn(2);
    let c2 = DynIndex::new_dyn(2);
    let left_bond = DynIndex::new_bond(2).unwrap();
    let right_bond = DynIndex::new_bond(1).unwrap();
    let left = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(
                vec![x.clone(), left_bond.clone()],
                delta_values(&[2, 2], (0, 1)),
            )
            .unwrap(),
            IdxTensor::from_dense(
                vec![left_bond, c1.clone(), c2.clone()],
                delta_values(&[2, 2, 2], (0, 2)),
            )
            .unwrap(),
        ],
        vec![0usize, 1],
    )
    .unwrap();
    let right = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![e.clone(), right_bond.clone()], vec![1.0, 0.0]).unwrap(),
            IdxTensor::from_dense(
                vec![right_bond, c1.clone(), c2, y.clone()],
                delta_values(&[1, 2, 2, 2], (2, 3)),
            )
            .unwrap(),
        ],
        vec![0usize, 1],
    )
    .unwrap();
    let left = SubDomainTreeTN::from_treetn(left).unwrap();
    let pairs = right_patches(&right, &c1)
        .into_iter()
        .map(|right| (left.clone(), right))
        .collect();
    // 2 * u(e) * delta(x, y) over [x, e, y] with u = (1, 0).
    let expected_values = delta_values(&[2, 2, 2], (0, 2))
        .into_iter()
        .enumerate()
        .map(|(flat, value)| {
            if (flat / 2) % 2 == 0 {
                2.0 * value
            } else {
                0.0
            }
        })
        .collect();
    SaturatedGroup {
        pairs,
        center: 0,
        x: x.clone(),
        c1,
        expected: IdxTensor::from_dense(vec![x, e, y], expected_values).unwrap(),
    }
}

/// Star with center 0 and leaves 1 and 2: `x` at leaf 1, `y` at leaf 2,
/// so the rank-two correlation passes through the branching center.
fn star_saturated_group() -> SaturatedGroup {
    let x = DynIndex::new_dyn(2);
    let g = DynIndex::new_dyn(2);
    let h = DynIndex::new_dyn(2);
    let e = DynIndex::new_dyn(2);
    let y = DynIndex::new_dyn(2);
    let c1 = DynIndex::new_dyn(2);
    let c2 = DynIndex::new_dyn(2);
    let a1 = DynIndex::new_bond(2).unwrap();
    let a2 = DynIndex::new_bond(2).unwrap();
    let r1 = DynIndex::new_bond(1).unwrap();
    let r2 = DynIndex::new_bond(1).unwrap();
    // Left: v(g) * delta(x, c2) with v = (1, 1).
    let left = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(
                vec![a1.clone(), a2.clone(), g.clone()],
                delta_values(&[2, 2, 2], (0, 1)),
            )
            .unwrap(),
            IdxTensor::from_dense(vec![x.clone(), a1], delta_values(&[2, 2], (0, 1))).unwrap(),
            IdxTensor::from_dense(
                vec![a2, c1.clone(), c2.clone()],
                delta_values(&[2, 2, 2], (0, 2)),
            )
            .unwrap(),
        ],
        vec![0usize, 1, 2],
    )
    .unwrap();
    // Right: u(h) * u(e) * delta(c2, y) with u = (1, 0).
    let right = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![r1.clone(), r2.clone(), e.clone()], vec![1.0, 0.0]).unwrap(),
            IdxTensor::from_dense(vec![h.clone(), r1], vec![1.0, 0.0]).unwrap(),
            IdxTensor::from_dense(
                vec![r2, c1.clone(), c2, y.clone()],
                delta_values(&[1, 2, 2, 2], (2, 3)),
            )
            .unwrap(),
        ],
        vec![0usize, 1, 2],
    )
    .unwrap();
    let left = SubDomainTreeTN::from_treetn(left).unwrap();
    let pairs = right_patches(&right, &c1)
        .into_iter()
        .map(|right| (left.clone(), right))
        .collect();
    // 2 * v(g) * u(h) * u(e) * delta(x, y) over [x, g, h, e, y].
    let expected_values = delta_values(&[2, 2, 2, 2, 2], (0, 4))
        .into_iter()
        .enumerate()
        .map(|(flat, value)| {
            let h_zero = (flat / 4) % 2 == 0;
            let e_zero = (flat / 8) % 2 == 0;
            if h_zero && e_zero {
                2.0 * value
            } else {
                0.0
            }
        })
        .collect();
    SaturatedGroup {
        pairs,
        center: 0,
        x: x.clone(),
        c1,
        expected: IdxTensor::from_dense(vec![x, g, h, e, y], expected_values).unwrap(),
    }
}

/// Run one group with cap two and return the patches and the number of
/// exact group sums that were built and then discarded by a split.
fn run_group(
    group: &SaturatedGroup,
    split_strategy: PatchSplitStrategy,
    patch_order: Vec<DynIndex>,
) -> (Vec<SubDomainTreeTN>, usize) {
    DISCARDED_GROUP_PROBES.with(|count| count.set(0));
    let contraction =
        ContractionOptions::default().with_svd_policy(SvdTruncationPolicy::new(1.0e-12));
    let patching = PatchingOptions {
        cutoff: 0.0,
        allocation: BudgetAllocation::Volume,
        max_bond_dim: Some(2),
        patch_order,
        split_strategy,
        sum_engine: SumEngine::Binary,
        group_sum_limit_bytes: crate::DEFAULT_GROUP_SUM_LIMIT_BYTES,
    };
    let result = contract_group_project_first(
        group.pairs.clone(),
        &group.center,
        &contraction,
        &patching,
        None,
    )
    .unwrap();
    (result, DISCARDED_GROUP_PROBES.with(|count| count.get()))
}

fn dense_error(result: Vec<SubDomainTreeTN>, expected: &IdxTensor) -> f64 {
    PartitionedTreeTN::from_subdomains(result)
        .unwrap()
        .to_treetn()
        .unwrap()
        .to_dense()
        .unwrap()
        .sub(expected)
        .unwrap()
        .maxabs()
        .unwrap()
}

fn assert_split_on_x(result: &[SubDomainTreeTN], x: &DynIndex) {
    assert_eq!(result.len(), 2);
    let mut coordinates: Vec<_> = result
        .iter()
        .map(|patch| patch.projector().get(x).unwrap())
        .collect();
    coordinates.sort_unstable();
    assert_eq!(coordinates, vec![0, 1]);
    assert!(result.iter().all(|patch| patch.max_bond_dim() == 1));
}

#[test]
fn sequential_split_skips_group_sum_when_a_contribution_saturates() {
    for group in [chain_saturated_group(), star_saturated_group()] {
        let (result, discarded) = run_group(
            &group,
            PatchSplitStrategy::Sequential,
            vec![group.x.clone()],
        );

        assert_eq!(discarded, 0);
        assert_split_on_x(&result, &group.x);
        let error = dense_error(result, &group.expected);
        assert!(error < 1.0e-12, "max abs error {error}");
    }
}

#[test]
fn exact_parameter_gain_still_builds_the_group_probe() {
    for group in [chain_saturated_group(), star_saturated_group()] {
        let (result, discarded) = run_group(
            &group,
            PatchSplitStrategy::ExactParameterGain,
            vec![group.x.clone()],
        );

        assert_eq!(discarded, 1);
        assert_split_on_x(&result, &group.x);
        let error = dense_error(result, &group.expected);
        assert!(error < 1.0e-12, "max abs error {error}");
    }
}

#[test]
fn sequential_without_split_index_returns_the_group_sum() {
    // `c1` is contracted away, so no output index is available to split.
    for group in [chain_saturated_group(), star_saturated_group()] {
        let (result, discarded) = run_group(
            &group,
            PatchSplitStrategy::Sequential,
            vec![group.c1.clone()],
        );

        assert_eq!(discarded, 0);
        assert_eq!(result.len(), 1);
        assert!(result[0].projector().is_empty());
        assert_eq!(result[0].max_bond_dim(), 2);
        let error = dense_error(result, &group.expected);
        assert!(error < 1.0e-12, "max abs error {error}");
    }
}

#[test]
fn thresholds_select_the_documented_svd_policies() {
    use tensor4all_core::{SingularValueMeasure, ThresholdScale, TruncationRule};

    let absolute = PatchThreshold::AbsoluteSquared(0.25).policy();
    assert_eq!(
        absolute,
        SvdTruncationPolicy::new(0.25)
            .with_absolute()
            .with_squared_values()
            .with_discarded_tail_sum()
    );
    assert_eq!(absolute.threshold, 0.25);
    assert_eq!(absolute.scale, ThresholdScale::Absolute);

    let relative = PatchThreshold::RelativeSquared(0.25).policy();
    assert_eq!(
        relative,
        SvdTruncationPolicy::new(0.25)
            .with_relative()
            .with_squared_values()
            .with_discarded_tail_sum()
    );
    assert_eq!(relative.scale, ThresholdScale::Relative);
    assert_eq!(relative.measure, SingularValueMeasure::SquaredValue);
    assert_eq!(relative.rule, TruncationRule::DiscardedTailSum);
}

#[test]
fn norm_truncation_clears_inherited_absolute_budgets() {
    let site = DynIndex::new_dyn(2);
    let tensor = IdxTensor::from_dense(vec![site.clone()], vec![1.0_f64, 10.0]).unwrap();
    let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).unwrap();
    let subdomain = SubDomainTreeTN::from_treetn(tree).unwrap();
    let budgets = assign_volume_budgets(vec![subdomain], 0.1, 101.0, 2.0).unwrap();
    let inherited = budgets[0].budget_squared().unwrap();
    assert!((inherited - 10.1).abs() < 1.0e-12);

    let partition = PartitionedTreeTN::from_subdomains(budgets).unwrap();
    let norm = truncate_adaptive(&partition, &0, 0.1, BudgetAllocation::Norm, None).unwrap();
    assert_eq!(norm.values().next().unwrap().budget_squared(), None);
    assert_eq!(norm.len(), 1);

    let volume = truncate_adaptive(&partition, &0, 0.1, BudgetAllocation::Volume, None).unwrap();
    assert!(volume.values().next().unwrap().budget_squared().is_some());
}

#[test]
fn truncate_adaptive_with_reference_assigns_exact_volume_budgets() {
    let site_a = DynIndex::new_dyn(2);
    let site_b = DynIndex::new_dyn(3);
    let make = |values: Vec<f64>, proj: Projector| {
        let tensor = IdxTensor::from_dense(vec![site_a.clone(), site_b.clone()], values).unwrap();
        let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).unwrap();
        SubDomainTreeTN::new(tree, proj).unwrap()
    };
    let p0 = make(
        vec![10.0, 0.0, 2.0, 0.0, 3.0, 0.0],
        Projector::from_pairs([(site_a.clone(), 0)]).unwrap(),
    );
    let p1 = make(
        vec![0.0, 0.01, 0.0, 0.0, 0.0, 0.0],
        Projector::from_pairs([(site_a.clone(), 1), (site_b.clone(), 0)]).unwrap(),
    );
    let p2 = make(
        vec![0.0, 0.0, 0.0, 5.0, 0.0, 0.0],
        Projector::from_pairs([(site_a.clone(), 1), (site_b.clone(), 1)]).unwrap(),
    );
    let whole =
        PartitionedTreeTN::from_subdomains(vec![p0.clone(), p1.clone(), p2.clone()]).unwrap();
    let expected = truncate_adaptive(&whole, &0, 0.1, BudgetAllocation::Volume, None).unwrap();
    let ref_norm_sq = whole.norm_squared().unwrap();
    // Volumes: p0=3, p1=1, p2=1 => total_volume = 5.
    let total_volume = 5.0;

    let piece0 = PartitionedTreeTN::from_subdomains(vec![p0]).unwrap();
    let piece12 = PartitionedTreeTN::from_subdomains(vec![p1, p2]).unwrap();
    let t0 = truncate_adaptive_with_reference(&piece0, &0, 0.1, ref_norm_sq, total_volume, None)
        .unwrap();
    let t12 = truncate_adaptive_with_reference(&piece12, &0, 0.1, ref_norm_sq, total_volume, None)
        .unwrap();

    assert_eq!(t0.len() + t12.len(), expected.len());
    for (proj, exp_patch) in expected.iter() {
        let got_patch = t0.get(proj).or_else(|| t12.get(proj)).unwrap();
        assert_eq!(got_patch.budget_squared(), exp_patch.budget_squared());
    }
}

#[test]
fn truncate_adaptive_volume_survives_many_binary_sites_per_patch() {
    // The two patches leave 69 and 68 of the 70 binary sites unprojected:
    // the volume product 2^69 and the volume sum 3 * 2^68 both overflow
    // usize, so this truncation fails on any representation that keeps
    // patch volumes in usize.
    let (sites, big) = crate::patching::binary_site_chain_partition(70);
    let (small_sites, small) = crate::patching::binary_site_chain_partition(6);

    let big = truncate_adaptive(&big, &0, 0.01, BudgetAllocation::Volume, None).unwrap();
    let small = truncate_adaptive(&small, &0, 0.01, BudgetAllocation::Volume, None).unwrap();
    assert_eq!(big.len(), 2);
    assert_eq!(small.len(), 2);
    crate::patching::assert_binary_chain_budgets_scale(&sites, &big, &small_sites, &small);

    // The volumes 2^69 and 2^68 of the total 3 * 2^68 split the global
    // budget of the squared-norm total 9 * 10^69 + 10^68 in the ratio 2:1.
    let a = Projector::from_pairs([(sites[0].clone(), 0)]).unwrap();
    let b = Projector::from_pairs([(sites[0].clone(), 1), (sites[1].clone(), 1)]).unwrap();
    let a_budget = big.get(&a).unwrap().budget_squared().unwrap();
    let b_budget = big.get(&b).unwrap().budget_squared().unwrap();
    assert!((a_budget / b_budget - 2.0).abs() <= 1.0e-9);
    assert!((a_budget - 0.01 * 9.1e69 * (2.0 / 3.0)).abs() <= 1.0e-9 * a_budget);
    assert!((b_budget - 0.01 * 9.1e69 * (1.0 / 3.0)).abs() <= 1.0e-9 * b_budget);
}

#[test]
fn truncate_adaptive_with_budget_sites_volume_survives_many_binary_sites() {
    // Budget groups split by site 0, one patch per group, so each patch's
    // budget is `cutoff * ||F_p||^2`: the volume ratio inside a one-patch
    // group is 1, but the per-patch volume product still overflows usize.
    let (sites, big) = crate::patching::binary_site_chain_partition(70);
    let (small_sites, small) = crate::patching::binary_site_chain_partition(6);

    let big = truncate_adaptive_with_budget_sites(
        &big,
        &0,
        0.01,
        BudgetAllocation::Volume,
        None,
        Some(std::slice::from_ref(&sites[0])),
    )
    .unwrap();
    let small = truncate_adaptive_with_budget_sites(
        &small,
        &0,
        0.01,
        BudgetAllocation::Volume,
        None,
        Some(std::slice::from_ref(&small_sites[0])),
    )
    .unwrap();
    assert_eq!(big.len(), 2);
    assert_eq!(small.len(), 2);
    crate::patching::assert_binary_chain_budgets_scale(&sites, &big, &small_sites, &small);

    let a = Projector::from_pairs([(sites[0].clone(), 0)]).unwrap();
    let b = Projector::from_pairs([(sites[0].clone(), 1), (sites[1].clone(), 1)]).unwrap();
    let a_budget = big.get(&a).unwrap().budget_squared().unwrap();
    let b_budget = big.get(&b).unwrap().budget_squared().unwrap();
    assert!((a_budget - 0.01 * 9.0e69).abs() <= 1.0e-9 * a_budget);
    assert!((b_budget - 0.01 * 1.0e68).abs() <= 1.0e-9 * b_budget);
}

#[test]
fn truncate_adaptive_with_reference_volume_survives_many_binary_sites() {
    let (sites, big) = crate::patching::binary_site_chain_partition(70);
    let (small_sites, small) = crate::patching::binary_site_chain_partition(6);
    let cutoff = 0.01;
    let expected = truncate_adaptive(&big, &0, cutoff, BudgetAllocation::Volume, None).unwrap();

    // The external reference of the whole partition: squared-norm total
    // 9 * 10^69 + 10^68 and volume total 3 * 2^68.
    let with_reference =
        truncate_adaptive_with_reference(&big, &0, cutoff, 9.1e69, 3.0 * 2f64.powi(68), None)
            .unwrap();
    let small =
        truncate_adaptive_with_reference(&small, &0, cutoff, 9.1e5, 3.0 * 2f64.powi(4), None)
            .unwrap();
    assert_eq!(with_reference.len(), 2);
    crate::patching::assert_binary_chain_budgets_scale(
        &sites,
        &with_reference,
        &small_sites,
        &small,
    );
    // The external reference passes the rounded literal totals, the internal
    // one the computed sums, so the two entry points agree to their
    // floating-point rounding, not bit for bit.
    for (projector, expected_patch) in expected.iter() {
        let got = with_reference
            .get(projector)
            .unwrap()
            .budget_squared()
            .unwrap();
        let want = expected_patch.budget_squared().unwrap();
        assert!((got - want).abs() <= 1.0e-12 * want);
    }
}

#[test]
fn subdomain_volume_overflows_at_1024_unprojected_binary_sites() {
    // 2^1024 exceeds f64::MAX, so the volume product of a patch leaving 1024
    // binary sites unprojected overflows even the f64 representation.
    let (sites, tree) = crate::patching::binary_site_chain(1025);
    let subdomain = SubDomainTreeTN::new(
        tree,
        Projector::from_pairs([(sites[0].clone(), 0)]).expect("site 0 has coordinate 0"),
    )
    .expect("projecting one site of a chain leaves a chain");
    assert!(matches!(
        crate::patching::subdomain_volume(&subdomain),
        Err(PartitionedTreeTNError::VolumeOverflow)
    ));
}

#[test]
fn grouped_volume_budget_splits_large_patch_volumes() {
    let (sites, partition) = crate::patching::binary_site_chain_partition(70);
    let result = truncate_adaptive_with_budget_sites(
        &partition,
        &0,
        0.01,
        BudgetAllocation::Volume,
        None,
        Some(&[]),
    )
    .unwrap();
    let a = Projector::from_pairs([(sites[0].clone(), 0)]).unwrap();
    let b = Projector::from_pairs([(sites[0].clone(), 1), (sites[1].clone(), 1)]).unwrap();
    let a_budget = result.get(&a).unwrap().budget_squared().unwrap();
    let b_budget = result.get(&b).unwrap().budget_squared().unwrap();
    assert!((a_budget / b_budget - 2.0).abs() <= 1.0e-9);
    assert!((a_budget - 0.01 * 9.1e69 * (2.0 / 3.0)).abs() <= 1.0e-9 * a_budget);
}

#[test]
fn adaptive_volume_sum_overflow_with_finite_patch_norms() {
    let (sites, tree) = crate::patching::binary_site_chain_with_entries(1024, [1.0, 0.0]);
    let a = SubDomainTreeTN::new(
        tree.clone(),
        Projector::from_pairs([(sites[0].clone(), 0)]).unwrap(),
    )
    .unwrap();
    let b = SubDomainTreeTN::new(
        tree,
        Projector::from_pairs([(sites[0].clone(), 1)]).unwrap(),
    )
    .unwrap();
    let partition = PartitionedTreeTN::from_subdomains(vec![a, b]).unwrap();
    let stats = patch_stats(&partition, false).unwrap();
    assert_eq!(stats.len(), 2);
    assert!(stats
        .iter()
        .all(|stat| stat.norm_squared.is_finite() && stat.volume.is_finite()));
    assert!(matches!(
        truncate_adaptive(&partition, &0, 0.01, BudgetAllocation::Volume, None),
        Err(PartitionedTreeTNError::NonFiniteAdaptiveValue)
    ));
}
