use super::*;
use tenferro_cpu::CpuEngine;
use tensor4all_core::IdxTensor;
use tensor4all_treetn::TreeTN;

#[test]
fn truncate_adaptive_with_reference_on_lanes_matches_whole_budget_squared() {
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
    let ref_norm_sq = whole.norm_squared().unwrap();
    // Volumes: p0=3, p1=1, p2=1 => total_volume = 5.
    let total_volume = 5.0;
    let piece0 = PartitionedTreeTN::from_subdomains(vec![p0]).unwrap();
    let piece12 = PartitionedTreeTN::from_subdomains(vec![p1, p2]).unwrap();

    let mut ref_lanes = TenferroLanes::new(vec![CpuEngine::serial()]).unwrap();
    let expected = truncate_adaptive_on_lanes(
        &mut ref_lanes,
        &whole,
        &0,
        0.1,
        BudgetAllocation::Volume,
        None,
        None,
    )
    .unwrap();
    assert_eq!(expected.len(), 2);

    for n_lanes in [1, 2, 4] {
        for item_sites in [None, Some(std::slice::from_ref(&site_a))] {
            let mut lanes =
                TenferroLanes::new((0..n_lanes).map(|_| CpuEngine::serial()).collect()).unwrap();
            let t0 = truncate_adaptive_with_reference_on_lanes(
                &mut lanes,
                &piece0,
                &0,
                0.1,
                ref_norm_sq,
                total_volume,
                None,
                item_sites,
            )
            .unwrap();
            let t12 = truncate_adaptive_with_reference_on_lanes(
                &mut lanes,
                &piece12,
                &0,
                0.1,
                ref_norm_sq,
                total_volume,
                None,
                item_sites,
            )
            .unwrap();

            assert_eq!(t0.len() + t12.len(), expected.len());
            for (proj, exp_patch) in expected.iter() {
                let got_patch = t0.get(proj).or_else(|| t12.get(proj)).unwrap();
                assert_eq!(
                    got_patch.budget_squared(),
                    exp_patch.budget_squared(),
                    "budget_squared mismatch for n_lanes={n_lanes}, item_sites={item_sites:?}"
                );
            }
        }
    }
}

#[test]
fn truncate_adaptive_volume_on_lanes_survives_many_binary_sites() {
    // The two patches leave 69 and 68 of the 70 binary sites unprojected:
    // the volume product 2^69 and the volume sum 3 * 2^68 both overflow
    // usize, so the lanes truncation fails on any representation that keeps
    // patch volumes in usize.
    let (sites, big) = crate::patching::binary_site_chain_partition(70);
    let (small_sites, small) = crate::patching::binary_site_chain_partition(6);
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();

    let big = truncate_adaptive_on_lanes(
        &mut lanes,
        &big,
        &0,
        0.01,
        BudgetAllocation::Volume,
        None,
        None,
    )
    .unwrap();
    let small = truncate_adaptive_on_lanes(
        &mut lanes,
        &small,
        &0,
        0.01,
        BudgetAllocation::Volume,
        None,
        None,
    )
    .unwrap();
    assert_eq!(big.len(), 2);
    assert_eq!(small.len(), 2);
    crate::patching::assert_binary_chain_budgets_scale(&sites, &big, &small_sites, &small);

    // The volumes 2^69 and 2^68 of the total 3 * 2^68 split the global budget
    // of the squared-norm total 9 * 10^69 + 10^68 in the ratio 2:1.
    let a = Projector::from_pairs([(sites[0].clone(), 0)]).unwrap();
    let b = Projector::from_pairs([(sites[0].clone(), 1), (sites[1].clone(), 1)]).unwrap();
    let a_budget = big.get(&a).unwrap().budget_squared().unwrap();
    let b_budget = big.get(&b).unwrap().budget_squared().unwrap();
    assert!((a_budget / b_budget - 2.0).abs() <= 1.0e-9);
}

#[test]
fn truncate_adaptive_with_budget_sites_volume_on_lanes_survives_many_binary_sites() {
    // Budget groups split by site 0, one patch per group: each patch's budget
    // is `cutoff * ||F_p||^2`, but the per-patch volume product still
    // overflows usize.
    let (sites, big) = crate::patching::binary_site_chain_partition(70);
    let (small_sites, small) = crate::patching::binary_site_chain_partition(6);
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();

    let big = truncate_adaptive_with_budget_sites_on_lanes(
        &mut lanes,
        &big,
        &0,
        0.01,
        BudgetAllocation::Volume,
        None,
        None,
        Some(std::slice::from_ref(&sites[0])),
    )
    .unwrap();
    let small = truncate_adaptive_with_budget_sites_on_lanes(
        &mut lanes,
        &small,
        &0,
        0.01,
        BudgetAllocation::Volume,
        None,
        None,
        Some(std::slice::from_ref(&small_sites[0])),
    )
    .unwrap();
    assert_eq!(big.len(), 2);
    assert_eq!(small.len(), 2);
    crate::patching::assert_binary_chain_budgets_scale(&sites, &big, &small_sites, &small);
}

#[test]
fn truncate_adaptive_with_reference_on_lanes_sums_piece_volume_in_patch_logical_order() {
    // Three disjoint patches over a 70-site binary chain: patch `a` projects
    // sites 0..=16 (site 0 to coordinate 0, site 1 to coordinate 1, the rest
    // to 0), leaving 53 free sites and volume 2^53; patches `b` and `c`
    // project all 70 sites, each with volume 1. In f64,
    // (1.0 + 1.0) + 2^53 rounds to 2^53 + 2 while (1.0 + 2^53) + 1.0 rounds
    // to 2^53, so summing `piece_volume` in `item_sites` group order would
    // reject the boundary reference `ref_total_vol = 2^53` under
    // `item_sites = Some(&[site_1])`, which orders the unit-volume group of
    // `b` and `c` (both fixing site 1 to 0) before `a` (site 1 to 1).
    // Summed in `patch_logical_key` order, every grouping accepts the
    // boundary reference and assigns bit-identical budgets.
    let (sites, tree) = crate::patching::binary_site_chain(70);
    let mut a_pairs = vec![(sites[0].clone(), 0), (sites[1].clone(), 1)];
    for site in &sites[2..17] {
        a_pairs.push((site.clone(), 0));
    }
    let b_pairs: Vec<(DynIndex, usize)> = sites.iter().map(|site| (site.clone(), 0)).collect();
    let c_pairs: Vec<(DynIndex, usize)> = std::iter::once((sites[0].clone(), 1))
        .chain(sites[1..].iter().map(|site| (site.clone(), 0)))
        .collect();
    let a = SubDomainTreeTN::new(
        tree.clone(),
        Projector::from_pairs(a_pairs).expect("site 1 has coordinate 1"),
    )
    .expect("projecting sites 0..=16 leaves a chain");
    let b = SubDomainTreeTN::new(
        tree.clone(),
        Projector::from_pairs(b_pairs).expect("every site has coordinate 0"),
    )
    .expect("projecting every site leaves a chain");
    let c = SubDomainTreeTN::new(
        tree,
        Projector::from_pairs(c_pairs).expect("every site has a coordinate"),
    )
    .expect("projecting every site leaves a chain");
    let piece =
        PartitionedTreeTN::from_subdomains(vec![a, b, c]).expect("the projectors are disjoint");

    let ref_total_vol = 2f64.powi(53);
    let mut baseline_lanes = TenferroLanes::new(vec![CpuEngine::serial()]).unwrap();
    let baseline = truncate_adaptive_with_reference_on_lanes(
        &mut baseline_lanes,
        &piece,
        &0,
        0.01,
        1.0,
        ref_total_vol,
        None,
        None,
    )
    .unwrap();
    assert_eq!(baseline.len(), 3);

    for n_lanes in [1, 2, 4] {
        for item_sites in [None, Some(std::slice::from_ref(&sites[1]))] {
            let mut lanes =
                TenferroLanes::new((0..n_lanes).map(|_| CpuEngine::serial()).collect()).unwrap();
            let truncated = truncate_adaptive_with_reference_on_lanes(
                &mut lanes,
                &piece,
                &0,
                0.01,
                1.0,
                ref_total_vol,
                None,
                item_sites,
            )
            .unwrap_or_else(|error| {
                panic!("n_lanes={n_lanes}, item_sites={item_sites:?}: {error}")
            });
            assert_eq!(
                truncated.len(),
                baseline.len(),
                "n_lanes={n_lanes}, item_sites={item_sites:?}"
            );
            for (projector, baseline_patch) in baseline.iter() {
                let patch = truncated
                    .get(projector)
                    .unwrap_or_else(|| panic!("n_lanes={n_lanes}, item_sites={item_sites:?}"));
                assert_eq!(
                    patch.budget_squared(),
                    baseline_patch.budget_squared(),
                    "n_lanes={n_lanes}, item_sites={item_sites:?}"
                );
            }
        }
    }
}

#[test]
fn grouped_volume_budget_on_lanes_splits_large_patch_volumes() {
    let (sites, partition) = crate::patching::binary_site_chain_partition(70);
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let result = truncate_adaptive_with_budget_sites_on_lanes(
        &mut lanes,
        &partition,
        &0,
        0.01,
        BudgetAllocation::Volume,
        None,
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
