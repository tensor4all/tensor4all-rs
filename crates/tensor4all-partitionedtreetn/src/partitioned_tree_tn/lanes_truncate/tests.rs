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
    // 70 unprojected binary sites per patch: the volume product 2^69 and the
    // volume sum 3 * 2^68 both overflow usize, so the lanes truncation fails
    // on any representation that keeps patch volumes in usize.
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
