use num_complex::Complex32;
use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_treeaci::{
    hadamard_many_with_error_check, TreeAciError, TreeAciOptions, TreeAciProductErrorCheck,
};
use tensor4all_treetn::TreeTN;

fn rank_one_binary_chain(
    sites: &[DynIndex],
    values_by_site: &[[f64; 2]],
) -> TreeTN<IdxTensor, usize> {
    assert_eq!(sites.len(), values_by_site.len());
    let bonds: Vec<_> = (0..sites.len().saturating_sub(1))
        .map(|_| DynIndex::new_dyn(1))
        .collect();
    let tensors = sites
        .iter()
        .enumerate()
        .map(|(site, physical)| {
            let indices = match (site == 0, site + 1 == sites.len()) {
                (true, false) => vec![physical.clone(), bonds[site].clone()],
                (false, true) => vec![bonds[site - 1].clone(), physical.clone()],
                (false, false) => vec![
                    bonds[site - 1].clone(),
                    physical.clone(),
                    bonds[site].clone(),
                ],
                (true, true) => vec![physical.clone()],
            };
            IdxTensor::from_dense(indices, values_by_site[site].to_vec()).unwrap()
        })
        .collect();
    TreeTN::from_tensors(tensors, (0..sites.len()).collect()).unwrap()
}

fn baseline_plus_peak_chain(sites: &[DynIndex]) -> TreeTN<IdxTensor, usize> {
    let bonds: Vec<_> = (0..sites.len() - 1).map(|_| DynIndex::new_dyn(2)).collect();
    let mut tensors = Vec::with_capacity(sites.len());
    for (site, physical) in sites.iter().enumerate() {
        let (indices, values) = if site == 0 {
            (
                vec![physical.clone(), bonds[site].clone()],
                vec![1.0_f64, 0.0, 0.0, 1.0],
            )
        } else if site + 1 == sites.len() {
            (
                vec![bonds[site - 1].clone(), physical.clone()],
                vec![1.0_f64, 0.0, 1.0, 1.0],
            )
        } else {
            (
                vec![
                    bonds[site - 1].clone(),
                    physical.clone(),
                    bonds[site].clone(),
                ],
                vec![1.0_f64, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            )
        };
        tensors.push(IdxTensor::from_dense(indices, values).unwrap());
    }
    TreeTN::from_tensors(tensors, (0..sites.len()).collect()).unwrap()
}

fn one_site<T: tensor4all_tensorbackend::TensorElement>(
    site: DynIndex,
    values: Vec<T>,
) -> TreeTN<IdxTensor, usize> {
    TreeTN::from_tensors(
        vec![IdxTensor::from_dense(vec![site], values).unwrap()],
        vec![0],
    )
    .unwrap()
}

fn binary_star(sites: &[DynIndex], values: [[Complex32; 2]; 3]) -> TreeTN<IdxTensor, usize> {
    assert_eq!(sites.len(), 3);
    let left_bond = DynIndex::new_dyn(1);
    let right_bond = DynIndex::new_dyn(1);
    let center = IdxTensor::from_dense(
        vec![sites[0].clone(), left_bond.clone(), right_bond.clone()],
        values[0].to_vec(),
    )
    .unwrap();
    let left =
        IdxTensor::from_dense(vec![left_bond, sites[1].clone()], values[1].to_vec()).unwrap();
    let right =
        IdxTensor::from_dense(vec![right_bond, sites[2].clone()], values[2].to_vec()).unwrap();
    TreeTN::from_tensors(vec![center, left, right], vec![0, 1, 2]).unwrap()
}

fn rank_two_binary_star(sites: &[DynIndex], input: usize) -> TreeTN<IdxTensor, usize> {
    let left_bond = DynIndex::new_dyn(2);
    let right_bond = DynIndex::new_dyn(2);
    let center = IdxTensor::from_dense(
        vec![sites[0].clone(), left_bond.clone(), right_bond.clone()],
        (0..8)
            .map(|flat| 0.25 + (flat * 3 + input * 5) as f64 / 16.0)
            .collect(),
    )
    .unwrap();
    let left = IdxTensor::from_dense(
        vec![left_bond, sites[1].clone()],
        (0..4)
            .map(|flat| 0.5 + (flat * 7 + input * 3) as f64 / 13.0)
            .collect(),
    )
    .unwrap();
    let right = IdxTensor::from_dense(
        vec![right_bond, sites[2].clone()],
        (0..4)
            .map(|flat| 0.75 + (flat * 5 + input * 2) as f64 / 17.0)
            .collect(),
    )
    .unwrap();
    TreeTN::from_tensors(vec![center, left, right], vec![0, 1, 2]).unwrap()
}

fn rank_two_quaternary_hub(sites: &[DynIndex], input: usize) -> TreeTN<IdxTensor, usize> {
    assert_eq!(sites.len(), 5);
    let bonds: Vec<_> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let root = IdxTensor::from_dense(
        vec![bonds[0].clone(), sites[0].clone()],
        (0..4)
            .map(|flat| 0.4 + (flat * 3 + input * 7) as f64 / 19.0)
            .collect(),
    )
    .unwrap();
    let hub = IdxTensor::from_dense(
        vec![
            sites[1].clone(),
            bonds[0].clone(),
            bonds[1].clone(),
            bonds[2].clone(),
            bonds[3].clone(),
        ],
        (0..32)
            .map(|flat| 0.3 + (flat * 5 + input * 11) as f64 / 37.0)
            .collect(),
    )
    .unwrap();
    let mut tensors = vec![root, hub];
    tensors.extend((2..5).map(|site| {
        IdxTensor::from_dense(
            vec![bonds[site - 1].clone(), sites[site].clone()],
            (0..4)
                .map(|flat| 0.6 + (flat * 7 + input * 3 + site) as f64 / 23.0)
                .collect(),
        )
        .unwrap()
    }));
    TreeTN::from_tensors(tensors, (0..5).collect()).unwrap()
}

fn rank_three_degree_three_tree(sites: &[DynIndex], input: usize) -> TreeTN<IdxTensor, usize> {
    assert_eq!(sites.len(), 4);
    let dimensions = [[2, 2, 3], [3, 2, 2], [2, 3, 2]][input];
    let bonds = dimensions
        .iter()
        .map(|dim| DynIndex::new_dyn(*dim))
        .collect::<Vec<_>>();
    let values = |count: usize, salt: usize| {
        (0..count)
            .map(|flat| 0.25 + ((flat * 7 + salt * 3) % 19) as f64 / 23.0)
            .collect::<Vec<_>>()
    };
    let root = IdxTensor::from_dense(
        vec![sites[0].clone(), bonds[0].clone()],
        values(2 * dimensions[0], input),
    )
    .unwrap();
    let hub = IdxTensor::from_dense(
        vec![
            sites[1].clone(),
            bonds[0].clone(),
            bonds[1].clone(),
            bonds[2].clone(),
        ],
        values(2 * dimensions.iter().product::<usize>(), input + 1),
    )
    .unwrap();
    let left = IdxTensor::from_dense(
        vec![bonds[1].clone(), sites[2].clone()],
        values(2 * dimensions[1], input + 2),
    )
    .unwrap();
    let right = IdxTensor::from_dense(
        vec![bonds[2].clone(), sites[3].clone()],
        values(2 * dimensions[2], input + 3),
    )
    .unwrap();
    TreeTN::from_tensors(vec![root, hub, left, right], vec![0, 1, 2, 3]).unwrap()
}

fn check(n_probes: usize, relative_tolerance: f64) -> TreeAciProductErrorCheck {
    TreeAciProductErrorCheck {
        n_probes,
        relative_tolerance,
    }
}

#[test]
fn detects_a_peak_missed_by_the_guard_and_repeats_exactly_for_a_fixed_seed() {
    const N: usize = 21;
    let sites: Vec<_> = (0..N).map(|_| DynIndex::new_dyn(2)).collect();
    let target_values = vec![[0.0, 1.0]; N];
    let input = rank_one_binary_chain(&sites, &target_values);
    let mut zero_values = vec![[1.0, 1.0]; N];
    zero_values[N / 2] = [0.0, 0.0];
    let initial_guess = rank_one_binary_chain(&sites, &zero_values);
    let options = TreeAciOptions {
        tolerance: 1e-12,
        max_bond_dim: Some(4),
        max_sweeps: 5,
        min_sweeps: 5,
        initial_guess: Some(initial_guess),
        rng_seed: 0,
        ..TreeAciOptions::default()
    };
    let inputs = [input.clone(), input];

    let run = || {
        hadamard_many_with_error_check::<f64, _>(&inputs, &options, &check(10, 0.0)).unwrap_err()
    };
    let first = run();
    let second = run();
    assert_eq!(first.to_string(), second.to_string());
    assert!(matches!(
        first,
        TreeAciError::ProductErrorCheckFailed {
            estimated_relative_error,
            relative_tolerance,
            n_probes: 10,
        } if (estimated_relative_error - 1.0).abs() < 1e-12 && relative_tolerance == 0.0
    ));
}

#[test]
fn detects_a_missing_peak_above_a_nonzero_baseline() {
    const N: usize = 21;
    let sites: Vec<_> = (0..N).map(|_| DynIndex::new_dyn(2)).collect();
    let input = baseline_plus_peak_chain(&sites);
    let initial_guess = rank_one_binary_chain(&sites, &[[1.0, 1.0]; N]);
    let options = TreeAciOptions {
        tolerance: 1e-12,
        max_bond_dim: Some(4),
        max_sweeps: 5,
        min_sweeps: 5,
        initial_guess: Some(initial_guess),
        rng_seed: 0,
        ..TreeAciOptions::default()
    };
    let error = hadamard_many_with_error_check::<f64, _>(
        &[input.clone(), input],
        &options,
        &check(10, 1e-3),
    )
    .unwrap_err();
    assert!(matches!(
        error,
        TreeAciError::ProductErrorCheckFailed {
            estimated_relative_error,
            relative_tolerance: 1e-3,
            n_probes: 10,
        } if estimated_relative_error > 1e-3
    ));
}

#[test]
fn accepts_an_exact_f32_product() {
    let site = DynIndex::new_dyn(3);
    let a = one_site(site.clone(), vec![2.0_f32, -3.0, 4.0]);
    let b = one_site(site, vec![5.0_f32, 7.0, -2.0]);
    let result = hadamard_many_with_error_check::<f32, _>(
        &[a, b],
        &TreeAciOptions::default(),
        &check(8, 1e-5),
    )
    .unwrap();
    assert_eq!(
        result.tree.to_dense().unwrap().to_vec::<f32>().unwrap(),
        vec![10.0, -21.0, -8.0]
    );
}

#[test]
fn accepts_an_exact_f64_product_with_zero_relative_tolerance() {
    let site = DynIndex::new_dyn(3);
    let a = one_site(site.clone(), vec![2.0_f64, -3.0, 4.0]);
    let b = one_site(site, vec![5.0_f64, 7.0, -2.0]);
    let result = hadamard_many_with_error_check::<f64, _>(
        &[a, b],
        &TreeAciOptions::default(),
        &check(8, 0.0),
    )
    .unwrap();
    assert_eq!(
        result.tree.to_dense().unwrap().to_vec::<f64>().unwrap(),
        vec![10.0, -21.0, -8.0]
    );
}

#[test]
fn accepts_exact_f64_products_at_small_and_large_scales() {
    for scale in [1.0e-250_f64, 1.0e150_f64] {
        let site = DynIndex::new_dyn(2);
        let a = one_site(site.clone(), vec![scale, 2.0 * scale]);
        let ones = one_site(site, vec![1.0_f64, 1.0]);
        let result = hadamard_many_with_error_check::<f64, _>(
            &[a, ones],
            &TreeAciOptions::default(),
            &check(16, 1.0e-12),
        )
        .unwrap();
        assert_eq!(
            result.tree.to_dense().unwrap().to_vec::<f64>().unwrap(),
            vec![scale, 2.0 * scale]
        );
    }
}

#[test]
fn checks_a_rank_two_product_on_a_branching_tree_against_dense_reference() {
    let sites: Vec<_> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let inputs = [
        rank_two_binary_star(&sites, 0),
        rank_two_binary_star(&sites, 1),
    ];
    let dense_inputs = inputs
        .iter()
        .map(|tree| tree.to_dense().unwrap().to_vec::<f64>().unwrap())
        .collect::<Vec<_>>();
    let expected = (0..8)
        .map(|flat| dense_inputs.iter().map(|values| values[flat]).product())
        .collect::<Vec<f64>>();
    let options = TreeAciOptions {
        tolerance: 1.0e-10,
        max_bond_dim: Some(16),
        max_sweeps: 8,
        min_sweeps: 2,
        ..TreeAciOptions::default()
    };
    let result =
        hadamard_many_with_error_check::<f64, _>(&inputs, &options, &check(32, 1.0e-5)).unwrap();
    let actual = result.tree.to_dense().unwrap().to_vec::<f64>().unwrap();
    let max_error = actual
        .iter()
        .zip(&expected)
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0, f64::max);
    assert!(max_error < 1.0e-8, "dense max error: {max_error:e}");
}

#[test]
fn checks_a_rank_two_product_at_a_degree_four_hub_against_dense_reference() {
    let sites: Vec<_> = (0..5).map(|_| DynIndex::new_dyn(2)).collect();
    let inputs = [
        rank_two_quaternary_hub(&sites, 0),
        rank_two_quaternary_hub(&sites, 1),
    ];
    let dense_inputs = inputs
        .iter()
        .map(|tree| tree.to_dense().unwrap().to_vec::<f64>().unwrap())
        .collect::<Vec<_>>();
    let expected = (0..32)
        .map(|flat| dense_inputs.iter().map(|values| values[flat]).product())
        .collect::<Vec<f64>>();
    let options = TreeAciOptions {
        tolerance: 1.0e-11,
        max_bond_dim: Some(16),
        max_sweeps: 12,
        min_sweeps: 3,
        ..TreeAciOptions::default()
    };
    let result =
        hadamard_many_with_error_check::<f64, _>(&inputs, &options, &check(32, 1.0e-5)).unwrap();
    let actual = result.tree.to_dense().unwrap().to_vec::<f64>().unwrap();
    let max_error = actual
        .iter()
        .zip(&expected)
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0, f64::max);
    assert!(max_error < 1.0e-8, "dense max error: {max_error:e}");
}

#[test]
fn checks_a_three_input_product_at_a_degree_three_hub_against_dense_reference() {
    let sites: Vec<_> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let inputs = [
        rank_three_degree_three_tree(&sites, 0),
        rank_three_degree_three_tree(&sites, 1),
        rank_three_degree_three_tree(&sites, 2),
    ];
    let dense_inputs = inputs
        .iter()
        .map(|tree| tree.to_dense().unwrap().to_vec::<f64>().unwrap())
        .collect::<Vec<_>>();
    let expected = (0..16)
        .map(|flat| dense_inputs.iter().map(|values| values[flat]).product())
        .collect::<Vec<f64>>();
    let options = TreeAciOptions {
        tolerance: 1.0e-11,
        max_bond_dim: Some(16),
        max_sweeps: 12,
        min_sweeps: 3,
        ..TreeAciOptions::default()
    };
    let result =
        hadamard_many_with_error_check::<f64, _>(&inputs, &options, &check(32, 1.0e-5)).unwrap();
    let actual = result.tree.to_dense().unwrap().to_vec::<f64>().unwrap();
    let max_error = actual
        .iter()
        .zip(&expected)
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0, f64::max);
    assert!(max_error < 1.0e-8, "dense max error: {max_error:e}");
}

#[test]
fn rejects_invalid_probe_counts_and_relative_tolerances() {
    let site = DynIndex::new_dyn(1);
    let input = one_site(site, vec![2.0_f64]);
    let invalid_checks = [
        check(0, 1.0e-3),
        check(1, -1.0),
        check(1, f64::NAN),
        check(1, f64::INFINITY),
    ];
    for check in invalid_checks {
        assert!(matches!(
            hadamard_many_with_error_check::<f64, _>(
                std::slice::from_ref(&input),
                &TreeAciOptions::default(),
                &check,
            ),
            Err(TreeAciError::InvalidOption { .. })
        ));
    }
}

#[test]
fn supports_three_complex_inputs_on_a_branching_tree() {
    let sites: Vec<_> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let values = [
        [
            [Complex32::new(1.0, 1.0), Complex32::new(2.0, -1.0)],
            [Complex32::new(1.0, 0.0), Complex32::new(0.0, 1.0)],
            [Complex32::new(2.0, 0.0), Complex32::new(1.0, -1.0)],
        ],
        [
            [Complex32::new(2.0, -1.0), Complex32::new(1.0, 1.0)],
            [Complex32::new(0.5, 0.5), Complex32::new(1.0, 0.0)],
            [Complex32::new(1.0, 0.0), Complex32::new(0.0, 2.0)],
        ],
        [
            [Complex32::new(1.0, 0.0), Complex32::new(-1.0, 1.0)],
            [Complex32::new(1.0, -1.0), Complex32::new(2.0, 0.0)],
            [Complex32::new(0.0, 1.0), Complex32::new(1.0, 1.0)],
        ],
    ];
    let inputs = [
        binary_star(&sites, values[0]),
        binary_star(&sites, values[1]),
        binary_star(&sites, values[2]),
    ];

    let result = hadamard_many_with_error_check::<Complex32, _>(
        &inputs,
        &TreeAciOptions::default(),
        &check(16, 1e-5),
    )
    .unwrap();
    let local_products = std::array::from_fn::<_, 3, _>(|site| {
        std::array::from_fn::<_, 2, _>(|coordinate| {
            values[0][site][coordinate] * values[1][site][coordinate] * values[2][site][coordinate]
        })
    });
    let expected = (0..8)
        .map(|flat| {
            (0..3).fold(Complex32::new(1.0, 0.0), |product, site| {
                product * local_products[site][(flat >> site) & 1]
            })
        })
        .collect::<Vec<_>>();
    let actual = result
        .tree
        .to_dense()
        .unwrap()
        .to_vec::<Complex32>()
        .unwrap();
    assert!(actual
        .iter()
        .zip(expected)
        .all(|(actual, expected)| (*actual - expected).norm() < 1e-5));
}

#[test]
fn rejects_a_zero_product_norm() {
    let site = DynIndex::new_dyn(2);
    let zero = one_site(site, vec![0.0_f32, 0.0]);
    let error = hadamard_many_with_error_check::<f32, _>(
        &[zero],
        &TreeAciOptions::default(),
        &check(4, 1e-3),
    )
    .unwrap_err();
    assert!(matches!(
        error,
        TreeAciError::ProductErrorCheckInvalidProductNorm {
            estimated_norm: 0.0
        }
    ));
}
