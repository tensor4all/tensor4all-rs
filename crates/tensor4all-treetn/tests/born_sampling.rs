use num_complex::{Complex32, Complex64};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use tensor4all_core::{ColMajorArray, DynIndex, IdxTensor, Scalar};
use tensor4all_tensorbackend::{explicit::Session, CpuBackend, StorageScalar};
use tensor4all_treetn::{BornSampler, TreeTN, TreeTNOperationError};

#[test]
fn born_sampling_two_site_exact_support() -> anyhow::Result<()> {
    let left = ColMajorArray::new(vec![2.0_f64, 0.0, 0.0, 1.0], vec![1, 2, 2])?;
    let right = ColMajorArray::new(vec![1.0_f64, 0.0, 0.0, 1.0], vec![2, 2, 1])?;
    let (chain, sites) = TreeTN::from_chain_cores(vec![left, right])?;
    let mut cpu = CpuBackend::with_threads(1)?;
    let mut session = Session::new(cpu.engine_mut());
    let sampler = BornSampler::<f64>::prepare(&chain, &sites, &mut session)?;
    let mut rng = ChaCha8Rng::seed_from_u64(39);
    let samples = sampler.sample_batched(64, &mut rng)?;
    assert_eq!(samples.len(), 64);
    for draw in samples {
        let expected: f64 = match draw.indices.as_slice() {
            [0, 0] => 0.8,
            [1, 1] => 0.2,
            indices => anyhow::bail!("drawn configuration outside support: {indices:?}"),
        };
        assert!((draw.log_probability - expected.ln()).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn born_sampling_one_site_is_invariant_under_extreme_scales() -> anyhow::Result<()> {
    for scale in [1.0, 1e-200, 1e200] {
        let core = ColMajorArray::new(vec![0.0, 3.0 * scale, 4.0 * scale], vec![1, 3, 1])?;
        let (chain, sites) = TreeTN::from_chain_cores(vec![core])?;
        let mut cpu = CpuBackend::with_threads(1)?;
        let sampler =
            BornSampler::<f64>::prepare(&chain, &sites, &mut Session::new(cpu.engine_mut()))?;
        let mut rng = ChaCha8Rng::seed_from_u64(53);
        let mut seen = [false; 3];
        for draw in sampler.sample_batched(64, &mut rng)? {
            let expected: f64 = match draw.indices.as_slice() {
                [1] => 9.0 / 25.0,
                [2] => 16.0 / 25.0,
                indices => anyhow::bail!("drawn configuration outside support: {indices:?}"),
            };
            seen[draw.indices[0]] = true;
            assert!((draw.log_probability - expected.ln()).abs() < 1e-12);
        }
        assert_eq!(seen, [false, true, true]);
    }
    Ok(())
}

#[test]
fn born_sampling_empty_batch_preserves_the_callers_rng() -> anyhow::Result<()> {
    let core = ColMajorArray::new(vec![3.0_f64, 4.0], vec![1, 2, 1])?;
    let (chain, sites) = TreeTN::from_chain_cores(vec![core])?;
    let mut cpu = CpuBackend::with_threads(1)?;
    let sampler = BornSampler::<f64>::prepare(&chain, &sites, &mut Session::new(cpu.engine_mut()))?;
    let mut rng = ChaCha8Rng::seed_from_u64(59);
    let mut cloned = rng.clone();

    assert!(sampler.sample_batched(0, &mut rng)?.is_empty());
    assert_eq!(rng.random::<u64>(), cloned.random::<u64>());
    let draws = sampler.sample_batched(32, &mut rng)?;
    let repeated = sampler.sample_batched(32, &mut cloned)?;
    assert_eq!(draws.len(), 32);
    assert_eq!(repeated.len(), 32);
    for (draw, repeat) in draws.iter().zip(&repeated) {
        assert_eq!(draw.indices, repeat.indices);
        assert_eq!(draw.log_probability, repeat.log_probability);
    }
    assert!(matches!(
        sampler.sample_batched(usize::MAX, &mut rng),
        Err(TreeTNOperationError::InvalidConfiguration { .. })
    ));
    assert_eq!(rng.random::<u64>(), cloned.random::<u64>());
    Ok(())
}

#[test]
fn born_sampling_long_product_ignores_cumulative_common_scale() -> anyhow::Result<()> {
    for scale in [1e-3, 100.0] {
        let core = ColMajorArray::new(vec![scale, scale], vec![1, 2, 1])?;
        let (chain, sites) = TreeTN::from_chain_cores(vec![core; 192])?;
        let mut cpu = CpuBackend::with_threads(1)?;
        let sampler =
            BornSampler::<f64>::prepare(&chain, &sites, &mut Session::new(cpu.engine_mut()))?;
        let mut rng = ChaCha8Rng::seed_from_u64(61);
        for draw in sampler.sample_batched(4, &mut rng)? {
            assert_eq!(draw.indices.len(), 192);
            assert!(draw.indices.iter().all(|&index| index < 2));
            assert!((draw.log_probability + 192.0 * std::f64::consts::LN_2).abs() < 1e-11);
        }
    }
    Ok(())
}

#[test]
fn born_sampling_long_bonded_chain_ignores_cumulative_common_scale() -> anyhow::Result<()> {
    const LENGTH: usize = 192;
    for scale in [1.0, 32.0, 1e-3] {
        // The two end indices share a bit. Each middle physical index leaves the
        // bit unchanged, so the 2^(LENGTH - 1) supported configurations are uniform.
        let left = ColMajorArray::new(vec![scale, 0.0, 0.0, scale], vec![1, 2, 2])?;
        let middle = ColMajorArray::new(
            vec![scale, 0.0, scale, 0.0, 0.0, scale, 0.0, scale],
            vec![2, 2, 2],
        )?;
        let right = ColMajorArray::new(vec![scale, 0.0, 0.0, scale], vec![2, 2, 1])?;
        let mut cores = vec![left];
        cores.extend(std::iter::repeat_n(middle, LENGTH - 2));
        cores.push(right);
        let (chain, sites) = TreeTN::from_chain_cores(cores)?;
        let mut cpu = CpuBackend::with_threads(1)?;
        let sampler =
            BornSampler::<f64>::prepare(&chain, &sites, &mut Session::new(cpu.engine_mut()))?;
        let mut rng = ChaCha8Rng::seed_from_u64(73);
        for draw in sampler.sample_batched(4, &mut rng)? {
            assert_eq!(draw.indices.len(), LENGTH);
            assert!(draw.indices.iter().all(|&index| index < 2));
            assert_eq!(draw.indices[0], draw.indices[LENGTH - 1]);
            let expected_log_probability = -((LENGTH - 1) as f64) * std::f64::consts::LN_2;
            assert!((draw.log_probability - expected_log_probability).abs() < 1e-11);
        }
    }
    Ok(())
}

#[test]
fn born_sampling_gauge_preserves_joint_probabilities() -> anyhow::Result<()> {
    check_two_site_scalars(4.0, 0.5, 0.5, 2.0, 1e-12)
}

#[test]
fn born_sampling_reciprocal_extreme_gauge_preserves_both_branches() -> anyhow::Result<()> {
    for large in [1e200_f64, 1e155, 1e300] {
        let small = large.recip();
        let left = ColMajorArray::new(vec![large, 0.0, 0.0, small], vec![1, 2, 2])?;
        let right = ColMajorArray::new(vec![small, 0.0, 0.0, large], vec![2, 2, 1])?;
        let (chain, sites) = TreeTN::from_chain_cores(vec![left, right])?;
        let mut cpu = CpuBackend::with_threads(1)?;
        let sampler =
            BornSampler::<f64>::prepare(&chain, &sites, &mut Session::new(cpu.engine_mut()))?;
        let mut rng = ChaCha8Rng::seed_from_u64(79);
        let mut seen = [false; 2];
        for draw in sampler.sample_batched(64, &mut rng)? {
            let branch = match draw.indices.as_slice() {
                [0, 0] => 0,
                [1, 1] => 1,
                indices => anyhow::bail!("drawn configuration outside support: {indices:?}"),
            };
            seen[branch] = true;
            assert_log_probability(draw.log_probability, 0.5, 1e-12);
        }
        assert_eq!(seen, [true, true]);
    }
    Ok(())
}

#[test]
fn born_sampling_large_qr_norm_uses_a_bounded_scale() -> anyhow::Result<()> {
    check_large_qr_norm(1e-300)
}

#[test]
fn born_sampling_rank_one_qr_norm_with_a_subnormal_entry() -> anyhow::Result<()> {
    check_large_qr_norm(f64::from_bits(1))
}

#[test]
fn born_sampling_balances_a_large_bond_slice_with_subnormal_compensation() -> anyhow::Result<()> {
    let large = 1.3e308_f64;
    let small = f64::from_bits(1);
    let left = ColMajorArray::new(vec![small, 0.0, 0.0, large], vec![1, 2, 2])?;
    let right = ColMajorArray::new(vec![large, 0.0, large, 0.0, 0.0, small], vec![2, 3, 1])?;
    let (chain, sites) = TreeTN::from_chain_cores(vec![left, right])?;
    let mut cpu = CpuBackend::with_threads(1)?;
    let sampler = BornSampler::<f64>::prepare(&chain, &sites, &mut Session::new(cpu.engine_mut()))?;
    let mut rng = ChaCha8Rng::seed_from_u64(91);
    // Each supported amplitude is the same finite product of large and small.
    let mut seen = [false; 3];
    for draw in sampler.sample_batched(64, &mut rng)? {
        let branch = match draw.indices.as_slice() {
            [0, 0] => 0,
            [0, 1] => 1,
            [1, 2] => 2,
            indices => anyhow::bail!("drawn configuration outside support: {indices:?}"),
        };
        seen[branch] = true;
        assert_log_probability(draw.log_probability, 1.0 / 3.0, 1e-12);
    }
    assert_eq!(seen, [true; 3]);
    Ok(())
}

#[test]
fn born_sampling_reports_qr_range_when_a_saturated_slice_cannot_be_rescaled() -> anyhow::Result<()>
{
    let subnormal = f64::from_bits(1);
    let mut cpu = CpuBackend::with_threads(1)?;
    let mut session = Session::new(cpu.engine_mut());

    for (large, small) in [(1e200, subnormal), (1.3e308, 0.0), (1.3e308, subnormal)] {
        let left = ColMajorArray::new(vec![1.0, 0.0, 0.0, large], vec![1, 2, 2])?;
        let right = ColMajorArray::new(
            vec![large, 0.0, large, 0.0, small, 0.0, 0.0, 1.0],
            vec![2, 4, 1],
        )?;
        let (chain, sites) = TreeTN::from_chain_cores(vec![left, right])?;
        let dense = chain
            .contract_to_tensor()?
            .permute_indices(&sites)?
            .to_vec::<f64>()?;
        assert_eq!(dense, [large, 0.0, large, 0.0, small, 0.0, 0.0, large]);

        let prepared = BornSampler::<f64>::prepare(&chain, &sites, &mut session);
        if large == 1.3e308 && small == subnormal {
            let error = prepared.expect_err("unrescalable QR slice must fail at preparation");
            assert!(matches!(
                error,
                TreeTNOperationError::InvalidConfiguration { .. }
            ));
            let message = format!("{error:#}");
            assert!(message.contains("QR numerical range"), "{message}");
            assert!(message.contains("core 1"), "{message}");
            assert!(message.contains("bond direction 0"), "{message}");
            continue;
        }

        let mut rng = ChaCha8Rng::seed_from_u64(39);
        let mut seen = [false; 3];
        for draw in prepared?.sample_batched(64, &mut rng)? {
            let branch = match draw.indices.as_slice() {
                [0, 0] => 0,
                [0, 1] => 1,
                [1, 3] => 2,
                indices => {
                    anyhow::bail!("drawn configuration outside numerical support: {indices:?}")
                }
            };
            seen[branch] = true;
            assert_log_probability(draw.log_probability, 1.0 / 3.0, 1e-12);
        }
        assert_eq!(seen, [true; 3]);
    }
    Ok(())
}

fn check_large_qr_norm(tiny: f64) -> anyhow::Result<()> {
    let left = ColMajorArray::new(vec![0.5_f64, 0.5], vec![1, 2, 1])?;
    let right = ColMajorArray::new(vec![1.3e308_f64, 1.3e308, tiny], vec![1, 3, 1])?;
    let (chain, sites) = TreeTN::from_chain_cores(vec![left, right])?;
    let mut cpu = CpuBackend::with_threads(1)?;
    let sampler = BornSampler::<f64>::prepare(&chain, &sites, &mut Session::new(cpu.engine_mut()))?;
    let mut rng = ChaCha8Rng::seed_from_u64(89);
    let mut seen = [[false; 2]; 2];
    for draw in sampler.sample_batched(64, &mut rng)? {
        let [x @ 0..=1, y @ 0..=1] = draw.indices.as_slice() else {
            anyhow::bail!(
                "drawn configuration outside numerical support: {:?}",
                draw.indices
            );
        };
        seen[*x][*y] = true;
        assert_log_probability(draw.log_probability, 0.25, 1e-12);
    }
    assert_eq!(seen, [[true; 2]; 2]);
    Ok(())
}

#[test]
fn born_sampling_complex_amplitudes_use_squared_moduli() -> anyhow::Result<()> {
    check_two_site_scalars(
        Complex64::new(0.0, 2.0),
        Complex64::new(-1.0, 0.0),
        Complex64::new(1.0, 0.0),
        Complex64::new(1.0, 0.0),
        1e-12,
    )
}

#[test]
fn born_sampling_f32_uses_native_storage() -> anyhow::Result<()> {
    check_two_site_scalars(2.0_f32, 1.0, 1.0, 1.0, 1e-6)
}

#[test]
fn born_sampling_complex32_uses_native_storage() -> anyhow::Result<()> {
    check_two_site_scalars(
        Complex32::new(0.0, 2.0),
        Complex32::new(-1.0, 0.0),
        Complex32::new(1.0, 0.0),
        Complex32::new(1.0, 0.0),
        1e-6,
    )
}

fn check_two_site_scalars<T: Scalar + StorageScalar>(
    left_first: T,
    left_second: T,
    right_first: T,
    right_second: T,
    tolerance: f64,
) -> anyhow::Result<()> {
    let zero = T::zero();
    let left = ColMajorArray::new(vec![left_first, zero, zero, left_second], vec![1, 2, 2])?;
    let right = ColMajorArray::new(vec![right_first, zero, zero, right_second], vec![2, 2, 1])?;
    let (chain, sites) = TreeTN::from_chain_cores(vec![left, right])?;
    let mut cpu = CpuBackend::with_threads(1)?;
    let sampler = BornSampler::<T>::prepare(&chain, &sites, &mut Session::new(cpu.engine_mut()))?;
    let mut rng = ChaCha8Rng::seed_from_u64(39);
    let mut seen = [false; 2];
    for draw in sampler.sample_batched(64, &mut rng)? {
        let expected: f64 = match draw.indices.as_slice() {
            [0, 0] => 0.8,
            [1, 1] => 0.2,
            indices => anyhow::bail!("drawn configuration outside support: {indices:?}"),
        };
        seen[draw.indices[0]] = true;
        assert_log_probability(draw.log_probability, expected, tolerance);
    }
    assert_eq!(seen, [true, true]);
    Ok(())
}

fn assert_log_probability(actual: f64, probability: f64, tolerance: f64) {
    let expected = probability.ln();
    assert!(
        (actual - expected).abs() < tolerance,
        "{actual} vs {expected}"
    );
}

#[test]
fn born_sampling_rejects_invalid_amplitudes_and_empty_chains() -> anyhow::Result<()> {
    let mut cpu = CpuBackend::with_threads(1)?;
    let mut session = Session::new(cpu.engine_mut());
    let (empty, sites) = TreeTN::from_chain_cores::<f64>(vec![])?;
    assert!(matches!(
        BornSampler::<f64>::prepare(&empty, &sites, &mut session),
        Err(TreeTNOperationError::InvalidConfiguration { .. })
    ));
    for value in [0.0, f64::NAN, f64::INFINITY] {
        let core = ColMajorArray::new(vec![value, 0.0], vec![1, 2, 1])?;
        let (chain, sites) = TreeTN::from_chain_cores(vec![core])?;
        assert!(matches!(
            BornSampler::<f64>::prepare(&chain, &sites, &mut session),
            Err(TreeTNOperationError::InvalidConfiguration { .. })
        ));
    }
    let core = ColMajorArray::new(vec![Complex64::new(1.0, f64::INFINITY)], vec![1, 1, 1])?;
    let (chain, sites) = TreeTN::from_chain_cores(vec![core])?;
    assert!(matches!(
        BornSampler::<Complex64>::prepare(&chain, &sites, &mut session),
        Err(TreeTNOperationError::InvalidConfiguration { .. })
    ));
    Ok(())
}

#[test]
fn born_sampling_rejects_a_zero_contraction_of_nonzero_cores() -> anyhow::Result<()> {
    let left = ColMajorArray::new(vec![1.0_f64, 1.0], vec![1, 1, 2])?;
    let right = ColMajorArray::new(vec![1.0_f64, -1.0], vec![2, 1, 1])?;
    let (chain, sites) = TreeTN::from_chain_cores(vec![left, right])?;
    let mut cpu = CpuBackend::with_threads(1)?;
    let mut session = Session::new(cpu.engine_mut());
    assert!(matches!(
        BornSampler::<f64>::prepare(&chain, &sites, &mut session),
        Err(TreeTNOperationError::InvalidConfiguration { .. })
    ));
    Ok(())
}

#[test]
fn born_sampling_rejects_wrong_site_order() -> anyhow::Result<()> {
    let core = ColMajorArray::new(vec![1.0_f64, 2.0], vec![1, 2, 1])?;
    let (chain, mut sites) = TreeTN::from_chain_cores(vec![core.clone(), core])?;
    sites.reverse();
    let mut cpu = CpuBackend::with_threads(1)?;
    let mut session = Session::new(cpu.engine_mut());
    assert!(matches!(
        BornSampler::<f64>::prepare(&chain, &sites, &mut session),
        Err(TreeTNOperationError::InvalidConfiguration { .. })
    ));
    Ok(())
}

#[test]
fn born_sampling_rejects_a_tree_with_three_leaves() -> anyhow::Result<()> {
    let sites: Vec<_> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let bonds = [
        DynIndex::new_bond(1)?,
        DynIndex::new_bond(1)?,
        DynIndex::new_bond(1)?,
    ];
    let center_indices = std::iter::once(sites[0].clone())
        .chain(bonds.iter().cloned())
        .collect();
    let mut tensors = vec![IdxTensor::from_dense_compact(
        center_indices,
        vec![1.0_f64, 2.0],
    )?];
    for (site, bond) in sites[1..].iter().zip(bonds) {
        tensors.push(IdxTensor::from_dense_compact(
            vec![bond, site.clone()],
            vec![1.0_f64, 2.0],
        )?);
    }
    let tree = TreeTN::from_tensors(tensors, vec![0, 1, 2, 3])?;
    let mut cpu = CpuBackend::with_threads(1)?;
    let mut session = Session::new(cpu.engine_mut());
    assert!(matches!(
        BornSampler::<f64>::prepare(&tree, &sites, &mut session),
        Err(TreeTNOperationError::InvalidGraph { .. })
    ));
    Ok(())
}

#[test]
fn born_sampling_matches_exhaustive_enumeration_of_complex_amplitudes() -> anyhow::Result<()> {
    let zero = Complex64::new(0.0, 0.0);
    let one = Complex64::new(1.0, 0.0);
    let i = Complex64::new(0.0, 1.0);
    let left = [[one, i], [one, -i]];
    let right = [[one, i], [one, -i], [one, zero]];
    let dense = left.map(|[l0, l1]| right.map(|[r0, r1]| (l0 * r0 + l1 * r1).norm_sqr()));
    assert_eq!(dense, [[0.0, 4.0, 1.0], [4.0, 0.0, 1.0]]);
    let norm: f64 = dense.iter().flatten().sum();

    let a = ColMajorArray::new(vec![one, one, i, -i], vec![1, 2, 2])?;
    let b = ColMajorArray::new(right.into_iter().flatten().collect(), vec![2, 3, 1])?;
    let (chain, sites) = TreeTN::from_chain_cores(vec![a, b])?;
    let mut cpu = CpuBackend::with_threads(1)?;
    let sampler =
        BornSampler::<Complex64>::prepare(&chain, &sites, &mut Session::new(cpu.engine_mut()))?;
    let mut rng = ChaCha8Rng::seed_from_u64(30);
    let mut seen = [[false; 3]; 2];

    for draw in sampler.sample_batched(128, &mut rng)? {
        let [a, b] = draw.indices.as_slice() else {
            panic!("expected exactly two site indices");
        };
        let probability = dense[*a][*b] / norm;
        assert!(probability > 0.0, "sampled zero-mass configuration {a},{b}");
        assert_log_probability(draw.log_probability, probability, 1e-12);
        seen[*a][*b] = true;
    }

    assert_eq!(seen, dense.map(|row| row.map(|weight| weight > 0.0)));
    Ok(())
}

#[test]
fn born_sampling_reports_accurate_subnormal_f32_log_for_a_draw() -> anyhow::Result<()> {
    let large = 2.0_f32.powi(120);
    let small = 3.0_f32 * 2.0_f32.powi(-30);
    let rare_log = 2.0 * (f64::from(small).ln() - f64::from(large).ln());
    let draws = scripted_bond_free_draws(vec![0.0, small, large])?;
    assert_eq!(draws[0].indices, [0, 1]);
    assert_eq!(draws[1].indices, [0, 2]);
    let actual = draws[0].log_probability;
    assert!((actual - rare_log).abs() < 1e-11, "{actual} vs {rare_log}");
    assert!(draws[1].log_probability.abs() < 1e-12);
    Ok(())
}

#[test]
fn born_sampling_bond_free_f32_skips_exact_zero_with_tiny_branch() -> anyhow::Result<()> {
    let large = 2.0_f32.powi(115);
    let small = 3.0_f32 * 2.0_f32.powi(-30);
    let rare_log = 2.0 * (f64::from(small).ln() - f64::from(large).ln()) - 2.0_f64.ln();
    let draws = scripted_bond_free_draws(vec![0.0, small, large, large])?;
    assert_eq!(draws[0].indices, [0, 1]);
    assert_eq!(draws[1].indices, [0, 3]);
    let actual = draws[0].log_probability;
    assert!((actual - rare_log).abs() < 1e-11, "{actual} vs {rare_log}");
    assert_log_probability(draws[1].log_probability, 0.5, 1e-12);
    Ok(())
}

#[test]
fn born_sampling_bond_free_f64_skips_exact_zero_with_tiny_branch() -> anyhow::Result<()> {
    let tiny = 3.0_f64 * 2.0_f64.powi(-520);
    let large = 2.0_f64.powi(505);
    // The tiny branch's linear weight is below the f64 exponent range.
    let draws = scripted_bond_free_draws(vec![0.0, tiny, 2.0 * large, 5.0 * large])?;
    assert_eq!(draws[0].indices, [0, 2]);
    assert_eq!(draws[1].indices, [0, 3]);
    assert_log_probability(draws[0].log_probability, 4.0 / 29.0, 1e-12);
    assert_log_probability(draws[1].log_probability, 25.0 / 29.0, 1e-12);
    Ok(())
}

#[test]
fn born_sampling_bond_free_ordinary_f32_skips_exact_zero() -> anyhow::Result<()> {
    let draws = scripted_bond_free_draws(vec![0.0_f32, 1.0, 2.0])?;
    assert_eq!(draws[0].indices, [0, 1]);
    assert_eq!(draws[1].indices, [0, 2]);
    assert_log_probability(draws[0].log_probability, 1.0 / 5.0, 1e-12);
    assert_log_probability(draws[1].log_probability, 4.0 / 5.0, 1e-12);
    Ok(())
}

#[test]
fn born_sampling_bond_free_f32_large_norm_accepts_nearby_inputs() -> anyhow::Result<()> {
    for small in [2.0_f32.powi(-126), 2.0_f32.powi(-125)] {
        let large = 2.0_f32.powi(127);
        let mut entries = vec![large; 17];
        entries[0] = small;
        let draws = scripted_bond_free_draws(entries)?;
        assert_eq!(draws[0].indices, [0, 0]);
        assert_eq!(draws[1].indices, [0, 16]);
        let expected = 2.0 * (f64::from(small).ln() - f64::from(large).ln()) - 16.0_f64.ln();
        assert!((draws[0].log_probability - expected).abs() < 1e-11);
        assert_log_probability(draws[1].log_probability, 1.0 / 16.0, 1e-12);
    }
    Ok(())
}

#[test]
fn born_sampling_bond_free_middle_site_preserves_bonded_blocks() -> anyhow::Result<()> {
    let first = ColMajorArray::new(vec![1.0_f64, 0.0, 0.0, 2.0], vec![1, 2, 2])?;
    let last = ColMajorArray::new(vec![1.0_f64, 0.0, 0.0, 1.0], vec![2, 2, 1])?;
    let middle = ColMajorArray::new(vec![0.0_f64, 3.0, 4.0], vec![1, 3, 1])?;
    let (chain, sites) =
        TreeTN::from_chain_cores(vec![first.clone(), last.clone(), middle, first, last])?;
    let mut cpu = CpuBackend::with_threads(1)?;
    let sampler = BornSampler::<f64>::prepare(&chain, &sites, &mut Session::new(cpu.engine_mut()))?;
    let mut rng = ChaCha8Rng::seed_from_u64(73);
    for draw in sampler.sample_batched(64, &mut rng)? {
        let [a, b, m, c, d] = draw.indices.as_slice() else {
            anyhow::bail!("unexpected configuration: {:?}", draw.indices);
        };
        assert_eq!(a, b);
        assert_eq!(c, d);
        assert_ne!(*m, 0);
        let block = [0.2, 0.8];
        let local = [0.0, 9.0 / 25.0, 16.0 / 25.0];
        assert_log_probability(
            draw.log_probability,
            block[*a] * local[*m] * block[*c],
            1e-12,
        );
    }
    Ok(())
}

fn scripted_bond_free_draws<T: Scalar + StorageScalar>(
    entries: Vec<T>,
) -> anyhow::Result<Vec<tensor4all_treetn::BornSample>> {
    struct ScriptedRng {
        words: std::array::IntoIter<u64, 4>,
    }

    impl rand::RngCore for ScriptedRng {
        fn next_u32(&mut self) -> u32 {
            panic!("unexpected 32-bit RNG draw");
        }

        fn next_u64(&mut self) -> u64 {
            self.words.next().expect("unexpected extra RNG draw")
        }

        fn fill_bytes(&mut self, _: &mut [u8]) {
            panic!("unexpected RNG byte fill");
        }
    }

    let count = entries.len();
    let left = ColMajorArray::new(vec![T::one()], vec![1, 1, 1])?;
    let right = ColMajorArray::new(entries, vec![1, count, 1])?;
    let (chain, sites) = TreeTN::from_chain_cores(vec![left, right])?;
    let mut cpu = CpuBackend::with_threads(1)?;
    let sampler = BornSampler::<T>::prepare(&chain, &sites, &mut Session::new(cpu.engine_mut()))?;
    // Each site consumes exactly one word. The second site is drawn with zero
    // and with the largest representable f64 RNG draw, respectively.
    let mut rng = ScriptedRng {
        words: [u64::MAX, 0, u64::MAX, u64::MAX].into_iter(),
    };
    let draws = sampler.sample_batched(2, &mut rng)?;
    assert_eq!(draws.len(), 2);
    assert_eq!(rng.words.next(), None);
    Ok(draws)
}
