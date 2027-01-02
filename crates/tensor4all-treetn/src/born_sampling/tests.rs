use num_complex::Complex32;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use tensor4all_core::ColMajorArray;
use tensor4all_tensorbackend::{explicit::Session, CpuBackend};

use super::*;
use crate::TreeTN;

#[test]
fn select_positive_uses_strict_boundaries() {
    let weights = [0.0, 4.0, 1.0, 0.0];
    assert_eq!(select_positive(weights, 0.0), Some(1));
    assert_eq!(select_positive(weights, 4.0), Some(2));
    assert_eq!(select_positive(weights, 5.0), Some(2));
    assert_eq!(select_positive([0.0, 0.0], 0.0), None);
}

#[test]
fn bounded_rescaling_preserves_normal_components() -> anyhow::Result<()> {
    let large = 2.0_f32.powi(100);
    let small = 2.0_f32.powi(-100);
    let unbalanced = Complex32::new(large, -small);
    let balanced = Complex32::new(large, -large);
    let subnormal = Complex32::new(large, -f32::from_bits(1));
    for (value, expected) in [
        (
            unbalanced,
            Complex32::new(2.0_f32.powi(74), -f32::MIN_POSITIVE),
        ),
        (balanced, Complex32::new(1.0, -1.0)),
        (subnormal, subnormal),
    ] {
        let zero = Complex32::new(0.0, 0.0);
        let mut core = ColMajorArray::new(vec![value, zero], vec![1, 1, 2])?;
        rescale_input_core(&mut core, f64::from(large));
        assert_eq!(core.data(), &[expected, zero]);

        let index = DynIndex::new_dyn(2);
        let transfer = IdxTensor::from_dense_compact(vec![index.clone()], vec![value, zero])?;
        let transfer = rescale_qr_transfer::<Complex32>(transfer)?;
        assert_eq!(transfer.indices(), &[index]);
        transfer.with_dense_host_slice::<Complex32, _>(|values| {
            assert_eq!(values, &[expected, zero])
        })?;
    }
    Ok(())
}

#[test]
fn unrescalable_bond_reports_range_without_changing_values() -> anyhow::Result<()> {
    let mut left = ColMajorArray::new(vec![f64::MAX, 1.0], vec![1, 1, 2])?;
    let mut right = ColMajorArray::new(
        vec![1.3e308, 0.0, 1.3e308, f64::from_bits(1)],
        vec![2, 2, 1],
    )?;
    let (original_left, original_right) = (left.clone(), right.clone());
    let error = balance_incoming_bond(&mut left, &mut right, 1, 1e307)
        .expect_err("saturated direction has no lossless reciprocal shift");
    assert!(matches!(
        error,
        TreeTNOperationError::InvalidConfiguration { .. }
    ));
    assert_eq!(left, original_left);
    assert_eq!(right, original_right);
    Ok(())
}

#[test]
fn joint_log_probabilities_match_dense_enumeration() -> anyhow::Result<()> {
    let (sampler, probabilities) = dense_reference()?;
    let mut rng = ChaCha8Rng::seed_from_u64(71);
    let draws = sampler.sample_batched(128, &mut rng)?;
    assert_eq!(draws.len(), 128);
    for draw in draws {
        let &[x, y, z] = draw.indices.as_slice() else {
            anyhow::bail!("unexpected configuration: {:?}", draw.indices);
        };
        assert!(x < 2 && y < 3 && z < 2);
        let probability = probabilities[x + 2 * y + 6 * z];
        assert!(probability > 0.0);
        assert!((draw.log_probability - probability.ln()).abs() < 1e-11);
    }
    Ok(())
}

#[test]
fn every_reachable_conditional_matches_dense_enumeration() -> anyhow::Result<()> {
    let (sampler, probabilities) = dense_reference()?;

    // Each prefix pairs its column-major flat offset with its normalized bond state.
    let mut prefixes = vec![(0, vec![1.0])];
    let mut stride = 1;
    for core in &sampler.cores {
        let site = core.shape()[1];
        let right = core.shape()[2];
        let next_stride = stride * site;
        let mut candidates = vec![0.0; site * right];
        let mut weights = vec![CandidateWeight::default(); site];
        let mut next_prefixes = Vec::new();
        for (offset, prefix) in prefixes {
            let (_, total) = conditional_weights(core, &prefix, &mut candidates, &mut weights)?;
            let prefix_mass: f64 = probabilities.iter().skip(offset).step_by(stride).sum();
            for (physical, (candidate, weight)) in candidates
                .chunks_exact(right)
                .zip(weights.iter())
                .enumerate()
            {
                let next_offset = offset + physical * stride;
                let mass: f64 = probabilities
                    .iter()
                    .skip(next_offset)
                    .step_by(next_stride)
                    .sum();
                assert!((weight.scaled / total - mass / prefix_mass).abs() < 1e-11);
                if mass > 0.0 {
                    assert!(weight.scaled > 0.0);
                    let mut next_prefix = vec![0.0; right];
                    normalize_prefix(&mut next_prefix, candidate, *weight);
                    next_prefixes.push((next_offset, next_prefix));
                }
            }
        }
        prefixes = next_prefixes;
        stride = next_stride;
    }
    assert_eq!(
        prefixes.len(),
        probabilities.iter().filter(|&&p| p > 0.0).count()
    );
    Ok(())
}

fn dense_reference() -> anyhow::Result<(BornSampler<f64>, Vec<f64>)> {
    let mut rng = ChaCha8Rng::seed_from_u64(67);
    let cores = [[1, 2, 2], [2, 3, 2], [2, 2, 1]]
        .into_iter()
        .map(|shape| {
            let data = (0..shape.iter().product())
                .map(|_| rng.random_range(-1.0_f64..1.0))
                .collect();
            ColMajorArray::new(data, shape.to_vec())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let (chain, sites) = TreeTN::from_chain_cores(cores)?;
    let amplitudes = chain
        .contract_to_tensor()?
        .permute_indices(&sites)?
        .to_vec::<f64>()?;
    let total: f64 = amplitudes.iter().map(|value| value * value).sum();
    let probabilities = amplitudes
        .iter()
        .map(|value| value * value / total)
        .collect();
    let mut cpu = CpuBackend::with_threads(1)?;
    let sampler = BornSampler::<f64>::prepare(&chain, &sites, &mut Session::new(cpu.engine_mut()))?;
    Ok((sampler, probabilities))
}

#[test]
fn saturated_f32_column_reports_native_qr_range() -> anyhow::Result<()> {
    let large = f32::MAX;
    let middle = large * (1.1 * 2.0_f32.powi(-12));
    let tiny = f32::from_bits(1);
    let column = [large, middle, tiny];
    let norm = relative_squared_norm(&column, f64::from(large)).sqrt() * f64::from(large);
    assert!(norm > (f64::from(large) + 2.0_f64.powi(128)) / 2.0);
    assert!(norm < 2.0_f64.powi(128));

    let mut left = ColMajorArray::new(vec![1.0_f32, 1.0], vec![1, 1, 2])?;
    let mut right =
        ColMajorArray::new(vec![large, 1.0_f32, middle, 0.0, tiny, 0.0], vec![2, 3, 1])?;
    let result = balance_incoming_bond(&mut left, &mut right, 1, 1.0e37);
    let Err(error) = result else {
        anyhow::bail!("preparation accepted a column beyond the native f32 QR range");
    };
    assert!(error.to_string().contains("core 1, bond direction 0"));
    Ok(())
}
