use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use super::{fill_gaussian_sphere, fill_rademacher, scale_to_probe_length};

#[test]
fn rademacher_vectors_are_fixed_seed_and_unit_magnitude() {
    let mut first_rng = ChaCha8Rng::seed_from_u64(17);
    let mut second_rng = ChaCha8Rng::seed_from_u64(17);
    let mut first = [0.0; 31];
    let mut second = [0.0; 31];
    fill_rademacher(&mut first_rng, &mut first);
    fill_rademacher(&mut second_rng, &mut second);
    assert_eq!(first, second);
    assert!(first.iter().all(|value| value.abs() == 1.0));
}

#[test]
fn gaussian_sphere_vectors_keep_the_existing_fixed_length_contract() {
    let mut rng = ChaCha8Rng::seed_from_u64(29);
    let mut values = [0.0; 13];
    fill_gaussian_sphere(&mut rng, &mut values);
    let norm = values.iter().map(|value| value * value).sum::<f64>().sqrt();
    assert!((norm - 13.0_f64.sqrt()).abs() < 1.0e-12);
}

#[test]
fn scaling_a_probe_vector_keeps_its_direction_and_replaces_a_zero_vector() {
    let mut vector = [3.0_f64, 0.0, -4.0, 0.0];
    scale_to_probe_length(&mut vector);
    for (actual, expected) in vector.iter().zip([1.2, 0.0, -1.6, 0.0]) {
        assert!((actual - expected).abs() < 1.0e-14);
    }

    let mut zero = [0.0; 3];
    scale_to_probe_length(&mut zero);
    assert_eq!(zero, [1.0; 3]);
}
