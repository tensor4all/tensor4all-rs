//! Fixtures shared by the `tensor4all-tensorbackend` integration tests.

/// Deterministic values in `[-1, 1)` from a 64-bit LCG state seeded by `seed`.
pub fn lcg(len: usize, seed: u64) -> Vec<f64> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}
