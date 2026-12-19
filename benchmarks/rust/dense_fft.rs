//! Dense radix-2 FFT for the exact references of the Fourier benchmarks.
use std::f64::consts::PI;

use num_complex::Complex64;

/// In-place iterative radix-2 FFT, `sum_k x_k exp(-2 pi i j k / N)`.
///
/// `data.len()` must be a power of two.
pub fn fft(data: &mut [Complex64]) {
    let n = data.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            data.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let w = Complex64::from_polar(1.0, -2.0 * PI / len as f64);
        for start in (0..n).step_by(len) {
            let mut factor = Complex64::new(1.0, 0.0);
            for k in 0..len / 2 {
                let a = data[start + k];
                let b = data[start + k + len / 2] * factor;
                data[start + k] = a + b;
                data[start + k + len / 2] = a - b;
                factor *= w;
            }
        }
        len <<= 1;
    }
}

/// Normalized 2D forward DFT of a row-major `size x size` array in place:
/// `out[r0][r1] = (1/size) sum_k exp(-2 pi i (k0 r0 + k1 r1) / size) in[k0][k1]`.
pub fn fft2_normalized(data: &mut [Complex64], size: usize) {
    for row in data.chunks_mut(size) {
        fft(row);
    }
    let mut column = vec![Complex64::new(0.0, 0.0); size];
    for c in 0..size {
        for (r, value) in column.iter_mut().enumerate() {
            *value = data[r * size + c];
        }
        fft(&mut column);
        for (r, value) in column.iter().enumerate() {
            data[r * size + c] = value / size as f64;
        }
    }
}
