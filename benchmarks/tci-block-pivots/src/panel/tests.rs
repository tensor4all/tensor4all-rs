use super::*;
#[test]
fn lu_identity_and_residual() {
    for (m, n, rank) in [
        (65, 32, 32),
        (48, 48, 15),
        (31, 17, 17),
        (70, 35, 0),
        (80, 36, 18),
        (13, 17, 10),
    ] {
        let a = colmat::Mat::<f64>::from_fn(m, n, |i, j| {
            if j >= n - rank {
                ((i * 753 + j * 997 + i * j * 83 + 37) as f64).sin()
            } else {
                0.
            }
        });
        for sorted in [false, true] {
            for leaf in [4, 8, 16, 32, 512] {
                for cap in [7, 20, n] {
                    let (p, q) = run(a.as_ref(), 1e-10, cap, leaf, sorted);
                    assert_eq!(q, rank.min(cap));
                    for j in 0..n {
                        for i in 0..m {
                            let mut z = if i >= q && j >= q { p.a[j * m + i] } else { 0. };
                            for k in 0..q.min(i + 1).min(j + 1) {
                                z += if i == k { 1. } else { p.a[k * m + i] } * p.a[j * m + k];
                            }
                            assert!((z - a[(p.rows[i], p.cols[j])]).abs() < 1e-8);
                        }
                    }
                }
            }
        }
    }
}
