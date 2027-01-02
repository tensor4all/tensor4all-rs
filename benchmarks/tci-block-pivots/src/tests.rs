use super::*;
fn teamtest(f: impl FnOnce(&mut TeamExec<'_>)) {
    let pool = threadteam::Pool::builder()
        .threads(4)
        .acquire_timeout(std::time::Duration::from_secs(10))
        .build()
        .unwrap();
    let owner = pool.into_team(4).unwrap();
    let mut exec = owner.exec(4);
    exec.team(|mut t| f(&mut t)).unwrap()
}
#[test]
fn rollback_on_rejected_pivot() {
    teamtest(|t| {
        let mut a = Mat::from_fn(501, 431, |i, j| ((i * 139 + j * 71 + 11) % 37) as f64);
        let ii = vec![500, 0, 10, 499];
        let jj = vec![0, 430, 429, 2];
        for (p, &i) in ii.iter().enumerate() {
            for (q, &j) in jj.iter().enumerate() {
                a[(i, j)] = if p == q { 0.001 } else { 0. };
            }
        }
        let before = a.clone();
        let mut w = fast::Workspace::new();
        assert!(!w.step(a.as_mut(), &ii, &jj, t, &mut [0.; 10], 5));
        assert_eq!(before, a);
        assert!(w.peaks.is_none());
    });
}
#[test]
fn check_schur_and_column_maxima() {
    teamtest(|t| {
        for (m, n, k) in [(97, 64, 5), (613, 503, 19), (1501, 217, 32), (109, 510, 1)] {
            let mut a = Mat::from_fn(m, n, |i, j| {
                ((i * 117 + j * 71 + i * j + 11) % 37) as f64 / 37.
            });
            let ii: Id = (0..k)
                .map(|i| if i % 2 == 0 { m - 1 - i / 2 } else { i / 2 })
                .collect();
            let jj: Id = (0..k)
                .map(|j| if j % 2 != 0 { n - 1 - j / 2 } else { j / 2 })
                .collect();
            for (p, &i) in ii.iter().enumerate() {
                a[(i, jj[p])] += k as f64;
            }
            let mut ix = (0..m).collect();
            let mut jx = (0..n).collect();
            eject(&mut ix, &ii);
            eject(&mut jx, &jj);
            let reference = schur(a.as_ref(), &ii, &jj, &ix, &jx, Par::Seq);
            for mode in 1..=6 {
                let mut b = a.clone();
                let mut w = fast::Workspace::new();
                assert!(w.step(b.as_mut(), &ii, &jj, t, &mut [0.; 10], mode));
                let d = b.as_ref().submatrix(0, 0, m - k, n - k);
                for j in 0..n - k {
                    for i in 0..m - k {
                        assert!((d[(i, j)] - reference[(i, j)]).abs() < 1e-12);
                    }
                    if mode >= 3 {
                        assert_eq!(w.peaks.as_ref().unwrap()[j], (colmax(d, j), j));
                    }
                }
            }
        }
    });
}
#[test]
fn end_to_end_pivots() {
    teamtest(|t| {
        for (m, n) in [(41, 103), (269, 241), (801, 211), (172, 172)] {
            let a = Mat::from_fn(m, n, |i, j| {
                let x = (i as f64 * 0.61).cos() - (j as f64 * 0.93).sin();
                1. / (0.0001 + x * x).sqrt()
            });
            let tol = 1e-5 * maxabs(a.as_ref());
            for width in [16, 32, 64] {
                MODE.with(|x| x.set(0));
                let before = bench(a.as_ref(), tol, t, width, n, 0, 0, 16, false, false);
                MODE.with(|x| x.set(5));
                let after = bench(a.as_ref(), tol, t, width, n, 0, 0, 16, false, false);
                assert_eq!(before, after);
                assert!(check(a.as_ref(), &after) < tol);
            }
        }
    });
}
