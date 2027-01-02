// Model and bit order from QuanticsTCI.jl example/gk_2d.ipynb, modified mu.
// Full = tensor4all-rs update_pivots batch. Tall = Algorithm 1 of
// arXiv:2407.02454 on the same cut, with 5 left bits or 11 right bits fused (the latter transposed).
use std::{
    cell::Cell,
    f64::consts::PI,
    fs::File,
    io::{BufWriter, Write},
};
use tensor4all_tensorci::{TCI2Options, TensorCI2};
type Id = Vec<usize>;
fn save(tag: &str, m: usize, n: usize, a: impl Iterator<Item = f64>) {
    let mut f = BufWriter::new(File::create(format!("data/{tag}.bin")).unwrap());
    for x in [m, n] {
        f.write_all(&(x as u64).to_le_bytes()).unwrap();
    }
    for x in a {
        f.write_all(&x.to_le_bytes()).unwrap();
    }
    f.flush().unwrap();
    eprintln!("{tag} {m}x{n}");
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 6, "usage: sample BITS BETA MU SWEEPS CAP");
    std::fs::create_dir_all("data").unwrap();
    let bits: usize = args[1].parse().unwrap();
    let beta: f64 = args[2].parse().unwrap();
    let mu: f64 = args[3].parse().unwrap();
    let reps: usize = args[4].parse().unwrap();
    let cap: usize = args[5].parse().unwrap();
    assert!(
        (5..=24).contains(&bits)
            && beta.is_finite()
            && beta > 0.
            && mu.is_finite()
            && reps > 0
            && cap > 0
    );
    let label = format!("r{bits}_b{beta}_m{mu}");
    let d = 2 * bits;
    let size = 1 << bits;
    let e: Vec<_> = (0..size)
        .map(|i| 2.0 * (2.0 * PI * i as f64 / size as f64).cos())
        .collect();
    let green = |idx: &Id| {
        let (mut x, mut y) = (0, 0);
        for z in idx.as_chunks::<2>().0 {
            x = x * 2 + z[0];
            y = y * 2 + z[1];
        }
        ((mu - e[x] - e[y]).powi(2) + (PI / beta).powi(2))
            .sqrt()
            .recip()
    };
    let mut seed = 871623u64;
    let mut rand = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut t = TensorCI2::<f64>::new(vec![2; d]).unwrap();
    let init: Vec<Id> = (0..32)
        .map(|_| (0..d).map(|_| rand() as usize % 2).collect())
        .collect();
    t.add_global_pivots(&init).unwrap();
    let opts = TCI2Options {
        tolerance: 1e-5,
        max_bond_dim: Some(cap),
        ..Default::default()
    };
    for k in 0..reps {
        t.sweep2site(&green, &None::<fn(&[Id]) -> Vec<f64>>, k % 2 == 0, &opts)
            .unwrap();
        eprintln!(
            "{label} sweep {k} {:?}",
            (1..d).map(|p| t.i_set(p).len()).collect::<Vec<_>>()
        );
    }
    let b = (4..d - 2)
        .max_by_key(|&p| t.i_set(p).len().min(t.j_set(p + 1).len()))
        .unwrap();
    eprintln!(
        "cut after {} bits, previous rank {}",
        b + 1,
        t.j_set(b).len()
    );
    if bits >= 13 && beta <= 500. {
        let h = 11.min(d - b - 1);
        let mut ci = t.i_set(b + 1).to_vec();
        let w = ci.len();
        let mut pool: Vec<Id> = t
            .i_set(b)
            .iter()
            .flat_map(|p| (0..2).map(move |v| [&p[..], &[v]].concat()))
            .filter(|x| !ci.contains(x))
            .collect();
        for i in 0..pool.len() {
            let j = i + (rand() as usize % (pool.len() - i));
            pool.swap(i, j);
        }
        ci.extend(pool.into_iter().take(w));
        let rows: Vec<Id> = t
            .j_set(b + h)
            .iter()
            .flat_map(|x| {
                (0..1 << h).map(move |v| {
                    (0..h)
                        .rev()
                        .map(|k| (v >> k) & 1)
                        .chain(x.iter().copied())
                        .collect()
                })
            })
            .collect();
        save(
            &format!("{label}_right_tall"),
            rows.len(),
            ci.len(),
            ci.iter().flat_map(|p| {
                rows.iter()
                    .map(|j| green(&[&p[..], &j[..]].concat()))
                    .collect::<Vec<_>>()
            }),
        );
    }
    let mut cols = t.j_set(b).to_vec();
    let w = cols.len();
    let mut other: Vec<Id> = (0..2)
        .flat_map(|v| t.j_set(b + 1).iter().map(move |j| [&[v], &j[..]].concat()))
        .filter(|x| !cols.contains(x))
        .collect();
    for i in 0..other.len() {
        let j = i + (rand() as usize % (other.len() - i));
        other.swap(i, j);
    }
    cols.extend(other.into_iter().take(w));
    let rows: Vec<Id> = t
        .i_set(b - 4)
        .iter()
        .flat_map(|i| {
            (0..32).map(move |x| {
                i.iter()
                    .copied()
                    .chain((0..5).rev().map(|z| (x >> z) & 1))
                    .collect()
            })
        })
        .collect();
    save(
        &format!("{label}_tall"),
        rows.len(),
        cols.len(),
        cols.iter().flat_map(|c| {
            rows.iter()
                .map(|i| green(&[&i[..], &c[..]].concat()))
                .collect::<Vec<_>>()
        }),
    );
    let seen = Cell::new(false);
    let call = Cell::new(0);
    let expected = 2 * t.j_set(b + 1).len();
    let batch = |xs: &[Id]| {
        let ys: Vec<f64> = xs.iter().map(&green).collect();
        let n = xs.iter().take_while(|x| x[..=b] == xs[0][..=b]).count();
        let step = call.get();
        call.set(step + 1);
        if step == b {
            assert_eq!(n, expected);
            assert!(xs
                .chunks_exact(n)
                .all(|row| row.iter().all(|x| x[..=b] == row[0][..=b])));
            let m = xs.len() / n;
            assert_eq!(m * n, xs.len());
            save(
                &format!("{label}_full"),
                m,
                n,
                (0..m * n).map(|k| ys[(k % m) * n + k / m]),
            );
            seen.set(true);
        }
        ys
    };
    t.sweep2site(&green, &Some(batch), true, &opts).unwrap();
    assert!(seen.get());
    assert_eq!(call.get(), d - 1);
}
