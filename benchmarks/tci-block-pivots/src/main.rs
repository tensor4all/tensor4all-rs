// Local TCI skeleton selection experiment. Tournament idea: Grigori,
// Cayrols & Demmel (LU_CRTP). Cross update: arXiv:2407.02454.
// All routines below are independent experimental implementations.

mod fast;

mod panel;
use colmat::{
    linalg::{matmul::matmul, solvers::Solve},
    Accum, Mat, MatRef, Par,
};
use std::{sync::OnceLock, time::Instant};
use tensor4all_core::{rrlu_pivots, RrLUOptions};
use tensor4all_tensorbackend::Matrix;
use threadteam::TeamExec;
type Id = Vec<usize>;
type Pair = (Id, Id);
fn rr(a: MatRef<'_, f64>, tol: f64, cap: usize) -> Pair {
    let (m, n) = (a.nrows(), a.ncols());
    let mut buf = Vec::with_capacity(m * n);
    for j in 0..n {
        buf.extend_from_slice(a.col(j).try_as_col_major().unwrap().as_slice());
    }
    let p = rrlu_pivots(
        Matrix::from_col_major_vec(m, n, buf),
        Some(RrLUOptions {
            max_bond_dim: cap,
            abs_tol: tol,
            rel_tol: 1e-14,
            ..Default::default()
        }),
    )
    .unwrap();
    (p.row_indices, p.col_indices)
}
fn gather(a: MatRef<'_, f64>, i: &[usize], j: &[usize]) -> Mat<f64> {
    Mat::from_fn(i.len(), j.len(), |r, c| a[(i[r], j[c])])
}
fn maxabs(a: MatRef<'_, f64>) -> f64 {
    let mut v = 0.0f64;
    for j in 0..a.ncols() {
        v = v.max(colmax(a, j));
    }
    v
}
fn colmax(a: MatRef<'_, f64>, j: usize) -> f64 {
    let mut v = [0.0f64; 8];
    let (chunks, tail) = a
        .col(j)
        .try_as_col_major()
        .unwrap()
        .as_slice()
        .as_chunks::<8>();
    for x in chunks {
        for k in 0..8 {
            v[k] = v[k].max(x[k].abs());
        }
    }
    v.into_iter()
        .chain(tail.iter().map(|x| x.abs()))
        .fold(0., f64::max)
}
fn map<T: Sync + Send>(team: &mut TeamExec<'_>, n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    if n == 1 {
        return vec![f(0)];
    }
    let out: Vec<_> = (0..n).map(|_| OnceLock::new()).collect();
    team.reborrow().run(|id, p| {
        for k in (id..n).step_by(p) {
            out[k].get_or_init(|| f(k));
        }
    });
    out.into_iter().map(|v| v.into_inner().unwrap()).collect()
}
// Keep independent benchmark knobs explicit at each call site.
#[allow(clippy::too_many_arguments)]
fn shortlist(
    a: MatRef<'_, f64>,
    idx: Id,
    j: &Id,
    w: usize,
    qr: bool,
    leaf: usize,
    sort: bool,
    fast_gather: bool,
) -> Id {
    if idx.len() <= w {
        return idx;
    }
    if !qr && leaf > 0 && fast_gather {
        let keep = panel::from_indices(a, &idx, j, w, leaf, sort);
        return keep.into_iter().map(|x| idx[x]).collect();
    }
    let mat = gather(a, &idx, j);
    let p = if qr {
        mat.transpose().col_piv_qr(Par::Seq).P().arrays().0[..w].to_vec()
    } else {
        panel::choose(mat.as_ref(), 0., w, leaf, sort).0
    };
    p.into_iter().map(|i| idx[i]).collect()
}
// Keep independent benchmark knobs explicit at each call site.
#[allow(clippy::too_many_arguments)]
fn tour(
    a: MatRef<'_, f64>,
    j: &Id,
    w: usize,
    team: &mut TeamExec<'_>,
    qr: bool,
    parts: usize,
    leaf: usize,
    sort: bool,
) -> Id {
    let m = a.nrows();
    let fast_gather = MODE.with(|x| x.get() >= 5);
    let mut list = map(team, parts, |p| {
        shortlist(
            a,
            (p * m / parts..(p + 1) * m / parts).collect(),
            j,
            w,
            qr,
            leaf,
            sort,
            fast_gather,
        )
    });
    while list.len() > 1 {
        list = map(team, list.len().div_ceil(2), |p| {
            let mut ids = list[2 * p].clone();
            if let Some(x) = list.get(2 * p + 1) {
                ids.extend(x);
            }
            shortlist(a, ids, j, w, qr, leaf, sort, fast_gather)
        });
    }
    list.pop().unwrap()
}
fn rest(n: usize, selected: &[usize]) -> Id {
    let mut keep = vec![true; n];
    for &x in selected {
        keep[x] = false;
    }
    (0..n).filter(|&i| keep[i]).collect()
}
fn schur(a: MatRef<'_, f64>, i: &Id, j: &Id, ix: &Id, jx: &Id, par: Par<'_>) -> Mat<f64> {
    let mut d = gather(a, ix, jx);
    if i.is_empty() || ix.is_empty() || jx.is_empty() {
        return d;
    }
    let p = gather(a, i, j);
    let b = gather(a, i, jx);
    let c = gather(a, ix, j);
    let x = p.partial_piv_lu(Par::Seq).solve(&b, Par::Seq);
    matmul(&mut d, Accum::Add, &c, &x, -1., par);
    d
}
fn check(a: MatRef<'_, f64>, p: &Pair) -> f64 {
    let (i, j) = p;
    let d = schur(
        a,
        i,
        j,
        &(0..a.nrows()).collect(),
        &(0..a.ncols()).collect(),
        Par::Seq,
    );
    assert!(d.col_iter().all(|c| c.iter().all(|x| x.is_finite())));
    maxabs(d.as_ref())
}
fn tall(a: MatRef<'_, f64>, tol: f64, team: &mut TeamExec<'_>, qr: bool, parts: usize) -> Pair {
    let j: Id = (0..a.ncols()).collect();
    let idx = tour(a, &j, j.len(), team, qr, parts, 0, false);
    let (ri, mut cols) = rr(gather(a, &idx, &j).as_ref(), tol, j.len());
    let mut rows: Id = ri.iter().map(|&i| idx[i]).collect();
    let ix = rest(a.nrows(), &rows);
    let jx = rest(a.ncols(), &cols);
    if !jx.is_empty() && !ix.is_empty() {
        let d = schur(a, &rows, &cols, &ix, &jx, Par::Team(team.reborrow()));
        if maxabs(d.as_ref()) >= tol {
            let (ii, jj) = rr(d.as_ref(), tol, jx.len());
            rows.extend(ii.iter().map(|&x| ix[x]));
            cols.extend(jj.iter().map(|&x| jx[x]));
        }
    }
    (rows, cols)
}
fn eject(ids: &mut Id, sel: &[usize]) -> Vec<(usize, usize)> {
    let mut pos = sel.to_vec();
    let mut swaps = vec![];
    for t in 0..pos.len() {
        let k = pos[t];
        let last = ids.len() - 1;
        ids.swap_remove(k);
        if k != last {
            swaps.push((k, last));
            for j in &mut pos[t + 1..] {
                if *j == last {
                    *j = k;
                }
            }
        }
    }
    swaps
}
fn dense(a: MatRef<'_, f64>, tol: f64, team: &mut TeamExec<'_>, block: usize, cap: usize) -> Pair {
    hybrid(a, tol, team, block, cap, 0, 0)
}
fn hybrid(
    a: MatRef<'_, f64>,
    tol: f64,
    team: &mut TeamExec<'_>,
    block: usize,
    cap: usize,
    tail: usize,
    extra: usize,
) -> Pair {
    bench(a, tol, team, block, cap, tail, extra, 0, false, false)
}
// Keep independent benchmark knobs explicit at each call site.
#[allow(clippy::too_many_arguments)]
fn bench(
    a: MatRef<'_, f64>,
    tol: f64,
    team: &mut TeamExec<'_>,
    block: usize,
    cap: usize,
    tail: usize,
    extra: usize,
    leaf: usize,
    sort: bool,
    both: bool,
) -> Pair {
    let mode = MODE.with(|c| c.get());
    let mut work = fast::Workspace::new();
    let mut costs = [0.; 10];
    let mut steps = 0;
    let (mut i, mut j): (Id, Id) = (vec![], vec![]);
    let mut backing = a.to_owned();
    let mut ri: Id = (0..a.nrows()).collect();
    let mut cj: Id = (0..a.ncols()).collect();
    while !ri.is_empty() && !cj.is_empty() && i.len() < cap {
        let (m, n) = (ri.len(), cj.len());
        let s = backing.as_ref().submatrix(0, 0, m, n);
        if tail > 0 && cap - i.len() <= tail {
            let rem = cap - i.len();
            let (is, js) = if extra == 0 {
                rr(s, 0., rem)
            } else {
                trim(s, team, rem, extra)
            };
            i.extend(is.iter().map(|&x| ri[x]));
            j.extend(js.iter().map(|&x| cj[x]));
            break;
        }
        let clock = Instant::now();
        let p = team.size().get();
        let mut maxima = work.peaks.take().unwrap_or_else(|| {
            let runs = map(team, p, |id| {
                (id * n / p..(id + 1) * n / p)
                    .map(|j| (colmax(s.as_ref(), j), j))
                    .collect::<Vec<_>>()
            });
            runs.into_iter().flatten().collect()
        });
        let cmp = |a: &(f64, usize), b: &(f64, usize)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
        if mode >= 3 && n > 2 * block {
            maxima.select_nth_unstable_by(2 * block, cmp);
            maxima.truncate(2 * block);
        }
        maxima.sort_unstable_by(cmp);
        costs[9] += clock.elapsed().as_secs_f64() * 1e3;
        let peak = maxima[0].0;
        if peak <= 0. || peak < tol {
            break;
        }
        if m.min(n) <= 2 * block || peak < tol * 4. {
            let (is, js) = rr(s.as_ref(), tol, n.min(cap - i.len()));
            i.extend(is.iter().map(|&x| ri[x]));
            j.extend(js.iter().map(|&x| cj[x]));
            break;
        }
        let t = Instant::now();
        let jc: Id = maxima.iter().take(2 * block).map(|x| x.1).collect();
        let chunks = 8usize.min((m / (2 * jc.len())).max(1));
        let mut ir = tour(s.as_ref(), &jc, jc.len(), team, false, chunks, leaf, sort);
        costs[0] += t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let lead = (0..m).find(|&k| s[(k, jc[0])].abs() == peak).unwrap();
        if !ir.contains(&lead) {
            ir.push(lead)
        }
        let (is, js) = panel::choose(
            gather(s.as_ref(), &ir, &jc).as_ref(),
            tol,
            block.min(cap - i.len()),
            if both { leaf } else { 0 },
            true,
        );
        costs[1] += t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let mut ii: Id = is.iter().map(|&k| ir[k]).collect();
        let mut jj: Id = js.iter().map(|&k| jc[k]).collect();
        assert!(!ii.is_empty());
        if mode > 0 {
            let old = costs[3];
            while !work.step(
                backing.as_mut().submatrix_mut(0, 0, m, n),
                &ii,
                &jj,
                team,
                &mut costs,
                mode,
            ) {
                ii.truncate(ii.len() / 2);
                jj.truncate(ii.len());
            }
            i.extend(ii.iter().map(|&x| ri[x]));
            j.extend(jj.iter().map(|&x| cj[x]));
            eject(&mut ri, &ii);
            eject(&mut cj, &jj);
            costs[2] += t.elapsed().as_secs_f64() * 1e3 - (costs[3] - old);
            steps += 1;
            continue;
        }
        loop {
            let tick = Instant::now();
            let mut ix: Id = (0..m).collect();
            let mut jx: Id = (0..n).collect();
            eject(&mut ix, &ii);
            eject(&mut jx, &jj);
            let p = gather(s.as_ref(), &ii, &jj);
            let b = gather(s.as_ref(), &ii, &jx);
            let c = gather(s.as_ref(), &ix, &jj);
            costs[4] += tick.elapsed().as_secs_f64() * 1e3;
            let tick = Instant::now();
            let lu = p.partial_piv_lu(Par::Seq);
            costs[5] += tick.elapsed().as_secs_f64() * 1e3;
            let tick = Instant::now();
            let x = lu.solve(&b, Par::Seq);
            costs[6] += tick.elapsed().as_secs_f64() * 1e3;
            let tick = Instant::now();
            if ii.len() > 1
                && (maxabs(x.as_ref()) > 16.
                    || maxabs(lu.solve_transpose(c.transpose(), Par::Seq).as_ref()) > 16.)
            {
                ii.truncate(ii.len() / 2);
                jj.truncate(ii.len());
                continue;
            }
            costs[7] += tick.elapsed().as_secs_f64() * 1e3;
            let tick = Instant::now();
            i.extend(ii.iter().map(|&x| ri[x]));
            j.extend(jj.iter().map(|&x| cj[x]));
            let rs = eject(&mut ri, &ii);
            let cs = eject(&mut cj, &jj);

            for (l, r) in cs {
                let (left, right) = backing.as_mut().split_at_col_mut(r);
                left.col_mut(l)
                    .try_as_col_major_mut()
                    .unwrap()
                    .as_slice_mut()[..m]
                    .swap_with_slice(
                        &mut right
                            .col_mut(0)
                            .try_as_col_major_mut()
                            .unwrap()
                            .as_slice_mut()[..m],
                    );
            }
            let mut d = backing.as_mut().submatrix_mut(0, 0, m, cj.len());
            for col in d.as_mut().col_iter_mut() {
                let z = col.try_as_col_major_mut().unwrap().as_slice_mut();
                for &(l, r) in &rs {
                    z.swap(l, r);
                }
            }
            costs[8] += tick.elapsed().as_secs_f64() * 1e3;
            costs[2] += t.elapsed().as_secs_f64() * 1e3;
            let ts = Instant::now();
            matmul(
                d.submatrix_mut(0, 0, ri.len(), cj.len()),
                Accum::Add,
                &c,
                &x,
                -1.,
                Par::Team(team.reborrow()),
            );
            costs[3] += ts.elapsed().as_secs_f64() * 1e3;
            steps += 1;
            break;
        }
    }
    STATS.with(|c| c.set((steps, costs)));
    (i, j)
}
// A fixed-rank experiment. Re-pivot the ORIGINAL submatrix, not its eliminated form.
fn trim(a: MatRef<'_, f64>, team: &mut TeamExec<'_>, k: usize, extra: usize) -> Pair {
    let (u, v) = dense(a, 0., team, 16, k + extra);
    let (i, j) = rr(gather(a, &u, &v).as_ref(), 0., k);
    (
        i.iter().map(|&r| u[r]).collect(),
        j.iter().map(|&c| v[c]).collect(),
    )
}
thread_local! {
    static STATS: std::cell::Cell<(usize, [f64; 10])> = const { std::cell::Cell::new((0, [0.; 10])) };
    static MODE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert!(
        args.len() >= 4,
        "usage: green-pivot FILE TRIALS METHOD:THREADS ..."
    );
    let path = &args[1];
    let trials: usize = args[2].parse().unwrap();
    let bytes = std::fs::read(path).unwrap();
    assert!(trials > 0 && bytes.len() >= 16 && bytes.len().is_multiple_of(8));
    let mut words = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .copied()
        .map(u64::from_le_bytes);
    let m = words.next().unwrap() as usize;
    let n = words.next().unwrap() as usize;
    let data: Vec<_> = words.map(f64::from_bits).collect();
    assert!(m > 0 && n > 0 && data.iter().all(|x| x.is_finite()));
    assert_eq!(Some(data.len()), m.checked_mul(n));
    let a = MatRef::from_column_major_slice(&data, m, n);
    let scale = maxabs(a);
    assert!(scale > 0.0);
    let tol = scale * 1e-5;
    let k: usize = std::env::var("FIXK")
        .unwrap_or("640".into())
        .parse()
        .unwrap();
    let name = path.rsplit('/').next().unwrap();
    let mut selected = std::collections::HashMap::new();
    for method in &args[3..] {
        let (alg, nt) = method.split_once(':').unwrap();
        let nt: usize = nt.parse().unwrap();
        assert!(nt > 0);
        let fixed = ["fixed", "trim", "local", "end"]
            .iter()
            .any(|x| alg.starts_with(x));
        if fixed {
            assert!(k > 0 && k <= m.min(n));
        }
        if let Some((prefix, leaf)) = alg.split_once('_') {
            assert!(matches!(
                prefix.as_bytes().first(),
                Some(b'r' | b's' | b'a' | b'd' | b'f' | b'g' | b'h' | b'i' | b'j' | b'k')
            ));
            assert!((1..=512).contains(&prefix[1..].parse::<usize>().unwrap()));
            assert!((1..=512).contains(&leaf.parse::<usize>().unwrap()));
        }
        let pool = threadteam::Pool::builder()
            .threads(nt)
            .acquire_timeout(std::time::Duration::from_secs(10))
            .build()
            .unwrap();
        let owner = pool.into_team(nt).unwrap();
        let mut exec = owner.exec(nt);
        let measure = |mut team: TeamExec<'_>| {
            let run = |team: &mut TeamExec<'_>| match alg {
                "rr" => rr(a, tol, n),
                "qr" => tall(a, tol, team, true, 8),
                "lu" => tall(a, tol, team, false, 8),
                "qr4" => tall(a, tol, team, true, 4),
                "lu4" => tall(a, tol, team, false, 4),
                "b16" => dense(a, tol, team, 16, n),
                "b32" => dense(a, tol, team, 32, n),
                "b8" => dense(a, tol, team, 8, n),
                "b24" => dense(a, tol, team, 24, n),
                "b48" => dense(a, tol, team, 48, n),
                "b64" => dense(a, tol, team, 64, n),
                "b128" => dense(a, tol, team, 128, n),
                "rr640" => rr(a, tol, 640),
                "b32640" => dense(a, tol, team, 32, 640),
                "b16640" => dense(a, tol, team, 16, 640),
                "fixedrr" => rr(a, 0., k),
                "fixed16" => dense(a, 0., team, 16, k),
                x if x.starts_with("trim") => trim(a, team, k, x[4..].parse().unwrap()),
                x if x.starts_with("end") => hybrid(a, 0., team, 16, k, x[3..].parse().unwrap(), 0),
                x if x.starts_with("local") => {
                    hybrid(a, 0., team, 16, k, 64, x[5..].parse().unwrap())
                }
                _ => {
                    let (method, l) = alg.split_once('_').unwrap();
                    let b: usize = method[1..].parse().unwrap();
                    bench(
                        a,
                        tol,
                        team,
                        b,
                        n,
                        0,
                        0,
                        l.parse().unwrap(),
                        method.starts_with('s') || method.starts_with('d'),
                        method.starts_with('a') || method.starts_with('d'),
                    )
                }
            };
            let mode = match alg.split_once('_').map(|(p, _)| p.as_bytes()[0]) {
                Some(c @ b'f'..=b'k') => c - b'f' + 1,
                _ => 0,
            };
            MODE.set(mode);
            STATS.set((0, [0.; 10]));
            let p = run(&mut team);
            if fixed {
                assert_eq!(p.0.len(), k);
            }
            if let Some(name) = alg
                .get(1..)
                .filter(|x| x.contains('_') && matches!(alg.as_bytes()[0], b'r' | b'f'..=b'k'))
                && let Some(original) = selected.insert((name, nt), p.clone())
            {
                assert_eq!(original, p, "pivot mismatch between methods for {name}");
            }
            let err = check(a, &p) / scale;
            // A rank cap deliberately allows the residual to exceed the target.
            if !fixed && !alg.ends_with("640") {
                assert!(err < 1e-5, "failed residual check {err}");
            }
            let mut ts = Vec::new();
            let mut stats = vec![];
            for _ in 0..trials {
                let start = Instant::now();
                let out = std::hint::black_box(run(&mut team));
                ts.push(start.elapsed().as_secs_f64() * 1e3);
                stats.push(STATS.with(|c| c.get()));
                assert_eq!(p, out);
            }
            let mut order: Vec<_> = (0..trials).collect();
            order.sort_by(|&i, &j| ts[i].total_cmp(&ts[j]));
            let (steps, [tour, core, solve, gemm, pack, lu_ms, rhs, guard, swap, scan]) =
                stats[order[trials / 2]];
            ts.sort_by(f64::total_cmp);
            println!(
                "{name},{m},{n},{alg},{nt},{},{err:.6e},{:.4},{:.4},{:.4},{steps},{tour:.4},{core:.4},{solve:.4},{gemm:.4},{pack:.4},{lu_ms:.4},{rhs:.4},{guard:.4},{swap:.4},{scan:.4}",
                p.0.len(),
                ts[trials / 2],
                ts[0],
                ts[trials - 1]
            );
        };
        exec.team(measure).unwrap();
    }
}

#[cfg(test)]
mod tests;
