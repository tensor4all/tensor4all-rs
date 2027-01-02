// Shared-memory Schur update for the recursive local pivot experiment.
// All matrix views are disjoint, including during rollback. No pool or nested team.
use super::*;
use colmat::MatMut;
use std::sync::Mutex;
type View<'a> = MatMut<'a, f64>;
fn split<'a>(mut a: View<'a>, p: usize) -> Vec<View<'a>> {
    let n = a.ncols();
    (0..p)
        .map(|t| {
            let k = n * (t + 1) / p - n * t / p;
            let (l, r) =
                std::mem::replace(&mut a, MatMut::from_column_major_slice_mut(&mut [], 0, 0))
                    .split_at_col_mut(k);
            a = r;
            l
        })
        .collect()
}
fn columns(mut a: View<'_>, swaps: impl Iterator<Item = (usize, usize)>) {
    for (l, r) in swaps {
        let (left, right) = a.as_mut().split_at_col_mut(r);
        left.col_mut(l)
            .try_as_col_major_mut()
            .unwrap()
            .as_slice_mut()
            .swap_with_slice(
                right
                    .col_mut(0)
                    .try_as_col_major_mut()
                    .unwrap()
                    .as_slice_mut(),
            );
    }
}
fn rows(a: View<'_>, rs: &[(usize, usize)]) {
    for col in a.col_iter_mut() {
        let y = col.try_as_col_major_mut().unwrap().as_slice_mut();
        for &(l, r) in rs {
            y.swap(l, r);
        }
    }
}
pub(super) struct Workspace {
    x: Vec<f64>,
    y: Vec<f64>,
    pub peaks: Option<Vec<(f64, usize)>>,
}
impl Workspace {
    pub(super) fn new() -> Self {
        Self {
            x: Vec::new(),
            y: Vec::new(),
            peaks: None,
        }
    }
    pub(super) fn step(
        &mut self,
        mut a: View<'_>,
        ii: &Id,
        jj: &Id,
        team: &mut TeamExec<'_>,
        costs: &mut [f64; 10],
        mode: u8,
    ) -> bool {
        let t = Instant::now();
        let k = ii.len();
        let (m, n) = (a.nrows(), a.ncols());
        let (h, w) = (m - k, n - k);
        let rs = eject(&mut (0..m).collect(), ii);
        let cs = eject(&mut (0..n).collect(), jj);
        let p = gather(a.as_ref(), ii, jj);
        let lu = p.partial_piv_lu(Par::Seq);
        self.x.resize(k * w, 0.);
        self.y.resize(k * h, 0.);
        let mut x = MatMut::from_column_major_slice_mut(&mut self.x, k, w);
        let mut y = MatMut::from_column_major_slice_mut(&mut self.y, k, h);
        columns(a.as_mut(), cs.iter().copied());
        let (mut d, mut c) = a.as_mut().split_at_col_mut(w);
        rows(c.as_mut(), &rs);
        let c = c.as_ref().subrows(0, h).reverse_cols();
        costs[4] += t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let p = team.size().get().min(1 + (h + w) * k / 6000);
        let jobs: Vec<_> = split(d.as_mut(), p)
            .into_iter()
            .zip(split(x.as_mut(), p))
            .zip(split(y.as_mut(), p))
            .map(Mutex::new)
            .collect();
        let peaks = map(team, p, |id| {
            let mut job = jobs[id].try_lock().unwrap();
            let ((d, x), y) = &mut *job;
            // Gather pivot rows while those same cache lines are touched by swaps.
            for (col, rhs) in d.as_mut().col_iter_mut().zip(x.as_mut().col_iter_mut()) {
                let src = col.try_as_col_major_mut().unwrap().as_slice_mut();
                for (z, &i) in rhs
                    .try_as_col_major_mut()
                    .unwrap()
                    .as_slice_mut()
                    .iter_mut()
                    .zip(ii)
                {
                    *z = src[i];
                }
                for &(l, r) in &rs {
                    src.swap(l, r);
                }
            }
            lu.solve_in_place(x.as_mut(), Par::Seq);
            let peak = maxabs(x.as_ref());
            // Only the stability check needs this transpose. Work with private RHS columns.
            let base = id * h / p;
            let ny = y.ncols();
            y.as_mut().copy_from(c.subrows(base, ny).transpose());
            lu.solve_transpose_in_place(y.as_mut(), Par::Seq);
            peak.max(maxabs(y.as_ref()))
        });
        drop(jobs);
        costs[6] += t.elapsed().as_secs_f64() * 1e3;
        if k > 1 && peaks.iter().any(|&v| v > 16.) {
            for col in a.as_mut().col_iter_mut() {
                let y = col.try_as_col_major_mut().unwrap().as_slice_mut();
                for &(l, r) in rs.iter().rev() {
                    y.swap(l, r);
                }
            }
            columns(a, cs.iter().rev().copied());
            return false;
        }
        let t = Instant::now();
        let d = d.subrows_mut(0, h);
        if mode == 1 {
            matmul(
                d,
                Accum::Add,
                c,
                x.as_ref(),
                -1.,
                Par::Team(team.reborrow()),
            );
        } else {
            let nj = team.size().get().min(w.div_ceil(24));
            let parts: Vec<_> = split(d, nj).into_iter().map(Mutex::new).collect();
            let maxima = map(team, nj, |id| {
                let mut d = parts[id].try_lock().unwrap();
                let rhs = x.as_ref().subcols(id * w / nj, d.ncols());
                let stride = if mode == 4 || (mode == 5 && h <= 4096) {
                    (262144 / h).clamp(24, 256).next_multiple_of(8)
                } else {
                    d.ncols()
                };
                if mode == 6 {
                    let mut maxima = vec![0.0f64; d.ncols()];
                    let ht = (196608 / (k + d.ncols()))
                        .clamp(256, 2048)
                        .next_multiple_of(32);
                    for row in (0..h).step_by(ht) {
                        let nr = ht.min(h - row);
                        let mut part = d.as_mut().subrows_mut(row, nr);
                        matmul(
                            part.as_mut(),
                            Accum::Add,
                            c.subrows(row, nr),
                            rhs,
                            -1.,
                            Par::Seq,
                        );
                        for (j, v) in maxima.iter_mut().enumerate() {
                            *v = v.max(colmax(part.as_ref(), j));
                        }
                    }
                    return maxima
                        .into_iter()
                        .enumerate()
                        .map(|(j, v)| (v, id * w / nj + j))
                        .collect::<Vec<_>>();
                }
                let mut result = Vec::new();
                if mode >= 3 {
                    result.reserve(d.ncols());
                }
                for j in (0..d.ncols()).step_by(stride) {
                    let nc = stride.min(d.ncols() - j);
                    matmul(
                        d.as_mut().subcols_mut(j, nc),
                        Accum::Add,
                        c,
                        rhs.subcols(j, nc),
                        -1.,
                        Par::Seq,
                    );
                    if mode >= 3 {
                        for col in j..j + nc {
                            result.push((colmax(d.as_ref(), col), id * w / nj + col));
                        }
                    }
                }
                result
            });
            if mode >= 3 {
                self.peaks = Some(maxima.into_iter().flatten().collect());
            }
        }
        costs[3] += t.elapsed().as_secs_f64() * 1e3;
        true
    }
}
