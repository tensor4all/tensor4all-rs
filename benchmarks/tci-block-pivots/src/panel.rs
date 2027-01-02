// In-place panel experiment. Column-major layout and pivot threshold follow
// tensor4all-core/src/matrixlu.rs at 8f9deeff. Only the leaf uses complete pivoting.
// Workers never acquire another team. Parent updates use sequential colmat.
use super::{colmax, matmul, Accum, Id, MatRef, Pair, Par};
use colmat::{linalg::triangular_solve::solve_unit_lower_triangular_in_place, MatMut};
struct Panel {
    m: usize,
    a: Vec<f64>,
    rows: Id,
    cols: Id,
    cutoff: f64,
    leaf: usize,
    sort: bool,
}
impl Panel {
    fn swap_cols(&mut self, i: usize, j: usize) {
        if i == j {
            return;
        }
        let (i, j) = (i.min(j), i.max(j));
        let (l, r) = self.a.split_at_mut(j * self.m);
        l[i * self.m..][..self.m].swap_with_slice(&mut r[..self.m]);
        self.cols.swap(i, j);
    }
    // Factor columns [k,end), using only the active rows. All row swaps propagate
    // both to earlier L entries and to yet-unprocessed columns.
    fn base(&mut self, mut k: usize, end: usize, cap: usize) -> usize {
        let m = self.m;
        while k < cap && k < end {
            let s = MatRef::from_column_major_slice(&self.a, m, self.cols.len()).submatrix(
                k,
                k,
                m - k,
                end - k,
            );
            let (mut high, mut jc) = (0., k);
            for j in 0..s.ncols() {
                let v = colmax(s, j);
                if v > high {
                    high = v;
                    jc = j + k
                }
            }
            if high == 0. || high < self.cutoff {
                break;
            }
            let ir = k + self.a[jc * m + k..(jc + 1) * m]
                .iter()
                .position(|x| x.abs() == high)
                .unwrap();
            self.swap_cols(jc, k);
            if ir != k {
                for c in self.a.chunks_exact_mut(m) {
                    c.swap(k, ir)
                }
                self.rows.swap(k, ir);
            }
            let (prev, tail) = self.a[..end * m].split_at_mut((k + 1) * m);
            let inv = prev[k * m + k].recip();
            let l = &mut prev[k * m + k + 1..];
            for v in &mut *l {
                *v *= inv
            }
            for c in tail.chunks_exact_mut(m) {
                let u = c[k];
                for (v, &x) in c[k + 1..].iter_mut().zip(l.iter()) {
                    *v -= x * u;
                }
            }
            k += 1;
        }
        k
    }
    fn factor(&mut self, mut k: usize, end: usize, cap: usize) -> usize {
        let m = self.m;
        while k < cap && k < end {
            if end - k <= self.leaf {
                return self.base(k, end, cap);
            }
            let mid = k + (end - k) / 2;
            if self.sort {
                let s = MatRef::from_column_major_slice(&self.a, m, self.cols.len()).submatrix(
                    k,
                    k,
                    m - k,
                    end - k,
                );
                let mut peaks: Vec<_> = (0..end - k).map(|j| (colmax(s, j), j + k)).collect();
                peaks.select_nth_unstable_by(mid - k, |x, y| {
                    y.0.total_cmp(&x.0).then(x.1.cmp(&y.1))
                });
                let mut hole = k;
                let mut front = vec![false; mid - k];
                for &(_, idx) in &peaks[..mid - k] {
                    if idx < mid {
                        front[idx - k] = true;
                    }
                }
                for &(_, idx) in &peaks[..mid - k] {
                    if idx >= mid {
                        while front[hole - k] {
                            hole += 1
                        }
                        self.swap_cols(hole, idx);
                        hole += 1
                    }
                }
            }
            let q = self.factor(k, mid, cap.min(mid));
            // A rank-deficient leading group may contain no usable pivot.
            // Search all remaining columns in that case. Never loop on a dead panel.
            if q == k {
                return self.base(k, end, cap);
            }
            let w = q - k;
            let (left, right) = self.a[..end * m].split_at_mut(mid * m);
            let l = MatRef::from_column_major_slice(left, m, mid).submatrix(k, k, m - k, w);
            let mut b = MatMut::from_column_major_slice_mut(right, m, end - mid);
            let (mut u, d) = b.as_mut().subrows_mut(k, m - k).split_at_row_mut(w);
            solve_unit_lower_triangular_in_place(l.subrows(0, w), u.as_mut(), Par::Seq);
            if m > q {
                matmul(
                    d,
                    Accum::Add,
                    l.subrows(w, m - q),
                    u.as_ref(),
                    -1.,
                    Par::Seq,
                );
            }
            k = q;
        }
        k
    }
}
fn run(a: MatRef<'_, f64>, tol: f64, cap: usize, leaf: usize, sort: bool) -> (Panel, usize) {
    let (m, n) = (a.nrows(), a.ncols());
    let mut buf = Vec::with_capacity(m * n);
    for j in 0..n {
        buf.extend_from_slice(a.col(j).try_as_col_major().unwrap().as_slice())
    }
    let mut p = Panel {
        m,
        a: buf,
        rows: (0..m).collect(),
        cols: (0..n).collect(),
        cutoff: tol.max(super::maxabs(a) * 1e-14),
        leaf,
        sort,
    };
    let q = p.factor(0, n, cap.min(m).min(n));
    (p, q)
}
pub fn choose(a: MatRef<'_, f64>, tol: f64, cap: usize, leaf: usize, sort: bool) -> Pair {
    if leaf == 0 {
        return super::rr(a, tol, cap);
    }
    let (mut p, q) = run(a, tol, cap, leaf, sort);
    p.rows.truncate(q);
    p.cols.truncate(q);
    (p.rows, p.cols)
}
#[cfg(test)]
mod tests;

// Directly pack the selected columns into the recursive panel's mutable buffer.
// The first tournament round reads contiguous row ranges.
pub fn from_indices(
    a: MatRef<'_, f64>,
    idx: &[usize],
    js: &[usize],
    cap: usize,
    leaf: usize,
    sort: bool,
) -> Id {
    let (m, n) = (idx.len(), js.len());
    let mut buf = Vec::with_capacity(m * n);
    let contiguous = idx.iter().enumerate().all(|(k, &i)| i == idx[0] + k);
    for &j in js {
        let col = a.col(j).try_as_col_major().unwrap().as_slice();
        if contiguous {
            buf.extend_from_slice(&col[idx[0]..idx[0] + m]);
        } else {
            buf.extend(idx.iter().map(|&i| col[i]));
        }
    }
    let cutoff = super::maxabs(MatRef::from_column_major_slice(&buf, m, n)) * 1e-14;
    let mut p = Panel {
        m,
        a: buf,
        rows: (0..m).collect(),
        cols: (0..n).collect(),
        cutoff,
        leaf,
        sort,
    };
    let q = p.factor(0, n, cap.min(m).min(n));
    p.rows.truncate(q);
    p.rows
}
