//! Reference batch evaluator: one pass over the whole batch, from the leaves to the root.
//!
//! Every node carries one site. At each node the points are keyed by (site value, child 1 message id, ...), one child
//! at a time, and each distinct key is contracted once: child `j` is folded into the distinct prefixes
//! (site value, ids of children 1..j-1) by one GEMM per prefix, whose columns are the distinct child messages that
//! follow it. No chunking: the GEMMs see every distinct column of the batch at once.

use num_complex::Complex64 as C;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use tensor4all_tensorbackend::{Matrix, mat_mul};

/// A node of a rooted tree. `data` is column-major with axes
/// `[parent bond, bond of children[k-1], ..., bond of children[0], site]` (the root has parent bond 1).
pub struct Node {
    pub site: usize,
    pub site_dim: usize,
    pub parent_dim: usize,
    pub children: Vec<usize>,
    pub data: Vec<C>,
}

/// Fewer columns than this go through a plain matvec loop instead of a GEMM call.
const MIN_GEMM_COLUMNS: usize = 4;

/// Multiply-shift hasher for `u64` keys (the keys are dense small integers, not attacker-controlled).
#[derive(Default)]
struct MulHasher(u64);
impl Hasher for MulHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("only u64 keys are hashed")
    }
    fn write_u64(&mut self, key: u64) {
        self.0 = key.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(26);
    }
}

/// Numbers the distinct keys in first-seen order: (id per point, distinct keys).
/// A direct table when the key range is small, a hash map otherwise.
fn dedup(keys: impl Iterator<Item = u64>, range: u64, n: usize) -> (Vec<u32>, Vec<u64>) {
    let mut distinct = Vec::new();
    let mut id_of = |slot: &mut u32, key: u64| {
        if *slot == u32::MAX {
            *slot = distinct.len() as u32;
            distinct.push(key);
        }
        *slot
    };
    let ids = if range <= 4 * n as u64 + 1024 {
        let mut table = vec![u32::MAX; range as usize];
        keys.map(|key| id_of(&mut table[key as usize], key)).collect()
    } else {
        let mut map = HashMap::<u64, u32, BuildHasherDefault<MulHasher>>::default();
        keys.map(|key| id_of(map.entry(key).or_insert(u32::MAX), key)).collect()
    };
    (ids, distinct)
}

/// `out = x · m`, `x` an `out.len() × m.len()` column-major block.
fn matvec(x: &[C], m: &[C], out: &mut [C]) {
    x.chunks_exact(out.len()).zip(m).for_each(|(column, &mj)| {
        out.iter_mut().zip(column).for_each(|(o, &xv)| *o += xv * mj);
    });
}

/// `data` (column-major, `dims`) with its axes reordered: new axis `a` is old axis `axes[a]`.
fn permute(data: &[C], dims: &[usize], axes: &[usize]) -> Vec<C> {
    let strides: Vec<usize> = dims
        .iter()
        .scan(1, |s, &d| Some(std::mem::replace(s, *s * d)))
        .collect();
    let new_dims: Vec<usize> = axes.iter().map(|&a| dims[a]).collect();
    let mut index = vec![0usize; dims.len()];
    (0..data.len())
        .map(|_| {
            let offset: usize = index.iter().zip(axes).map(|(&i, &a)| i * strides[a]).sum();
            for (i, &d) in index.iter_mut().zip(&new_dims) {
                *i += 1;
                if *i < d {
                    break;
                }
                *i = 0;
            }
            data[offset]
        })
        .collect()
}

/// Values of the tree at `points` (`n_sites` values per point, point after point). `postorder` ends at the root.
/// `adaptive`: at a node of several children, fold first the child that leaves the fewest distinct prefixes
/// (picked per batch, greedily); otherwise in the order of `Node::children`.
/// `share`: fold each child once per distinct prefix (site value, earlier children's messages); otherwise once per
/// distinct full assignment of the node (the first child as one GEMM per site value, the others one matvec each),
/// except at the root.
///
/// # Errors
///
/// Returns an error when `postorder` is empty or when the backend rejects a GEMM.
pub(crate) fn evaluate(
    nodes: &[Node],
    postorder: &[usize],
    points: &[usize],
    n_sites: usize,
    adaptive: bool,
    share: bool,
) -> anyhow::Result<Vec<C>> {
    let n = points.len() / n_sites;
    // Per node: the message id of every point, and the distinct messages (parent_dim values each).
    let mut ids: Vec<Vec<u32>> = vec![Vec::new(); nodes.len()];
    let mut messages: Vec<Vec<C>> = vec![Vec::new(); nodes.len()];
    for &v in postorder {
        let node = &nodes[v];
        let site_values: Vec<u32> = points
            .iter()
            .skip(node.site)
            .step_by(n_sites)
            .map(|&x| x as u32)
            .collect();
        let n_child = |c: usize| (messages[c].len() / nodes[c].parent_dim) as u64;
        let fold_keys = |part: &[u32], n_part: usize, c: usize| {
            let keys = part
                .iter()
                .zip(&ids[c])
                .map(move |(&p, &i)| p as u64 * n_child(c) + i as u64);
            dedup(keys, n_part as u64 * n_child(c), n)
        };
        let mut order = node.children.clone();
        if adaptive && order.len() > 1 {
            let (mut rest, mut part, mut n_part) = (std::mem::take(&mut order), site_values.clone(), node.site_dim);
            while !rest.is_empty() {
                let (k, (next, items)) = rest
                    .iter()
                    .map(|&c| fold_keys(&part, n_part, c))
                    .enumerate()
                    .min_by_key(|(_, (_, items))| items.len())
                    .ok_or_else(|| anyhow::anyhow!("no child left"))?;
                order.push(rest.remove(k));
                (part, n_part) = (next, items.len());
            }
        }
        let k = order.len();
        let old_axis = |c: usize| 1 + k - 1 - node.children.iter().position(|&x| x == c).unwrap_or(0);
        let mut dims = vec![node.parent_dim];
        dims.extend(node.children.iter().rev().map(|&c| nodes[c].parent_dim));
        dims.push(node.site_dim);
        let mut axes = vec![0];
        axes.extend(order.iter().rev().map(|&c| old_axis(c)));
        axes.push(k + 1);
        let mut current = permute(&node.data, &dims, &axes);
        // Without sharing: every step's items are the node's distinct full assignments, keyed by their first point.
        // The root always shares: it stands for the final assembly at a centre or cut, which a real evaluator does
        // per point and not by folding per full assignment (that would be one column per point at the root).
        let full = (!share && Some(&v) != postorder.last()).then(|| {
            let (mut full, mut n_full) = (site_values.clone(), node.site_dim);
            for &c in &order {
                let (next, items) = fold_keys(&full, n_full, c);
                (full, n_full) = (next, items.len());
            }
            let mut first = vec![0usize; n_full];
            full.iter()
                .enumerate()
                .rev()
                .for_each(|(point, &f)| first[f as usize] = point);
            (full, first)
        });
        let mut part = site_values;
        let mut n_part = node.site_dim;
        let mut rows = node.data.len() / node.site_dim;
        for &c in &order {
            let (bond, child_messages, n_child) = (nodes[c].parent_dim, &messages[c], n_child(c));
            let (next_part, items) = match &full {
                None => fold_keys(&part, n_part, c),
                Some((full, first)) => {
                    let items = first
                        .iter()
                        .map(|&p| part[p] as u64 * n_child + ids[c][p] as u64)
                        .collect();
                    (full.clone(), items)
                }
            };
            let out_rows = rows / bond;
            let mut out = vec![C::default(); items.len() * out_rows];
            let mut order: Vec<usize> = (0..items.len()).collect();
            order.sort_unstable_by_key(|&t| items[t]);
            for group in order.chunk_by(|&a, &b| items[a] / n_child == items[b] / n_child) {
                let prefix = (items[group[0]] / n_child) as usize;
                let x = &current[prefix * rows..(prefix + 1) * rows];
                let column = |t: usize| {
                    let i = (items[t] % n_child) as usize;
                    &child_messages[i * bond..(i + 1) * bond]
                };
                if group.len() < MIN_GEMM_COLUMNS {
                    group
                        .iter()
                        .for_each(|&t| matvec(x, column(t), &mut out[t * out_rows..(t + 1) * out_rows]));
                    continue;
                }
                let rhs: Vec<C> = group.iter().flat_map(|&t| column(t).iter().copied()).collect();
                let product = mat_mul(
                    &Matrix::from_col_major_vec(out_rows, bond, x.to_vec()),
                    &Matrix::from_col_major_vec(bond, group.len(), rhs),
                )?;
                let product = product.as_col_major_slice();
                group
                    .iter()
                    .zip(product.chunks_exact(out_rows))
                    .for_each(|(&t, values)| {
                        out[t * out_rows..(t + 1) * out_rows].copy_from_slice(values);
                    });
            }
            (part, n_part, rows, current) = (next_part, items.len(), out_rows, out);
        }
        ids[v] = part;
        messages[v] = current;
    }
    let root = *postorder.last().ok_or_else(|| anyhow::anyhow!("empty tree"))?;
    Ok(ids[root].iter().map(|&i| messages[root][i as usize]).collect())
}
