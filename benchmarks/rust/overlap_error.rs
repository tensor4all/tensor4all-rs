//! A posteriori error of a patched Fourier transform, from overlaps.
//!
//! `|y - F x|^2 = |y|^2 + |x|^2 - 2 Re sum_{r,K} <y_r| F |x_K>` for a unitary
//! `F`, over the output regions `y_r` and the input patches `x_K`. The
//! multi-axis operator is a product of one-axis operators, so every site
//! contracts one one-axis core only. Patches that share a prefix share the
//! environment to its left. The work is split over (region, run of patches), so
//! a few large regions still use every thread.
use std::sync::atomic::{AtomicUsize, Ordering};

use matrixmultiply::{zgemm, CGemmOption::Standard};
use tensor4all_quanticstransform::quantics_fourier_operator;
use tensor4all_treetn::TreeTN;

use super::*;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);

/// A column-major matrix.
struct Mat {
    rows: usize,
    cols: usize,
    data: Vec<Complex64>,
}

/// One matrix per value of the physical bits; `None` for a zero slice.
type Core = Vec<Option<Mat>>;

/// Chain cores of `tree` (nodes `0..n`) with the given physical indices per node.
fn cores(tree: &TreeTN<IdxTensor, usize>, physical: &[Vec<DynIndex>]) -> Result<Vec<Core>> {
    let n = physical.len();
    let tensors: Vec<&IdxTensor> = (0..n)
        .map(|s| {
            tree.node_index(&s)
                .and_then(|node| tree.tensor(node))
                .context("missing chain node")
        })
        .collect::<Result<_>>()?;
    let link = |s: usize| -> Option<DynIndex> {
        tensors[s]
            .indices()
            .iter()
            .find(|i| tensors[s + 1].indices().contains(i))
            .cloned()
    };
    (0..n)
        .map(|s| {
            let left = if s > 0 { link(s - 1) } else { None };
            let right = if s + 1 < n { link(s) } else { None };
            let order: Vec<DynIndex> = left
                .iter()
                .chain(right.iter())
                .chain(physical[s].iter())
                .cloned()
                .collect();
            ensure!(
                order.len() == tensors[s].indices().len(),
                "unexpected chain core"
            );
            let rows = left.map_or(1, |i| i.dim);
            let cols = right.map_or(1, |i| i.dim);
            let values = tensors[s].permute_indices(&order)?.to_vec::<Complex64>()?;
            Ok(values
                .chunks(rows * cols)
                .map(|slice| {
                    slice.iter().any(|v| *v != ZERO).then(|| Mat {
                        rows,
                        cols,
                        data: slice.to_vec(),
                    })
                })
                .collect())
        })
        .collect()
}

/// Environment over (output bond, one operator bond per axis, patch bond).
struct Env {
    dims: Vec<usize>,
    data: Vec<Complex64>,
}

/// Buffers of finished environments, for reuse.
#[derive(Default)]
struct Pool(Vec<Vec<Complex64>>);

impl Pool {
    /// A buffer of `len` unspecified values.
    fn take(&mut self, len: usize) -> Vec<Complex64> {
        let mut data = self.0.pop().unwrap_or_default();
        data.resize(len, ZERO);
        data
    }

    fn give(&mut self, env: Env) {
        self.0.push(env.data);
    }
}

impl Env {
    /// `target += self * matrix` on dimension `at`, or `target = ` if it is `None`.
    fn times(&self, at: usize, matrix: &Mat, target: &mut Option<Self>, pool: &mut Pool) {
        let pre: usize = self.dims[..at].iter().product();
        let post: usize = self.dims[at + 1..].iter().product();
        let (rows, cols) = (matrix.rows, matrix.cols);
        assert_eq!(self.dims[at], rows);
        assert_eq!(self.data.len(), pre * rows * post);
        assert_eq!(matrix.data.len(), rows * cols);
        let beta = if target.is_some() {
            [1.0, 0.0]
        } else {
            [0.0, 0.0]
        };
        let target = target.get_or_insert_with(|| {
            let mut dims = self.dims.clone();
            dims[at] = cols;
            Self {
                dims,
                data: pool.take(pre * cols * post),
            }
        });
        assert_eq!(target.data.len(), pre * cols * post);
        let one = [1.0, 0.0];
        let m = matrix.data.as_ptr().cast::<[f64; 2]>();
        // SAFETY: `Complex64` is `repr(C)` with two `f64`. The asserted lengths
        // cover every index the strides below reach, and `target` is a
        // separate buffer that is borrowed mutably.
        unsafe {
            let a = self.data.as_ptr().cast::<[f64; 2]>();
            let c = target.data.as_mut_ptr().cast::<[f64; 2]>();
            // Loop over the shorter side, so that the products stay large.
            if pre < post {
                for p in 0..pre {
                    zgemm(
                        Standard,
                        Standard,
                        cols,
                        rows,
                        post,
                        one,
                        m,
                        rows as isize,
                        1,
                        a.add(p),
                        pre as isize,
                        (pre * rows) as isize,
                        beta,
                        c.add(p),
                        pre as isize,
                        (pre * cols) as isize,
                    );
                }
            } else {
                for p in 0..post {
                    zgemm(
                        Standard,
                        Standard,
                        pre,
                        rows,
                        cols,
                        one,
                        a.add(p * pre * rows),
                        1,
                        pre as isize,
                        m,
                        1,
                        rows as isize,
                        beta,
                        c.add(p * pre * cols),
                        1,
                        pre as isize,
                    );
                }
            }
        }
    }

    /// Contract site `s`, with the conjugated core `output`. `patch` is `None`
    /// on a prefix site, whose bit is `fixed` and whose core is the scalar one.
    fn step(
        &self,
        axis: usize,
        operator: &Core,
        output: &Core,
        patch: Option<&Core>,
        fixed: usize,
        pool: &mut Pool,
    ) -> Option<Self> {
        let last = self.dims.len() - 1;
        let bits: Vec<(usize, Option<&Mat>)> = match patch {
            None => vec![(fixed, None)],
            Some(core) => (0..2)
                .filter_map(|bit| core[bit].as_ref().map(|m| (bit, Some(m))))
                .collect(),
        };
        let outputs: Vec<(usize, &Mat)> = (0..2)
            .filter_map(|q| output[q].as_ref().map(|m| (q, m)))
            .collect();
        // Multiplications when the output core comes last, and when it comes first.
        let (nb, nq) = (bits.len() as f64, outputs.len() as f64);
        let y = self.dims[0] as f64;
        let y2 = outputs.first()?.1.cols as f64;
        let x = self.dims[last] as f64;
        let (x2, has) = bits.first()?.1.map_or((1.0, 0.0), |m| (m.cols as f64, 1.0));
        let d = self.dims[1 + axis] as f64;
        let d2 = operator.iter().flatten().next()?.cols as f64;
        let rest = self.dims[1..last].iter().product::<usize>() as f64 / d;
        let output_last =
            rest * y * (has * nb * d * x * x2 + nq * nb * d * d2 * x2 + nq * d2 * x2 * y2);
        let output_first = rest * nq * y2 * (y * d * x + has * nb * d * x * x2 + nb * d * d2 * x2);
        let mut next = None;
        if output_last <= output_first {
            let inputs: Vec<(usize, Option<Self>)> = bits
                .iter()
                .map(|&(bit, matrix)| {
                    let mut env = None;
                    if let Some(matrix) = matrix {
                        self.times(last, matrix, &mut env, pool);
                    }
                    (bit, env)
                })
                .collect();
            for &(q, out) in &outputs {
                let mut sum = None;
                for (bit, env) in &inputs {
                    if let Some(f) = &operator[bit + 2 * q] {
                        env.as_ref()
                            .unwrap_or(self)
                            .times(1 + axis, f, &mut sum, pool);
                    }
                }
                if let Some(sum) = sum {
                    sum.times(0, out, &mut next, pool);
                    pool.give(sum);
                }
            }
            inputs
                .into_iter()
                .filter_map(|i| i.1)
                .for_each(|e| pool.give(e));
        } else {
            for &(q, out) in &outputs {
                let mut env = None;
                self.times(0, out, &mut env, pool);
                let env = env?;
                for &(bit, matrix) in &bits {
                    let Some(f) = &operator[bit + 2 * q] else {
                        continue;
                    };
                    let mut input = None;
                    if let Some(matrix) = matrix {
                        env.times(last, matrix, &mut input, pool);
                    }
                    input
                        .as_ref()
                        .unwrap_or(&env)
                        .times(1 + axis, f, &mut next, pool);
                    input.into_iter().for_each(|e| pool.give(e));
                }
                pool.give(env);
            }
        }
        next
    }
}

/// `|z|^2` of the chain `z` whose conjugated cores are `conj`.
fn norm2(chain: &[Core], conj: &[Core], pool: &mut Pool) -> f64 {
    let mut env = Env {
        dims: vec![1, 1],
        data: vec![Complex64::new(1.0, 0.0)],
    };
    for (core, conj) in chain.iter().zip(conj) {
        let mut next = None;
        for (a, b) in core.iter().zip(conj) {
            if let (Some(a), Some(b)) = (a, b) {
                let mut half = None;
                env.times(1, a, &mut half, pool);
                if let Some(half) = half {
                    half.times(0, b, &mut next, pool);
                    pool.give(half);
                }
            }
        }
        let Some(next) = next else { return 0.0 };
        pool.give(std::mem::replace(&mut env, next));
    }
    env.data[0].re
}

fn conjugate(chain: &[Core]) -> Vec<Core> {
    let mat = |m: &Mat| Mat {
        rows: m.rows,
        cols: m.cols,
        data: m.data.iter().map(Complex64::conj).collect(),
    };
    chain
        .iter()
        .map(|core| core.iter().map(|m| m.as_ref().map(mat)).collect())
        .collect()
}

/// Run `work` on every index below `count` on `threads` threads, and sum.
fn parallel_sum(
    threads: usize,
    count: usize,
    work: impl Fn(usize, &mut Pool) -> f64 + Sync,
) -> Result<f64> {
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut pool = Pool::default();
                    let mut sum = 0.0;
                    loop {
                        let job = next.fetch_add(1, Ordering::Relaxed);
                        if job >= count {
                            return sum;
                        }
                        sum += work(job, &mut pool);
                    }
                })
            })
            .collect();
        let mut sum = 0.0;
        for worker in workers {
            sum += worker.join().map_err(|_| anyhow!("a worker panicked"))?;
        }
        Ok(sum)
    })
}

/// `|y - F x|` for output regions `y` and input `patches`, each with the
/// fixed leading sites whose cores are the scalar one (possibly none). Patches
/// sorted by that prefix share their left environments.
pub(super) fn measure(
    regions: &[SubDomainTreeTN<usize>],
    patches: &[(Vec<usize>, &SubDomainTreeTN<usize>)],
    layout: Layout,
    sites: &[DynIndex],
    threads: usize,
) -> Result<f64> {
    let operator = quantics_fourier_operator(layout.bits, FourierOptions::forward())?;
    let physical: Vec<Vec<DynIndex>> = (0..layout.bits)
        .map(|q| {
            Ok(vec![
                operator.input_mappings()[&q][0].internal_index.clone(),
                operator.output_mappings()[&q][0].internal_index.clone(),
            ])
        })
        .collect::<Result<_>>()?;
    let fourier = cores(operator.mpo(), &physical)?;
    let single: Vec<Vec<DynIndex>> = sites.iter().map(|s| vec![s.clone()]).collect();
    let inputs: Vec<Vec<Core>> = patches
        .iter()
        .map(|p| cores(p.1.data(), &single))
        .collect::<Result<_>>()?;
    for (patch, chain) in patches.iter().zip(&inputs) {
        for (core, &bit) in chain.iter().zip(&patch.0) {
            let one = core[bit].as_ref().context("zero prefix core")?;
            ensure!(
                one.data.len() == 1 && (one.data[0] - 1.0).norm() < 1e-15,
                "a prefix core must be the scalar one"
            );
        }
    }
    let outputs: Vec<(Vec<Core>, Vec<Core>)> = regions
        .iter()
        .map(|region| {
            let chain = cores(region.data(), &single)?;
            let conj = conjugate(&chain);
            Ok((chain, conj))
        })
        .collect::<Result<_>>()?;
    let total = layout.sites();
    // Tasks of similar cost: a region and a run of patches, large regions first.
    let weights: Vec<f64> = outputs
        .iter()
        .map(|(chain, _)| {
            let bond = |core: &Core| core.iter().flatten().next().map_or(0, |m| m.cols) as f64;
            chain.iter().map(|c| bond(c) * (bond(c) + 32.0)).sum()
        })
        .collect();
    let share = weights.iter().sum::<f64>() / (32 * threads) as f64;
    let mut tasks: Vec<(f64, usize, std::ops::Range<usize>)> = Vec::new();
    for (region, weight) in weights.iter().enumerate() {
        let parts = ((weight / share).ceil() as usize).clamp(1, patches.len());
        for part in 0..parts {
            let cut = |p: usize| p * patches.len() / parts;
            tasks.push((weight / parts as f64, region, cut(part)..cut(part + 1)));
        }
    }
    tasks.sort_by(|a, b| b.0.total_cmp(&a.0));
    let overlap = parallel_sum(threads, tasks.len(), |task, pool| {
        let (_, region, range) = &tasks[task];
        let output = &outputs[*region].1;
        let start = Env {
            dims: vec![1; layout.dims + 2],
            data: vec![Complex64::new(1.0, 0.0)],
        };
        let mut sum = 0.0;
        // Environments after 0, 1, ... sites of the shared prefix.
        let mut shared = vec![Some(start)];
        let mut before: &[usize] = &[];
        for (patch, chain) in patches[range.clone()].iter().zip(&inputs[range.clone()]) {
            let common = before
                .iter()
                .zip(&patch.0)
                .take_while(|(a, b)| a == b)
                .count();
            shared
                .drain(common + 1..)
                .flatten()
                .for_each(|e| pool.give(e));
            let step = |env: &Env, s: usize, core: Option<&Core>, bit: usize, pool: &mut Pool| {
                let operator = &fourier[s / layout.dims];
                env.step(s % layout.dims, operator, &output[s], core, bit, pool)
            };
            for s in common..patch.0.len() {
                let env = shared[s]
                    .as_ref()
                    .and_then(|env| step(env, s, None, patch.0[s], pool));
                shared.push(env);
            }
            before = &patch.0;
            let depth = patch.0.len();
            let mut env: Option<Env> = None;
            for s in depth..total {
                let from = if s == depth {
                    shared[s].as_ref()
                } else {
                    env.as_ref()
                };
                let next = from.and_then(|e| step(e, s, Some(&chain[s]), 0, pool));
                if let Some(old) = std::mem::replace(&mut env, next) {
                    pool.give(old);
                }
                if env.is_none() {
                    break;
                }
            }
            if let Some(env) = env {
                sum += env.data[0].re;
                pool.give(env);
            }
        }
        sum
    })?;
    let output2 = parallel_sum(threads, outputs.len(), |r, pool| {
        norm2(&outputs[r].0, &outputs[r].1, pool)
    })?;
    let input2 = parallel_sum(threads, inputs.len(), |k, pool| {
        norm2(&inputs[k], &conjugate(&inputs[k]), pool)
    })?;
    Ok((output2 + input2 - 2.0 * overlap).max(0.0).sqrt())
}
