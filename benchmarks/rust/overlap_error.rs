//! A posteriori error of a patched Fourier transform, from overlaps.
//!
//! `|y - F x|^2 = |y|^2 + |x|^2 - 2 Re sum_{r,K} <y_r| F |x_K>` for a unitary
//! `F`, over the output regions `y_r` and the input patches `x_K`. The
//! multi-axis operator is a product of one-axis operators, so every site
//! contracts one one-axis core only. Patches that share a prefix share the
//! environment to its left.
use std::sync::atomic::{AtomicUsize, Ordering};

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

impl Env {
    /// Multiply `matrix` onto dimension `at`; `conj` conjugates the matrix.
    fn times(&self, at: usize, matrix: &Mat, conj: bool) -> Self {
        let pre: usize = self.dims[..at].iter().product();
        let post: usize = self.dims[at + 1..].iter().product();
        let (rows, cols) = (matrix.rows, matrix.cols);
        debug_assert_eq!(self.dims[at], rows);
        let mut dims = self.dims.clone();
        dims[at] = cols;
        let mut data = vec![ZERO; pre * cols * post];
        for p in 0..post {
            let source = &self.data[p * pre * rows..][..pre * rows];
            let target = &mut data[p * pre * cols..][..pre * cols];
            for c in 0..cols {
                let out = &mut target[c * pre..][..pre];
                for r in 0..rows {
                    let m = matrix.data[r + rows * c];
                    let m = if conj { m.conj() } else { m };
                    if m == ZERO {
                        continue;
                    }
                    for (o, v) in out.iter_mut().zip(&source[r * pre..][..pre]) {
                        *o += m * v;
                    }
                }
            }
        }
        Self { dims, data }
    }

    fn add(target: &mut Option<Self>, term: Self) {
        match target {
            Some(sum) => {
                for (a, b) in sum.data.iter_mut().zip(&term.data) {
                    *a += b;
                }
            }
            None => *target = Some(term),
        }
    }

    /// Contract site `s`. `patch` is `None` on a prefix site, whose bit is
    /// `fixed` and whose core is the scalar one.
    fn step(
        &self,
        axis: usize,
        operator: &Core,
        output: &Core,
        patch: Option<&Core>,
        fixed: usize,
    ) -> Option<Self> {
        let last = self.dims.len() - 1;
        let mut inputs: Vec<(usize, Option<Self>)> = Vec::with_capacity(2);
        match patch {
            None => inputs.push((fixed, None)),
            Some(core) => {
                for (bit, matrix) in core.iter().enumerate() {
                    if let Some(matrix) = matrix {
                        inputs.push((bit, Some(self.times(last, matrix, false))));
                    }
                }
            }
        }
        let mut next = None;
        for (q, out) in output.iter().enumerate() {
            let Some(out) = out else { continue };
            let mut sum = None;
            for (bit, env) in &inputs {
                if let Some(f) = &operator[bit + 2 * q] {
                    Self::add(
                        &mut sum,
                        env.as_ref().unwrap_or(self).times(1 + axis, f, false),
                    );
                }
            }
            if let Some(sum) = sum {
                Self::add(&mut next, sum.times(0, out, true));
            }
        }
        next
    }
}

/// `|y - F x|` for output regions `y` and input `patches` (sorted by prefix).
pub(super) fn measure(
    regions: &[SubDomainTreeTN<usize>],
    patches: &[KPatch],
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
        .map(|p| cores(p.tree.data(), &single))
        .collect::<Result<_>>()?;
    for (patch, chain) in patches.iter().zip(&inputs) {
        for (core, &bit) in chain.iter().zip(&patch.prefix) {
            let one = core[bit].as_ref().context("zero prefix core")?;
            ensure!(
                one.data.len() == 1 && (one.data[0] - 1.0).norm() < 1e-15,
                "a prefix core must be the scalar one"
            );
        }
    }
    let total = layout.sites();
    let next = AtomicUsize::new(0);
    let overlap = std::thread::scope(|scope| -> Result<f64> {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| -> Result<f64> {
                    let mut sum = 0.0;
                    while let Some(region) = regions.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let output = cores(region.data(), &single)?;
                        let start = Env {
                            dims: vec![1; layout.dims + 2],
                            data: vec![Complex64::new(1.0, 0.0)],
                        };
                        // Environments after 0, 1, ... sites of the shared prefix.
                        let mut shared = vec![Some(start)];
                        let mut before: &[usize] = &[];
                        for (patch, chain) in patches.iter().zip(&inputs) {
                            let common = before
                                .iter()
                                .zip(&patch.prefix)
                                .take_while(|(a, b)| a == b)
                                .count();
                            shared.truncate(common + 1);
                            for s in common..patch.prefix.len() {
                                let env = shared[s].as_ref().and_then(|env| {
                                    env.step(
                                        s % layout.dims,
                                        &fourier[s / layout.dims],
                                        &output[s],
                                        None,
                                        patch.prefix[s],
                                    )
                                });
                                shared.push(env);
                            }
                            before = &patch.prefix;
                            let mut env: Option<Env> = None;
                            for s in patch.prefix.len()..total {
                                let from = if s == patch.prefix.len() {
                                    shared[s].as_ref()
                                } else {
                                    env.as_ref()
                                };
                                env = from.and_then(|e| {
                                    e.step(
                                        s % layout.dims,
                                        &fourier[s / layout.dims],
                                        &output[s],
                                        Some(&chain[s]),
                                        0,
                                    )
                                });
                                if env.is_none() {
                                    break;
                                }
                            }
                            sum += env.map_or(0.0, |e| e.data[0].re);
                        }
                    }
                    Ok(sum)
                })
            })
            .collect();
        let mut sum = 0.0;
        for worker in workers {
            sum += worker.join().map_err(|_| anyhow!("a worker panicked"))??;
        }
        Ok(sum)
    })?;
    let mut output2 = 0.0;
    for region in regions {
        output2 += region.norm()?.powi(2);
    }
    let mut input2 = 0.0;
    for patch in patches {
        input2 += patch.tree.norm()?.powi(2);
    }
    Ok((output2 + input2 - 2.0 * overlap).max(0.0).sqrt())
}
