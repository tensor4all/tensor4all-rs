//! Scaling test of the adaptive patched Fourier transform on small 1D and 2D
//! Green's functions (tensor4all-meta#194, step 2).
//!
//! `run MODEL R T EPS CAP LANES` builds G(k) on 2^R points per axis,
//! compresses it into adaptive sharp dyadic k patches, and runs
//! `patched_fourier_transform_on_lanes` with `MergePolicy::Tolerance` and an
//! isometric Level 0 at relative tolerance `EPS`. Models:
//! - 1D, G = 1 / (iπT − 2 cos k − μ): `c0` (μ = 0) and `c1` (μ = 1);
//! - 1D real time, G<(k, t) = f(ε_k) e^{−i ε_k t} with ε_k = −2 cos k and
//!   the Fermi function f at β = 50: `rt`, where the `T` argument is the
//!   time t (tensor4all-meta#194);
//! - 2D, G = 1 / (iπT + ξ(k)), as in the 2D route benchmark: `s0`
//!   (2 cos kx + 2 cos ky), `s1` (s0 + 1), `s2` (s0 − 1.2 cos kx cos ky) and
//!   `t0` (s0 + 2 cos(kx + ky)).
//!
//! A patch is built by TT-SVD of the exact values on its box within its volume
//! share of the input budget `EPS / 10`, and it is halved on its next site
//! while its train has a bond above `CAP`. The result is scored against dense
//! FFTs of the true G and of the input. One JSON object is printed with the
//! input patches, Level 0 (a separate run stopped after Level 0), every merge
//! level (live output regions, ranks, Σχ³) and the final r patches.
//!
//! Site `D l + a` carries bit `l` of axis `a` (D axes): most significant first
//! on input, least significant first on the transformed output.
#![recursion_limit = "256"]
use std::{collections::BTreeMap, num::NonZeroUsize, time::Instant};

use anyhow::{anyhow, ensure, Context, Result};
use num_complex::Complex64;
use serde_json::{json, Value};
use tensor4all_core::{
    outer_product, AnyScalar, DynIndex, FactorizeOptions, IdxTensor, SvdTruncationPolicy,
    TensorIndex,
};
use tensor4all_partitionedtreetn::{
    reconstruction::{
        CoverageContract, MergePolicy, MergeRefineLiveRegion, MergeRefineResult,
        OperatorApplication, ReconstructionTolerance,
    },
    PartitionedTreeTN, Projector, SubDomainTreeTN, TenferroLanes,
};
use tensor4all_quanticstransform::{
    patched_fourier_transform_on_lanes, FourierOptions, PatchedFourierOptions,
};
use tensor4all_tensorbackend::{explicit::Session, CpuBackend, CpuEngine, CpuExecutionContext};
use tensor4all_treetn::{factorize_tensor_to_treetn_with_on_session, ApplyOptions, TreeTopology};

#[path = "baseline.rs"]
mod baseline;
#[path = "dense_fft.rs"]
mod dense_fft;
#[path = "method_c.rs"]
mod method_c;
#[path = "overlap_error.rs"]
mod overlap_error;
#[path = "unpatched.rs"]
mod unpatched;

const PI: f64 = std::f64::consts::PI;
/// Level 0 share of the allowance, as in the 2D benchmark.
const LEAF_SHARE: f64 = 0.5;
/// Input budget relative to the transform tolerance.
const INPUT_FRACTION: f64 = 0.1;
/// A patch keeps at least this many free sites.
const MIN_FREE: usize = 2;

/// `options` with the operator tolerance `OPERATOR_TOL`, if that is set to a
/// number. The default resolves the operator to 1e-14, at a larger bond.
fn loosened(mut options: FourierOptions) -> FourierOptions {
    let set = std::env::var("OPERATOR_TOL").ok();
    if let Some(tolerance) = set.and_then(|t| t.parse().ok()) {
        options.tolerance = tolerance;
    }
    options
}

/// Test dispersion and its number of axes.
#[derive(Clone, Copy)]
enum Model {
    Chain(f64),
    RealTime(f64),
    Square(f64, f64),
    Triangular,
    /// Simple cubic, 2 (cos kx + cos ky + cos kz) + shift.
    Cubic(f64),
}

impl Model {
    fn parse(name: &str) -> Result<Self> {
        match name {
            "c0" => Ok(Self::Chain(0.0)),
            "c1" => Ok(Self::Chain(1.0)),
            "rt" => Ok(Self::RealTime(50.0)),
            "s0" => Ok(Self::Square(0.0, 0.0)),
            "s1" => Ok(Self::Square(1.0, 0.0)),
            "s2" => Ok(Self::Square(0.0, -1.2)),
            "t0" => Ok(Self::Triangular),
            "q3" => Ok(Self::Cubic(-3.0)),
            "q0" => Ok(Self::Cubic(0.0)),
            other => Err(anyhow!(
                "unknown model {other}; use c0, c1, rt, s0, s1, s2, t0, q3 or q0"
            )),
        }
    }

    fn dims(self) -> usize {
        match self {
            Self::Chain(_) | Self::RealTime(_) => 1,
            Self::Square(..) | Self::Triangular => 2,
            Self::Cubic(_) => 3,
        }
    }

    /// G at momentum `k`; `temperature` is the time t for [`Self::RealTime`].
    fn green(self, k: &[f64], temperature: f64) -> Complex64 {
        let omega = PI * temperature;
        match self {
            Self::Chain(mu) => Complex64::new(-2.0 * k[0].cos() - mu, omega).inv(),
            Self::RealTime(beta) => {
                let energy = -2.0 * k[0].cos();
                let fermi = 1.0 / ((beta * energy).exp() + 1.0);
                Complex64::from_polar(fermi, -energy * temperature)
            }
            Self::Square(shift, cross) => {
                let xi = 2.0 * (k[0].cos() + k[1].cos()) + shift + cross * k[0].cos() * k[1].cos();
                Complex64::new(xi, omega).inv()
            }
            Self::Cubic(shift) => {
                let xi = 2.0 * (k[0].cos() + k[1].cos() + k[2].cos()) + shift;
                Complex64::new(xi, omega).inv()
            }
            Self::Triangular => {
                let xi = 2.0 * (k[0].cos() + k[1].cos() + (k[0] + k[1]).cos());
                Complex64::new(xi, omega).inv()
            }
        }
    }
}

/// Site layout: `dims` axes of `bits` bits, interleaved.
#[derive(Clone, Copy)]
struct Layout {
    dims: usize,
    bits: usize,
}

impl Layout {
    fn sites(self) -> usize {
        self.dims * self.bits
    }

    /// Weight of input site `s` (most significant first) in the row-major
    /// natural index `k_0 2^{R(D-1)} + ... + k_{D-1}`.
    fn weight_in(self, s: usize) -> usize {
        let (level, axis) = (s / self.dims, s % self.dims);
        1 << (self.bits - 1 - level + self.bits * (self.dims - 1 - axis))
    }

    /// Weight of output site `s` (least significant first) in the same order.
    fn weight_out(self, s: usize) -> usize {
        let (level, axis) = (s / self.dims, s % self.dims);
        1 << (level + self.bits * (self.dims - 1 - axis))
    }

    /// Site positions of one axis, bit 0 first.
    fn axis_sites(self, axis: usize) -> impl Iterator<Item = usize> {
        (0..self.bits).map(move |level| level * self.dims + axis)
    }
}

/// One input patch: its site prefix and its train.
struct KPatch {
    prefix: Vec<usize>,
    bonds: Vec<usize>,
    tree: SubDomainTreeTN<usize>,
}

/// Values of `g` on the box a prefix fixes, column-major over the free sites
/// (the first free site fastest).
fn patch_values(g: &[Complex64], layout: Layout, prefix: &[usize]) -> Vec<Complex64> {
    let depth = prefix.len();
    let free = layout.sites() - depth;
    let base = prefix
        .iter()
        .enumerate()
        .fold(0usize, |acc, (s, &b)| acc | (b * layout.weight_in(s)));
    (0..1usize << free)
        .map(|flat| {
            let offset = (0..free).fold(0usize, |acc, j| {
                acc | (((flat >> j) & 1) * layout.weight_in(depth + j))
            });
            g[base | offset]
        })
        .collect()
}

/// TT-SVD of one patch within `budget2`, embedded on all `sites`.
fn build_patch(
    g: &[Complex64],
    layout: Layout,
    sites: &[DynIndex],
    prefix: Vec<usize>,
    budget2: f64,
    context: &CpuExecutionContext,
) -> Result<KPatch> {
    let total = layout.sites();
    let depth = prefix.len();
    let free = total - depth;
    ensure!(
        free >= MIN_FREE,
        "a patch needs at least {MIN_FREE} free sites"
    );
    let local = &sites[depth..];
    let tensor = IdxTensor::from_dense(local.to_vec(), patch_values(g, layout, &prefix))?;
    let topology = TreeTopology::new(
        local
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, site)| (depth + i, vec![site]))
            .collect(),
        (depth + 1..total).map(|node| (node - 1, node)).collect(),
    );
    let policy = SvdTruncationPolicy::new(budget2 / (free - 1) as f64)
        .with_absolute()
        .with_squared_values()
        .with_discarded_tail_sum();
    let options = FactorizeOptions::svd().with_svd_policy(policy);
    let mut tree = context.with_session(|exec| {
        factorize_tensor_to_treetn_with_on_session(
            &tensor,
            &topology,
            options,
            &(total - 1),
            &mut Session::new(exec),
        )
    })??;
    let bonds = tree.link_dims();
    // Prepend one-hot nodes for the fixed prefix, as the 2D fixtures do.
    let mut first = tree.node_index(&depth).context("missing first node")?;
    for site in (0..depth).rev() {
        let link = DynIndex::new_dyn(1);
        let unit = IdxTensor::ones(std::slice::from_ref(&link))?;
        let endpoint = tree.tensor(first).context("missing endpoint")?;
        tree.replace_tensor(first, outer_product(endpoint, &unit)?)?;
        let onehot = IdxTensor::onehot(&[(sites[site].clone(), prefix[site]), (link.clone(), 0)])?
            .scale(AnyScalar::new_complex(1.0, 0.0))?;
        let node = tree.add_tensor(site, onehot)?;
        tree.connect(node, &link, first, &link)?;
        first = node;
    }
    let projector = Projector::from_pairs(
        prefix
            .iter()
            .enumerate()
            .map(|(site, &bit)| (sites[site].clone(), bit)),
    )?;
    Ok(KPatch {
        prefix,
        bonds,
        tree: SubDomainTreeTN::new(tree, projector)?,
    })
}

/// Adaptive dyadic patches: halve a patch on its next site while its bond
/// exceeds `cap`.
fn build_patches(
    g: &[Complex64],
    layout: Layout,
    sites: &[DynIndex],
    total2: f64,
    cap: usize,
    context: &CpuExecutionContext,
) -> Result<Vec<KPatch>> {
    let size = g.len() as f64;
    let mut stack = vec![Vec::new()];
    let mut done = Vec::new();
    while let Some(prefix) = stack.pop() {
        let free = layout.sites() - prefix.len();
        let budget2 = total2 * (1usize << free) as f64 / size;
        let patch = build_patch(g, layout, sites, prefix.clone(), budget2, context)?;
        let bond = patch.bonds.iter().copied().max().unwrap_or(1);
        if bond > cap && free > MIN_FREE {
            for bit in [1, 0] {
                let mut child = prefix.clone();
                child.push(bit);
                stack.push(child);
            }
        } else {
            done.push(patch);
        }
    }
    done.sort_by(|a, b| a.prefix.cmp(&b.prefix));
    Ok(done)
}

/// The patches of [`build_patches`], without testing the boxes above `start`
/// fixed sites first: their SVD dominates the cost and they are always split.
/// Where both halves of such a box end at `start`, the box itself is tested.
fn build_patches_from(
    g: &[Complex64],
    layout: Layout,
    sites: &[DynIndex],
    total2: f64,
    cap: usize,
    start: usize,
    threads: usize,
) -> Result<Vec<KPatch>> {
    let size = g.len() as f64;
    let next = std::sync::atomic::AtomicUsize::new(0);
    let budget2 = |depth: usize| total2 * (1usize << (layout.sites() - depth)) as f64 / size;
    let mut done = std::thread::scope(|scope| -> Result<Vec<KPatch>> {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| -> Result<Vec<KPatch>> {
                    let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
                    let mut done = Vec::new();
                    loop {
                        let job = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if job >= 1 << start {
                            return Ok(done);
                        }
                        let first: Vec<usize> =
                            (0..start).map(|s| (job >> (start - 1 - s)) & 1).collect();
                        let mut stack = vec![first];
                        while let Some(prefix) = stack.pop() {
                            let depth = prefix.len();
                            let patch = build_patch(
                                g,
                                layout,
                                sites,
                                prefix.clone(),
                                budget2(depth),
                                &context,
                            )?;
                            let bond = patch.bonds.iter().copied().max().unwrap_or(1);
                            if bond > cap && layout.sites() - depth > MIN_FREE {
                                for bit in [1, 0] {
                                    let mut child = prefix.clone();
                                    child.push(bit);
                                    stack.push(child);
                                }
                            } else {
                                done.push(patch);
                            }
                        }
                    }
                })
            })
            .collect();
        let mut all = Vec::new();
        for worker in workers {
            all.extend(worker.join().map_err(|_| anyhow!("a worker panicked"))??);
        }
        Ok(all)
    })?;
    done.sort_by(|a, b| a.prefix.cmp(&b.prefix));
    let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
    for depth in (1..=start).rev() {
        let mut kept: Vec<KPatch> = Vec::with_capacity(done.len());
        for patch in done {
            let pair = patch.prefix.len() == depth
                && kept.last().is_some_and(|last| {
                    last.prefix.len() == depth
                        && last.prefix[..depth - 1] == patch.prefix[..depth - 1]
                });
            if pair {
                let parent = patch.prefix[..depth - 1].to_vec();
                let whole = build_patch(g, layout, sites, parent, budget2(depth - 1), &context)?;
                if whole.bonds.iter().copied().max().unwrap_or(1) <= cap {
                    kept.pop();
                    kept.push(whole);
                    continue;
                }
            }
            kept.push(patch);
        }
        done = kept;
    }
    Ok(done)
}

/// Dense values of a partition in natural order, where `weight` maps a site
/// position to the bit weight it carries.
fn dense_values(
    partition: &PartitionedTreeTN<usize>,
    sites: &[DynIndex],
    weight: impl Fn(usize) -> usize,
) -> Result<Vec<Complex64>> {
    let dense = partition.to_dense::<Complex64>()?;
    let order = dense.external_indices();
    let flat = dense.to_vec::<Complex64>()?;
    let mut out = vec![Complex64::new(0.0, 0.0); flat.len()];
    let weights: Vec<usize> = order
        .iter()
        .map(|index| {
            sites
                .iter()
                .position(|site| site == index)
                .map(&weight)
                .context("unknown dense index")
        })
        .collect::<Result<_>>()?;
    for (f, value) in flat.into_iter().enumerate() {
        let natural = weights
            .iter()
            .enumerate()
            .fold(0usize, |acc, (position, &w)| {
                acc | (((f >> position) & 1) * w)
            });
        out[natural] = value;
    }
    Ok(out)
}

/// Normalized forward DFT over all axes of a row-major array.
fn dft(values: &mut [Complex64], layout: Layout) {
    let size = 1usize << layout.bits;
    if layout.dims == 1 {
        dense_fft::fft(values);
        let scale = (size as f64).sqrt().recip();
        values.iter_mut().for_each(|v| *v *= scale);
    } else if layout.dims == 2 {
        dense_fft::fft2_normalized(values, size);
    } else {
        dft_axes(values, layout, 0..layout.dims);
    }
}

/// Normalized forward DFT over some axes of a row-major array.
fn dft_axes(values: &mut [Complex64], layout: Layout, axes: std::ops::Range<usize>) {
    let size = 1usize << layout.bits;
    let scale = (size as f64).sqrt().recip();
    {
        let mut line = vec![Complex64::new(0.0, 0.0); size];
        for axis in axes {
            let stride = 1usize << (layout.bits * (layout.dims - 1 - axis));
            for start in (0..values.len()).filter(|i| (i / stride) % size == 0) {
                for (n, v) in line.iter_mut().enumerate() {
                    *v = values[start + n * stride];
                }
                dense_fft::fft(&mut line);
                for (n, v) in line.iter().enumerate() {
                    values[start + n * stride] = v * scale;
                }
            }
        }
    }
}

fn rel_l2(values: &[Complex64], exact: &[Complex64]) -> f64 {
    let diff: f64 = values
        .iter()
        .zip(exact)
        .map(|(a, b)| (a - b).norm_sqr())
        .sum();
    let norm: f64 = exact.iter().map(Complex64::norm_sqr).sum();
    (diff / norm).sqrt()
}

/// Periodic distance from r = 0 of the r interval a prefix (depth, value) fixes.
fn distance(bits: usize, depth: usize, value: usize) -> usize {
    let size = 1usize << bits;
    let side = 1usize << (bits - depth);
    let start = value * side;
    if start == 0 {
        0
    } else {
        start.min(size - (start + side - 1))
    }
}

/// `[depth, value, distance]` per axis, then items, terms, bond, parameters.
fn region_json(bits: usize, region: &MergeRefineLiveRegion) -> Value {
    let mut row: Vec<Value> = Vec::new();
    for &(depth, value) in &region.prefix {
        row.extend([
            json!(depth),
            json!(value),
            json!(distance(bits, depth, value)),
        ]);
    }
    row.extend([
        json!(region.items),
        json!(region.terms),
        json!(region.max_bond_dim),
        json!(region.parameters),
    ]);
    Value::Array(row)
}

fn depth_key(region: &MergeRefineLiveRegion) -> String {
    region
        .prefix
        .iter()
        .map(|p| p.0.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn level_json(
    bits: usize,
    level: usize,
    transient: usize,
    regions: &[MergeRefineLiveRegion],
) -> Value {
    let mut depths = BTreeMap::<String, usize>::new();
    for region in regions {
        *depths.entry(depth_key(region)).or_default() += 1;
    }
    json!({
        "level": level,
        "regions": regions.len(),
        "items": regions.iter().map(|r| r.items).sum::<usize>(),
        "terms": regions.iter().map(|r| r.terms).sum::<usize>(),
        "max_bond": regions.iter().map(|r| r.max_bond_dim).max().unwrap_or(0),
        "max_transient_bond": transient,
        "params": regions.iter().map(|r| r.parameters).sum::<usize>(),
        "bond_cube_sum": regions.iter().map(|r| r.bond_cube_sum).sum::<f64>(),
        "region_depths": depths,
        "region_rows": regions.iter().map(|r| region_json(bits, r)).collect::<Vec<_>>(),
    })
}

fn parameters(term: &SubDomainTreeTN<usize>) -> usize {
    let data = term.data();
    data.node_names()
        .iter()
        .filter_map(|n| data.node_index(n))
        .filter_map(|i| data.tensor(i))
        .map(|x| x.dims().iter().product::<usize>())
        .sum()
}

/// Live regions of a finished result, in the level-report shape.
fn result_regions(
    result: &MergeRefineResult<usize>,
    layout: Layout,
    sites: &[DynIndex],
) -> Vec<MergeRefineLiveRegion> {
    result
        .regions()
        .map(|(output, terms)| {
            // The output carries r least significant first, so an axis'
            // prefix (most significant first) starts at its last bit.
            let prefix = (0..layout.dims)
                .map(|axis| {
                    let axis_sites: Vec<usize> = layout.axis_sites(axis).collect();
                    let fixed: Vec<usize> = axis_sites
                        .iter()
                        .rev()
                        .map_while(|&s| output.get(&sites[s]))
                        .collect();
                    (fixed.len(), fixed.iter().fold(0, |acc, &b| (acc << 1) | b))
                })
                .collect();
            MergeRefineLiveRegion {
                spectator: 0,
                prefix,
                items: terms.len(),
                terms: terms.len(),
                max_bond_dim: terms
                    .iter()
                    .map(SubDomainTreeTN::max_bond_dim)
                    .max()
                    .unwrap_or(0),
                parameters: terms.iter().map(parameters).sum(),
                bond_cube_sum: terms
                    .iter()
                    .map(|t| (t.max_bond_dim() as f64).powi(3))
                    .sum(),
            }
        })
        .collect()
}

fn peak_rss_gib() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kib: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib / (1024.0 * 1024.0))
}

fn transform(
    lanes: &mut TenferroLanes,
    state: &PartitionedTreeTN<usize>,
    axes: &[Vec<DynIndex>],
    eps: f64,
    lanes_count: usize,
    output_depth: Option<usize>,
    fourier: FourierOptions,
    coverage: CoverageContract,
) -> Result<MergeRefineResult<usize>> {
    let mut options = PatchedFourierOptions {
        tolerance: ReconstructionTolerance {
            rtol: eps,
            atol: 0.0,
        },
        ..Default::default()
    };
    options.merge_refine.merge_policy = MergePolicy::Tolerance;
    // The overlap charge of the fit cannot resolve below about 2.4e-7 of a
    // leaf's norm, which equal leaf budgets reach near 4000 leaves.
    options.merge_refine.application = match std::env::var("LEVEL0").as_deref() {
        Ok("certified") => OperatorApplication::certified(LEAF_SHARE),
        _ => OperatorApplication::isometric(ApplyOptions::fit(), LEAF_SHARE),
    };
    options.merge_refine.max_work_items = options.merge_refine.max_work_items.max(state.len());
    options.merge_refine.max_parallel_leaf_applications = NonZeroUsize::new(lanes_count);
    options.merge_refine.output_depth = output_depth;
    options.merge_refine.coverage = coverage;
    Ok(patched_fourier_transform_on_lanes(
        lanes, state, &0, axes, fourier, &options,
    )?)
}

fn run(
    name: &str,
    bits: usize,
    temperature: f64,
    eps: f64,
    cap: usize,
    lanes_count: usize,
) -> Result<()> {
    let model = Model::parse(name)?;
    let layout = Layout {
        dims: model.dims(),
        bits,
    };
    let size = 1usize << bits;
    let g: Vec<Complex64> = (0..1usize << layout.sites())
        .map(|natural| {
            let k: Vec<f64> = (0..layout.dims)
                .map(|axis| {
                    let j = (natural >> (bits * (layout.dims - 1 - axis))) % size;
                    2.0 * PI * j as f64 / size as f64
                })
                .collect();
            model.green(&k, temperature)
        })
        .collect();
    let norm2: f64 = g.iter().map(Complex64::norm_sqr).sum();
    let sites: Vec<DynIndex> = (0..layout.sites()).map(|_| DynIndex::new_dyn(2)).collect();
    let axes: Vec<Vec<DynIndex>> = (0..layout.dims)
        .map(|axis| layout.axis_sites(axis).map(|s| sites[s].clone()).collect())
        .collect();

    let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
    let begin = Instant::now();
    let total2 = (INPUT_FRACTION * eps).powi(2) * norm2;
    let patches = build_patches(&g, layout, &sites, total2, cap, &context)?;
    let build_seconds = begin.elapsed().as_secs_f64();
    let state =
        PartitionedTreeTN::from_subdomains(patches.iter().map(|p| p.tree.clone()).collect())?;

    // Dense references: the transform of the true G and of the input.
    let mut exact = g.clone();
    dft(&mut exact, layout);
    let mut input = dense_values(&state, &sites, |s| layout.weight_in(s))?;
    let input_error = rel_l2(&input, &g);
    dft(&mut input, layout);
    drop(g);

    let mut lanes = TenferroLanes::new((0..lanes_count).map(|_| CpuEngine::serial()).collect())?;
    let begin = Instant::now();
    let level0 = transform(
        &mut lanes,
        &state,
        &axes,
        eps,
        lanes_count,
        Some(0),
        FourierOptions::forward(),
        CoverageContract::Complete,
    )?;
    let level0_seconds = begin.elapsed().as_secs_f64();
    let level0_regions = result_regions(&level0, layout, &sites);
    drop(level0);

    let begin = Instant::now();
    let result = transform(
        &mut lanes,
        &state,
        &axes,
        eps,
        lanes_count,
        None,
        FourierOptions::forward(),
        CoverageContract::Complete,
    )?;
    let seconds = begin.elapsed().as_secs_f64();
    let report = result.report().clone();
    let final_regions = result_regions(&result, layout, &sites);
    let mut levels = vec![level_json(bits, 0, 0, &level0_regions)];
    for level in &report.levels {
        levels.push(level_json(
            bits,
            level.level,
            level.max_transient_bond_dim,
            &level.live_regions,
        ));
    }
    let output = dense_values(&result.into_partition()?, &sites, |s| layout.weight_out(s))?;
    let final_bond = final_regions
        .iter()
        .map(|r| r.max_bond_dim)
        .max()
        .unwrap_or(0);
    let hump = report
        .levels
        .iter()
        .map(|l| {
            l.max_transient_bond_dim.max(
                l.live_regions
                    .iter()
                    .map(|r| r.max_bond_dim)
                    .max()
                    .unwrap_or(0),
            )
        })
        .max()
        .unwrap_or(0);

    println!(
        "{}",
        json!({
            "model": name, "dims": layout.dims, "bits": bits, "temperature": temperature,
            "eps": eps, "cap": cap, "lanes": lanes_count,
            "input": {
                "patches": patches.len(),
                "build_seconds": build_seconds,
                "max_bond": patches.iter().flat_map(|p| p.bonds.iter().copied()).max().unwrap_or(1),
                "params": patches.iter().map(|p| parameters(&p.tree)).sum::<usize>(),
                "rel_l2_vs_true": input_error,
                "rows": patches.iter().map(|p| json!([p.prefix.len(),
                    p.prefix.iter().fold(0usize, |acc, &b| (acc << 1) | b),
                    p.bonds.iter().copied().max().unwrap_or(1)])).collect::<Vec<_>>(),
            },
            "level0_seconds": level0_seconds,
            "leaf_image_max_bond": levels[0]["max_bond"],
            "transform_seconds": seconds,
            "peak_rss_gib": peak_rss_gib(),
            "error_bound": report.error_bound,
            "absolute_tolerance": report.absolute_tolerance,
            "application_error_bound": report.application_error_bound,
            "refined_regions": report.refined_regions,
            "stopped_regions": report.stopped_regions,
            "max_transient_bond": report.max_transient_bond_dim,
            "hump_bond": hump,
            "final_bond": final_bond,
            "final": level_json(bits, report.level_count, 0, &final_regions),
            "levels": levels,
            "error_vs_true": rel_l2(&output, &exact),
            "error_vs_input_dft": rel_l2(&output, &input),
        })
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [command, model, bits, temperature, eps, cap, lanes] if command == "run" => run(
            model,
            bits.parse()?,
            temperature.parse()?,
            eps.parse()?,
            cap.parse()?,
            lanes.parse()?,
        ),
        [command, model, bits, temperature, eps, cap, lanes, work_cap, final_cap, policy]
            if command == "method-c" =>
        {
            method_c::run(
                model,
                bits.parse()?,
                temperature.parse()?,
                eps.parse()?,
                cap.parse()?,
                lanes.parse()?,
                work_cap,
                final_cap,
                policy,
            )
        }
        [command, model, bits, temperature, eps, cap, lanes, forward, inverse, final_cap, policy]
            if command == "roundtrip" =>
        {
            method_c::roundtrip(
                model,
                bits.parse()?,
                temperature.parse()?,
                eps.parse()?,
                cap.parse()?,
                lanes.parse()?,
                forward,
                inverse,
                final_cap,
                policy,
            )
        }
        [command, model, bits, temperature, eps, rules, threads] if command == "unpatched" => {
            unpatched::run(
                model,
                bits.parse()?,
                temperature.parse()?,
                eps.parse()?,
                rules,
                threads,
            )
        }
        [command, model, bits, temperature, eps, input_eps, threads, check]
            if command == "baseline" =>
        {
            baseline::run(
                model,
                bits.parse()?,
                temperature.parse()?,
                eps.parse()?,
                input_eps.parse()?,
                threads.parse()?,
                check,
            )
        }
        _ => Err(anyhow!(
            "usage: baseline MODEL R T EPS INPUT_EPS THREADS dense|roundtrip|both|none | unpatched MODEL R T EPS RTOL[+SWEEP][/RTOL[+SWEEP]][,...] THREADS[,...] | roundtrip MODEL R T EPS CAP LANES FORWARD_RULE[@TIGHTER_EPS | +FLAGS[@TOL] as an inverse rule] INVERSE_RULE[~TAU][@TOL][,...] FINAL_RULE POLICY | run MODEL R T EPS CAP LANES | method-c MODEL R T EPS CAP LANES WORK_RULE FINAL_RULE (a cap, work, params, cheap, grown, look:LEVELS or level0) cert|half|round|quad"
        )),
    }
}
