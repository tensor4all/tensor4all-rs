//! One-dimensional scaling test of the adaptive patched Fourier transform
//! (tensor4all-meta#194, step 2).
//!
//! `run MODEL R T EPS CAP LANES` builds G(k) = 1 / (iπT − 2 cos k − μ) on 2^R
//! points (`MODEL` is `c0`, μ = 0, or `c1`, μ = 1), compresses it into
//! adaptive sharp dyadic k patches, and runs `patched_fourier_transform_on_lanes`
//! with `MergePolicy::Tolerance` and an isometric Level 0 at relative
//! tolerance `EPS`. A patch is built by TT-SVD of the exact values on its
//! interval within its volume share of the input budget `EPS / 10`, and it is
//! halved while its train has a bond above `CAP`. The result is scored against
//! dense FFTs of the true G and of the input. One JSON object is printed with
//! the input patches, Level 0 (a separate run stopped after Level 0), every
//! merge level (live output regions, ranks, Σχ³) and the final r patches.
//!
//! Sites are most significant first on input; the transformed output carries
//! bit `l`, least significant first, of r on node `l`.
use std::{num::NonZeroUsize, time::Instant};

use anyhow::{anyhow, ensure, Context, Result};
use num_complex::Complex64;
use serde_json::{json, Value};
use tensor4all_core::{
    outer_product, AnyScalar, DynIndex, FactorizeOptions, IdxTensor, SvdTruncationPolicy,
    TensorIndex,
};
use tensor4all_partitionedtreetn::{
    reconstruction::{
        MergePolicy, MergeRefineLiveRegion, MergeRefineResult, OperatorApplication,
        ReconstructionTolerance,
    },
    PartitionedTreeTN, Projector, SubDomainTreeTN, TenferroLanes,
};
use tensor4all_quanticstransform::{
    patched_fourier_transform_on_lanes, FourierOptions, PatchedFourierOptions,
};
use tensor4all_tensorbackend::{explicit::Session, CpuBackend, CpuEngine, CpuExecutionContext};
use tensor4all_treetn::{factorize_tensor_to_treetn_with_on_session, ApplyOptions, TreeTopology};

#[allow(dead_code)]
#[path = "dense_fft.rs"]
mod dense_fft;

const PI: f64 = std::f64::consts::PI;
/// Level 0 share of the allowance, as in the 2D benchmark.
const LEAF_SHARE: f64 = 0.5;
/// Input budget relative to the transform tolerance.
const INPUT_FRACTION: f64 = 0.1;
/// A patch keeps at least this many free sites.
const MIN_FREE: usize = 2;

fn chemical_potential(model: &str) -> Result<f64> {
    match model {
        "c0" => Ok(0.0),
        "c1" => Ok(1.0),
        other => Err(anyhow!("unknown model {other}; use c0 or c1")),
    }
}

/// One input patch: its prefix (most significant first) and its train.
struct KPatch {
    prefix: Vec<usize>,
    bonds: Vec<usize>,
    tree: SubDomainTreeTN<usize>,
}

/// Values of `g` on the interval a prefix fixes, column-major over the free
/// sites (the first free site fastest).
fn patch_values(g: &[Complex64], bits: usize, prefix: &[usize]) -> Vec<Complex64> {
    let depth = prefix.len();
    let free = bits - depth;
    let base = prefix.iter().fold(0usize, |acc, &b| (acc << 1) | b) << free;
    (0..1usize << free)
        .map(|flat| {
            let offset =
                (0..free).fold(0usize, |acc, j| acc | (((flat >> j) & 1) << (free - 1 - j)));
            g[base + offset]
        })
        .collect()
}

/// TT-SVD of one patch within `budget2`, embedded on all `sites`.
fn build_patch(
    g: &[Complex64],
    sites: &[DynIndex],
    prefix: Vec<usize>,
    budget2: f64,
    context: &CpuExecutionContext,
) -> Result<KPatch> {
    let bits = sites.len();
    let depth = prefix.len();
    let free = bits - depth;
    ensure!(
        free >= MIN_FREE,
        "a patch needs at least {MIN_FREE} free sites"
    );
    let local = &sites[depth..];
    let tensor = IdxTensor::from_dense(local.to_vec(), patch_values(g, bits, &prefix))?;
    let topology = TreeTopology::new(
        local
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, site)| (depth + i, vec![site]))
            .collect(),
        (depth + 1..bits).map(|node| (node - 1, node)).collect(),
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
            &(bits - 1),
            &mut Session::new(exec),
        )
    })??;
    let bonds = tree.link_dims();
    // Prepend one-hot nodes for the fixed prefix, as the 2D fixtures do.
    let mut first = tree.node_index(&depth).context("missing first node")?;
    for level in (0..depth).rev() {
        let link = DynIndex::new_dyn(1);
        let unit = IdxTensor::ones(std::slice::from_ref(&link))?;
        let endpoint = tree.tensor(first).context("missing endpoint")?;
        tree.replace_tensor(first, outer_product(endpoint, &unit)?)?;
        let onehot =
            IdxTensor::onehot(&[(sites[level].clone(), prefix[level]), (link.clone(), 0)])?
                .scale(AnyScalar::new_complex(1.0, 0.0))?;
        let node = tree.add_tensor(level, onehot)?;
        tree.connect(node, &link, first, &link)?;
        first = node;
    }
    let projector = Projector::from_pairs(
        prefix
            .iter()
            .enumerate()
            .map(|(level, &bit)| (sites[level].clone(), bit)),
    )?;
    Ok(KPatch {
        prefix,
        bonds,
        tree: SubDomainTreeTN::new(tree, projector)?,
    })
}

/// Adaptive dyadic patches: halve a patch while its bond exceeds `cap`.
fn build_patches(
    g: &[Complex64],
    sites: &[DynIndex],
    total2: f64,
    cap: usize,
    context: &CpuExecutionContext,
) -> Result<Vec<KPatch>> {
    let bits = sites.len();
    let size = (1usize << bits) as f64;
    let mut stack = vec![Vec::new()];
    let mut done = Vec::new();
    while let Some(prefix) = stack.pop() {
        let free = bits - prefix.len();
        let budget2 = total2 * (1usize << free) as f64 / size;
        let patch = build_patch(g, sites, prefix.clone(), budget2, context)?;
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

/// Dense values of a partition in natural order of `index(bits)`, where
/// `index` maps a site position to the bit weight it carries.
fn dense_values(
    partition: &PartitionedTreeTN<usize>,
    sites: &[DynIndex],
    weight: impl Fn(usize) -> usize,
) -> Result<Vec<Complex64>> {
    let dense = partition.to_dense::<Complex64>()?;
    let order = dense.external_indices();
    let flat = dense.to_vec::<Complex64>()?;
    let mut out = vec![Complex64::new(0.0, 0.0); flat.len()];
    let positions: Vec<usize> = order
        .iter()
        .map(|index| {
            sites
                .iter()
                .position(|site| site == index)
                .context("unknown dense index")
        })
        .collect::<Result<_>>()?;
    for (f, value) in flat.into_iter().enumerate() {
        let natural = positions
            .iter()
            .enumerate()
            .fold(0usize, |acc, (axis, &site)| {
                acc | (((f >> axis) & 1) * weight(site))
            });
        out[natural] = value;
    }
    Ok(out)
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

fn region_json(bits: usize, region: &MergeRefineLiveRegion) -> Value {
    let (depth, value) = region.prefix.first().copied().unwrap_or((0, 0));
    json!([
        depth,
        value,
        distance(bits, depth, value),
        region.items,
        region.terms,
        region.max_bond_dim,
        region.parameters
    ])
}

fn level_json(
    bits: usize,
    level: usize,
    transient: usize,
    regions: &[MergeRefineLiveRegion],
) -> Value {
    let mut depths = std::collections::BTreeMap::<usize, usize>::new();
    for region in regions {
        *depths
            .entry(region.prefix.first().map_or(0, |p| p.0))
            .or_default() += 1;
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

/// Live regions of a finished result, in the level-report shape.
fn result_regions(
    result: &MergeRefineResult<usize>,
    sites: &[DynIndex],
) -> Vec<MergeRefineLiveRegion> {
    result
        .regions()
        .map(|(output, terms)| {
            // The output carries r least significant first, so its prefix
            // (most significant first) starts at the last site.
            let fixed: Vec<usize> = (0..sites.len())
                .rev()
                .map_while(|l| output.get(&sites[l]))
                .collect();
            let max_bond = terms
                .iter()
                .map(SubDomainTreeTN::max_bond_dim)
                .max()
                .unwrap_or(0);
            MergeRefineLiveRegion {
                spectator: 0,
                prefix: vec![(fixed.len(), fixed.iter().fold(0, |acc, &b| (acc << 1) | b))],
                items: terms.len(),
                terms: terms.len(),
                max_bond_dim: max_bond,
                parameters: terms
                    .iter()
                    .map(|t| {
                        let data = t.data();
                        data.node_names()
                            .iter()
                            .filter_map(|n| data.node_index(n))
                            .filter_map(|i| data.tensor(i))
                            .map(|x| x.dims().iter().product::<usize>())
                            .sum::<usize>()
                    })
                    .sum(),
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
    sites: &[DynIndex],
    eps: f64,
    lanes_count: usize,
    output_depth: Option<usize>,
) -> Result<MergeRefineResult<usize>> {
    let mut options = PatchedFourierOptions {
        tolerance: ReconstructionTolerance {
            rtol: eps,
            atol: 0.0,
        },
        ..Default::default()
    };
    options.merge_refine.merge_policy = MergePolicy::Tolerance;
    options.merge_refine.application =
        OperatorApplication::isometric(ApplyOptions::fit(), LEAF_SHARE);
    options.merge_refine.max_parallel_leaf_applications = NonZeroUsize::new(lanes_count);
    options.merge_refine.output_depth = output_depth;
    Ok(patched_fourier_transform_on_lanes(
        lanes,
        state,
        &0,
        &[sites.to_vec()],
        FourierOptions::forward(),
        &options,
    )?)
}

fn run(
    model: &str,
    bits: usize,
    temperature: f64,
    eps: f64,
    cap: usize,
    lanes_count: usize,
) -> Result<()> {
    let mu = chemical_potential(model)?;
    let size = 1usize << bits;
    let g: Vec<Complex64> = (0..size)
        .map(|j| {
            let k = 2.0 * PI * j as f64 / size as f64;
            Complex64::new(-2.0 * k.cos() - mu, PI * temperature).inv()
        })
        .collect();
    let norm2: f64 = g.iter().map(Complex64::norm_sqr).sum();
    let sites: Vec<DynIndex> = (0..bits).map(|_| DynIndex::new_dyn(2)).collect();

    let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
    let begin = Instant::now();
    let total2 = (INPUT_FRACTION * eps).powi(2) * norm2;
    let patches = build_patches(&g, &sites, total2, cap, &context)?;
    let build_seconds = begin.elapsed().as_secs_f64();
    let state =
        PartitionedTreeTN::from_subdomains(patches.iter().map(|p| p.tree.clone()).collect())?;

    // Dense references: the transform of the true G and of the input.
    let mut exact = g.clone();
    dense_fft::fft(&mut exact);
    let scale = (size as f64).sqrt().recip();
    exact.iter_mut().for_each(|v| *v *= scale);
    let mut input = dense_values(&state, &sites, |site| 1usize << (bits - 1 - site))?;
    let input_error = rel_l2(&input, &g);
    dense_fft::fft(&mut input);
    input.iter_mut().for_each(|v| *v *= scale);

    let mut lanes = TenferroLanes::new((0..lanes_count).map(|_| CpuEngine::serial()).collect())?;
    let begin = Instant::now();
    let level0 = transform(&mut lanes, &state, &sites, eps, lanes_count, Some(0))?;
    let level0_seconds = begin.elapsed().as_secs_f64();
    let level0_regions = result_regions(&level0, &sites);
    let leaf_bonds: Vec<usize> = level0
        .regions()
        .flat_map(|(_, terms)| terms.iter().map(SubDomainTreeTN::max_bond_dim))
        .collect();
    drop(level0);

    let begin = Instant::now();
    let result = transform(&mut lanes, &state, &sites, eps, lanes_count, None)?;
    let seconds = begin.elapsed().as_secs_f64();
    let report = result.report().clone();
    let final_regions = result_regions(&result, &sites);
    let mut levels = vec![level_json(bits, 0, 0, &level0_regions)];
    for level in &report.levels {
        levels.push(level_json(
            bits,
            level.level,
            level.max_transient_bond_dim,
            &level.live_regions,
        ));
    }
    let output = dense_values(&result.into_partition()?, &sites, |site| 1usize << site)?;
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
            "model": model, "mu": mu, "bits": bits, "temperature": temperature, "eps": eps,
            "cap": cap, "lanes": lanes_count,
            "input": {
                "patches": patches.len(),
                "build_seconds": build_seconds,
                "max_bond": patches.iter().flat_map(|p| p.bonds.iter().copied()).max().unwrap_or(1),
                "rel_l2_vs_true": input_error,
                "rows": patches.iter().map(|p| json!([p.prefix.len(),
                    p.prefix.iter().fold(0usize, |acc, &b| (acc << 1) | b),
                    p.bonds.iter().copied().max().unwrap_or(1)])).collect::<Vec<_>>(),
            },
            "level0_seconds": level0_seconds,
            "leaf_image_max_bond": leaf_bonds.iter().copied().max().unwrap_or(0),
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
        _ => Err(anyhow!("usage: run MODEL R T EPS CAP LANES")),
    }
}
