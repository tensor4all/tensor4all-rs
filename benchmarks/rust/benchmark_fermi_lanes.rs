//! Full patched Fourier lane validation on a two-dimensional Fermi surface.
//! See `docs/experiments/issue-1680-fermi/protocol.md` for the fixed protocol.
//!
//! `prepare DIR R T [MERGE_CAP [MODEL]]` takes the strict sibling-merge bond
//! threshold (default 17); a very large one merges the patches into one
//! network, the unpatched input of the route comparison. `MODEL` picks the
//! dispersion (`s0`, the default, `s0-shift`, `s1`, `s2` or `t0`; see
//! [`Model`]) and is stored in the fixture metadata, which every later command
//! reads; fixtures without it are `s0`. `reference DIR SAMPLES` samples
//! output points once and stores, per point, the exact normalized DFT of the
//! true function and of the fixture itself (dense, so small enough R only).
//! `route DIR LANES ARM RTOL [SPLIT_DEPTH]` runs one route of the comparison
//! on the fixture and scores it against that reference:
//! - `unpatched-src`: `apply_linear_operator` with adaptive SRC (rank cap 1024)
//!   on a one-patch fixture;
//! - `src-each`: the same SRC on every patch, then a balanced truncated
//!   pairwise sum of the overlapping images;
//! - `adaptive`: `patched_fourier_transform_on_lanes`, `MergePolicy::Tolerance`;
//! - `uniform`: `patched_fourier_transform_uniform_on_lanes`.
//!
//! `rpatch MODEL R T EPS CAPS` asks whether the exact output of the Fourier
//! step, G(r) of the n = 0 plane, can be patched in r (tensor4all-meta#194,
//! stage 1). It builds G(r) by dense DFT and compresses it by TT-SVD, once
//! as one train and once per comma-separated bond cap in CAPS with adaptive
//! patches: a patch whose train exceeds the cap is split on its next site.
//! Sites are interleaved with the most significant bit first, so patches are
//! boxes in r. Every patch gets the share `EPS ||G|| sqrt(points / 4^R)` of
//! the Frobenius error budget, and a patch below its share is dropped.
//!
//! `butterfly MODEL R T EPS` checks the butterfly condition of stage 2. For
//! two Fermi-surface points it takes r boxes along their normal, at distance
//! 64, 128 and 256 and no nearer to r = 0 than their side. It transforms G
//! restricted to dyadic k boxes around the point (`plus`), its inversion image
//! through (π, π) (`minus`, the other stationary point of that direction) and
//! a point 90° away (`off`), by dense DFT. Each piece is compressed on each r
//! box by TT-SVD within the stage 1 budget, and its weight relative to the
//! whole G on the box is recorded.
//!
//! `block DIR RTOL BOXES` measures the cost model of stage 2: the operator
//! with its output masked to single r boxes (`rx,ry,depth`, separated by
//! `;`), applied to the fixture's train or to each of its patches; see
//! [`block`].
//!
//! `rroute DIR RTOL ALPHA MAX_DEPTH` is stage 2 route D, the transform with an
//! r-patched output; see [`rroute`].
//!
//! The two merge-refine arms apply the operator certified at Level 0 with
//! share 0.5 and a 512 MiB per-leaf limit, as `bench` does.
use std::{
    collections::HashSet,
    convert::Infallible,
    fs::{self, File},
    io::{BufWriter, Write},
    num::NonZeroUsize,
    path::Path,
    time::Instant,
};

use anyhow::{anyhow, ensure, Context, Result};
use num_complex::Complex64;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};
use tensor4all_core::{
    outer_product, AnyScalar, ColMajorArrayRef, DynIndex, FactorizeOptions, IdxTensor,
    LinearizationOrder, SvdTruncationPolicy,
};
use tensor4all_hdf5::{append_treetn, load_treetn, save_treetn};
use tensor4all_interpolativeqtt::{
    get_chebyshev_grid, interpolate_chebyshev_patches, interpolate_single_scale_nd, ChebyshevPatch,
    ChebyshevPatchOptions, InterpolativeQttOptions, LagrangePolynomials,
};
use tensor4all_partitionedtreetn::{
    adaptive_interpolation::{merge_sibling_patches, PatchErrorBound, SiblingPatchMergeOptions},
    reconstruction::{
        schedule_merge_refine_product_on_lanes, CoordinateGroup, MergePolicy, MergeRefineResult,
        OperatorApplication, ReconstructionTarget, ReconstructionTolerance, SubsetOperatorOptions,
    },
    PartitionedTreeTN, Projector, SubDomainTreeTN, TenferroLanes,
};
use tensor4all_quanticstransform::{
    fourier_operator_error_bound, patched_fourier_transform_on_lanes,
    quantics_fourier_operator_multiaxis, AxisBit, FourierOptions, PatchedFourierOptions,
};
use tensor4all_quanticstransform::{
    patched_fourier_transform_uniform_on_lanes, TruncationOptions, UniformMergeRefineOptions,
};
use tensor4all_tensorbackend::{explicit::Session, CpuBackend, CpuEngine, CpuExecutionContext};
use tensor4all_treetn::contraction::SrcOptions;
use tensor4all_treetn::{
    apply_linear_operator, ApplyOptions, IndexMapping, LinearOperator, PairwiseSumOrder,
    PerAddCutoff, SiteIndexNetwork, SplitOptions, TreeTN,
};
use tensor4all_treetn::{factorize_tensor_to_treetn_with_on_session, TreeTopology};

#[path = "dense_fft.rs"]
mod dense_fft;

const DEGREE: usize = 8;
const RTOL: f64 = 1e-4;
const MEMORY_LIMIT: usize = 512 << 20;
const LEAF_SHARE: f64 = 0.5;
/// Rank of the fixed-rank SRC pass that estimates an r box's norm in `rroute`.
const ESTIMATE_RANK: usize = 4;
/// Level-0 leaf applications the `bench` command accepts. `isometric` charges
/// no defect; `isometric-defect` charges the proved Fourier defect on every
/// leaf; `isometric-measured` measures `||A x||^2` per leaf and pass, with the
/// proved defect bounding only the amplification between the two axes (#1797).
const APPLICATIONS: [&str; 4] = [
    "certified",
    "isometric",
    "isometric-defect",
    "isometric-measured",
];
const PI: f64 = std::f64::consts::PI;

/// Generic offset of `Model::S0Shift`, 1/π and 1/e radians: not a dyadic
/// fraction of 2π at any R.
const SHIFT: [f64; 2] = [1.0 / PI, 0.367_879_441_171_442_3];

/// Single-band dispersions of the Fermi-surface comparison,
/// G(k) = 1 / (ε(k) − μ + iπT) on [0, 2π)². `S0` is the original fixture;
/// the others test whether its results depend on a Fermi surface aligned with
/// the dyadic grid.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Model {
    /// Square lattice, nearest neighbour, μ = 0: a straight, nested Fermi
    /// surface with its van Hove points on grid points.
    S0,
    /// `S0` at k + `SHIFT`: the same physics, not aligned with the grid.
    S0Shift,
    /// Square lattice, μ = −1: a curved Fermi surface.
    S1,
    /// Square lattice with next-nearest hopping, ε = 2(cos kx + cos ky)
    /// − 1.2 cos kx cos ky (t' = −0.3), μ = 0: curved and not nested.
    S2,
    /// Triangular lattice in reduced coordinates,
    /// ε = 2(cos k1 + cos k2 + cos(k1 + k2)), μ = 0.
    T0,
}

impl Model {
    const ALL: [Model; 5] = [Model::S0, Model::S0Shift, Model::S1, Model::S2, Model::T0];

    fn name(self) -> &'static str {
        match self {
            Model::S0 => "s0",
            Model::S0Shift => "s0-shift",
            Model::S1 => "s1",
            Model::S2 => "s2",
            Model::T0 => "t0",
        }
    }

    fn parse(name: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|model| model.name() == name)
            .ok_or_else(|| anyhow!("unknown model {name}"))
    }

    /// The model a fixture was built for; fixtures without one are `S0`.
    fn of(metadata: &Value) -> Result<Self> {
        metadata["model"]
            .as_str()
            .map_or(Ok(Model::S0), Self::parse)
    }

    /// ε(k) − μ.
    fn energy(self, k: &[f64]) -> f64 {
        let (x, y) = (k[0], k[1]);
        match self {
            Model::S0 => 2.0 * (x.cos() + y.cos()),
            Model::S0Shift => 2.0 * ((x + SHIFT[0]).cos() + (y + SHIFT[1]).cos()),
            Model::S1 => 2.0 * (x.cos() + y.cos()) + 1.0,
            Model::S2 => 2.0 * (x.cos() + y.cos()) - 1.2 * x.cos() * y.cos(),
            Model::T0 => 2.0 * (x.cos() + y.cos() + (x + y).cos()),
        }
    }
}

fn green(x: &[f64], model: Model, temperature: f64) -> Complex64 {
    Complex64::new(1.0, 0.0) / Complex64::new(model.energy(x), PI * temperature)
}

/// RMS of |G| on a 2048 × 2048 grid, the scale of every relative error. `S0`
/// keeps the separable sum the original fixtures were built with.
fn grid_rms(model: Model, temperature: f64) -> f64 {
    let n = 2048;
    if model != Model::S0 {
        let omega = PI * temperature;
        let step = 2.0 * PI / n as f64;
        let mut squares = 0.0;
        for i in 0..n {
            for j in 0..n {
                let energy = model.energy(&[step * i as f64, step * j as f64]);
                squares += 1.0 / (energy * energy + omega * omega);
            }
        }
        return (squares / (n * n) as f64).sqrt();
    }
    let values: Vec<_> = (0..n)
        .map(|i| 2.0 * (2.0 * PI * i as f64 / n as f64).cos())
        .collect();
    let omega = PI * temperature;
    let mut squares = 0.0;
    for &x in &values {
        for &y in &values {
            squares += 1.0 / ((x + y).powi(2) + omega * omega);
        }
    }
    (squares / (n * n) as f64).sqrt()
}

fn polynomial(
    patch: &ChebyshevPatch<Complex64>,
    basis: &LagrangePolynomials,
    x: &[f64],
) -> Complex64 {
    let n = basis.len();
    let weights: Vec<Vec<f64>> = (0..2)
        .map(|axis| {
            let t = (x[axis] - patch.lower[axis]) / (patch.upper[axis] - patch.lower[axis]);
            (0..n)
                .map(|a| basis.evaluate(a, t).unwrap_or(f64::NAN))
                .collect()
        })
        .collect();
    let mut value = Complex64::new(0.0, 0.0);
    for b in 0..n {
        for a in 0..n {
            value += patch.values[a + n * b] * weights[0][a] * weights[1][b];
        }
    }
    value
}

fn embed(
    patch: &ChebyshevPatch<Complex64>,
    basis: &LagrangePolynomials,
    bits: usize,
    sites: &[DynIndex],
    target: &SiteIndexNetwork<usize, DynIndex>,
    context: &CpuExecutionContext,
) -> Result<SubDomainTreeTN<usize>> {
    let depth = patch.prefix[0].len();
    ensure!(
        depth < bits,
        "Chebyshev patch depth {depth} must be below R={bits}"
    );
    let (mut tree, local_sites) = context.with_session(|exec| {
        interpolate_single_scale_nd(
            exec,
            |x: &[f64]| polynomial(patch, basis, x),
            &patch.lower,
            &patch.upper,
            bits - depth,
            DEGREE,
            &InterpolativeQttOptions::default().with_tolerance(1e-14),
        )
    })??;
    let mut first = tree.node_index(&0).context("missing first QTT node")?;
    for level in (0..depth).rev() {
        let link = DynIndex::new_dyn(1);
        let unit = IdxTensor::ones(std::slice::from_ref(&link))?;
        let endpoint = tree.tensor(first).context("missing QTT endpoint")?;
        tree.replace_tensor(first, outer_product(endpoint, &unit)?)?;
        let prefix = IdxTensor::onehot(&[
            (sites[2 * level].clone(), patch.prefix[0][level]),
            (sites[2 * level + 1].clone(), patch.prefix[1][level]),
            (link.clone(), 0),
        ])?
        .scale(AnyScalar::new_complex(1.0, 0.0))?;
        let node = tree.add_tensor(local_sites.len() + level, prefix)?;
        tree.connect(node, &link, first, &link)?;
        first = node;
    }
    for (level, site) in local_sites.iter().enumerate() {
        let start = 2 * (depth + level);
        tree = tree.replace_site_index_with_indices(
            site,
            &sites[start..start + 2],
            LinearizationOrder::ColumnMajor,
        )?;
    }
    let tree = tree.split_to(target, &SplitOptions::default())?;
    let projector =
        Projector::from_pairs(patch.prefix.iter().enumerate().flat_map(|(axis, prefix)| {
            prefix
                .iter()
                .enumerate()
                .map(move |(level, &bit)| (sites[2 * level + axis].clone(), bit))
        }))?;
    Ok(SubDomainTreeTN::new(tree, projector)?)
}

fn sample_error(
    partition: &PartitionedTreeTN<usize>,
    sites: &[DynIndex],
    bits: usize,
    model: Model,
    temperature: f64,
    rms: f64,
) -> Result<f64> {
    sample_error_with(partition, sites, bits, model, temperature, rms, 500, 1680)
}

/// Relative RMS error against the true function at `npoints` random grid
/// points drawn with `seed`; `bond_vs_r` draws the same points for seed 1497.
#[allow(clippy::too_many_arguments)]
fn sample_error_with(
    partition: &PartitionedTreeTN<usize>,
    sites: &[DynIndex],
    bits: usize,
    model: Model,
    temperature: f64,
    rms: f64,
    npoints: usize,
    seed: u64,
) -> Result<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n = 1usize << bits;
    let mut digits = Vec::with_capacity(npoints * sites.len());
    let mut exact = Vec::with_capacity(npoints);
    for _ in 0..npoints {
        let x = rng.random_range(0..n);
        let y = rng.random_range(0..n);
        for level in 0..bits {
            let shift = bits - level - 1;
            digits.push((x >> shift) & 1);
            digits.push((y >> shift) & 1);
        }
        exact.push(green(
            &[
                2.0 * PI * x as f64 / n as f64,
                2.0 * PI * y as f64 / n as f64,
            ],
            model,
            temperature,
        ));
    }
    let sampled = partition.evaluate_batched(
        sites,
        ColMajorArrayRef::new(&digits, &[sites.len(), npoints])?,
    )?;
    let squared: f64 = sampled
        .iter()
        .zip(exact)
        .map(|(value, expected)| (Complex64::new(value.real(), value.imag()) - expected).norm_sqr())
        .sum();
    Ok((squared / npoints as f64).sqrt() / rms)
}

fn prepare(
    dir: &Path,
    bits: usize,
    temperature: f64,
    merge_cap: usize,
    model: Model,
) -> Result<()> {
    ensure!(
        !dir.exists(),
        "fixture directory already exists: {}",
        dir.display()
    );
    fs::create_dir_all(dir)?;
    let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
    let basis = get_chebyshev_grid(DEGREE)?;
    let sites: Vec<_> = (0..2 * bits).map(|_| DynIndex::new_dyn(2)).collect();
    let mut target = SiteIndexNetwork::new();
    for (node, site) in sites.iter().enumerate() {
        target.add_node(node, HashSet::from([site.clone()]))?;
        if node > 0 {
            target.add_edge(&(node - 1), &node)?;
        }
    }
    let rms = grid_rms(model, temperature);
    let tau = RTOL * rms;
    eprintln!(
        "preparing {} R={bits}, T={temperature}, rms={rms:.9e}",
        model.name()
    );
    let cheb = interpolate_chebyshev_patches(
        &context,
        |points: ColMajorArrayRef<'_, f64>, _| {
            Ok::<_, Infallible>(
                points
                    .data()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|p| green(p, model, temperature))
                    .collect(),
            )
        },
        &[0.0, 0.0],
        &[2.0 * PI, 2.0 * PI],
        DEGREE,
        &ChebyshevPatchOptions {
            tolerance: 0.1 * tau,
            max_patches: 1_000_000,
            ..Default::default()
        },
    )?;
    let raw_count = cheb.patches().len();
    eprintln!("R={bits}: {raw_count} Chebyshev patches; embedding");
    let mut subdomains = Vec::with_capacity(raw_count);
    let mut bounds = Vec::with_capacity(raw_count);
    for (index, patch) in cheb.patches().iter().enumerate() {
        let subdomain = embed(patch, &basis, bits, &sites, &target, &context)?;
        bounds.push(PatchErrorBound::new(
            subdomain.projector().clone(),
            patch.error_estimate,
        ));
        subdomains.push(subdomain);
        if (index + 1) % 1000 == 0 {
            eprintln!("R={bits}: embedded {} / {raw_count}", index + 1);
        }
    }
    drop(cheb);
    let partition = PartitionedTreeTN::from_subdomains(subdomains)?;
    eprintln!("R={bits}: merging siblings");
    let merged = merge_sibling_patches(
        partition,
        bounds,
        &sites,
        tau,
        &0,
        &SiblingPatchMergeOptions::new(merge_cap).with_leaf_slack_share(LEAF_SHARE),
    )?;
    let partition = merged.partition;
    let sample_rel_rms = sample_error(&partition, &sites, bits, model, temperature, rms)?;
    ensure!(
        sample_rel_rms <= RTOL,
        "sampled input relative RMS error {sample_rel_rms:e} exceeds {RTOL:e}"
    );
    let norm = partition.norm()?;
    let mut patches: Vec<_> = partition.values().collect();
    patches.sort_by_key(|patch| {
        sites
            .iter()
            .map(|site| patch.projector().get(site))
            .collect::<Vec<_>>()
    });
    let depth_range = patches
        .iter()
        .flat_map(|patch| {
            (0..2).map(|axis| {
                sites
                    .iter()
                    .skip(axis)
                    .step_by(2)
                    .filter(|site| patch.projector().get(site).is_some())
                    .count()
            })
        })
        .fold((usize::MAX, 0), |(lo, hi), d| (lo.min(d), hi.max(d)));
    let bond_range = patches
        .iter()
        .map(|patch| patch.max_bond_dim())
        .fold((usize::MAX, 0), |(lo, hi), d| (lo.min(d), hi.max(d)));
    let tensor_file = dir.join("patches.h5");
    let tensor_path = tensor_file.to_str().context("non-UTF8 fixture path")?;
    let mut projectors = Vec::with_capacity(patches.len());
    eprintln!("R={bits}: saving {} merged patches", patches.len());
    for (i, patch) in patches.iter().enumerate() {
        let name = format!("patch_{i}");
        if i == 0 {
            save_treetn(tensor_path, &name, patch.data())?;
        } else {
            append_treetn(tensor_path, &name, patch.data())?;
        }
        projectors.push(
            sites
                .iter()
                .map(|site| patch.projector().get(site))
                .collect::<Vec<_>>(),
        );
    }
    let metadata = json!({
        "model": model.name(), "bits": bits, "temperature": temperature, "degree": DEGREE, "rtol": RTOL, "merge_cap": merge_cap,
        "rms_quadrature": rms, "tau": tau, "raw_chebyshev_patches": raw_count,
        "patches": patches.len(), "depth_range": [depth_range.0, depth_range.1],
        "bond_range": [bond_range.0, bond_range.1], "sample_count": 500,
        "sample_seed": 1680, "sample_relative_rms_error": sample_rel_rms,
        "norm": norm, "projectors": projectors,
    });
    fs::write(
        dir.join("metadata.json"),
        serde_json::to_vec_pretty(&metadata)?,
    )?;
    println!("{}", metadata);
    Ok(())
}

fn load_fixture(dir: &Path) -> Result<(PartitionedTreeTN<usize>, Vec<DynIndex>, Value)> {
    let metadata: Value = serde_json::from_slice(&fs::read(dir.join("metadata.json"))?)?;
    let bits = metadata["bits"].as_u64().context("missing bits")? as usize;
    let projectors = metadata["projectors"]
        .as_array()
        .context("missing projectors")?;
    let path = dir.join("patches.h5");
    let path = path.to_str().context("non-UTF8 fixture path")?;
    let mut sites = Vec::new();
    let mut patches = Vec::with_capacity(projectors.len());
    for (i, keys) in projectors.iter().enumerate() {
        let tree: TreeTN<IdxTensor, usize> = load_treetn(path, &format!("patch_{i}"))?;
        if i == 0 {
            for node in 0..2 * bits {
                let mut node_sites = tree
                    .node_site_indices(&node)
                    .context("missing physical site")?;
                ensure!(node_sites.len() == 1, "expected one site per node");
                sites.push(node_sites.remove(0));
            }
        }
        let keys = keys.as_array().context("invalid projector")?;
        ensure!(keys.len() == sites.len(), "projector length mismatch");
        let pairs = keys
            .iter()
            .enumerate()
            .filter_map(|(j, value)| value.as_u64().map(|v| (sites[j].clone(), v as usize)))
            .collect::<Vec<_>>();
        patches.push(SubDomainTreeTN::new(tree, Projector::from_pairs(pairs)?)?);
    }
    Ok((
        PartitionedTreeTN::from_subdomains(patches)?,
        sites,
        metadata,
    ))
}

/// Recompresses every patch of a fixture with one SVD sweep at `rtol`
/// (relative to the largest singular value on each bond of that patch, as
/// `bond_vs_r` compresses) and prints the bonds, parameter counts and the
/// sampled error before and after. It checks whether a merge-built fixture is
/// optimally compressed.
fn recompress(dir: &Path, rtol: f64, out: Option<&Path>) -> Result<()> {
    let (state, sites, metadata) = load_fixture(dir)?;
    let bits = metadata["bits"].as_u64().context("missing bits")? as usize;
    let temperature = metadata["temperature"]
        .as_f64()
        .context("missing temperature")?;
    let model = Model::of(&metadata)?;
    let rms = grid_rms(model, temperature);
    let before_error =
        sample_error_with(&state, &sites, bits, model, temperature, rms, 4000, 1497)?;
    // Site dimension 2 on every node of the chain.
    let params = |bonds: &[usize]| -> usize {
        (0..=bonds.len())
            .map(|node| {
                let left = if node == 0 { 1 } else { bonds[node - 1] };
                let right = bonds.get(node).copied().unwrap_or(1);
                left * 2 * right
            })
            .sum()
    };
    // Bond k joins nodes k and k + 1; odd k separates two bit levels.
    let level_max = |bonds: &[usize]| bonds.iter().skip(1).step_by(2).copied().max();
    let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
    let start = Instant::now();
    let mut patches = Vec::new();
    let mut rows = Vec::new();
    for (projector, patch) in state.iter() {
        let tree = patch.data().clone();
        let before = tree.link_dims();
        let tree = context.with_session(|exec| {
            tree.compress_chain_on_session(rtol, None, &mut Session::new(exec))
        })??;
        let after = tree.link_dims();
        rows.push(json!({
            "before_max": before.iter().max(), "after_max": after.iter().max(),
            "before_level_max": level_max(&before), "after_level_max": level_max(&after),
            "before_params": params(&before), "after_params": params(&after),
        }));
        patches.push(SubDomainTreeTN::new(tree, projector.clone())?);
    }
    let seconds = start.elapsed().as_secs_f64();
    if let Some(out) = out {
        save_recompressed(out, &patches, &sites, &metadata, rtol)?;
    }
    let partition = PartitionedTreeTN::from_subdomains(patches)?;
    let after_error = sample_error_with(
        &partition,
        &sites,
        bits,
        model,
        temperature,
        rms,
        4000,
        1497,
    )?;
    let total = |key: &str| rows.iter().filter_map(|row| row[key].as_u64()).sum::<u64>();
    let largest = |key: &str| rows.iter().filter_map(|row| row[key].as_u64()).max();
    println!(
        "{}",
        json!({
            "rtol": rtol, "seconds": seconds, "patches": rows.len(),
            "before": {"max": largest("before_max"), "level_cut_max": largest("before_level_max"),
                       "params": total("before_params"), "sample_rel_rms": before_error},
            "after": {"max": largest("after_max"), "level_cut_max": largest("after_level_max"),
                      "params": total("after_params"), "sample_rel_rms": after_error},
            "per_patch": rows,
        })
    );
    Ok(())
}

/// Writes recompressed patches as a fixture `load_fixture` reads, keeping the
/// source metadata and recording the recompression tolerance.
fn save_recompressed(
    out: &Path,
    patches: &[SubDomainTreeTN<usize>],
    sites: &[DynIndex],
    source: &Value,
    rtol: f64,
) -> Result<()> {
    ensure!(
        !out.exists(),
        "output directory already exists: {}",
        out.display()
    );
    fs::create_dir_all(out)?;
    let tensor_file = out.join("patches.h5");
    let tensor_path = tensor_file.to_str().context("non-UTF8 fixture path")?;
    let mut projectors = Vec::with_capacity(patches.len());
    for (i, patch) in patches.iter().enumerate() {
        let name = format!("patch_{i}");
        if i == 0 {
            save_treetn(tensor_path, &name, patch.data())?;
        } else {
            append_treetn(tensor_path, &name, patch.data())?;
        }
        projectors.push(
            sites
                .iter()
                .map(|site| patch.projector().get(site))
                .collect::<Vec<_>>(),
        );
    }
    let bonds = patches.iter().map(|patch| patch.max_bond_dim());
    let bond_range = bonds.fold((usize::MAX, 0), |(lo, hi), d| (lo.min(d), hi.max(d)));
    let mut metadata = source.clone();
    let object = metadata
        .as_object_mut()
        .context("metadata is not an object")?;
    object.insert("projectors".into(), json!(projectors));
    object.insert("bond_range".into(), json!([bond_range.0, bond_range.1]));
    object.insert("recompressed_rtol".into(), json!(rtol));
    let partition = PartitionedTreeTN::from_subdomains(patches.to_vec())?;
    let bits = source["bits"].as_u64().context("missing bits")? as usize;
    let temperature = source["temperature"]
        .as_f64()
        .context("missing temperature")?;
    let model = Model::of(source)?;
    let error = sample_error(
        &partition,
        sites,
        bits,
        model,
        temperature,
        grid_rms(model, temperature),
    )?;
    object.insert("norm".into(), json!(partition.norm()?));
    object.insert("sample_relative_rms_error".into(), json!(error));
    fs::write(
        out.join("metadata.json"),
        serde_json::to_vec_pretty(&metadata)?,
    )?;
    Ok(())
}

fn validate_fixture(dir: &Path) -> Result<()> {
    let (state, sites, metadata) = load_fixture(dir)?;
    let bits = metadata["bits"].as_u64().context("missing bits")? as usize;
    let temperature = metadata["temperature"]
        .as_f64()
        .context("missing temperature")?;
    let rms = metadata["rms_quadrature"].as_f64().context("missing RMS")?;
    let expected_error = metadata["sample_relative_rms_error"]
        .as_f64()
        .context("missing sampled error")?;
    let expected_norm = metadata["norm"].as_f64().context("missing norm")?;
    let norm = state.norm()?;
    let error = sample_error(
        &state,
        &sites,
        bits,
        Model::of(&metadata)?,
        temperature,
        rms,
    )?;
    ensure!(
        (norm - expected_norm).abs() <= 1e-12 * expected_norm.max(1.0),
        "fixture norm changed after round trip"
    );
    ensure!(
        (error - expected_error).abs() <= 1e-12,
        "fixture sampled error changed after round trip"
    );
    println!(
        "{}",
        json!({"bits":bits, "temperature":temperature, "patches":state.len(), "norm":norm, "sample_relative_rms_error":error})
    );
    Ok(())
}

fn write_usize(out: &mut impl Write, value: usize) -> Result<()> {
    out.write_all(&(value as u64).to_le_bytes())?;
    Ok(())
}

fn write_signature(
    path: &Path,
    result: &MergeRefineResult<usize>,
    sites: &[DynIndex],
) -> Result<()> {
    let mut out = BufWriter::new(File::create(path)?);
    for (source, region, term) in result.items() {
        for projector in [source, region] {
            for site in sites {
                out.write_all(&[projector.get(site).map_or(2, |v| v as u8)])?;
            }
        }
        let tree = term.data();
        let mut nodes = tree.node_names();
        nodes.sort();
        write_usize(&mut out, nodes.len())?;
        for node in nodes {
            write_usize(&mut out, node)?;
            let tensor = tree
                .tensor(tree.node_index(&node).context("missing node")?)
                .context("missing tensor")?;
            write_usize(&mut out, tensor.dims().len())?;
            for dim in tensor.dims() {
                write_usize(&mut out, dim)?;
            }
            if tensor.is_complex() {
                out.write_all(&[1])?;
                for value in tensor.to_vec::<Complex64>()? {
                    out.write_all(&value.re.to_bits().to_le_bytes())?;
                    out.write_all(&value.im.to_bits().to_le_bytes())?;
                }
            } else {
                out.write_all(&[0])?;
                for value in tensor.to_vec::<f64>()? {
                    out.write_all(&value.to_bits().to_le_bytes())?;
                }
            }
        }
    }
    out.flush()?;
    Ok(())
}

fn bench(
    dir: &Path,
    lanes_count: usize,
    mode: &str,
    application: &str,
    signature: &Path,
    split_depth: Option<usize>,
) -> Result<()> {
    ensure!([1, 2, 4, 8].contains(&lanes_count), "invalid lane count");
    ensure!(
        ["full", "frontend-leaf", "product-leaf"].contains(&mode),
        "invalid mode"
    );
    ensure!(APPLICATIONS.contains(&application), "invalid application");
    let (state, sites, metadata) = load_fixture(dir)?;
    let bits = metadata["bits"].as_u64().context("missing bits")? as usize;
    let axes: Vec<Vec<DynIndex>> = (0..2)
        .map(|axis| (0..bits).map(|b| sites[2 * b + axis].clone()).collect())
        .collect();
    let mut options = PatchedFourierOptions {
        tolerance: ReconstructionTolerance {
            rtol: RTOL,
            atol: 0.0,
        },
        ..Default::default()
    };
    options.merge_refine.merge_policy = MergePolicy::Tolerance;
    // Fit from a zip-up start; the leaf budget sets the SVD threshold.
    let proved_defect = || -> Result<f64> {
        Ok(fourier_operator_error_bound(
            &[bits, bits],
            &FourierOptions::forward(),
            &mut CpuEngine::serial(),
        )?
        .defect)
    };
    options.merge_refine.application = match application {
        "isometric" => OperatorApplication::isometric(ApplyOptions::fit(), LEAF_SHARE),
        "isometric-defect" => OperatorApplication::isometric_with_defect(
            ApplyOptions::fit(),
            LEAF_SHARE,
            proved_defect()?,
        ),
        "isometric-measured" => OperatorApplication::isometric_measured(
            ApplyOptions::fit(),
            LEAF_SHARE,
            proved_defect()?,
        ),
        _ => OperatorApplication::Certified {
            share: LEAF_SHARE,
            memory_limit: MEMORY_LIMIT,
        },
    };
    options.merge_refine.max_parallel_leaf_applications = NonZeroUsize::new(lanes_count);
    // Some(2) is the shallow four-corner output layout of tensor4all-meta#184.
    options.merge_refine.output_split_depth = split_depth;
    if mode != "full" {
        options.merge_refine.output_depth = Some(0);
    }
    let mut lanes = TenferroLanes::new((0..lanes_count).map(|_| CpuEngine::serial()).collect())?;
    let start = Instant::now();
    let result = if mode == "product-leaf" {
        let mut engine = CpuEngine::serial();
        let preimage = ReconstructionTarget::from_partition(&state, &mut engine)?;
        let axis_layout: Vec<_> = (0..bits).map(|bit| AxisBit { axis: 0, bit }).collect();
        let operators = [
            quantics_fourier_operator_multiaxis(&axis_layout, FourierOptions::forward())?,
            quantics_fourier_operator_multiaxis(&axis_layout, FourierOptions::forward())?,
        ];
        let factors = [
            (&operators[0], axes[0].as_slice()),
            (&operators[1], axes[1].as_slice()),
        ];
        let mut schedule = options.merge_refine.clone();
        schedule.coordinate_groups = Some(axes.iter().cloned().map(CoordinateGroup::new).collect());
        schedule_merge_refine_product_on_lanes(
            &mut lanes,
            &preimage,
            &0,
            &factors,
            &sites,
            &SubsetOperatorOptions { unitary: true },
            options.tolerance,
            &schedule,
        )?
    } else {
        patched_fourier_transform_on_lanes(
            &mut lanes,
            &state,
            &0,
            &axes,
            FourierOptions::forward(),
            &options,
        )?
    };
    let seconds = start.elapsed().as_secs_f64();
    ensure!(
        result.report().applied_operator_count == state.len(),
        "leaf count changed"
    );
    ensure!(
        result.report().error_bound <= result.report().absolute_tolerance,
        "reported error exceeds allowance"
    );
    write_signature(signature, &result, &sites)?;
    println!(
        "{}",
        json!({
            "bits": bits, "temperature": metadata["temperature"], "patches": state.len(),
            "lanes": lanes_count, "mode": mode, "application": application, "split_depth": split_depth,
            "qft_seconds": seconds,
            "report_debug": format!("{:?}", result.report()),
            "reference_scale_bits": result.report().reference_scale.to_bits(),
            "absolute_tolerance_bits": result.report().absolute_tolerance.to_bits(),
            "error_bound_bits": result.report().error_bound.to_bits(),
            "application_error_bound_bits": result.report().application_error_bound.map(f64::to_bits),
        })
    );
    Ok(())
}

/// Site values of output point `(rx, ry)` in node order: the transformed bits
/// are bit-reversed, so node `2 b + a` carries bit `b` (least significant
/// first) of `r_a`.
fn output_point(bits: usize, rx: usize, ry: usize) -> Vec<usize> {
    let mut point = vec![0; 2 * bits];
    for bit in 0..bits {
        point[2 * bit] = (rx >> bit) & 1;
        point[2 * bit + 1] = (ry >> bit) & 1;
    }
    point
}

/// Site values of input point `(x, y)` in node order, most significant first.
fn input_point(bits: usize, x: usize, y: usize) -> Vec<usize> {
    let mut point = Vec::with_capacity(2 * bits);
    for level in 0..bits {
        let shift = bits - level - 1;
        point.push((x >> shift) & 1);
        point.push((y >> shift) & 1);
    }
    point
}

fn evaluate_points(
    partition: &PartitionedTreeTN<usize>,
    sites: &[DynIndex],
    digits: &[usize],
) -> Result<Vec<Complex64>> {
    let count = digits.len() / sites.len();
    Ok(partition
        .evaluate_batched(sites, ColMajorArrayRef::new(digits, &[sites.len(), count])?)?
        .into_iter()
        .map(|value| Complex64::new(value.real(), value.imag()))
        .collect())
}

/// Exact normalized DFTs of the true function and of the fixture, sampled at
/// `samples` seeded output points, written to `DIR/reference.json`.
fn reference(dir: &Path, samples: usize) -> Result<()> {
    let (state, sites, metadata) = load_fixture(dir)?;
    let bits = metadata["bits"].as_u64().context("missing bits")? as usize;
    let temperature = metadata["temperature"]
        .as_f64()
        .context("missing temperature")?;
    ensure!(bits <= 13, "the dense reference needs R <= 13");
    let model = Model::of(&metadata)?;
    let size = 1usize << bits;
    let start = Instant::now();
    let mut exact: Vec<Complex64> = (0..size * size)
        .map(|i| {
            green(
                &[
                    2.0 * PI * (i / size) as f64 / size as f64,
                    2.0 * PI * (i % size) as f64 / size as f64,
                ],
                model,
                temperature,
            )
        })
        .collect();
    dense_fft::fft2_normalized(&mut exact, size);
    // Materialize the fixture once (column-major over its external indices),
    // then reorder to the row-major [x][y] grid.
    let dense = state.to_dense::<Complex64>()?;
    let order = tensor4all_core::TensorIndex::external_indices(&dense);
    let flat = dense.to_vec::<Complex64>()?;
    drop(dense);
    let stride: Vec<usize> = sites
        .iter()
        .map(|site| {
            order
                .iter()
                .position(|index| index == site)
                .map(|p| 1usize << p)
                .context("site missing from the dense fixture")
        })
        .collect::<Result<_>>()?;
    let mut input = Vec::with_capacity(size * size);
    for x in 0..size {
        for y in 0..size {
            let flat_index: usize = input_point(bits, x, y)
                .iter()
                .zip(&stride)
                .map(|(digit, s)| digit * s)
                .sum();
            input.push(flat[flat_index]);
        }
    }
    drop(flat);
    dense_fft::fft2_normalized(&mut input, size);
    let norm2 = |values: &[Complex64]| values.iter().map(Complex64::norm_sqr).sum::<f64>();
    let input_error = (exact
        .iter()
        .zip(&input)
        .map(|(a, b)| (a - b).norm_sqr())
        .sum::<f64>()
        / norm2(&exact))
    .sqrt();
    let mut rng = ChaCha8Rng::seed_from_u64(1497);
    let mut points = Vec::with_capacity(samples);
    for _ in 0..samples {
        let (rx, ry) = (rng.random_range(0..size), rng.random_range(0..size));
        let i = rx * size + ry;
        points.push(json!([
            rx,
            ry,
            exact[i].re,
            exact[i].im,
            input[i].re,
            input[i].im
        ]));
    }
    let value = json!({
        "bits": bits, "temperature": temperature, "samples": samples, "seed": 1497,
        "input_relative_l2_full_grid": input_error,
        "exact_norm": norm2(&exact).sqrt(), "input_norm": norm2(&input).sqrt(),
        "seconds": start.elapsed().as_secs_f64(),
        "points": points,
    });
    fs::write(dir.join("reference.json"), serde_json::to_vec(&value)?)?;
    println!(
        "{}",
        json!({"bits": bits, "samples": samples, "input_relative_l2_full_grid": input_error, "seconds": value["seconds"]})
    );
    Ok(())
}

/// Sampled relative L2 and max errors of `values` against `exact`.
fn errors(values: &[Complex64], exact: &[Complex64]) -> Value {
    let mut diff2 = 0.0;
    let mut norm2 = 0.0;
    let mut max_diff: f64 = 0.0;
    let mut max_exact: f64 = 0.0;
    for (a, e) in values.iter().zip(exact) {
        diff2 += (a - e).norm_sqr();
        norm2 += e.norm_sqr();
        max_diff = max_diff.max((a - e).norm());
        max_exact = max_exact.max(e.norm());
    }
    json!({"rel_l2": (diff2 / norm2).sqrt(), "rel_max": max_diff / max_exact})
}

fn partition_stats(partition: &PartitionedTreeTN<usize>) -> Value {
    let params: usize = partition
        .values()
        .map(|patch| {
            let data = patch.data();
            data.node_names()
                .iter()
                .filter_map(|node| data.node_index(node))
                .filter_map(|index| data.tensor(index))
                .map(|tensor| tensor.dims().iter().product::<usize>())
                .sum::<usize>()
        })
        .sum();
    json!({
        "patches": partition.len(),
        "params": params,
        "max_bond": partition.values().map(SubDomainTreeTN::max_bond_dim).max().unwrap_or(0),
    })
}

/// The normalized forward 2D Fourier operator on the fixture's interleaved
/// chain, reading `sites` and writing fresh output indices.
fn fourier_operator(
    sites: &[DynIndex],
    bits: usize,
) -> Result<(LinearOperator<IdxTensor, usize>, Vec<DynIndex>)> {
    let layout: Vec<AxisBit> = (0..bits)
        .flat_map(|bit| (0..2).map(move |axis| AxisBit { axis, bit }))
        .collect();
    let op = quantics_fourier_operator_multiaxis(&layout, FourierOptions::forward())?;
    let outputs: Vec<DynIndex> = sites.iter().map(|_| DynIndex::new_dyn(2)).collect();
    let mut inputs = std::collections::HashMap::new();
    let mut outs = std::collections::HashMap::new();
    for node in 0..sites.len() {
        let input = op
            .get_input_mapping(&node)
            .context("operator input mapping")?;
        let output = op
            .get_output_mapping(&node)
            .context("operator output mapping")?;
        inputs.insert(
            node,
            IndexMapping {
                true_index: sites[node].clone(),
                internal_index: input.internal_index.clone(),
            },
        );
        outs.insert(
            node,
            IndexMapping {
                true_index: outputs[node].clone(),
                internal_index: output.internal_index.clone(),
            },
        );
    }
    Ok((
        LinearOperator::new(op.mpo().clone(), inputs, outs)?,
        outputs,
    ))
}

fn src_options(rtol: f64) -> ApplyOptions<usize> {
    const SRC_CAP: usize = 1024;
    ApplyOptions::src()
        .with_src_options(SrcOptions::adaptive(rtol, SRC_CAP).with_final_svd(false))
        .with_max_bond_dim(SRC_CAP)
        .with_svd_policy(tensor4all_core::SvdTruncationPolicy::new(rtol))
}

/// Fixed-rank SRC options of `rroute`'s norm-estimate pass.
fn estimate_src_options() -> ApplyOptions<usize> {
    ApplyOptions::src()
        .with_src_options(SrcOptions::fixed())
        .with_max_bond_dim(ESTIMATE_RANK)
}

fn one_patch(tree: TreeTN<IdxTensor, usize>) -> Result<PartitionedTreeTN<usize>> {
    Ok(PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::from_treetn(tree)?,
    )?)
}

fn certified() -> OperatorApplication<usize> {
    OperatorApplication::Certified {
        share: LEAF_SHARE,
        memory_limit: MEMORY_LIMIT,
    }
}

fn route(
    dir: &Path,
    lanes_count: usize,
    arm: &str,
    rtol: f64,
    split_depth: Option<usize>,
) -> Result<()> {
    let (state, sites, metadata) = load_fixture(dir)?;
    let bits = metadata["bits"].as_u64().context("missing bits")? as usize;
    let axes: Vec<Vec<DynIndex>> = (0..2)
        .map(|axis| (0..bits).map(|b| sites[2 * b + axis].clone()).collect())
        .collect();
    let mut lanes = TenferroLanes::new((0..lanes_count).map(|_| CpuEngine::serial()).collect())?;
    let tolerance = ReconstructionTolerance { rtol, atol: 0.0 };
    let start = Instant::now();
    let (out, out_sites, mut extra) = match arm {
        "unpatched-src" => {
            ensure!(
                state.len() == 1,
                "unpatched-src needs a one-patch fixture, not {}",
                state.len()
            );
            let tree = state
                .values()
                .next()
                .context("empty fixture")?
                .data()
                .clone();
            let (op, outputs) = fourier_operator(&sites, bits)?;
            let image = apply_linear_operator(&op, &tree, src_options(rtol))?;
            (one_patch(image)?, outputs, json!({}))
        }
        "src-each" => {
            let (op, outputs) = fourier_operator(&sites, bits)?;
            let mut images = Vec::with_capacity(state.len());
            for patch in state.values() {
                images.push(apply_linear_operator(&op, patch.data(), src_options(rtol))?);
            }
            let each_seconds = start.elapsed().as_secs_f64();
            let max_image_bond = images
                .iter()
                .map(|image| image.link_dims().into_iter().max().unwrap_or(1))
                .max();
            // Balanced adds, each truncated to (rtol / levels)^2, levels = ceil(log2 N).
            let levels = (images.len() as f64).log2().ceil().max(1.0);
            let cutoff = (rtol / levels).powi(2);
            let refs: Vec<&TreeTN<IdxTensor, usize>> = images.iter().collect();
            let begin = Instant::now();
            let sum = TreeTN::pairwise_sum(
                &refs,
                PairwiseSumOrder::Balanced,
                Some(PerAddCutoff {
                    center: &0,
                    cutoff,
                    max_bond_dim: None,
                }),
            )?;
            let sum_seconds = begin.elapsed().as_secs_f64();
            (
                one_patch(sum)?,
                outputs,
                json!({"each_seconds": each_seconds, "sum_seconds": sum_seconds,
                       "sum_cutoff": cutoff, "max_image_bond": max_image_bond}),
            )
        }
        "adaptive" => {
            let mut options = PatchedFourierOptions {
                tolerance,
                ..Default::default()
            };
            options.merge_refine.merge_policy = MergePolicy::Tolerance;
            options.merge_refine.application = certified();
            options.merge_refine.max_parallel_leaf_applications = NonZeroUsize::new(lanes_count);
            options.merge_refine.output_split_depth = split_depth;
            let result = patched_fourier_transform_on_lanes(
                &mut lanes,
                &state,
                &0,
                &axes,
                FourierOptions::forward(),
                &options,
            )?;
            let report = json!({"error_bound": result.report().error_bound,
                "absolute_tolerance": result.report().absolute_tolerance,
                "application_error_bound": result.report().application_error_bound});
            (
                result.into_partition()?,
                sites.clone(),
                json!({"merge_refine": report}),
            )
        }
        "uniform" => {
            let mut uniform = UniformMergeRefineOptions::default();
            uniform.merge_refine.application = certified();
            uniform.merge_refine.max_parallel_leaf_applications = NonZeroUsize::new(lanes_count);
            uniform.merge_refine.output_split_depth = split_depth;
            uniform.tolerance = Some(tolerance);
            uniform.truncation = TruncationOptions::default()
                .with_svd_policy(tensor4all_core::SvdTruncationPolicy::new(rtol));
            let result = patched_fourier_transform_uniform_on_lanes(
                &mut lanes,
                &state,
                &0,
                &axes,
                FourierOptions::forward(),
                &uniform,
                None,
            )?;
            let report = json!({"error_bound": result.report().error_bound,
                "absolute_tolerance": result.report().absolute_tolerance,
                "application_error_bound": result.report().application_error_bound});
            (
                result.into_partition()?,
                sites.clone(),
                json!({"merge_refine": report}),
            )
        }
        other => return Err(anyhow!("unknown route arm {other}")),
    };
    let seconds = start.elapsed().as_secs_f64();
    let reference: Value = serde_json::from_slice(&fs::read(dir.join("reference.json"))?)?;
    ensure!(
        reference["bits"].as_u64() == Some(bits as u64),
        "reference.json was made for another R"
    );
    let points = reference["points"].as_array().context("missing points")?;
    let mut digits = Vec::with_capacity(points.len() * out_sites.len());
    let mut exact = Vec::with_capacity(points.len());
    let mut input = Vec::with_capacity(points.len());
    for point in points {
        let p: Vec<f64> = point
            .as_array()
            .context("invalid point")?
            .iter()
            .map(|v| v.as_f64().unwrap_or(f64::NAN))
            .collect();
        digits.extend(output_point(bits, p[0] as usize, p[1] as usize));
        exact.push(Complex64::new(p[2], p[3]));
        input.push(Complex64::new(p[4], p[5]));
    }
    let values = evaluate_points(&out, &out_sites, &digits)?;
    if let Some(object) = extra.as_object_mut() {
        object.insert("bits".into(), json!(bits));
        object.insert("temperature".into(), metadata["temperature"].clone());
        object.insert("model".into(), json!(Model::of(&metadata)?.name()));
        object.insert("input".into(), json!({"patches": state.len(), "max_bond": state.values().map(SubDomainTreeTN::max_bond_dim).max()}));
        object.insert("arm".into(), json!(arm));
        object.insert("lanes".into(), json!(lanes_count));
        object.insert("rtol".into(), json!(rtol));
        object.insert("split_depth".into(), json!(split_depth));
        object.insert("transform_seconds".into(), json!(seconds));
        object.insert("output".into(), partition_stats(&out));
        object.insert("error_vs_true".into(), errors(&values, &exact));
        object.insert("error_vs_input_dft".into(), errors(&values, &input));
        object.insert("samples".into(), json!(points.len()));
    }
    println!("{extra}");
    Ok(())
}

/// One r patch of `rpatch`: the leading `prefix` sites are fixed.
struct RPatch {
    prefix: Vec<usize>,
    bonds: Vec<usize>,
    params: usize,
    error2: f64,
}

/// Values of G(r) with the leading `prefix` sites fixed, column-major over
/// the free sites. Node `2l + a` carries bit `l`, most significant first, of
/// `r_a`; `data` is row-major `[r0][r1]`.
fn rpatch_values(data: &[Complex64], bits: usize, prefix: &[usize]) -> Vec<Complex64> {
    let size = 1usize << bits;
    let mut base = [0usize; 2];
    for (node, &bit) in prefix.iter().enumerate() {
        base[node % 2] |= bit << (bits - 1 - node / 2);
    }
    let shifts: Vec<(usize, usize)> = (prefix.len()..2 * bits)
        .map(|node| (node % 2, bits - 1 - node / 2))
        .collect();
    (0..1usize << shifts.len())
        .map(|j| {
            let mut r = base;
            for (t, &(axis, shift)) in shifts.iter().enumerate() {
                r[axis] |= ((j >> t) & 1) << shift;
            }
            data[r[0] * size + r[1]]
        })
        .collect()
}

/// TT-SVD of one r patch, discarding at most `budget2` squared Frobenius
/// norm: each of the `free - 1` bonds may discard `budget2 / (free - 1)`. A
/// patch whose norm is within the budget is dropped.
fn compress_rpatch(
    data: &[Complex64],
    bits: usize,
    prefix: Vec<usize>,
    budget2: f64,
    context: &CpuExecutionContext,
) -> Result<RPatch> {
    let values = rpatch_values(data, bits, &prefix);
    let norm2: f64 = values.iter().map(Complex64::norm_sqr).sum();
    let free = 2 * bits - prefix.len();
    if norm2 <= budget2 {
        return Ok(RPatch {
            prefix,
            bonds: Vec::new(),
            params: 0,
            error2: norm2,
        });
    }
    if free <= 1 {
        return Ok(RPatch {
            prefix,
            bonds: Vec::new(),
            params: 1 << free,
            error2: 0.0,
        });
    }
    let sites: Vec<DynIndex> = (0..free).map(|_| DynIndex::new_dyn(2)).collect();
    let tensor = IdxTensor::from_dense(sites.clone(), values)?;
    let topology = TreeTopology::new(
        sites
            .iter()
            .cloned()
            .enumerate()
            .map(|(node, site)| (node, vec![site]))
            .collect(),
        (1..free).map(|node| (node - 1, node)).collect(),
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
            &(free - 1),
            &mut Session::new(exec),
        )
    })??;
    let kept2 =
        context.with_session(|exec| tree.norm_squared_on_session(&mut Session::new(exec)))??;
    let bonds = tree.link_dims();
    let params = (0..free)
        .map(|node| {
            let left = if node == 0 { 1 } else { bonds[node - 1] };
            let right = bonds.get(node).copied().unwrap_or(1);
            left * 2 * right
        })
        .sum();
    Ok(RPatch {
        prefix,
        bonds,
        params,
        error2: (norm2 - kept2).max(0.0),
    })
}

/// Distance from r = 0 (periodic, in grid steps) of the nearest point of the
/// box a prefix fixes, per axis.
fn rpatch_distance(bits: usize, prefix: &[usize]) -> [usize; 2] {
    let size = 1usize << bits;
    let mut low = [0usize; 2];
    let mut fixed = [0usize; 2];
    for (node, &bit) in prefix.iter().enumerate() {
        low[node % 2] |= bit << (bits - 1 - node / 2);
        fixed[node % 2] += 1;
    }
    let mut distance = [0usize; 2];
    for axis in 0..2 {
        let high = low[axis] + (1usize << (bits - fixed[axis])) - 1;
        // The box [low, high] holds 0 only if low = 0; its nearest point to
        // the origin from above is `size - high` when it lies in the upper half.
        distance[axis] = if low[axis] == 0 {
            0
        } else {
            low[axis].min(size - high)
        };
    }
    distance
}

fn rpatch(model: Model, bits: usize, temperature: f64, eps: f64, caps: &[usize]) -> Result<()> {
    let size = 1usize << bits;
    let start = Instant::now();
    let mut data: Vec<Complex64> = (0..size * size)
        .map(|i| {
            green(
                &[
                    2.0 * PI * (i / size) as f64 / size as f64,
                    2.0 * PI * (i % size) as f64 / size as f64,
                ],
                model,
                temperature,
            )
        })
        .collect();
    dense_fft::fft2_normalized(&mut data, size);
    let norm2: f64 = data.iter().map(Complex64::norm_sqr).sum();
    let total2 = eps * eps * norm2;
    let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(4)?);
    let full = compress_rpatch(&data, bits, Vec::new(), total2, &context)?;
    let header = json!({
        "model": model.name(), "bits": bits, "temperature": temperature, "eps": eps,
        "norm": norm2.sqrt(), "dft_seconds": start.elapsed().as_secs_f64(),
    });
    println!(
        "{}",
        json!({
            "run": header, "kind": "unpatched", "max_bond": full.bonds.iter().max(),
            "bonds": full.bonds, "params": full.params,
            "relative_error": (full.error2 / norm2).sqrt(),
        })
    );
    for &cap in caps {
        let start = Instant::now();
        let mut stack = vec![(Vec::new(), total2)];
        let mut kept = Vec::new();
        let mut dropped = 0usize;
        let mut dropped2 = 0.0;
        while let Some((prefix, budget2)) = stack.pop() {
            let patch = compress_rpatch(&data, bits, prefix, budget2, &context)?;
            if patch.params == 0 {
                dropped += 1;
                dropped2 += patch.error2;
            } else if patch.bonds.iter().any(|&bond| bond > cap) {
                for bit in [1, 0] {
                    let mut child = patch.prefix.clone();
                    child.push(bit);
                    stack.push((child, budget2 / 2.0));
                }
            } else {
                kept.push(patch);
            }
        }
        let error2 = dropped2 + kept.iter().map(|patch| patch.error2).sum::<f64>();
        let mut depths = std::collections::BTreeMap::<usize, usize>::new();
        for patch in &kept {
            *depths.entry(patch.prefix.len()).or_default() += 1;
        }
        let rows: Vec<_> = kept
            .iter()
            .map(|patch| {
                json!([
                    patch.prefix.len(),
                    patch.bonds.iter().max().copied().unwrap_or(1),
                    patch.params,
                    rpatch_distance(bits, &patch.prefix),
                ])
            })
            .collect();
        println!(
            "{}",
            json!({
                "run": header, "kind": "patched", "cap": cap, "patches": kept.len(),
                "dropped": dropped,
                "params": kept.iter().map(|patch| patch.params).sum::<usize>(),
                "sum_bond3": kept.iter().map(|patch| patch.bonds.iter().max().copied().unwrap_or(1).pow(3)).sum::<usize>(),
                "n_cap3": kept.len() * cap.pow(3),
                "relative_error": (error2 / norm2).sqrt(),
                "depths": depths, "seconds": start.elapsed().as_secs_f64(),
                "rows": "[depth, max_bond, params, [distance_r0, distance_r1]]",
                "patch_rows": rows,
            })
        );
    }
    Ok(())
}

/// Prefix of the first `depth` interleaved sites (most significant bit first)
/// of the box holding grid point `point`.
fn box_prefix(bits: usize, point: [usize; 2], depth: usize) -> Vec<usize> {
    (0..depth)
        .map(|node| (point[node % 2] >> (bits - 1 - node / 2)) & 1)
        .collect()
}

/// Side lengths, in grid steps, of the box a depth-`depth` prefix fixes.
fn box_sides(bits: usize, depth: usize) -> [usize; 2] {
    [1 << (bits - depth.div_ceil(2)), 1 << (bits - depth / 2)]
}

/// A Fermi-surface point on the ray from (π, π) at angle `angle`, by
/// bisection, with the unit normal (gradient direction) there.
fn fermi_point(model: Model, angle: f64) -> Result<([f64; 2], [f64; 2])> {
    let at = |t: f64| [PI + t * angle.cos(), PI + t * angle.sin()];
    let (mut low, mut high) = (0.0, PI);
    let sign = model.energy(&at(low)).signum();
    ensure!(
        model.energy(&at(high)).signum() != sign,
        "no Fermi crossing on the ray at angle {angle}"
    );
    for _ in 0..100 {
        let mid = 0.5 * (low + high);
        if model.energy(&at(mid)).signum() == sign {
            low = mid;
        } else {
            high = mid;
        }
    }
    let k = at(0.5 * (low + high));
    let h = 1e-6;
    let grad = [
        (model.energy(&[k[0] + h, k[1]]) - model.energy(&[k[0] - h, k[1]])) / (2.0 * h),
        (model.energy(&[k[0], k[1] + h]) - model.energy(&[k[0], k[1] - h])) / (2.0 * h),
    ];
    let length = grad[0].hypot(grad[1]);
    Ok((k, [grad[0] / length, grad[1] / length]))
}

fn butterfly(model: Model, bits: usize, temperature: f64, eps: f64) -> Result<()> {
    let size = 1usize << bits;
    let green_k: Vec<Complex64> = (0..size * size)
        .map(|i| {
            green(
                &[
                    2.0 * PI * (i / size) as f64 / size as f64,
                    2.0 * PI * (i % size) as f64 / size as f64,
                ],
                model,
                temperature,
            )
        })
        .collect();
    let mut full = green_k.clone();
    dense_fft::fft2_normalized(&mut full, size);
    let total2: f64 = full.iter().map(Complex64::norm_sqr).sum();
    // The stage 1 budget: an r box of `points` gets eps^2 ||G||^2 points / 4^R.
    let density = eps * eps * total2 / (size * size) as f64;
    let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(4)?);
    let to_grid = |x: f64| {
        ((x / (2.0 * PI) * size as f64).round() as isize).rem_euclid(size as isize) as usize
    };
    let wrap = |x: f64| (x.round() as isize).rem_euclid(size as isize) as usize;
    for angle_degrees in [200.0_f64, 245.0] {
        let (k_plus, normal) = fermi_point(model, angle_degrees.to_radians())?;
        // The other stationary point of direction `normal`: the inversion image
        // through (π, π), where the normal is reversed.
        let k_minus = [2.0 * PI - k_plus[0], 2.0 * PI - k_plus[1]];
        let (k_off, _) = fermi_point(model, (angle_degrees + 90.0).to_radians())?;
        // r boxes along the normal that stay away from r = 0 by at least their side.
        let mut boxes = Vec::new();
        for distance in [64.0, 128.0, 256.0] {
            let point = [wrap(distance * normal[0]), wrap(distance * normal[1])];
            for r_depth in [10usize, 12, 14, 16] {
                let prefix = box_prefix(bits, point, r_depth);
                let sides = box_sides(bits, r_depth);
                let gap = rpatch_distance(bits, &prefix);
                if (gap[0] as f64).hypot(gap[1] as f64) < sides[0] as f64 {
                    continue;
                }
                let values = rpatch_values(&full, bits, &prefix);
                let norm2: f64 = values.iter().map(Complex64::norm_sqr).sum();
                let budget2 = density * values.len() as f64;
                let patch = compress_rpatch(&full, bits, prefix.clone(), budget2, &context)?;
                println!(
                    "{}",
                    json!({
                        "model": model.name(), "bits": bits, "temperature": temperature, "eps": eps,
                        "angle": angle_degrees, "k_point": k_plus, "normal": normal,
                        "piece": "full", "k_depth": 0, "distance": distance, "r_depth": r_depth,
                        "r_sides": sides, "max_bond": patch.bonds.iter().max().copied().unwrap_or(0),
                        "params": patch.params, "box_weight": norm2 / total2, "weight": 1.0,
                    })
                );
                boxes.push((distance, r_depth, prefix, sides, norm2, budget2));
            }
        }
        for k_depth in [2usize, 4, 6, 8, 10, 12] {
            let sides = box_sides(bits, k_depth);
            for (label, k_point) in [("plus", k_plus), ("minus", k_minus), ("off", k_off)] {
                let k_grid = [to_grid(k_point[0]), to_grid(k_point[1])];
                let low = [k_grid[0] & !(sides[0] - 1), k_grid[1] & !(sides[1] - 1)];
                let mut piece = vec![Complex64::new(0.0, 0.0); size * size];
                for x in low[0]..low[0] + sides[0] {
                    for y in low[1]..low[1] + sides[1] {
                        piece[x * size + y] = green_k[x * size + y];
                    }
                }
                dense_fft::fft2_normalized(&mut piece, size);
                for (distance, r_depth, prefix, r_sides, full2, budget2) in &boxes {
                    let values = rpatch_values(&piece, bits, prefix);
                    let norm2: f64 = values.iter().map(Complex64::norm_sqr).sum();
                    let patch = compress_rpatch(&piece, bits, prefix.clone(), *budget2, &context)?;
                    println!(
                        "{}",
                        json!({
                            "model": model.name(), "bits": bits, "temperature": temperature, "eps": eps,
                            "angle": angle_degrees, "k_point": k_point, "normal": normal,
                            "piece": label, "k_depth": k_depth, "k_sides": sides,
                            "distance": distance, "r_depth": r_depth, "r_sides": r_sides,
                            "kr_over_n": [sides[0] * r_sides[0] / size, sides[1] * r_sides[1] / size],
                            "max_bond": patch.bonds.iter().max().copied().unwrap_or(0),
                            "params": patch.params, "weight": norm2 / full2,
                        })
                    );
                }
            }
        }
    }
    Ok(())
}

/// Output nodes and values that fix the r box of `prefix` (interleaved sites,
/// most significant bit first): output node `2 b + a` carries bit `b` of `r_a`.
fn output_prefix_nodes(bits: usize, prefix: &[usize]) -> Vec<(usize, usize)> {
    prefix
        .iter()
        .enumerate()
        .map(|(site, &value)| (2 * (bits - 1 - site / 2) + site % 2, value))
        .collect()
}

/// The Fourier operator with its output masked to one r box, recompressed at
/// `mpo_rtol` per bond.
fn masked_operator(
    op: &LinearOperator<IdxTensor, usize>,
    fixed: &[(usize, usize)],
    mpo_rtol: f64,
) -> Result<LinearOperator<IdxTensor, usize>> {
    let pairs = fixed
        .iter()
        .map(|&(node, value)| {
            Ok((
                op.get_output_mapping(&node)
                    .context("output mapping")?
                    .internal_index
                    .clone(),
                value,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let projector = Projector::from_pairs(pairs)?;
    Ok(op
        .clone()
        .map_mpo(|mpo| -> Result<TreeTN<IdxTensor, usize>> {
            let masked = SubDomainTreeTN::from_treetn(mpo)?
                .project(&projector)?
                .context("conflicting projector")?
                .data()
                .clone();
            Ok(masked.truncate(
                [0usize],
                TruncationOptions::default().with_svd_policy(SvdTruncationPolicy::new(mpo_rtol)),
            )?)
        })?)
}

/// Stage 2 cost model: the Fourier operator restricted to single r boxes.
///
/// For every box `rx,ry,depth` (the dyadic box of `depth` interleaved sites
/// holding grid point (rx, ry)) it masks the operator output to the box and
/// applies it by SRC, to the one train of an unpatched fixture or to every
/// patch of a patched one. The SRC tolerance of a box is `rtol` scaled by the
/// box's volume share of ‖G‖² over its own norm, so every box spends the error
/// density that `rtol` gives on the whole grid. For a patched fixture, the
/// smallest blocks are dropped while the sum of their norms stays within that
/// density, and the rest are summed. Errors are measured on every point of the
/// box against the exact DFT of the true function; `error_density` is
/// comparable to the whole-grid relative error of a route.
fn block(dir: &Path, rtol: f64, boxes: &str) -> Result<()> {
    let (state, sites, metadata) = load_fixture(dir)?;
    let bits = metadata["bits"].as_u64().context("missing bits")? as usize;
    let temperature = metadata["temperature"]
        .as_f64()
        .context("missing temperature")?;
    let model = Model::of(&metadata)?;
    let size = 1usize << bits;
    let mut exact: Vec<Complex64> = (0..size * size)
        .map(|i| {
            green(
                &[
                    2.0 * PI * (i / size) as f64 / size as f64,
                    2.0 * PI * (i % size) as f64 / size as f64,
                ],
                model,
                temperature,
            )
        })
        .collect();
    dense_fft::fft2_normalized(&mut exact, size);
    let full2: f64 = exact.iter().map(Complex64::norm_sqr).sum();
    let (op, outputs) = fourier_operator(&sites, bits)?;
    let mpo_bond = op.mpo().link_dims().into_iter().max().unwrap_or(1);
    for spec in boxes.split(';') {
        let v: Vec<usize> = spec.split(',').map(str::parse).collect::<Result<_, _>>()?;
        ensure!(v.len() == 3, "a box is rx,ry,depth, not {spec}");
        let prefix = box_prefix(bits, [v[0], v[1]], v[2]);
        let sides = box_sides(bits, v[2]);
        let origin = [v[0] / sides[0] * sides[0], v[1] / sides[1] * sides[1]];
        let points = sides[0] * sides[1];
        let mut digits = Vec::with_capacity(points * 2 * bits);
        let mut truth = Vec::with_capacity(points);
        for x in origin[0]..origin[0] + sides[0] {
            for y in origin[1]..origin[1] + sides[1] {
                digits.extend(output_point(bits, x, y));
                truth.push(exact[x * size + y]);
            }
        }
        let box2: f64 = truth.iter().map(Complex64::norm_sqr).sum();
        let share2 = full2 * points as f64 / (size * size) as f64;
        let box_rtol = (rtol * (share2 / box2).sqrt()).min(0.5);
        let begin = Instant::now();
        let op_q = masked_operator(&op, &output_prefix_nodes(bits, &prefix), 1e-12)?;
        let mask_seconds = begin.elapsed().as_secs_f64();
        let score = |image: TreeTN<IdxTensor, usize>| -> Result<(f64, usize)> {
            let bond = image.link_dims().into_iter().max().unwrap_or(1);
            let values = evaluate_points(&one_patch(image)?, &outputs, &digits)?;
            let err2: f64 = values
                .iter()
                .zip(&truth)
                .map(|(a, b)| (a - b).norm_sqr())
                .sum();
            Ok(((err2 / share2).sqrt(), bond))
        };
        let distance = rpatch_distance(bits, &prefix);
        let mut row = json!({
            "model": model.name(), "bits": bits, "temperature": temperature, "rtol": rtol,
            "box": v, "sides": sides, "distance": distance, "box_weight": box2 / full2,
            "box_rtol": box_rtol, "mpo_bond": mpo_bond,
            "masked_mpo_bond": op_q.mpo().link_dims().into_iter().max().unwrap_or(1),
            "mask_seconds": mask_seconds, "input_patches": state.len(),
        });
        let extra = if state.len() == 1 {
            let tree = state.values().next().context("empty fixture")?.data();
            let begin = Instant::now();
            let image = apply_linear_operator(&op_q, tree, src_options(box_rtol))?;
            let seconds = begin.elapsed().as_secs_f64();
            let (error_density, bond) = score(image)?;
            json!({"mode": "unpatched", "seconds": seconds, "bond": bond,
                   "error_density": error_density})
        } else {
            let mut blocks = Vec::with_capacity(state.len());
            let begin = Instant::now();
            for patch in state.values() {
                let start = Instant::now();
                let mut image = apply_linear_operator(&op_q, patch.data(), src_options(box_rtol))?;
                let norm = image.norm()?;
                blocks.push((norm, start.elapsed().as_secs_f64(), image));
            }
            let apply_seconds = begin.elapsed().as_secs_f64();
            blocks.sort_by(|a, b| b.0.total_cmp(&a.0));
            // Drop the smallest blocks while the sum of their norms fits the
            // box's error density (triangle inequality, so conservative).
            let allowance = rtol * share2.sqrt();
            let mut dropped = 0.0;
            let mut keep = blocks.len();
            while keep > 0 && dropped + blocks[keep - 1].0 <= allowance {
                dropped += blocks[keep - 1].0;
                keep -= 1;
            }
            blocks.truncate(keep.max(1));
            let kept_seconds: f64 = blocks.iter().map(|b| b.1).sum();
            let max_block_bond = blocks
                .iter()
                .map(|b| b.2.link_dims().into_iter().max().unwrap_or(1))
                .max();
            let norms: Vec<f64> = blocks.iter().map(|b| b.0).collect();
            let levels = (blocks.len() as f64).log2().ceil().max(1.0);
            let begin = Instant::now();
            let sum = if blocks.len() == 1 {
                blocks.pop().context("no block")?.2
            } else {
                let refs: Vec<&TreeTN<IdxTensor, usize>> = blocks.iter().map(|b| &b.2).collect();
                TreeTN::pairwise_sum(
                    &refs,
                    PairwiseSumOrder::Balanced,
                    Some(PerAddCutoff {
                        center: &0,
                        cutoff: (box_rtol / levels).powi(2),
                        max_bond_dim: None,
                    }),
                )?
            };
            let sum_seconds = begin.elapsed().as_secs_f64();
            let (error_density, bond) = score(sum)?;
            json!({"mode": "patched", "apply_seconds": apply_seconds,
                   "kept": keep.max(1), "kept_apply_seconds": kept_seconds,
                   "max_block_bond": max_block_bond, "sum_seconds": sum_seconds,
                   "bond": bond, "error_density": error_density,
                   "dropped_norm_over_allowance": dropped / allowance,
                   "kept_norms": norms})
        };
        if let (Some(row), Some(extra)) = (row.as_object_mut(), extra.as_object()) {
            row.extend(extra.clone());
        }
        println!("{row}");
    }
    Ok(())
}

/// Leaves of the a-priori r partition of `rroute`: a box is split on its next
/// site while its periodic distance from r = 0 is below `alpha` times its
/// longer side and it is shallower than `max_depth` sites.
fn rroute_partition(bits: usize, alpha: f64, max_depth: usize) -> Vec<Vec<usize>> {
    let mut leaves = Vec::new();
    let mut stack = vec![Vec::new()];
    while let Some(prefix) = stack.pop() {
        let sides = box_sides(bits, prefix.len());
        let [dx, dy] = rpatch_distance(bits, &prefix);
        let distance = (dx as f64).hypot(dy as f64);
        if prefix.len() < max_depth && distance < alpha * sides[0].max(sides[1]) as f64 {
            for value in [1, 0] {
                let mut child = prefix.clone();
                child.push(value);
                stack.push(child);
            }
        } else {
            leaves.push(prefix);
        }
    }
    leaves
}

/// Stage 2 route D: the Fourier transform with an r-patched output.
///
/// The r plane is cut a priori by [`rroute_partition`]. For each box the
/// operator output is masked to the box and recompressed (`mask_seconds`;
/// it depends on the operator only, so a pipeline can reuse it). Every box
/// gets an equal share of `rtol ‖G‖` in L2 as its absolute allowance (‖G‖ is
/// the input norm, the DFT being unitary). A fixed-rank SRC pass at rank
/// [`ESTIMATE_RANK`] estimates the box norm; a box below half its allowance
/// is dropped, and the others are applied by SRC to the one train of an
/// unpatched fixture at the allowance over the estimate. (SRC's own `atol`
/// is measured on its probe scale, so it cannot express this allowance.)
/// The output is one train per box. It is
/// scored on the route reference points (`reference.json`), like `route`.
fn rroute(dir: &Path, rtol: f64, alpha: f64, max_depth: usize) -> Result<()> {
    let (state, sites, metadata) = load_fixture(dir)?;
    ensure!(
        state.len() == 1,
        "rroute needs a one-patch fixture, not {}",
        state.len()
    );
    let tree = state.values().next().context("empty fixture")?.data();
    let bits = metadata["bits"].as_u64().context("missing bits")? as usize;
    let leaves = rroute_partition(bits, alpha, max_depth);
    let start = Instant::now();
    // The normalized DFT is unitary, so ||G|| is the input norm.
    let full2 = tree.clone().norm_squared()?;
    let (op, outputs) = fourier_operator(&sites, bits)?;
    let op = op.map_mpo(|mpo| {
        mpo.truncate(
            [0usize],
            TruncationOptions::default().with_svd_policy(SvdTruncationPolicy::new(1e-12)),
        )
    })?;
    let mut mask_seconds = 0.0;
    let mut images = Vec::with_capacity(leaves.len());
    let mut per_box = Vec::with_capacity(leaves.len());
    for prefix in &leaves {
        let begin = Instant::now();
        let op_q = masked_operator(&op, &output_prefix_nodes(bits, prefix), 1e-12)?;
        mask_seconds += begin.elapsed().as_secs_f64();
        // Every box gets the same absolute allowance, an equal share of
        // rtol ||G|| in L2: the squared errors add up to (rtol ||G||)^2, the
        // measure `route` scores. A fixed-rank SRC pass estimates the box norm
        // (SRC's own atol is measured on its probe scale, not on the result);
        // a box below half its allowance is dropped, and the others are
        // applied at the allowance over that estimate.
        let allowance = rtol * (full2 / leaves.len() as f64).sqrt();
        let begin = Instant::now();
        let estimate = apply_linear_operator(&op_q, tree, estimate_src_options())?.norm()?;
        let first_seconds = begin.elapsed().as_secs_f64();
        let distance = rpatch_distance(bits, prefix);
        if estimate < 0.5 * allowance {
            per_box.push(
                json!({"depth": prefix.len(), "distance": distance, "dropped": true,
                                "estimate_over_allowance": estimate / allowance,
                                "seconds": first_seconds}),
            );
            images.push(None);
            continue;
        }
        let box_rtol = (allowance / estimate).min(0.5);
        let image = apply_linear_operator(&op_q, tree, src_options(box_rtol))?;
        let seconds = begin.elapsed().as_secs_f64();
        let bond = image.link_dims().into_iter().max().unwrap_or(1);
        let params: usize = image
            .node_names()
            .iter()
            .filter_map(|node| image.node_index(node))
            .filter_map(|index| image.tensor(index))
            .map(|tensor| tensor.dims().iter().product::<usize>())
            .sum();
        per_box.push(
            json!({"depth": prefix.len(), "distance": distance, "dropped": false,
                            "estimate_over_allowance": estimate / allowance,
                            "box_rtol": box_rtol, "first_seconds": first_seconds,
                            "bond": bond, "params": params, "seconds": seconds}),
        );
        images.push(Some(image));
    }
    let seconds = start.elapsed().as_secs_f64();
    let reference: Value = serde_json::from_slice(&fs::read(dir.join("reference.json"))?)?;
    ensure!(
        reference["bits"].as_u64() == Some(bits as u64),
        "reference.json was made for another R"
    );
    let index: std::collections::HashMap<&[usize], usize> = leaves
        .iter()
        .enumerate()
        .map(|(i, prefix)| (prefix.as_slice(), i))
        .collect();
    let mut digits = vec![Vec::new(); leaves.len()];
    let mut exact = vec![Vec::new(); leaves.len()];
    let mut input = vec![Vec::new(); leaves.len()];
    for point in reference["points"].as_array().context("missing points")? {
        let p: Vec<f64> = point
            .as_array()
            .context("invalid point")?
            .iter()
            .map(|v| v.as_f64().unwrap_or(f64::NAN))
            .collect();
        let (rx, ry) = (p[0] as usize, p[1] as usize);
        let full = box_prefix(bits, [rx, ry], 2 * bits);
        let leaf = (0..=2 * bits)
            .find_map(|depth| index.get(&full[..depth]).copied())
            .context("point outside the partition")?;
        digits[leaf].extend(output_point(bits, rx, ry));
        exact[leaf].push(Complex64::new(p[2], p[3]));
        input[leaf].push(Complex64::new(p[4], p[5]));
    }
    let mut values = Vec::new();
    let (mut all_exact, mut all_input) = (Vec::new(), Vec::new());
    for (i, image) in images.into_iter().enumerate() {
        if digits[i].is_empty() {
            continue;
        }
        match image {
            Some(image) => {
                values.extend(evaluate_points(&one_patch(image)?, &outputs, &digits[i])?)
            }
            None => values.extend(std::iter::repeat_n(
                Complex64::new(0.0, 0.0),
                exact[i].len(),
            )),
        }
        all_exact.extend(&exact[i]);
        all_input.extend(&input[i]);
    }
    let params: usize = per_box
        .iter()
        .filter_map(|b| b["params"].as_u64())
        .sum::<u64>() as usize;
    let max_bond = per_box.iter().filter_map(|b| b["bond"].as_u64()).max();
    println!(
        "{}",
        json!({
            "model": Model::of(&metadata)?.name(), "bits": bits,
            "temperature": metadata["temperature"], "arm": "rroute", "rtol": rtol,
            "alpha": alpha, "max_depth": max_depth, "boxes": leaves.len(),
            "input": {"patches": state.len(),
                      "max_bond": state.values().map(SubDomainTreeTN::max_bond_dim).max()},
            "mpo_bond": op.mpo().link_dims().into_iter().max(),
            "transform_seconds": seconds, "mask_seconds": mask_seconds,
            "dropped": per_box.iter().filter(|b| b["dropped"] == json!(true)).count(),
            "output": {"patches": leaves.len(), "params": params, "max_bond": max_bond},
            "error_vs_true": errors(&values, &all_exact),
            "error_vs_input_dft": errors(&values, &all_input),
            "samples": values.len(), "per_box": per_box,
        })
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [command, dir, bits, temperature] if command == "prepare" => prepare(Path::new(dir), bits.parse()?, temperature.parse()?, 17, Model::S0),
        [command, dir, bits, temperature, cap] if command == "prepare" => prepare(Path::new(dir), bits.parse()?, temperature.parse()?, cap.parse()?, Model::S0),
        [command, dir, bits, temperature, cap, model] if command == "prepare" => prepare(Path::new(dir), bits.parse()?, temperature.parse()?, cap.parse()?, Model::parse(model)?),
        [command, dir, samples] if command == "reference" => reference(Path::new(dir), samples.parse()?),
        [command, dir, lanes, arm, rtol] if command == "route" => route(Path::new(dir), lanes.parse()?, arm, rtol.parse()?, None),
        [command, dir, lanes, arm, rtol, split] if command == "route" => route(Path::new(dir), lanes.parse()?, arm, rtol.parse()?, Some(split.parse()?)),
        [command, dir] if command == "validate" => validate_fixture(Path::new(dir)),
        [command, model, bits, temperature, eps] if command == "butterfly" => butterfly(
            Model::parse(model)?,
            bits.parse()?,
            temperature.parse()?,
            eps.parse()?,
        ),
        [command, model, bits, temperature, eps, caps] if command == "rpatch" => rpatch(
            Model::parse(model)?,
            bits.parse()?,
            temperature.parse()?,
            eps.parse()?,
            &caps.split(',').map(str::parse).collect::<Result<Vec<usize>, _>>()?,
        ),
        [command, dir, rtol, alpha, depth] if command == "rroute" => rroute(Path::new(dir), rtol.parse()?, alpha.parse()?, depth.parse()?),
        [command, dir, rtol, boxes] if command == "block" => block(Path::new(dir), rtol.parse()?, boxes),
        [command, dir, rtol] if command == "recompress" => recompress(Path::new(dir), rtol.parse()?, None),
        [command, dir, rtol, out] if command == "recompress" => recompress(Path::new(dir), rtol.parse()?, Some(Path::new(out))),
        // The application is optional before SIGNATURE and `[SPLIT_DEPTH]`
        // after it; six arguments are told apart by the fifth.
        [command, dir, lanes, mode, signature] if command == "bench" => bench(Path::new(dir), lanes.parse()?, mode, "certified", Path::new(signature), None),
        [command, dir, lanes, mode, application, signature] if command == "bench" && APPLICATIONS.contains(&application.as_str()) => bench(Path::new(dir), lanes.parse()?, mode, application, Path::new(signature), None),
        [command, dir, lanes, mode, signature, split] if command == "bench" => bench(Path::new(dir), lanes.parse()?, mode, "certified", Path::new(signature), Some(split.parse()?)),
        [command, dir, lanes, mode, application, signature, split] if command == "bench" => bench(Path::new(dir), lanes.parse()?, mode, application, Path::new(signature), Some(split.parse()?)),
        _ => Err(anyhow!("usage: benchmark_fermi_lanes prepare DIR R T [MERGE_CAP [s0|s0-shift|s1|s2|t0]] | validate DIR | recompress DIR RTOL [OUT] | rpatch MODEL R T EPS CAP,CAP,... | butterfly MODEL R T EPS | block DIR RTOL RX,RY,DEPTH;... | rroute DIR RTOL ALPHA MAX_DEPTH | reference DIR SAMPLES | route DIR LANES unpatched-src|src-each|adaptive|uniform RTOL [SPLIT_DEPTH] | bench DIR LANES full|frontend-leaf|product-leaf [certified|isometric|isometric-defect|isometric-measured] SIGNATURE [SPLIT_DEPTH]")),
    }
}
