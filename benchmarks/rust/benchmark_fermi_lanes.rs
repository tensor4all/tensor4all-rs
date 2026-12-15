//! Full patched Fourier lane validation on a two-dimensional Fermi surface.
//! See `docs/experiments/issue-1680-fermi/protocol.md` for the fixed protocol.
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
    outer_product, AnyScalar, ColMajorArrayRef, DynIndex, IdxTensor, LinearizationOrder,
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
use tensor4all_tensorbackend::{CpuBackend, CpuEngine, CpuExecutionContext};
use tensor4all_treetn::{ApplyOptions, SiteIndexNetwork, SplitOptions, TreeTN};

const DEGREE: usize = 8;
const RTOL: f64 = 1e-4;
const MEMORY_LIMIT: usize = 512 << 20;
const LEAF_SHARE: f64 = 0.5;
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

fn green(x: &[f64], temperature: f64) -> Complex64 {
    Complex64::new(1.0, 0.0) / Complex64::new(2.0 * (x[0].cos() + x[1].cos()), PI * temperature)
}

fn grid_rms(temperature: f64) -> f64 {
    let n = 2048;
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
    temperature: f64,
    rms: f64,
) -> Result<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(1680);
    let npoints = 500;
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

fn prepare(dir: &Path, bits: usize, temperature: f64) -> Result<()> {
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
    let rms = grid_rms(temperature);
    let tau = RTOL * rms;
    eprintln!("preparing R={bits}, T={temperature}, rms={rms:.9e}");
    let cheb = interpolate_chebyshev_patches(
        &context,
        |points: ColMajorArrayRef<'_, f64>, _| {
            Ok::<_, Infallible>(
                points
                    .data()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|p| green(p, temperature))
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
        &SiblingPatchMergeOptions::new(17).with_leaf_slack_share(LEAF_SHARE),
    )?;
    let partition = merged.partition;
    let sample_rel_rms = sample_error(&partition, &sites, bits, temperature, rms)?;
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
        "bits": bits, "temperature": temperature, "degree": DEGREE, "rtol": RTOL,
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
    let error = sample_error(&state, &sites, bits, temperature, rms)?;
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

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [command, dir, bits, temperature] if command == "prepare" => prepare(Path::new(dir), bits.parse()?, temperature.parse()?),
        [command, dir] if command == "validate" => validate_fixture(Path::new(dir)),
        // The application is optional before SIGNATURE and `[SPLIT_DEPTH]`
        // after it; six arguments are told apart by the fifth.
        [command, dir, lanes, mode, signature] if command == "bench" => bench(Path::new(dir), lanes.parse()?, mode, "certified", Path::new(signature), None),
        [command, dir, lanes, mode, application, signature] if command == "bench" && APPLICATIONS.contains(&application.as_str()) => bench(Path::new(dir), lanes.parse()?, mode, application, Path::new(signature), None),
        [command, dir, lanes, mode, signature, split] if command == "bench" => bench(Path::new(dir), lanes.parse()?, mode, "certified", Path::new(signature), Some(split.parse()?)),
        [command, dir, lanes, mode, application, signature, split] if command == "bench" => bench(Path::new(dir), lanes.parse()?, mode, application, Path::new(signature), Some(split.parse()?)),
        _ => Err(anyhow!("usage: benchmark_fermi_lanes prepare DIR R T | validate DIR | bench DIR LANES full|frontend-leaf|product-leaf [certified|isometric|isometric-defect|isometric-measured] SIGNATURE [SPLIT_DEPTH]")),
    }
}
