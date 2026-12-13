//! Repeatable Tree-RSI sketch scaling benchmark (tensor4all-rs#1753, decides #1158 step 2).
//!
//! Measures the step-1 `hadamard_many_with_rng_in` path (dispatch through
//! `ExecutionContext`, host-resident `Dense<T>`, merged in #1217) across
//! `chi_max` in `{256, 512, 1024, 2048, 4096}`, physical dimension `d = 2`,
//! and scalar types `f64` and `c64`, with `k = ceil(chi_max / d) + oversampling`
//! (`oversampling = 5` by default, per `crates/tensor4all-treersi/src/plan.rs`).
//!
//! Workload: two independent deterministic random `N`-site `d = 2` chains
//! (`N = 28` by default, rooted at node `N - 1`) with bond dimensions tapered to
//! each cut's exact Hilbert-space bound `min(chi_max, 2^j, 2^(N - j))`. At
//! `N = 28`, every `chi_max <= 4096` exercises the sketched path (at least 15
//! sketched edges at `chi_max = 4096`, including 3 full-size `8192 x 4106`
//! interior sketched edges) and reaches `max_rank == chi_max`.
//!
//! In addition to end-to-end `hadamard_many_with_rng_in` timing, the harness
//! times one representative interior sketched edge's public primitives
//! (`contract_axis_to_probe` GEMM, `contract_axis_diag_probe` probe einsum, and
//! serial `matrix_luci_row_interpolation_owned_on_session` row ID) on the same
//! shapes. When built with `--features cuda` and run with `--backend cuda` or
//! `--backend both`, it also splits the step-1 CUDA sketch contraction into
//! explicit host-to-device (`upload_cuda`), device kernel (`Session::einsum` +
//! `synchronize`), and device-to-host (`download`) times.
//!
//! Default run (full `#1753` CPU matrix: `chi = 256..=4096`, `f64` + `c64`,
//! 1 thread and all available cores; no extra flags required):
//! ```sh
//! cargo run --release -p tensor4all-benchmarks --example benchmark_treersi_sketch
//! ```
//!
//! Single-point run (useful for Slurm per-point logging):
//! ```sh
//! cargo run --release -p tensor4all-benchmarks --example benchmark_treersi_sketch -- \
//!     --chis 256 --dtypes f64 --threads 1 --warmup 1 --reps 3
//! ```
//!
//! Optional CUDA run (requires `--features cuda` and visible CUDA ordinal 0):
//! ```sh
//! cargo run --release -p tensor4all-benchmarks --features cuda \
//!     --example benchmark_treersi_sketch -- --backend cuda --chis 256,512,1024,2048,4096
//! ```

use std::fs::OpenOptions;
use std::hint::black_box;
use std::io::{self, Write};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use num_complex::Complex64;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
#[cfg(feature = "cuda")]
use tenferro::Tensor as NativeTensor;
use tenferro::{TensorRead, TensorScalar, TypedTensorView};
use tensor4all_core::{
    matrix_luci_row_interpolation_owned_on_session, DynIndex, ExecutionContext, IdxTensor,
    IndexLike, RrLUOptions,
};
use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext, Matrix};
use tensor4all_treersi::{hadamard_many_with_rng_in, TreeRsiOptions, TreeRsiScalar};
use tensor4all_treetn::TreeTN;

#[cfg(feature = "cuda")]
use tensor4all_core::CudaExecutionContext;
#[cfg(feature = "cuda")]
use tensor4all_tensorbackend::{explicit::Session, set_default_cpu_threads};

type Tree = TreeTN<IdxTensor, usize>;

const DEFAULT_NODES: usize = 28;
const PHYS_DIM: usize = 2;
const DEFAULT_OVERSAMPLING: usize = 5;
const DEFAULT_WARMUP: usize = 1;
const DEFAULT_REPS: usize = 1;
const SEED_BASE: u64 = 1753_0000;
const RSI_RNG_SEED: u64 = 1753_9999;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScalarKind {
    F64,
    C64,
}

impl ScalarKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::F64 => "f64",
            Self::C64 => "c64",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BackendSelection {
    Cpu,
    #[cfg(feature = "cuda")]
    Cuda,
    #[cfg(feature = "cuda")]
    Both,
}

impl BackendSelection {
    fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            #[cfg(feature = "cuda")]
            Self::Cuda => "cuda",
            #[cfg(feature = "cuda")]
            Self::Both => "both",
        }
    }

    fn runs_cpu(self) -> bool {
        match self {
            Self::Cpu => true,
            #[cfg(feature = "cuda")]
            Self::Cuda => false,
            #[cfg(feature = "cuda")]
            Self::Both => true,
        }
    }

    #[cfg(feature = "cuda")]
    fn runs_cuda(self) -> bool {
        matches!(self, Self::Cuda | Self::Both)
    }
}

struct Config {
    chis: Vec<usize>,
    dtypes: Vec<ScalarKind>,
    threads: Vec<usize>,
    nodes: usize,
    oversampling: usize,
    warmup: usize,
    reps: usize,
    backend: BackendSelection,
    skip_components: bool,
    output: Option<String>,
}

fn detected_all_cores() -> usize {
    CpuBackend::allowed_cpus()
        .ok()
        .map(|cpus| cpus.len())
        .filter(|&n| n > 0)
        .or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()))
        .unwrap_or(1)
}

fn default_threads() -> Vec<usize> {
    let all = detected_all_cores();
    if all > 1 {
        vec![1, all]
    } else {
        vec![1]
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            chis: vec![256, 512, 1024, 2048, 4096],
            dtypes: vec![ScalarKind::F64, ScalarKind::C64],
            threads: default_threads(),
            nodes: DEFAULT_NODES,
            oversampling: DEFAULT_OVERSAMPLING,
            warmup: DEFAULT_WARMUP,
            reps: DEFAULT_REPS,
            backend: BackendSelection::Cpu,
            skip_components: false,
            output: None,
        }
    }
}

fn parse_args() -> Result<Config> {
    let mut config = Config::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--chis" => {
                let value = args.next().context("missing value for --chis")?;
                config.chis = value
                    .split(',')
                    .map(|part| {
                        part.trim()
                            .parse::<usize>()
                            .with_context(|| format!("invalid chi {part:?}"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                ensure!(!config.chis.is_empty(), "--chis must not be empty");
                for &chi in &config.chis {
                    ensure!(chi >= 2, "chi must be at least 2, got {chi}");
                }
            }
            "--dtypes" => {
                let value = args.next().context("missing value for --dtypes")?;
                config.dtypes = value
                    .split(',')
                    .map(|part| match part.trim() {
                        "f64" => Ok(ScalarKind::F64),
                        "c64" => Ok(ScalarKind::C64),
                        other => bail!("invalid dtype {other:?}; expected f64 or c64"),
                    })
                    .collect::<Result<Vec<_>>>()?;
                ensure!(!config.dtypes.is_empty(), "--dtypes must not be empty");
            }
            "--threads" => {
                let value = args.next().context("missing value for --threads")?;
                let all = detected_all_cores();
                let mut parsed = Vec::new();
                for part in value.split(',') {
                    let trimmed = part.trim();
                    let n = if trimmed == "all" {
                        all
                    } else {
                        trimmed
                            .parse::<usize>()
                            .with_context(|| format!("invalid thread count {trimmed:?}"))?
                    };
                    ensure!(n >= 1, "thread count must be positive");
                    if !parsed.contains(&n) {
                        parsed.push(n);
                    }
                }
                ensure!(!parsed.is_empty(), "--threads must not be empty");
                config.threads = parsed;
            }
            "--nodes" => {
                let value = args.next().context("missing value for --nodes")?;
                config.nodes = value.parse().context("invalid --nodes")?;
                ensure!(config.nodes >= 4, "--nodes must be at least 4");
            }
            "--oversampling" => {
                let value = args.next().context("missing value for --oversampling")?;
                config.oversampling = value.parse().context("invalid --oversampling")?;
            }
            "--warmup" => {
                let value = args.next().context("missing value for --warmup")?;
                config.warmup = value.parse().context("invalid --warmup")?;
            }
            "--reps" => {
                let value = args.next().context("missing value for --reps")?;
                config.reps = value.parse().context("invalid --reps")?;
                ensure!(config.reps >= 1, "--reps must be at least 1");
            }
            "--backend" => {
                let value = args.next().context("missing value for --backend")?;
                config.backend = match value.as_str() {
                    "cpu" => BackendSelection::Cpu,
                    #[cfg(feature = "cuda")]
                    "cuda" => BackendSelection::Cuda,
                    #[cfg(feature = "cuda")]
                    "both" => BackendSelection::Both,
                    #[cfg(not(feature = "cuda"))]
                    "cuda" | "both" => {
                        bail!("--backend {value} requires building with --features cuda")
                    }
                    other => bail!("invalid --backend {other:?}; expected cpu, cuda, or both"),
                };
            }
            "--skip-components" => {
                config.skip_components = true;
            }
            "--output" => {
                let value = args.next().context("missing value for --output")?;
                config.output = Some(value);
            }
            "--help" | "-h" => {
                println!(
                    "Usage: benchmark_treersi_sketch [--chis 256,512,1024,2048,4096] \
                     [--dtypes f64,c64] [--threads 1,all] [--nodes 28] [--oversampling 5] \
                     [--warmup 1] [--reps 1] [--backend cpu|cuda|both] [--skip-components] \
                     [--output PATH]"
                );
                std::process::exit(0);
            }
            other => bail!("unknown argument {other:?}"),
        }
    }
    Ok(config)
}

struct Sink {
    file: Option<std::fs::File>,
}

impl Sink {
    fn new(path: Option<&str>) -> Result<Self> {
        let file = match path {
            Some(path) => Some(
                OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                    .with_context(|| format!("open output path {path}"))?,
            ),
            None => None,
        };
        Ok(Self { file })
    }

    fn emit(&mut self, line: &str) -> Result<()> {
        let mut stdout = io::stdout().lock();
        writeln!(stdout, "{line}")?;
        stdout.flush()?;
        if let Some(file) = &mut self.file {
            writeln!(file, "{line}")?;
            file.flush()?;
        }
        Ok(())
    }
}

trait BenchScalar: TreeRsiScalar + TensorScalar {
    const DTYPE: &'static str;
    fn sample(rng: &mut ChaCha8Rng, scale: f64) -> Self;
    #[cfg(feature = "cuda")]
    fn element_bytes() -> usize {
        std::mem::size_of::<Self>()
    }
}

impl BenchScalar for f64 {
    const DTYPE: &'static str = "f64";

    fn sample(rng: &mut ChaCha8Rng, scale: f64) -> Self {
        rng.random_range(-1.0_f64..1.0_f64) * scale
    }
}

impl BenchScalar for Complex64 {
    const DTYPE: &'static str = "c64";

    fn sample(rng: &mut ChaCha8Rng, scale: f64) -> Self {
        let s = scale / 2.0_f64.sqrt();
        Complex64::new(
            rng.random_range(-1.0_f64..1.0_f64) * s,
            rng.random_range(-1.0_f64..1.0_f64) * s,
        )
    }
}

fn sat_pow(base: usize, exp: usize) -> usize {
    let mut acc = 1usize;
    for _ in 0..exp {
        acc = acc.saturating_mul(base);
    }
    acc
}

/// Build one `nodes`-site `d = 2` chain with bond dimensions tapered to
/// `min(chi_max, 2^j, 2^(nodes - j))` and cores placed in `context`.
fn build_chain<T: BenchScalar>(
    sites: &[DynIndex],
    chi_max: usize,
    seed: u64,
    context: &ExecutionContext,
) -> Result<Tree> {
    let nodes = sites.len();
    let bonds = (1..nodes)
        .map(|cut| {
            let left_cap = sat_pow(PHYS_DIM, cut);
            let right_cap = sat_pow(PHYS_DIM, nodes - cut);
            let dim = chi_max.min(left_cap).min(right_cap);
            DynIndex::new_dyn(dim)
        })
        .collect::<Vec<_>>();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut tensors = Vec::with_capacity(nodes);
    for node in 0..nodes {
        let mut indices = Vec::with_capacity(3);
        if node > 0 {
            indices.push(bonds[node - 1].clone());
        }
        indices.push(sites[node].clone());
        let right_dim = if node + 1 < nodes {
            indices.push(bonds[node].clone());
            bonds[node].dim()
        } else {
            1
        };
        let len = indices.iter().map(IndexLike::dim).product::<usize>();
        let scale = 1.0 / (right_dim as f64).sqrt();
        let data = (0..len)
            .map(|_| T::sample(&mut rng, scale))
            .collect::<Vec<_>>();
        tensors.push(IdxTensor::from_dense_in(context, indices, data)?);
    }
    Ok(TreeTN::from_tensors(tensors, (0..nodes).collect())?)
}

fn rsi_options<T: TreeRsiScalar>(
    chi_max: usize,
    nodes: usize,
    oversampling: usize,
) -> TreeRsiOptions<usize> {
    TreeRsiOptions {
        max_bond_dim: Some(chi_max),
        oversampling,
        root: Some(nodes - 1),
        rel_tol: T::epsilon() * 10.0,
        ..Default::default()
    }
}

fn stats(samples: &mut [f64]) -> (f64, f64, f64) {
    samples.sort_by(|a, b| a.total_cmp(b));
    let min = samples[0];
    let max = samples[samples.len() - 1];
    let mid = samples.len() / 2;
    let median = if samples.len().is_multiple_of(2) {
        0.5 * (samples[mid - 1] + samples[mid])
    } else {
        samples[mid]
    };
    (median, min, max)
}

#[cfg(feature = "cuda")]
fn core_elements(tree: &Tree) -> usize {
    tree.node_indices()
        .into_iter()
        .map(|node| {
            tree.tensor(node)
                .expect("node tensor exists")
                .indices()
                .iter()
                .map(IndexLike::dim)
                .product::<usize>()
        })
        .sum()
}

fn measure_cpu_cell<T: BenchScalar>(
    chi_max: usize,
    threads: usize,
    config: &Config,
    sink: &mut Sink,
) -> Result<()> {
    let expected_k = chi_max.div_ceil(PHYS_DIM) + config.oversampling;
    let cpu = Arc::new(CpuExecutionContext::from_backend(
        CpuBackend::with_threads(threads).context("construct CPU backend")?,
    ));
    let context = ExecutionContext::Cpu(Arc::clone(&cpu));
    let sites = (0..config.nodes)
        .map(|_| DynIndex::new_dyn(PHYS_DIM))
        .collect::<Vec<_>>();
    let inputs = vec![
        build_chain::<T>(&sites, chi_max, SEED_BASE + chi_max as u64 + 1, &context)?,
        build_chain::<T>(&sites, chi_max, SEED_BASE + chi_max as u64 + 2, &context)?,
    ];
    let options = rsi_options::<T>(chi_max, config.nodes, config.oversampling);

    let run_once = || -> Result<(f64, usize, usize, usize, usize, usize)> {
        let mut rng = ChaCha8Rng::seed_from_u64(RSI_RNG_SEED);
        let start = Instant::now();
        let result = black_box(hadamard_many_with_rng_in::<T, _, _>(
            black_box(&inputs),
            &options,
            &mut rng,
            &context,
        ))?;
        let elapsed = start.elapsed().as_secs_f64();
        let diag = &result.diagnostics;
        let sketched_edges = diag.edges.iter().filter(|e| !e.exact_columns).count();
        let exact_edges = diag.edges.iter().filter(|e| e.exact_columns).count();
        let full_rank_sketched = diag
            .edges
            .iter()
            .filter(|e| !e.exact_columns && e.rank == chi_max)
            .count();
        Ok((
            elapsed,
            diag.sketch_dim,
            sketched_edges,
            exact_edges,
            diag.max_rank(),
            full_rank_sketched,
        ))
    };

    for _ in 0..config.warmup {
        let _ = run_once()?;
    }

    let mut samples = Vec::with_capacity(config.reps);
    let mut meta = (0usize, 0usize, 0usize, 0usize, 0usize);
    for _ in 0..config.reps {
        let (elapsed, k, sketched, exact, max_rank, full_rank_sketched) = run_once()?;
        ensure!(
            k == expected_k,
            "unexpected sketch_dim {k}, expected {expected_k}"
        );
        ensure!(
            sketched > 0,
            "workload must exercise at least one sketched edge (nodes={}, chi={chi_max}, k={k})",
            config.nodes
        );
        ensure!(
            max_rank == chi_max,
            "workload max_rank {max_rank} did not reach chi_max {chi_max}"
        );
        samples.push(elapsed);
        meta = (k, sketched, exact, max_rank, full_rank_sketched);
    }
    let (median_s, min_s, max_s) = stats(&mut samples);
    let (k, sketched_edges, exact_edges, max_rank, full_rank_sketched) = meta;

    sink.emit(&format!(
        "record=rsi_total backend=cpu threads={threads} dtype={} chi={chi_max} d={PHYS_DIM} \
         nodes={} k={k} sketched_edges={sketched_edges} exact_edges={exact_edges} \
         max_rank={max_rank} full_rank_sketched_edges={full_rank_sketched} \
         reps={} median_s={median_s:.6} min_s={min_s:.6} max_s={max_s:.6}",
        T::DTYPE,
        config.nodes,
        config.reps,
    ))?;

    drop(inputs);
    if !config.skip_components {
        measure_cpu_edge_components::<T>(&cpu, chi_max, k, threads, config, sink)?;
    }

    Ok(())
}

fn col_major_read<'a, T: TensorScalar>(data: &'a [T], dims: &[usize]) -> Result<TensorRead<'a>> {
    let view = TypedTensorView::from_col_major(dims, data)
        .context("construct column-major tensor view")?;
    Ok(TensorRead::from_view(<T as TensorScalar>::tensor_view(
        view,
    )))
}

/// Time one representative full-size interior sketched edge's public primitives
/// (`contract_axis_to_probe` GEMM, `contract_axis_diag_probe` probe einsum, and
/// serial `matrix_luci_row_interpolation_owned_on_session` row ID) on CPU.
fn measure_cpu_edge_components<T: BenchScalar>(
    cpu: &CpuExecutionContext,
    chi_max: usize,
    k: usize,
    threads: usize,
    config: &Config,
    sink: &mut Sink,
) -> Result<()> {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED_BASE + 77 + chi_max as u64);
    let scale_core = 1.0 / (chi_max as f64).sqrt();
    // `contract_axis_to_probe`: core (chi_max * d x chi_max) * down (chi_max x k).
    let core_data = (0..chi_max * PHYS_DIM * chi_max)
        .map(|_| T::sample(&mut rng, scale_core))
        .collect::<Vec<_>>();
    let down_data = (0..chi_max * k)
        .map(|_| T::sample(&mut rng, scale_core))
        .collect::<Vec<_>>();
    let core_mat = Matrix::try_from_col_major_vec(chi_max * PHYS_DIM, chi_max, core_data)?;
    let down_mat = Matrix::try_from_col_major_vec(chi_max, k, down_data)?;

    // `contract_axis_diag_probe`: env (chi_max, d, k) against probe (d, k) -> (chi_max, k).
    let env_data = (0..chi_max * PHYS_DIM * k)
        .map(|_| T::sample(&mut rng, 1.0))
        .collect::<Vec<_>>();
    let probe_data = (0..PHYS_DIM * k)
        .map(|_| T::sample(&mut rng, 1.0))
        .collect::<Vec<_>>();
    let env_dims = [chi_max, PHYS_DIM, k];
    let probe_dims = [PHYS_DIM, k];

    // Serial row ID: (d * chi_max) x (d * k) matrix with rank cap `chi_max`.
    let rows = PHYS_DIM * chi_max;
    let cols = PHYS_DIM * k;
    let local_template = (0..rows * cols)
        .map(|_| T::sample(&mut rng, 1.0))
        .collect::<Vec<_>>();
    let rrlu_opts = RrLUOptions {
        max_bond_dim: chi_max,
        rel_tol: T::epsilon() * 10.0,
        abs_tol: 0.0,
        left_orthogonal: true,
    };

    let mut to_probe_samples = Vec::with_capacity(config.reps);
    let mut diag_probe_samples = Vec::with_capacity(config.reps);
    let mut row_id_samples = Vec::with_capacity(config.reps);

    let total_iters = config.warmup + config.reps;
    cpu.with_concrete_session(|session| -> Result<()> {
        for iter in 0..total_iters {
            let t0 = Instant::now();
            let env_out = black_box(session.mat_mul(&core_mat, &down_mat))?;
            let to_probe_s = t0.elapsed().as_secs_f64();
            drop(env_out);

            let t1 = Instant::now();
            let env_read = col_major_read(&env_data, &env_dims)?;
            let probe_read = col_major_read(&probe_data, &probe_dims)?;
            let reads = [env_read, probe_read];
            let contracted =
                black_box(session.einsum_reads(&reads, &[&[0, 1, 2], &[1, 2]], &[0, 2]))?;
            let diag_out = black_box(T::into_dense_values_from_native_col_major(contracted))?;
            let diag_probe_s = t1.elapsed().as_secs_f64();
            drop(diag_out);

            let local_mat = Matrix::try_from_col_major_vec(rows, cols, local_template.clone())?;
            let t2 = Instant::now();
            let id = black_box(matrix_luci_row_interpolation_owned_on_session(
                local_mat,
                Some(rrlu_opts.clone()),
                session,
            ))?;
            let row_id_s = t2.elapsed().as_secs_f64();
            ensure!(
                id.rows.len() == chi_max,
                "standalone row-ID rank {} did not reach {chi_max}",
                id.rows.len()
            );

            if iter >= config.warmup {
                to_probe_samples.push(to_probe_s);
                diag_probe_samples.push(diag_probe_s);
                row_id_samples.push(row_id_s);
            }
        }
        Ok(())
    })??;

    let (to_probe_med, _, _) = stats(&mut to_probe_samples);
    let (diag_probe_med, _, _) = stats(&mut diag_probe_samples);
    let (row_id_med, _, _) = stats(&mut row_id_samples);
    let sketch_edge_s = to_probe_med + diag_probe_med;

    sink.emit(&format!(
        "record=edge_components backend=cpu threads={threads} dtype={} chi={chi_max} d={PHYS_DIM} \
         k={k} reps={} to_probe_s={to_probe_med:.6} diag_probe_s={diag_probe_med:.6} \
         sketch_edge_s={sketch_edge_s:.6} row_id_s={row_id_med:.6}",
        T::DTYPE,
        config.reps,
    ))?;

    Ok(())
}

#[cfg(feature = "cuda")]
fn measure_cuda_cell<T: BenchScalar>(
    chi_max: usize,
    config: &Config,
    sink: &mut Sink,
) -> Result<()> {
    let expected_k = chi_max.div_ceil(PHYS_DIM) + config.oversampling;
    let cuda = Arc::new(CudaExecutionContext::new().context("CUDA ordinal 0 must be available")?);
    let context = ExecutionContext::Cuda(Arc::clone(&cuda));
    let sites = (0..config.nodes)
        .map(|_| DynIndex::new_dyn(PHYS_DIM))
        .collect::<Vec<_>>();
    let inputs = vec![
        build_chain::<T>(&sites, chi_max, SEED_BASE + chi_max as u64 + 1, &context)?,
        build_chain::<T>(&sites, chi_max, SEED_BASE + chi_max as u64 + 2, &context)?,
    ];
    let options = rsi_options::<T>(chi_max, config.nodes, config.oversampling);

    let core_bytes = (core_elements(&inputs[0]) + core_elements(&inputs[1])) * T::element_bytes();
    let mut download_samples = Vec::with_capacity(config.reps);
    for iter in 0..(config.warmup + config.reps) {
        let start = Instant::now();
        for tree in &inputs {
            let _ = black_box(tree.download(&cuda))?;
        }
        cuda.synchronize()?;
        let elapsed = start.elapsed().as_secs_f64();
        if iter >= config.warmup {
            download_samples.push(elapsed);
        }
    }
    let (core_download_s, _, _) = stats(&mut download_samples);

    let run_once = || -> Result<(f64, usize, usize, usize, usize, usize)> {
        let mut rng = ChaCha8Rng::seed_from_u64(RSI_RNG_SEED);
        let start = Instant::now();
        let result = black_box(hadamard_many_with_rng_in::<T, _, _>(
            black_box(&inputs),
            &options,
            &mut rng,
            &context,
        ))?;
        cuda.synchronize()?;
        let elapsed = start.elapsed().as_secs_f64();
        let diag = &result.diagnostics;
        let sketched_edges = diag.edges.iter().filter(|e| !e.exact_columns).count();
        let exact_edges = diag.edges.iter().filter(|e| e.exact_columns).count();
        let full_rank_sketched = diag
            .edges
            .iter()
            .filter(|e| !e.exact_columns && e.rank == chi_max)
            .count();
        Ok((
            elapsed,
            diag.sketch_dim,
            sketched_edges,
            exact_edges,
            diag.max_rank(),
            full_rank_sketched,
        ))
    };

    for _ in 0..config.warmup {
        let _ = run_once()?;
    }
    let mut samples = Vec::with_capacity(config.reps);
    let mut meta = (0usize, 0usize, 0usize, 0usize, 0usize);
    for _ in 0..config.reps {
        let (elapsed, k, sketched, exact, max_rank, full_rank_sketched) = run_once()?;
        ensure!(
            k == expected_k,
            "unexpected sketch_dim {k}, expected {expected_k}"
        );
        ensure!(sketched > 0, "workload must exercise sketched edges");
        ensure!(max_rank == chi_max, "max_rank must reach chi_max");
        samples.push(elapsed);
        meta = (k, sketched, exact, max_rank, full_rank_sketched);
    }
    let (median_s, min_s, max_s) = stats(&mut samples);
    let (k, sketched_edges, exact_edges, max_rank, full_rank_sketched) = meta;

    sink.emit(&format!(
        "record=rsi_total backend=cuda device={:?} threads=1 dtype={} chi={chi_max} d={PHYS_DIM} \
         nodes={} k={k} sketched_edges={sketched_edges} exact_edges={exact_edges} \
         max_rank={max_rank} full_rank_sketched_edges={full_rank_sketched} \
         reps={} median_s={median_s:.6} min_s={min_s:.6} max_s={max_s:.6} \
         core_download_s={core_download_s:.6} core_download_bytes={core_bytes}",
        cuda.device_name(),
        T::DTYPE,
        config.nodes,
        config.reps,
    ))?;

    drop(inputs);
    if !config.skip_components {
        measure_cuda_sketch_split::<T>(&cuda, chi_max, k, config, sink)?;
    }

    Ok(())
}

/// Split the step-1 CUDA sketch contractions (`contract_axis_to_probe` and
/// `contract_axis_diag_probe`) into explicit host-to-device (`upload_cuda`),
/// kernel (`Session::einsum` + `synchronize`), and device-to-host (`download`)
/// times.
#[cfg(feature = "cuda")]
fn measure_cuda_sketch_split<T: BenchScalar>(
    cuda: &CudaExecutionContext,
    chi_max: usize,
    k: usize,
    config: &Config,
    sink: &mut Sink,
) -> Result<()> {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED_BASE + 77 + chi_max as u64);
    let scale_core = 1.0 / (chi_max as f64).sqrt();
    let core_data = (0..chi_max * PHYS_DIM * chi_max)
        .map(|_| T::sample(&mut rng, scale_core))
        .collect::<Vec<_>>();
    let down_data = (0..chi_max * k)
        .map(|_| T::sample(&mut rng, scale_core))
        .collect::<Vec<_>>();
    let env_data = (0..chi_max * PHYS_DIM * k)
        .map(|_| T::sample(&mut rng, 1.0))
        .collect::<Vec<_>>();
    let probe_data = (0..PHYS_DIM * k)
        .map(|_| T::sample(&mut rng, 1.0))
        .collect::<Vec<_>>();

    let mut tp_h2d = Vec::with_capacity(config.reps);
    let mut tp_kern = Vec::with_capacity(config.reps);
    let mut tp_d2h = Vec::with_capacity(config.reps);
    let mut dp_h2d = Vec::with_capacity(config.reps);
    let mut dp_kern = Vec::with_capacity(config.reps);
    let mut dp_d2h = Vec::with_capacity(config.reps);

    for iter in 0..(config.warmup + config.reps) {
        // 1. contract_axis_to_probe: (chi*d, chi) x (chi, k) -> (chi*d, k).
        let host_a =
            NativeTensor::from_vec_col_major(vec![chi_max * PHYS_DIM, chi_max], core_data.clone())?;
        let host_b = NativeTensor::from_vec_col_major(vec![chi_max, k], down_data.clone())?;
        cuda.synchronize()?;
        let t0 = Instant::now();
        let dev_a = cuda.upload_cuda(&host_a)?;
        let dev_b = cuda.upload_cuda(&host_b)?;
        cuda.synchronize()?;
        let h2d_1 = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let dev_out = cuda.with_session(|engine| {
            Session::new(engine).einsum(&[&dev_a, &dev_b], &[&[0, 1], &[1, 2]], &[0, 2])
        })??;
        cuda.synchronize()?;
        let kern_1 = t1.elapsed().as_secs_f64();

        let t2 = Instant::now();
        let host_out = cuda.download(&dev_out)?;
        cuda.synchronize()?;
        let d2h_1 = t2.elapsed().as_secs_f64();
        drop(black_box(host_out));

        // 2. contract_axis_diag_probe: (chi, d, k) x (d, k) -> (chi, k).
        let host_env =
            NativeTensor::from_vec_col_major(vec![chi_max, PHYS_DIM, k], env_data.clone())?;
        let host_probe = NativeTensor::from_vec_col_major(vec![PHYS_DIM, k], probe_data.clone())?;
        cuda.synchronize()?;
        let t3 = Instant::now();
        let dev_env = cuda.upload_cuda(&host_env)?;
        let dev_probe = cuda.upload_cuda(&host_probe)?;
        cuda.synchronize()?;
        let h2d_2 = t3.elapsed().as_secs_f64();

        let t4 = Instant::now();
        let dev_diag = cuda.with_session(|engine| {
            Session::new(engine).einsum(&[&dev_env, &dev_probe], &[&[0, 1, 2], &[1, 2]], &[0, 2])
        })??;
        cuda.synchronize()?;
        let kern_2 = t4.elapsed().as_secs_f64();

        let t5 = Instant::now();
        let host_diag = cuda.download(&dev_diag)?;
        cuda.synchronize()?;
        let d2h_2 = t5.elapsed().as_secs_f64();
        drop(black_box(host_diag));

        if iter >= config.warmup {
            tp_h2d.push(h2d_1);
            tp_kern.push(kern_1);
            tp_d2h.push(d2h_1);
            dp_h2d.push(h2d_2);
            dp_kern.push(kern_2);
            dp_d2h.push(d2h_2);
        }
    }

    let (tp_h2d_s, _, _) = stats(&mut tp_h2d);
    let (tp_kern_s, _, _) = stats(&mut tp_kern);
    let (tp_d2h_s, _, _) = stats(&mut tp_d2h);
    let (dp_h2d_s, _, _) = stats(&mut dp_h2d);
    let (dp_kern_s, _, _) = stats(&mut dp_kern);
    let (dp_d2h_s, _, _) = stats(&mut dp_d2h);
    let transfer_s = tp_h2d_s + tp_d2h_s + dp_h2d_s + dp_d2h_s;
    let kernel_s = tp_kern_s + dp_kern_s;
    let transfer_share = transfer_s / (transfer_s + kernel_s);

    sink.emit(&format!(
        "record=cuda_sketch_split dtype={} chi={chi_max} d={PHYS_DIM} k={k} reps={} \
         to_probe_h2d_s={tp_h2d_s:.6} to_probe_kernel_s={tp_kern_s:.6} to_probe_d2h_s={tp_d2h_s:.6} \
         diag_probe_h2d_s={dp_h2d_s:.6} diag_probe_kernel_s={dp_kern_s:.6} diag_probe_d2h_s={dp_d2h_s:.6} \
         transfer_s={transfer_s:.6} kernel_s={kernel_s:.6} transfer_share={transfer_share:.6}",
        T::DTYPE,
        config.reps,
    ))?;

    Ok(())
}

fn main() -> Result<()> {
    let config = parse_args()?;
    #[cfg(feature = "cuda")]
    if config.backend.runs_cuda() {
        set_default_cpu_threads(std::num::NonZeroUsize::new(1).expect("1 is nonzero"))
            .context("set default CPU threads to 1 for CUDA run")?;
    }

    let mut sink = Sink::new(config.output.as_deref())?;
    let chis_csv = config
        .chis
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let dtypes_csv = config
        .dtypes
        .iter()
        .map(|d| d.as_str())
        .collect::<Vec<_>>()
        .join(",");
    let threads_csv = config
        .threads
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");

    sink.emit(&format!(
        "record=config nodes={} d={PHYS_DIM} oversampling={} warmup={} reps={} \
         backend={} chis={chis_csv} dtypes={dtypes_csv} threads={threads_csv}",
        config.nodes,
        config.oversampling,
        config.warmup,
        config.reps,
        config.backend.as_str(),
    ))?;

    if config.backend.runs_cpu() {
        for &threads in &config.threads {
            for &dtype in &config.dtypes {
                for &chi in &config.chis {
                    match dtype {
                        ScalarKind::F64 => {
                            measure_cpu_cell::<f64>(chi, threads, &config, &mut sink)?
                        }
                        ScalarKind::C64 => {
                            measure_cpu_cell::<Complex64>(chi, threads, &config, &mut sink)?
                        }
                    }
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    if config.backend.runs_cuda() {
        for &dtype in &config.dtypes {
            for &chi in &config.chis {
                match dtype {
                    ScalarKind::F64 => measure_cuda_cell::<f64>(chi, &config, &mut sink)?,
                    ScalarKind::C64 => measure_cuda_cell::<Complex64>(chi, &config, &mut sink)?,
                }
            }
        }
    }

    Ok(())
}
