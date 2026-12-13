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
//! Records (one `key=value` line each, deterministic order: threads, dtype, chi):
//!
//! - `record=rsi_total`: end-to-end `hadamard_many_with_rng_in` wall time
//!   (median/min/max over `--reps`).
//! - `record=rsi_phases` (only with `--features treersi-phase-timing`): the same
//!   runs attributed to the phases of `tensor4all_treersi::phase_timing`
//!   (setup, sketch with its nested `to_probe` / `diag_probe`, exact,
//!   candidate, local matmul, Hadamard, row ID, gather, publish), the sketch
//!   and row-ID shares of the run, and the sum of the dense contraction phases
//!   (`sketch + exact + candidate + local_matmul`). These are the columns that
//!   decide #1158 step 2.
//! - `record=edge_components`: one representative full-size interior sketched
//!   edge's public primitives (`contract_axis_to_probe` GEMM, the
//!   `contract_axis_diag_probe` einsum and its readback, and the row
//!   interpolation) on the same shapes.
//! - `record=cuda_sketch_split` (CUDA build, `--backend cuda|both`): host-to-device
//!   (`upload_cuda`), kernel (`Session::einsum` + `synchronize`) and
//!   device-to-host (`download`) times of the two sketch contractions.
//!   Both CUDA records also carry the GPU driver and the SM / memory clocks
//!   of CUDA ordinal 0 read with `nvidia-smi` after the runs (`gpu_*`).
//!
//! Every record carries the measurement environment: host, CPU model, `nproc`
//! (CPUs in the affinity mask), governor, software boost flag, SMT state,
//! `cpuinfo_max_freq`, the `scaling_cur_freq` of the allowed CPUs sampled by a
//! background thread while the record's runs execute, the `rustc` on `PATH`,
//! the source commit and dirty flag, the build's features, and the exact
//! command line (each argument quoted as a record value). Values that cannot be read are printed as `unavailable`;
//! firmware settings (for example the BIOS CPB switch) are not readable from
//! sysfs and are not reported.
//!
//! Default run (full `#1753` CPU matrix: `chi = 256..=4096`, `f64` + `c64`,
//! 1 thread and all available cores, `--warmup 1 --reps 3`; no extra flags
//! required):
//! ```sh
//! cargo run --release -p tensor4all-benchmarks --example benchmark_treersi_sketch
//! ```
//!
//! Phase attribution (a separate, instrumented build; compare its `rsi_total`
//! with the default build's to state the instrumentation overhead):
//! ```sh
//! cargo run --release -p tensor4all-benchmarks --features treersi-phase-timing \
//!     --example benchmark_treersi_sketch -- --chis 4096 --warmup 1 --reps 3
//! ```
//!
//! Optional CUDA run (requires `--features cuda` and visible CUDA ordinal 0):
//! ```sh
//! cargo run --release -p tensor4all-benchmarks --features cuda \
//!     --example benchmark_treersi_sketch -- --backend cuda --chis 256,512,1024,2048,4096
//! ```
//!
//! `benchmarks/rust/treersi_sketch_tables.py` turns the records into the
//! Markdown tables of `benchmarks/results/2026-12-13-treersi-sketch-1753.md`.

use std::fs::OpenOptions;
use std::hint::black_box;
use std::io::{self, Write};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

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

#[cfg(feature = "treersi-phase-timing")]
use tensor4all_treersi::phase_timing::{self, Phase, PhaseTimings};

#[cfg(feature = "cuda")]
use tensor4all_core::CudaExecutionContext;
#[cfg(feature = "cuda")]
use tensor4all_tensorbackend::{explicit::Session, set_default_cpu_threads};

type Tree = TreeTN<IdxTensor, usize>;

const DEFAULT_NODES: usize = 28;
const PHYS_DIM: usize = 2;
const DEFAULT_OVERSAMPLING: usize = 5;
const DEFAULT_WARMUP: usize = 1;
const DEFAULT_REPS: usize = 3;
const DEFAULT_FREQ_INTERVAL_MS: u64 = 250;
const SEED_BASE: u64 = 1753_0000;
const RSI_RNG_SEED: u64 = 1753_9999;
const UNAVAILABLE: &str = "unavailable";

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
    append: bool,
    freq_interval: Duration,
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
            append: false,
            freq_interval: Duration::from_millis(DEFAULT_FREQ_INTERVAL_MS),
        }
    }
}

const USAGE: &str = "Usage: benchmark_treersi_sketch [--chis 256,512,1024,2048,4096] \
     [--dtypes f64,c64] [--threads 1,all] [--nodes 28] [--oversampling 5] \
     [--warmup 1] [--reps 3] [--backend cpu|cuda|both] [--skip-components] \
     [--output PATH] [--append] [--freq-interval-ms 250]";

/// Parses the command line (without the program name). `Ok(None)` is `--help`.
fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Option<Config>> {
    let mut config = Config::default();
    let mut args = args.into_iter();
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
            "--skip-components" => config.skip_components = true,
            "--output" => {
                let value = args.next().context("missing value for --output")?;
                config.output = Some(value);
            }
            "--append" => config.append = true,
            "--freq-interval-ms" => {
                let value = args
                    .next()
                    .context("missing value for --freq-interval-ms")?;
                let ms: u64 = value.parse().context("invalid --freq-interval-ms")?;
                ensure!(ms >= 1, "--freq-interval-ms must be at least 1");
                config.freq_interval = Duration::from_millis(ms);
            }
            "--help" | "-h" => return Ok(None),
            other => bail!("unknown argument {other:?}"),
        }
    }
    Ok(Some(config))
}

/// Record destination: stdout plus an optional file, or an in-memory buffer.
struct Sink {
    file: Option<std::fs::File>,
    to_stdout: bool,
    lines: Vec<String>,
}

impl Sink {
    /// Opens `path` truncated, or appended to with `append`.
    fn new(path: Option<&str>, append: bool) -> Result<Self> {
        let file = match path {
            Some(path) => {
                let mut options = OpenOptions::new();
                options.create(true);
                if append {
                    options.append(true);
                } else {
                    options.write(true).truncate(true);
                }
                Some(
                    options
                        .open(path)
                        .with_context(|| format!("open output path {path}"))?,
                )
            }
            None => None,
        };
        Ok(Self {
            file,
            to_stdout: true,
            lines: Vec::new(),
        })
    }

    #[cfg(test)]
    fn capture() -> Self {
        Self {
            file: None,
            to_stdout: false,
            lines: Vec::new(),
        }
    }

    fn emit(&mut self, line: &str) -> Result<()> {
        if self.to_stdout {
            let mut stdout = io::stdout().lock();
            writeln!(stdout, "{line}")?;
            stdout.flush()?;
        }
        if let Some(file) = &mut self.file {
            writeln!(file, "{line}")?;
            file.flush()?;
        }
        self.lines.push(line.to_owned());
        Ok(())
    }
}

/// Quotes a record value that contains whitespace, `"` or `=`.
fn quote(value: &str) -> String {
    if value.is_empty() {
        return "\"\"".to_owned();
    }
    if value
        .chars()
        .any(|c| c.is_whitespace() || c == '"' || c == '=')
    {
        format!("\"{}\"", value.replace('\\', "\\\\").replace('"', "\\\""))
    } else {
        value.to_owned()
    }
}

/// The command line with every argument quoted as a record value, so the
/// recorded `command=` can be split back into the original arguments.
fn command_line(args: impl IntoIterator<Item = String>) -> String {
    args.into_iter()
        .map(|arg| quote(&arg))
        .collect::<Vec<_>>()
        .join(" ")
}

fn read_trimmed(path: &str) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

fn command_stdout(program: &str, args: &[&str], dir: Option<&str>) -> Option<String> {
    let mut command = Command::new(program);
    command.args(args);
    if let Some(dir) = dir {
        command.current_dir(dir);
    }
    let output = command.output().ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

/// One value per CPU, collapsed to the common value or `mixed:` the distinct ones.
fn per_cpu_value(cpus: &[usize], file: &str) -> String {
    let mut values = cpus
        .iter()
        .filter_map(|cpu| read_trimmed(&format!("/sys/devices/system/cpu/cpu{cpu}/{file}")))
        .collect::<Vec<_>>();
    if values.is_empty() {
        return UNAVAILABLE.to_owned();
    }
    values.sort();
    values.dedup();
    if values.len() == 1 {
        values.remove(0)
    } else {
        format!("mixed:{}", values.join(","))
    }
}

/// Measurement environment, read once per process and printed with every record.
struct HostInfo {
    cpus: Vec<usize>,
    fields: String,
}

impl HostInfo {
    fn detect(command: &str) -> Self {
        let cpus = CpuBackend::allowed_cpus()
            .ok()
            .filter(|cpus| !cpus.is_empty())
            .unwrap_or_else(|| (0..detected_all_cores()).collect());
        let host = read_trimmed("/proc/sys/kernel/hostname")
            .or_else(|| command_stdout("hostname", &[], None))
            .unwrap_or_else(|| UNAVAILABLE.to_owned());
        let cpu_model = std::fs::read_to_string("/proc/cpuinfo")
            .ok()
            .and_then(|info| {
                info.lines()
                    .find(|line| line.starts_with("model name"))
                    .and_then(|line| line.split_once(':'))
                    .map(|(_, model)| model.trim().to_owned())
            })
            .unwrap_or_else(|| UNAVAILABLE.to_owned());
        let governor = per_cpu_value(&cpus, "cpufreq/scaling_governor");
        let max_khz = per_cpu_value(&cpus, "cpufreq/cpuinfo_max_freq");
        let boost = read_trimmed("/sys/devices/system/cpu/cpufreq/boost")
            .unwrap_or_else(|| UNAVAILABLE.to_owned());
        let smt_control = read_trimmed("/sys/devices/system/cpu/smt/control")
            .unwrap_or_else(|| UNAVAILABLE.to_owned());
        let smt_active = read_trimmed("/sys/devices/system/cpu/smt/active")
            .unwrap_or_else(|| UNAVAILABLE.to_owned());
        // The `rustc` that `cargo run` resolves: `$RUSTC`, `PATH`, then `$CARGO_HOME/bin`.
        let cargo_home_rustc = std::env::var("CARGO_HOME")
            .ok()
            .or_else(|| {
                std::env::var("HOME")
                    .ok()
                    .map(|home| format!("{home}/.cargo"))
            })
            .map(|home| format!("{home}/bin/rustc"));
        let rustc = std::env::var("RUSTC")
            .ok()
            .into_iter()
            .chain(["rustc".to_owned()])
            .chain(cargo_home_rustc)
            .find_map(|program| command_stdout(&program, &["-V"], None))
            .unwrap_or_else(|| UNAVAILABLE.to_owned());
        let source_dir = env!("CARGO_MANIFEST_DIR");
        let commit = command_stdout("git", &["rev-parse", "HEAD"], Some(source_dir))
            .unwrap_or_else(|| UNAVAILABLE.to_owned());
        let dirty = command_stdout(
            "git",
            &["status", "--porcelain", "--untracked-files=no"],
            Some(source_dir),
        )
        .map(|status| if status.is_empty() { "false" } else { "true" })
        .unwrap_or(UNAVAILABLE);
        let features = [
            (
                "treersi-phase-timing",
                cfg!(feature = "treersi-phase-timing"),
            ),
            ("cuda", cfg!(feature = "cuda")),
        ]
        .iter()
        .filter(|(_, on)| *on)
        .map(|(name, _)| *name)
        .collect::<Vec<_>>();
        let features = if features.is_empty() {
            "none".to_owned()
        } else {
            features.join(",")
        };
        let profile = if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        };
        let fields = format!(
            "host={} cpu_model={} nproc={} governor={} boost={} smt_control={} smt_active={} \
             cpuinfo_max_khz={} rustc={} commit={} dirty={dirty} profile={profile} \
             features={features} command={}",
            quote(&host),
            quote(&cpu_model),
            cpus.len(),
            quote(&governor),
            quote(&boost),
            quote(&smt_control),
            quote(&smt_active),
            quote(&max_khz),
            quote(&rustc),
            quote(&commit),
            quote(command),
        );
        Self { cpus, fields }
    }
}

/// `scaling_cur_freq` of the allowed CPUs, sampled by a background thread.
///
/// Each tick reads every allowed CPU. Idle cores report low frequencies, so
/// the record states both the range over all readings and the per-tick
/// maximum (the busiest core), which is the clock a 1-thread run executes at.
struct FreqSampler {
    stop: Arc<AtomicBool>,
    handle: JoinHandle<Vec<Vec<u64>>>,
}

fn read_cur_freqs(cpus: &[usize]) -> Vec<u64> {
    cpus.iter()
        .filter_map(|cpu| {
            read_trimmed(&format!(
                "/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq"
            ))
            .and_then(|value| value.parse::<u64>().ok())
        })
        .collect()
}

/// Formats sampled ticks as `freq_khz_*` record fields.
fn freq_fields(ticks: &[Vec<u64>]) -> String {
    let mut all = ticks.iter().flatten().copied().collect::<Vec<_>>();
    let mut busiest = ticks
        .iter()
        .filter_map(|tick| tick.iter().copied().max())
        .collect::<Vec<_>>();
    if all.is_empty() {
        return format!(
            "freq_khz_all_min={UNAVAILABLE} freq_khz_all_max={UNAVAILABLE} \
             freq_khz_busiest_min={UNAVAILABLE} freq_khz_busiest_median={UNAVAILABLE} \
             freq_khz_busiest_max={UNAVAILABLE} freq_ticks=0"
        );
    }
    all.sort_unstable();
    busiest.sort_unstable();
    format!(
        "freq_khz_all_min={} freq_khz_all_max={} freq_khz_busiest_min={} \
         freq_khz_busiest_median={} freq_khz_busiest_max={} freq_ticks={}",
        all[0],
        all[all.len() - 1],
        busiest[0],
        busiest[busiest.len() / 2],
        busiest[busiest.len() - 1],
        busiest.len()
    )
}

impl FreqSampler {
    fn start(cpus: &[usize], interval: Duration) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&stop);
        let cpus = cpus.to_vec();
        let handle = std::thread::spawn(move || {
            let mut ticks = Vec::new();
            loop {
                let tick = read_cur_freqs(&cpus);
                if !tick.is_empty() {
                    ticks.push(tick);
                }
                if flag.load(Ordering::Relaxed) {
                    break ticks;
                }
                std::thread::park_timeout(interval);
            }
        });
        Self { stop, handle }
    }

    /// Stops sampling and formats the `freq_khz_*` fields of the sampled window.
    fn finish(self) -> String {
        self.stop.store(true, Ordering::Relaxed);
        self.handle.thread().unpark();
        freq_fields(&self.handle.join().unwrap_or_default())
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

/// `(median, min, max)` of a non-empty sample.
fn stats(samples: &[f64]) -> (f64, f64, f64) {
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let min = sorted[0];
    let max = sorted[sorted.len() - 1];
    let mid = sorted.len() / 2;
    let median = if sorted.len().is_multiple_of(2) {
        0.5 * (sorted[mid - 1] + sorted[mid])
    } else {
        sorted[mid]
    };
    (median, min, max)
}

#[cfg(feature = "cuda")]
fn core_elements(tree: &Tree) -> Result<usize> {
    tree.node_indices()
        .into_iter()
        .map(|node| {
            let tensor = tree
                .tensor(node)
                .with_context(|| format!("missing tensor at node {node:?}"))?;
            Ok(tensor
                .indices()
                .iter()
                .map(IndexLike::dim)
                .product::<usize>())
        })
        .sum()
}

/// Structural facts of one run, checked against the workload's invariants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RunShape {
    k: usize,
    sketched_edges: usize,
    exact_edges: usize,
    max_rank: usize,
    full_rank_sketched_edges: usize,
}

fn run_shape<V>(diag: &tensor4all_treersi::TreeRsiDiagnostics<V>, chi_max: usize) -> RunShape {
    RunShape {
        k: diag.sketch_dim,
        sketched_edges: diag.edges.iter().filter(|e| !e.exact_columns).count(),
        exact_edges: diag.edges.iter().filter(|e| e.exact_columns).count(),
        max_rank: diag.max_rank(),
        full_rank_sketched_edges: diag
            .edges
            .iter()
            .filter(|e| !e.exact_columns && e.rank == chi_max)
            .count(),
    }
}

fn check_shape(shape: RunShape, expected_k: usize, chi_max: usize, nodes: usize) -> Result<()> {
    ensure!(
        shape.k == expected_k,
        "unexpected sketch_dim {}, expected {expected_k}",
        shape.k
    );
    ensure!(
        shape.sketched_edges > 0,
        "workload must exercise at least one sketched edge (nodes={nodes}, chi={chi_max}, k={})",
        shape.k
    );
    ensure!(
        shape.max_rank == chi_max,
        "workload max_rank {} did not reach chi_max {chi_max}",
        shape.max_rank
    );
    Ok(())
}

/// Per-rep phase attribution of the measured runs.
#[cfg(feature = "treersi-phase-timing")]
fn phase_record(
    prefix: &str,
    totals: &[f64],
    phases: &[PhaseTimings],
    tail: &str,
) -> Result<String> {
    ensure!(
        totals.len() == phases.len() && !totals.is_empty(),
        "one phase snapshot per measured run"
    );
    let median_of = |f: &dyn Fn(usize) -> f64| -> f64 {
        stats(&(0..totals.len()).map(f).collect::<Vec<_>>()).0
    };
    let dense = |i: usize| {
        [
            Phase::Sketch,
            Phase::Exact,
            Phase::Candidate,
            Phase::LocalMatMul,
        ]
        .iter()
        .map(|&p| phases[i].seconds(p))
        .sum::<f64>()
    };
    let mut line = format!("record=rsi_phases {prefix}");
    for phase in Phase::ALL {
        let median = median_of(&|i| phases[i].seconds(phase));
        line.push_str(&format!(
            " {}_s={median:.6} {}_calls={}",
            phase.name(),
            phase.name(),
            phases[0].calls(phase)
        ));
    }
    let sketch_pct = (0..totals.len())
        .map(|i| 100.0 * phases[i].seconds(Phase::Sketch) / totals[i])
        .collect::<Vec<_>>();
    let row_id_pct = (0..totals.len())
        .map(|i| 100.0 * phases[i].seconds(Phase::RowId) / totals[i])
        .collect::<Vec<_>>();
    let (sketch_med, sketch_min, sketch_max) = stats(&sketch_pct);
    let (row_med, row_min, row_max) = stats(&row_id_pct);
    let dense_s = median_of(&dense);
    let dense_pct = median_of(&|i| 100.0 * dense(i) / totals[i]);
    let other_s = median_of(&|i| totals[i] - phases[i].disjoint_seconds());
    line.push_str(&format!(
        " total_median_s={:.6} sketch_pct_median={sketch_med:.2} sketch_pct_min={sketch_min:.2} \
         sketch_pct_max={sketch_max:.2} row_id_pct_median={row_med:.2} row_id_pct_min={row_min:.2} \
         row_id_pct_max={row_max:.2} dense_contractions_s={dense_s:.6} \
         dense_contractions_pct={dense_pct:.2} unattributed_s={other_s:.6} {tail}",
        stats(totals).0,
    ));
    Ok(line)
}

fn measure_cpu_cell<T: BenchScalar>(
    chi_max: usize,
    threads: usize,
    config: &Config,
    host: &HostInfo,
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

    let run_once = || -> Result<(f64, RunShape)> {
        let mut rng = ChaCha8Rng::seed_from_u64(RSI_RNG_SEED);
        let start = Instant::now();
        let result = black_box(hadamard_many_with_rng_in::<T, _, _>(
            black_box(&inputs),
            &options,
            &mut rng,
            &context,
        ))?;
        let elapsed = start.elapsed().as_secs_f64();
        Ok((elapsed, run_shape(&result.diagnostics, chi_max)))
    };

    for _ in 0..config.warmup {
        let _ = run_once()?;
    }

    let sampler = FreqSampler::start(&host.cpus, config.freq_interval);
    let mut samples = Vec::with_capacity(config.reps);
    #[cfg(feature = "treersi-phase-timing")]
    let mut phases = Vec::with_capacity(config.reps);
    let mut shape = None;
    for _ in 0..config.reps {
        #[cfg(feature = "treersi-phase-timing")]
        phase_timing::reset();
        let (elapsed, run) = run_once()?;
        #[cfg(feature = "treersi-phase-timing")]
        phases.push(phase_timing::snapshot());
        check_shape(run, expected_k, chi_max, config.nodes)?;
        samples.push(elapsed);
        shape = Some(run);
    }
    let freq = sampler.finish();
    let shape = shape.context("at least one measured run")?;
    let (median_s, min_s, max_s) = stats(&samples);

    let cell = format!(
        "backend=cpu threads={threads} dtype={} chi={chi_max} d={PHYS_DIM} nodes={} k={} \
         warmup={} reps={}",
        T::DTYPE,
        config.nodes,
        shape.k,
        config.warmup,
        config.reps,
    );
    let tail = format!("{freq} {}", host.fields);
    sink.emit(&format!(
        "record=rsi_total {cell} sketched_edges={} exact_edges={} max_rank={} \
         full_rank_sketched_edges={} median_s={median_s:.6} min_s={min_s:.6} max_s={max_s:.6} \
         {tail}",
        shape.sketched_edges, shape.exact_edges, shape.max_rank, shape.full_rank_sketched_edges,
    ))?;
    #[cfg(feature = "treersi-phase-timing")]
    sink.emit(&phase_record(&cell, &samples, &phases, &tail)?)?;

    drop(inputs);
    if !config.skip_components {
        measure_cpu_edge_components::<T>(&cpu, chi_max, shape.k, threads, config, host, sink)?;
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
/// on CPU: the `contract_axis_to_probe` GEMM, the `contract_axis_diag_probe`
/// einsum and (separately) the readback of its result into a host buffer, and
/// the row interpolation. The row interpolation's pivot search is sequential;
/// its dense kernels run on the `threads`-thread session.
fn measure_cpu_edge_components<T: BenchScalar>(
    cpu: &CpuExecutionContext,
    chi_max: usize,
    k: usize,
    threads: usize,
    config: &Config,
    host: &HostInfo,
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

    // Row interpolation: (d * chi_max) x (d * k) matrix with rank cap `chi_max`.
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
    let mut einsum_samples = Vec::with_capacity(config.reps);
    let mut readback_samples = Vec::with_capacity(config.reps);
    let mut row_id_samples = Vec::with_capacity(config.reps);

    let total_iters = config.warmup + config.reps;
    let mut sampler = None;
    cpu.with_concrete_session(|session| -> Result<()> {
        for iter in 0..total_iters {
            if iter == config.warmup {
                sampler = Some(FreqSampler::start(&host.cpus, config.freq_interval));
            }
            let t0 = Instant::now();
            let env_out = black_box(session.mat_mul(&core_mat, &down_mat))?;
            let to_probe_s = t0.elapsed().as_secs_f64();
            drop(env_out);

            let env_read = col_major_read(&env_data, &env_dims)?;
            let probe_read = col_major_read(&probe_data, &probe_dims)?;
            let reads = [env_read, probe_read];
            let t1 = Instant::now();
            let contracted =
                black_box(session.einsum_reads(&reads, &[&[0, 1, 2], &[1, 2]], &[0, 2]))?;
            let einsum_s = t1.elapsed().as_secs_f64();
            let t2 = Instant::now();
            let diag_out = black_box(T::into_dense_values_from_native_col_major(contracted))?;
            let readback_s = t2.elapsed().as_secs_f64();
            drop(diag_out);

            let local_mat = Matrix::try_from_col_major_vec(rows, cols, local_template.clone())?;
            let t3 = Instant::now();
            let id = black_box(matrix_luci_row_interpolation_owned_on_session(
                local_mat,
                Some(rrlu_opts.clone()),
                session,
            ))?;
            let row_id_s = t3.elapsed().as_secs_f64();
            ensure!(
                id.rows.len() == chi_max,
                "standalone row-ID rank {} did not reach {chi_max}",
                id.rows.len()
            );

            if iter >= config.warmup {
                to_probe_samples.push(to_probe_s);
                einsum_samples.push(einsum_s);
                readback_samples.push(readback_s);
                row_id_samples.push(row_id_s);
            }
        }
        Ok(())
    })??;
    let freq = sampler.context("frequency sampler started")?.finish();

    let (to_probe, _, _) = stats(&to_probe_samples);
    let (einsum, _, _) = stats(&einsum_samples);
    let (readback, _, _) = stats(&readback_samples);
    let (row_id, row_id_min, row_id_max) = stats(&row_id_samples);
    let sketch_edge_s = to_probe + einsum + readback;

    sink.emit(&format!(
        "record=edge_components backend=cpu threads={threads} dtype={} chi={chi_max} \
         d={PHYS_DIM} k={k} warmup={} reps={} to_probe_s={to_probe:.6} \
         diag_probe_einsum_s={einsum:.6} diag_probe_readback_s={readback:.6} \
         sketch_edge_s={sketch_edge_s:.6} row_id_s={row_id:.6} row_id_min_s={row_id_min:.6} \
         row_id_max_s={row_id_max:.6} {freq} {}",
        T::DTYPE,
        config.warmup,
        config.reps,
        host.fields,
    ))?;

    Ok(())
}

/// GPU driver and clocks of CUDA ordinal 0, read with `nvidia-smi` right after
/// the record's runs (`gpu_*` record fields; `unavailable` when unreadable).
///
/// Ordinal 0 is the first entry of `CUDA_VISIBLE_DEVICES` when it is set.
#[cfg(feature = "cuda")]
fn gpu_fields() -> String {
    let id = std::env::var("CUDA_VISIBLE_DEVICES")
        .ok()
        .and_then(|list| list.split(',').next().map(|s| s.trim().to_owned()))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "0".to_owned());
    let query = command_stdout(
        "nvidia-smi",
        &[
            &format!("--id={id}"),
            "--query-gpu=driver_version,clocks.sm,clocks.max.sm,clocks.mem",
            "--format=csv,noheader,nounits",
        ],
        None,
    );
    let values = query
        .as_deref()
        .map(|line| line.split(',').map(str::trim).collect::<Vec<_>>())
        .filter(|values| values.len() == 4)
        .unwrap_or_else(|| vec![UNAVAILABLE; 4]);
    format!(
        "gpu_driver={} gpu_sm_clock_mhz={} gpu_sm_max_clock_mhz={} gpu_mem_clock_mhz={}",
        quote(values[0]),
        quote(values[1]),
        quote(values[2]),
        quote(values[3]),
    )
}

#[cfg(feature = "cuda")]
fn measure_cuda_cell<T: BenchScalar>(
    chi_max: usize,
    config: &Config,
    host: &HostInfo,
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

    let core_bytes = (core_elements(&inputs[0])? + core_elements(&inputs[1])?) * T::element_bytes();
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
    let (core_download_s, _, _) = stats(&download_samples);

    let run_once = || -> Result<(f64, RunShape)> {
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
        Ok((elapsed, run_shape(&result.diagnostics, chi_max)))
    };

    for _ in 0..config.warmup {
        let _ = run_once()?;
    }
    let sampler = FreqSampler::start(&host.cpus, config.freq_interval);
    let mut samples = Vec::with_capacity(config.reps);
    let mut shape = None;
    for _ in 0..config.reps {
        let (elapsed, run) = run_once()?;
        check_shape(run, expected_k, chi_max, config.nodes)?;
        samples.push(elapsed);
        shape = Some(run);
    }
    let freq = sampler.finish();
    let gpu = gpu_fields();
    let shape = shape.context("at least one measured run")?;
    let (median_s, min_s, max_s) = stats(&samples);

    sink.emit(&format!(
        "record=rsi_total backend=cuda device={} threads=1 dtype={} chi={chi_max} d={PHYS_DIM} \
         nodes={} k={} warmup={} reps={} sketched_edges={} exact_edges={} max_rank={} \
         full_rank_sketched_edges={} median_s={median_s:.6} min_s={min_s:.6} max_s={max_s:.6} \
         core_download_s={core_download_s:.6} core_download_bytes={core_bytes} {gpu} {freq} {}",
        quote(cuda.device_name()),
        T::DTYPE,
        config.nodes,
        shape.k,
        config.warmup,
        config.reps,
        shape.sketched_edges,
        shape.exact_edges,
        shape.max_rank,
        shape.full_rank_sketched_edges,
        host.fields,
    ))?;

    drop(inputs);
    if !config.skip_components {
        measure_cuda_sketch_split::<T>(&cuda, chi_max, shape.k, config, host, sink)?;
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
    host: &HostInfo,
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

    let mut sampler = None;
    for iter in 0..(config.warmup + config.reps) {
        if iter == config.warmup {
            sampler = Some(FreqSampler::start(&host.cpus, config.freq_interval));
        }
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

    let freq = sampler.context("frequency sampler started")?.finish();
    let gpu = gpu_fields();
    let (tp_h2d_s, _, _) = stats(&tp_h2d);
    let (tp_kern_s, _, _) = stats(&tp_kern);
    let (tp_d2h_s, _, _) = stats(&tp_d2h);
    let (dp_h2d_s, _, _) = stats(&dp_h2d);
    let (dp_kern_s, _, _) = stats(&dp_kern);
    let (dp_d2h_s, _, _) = stats(&dp_d2h);
    let transfer_s = tp_h2d_s + tp_d2h_s + dp_h2d_s + dp_d2h_s;
    let kernel_s = tp_kern_s + dp_kern_s;
    let transfer_share = transfer_s / (transfer_s + kernel_s);

    sink.emit(&format!(
        "record=cuda_sketch_split dtype={} chi={chi_max} d={PHYS_DIM} k={k} warmup={} reps={} \
         to_probe_h2d_s={tp_h2d_s:.6} to_probe_kernel_s={tp_kern_s:.6} to_probe_d2h_s={tp_d2h_s:.6} \
         diag_probe_h2d_s={dp_h2d_s:.6} diag_probe_kernel_s={dp_kern_s:.6} diag_probe_d2h_s={dp_d2h_s:.6} \
         transfer_s={transfer_s:.6} kernel_s={kernel_s:.6} transfer_share={transfer_share:.6} \
         {gpu} {freq} {}",
        T::DTYPE,
        config.warmup,
        config.reps,
        host.fields,
    ))?;

    Ok(())
}

/// Runs the configured matrix, emitting every record into `sink`.
fn run(config: &Config, host: &HostInfo, sink: &mut Sink) -> Result<()> {
    let join = |values: Vec<String>| values.join(",");
    sink.emit(&format!(
        "record=config nodes={} d={PHYS_DIM} oversampling={} warmup={} reps={} backend={} \
         chis={} dtypes={} threads={} {}",
        config.nodes,
        config.oversampling,
        config.warmup,
        config.reps,
        config.backend.as_str(),
        join(config.chis.iter().map(usize::to_string).collect()),
        join(
            config
                .dtypes
                .iter()
                .map(|d| d.as_str().to_owned())
                .collect()
        ),
        join(config.threads.iter().map(usize::to_string).collect()),
        host.fields,
    ))?;

    if config.backend.runs_cpu() {
        for &threads in &config.threads {
            for &dtype in &config.dtypes {
                for &chi in &config.chis {
                    match dtype {
                        ScalarKind::F64 => {
                            measure_cpu_cell::<f64>(chi, threads, config, host, sink)?
                        }
                        ScalarKind::C64 => {
                            measure_cpu_cell::<Complex64>(chi, threads, config, host, sink)?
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
                    ScalarKind::F64 => measure_cuda_cell::<f64>(chi, config, host, sink)?,
                    ScalarKind::C64 => measure_cuda_cell::<Complex64>(chi, config, host, sink)?,
                }
            }
        }
    }

    Ok(())
}

fn main() -> Result<()> {
    let Some(config) = parse_args(std::env::args().skip(1))? else {
        println!("{USAGE}");
        return Ok(());
    };
    #[cfg(feature = "cuda")]
    if config.backend.runs_cuda() {
        set_default_cpu_threads(std::num::NonZeroUsize::MIN)
            .context("set default CPU threads to 1 for CUDA run")?;
    }
    let command = command_line(std::env::args());
    let host = HostInfo::detect(&command);
    let mut sink = Sink::new(config.output.as_deref(), config.append)?;
    run(&config, &host, &mut sink)
}

#[cfg(test)]
#[path = "benchmark_treersi_sketch/tests.rs"]
mod tests;
