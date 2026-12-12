//! Adaptive SRC scaling benchmark for measuring incremental-QR growth copy share
//! (tensor4all-rs#1752, decides #696).
//!
//! Exercises adaptive-mode SRC across target sketch widths `W` on two MPO-MPS
//! topologies. Each width `W` draws its own deterministic random MPO-MPS
//! instance (seeded with `1752_0001 + W` for `chain` and `1752_0002 + W` for
//! `tree`) because the input bond dimensions are a function of `W`, so a single
//! seed cannot express the same operator/state at every width; width-to-width
//! ratios therefore mix random-data variation with rank growth. Within each
//! width `W`, adaptive-mode SRC grows from `min_rank = 2` in steps of
//! `rank_increment = 3` (the default `SrcOptions` adaptive schedule) up to `W`:
//!
//! - `chain` (`src_chain.rs`): 22-site `d = 2` open chain rooted at endpoint `S00`,
//!   with `mpo_bond = 8` and `mps_bond = W / 8` (capped at each cut's exact
//!   Hilbert-space dimension `d^min(j, N - j)`).
//! - `tree` (`src_tree.rs`): 15-node `d = 4` complete binary tree rooted at `N00`
//!   with heterogeneous bond widths (leaves `2 x 2 = 4`, level-2 `4 x 6 = 24`,
//!   root edges `8 x (W / 8) = W`, giving `row_dim = 4 * 24 * 24 = 2304` at `N01`/`N02`).
//!
//! Run from a clean checkout (single thread, release build, baseline target):
//!   RAYON_NUM_THREADS=1 BLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
//!   OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
//!     cargo run --release -p tensor4all-benchmarks --example benchmark_src_copy_share
//!
//! Full width sweep including 1024 (omitted from the default to keep the
//! default run time short; ~50–60 s with warmup=1, reps=1 vs ~10 s for 64..=512):
//!   RAYON_NUM_THREADS=1 BLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
//!   OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
//!     cargo run --release -p tensor4all-benchmarks --example benchmark_src_copy_share \
//!     -- --widths 64,128,256,512,1024
//!
//! Optional arguments:
//!   --path chain|tree|all          (default: all)
//!   --widths 64,128,256,512        (default: 64,128,256,512)
//!   --dtype f64|c64|both           (default: f64)
//!   --reps <n>                     (default: 1)
//!   --warmup <n>                   (default: 1)
//!   --rank-increment <k>           (default: 3)
//!   --rtol <tol>                   (default: 1e-12)
//!   --include-fixed-tree           (also time fixed-rank rooted-tree SRC, which uses `EnvironmentCache::batch`)

use std::hint::black_box;
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use num_complex::Complex64;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use tensor4all_core::{DynIndex, IdxTensor, IndexLike};
use tensor4all_treetn::contraction::{contract_src_with_rng, ContractionOptions, SrcOptions};
use tensor4all_treetn::TreeTN;

type Network = TreeTN<IdxTensor, String>;

const CHAIN_SITES: usize = 22;
const CHAIN_PHYS_DIM: usize = 2;
const TREE_NODES: usize = 15;
const TREE_PHYS_DIM: usize = 4;
const ROOT_MPO_BOND: usize = 8;
const SRC_SEED: u64 = 1752;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PathSelection {
    Chain,
    Tree,
    All,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DtypeSelection {
    F64,
    C64,
    Both,
}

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

struct Config {
    path: PathSelection,
    widths: Vec<usize>,
    dtype: DtypeSelection,
    reps: usize,
    warmup: usize,
    rank_increment: usize,
    rtol: f64,
    include_fixed_tree: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            path: PathSelection::All,
            widths: vec![64, 128, 256, 512],
            dtype: DtypeSelection::F64,
            reps: 1,
            warmup: 1,
            rank_increment: 3,
            rtol: 1.0e-12,
            include_fixed_tree: false,
        }
    }
}

fn parse_args() -> Result<Config> {
    let mut config = Config::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--path" => {
                let value = args.next().context("missing value for --path")?;
                config.path = match value.as_str() {
                    "chain" => PathSelection::Chain,
                    "tree" => PathSelection::Tree,
                    "all" => PathSelection::All,
                    _ => bail!("invalid --path {value:?}; expected chain, tree, or all"),
                };
            }
            "--widths" => {
                let value = args.next().context("missing value for --widths")?;
                config.widths = value
                    .split(',')
                    .map(|part| {
                        part.trim()
                            .parse::<usize>()
                            .with_context(|| format!("invalid width {part:?}"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                ensure!(!config.widths.is_empty(), "--widths must not be empty");
            }
            "--dtype" => {
                let value = args.next().context("missing value for --dtype")?;
                config.dtype = match value.as_str() {
                    "f64" => DtypeSelection::F64,
                    "c64" => DtypeSelection::C64,
                    "both" => DtypeSelection::Both,
                    _ => bail!("invalid --dtype {value:?}; expected f64, c64, or both"),
                };
            }
            "--reps" => {
                let value = args.next().context("missing value for --reps")?;
                config.reps = value.parse().context("invalid --reps")?;
                ensure!(config.reps >= 1, "--reps must be at least 1");
            }
            "--warmup" => {
                let value = args.next().context("missing value for --warmup")?;
                config.warmup = value.parse().context("invalid --warmup")?;
            }
            "--rank-increment" => {
                let value = args.next().context("missing value for --rank-increment")?;
                config.rank_increment = value.parse().context("invalid --rank-increment")?;
                ensure!(
                    config.rank_increment >= 1,
                    "--rank-increment must be at least 1"
                );
            }
            "--rtol" => {
                let value = args.next().context("missing value for --rtol")?;
                config.rtol = value.parse().context("invalid --rtol")?;
                ensure!(
                    config.rtol.is_finite() && config.rtol >= 0.0,
                    "--rtol must be finite and non-negative"
                );
            }
            "--include-fixed-tree" => {
                config.include_fixed_tree = true;
            }
            "--help" | "-h" => {
                println!(
                    "Usage: benchmark_src_copy_share [--path chain|tree|all] [--widths 64,128,256,512] \
                     [--dtype f64|c64|both] [--reps N] [--warmup N] [--rank-increment K] [--rtol TOL] \
                     [--include-fixed-tree]"
                );
                std::process::exit(0);
            }
            other => bail!("unknown argument {other:?}"),
        }
    }
    for &width in &config.widths {
        ensure!(
            width >= ROOT_MPO_BOND && width.is_multiple_of(ROOT_MPO_BOND),
            "width {width} must be a positive multiple of {ROOT_MPO_BOND}"
        );
        ensure!(
            width <= 1024,
            "width {width} exceeds workload maximum 1024 (tree root_mps_bond = W/8 <= 128 <= 4*6*6 = 144 and row_dim = 2304; chain central cut cap 2^11 = 2048)"
        );
    }
    Ok(config)
}

fn random_scaled_tensor(
    indices: Vec<DynIndex>,
    scale: f64,
    dtype: ScalarKind,
    rng: &mut StdRng,
) -> Result<IdxTensor> {
    let elements = indices
        .iter()
        .map(IndexLike::dim)
        .try_fold(1usize, |acc, dim| acc.checked_mul(dim))
        .context("tensor element count overflow")?;
    let tensor = match dtype {
        ScalarKind::F64 => {
            let data = (0..elements)
                .map(|_| rng.random_range(-1.0_f64..1.0_f64) * scale)
                .collect::<Vec<_>>();
            IdxTensor::from_dense(indices, data)?
        }
        ScalarKind::C64 => {
            let cscale = scale / 2.0_f64.sqrt();
            let data = (0..elements)
                .map(|_| {
                    Complex64::new(
                        rng.random_range(-1.0_f64..1.0_f64) * cscale,
                        rng.random_range(-1.0_f64..1.0_f64) * cscale,
                    )
                })
                .collect::<Vec<_>>();
            IdxTensor::from_dense(indices, data)?
        }
    };
    Ok(tensor)
}

fn sat_pow(base: usize, exp: usize) -> usize {
    let mut acc = 1usize;
    for _ in 0..exp {
        acc = acc.saturating_mul(base);
    }
    acc
}

fn make_chain_mpo_mps(
    target_width: usize,
    dtype: ScalarKind,
    seed: u64,
) -> Result<(Network, Network, String)> {
    let mpo_bond = ROOT_MPO_BOND;
    let mps_bond = target_width / mpo_bond;
    let mut rng = StdRng::seed_from_u64(seed);

    let inputs = (0..CHAIN_SITES)
        .map(|_| DynIndex::new_dyn(CHAIN_PHYS_DIM))
        .collect::<Vec<_>>();
    let outputs = (0..CHAIN_SITES)
        .map(|_| DynIndex::new_dyn(CHAIN_PHYS_DIM))
        .collect::<Vec<_>>();
    let operator_bonds = (0..CHAIN_SITES - 1)
        .map(|edge| {
            let side = (edge + 1).min(CHAIN_SITES - 1 - edge);
            let dim = mpo_bond.min(sat_pow(CHAIN_PHYS_DIM * CHAIN_PHYS_DIM, side));
            DynIndex::new_dyn(dim)
        })
        .collect::<Vec<_>>();
    let state_bonds = (0..CHAIN_SITES - 1)
        .map(|edge| {
            let side = (edge + 1).min(CHAIN_SITES - 1 - edge);
            let dim = mps_bond.min(sat_pow(CHAIN_PHYS_DIM, side));
            DynIndex::new_dyn(dim)
        })
        .collect::<Vec<_>>();

    let mut operator_tensors = Vec::with_capacity(CHAIN_SITES);
    let mut state_tensors = Vec::with_capacity(CHAIN_SITES);
    for site in 0..CHAIN_SITES {
        let mut op_inds = Vec::with_capacity(4);
        if site > 0 {
            op_inds.push(operator_bonds[site - 1].clone());
        }
        op_inds.push(inputs[site].clone());
        op_inds.push(outputs[site].clone());
        if site + 1 < CHAIN_SITES {
            op_inds.push(operator_bonds[site].clone());
        }
        let op_in_dim = if site > 0 {
            operator_bonds[site - 1].dim() * CHAIN_PHYS_DIM
        } else {
            CHAIN_PHYS_DIM
        };
        operator_tensors.push(random_scaled_tensor(
            op_inds,
            (3.0 / op_in_dim as f64).sqrt(),
            dtype,
            &mut rng,
        )?);

        let mut st_inds = Vec::with_capacity(3);
        if site > 0 {
            st_inds.push(state_bonds[site - 1].clone());
        }
        st_inds.push(inputs[site].clone());
        if site + 1 < CHAIN_SITES {
            st_inds.push(state_bonds[site].clone());
        }
        let st_in_dim = if site > 0 {
            state_bonds[site - 1].dim() * CHAIN_PHYS_DIM
        } else {
            CHAIN_PHYS_DIM
        };
        state_tensors.push(random_scaled_tensor(
            st_inds,
            (3.0 / st_in_dim as f64).sqrt(),
            dtype,
            &mut rng,
        )?);
    }

    let names = (0..CHAIN_SITES)
        .map(|site| format!("S{site:02}"))
        .collect::<Vec<_>>();
    let center = names[0].clone();
    Ok((
        Network::from_tensors(operator_tensors, names.clone())?,
        Network::from_tensors(state_tensors, names)?,
        center,
    ))
}

fn make_tree_mpo_mps(
    target_width: usize,
    dtype: ScalarKind,
    seed: u64,
) -> Result<(Network, Network, String)> {
    let root_mps_bond = target_width / ROOT_MPO_BOND;
    let mut rng = StdRng::seed_from_u64(seed);

    let inputs = (0..TREE_NODES)
        .map(|_| DynIndex::new_dyn(TREE_PHYS_DIM))
        .collect::<Vec<_>>();
    let outputs = (0..TREE_NODES)
        .map(|_| DynIndex::new_dyn(TREE_PHYS_DIM))
        .collect::<Vec<_>>();

    // Complete 15-node binary tree (d = 4):
    //   nodes 1..=2  connect to root 0  -> mpo=8, mps=W/8 (cut=W; at N01/N02,
    //                                      state child-space is 4*6*6 = 144 >= W/8 = 128
    //                                      and contracted row_dim is 4*24*24 = 2304 >= W)
    //   nodes 3..=6  connect to level-1 -> mpo=4, mps=6   (cut=24)
    //   nodes 7..=14 connect to level-2 -> mpo=2, mps=2   (cut=4)
    let mut op_bonds = Vec::with_capacity(TREE_NODES - 1);
    let mut st_bonds = Vec::with_capacity(TREE_NODES - 1);
    for child in 1..TREE_NODES {
        let (mpo_d, mps_d) = match child {
            1..=2 => (ROOT_MPO_BOND, root_mps_bond),
            3..=6 => (4, 6),
            _ => (2, 2),
        };
        op_bonds.push(DynIndex::new_dyn(mpo_d));
        st_bonds.push(DynIndex::new_dyn(mps_d));
    }

    let mut operator_tensors = Vec::with_capacity(TREE_NODES);
    let mut state_tensors = Vec::with_capacity(TREE_NODES);
    for node in 0..TREE_NODES {
        let mut op_inds = vec![inputs[node].clone(), outputs[node].clone()];
        let mut st_inds = vec![inputs[node].clone()];
        if node > 0 {
            op_inds.push(op_bonds[node - 1].clone());
            st_inds.push(st_bonds[node - 1].clone());
        }
        for child in [2 * node + 1, 2 * node + 2] {
            if child < TREE_NODES {
                op_inds.push(op_bonds[child - 1].clone());
                st_inds.push(st_bonds[child - 1].clone());
            }
        }
        let mut op_child_prod = TREE_PHYS_DIM;
        let mut st_child_prod = TREE_PHYS_DIM;
        for child in [2 * node + 1, 2 * node + 2] {
            if child < TREE_NODES {
                op_child_prod *= op_bonds[child - 1].dim();
                st_child_prod *= st_bonds[child - 1].dim();
            }
        }
        operator_tensors.push(random_scaled_tensor(
            op_inds,
            (3.0 / op_child_prod as f64).sqrt(),
            dtype,
            &mut rng,
        )?);
        state_tensors.push(random_scaled_tensor(
            st_inds,
            (3.0 / st_child_prod as f64).sqrt(),
            dtype,
            &mut rng,
        )?);
    }

    let names = (0..TREE_NODES)
        .map(|node| format!("N{node:02}"))
        .collect::<Vec<_>>();
    let center = names[0].clone();
    Ok((
        Network::from_tensors(operator_tensors, names.clone())?,
        Network::from_tensors(state_tensors, names)?,
        center,
    ))
}

/// Returns `(effective_max_bond, bonds_at_max)` across all unique edges of `network`:
/// the network-wide maximum bond dimension and how many cuts attain that maximum.
fn bond_summary(network: &Network) -> (usize, usize) {
    let mut seen = std::collections::HashSet::new();
    let mut max_bond = 0usize;
    let mut bonds_at_max = 0usize;
    for node in network.node_indices() {
        for (edge, _) in network.edges_for_node(node) {
            if !seen.insert(edge) {
                continue;
            }
            if let Some(dim) = network.bond_index(edge).map(IndexLike::dim) {
                if dim > max_bond {
                    max_bond = dim;
                    bonds_at_max = 1;
                } else if dim == max_bond {
                    bonds_at_max += 1;
                }
            }
        }
    }
    (max_bond, bonds_at_max)
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        0.5 * (sorted[mid - 1] + sorted[mid])
    } else {
        sorted[mid]
    }
}

struct RunCase<'a> {
    path_label: &'a str,
    mode_label: &'a str,
    dtype: ScalarKind,
    target_width: usize,
    operator: &'a Network,
    state: &'a Network,
    center: &'a str,
    options: &'a ContractionOptions,
    warmup: usize,
    reps: usize,
}

fn run_one(case: &RunCase<'_>) -> Result<()> {
    for _ in 0..case.warmup {
        let mut rng = ChaCha8Rng::seed_from_u64(SRC_SEED);
        let result = contract_src_with_rng(
            case.operator,
            case.state,
            &case.center.to_string(),
            case.options.clone(),
            &mut rng,
        )?;
        black_box(result);
    }

    let mut samples = Vec::with_capacity(case.reps);
    let mut last_result = None;
    for _ in 0..case.reps {
        let mut rng = ChaCha8Rng::seed_from_u64(SRC_SEED);
        let start = Instant::now();
        let result = contract_src_with_rng(
            case.operator,
            case.state,
            &case.center.to_string(),
            case.options.clone(),
            &mut rng,
        )?;
        let elapsed = start.elapsed().as_secs_f64();
        samples.push(elapsed);
        last_result = Some(result);
    }
    let result = last_result.context("missing timed result")?;
    let (effective_max_bond, bonds_at_max) = bond_summary(&result);
    // This assertion pins only the network maximum bond dimension (`effective_max_bond == W`),
    // not every cut (e.g., only 3 of 21 chain cuts reach W = 1024 because cuts are capped by
    // the exact Hilbert-space dimension and by adaptive rank convergence); `bonds_at_max` shows
    // how many cuts reach W.
    ensure!(
        effective_max_bond == case.target_width,
        "{}/{}/{}: expected final sketch width {}, got {effective_max_bond}",
        case.path_label,
        case.mode_label,
        case.dtype.as_str(),
        case.target_width
    );

    let med = median(&samples);
    let min_s = samples
        .iter()
        .copied()
        .min_by(f64::total_cmp)
        .context("missing timing sample")?;
    let max_s = samples
        .iter()
        .copied()
        .max_by(f64::total_cmp)
        .context("missing timing sample")?;
    println!(
        "record=src_bench path={} mode={} dtype={} width={} \
         effective_max_bond={effective_max_bond} bonds_at_max={bonds_at_max} \
         reps={} median_s={med:.6} min_s={min_s:.6} max_s={max_s:.6}",
        case.path_label,
        case.mode_label,
        case.dtype.as_str(),
        case.target_width,
        case.reps
    );
    Ok(())
}

fn main() -> Result<()> {
    let config = parse_args()?;
    let dtypes = match config.dtype {
        DtypeSelection::F64 => vec![ScalarKind::F64],
        DtypeSelection::C64 => vec![ScalarKind::C64],
        DtypeSelection::Both => vec![ScalarKind::F64, ScalarKind::C64],
    };

    println!(
        "record=config chain_sites={CHAIN_SITES} chain_d={CHAIN_PHYS_DIM} \
         tree_nodes={TREE_NODES} tree_d={TREE_PHYS_DIM} root_mpo_bond={ROOT_MPO_BOND} \
         min_rank=2 rank_increment={} rtol={:.3e} warmup={} reps={}",
        config.rank_increment, config.rtol, config.warmup, config.reps
    );

    for &dtype in &dtypes {
        for &width in &config.widths {
            // `contract_src_with_rng` ignores `SrcOptions::seed` and consumes the supplied stream;
            // determinism comes from the per-rep `ChaCha8Rng::seed_from_u64(SRC_SEED)` in `run_one`.
            let adaptive_options = ContractionOptions::src()
                .with_max_bond_dim(width)
                .with_src_options(
                    SrcOptions::adaptive(config.rtol, width)
                        .with_min_rank(2)
                        .with_rank_increment(config.rank_increment)
                        .with_final_svd(false),
                );

            if matches!(config.path, PathSelection::Chain | PathSelection::All) {
                let (op, st, center) = make_chain_mpo_mps(width, dtype, 1752_0001 + width as u64)?;
                run_one(&RunCase {
                    path_label: "chain",
                    mode_label: "adaptive",
                    dtype,
                    target_width: width,
                    operator: &op,
                    state: &st,
                    center: &center,
                    options: &adaptive_options,
                    warmup: config.warmup,
                    reps: config.reps,
                })?;
            }

            if matches!(config.path, PathSelection::Tree | PathSelection::All) {
                let (op, st, center) = make_tree_mpo_mps(width, dtype, 1752_0002 + width as u64)?;
                run_one(&RunCase {
                    path_label: "tree",
                    mode_label: "adaptive",
                    dtype,
                    target_width: width,
                    operator: &op,
                    state: &st,
                    center: &center,
                    options: &adaptive_options,
                    warmup: config.warmup,
                    reps: config.reps,
                })?;
                if config.include_fixed_tree {
                    let fixed_options = ContractionOptions::src()
                        .with_max_bond_dim(width)
                        .with_src_options(SrcOptions::fixed().with_final_svd(false));
                    run_one(&RunCase {
                        path_label: "tree",
                        mode_label: "fixed",
                        dtype,
                        target_width: width,
                        operator: &op,
                        state: &st,
                        center: &center,
                        options: &fixed_options,
                        warmup: config.warmup,
                        reps: config.reps,
                    })?;
                }
            }
        }
    }
    Ok(())
}
