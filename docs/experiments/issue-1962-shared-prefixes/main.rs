//! Batch evaluation of a random TreeTN at many points: TreeTNCachedEvaluator against a whole-batch reference.
//!
//! Usage: shared_prefixes <threads> <reps> [topology ...]   (topologies: comb, binary, hub, spread16, spread64;
//! default the first two)
//! Environment: BATCH_CHIS, BATCH_NS, BATCH_ARMS (comma-separated lists).
//! Every node carries one site of dimension 2, except the branch node of spread<d>, whose site has dimension d. Bonds: min(chi, 2^min(sites on either side)).
//! Points: N uniform random pairs (left, right) from two pools of min(ceil(2 sqrt N), 2^sites) distinct uniform random
//! half-assignments, the halves being the two sides of one edge (comb: tooth 0 | the rest; binary: left subtree | the rest).
//! Arms, interleaved per rep: `cand` = evaluate_candidates_typed(left pool, right pool, Pairs) (the API given the
//! structure), `ref` = reference::evaluate on the flat points, `flat` = evaluate_batched_typed on the flat points
//! (N <= 1e5 only); `flat_b<k>` = the same with max_batch_points = k; `cand_wide`, `flat_wide` = the same with max_batch_points = usize::MAX (one internal batch);
//! `ref_fixed` = the reference with the children folded in a fixed order; `ref_noshare` = the reference (per-batch
//! order kept) folding each child once per full assignment of the node instead of once per distinct prefix. A fresh evaluator per run (cold caches). One live line per run, a summary line per configuration.

mod reference;

use num_complex::Complex64 as C;
use reference::Node;
use std::io::Write;
use std::num::NonZeroUsize;
use std::time::Instant;
use tensor4all_core::{ColMajorArrayRef, DynIndex, IdxTensor};
use tensor4all_treetn::{
    CachedEvaluatorOptions, CandidateEntries, CandidateSide, EvaluationHint, TreeTN, TreeTNCachedEvaluator,
};

/// Values of the arms agree to this fraction of max |f|: the sums run in another order.
const TOLERANCE: f64 = 1e-10;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

/// Sites on each chain of spread<d>.
const SPREAD_CHAIN: usize = 10;

/// Root 0, the branch node 1 below it, and two chains of `length` sites below that.
fn two_chains(length: usize) -> Vec<Option<usize>> {
    (0..2 + 2 * length)
        .map(|v| match v {
            0 => None,
            1 => Some(0),
            _ if (v - 2) % length == 0 => Some(1),
            _ => Some(v - 1),
        })
        .collect()
}

/// Site dimension of the branch node 1 of spread<d>.
fn spread_dimension(topology: &str) -> Option<usize> {
    topology.strip_prefix("spread")?.parse().ok()
}

/// Parent of every node (None at the root), node = site.
fn topology(name: &str) -> (Vec<Option<usize>>, usize, usize) {
    match name {
        // 3 teeth of 10 sites; tooth i = nodes 10 i (top) .. 10 i + 9 (leaf); tops 0 and 20 hang from top 10, the root.
        "comb" => {
            let parent = (0..30)
                .map(|v| match (v / 10, v % 10) {
                    (1, 0) => None,
                    (_, 0) => Some(10),
                    _ => Some(v - 1),
                })
                .collect();
            (parent, 10, 0) // root, cut edge (0, root)
        }
        // complete binary tree of depth 4 (31 nodes), children of v are 2v+1, 2v+2.
        "binary" => ((0..31).map(|v| (v > 0).then(|| (v - 1) / 2)).collect(), 0, 1),
        // hub 1 below the root 0, with two chains of 14 sites; read at the root.
        "hub" => (two_chains(14), 0, 1),
        // the same with chains of 10 sites and a site of dimension 16 or 64 on the branch node.
        "spread16" | "spread64" => (two_chains(SPREAD_CHAIN), 0, 1),
        _ => panic!("unknown topology {name}"),
    }
}

fn subtree_sites(parent: &[Option<usize>], v: usize) -> Vec<usize> {
    (0..parent.len())
        .filter(|&u| std::iter::successors(Some(u), |&w| parent[w]).any(|w| w == v))
        .collect()
}

fn log(line: String) {
    let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    let rss = std::fs::read_to_string("/proc/self/status")
        .unwrap_or_default()
        .lines()
        .find(|l| l.starts_with("VmHWM"))
        .map(|l| l.split_whitespace().nth(1).unwrap_or("0").parse::<u64>().unwrap_or(0) / 1024)
        .unwrap_or(0);
    println!(
        "{line} peak_rss_mib {rss} load1 {}",
        load.split_whitespace().next().unwrap_or("?")
    );
    std::io::stdout().flush().ok();
}

/// The evaluator's options with every point of a call in one internal batch (default: at most 256).
fn wide() -> CachedEvaluatorOptions<usize> {
    CachedEvaluatorOptions {
        max_batch_points: Some(usize::MAX),
        ..Default::default()
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn run(topo: &str, chi: usize, n: usize, threads: usize, reps: usize) -> anyhow::Result<()> {
    let (parent, root, cut) = topology(topo);
    let n_sites = parent.len();
    let mut rng = Rng(0x5eed ^ (chi as u64) << 8 ^ n as u64);
    let size = |v: usize| subtree_sites(&parent, v).len();
    let bond = |v: usize| chi.min(1 << size(v).min(n_sites - size(v)).min(20));
    let children: Vec<Vec<usize>> = (0..n_sites)
        .map(|v| (0..n_sites).filter(|&c| parent[c] == Some(v)).collect())
        .collect();
    let bond_index: Vec<DynIndex> = (0..n_sites)
        .map(|v| DynIndex::new_dyn(if v == root { 1 } else { bond(v) }))
        .collect();
    let spread = spread_dimension(topo);
    let site_dim = |v: usize| spread.filter(|_| v == 1).unwrap_or(2);
    let site_index: Vec<DynIndex> = (0..n_sites).map(|v| DynIndex::new_dyn(site_dim(v))).collect();
    let nodes: Vec<Node> = (0..n_sites)
        .map(|v| {
            let parent_dim = if v == root { 1 } else { bond(v) };
            let fan_in: usize = children[v].iter().map(|&c| bond(c)).product::<usize>() * site_dim(v);
            let scale = 1.0 / (fan_in as f64).sqrt();
            let len = parent_dim * fan_in;
            let data = (0..len).map(|_| C::new(rng.unit(), rng.unit()) * scale).collect();
            Node {
                site: v,
                site_dim: site_dim(v),
                parent_dim,
                children: children[v].clone(),
                data,
            }
        })
        .collect();
    let tensors = nodes
        .iter()
        .enumerate()
        .map(|(v, node)| {
            let mut indices: Vec<DynIndex> = (v != root).then(|| bond_index[v].clone()).into_iter().collect();
            indices.extend(node.children.iter().rev().map(|&c| bond_index[c].clone()));
            indices.push(site_index[v].clone());
            Ok(IdxTensor::from_dense(indices, node.data.clone())?)
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let tree = TreeTN::from_tensors(tensors, (0..n_sites).collect())?;
    let mut postorder = Vec::new();
    let mut stack = vec![(root, false)];
    while let Some((v, done)) = stack.pop() {
        if done {
            postorder.push(v);
        } else {
            stack.push((v, true));
            stack.extend(children[v].iter().map(|&c| (c, false)));
        }
    }

    // Two pools of distinct half-assignments and N random pairs.
    let left_sites = subtree_sites(&parent, cut);
    let right_sites: Vec<usize> = (0..n_sites).filter(|s| !left_sites.contains(s)).collect();
    let pool = |sites: &[usize], rng: &mut Rng| {
        let want = ((2.0 * (n as f64).sqrt()).ceil() as usize).min(1 << sites.len().min(30));
        let mut seen = std::collections::HashSet::new();
        std::iter::repeat_with(|| (0..sites.len()).map(|_| rng.below(2)).collect::<Vec<usize>>())
            .filter(|c| seen.insert(c.clone()))
            .take(want)
            .collect::<Vec<_>>()
    };
    let (left_pool, right_pool) = (pool(&left_sites, &mut rng), pool(&right_sites, &mut rng));
    let pairs: Vec<(usize, usize)> = (0..n)
        .map(|_| (rng.below(left_pool.len()), rng.below(right_pool.len())))
        .collect();
    let mut points = vec![0usize; n * n_sites];
    for (point, &(i, j)) in points.chunks_exact_mut(n_sites).zip(&pairs) {
        left_sites.iter().zip(&left_pool[i]).for_each(|(&s, &x)| point[s] = x);
        right_sites.iter().zip(&right_pool[j]).for_each(|(&s, &x)| point[s] = x);
    }
    // hub: distinct chain-1 and distinct chain-2 assignments at every point, so no two points share a prefix.
    if topo == "hub" {
        anyhow::ensure!(n <= 1 << 14, "hub holds at most 2^14 points without a shared prefix");
        for (i, point) in points.chunks_exact_mut(n_sites).enumerate() {
            let scrambled = (i * 5077 + 11) % (1 << 14);
            point[..2].fill(0);
            (0..14).for_each(|b| {
                point[2 + b] = scrambled >> b & 1;
                point[16 + b] = i >> b & 1;
            });
        }
    }
    // spread<d>: consecutive points take the branch values 0, 1, .., d - 1 in turn, so a batch of at most d points has
    // one point per value; points with the same value have distinct chain-1 assignments, so none share a prefix.
    if let Some(d) = spread {
        let assignments = 1 << SPREAD_CHAIN;
        anyhow::ensure!(
            n.div_ceil(d) <= assignments,
            "spread{d} holds at most {} points",
            d * assignments
        );
        for (i, point) in points.chunks_exact_mut(n_sites).enumerate() {
            let chain1 = (i / d * 331 + i % d * 17) % assignments;
            let chain2 = (i * 597 + 11) % assignments;
            point[0] = 0;
            point[1] = i % d;
            (0..SPREAD_CHAIN).for_each(|b| {
                point[2 + b] = chain1 >> b & 1;
                point[2 + SPREAD_CHAIN + b] = chain2 >> b & 1;
            });
        }
    }
    let center = (topo == "hub" || spread.is_some()).then_some(root);
    let bonds: Vec<usize> = (0..n_sites).filter(|&v| v != root).map(bond).collect();
    log(format!(
        "config {topo} chi {chi} N {n} threads {threads} sites {n_sites} max_bond {} pools {}x{}",
        bonds.iter().max().unwrap_or(&1),
        left_pool.len(),
        right_pool.len()
    ));

    let arms: &[&str] = if n <= 100_000 {
        &[
            "cand",
            "ref",
            "cand_wide",
            "ref_fixed",
            "ref_noshare",
            "flat",
            "flat_wide",
            "flat_b4",
            "flat_b16",
            "flat_b64",
            "flat_b256",
            "flat_b1024",
            "flat_b4096",
            "flat_b16384",
            "flat_b65536",
        ]
    } else {
        &["cand", "ref", "cand_wide", "ref_fixed", "ref_noshare"]
    };
    let wanted = std::env::var("BATCH_ARMS").ok();
    let arms: Vec<&str> = arms
        .iter()
        .copied()
        .filter(|a| wanted.as_ref().is_none_or(|w| w.split(',').any(|x| x == *a)))
        .collect();
    let mut times: Vec<Vec<f64>> = vec![Vec::new(); arms.len()];
    let mut values: Vec<Vec<C>> = vec![Vec::new(); arms.len()];
    for rep in 0..reps {
        let order: Vec<usize> = if rep % 2 == 0 {
            (0..arms.len()).collect()
        } else {
            (0..arms.len()).rev().collect()
        };
        for a in order {
            let start = Instant::now();
            let result = match arms[a] {
                "cand" => {
                    let mut ev =
                        TreeTNCachedEvaluator::new(&tree, &site_index, CachedEvaluatorOptions::<usize>::default())?;
                    ev.evaluate_candidates_typed::<C>(
                        CandidateSide {
                            sites: &left_sites,
                            candidates: &left_pool,
                        },
                        CandidateSide {
                            sites: &right_sites,
                            candidates: &right_pool,
                        },
                        CandidateEntries::Pairs(&pairs),
                    )?
                }
                "ref" => reference::evaluate(&nodes, &postorder, &points, n_sites, true, true)?,
                "ref_noshare" => reference::evaluate(&nodes, &postorder, &points, n_sites, true, false)?,
                "ref_fixed" => reference::evaluate(&nodes, &postorder, &points, n_sites, false, true)?,
                "cand_wide" => {
                    let mut ev = TreeTNCachedEvaluator::new(&tree, &site_index, wide())?;
                    ev.evaluate_candidates_typed::<C>(
                        CandidateSide {
                            sites: &left_sites,
                            candidates: &left_pool,
                        },
                        CandidateSide {
                            sites: &right_sites,
                            candidates: &right_pool,
                        },
                        CandidateEntries::Pairs(&pairs),
                    )?
                }
                arm if arm.starts_with("flat_b") => {
                    let max_batch_points = Some(arm["flat_b".len()..].parse()?);
                    let options = CachedEvaluatorOptions { center, max_batch_points, ..Default::default() };
                    let mut ev = TreeTNCachedEvaluator::new(&tree, &site_index, options)?;
                    let shape = [n_sites, n];
                    let flat = ColMajorArrayRef::new(&points, &shape)?;
                    ev.evaluate_batched_typed::<C>(flat, EvaluationHint::default())?
                }
                "flat_wide" => {
                    let mut ev = TreeTNCachedEvaluator::new(&tree, &site_index, CachedEvaluatorOptions { center, ..wide() })?;
                    let shape = [n_sites, n];
                    let flat = ColMajorArrayRef::new(&points, &shape)?;
                    ev.evaluate_batched_typed::<C>(flat, EvaluationHint::default())?
                }
                _ => {
                    let mut ev =
                        TreeTNCachedEvaluator::new(&tree, &site_index, CachedEvaluatorOptions { center, ..Default::default() })?;
                    let shape = [n_sites, n];
                    let flat = ColMajorArrayRef::new(&points, &shape)?;
                    ev.evaluate_batched_typed::<C>(flat, EvaluationHint::default())?
                }
            };
            let wall = start.elapsed().as_secs_f64();
            log(format!(
                "  {topo} chi {chi} N {n} threads {threads} rep {rep} {} wall {wall:.6} s us_per_pt {:.3}",
                arms[a],
                wall / n as f64 * 1e6
            ));
            times[a].push(wall);
            values[a] = result;
        }
    }
    let scale = values[0].iter().map(|v| v.norm()).fold(0.0, f64::max);
    let worst = values[1..]
        .iter()
        .map(|other| {
            other
                .iter()
                .zip(&values[0])
                .map(|(x, y)| (x - y).norm())
                .fold(0.0, f64::max)
                / scale
        })
        .fold(0.0, f64::max);
    let medians: Vec<f64> = times.into_iter().map(median).collect();
    let line = arms
        .iter()
        .zip(&medians)
        .map(|(a, t)| format!("{a} {t:.6}"))
        .collect::<Vec<_>>()
        .join(" ");
    log(format!(
        "SUMMARY {topo} chi {chi} N {n} threads {threads} median_s {line} cand/ref {:.2} max_rel_diff {worst:.2e} {}",
        medians[0] / medians[medians.len().min(2) - 1],
        if worst <= TOLERANCE { "OK" } else { "MISMATCH" }
    ));
    anyhow::ensure!(
        worst <= TOLERANCE,
        "arms disagree: {worst:.2e} of max|f| > {TOLERANCE:.0e}"
    );
    Ok(())
}

/// A list from an environment variable (comma-separated), else the default.
fn list(var: &str, default: &[usize]) -> Vec<usize> {
    std::env::var(var).map_or_else(
        |_| default.to_vec(),
        |v| v.split(',').filter_map(|x| x.parse().ok()).collect(),
    )
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let threads: usize = args.get(1).map_or(Ok(1), |a| a.parse())?;
    let reps: usize = args.get(2).map_or(Ok(3), |a| a.parse())?;
    let topologies: Vec<&str> = if args.len() > 3 {
        args[3..].iter().map(String::as_str).collect()
    } else {
        vec!["comb", "binary"]
    };
    tensor4all_tensorbackend::set_default_cpu_threads(
        NonZeroUsize::new(threads).ok_or_else(|| anyhow::anyhow!("threads >= 1"))?,
    )
    .map_err(|_| anyhow::anyhow!("backend threads already set"))?;
    for topo in topologies {
        for &chi in &list("BATCH_CHIS", &[16, 64, 128]) {
            for &n in &list("BATCH_NS", &[100_000, 1_000_000]) {
                run(topo, chi, n, threads, reps)?;
            }
        }
    }
    Ok(())
}
