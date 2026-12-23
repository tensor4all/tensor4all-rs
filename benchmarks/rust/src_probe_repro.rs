//! Minimal case for SRC stopping too early: the identity MPO applied to a
//! uniform product state plus a few localized spikes. The exact result is the
//! input, so the error is known. `PROBE_KIND=1` uses probes of fixed length.
use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_treetn::{
    contraction::{contract, ContractionOptions, SrcOptions},
    TreeTN,
};

type Train = TreeTN<IdxTensor, usize>;

/// Chain from cores given as `value(left, site, right)`, bond `rank`.
fn chain(
    sites: &[Vec<DynIndex>],
    rank: usize,
    value: impl Fn(usize, usize, usize, usize) -> f64,
) -> anyhow::Result<Train> {
    let n = sites.len();
    let bonds: Vec<DynIndex> = (1..n).map(|_| DynIndex::new_dyn(rank)).collect();
    let mut tensors = Vec::new();
    for site in 0..n {
        let left = site.checked_sub(1).map(|b| bonds[b].clone());
        let right = bonds.get(site).cloned();
        let (l, r) = (
            left.as_ref().map_or(1, |_| rank),
            right.as_ref().map_or(1, |_| rank),
        );
        let d = 1 << sites[site].len();
        let mut data = Vec::new();
        for b in 0..r {
            for s in 0..d {
                for a in 0..l {
                    data.push(value(site, a, s, b));
                }
            }
        }
        let indices = left.into_iter().chain(sites[site].clone()).chain(right);
        tensors.push(IdxTensor::from_dense(indices.collect(), data)?);
    }
    Ok(TreeTN::from_tensors(tensors, (0..n).collect())?)
}

fn main() -> anyhow::Result<()> {
    let kind = std::env::var("PROBE_KIND").map_or(Ok(0), |k| k.parse())?;
    tensor4all_tensorbackend::explicit::PROBE_KIND
        .store(kind, std::sync::atomic::Ordering::Relaxed);
    const SPIKES: usize = 8;
    const SEEDS: u64 = 40;
    for n in [9usize, 18, 27, 36] {
        let input: Vec<DynIndex> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
        let output: Vec<DynIndex> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
        // Term 0 is uniform with norm 1; term j > 0 is a spike of height 0.1 at a
        // scattered grid point.
        let bit = |j: usize, site: usize| {
            ((j as u64)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .rotate_left(17)
                >> site) as usize
                & 1
        };
        let state = chain(
            &input.iter().map(|i| vec![i.clone()]).collect::<Vec<_>>(),
            SPIKES + 1,
            |site, a, s, b| {
                let term = if site == 0 { b } else { a };
                if site > 0 && site + 1 < n && a != b {
                    return 0.0;
                }
                let height = if site == 0 && term > 0 { 0.1 } else { 1.0 };
                match term {
                    0 => 0.5f64.sqrt(),
                    j if bit(j, site) == s => height,
                    _ => 0.0,
                }
            },
        )?;
        let pairs: Vec<Vec<DynIndex>> = input
            .iter()
            .zip(&output)
            .map(|(i, o)| vec![i.clone(), o.clone()])
            .collect();
        let identity = chain(&pairs, 1, |_, _, s, _| f64::from(s == 0 || s == 3))?;
        let norm2 = state.clone().norm_squared()?;
        for min_rank in [2usize, 4] {
            let mut errors = Vec::new();
            for seed in 0..SEEDS {
                let mut src = SrcOptions::adaptive(1e-3, 64);
                src.seed = seed;
                src.min_rank = min_rank;
                let options = ContractionOptions::src()
                    .with_max_bond_dim(64)
                    .with_src_options(src);
                let result = contract(&state, &identity, &0, options)?;
                // SRC projects orthogonally, so the lost norm is the error.
                let lost = norm2 - result.clone().norm_squared()?;
                errors.push((lost.max(0.0) / norm2).sqrt());
            }
            errors.sort_by(f64::total_cmp);
            let bad = errors.iter().filter(|e| **e > 1e-2).count();
            println!(
                "sites {n:2} min_rank {min_rank}: error > 10 rtol for {bad}/{SEEDS} seeds, median {:.1e}, largest {:.1e}",
                errors[errors.len() / 2], errors[errors.len() - 1]
            );
        }
    }
    Ok(())
}
