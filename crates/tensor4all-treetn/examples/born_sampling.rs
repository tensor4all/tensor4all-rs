//! Sample a two-site tensor train with known probabilities, or measure
//! preparation and drawing on synthetic chains with `--measure`.

use std::hint::black_box;
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use tensor4all_core::{ColMajorArray, DynIndex, IdxTensor};
use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
use tensor4all_treetn::{BornSampler, TreeTN};

fn main() -> anyhow::Result<()> {
    let mut cpu = CpuBackend::with_threads(1)?;
    let mut session = Session::new(cpu.engine_mut());
    match std::env::args().nth(1).as_deref() {
        None => sample_two_sites(&mut session),
        Some("--measure") => measure(&mut session),
        Some(arg) => bail!("expected --measure or no arguments, got {arg}"),
    }
}

fn sample_two_sites(session: &mut Session<'_>) -> anyhow::Result<()> {
    let first = ColMajorArray::new(vec![2.0, 0.0, 0.0, 1.0], vec![1, 2, 2])?;
    let second = ColMajorArray::new(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2, 1])?;
    let (chain, sites) = TreeTN::from_chain_cores(vec![first, second])?;
    let sampler = BornSampler::<f64>::prepare(&chain, &sites, session)?;
    let mut rng = ChaCha8Rng::seed_from_u64(39);
    let draws = sampler.sample_batched(32, &mut rng)?;
    for draw in &draws {
        let probability: f64 = match draw.indices.as_slice() {
            [0, 0] => 0.8,
            [1, 1] => 0.2,
            indices => bail!("unexpected draw {indices:?}"),
        };
        ensure!((draw.log_probability - probability.ln()).abs() < 1e-12);
    }
    let draw = draws.first().context("expected a draw")?;
    println!(
        "{:?}, log probability {:.12}",
        draw.indices, draw.log_probability
    );
    Ok(())
}

fn synthetic_chain(
    sites: usize,
    site_dim: usize,
    rank: usize,
) -> anyhow::Result<(TreeTN<IdxTensor, usize>, Vec<DynIndex>)> {
    let mut rng = ChaCha8Rng::seed_from_u64(721);
    let mut cores = Vec::with_capacity(sites);
    for site in 0..sites {
        let left = if site == 0 { 1 } else { rank };
        let right = if site + 1 == sites { 1 } else { rank };
        let values = (0..left * site_dim * right)
            .map(|_| rng.random_range(-1.0_f64..1.0))
            .collect();
        cores.push(ColMajorArray::new(values, vec![left, site_dim, right])?);
    }
    Ok(TreeTN::from_chain_cores(cores)?)
}

fn measure(session: &mut Session<'_>) -> anyhow::Result<()> {
    const SITES: usize = 12;
    const REPEATS: usize = 5;
    println!("sites,site_dim,input_bond_rank,batch,prepare_us,draw_batch_us,draw_us_per_sample");
    for site_dim in [2, 8] {
        for rank in [4, 16] {
            let (chain, sites) = synthetic_chain(SITES, site_dim, rank)?;
            let sampler = BornSampler::<f64>::prepare(&chain, &sites, session)?;
            let mut prepare = [Duration::ZERO; REPEATS];
            for elapsed in &mut prepare {
                let start = Instant::now();
                let prepared = BornSampler::<f64>::prepare(&chain, &sites, session)?;
                *elapsed = start.elapsed();
                black_box(prepared);
            }
            prepare.sort_unstable();
            let prepare_us = prepare[REPEATS / 2].as_secs_f64() * 1e6;

            for batch in [128, 4096] {
                draw_batch(&sampler, batch, site_dim, 0)?;
                let mut draw = [Duration::ZERO; REPEATS];
                for (rep, elapsed) in draw.iter_mut().enumerate() {
                    *elapsed = draw_batch(&sampler, batch, site_dim, (rep + 1) as u64)?;
                }
                draw.sort_unstable();
                let draw_us = draw[REPEATS / 2].as_secs_f64() * 1e6;
                println!(
                    "{SITES},{site_dim},{rank},{batch},{prepare_us:.3},{draw_us:.3},{:.3}",
                    draw_us / batch as f64
                );
            }
        }
    }
    Ok(())
}

fn draw_batch(
    sampler: &BornSampler<f64>,
    count: usize,
    site_dim: usize,
    seed: u64,
) -> anyhow::Result<Duration> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let start = Instant::now();
    let draws = sampler.sample_batched(count, &mut rng)?;
    let elapsed = start.elapsed();
    ensure!(draws.len() == count);
    ensure!(draws.iter().all(|draw| {
        draw.log_probability.is_finite()
            && draw.log_probability <= 0.0
            && draw.indices.iter().all(|&index| index < site_dim)
    }));
    Ok(elapsed)
}
