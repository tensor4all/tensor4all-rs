// Time structured (diagonal / copy-tensor) IdxTensor contractions and print a
// bitwise digest of every result (tensor4all-rs#1380, PR 2).
//
// The harness uses only the public `IdxTensor` contraction API, so the same
// source builds against the baseline and the candidate commit. A before/after
// comparison is valid only when every case reports the same `digest`: the
// digest is an FNV-1a hash of the bits of the dense column-major result, taken
// outside the timed region.
//
// Run:
//   RAYON_NUM_THREADS=1 cargo run -p tensor4all-benchmarks --example benchmark_structured_contraction --release
//
// Optional args: `<samples>` (default 15). Each sample times enough calls to
// last at least 2 ms; the reported statistic is the median time per call.

use std::hint::black_box;
use std::time::Instant;

use anyhow::{bail, Result};
use num_complex::Complex64;
use rand::rngs::StdRng;
use rand::SeedableRng;
use tensor4all_core::{contract, AnyScalar, DynIndex, IdxTensor, IndexLike};

const MIN_SAMPLE_SECONDS: f64 = 2.0e-3;
const WARMUP_CALLS: usize = 20;

struct Case {
    name: &'static str,
    operands: Vec<IdxTensor>,
}

fn fnv1a(bits: impl IntoIterator<Item = u64>) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for word in bits {
        for byte in word.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash
}

fn digest(result: &IdxTensor) -> Result<(String, u64)> {
    if result.is_complex() {
        let values = result.to_vec::<Complex64>()?;
        let bits = values
            .iter()
            .flat_map(|value| [value.re.to_bits(), value.im.to_bits()]);
        Ok(("c64".to_owned(), fnv1a(bits)))
    } else {
        let values = result.to_vec::<f64>()?;
        Ok((
            "f64".to_owned(),
            fnv1a(values.iter().map(|value| value.to_bits())),
        ))
    }
}

fn run(operands: &[&IdxTensor]) -> Result<IdxTensor> {
    Ok(contract(operands)?)
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        0.5 * (values[mid - 1] + values[mid])
    } else {
        values[mid]
    }
}

fn diag_f64(rng: &mut StdRng, indices: Vec<DynIndex>) -> Result<IdxTensor> {
    let dim = indices[0].dim();
    let values = IdxTensor::random::<f64, _>(rng, vec![DynIndex::new_dyn(dim)])?.to_vec::<f64>()?;
    Ok(IdxTensor::from_diag(indices, values)?)
}

fn cases() -> Result<Vec<Case>> {
    let mut rng = StdRng::seed_from_u64(0x1380_0002);
    let mut cases = Vec::new();

    // Diagonal relabel: diag(i,k) * A(k,j). Elementwise payload product, no sum.
    {
        let (n, m) = (256, 256);
        let (i, k, j) = (
            DynIndex::new_dyn(n),
            DynIndex::new_dyn(n),
            DynIndex::new_dyn(m),
        );
        let d = diag_f64(&mut rng, vec![i, k.clone()])?;
        let a = IdxTensor::random::<f64, _>(&mut rng, vec![k, j])?;
        cases.push(Case {
            name: "diag_relabel_f64_256x256",
            operands: vec![d, a],
        });
    }
    // Trace through a delta: A(i,j) * delta(i,j). Diagonal extraction + a sum.
    for &(name, n) in &[("delta_trace_f64_512", 512), ("delta_trace_f64_64", 64)] {
        let (i, j) = (DynIndex::new_dyn(n), DynIndex::new_dyn(n));
        let a = IdxTensor::random::<f64, _>(&mut rng, vec![i.clone(), j.clone()])?;
        let delta = IdxTensor::diagonal(&i, &j)?;
        cases.push(Case {
            name,
            operands: vec![a, delta],
        });
    }
    // Weighted trace with mixed dtypes: A(i,j) c64 * w(i,j) diag f64.
    {
        let n = 512;
        let (i, j) = (DynIndex::new_dyn(n), DynIndex::new_dyn(n));
        let a = IdxTensor::random::<Complex64, _>(&mut rng, vec![i.clone(), j.clone()])?;
        let w = diag_f64(&mut rng, vec![i, j])?;
        cases.push(Case {
            name: "weighted_trace_c64xf64_512",
            operands: vec![a, w],
        });
    }
    // Copy tensor contracted into a dense site tensor: copy(s,s1,s2) * T(s,a,b).
    {
        let (d, chi) = (16, 32);
        let s = DynIndex::new_dyn(d);
        let (s1, s2) = (DynIndex::new_dyn(d), DynIndex::new_dyn(d));
        let (a, b) = (DynIndex::new_dyn(chi), DynIndex::new_dyn(chi));
        let copy = IdxTensor::copy_tensor(vec![s.clone(), s1, s2], AnyScalar::new_real(1.0))?;
        let t = IdxTensor::random::<f64, _>(&mut rng, vec![s, a, b])?;
        cases.push(Case {
            name: "copy3_site_f64_16x32x32",
            operands: vec![copy, t],
        });
    }
    // Singular-value sandwich: U(a,k) * S(k,l) * V(l,b), n-ary, contains a sum.
    for &(name, chi, complex) in &[
        ("usv_f64_128", 128, false),
        ("usv_c64xf64_128", 128, true),
        ("usv_f64_32", 32, false),
    ] {
        let (a, k, l, b) = (
            DynIndex::new_dyn(chi),
            DynIndex::new_dyn(chi),
            DynIndex::new_dyn(chi),
            DynIndex::new_dyn(chi),
        );
        let s = diag_f64(&mut rng, vec![k.clone(), l.clone()])?;
        let (u, v) = if complex {
            (
                IdxTensor::random::<Complex64, _>(&mut rng, vec![a, k])?,
                IdxTensor::random::<Complex64, _>(&mut rng, vec![l, b])?,
            )
        } else {
            (
                IdxTensor::random::<f64, _>(&mut rng, vec![a, k])?,
                IdxTensor::random::<f64, _>(&mut rng, vec![l, b])?,
            )
        };
        cases.push(Case {
            name,
            operands: vec![u, s, v],
        });
    }
    // Diagonal times diagonal with one shared leg: stays diagonal.
    {
        let n = 1024;
        let (i, k, j) = (
            DynIndex::new_dyn(n),
            DynIndex::new_dyn(n),
            DynIndex::new_dyn(n),
        );
        let a = diag_f64(&mut rng, vec![i, k.clone()])?;
        let b = diag_f64(&mut rng, vec![k, j])?;
        cases.push(Case {
            name: "diag_diag_f64_1024",
            operands: vec![a, b],
        });
    }
    // Same-ID indices that differ by prime level stay distinct legs:
    // delta(i, i') * A(i', j) relabels i' to i without merging i and i'.
    {
        let n = 256;
        let i = DynIndex::new_dyn(n);
        let ip = i.prime();
        let j = DynIndex::new_dyn(n);
        let delta = IdxTensor::diagonal(&i, &ip)?;
        let a = IdxTensor::random::<Complex64, _>(&mut rng, vec![ip, j])?;
        cases.push(Case {
            name: "prime_relabel_c64_256",
            operands: vec![delta, a],
        });
    }
    Ok(cases)
}

fn main() -> Result<()> {
    let samples = std::env::args()
        .nth(1)
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(15);
    if samples == 0 {
        bail!("samples must be greater than zero");
    }

    for case in cases()? {
        let refs = case.operands.iter().collect::<Vec<_>>();
        let result = run(&refs)?;
        let (dtype, digest) = digest(&result)?;
        let dims = result
            .indices()
            .iter()
            .map(|index| index.dim())
            .collect::<Vec<_>>();

        for _ in 0..WARMUP_CALLS {
            black_box(run(black_box(&refs))?);
        }
        let started = Instant::now();
        let mut calls = 0usize;
        while started.elapsed().as_secs_f64() < MIN_SAMPLE_SECONDS {
            black_box(run(black_box(&refs))?);
            calls += 1;
        }
        let calls = calls.max(1);

        let mut per_call = Vec::with_capacity(samples);
        for _ in 0..samples {
            let started = Instant::now();
            for _ in 0..calls {
                black_box(run(black_box(&refs))?);
            }
            per_call.push(started.elapsed().as_secs_f64() / calls as f64);
        }
        let min = per_call.iter().copied().fold(f64::INFINITY, f64::min);
        let max = per_call.iter().copied().fold(0.0, f64::max);
        let median = median(&mut per_call);
        println!(
            "{{\"case\":\"{}\",\"dtype\":\"{dtype}\",\"result_dims\":{dims:?},\"digest\":\"{digest:016x}\",\"calls_per_sample\":{calls},\"samples\":{samples},\"median_us\":{:.3},\"min_us\":{:.3},\"max_us\":{:.3}}}",
            case.name,
            median * 1.0e6,
            min * 1.0e6,
            max * 1.0e6,
        );
    }
    Ok(())
}
