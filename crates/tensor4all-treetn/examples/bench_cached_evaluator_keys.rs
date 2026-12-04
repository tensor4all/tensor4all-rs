//! Before/after harness for the per-subtree key cost of `TreeTNCachedEvaluator` (#1475).
//!
//! Builds a three-branch comb of complex binary-site tensors (a dimension-1 site at
//! the junction) with random data and times `evaluate_batched_typed` per point on
//! scattered points, a plane and TCI-like product batches. Prints µs/point and an
//! FNV checksum over the result bits, so two builds can be compared bit for bit.
//!
//! `cargo run --release --example bench_cached_evaluator_keys -- <sites_per_branch> <bond> [reps]`

use num_complex::Complex64;
use std::time::Instant;
use tensor4all_core::{ColMajorArrayRef, DynIndex, IdxTensor};
use tensor4all_treetn::{CachedEvaluatorOptions, EvaluationHint, TreeTN, TreeTNCachedEvaluator};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn random_tensor(rng: &mut Rng, indices: Vec<DynIndex>) -> IdxTensor {
    let len: usize = indices.iter().map(|i| i.dim).product();
    let data: Vec<Complex64> = (0..len)
        .map(|_| Complex64::new(rng.unit() - 0.5, rng.unit() - 0.5))
        .collect();
    IdxTensor::from_dense(indices, data).unwrap()
}

/// Node 0 is the junction; branch `b` site `s` is node `1 + b*len + s`.
fn comb(
    len: usize,
    bond: usize,
    junction_bond: usize,
) -> (TreeTN<IdxTensor, usize>, Vec<DynIndex>) {
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let junction_phys = DynIndex::new_dyn(1);
    let mut phys = vec![junction_phys.clone()];
    let mut tensors = Vec::new();
    let mut junction_bonds = Vec::new();
    let mut branch_tensors = Vec::new();
    for _ in 0..3 {
        let b0 = DynIndex::new_dyn(junction_bond);
        junction_bonds.push(b0.clone());
        let mut left = b0;
        for s in 0..len {
            let p = DynIndex::new_dyn(2);
            phys.push(p.clone());
            let mut ix = vec![left.clone(), p];
            let right = if s + 1 < len {
                let r = DynIndex::new_dyn(bond);
                ix.push(r.clone());
                Some(r)
            } else {
                None
            };
            branch_tensors.push(random_tensor(&mut rng, ix));
            if let Some(r) = right {
                left = r;
            }
        }
    }
    let mut jix = vec![junction_phys];
    jix.extend(junction_bonds);
    tensors.push(random_tensor(&mut rng, jix));
    tensors.extend(branch_tensors);
    let n = tensors.len();
    (
        TreeTN::from_tensors(tensors, (0..n).collect()).unwrap(),
        phys,
    )
}

fn checksum(acc: &mut u64, values: &[Complex64]) {
    for v in values {
        for bits in [v.re.to_bits(), v.im.to_bits()] {
            *acc = (*acc ^ bits).wrapping_mul(0x100000001b3);
        }
    }
}

fn run(
    tree: &TreeTN<IdxTensor, usize>,
    phys: &[DynIndex],
    batches: &[Vec<usize>],
    n_rows: usize,
) -> (f64, u64, usize) {
    let mut evaluator = TreeTNCachedEvaluator::new(
        tree,
        phys,
        CachedEvaluatorOptions {
            center: Some(0usize),
            ..Default::default()
        },
    )
    .unwrap();
    let mut sum = 0xcbf29ce484222325u64;
    let mut points = 0;
    let start = Instant::now();
    for data in batches {
        let n = data.len() / n_rows;
        let shape = [n_rows, n];
        let values = ColMajorArrayRef::new(data, &shape).unwrap();
        let out = evaluator
            .evaluate_batched_typed::<Complex64>(values, EvaluationHint::default())
            .unwrap();
        checksum(&mut sum, &out);
        points += n;
    }
    (
        start.elapsed().as_secs_f64() * 1e6 / points as f64,
        sum,
        points,
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let len: usize = args.get(1).map_or(13, |s| s.parse().unwrap());
    let bond: usize = args.get(2).map_or(16, |s| s.parse().unwrap());
    let reps: usize = args.get(3).map_or(3, |s| s.parse().unwrap());
    let junction_bond = bond.min(64);
    let (tree, phys) = comb(len, bond, junction_bond);
    let n_rows = phys.len();
    let mut rng = Rng(12345);
    let rand_point = |rng: &mut Rng| -> Vec<usize> {
        (0..n_rows)
            .map(|r| if r == 0 { 0 } else { (rng.next() & 1) as usize })
            .collect()
    };

    // Scattered points: 20 batches of 1000.
    let scattered: Vec<Vec<usize>> = (0..20)
        .map(|_| (0..1000).flat_map(|_| rand_point(&mut rng)).collect())
        .collect();
    // Plane: branch 0 leading 8 sites x branch 1 leading 8 sites, one call per row.
    let base = rand_point(&mut rng);
    let k = 8.min(len);
    let plane: Vec<Vec<usize>> = (0..1usize << k)
        .map(|i| {
            (0..1usize << k)
                .flat_map(|j| {
                    let mut p = base.clone();
                    for b in 0..k {
                        p[1 + b] = (i >> b) & 1;
                        p[1 + len + b] = (j >> b) & 1;
                    }
                    p
                })
                .collect()
        })
        .collect();
    // TCI-like: 30 left parts x 30 right parts (left = branch 0, right = rest), 10 batches.
    let tci: Vec<Vec<usize>> = (0..10)
        .map(|_| {
            let lefts: Vec<Vec<usize>> = (0..30).map(|_| rand_point(&mut rng)).collect();
            let rights: Vec<Vec<usize>> = (0..30).map(|_| rand_point(&mut rng)).collect();
            let mut data = Vec::new();
            for l in &lefts {
                for r in &rights {
                    let mut p = r.clone();
                    p[1..=len].copy_from_slice(&l[1..=len]);
                    data.extend(p);
                }
            }
            data
        })
        .collect();

    println!("sites/branch={len} bond={bond} junction_bond={junction_bond} reps={reps}");
    for (name, batches) in [("scattered", &scattered), ("plane", &plane), ("tci", &tci)] {
        let mut best = f64::INFINITY;
        let mut sum = 0;
        let mut points = 0;
        for _ in 0..reps {
            let (us, s, n) = run(&tree, &phys, batches, n_rows);
            best = best.min(us);
            sum = s;
            points = n;
        }
        println!("{name:10} points={points:7} us/pt={best:10.2} checksum={sum:016x}");
    }
}
