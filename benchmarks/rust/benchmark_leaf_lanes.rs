//! Scaling probe for adaptive merge-refine's independent level-zero leaves.
//! Protocol and interpretation: `docs/experiments/issue-1680/protocol.md`.
use std::time::Instant;

use anyhow::Result;
use num_complex::Complex64;
use serde_json::json;
use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_partitionedtreetn::{
    reconstruction::OperatorApplication, PartitionedTreeTN, Projector, SubDomainTreeTN,
    TenferroLanes, TreeTN,
};
use tensor4all_quanticstransform::{
    patched_fourier_transform_on_lanes, FourierOptions, PatchedFourierOptions,
};
use tensor4all_tensorbackend::CpuEngine;

fn fixture(bits: usize) -> Result<(PartitionedTreeTN<usize>, Vec<Vec<DynIndex>>)> {
    let n = 2 * bits;
    let sites: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let bonds: Vec<_> = (0..n - 1).map(|_| DynIndex::new_dyn(4)).collect();
    let mut tensors = Vec::with_capacity(n);
    for i in 0..n {
        let mut indices = Vec::new();
        if i > 0 {
            indices.push(bonds[i - 1].clone());
        }
        indices.push(sites[i].clone());
        if i + 1 < n {
            indices.push(bonds[i].clone());
        }
        let count = indices.iter().map(|index| index.dim).product();
        let data = (0..count)
            .map(|j| {
                let a = 0.19 * (i + 1) as f64 + 0.31 * (j + 1) as f64;
                Complex64::new(a.cos() * 0.35, a.sin() * 0.25)
            })
            .collect::<Vec<_>>();
        tensors.push(IdxTensor::from_dense(indices, data)?);
    }
    let tree = TreeTN::from_tensors(tensors, (0..n).collect())?;
    let axes = (0..2)
        .map(|axis| {
            (0..bits)
                .map(|bit| sites[2 * bit + axis].clone())
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut patches = Vec::with_capacity(16);
    for code in 0..16 {
        let pairs = (0..4)
            .map(|i| (sites[i].clone(), (code >> (3 - i)) & 1))
            .collect::<Vec<_>>();
        patches.push(SubDomainTreeTN::new(
            tree.clone(),
            Projector::from_pairs(pairs)?,
        )?);
    }
    Ok((PartitionedTreeTN::from_subdomains(patches)?, axes))
}

fn main() -> Result<()> {
    for bits in [5, 6] {
        let (state, axes) = fixture(bits)?;
        let mut options = PatchedFourierOptions::default();
        options.tolerance.rtol = 0.01;
        options.merge_refine.output_depth = Some(0);
        options.merge_refine.application = OperatorApplication::Certified {
            share: 0.5,
            memory_limit: 256 << 20,
        };
        let widths = [1, 4, 8];
        let mut lanes = widths
            .iter()
            .map(|count| TenferroLanes::new((0..*count).map(|_| CpuEngine::serial()).collect()))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut reference = None;
        for repetition in 0..3 {
            for offset in 0..widths.len() {
                let index = (repetition + offset) % widths.len();
                let start = Instant::now();
                let result = patched_fourier_transform_on_lanes(
                    &mut lanes[index],
                    &state,
                    &0,
                    &axes,
                    FourierOptions::forward(),
                    &options,
                )?;
                let seconds = start.elapsed().as_secs_f64();
                let report = format!("{:?}", result.report());
                if let Some(expected) = &reference {
                    assert_eq!(&report, expected);
                } else {
                    reference = Some(report);
                }
                assert_eq!(result.report().applied_operator_count, 16);
                println!(
                    "{}",
                    json!({
                        "bits_per_axis": bits, "axes": 2, "layout": "interleaved",
                        "input_bond": 4, "patches": 16, "lanes": widths[index],
                        "repetition": repetition, "seconds": seconds,
                        "error_bound_bits": result.report().error_bound.to_bits(),
                        "applications": result.report().applied_operator_count,
                    })
                );
            }
        }
    }
    Ok(())
}
