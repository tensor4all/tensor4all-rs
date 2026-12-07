//! Construct complex 2D Chebyshev patches and feed the patched Fourier transform.
//! The dense DFT oracle is explicitly limited to sixteen grid points.
use num_complex::Complex64;
use std::{collections::HashSet, convert::Infallible, error::Error};
use tensor4all_core::{
    outer_product, AnyScalar, ColMajorArrayRef, DynIndex, IdxTensor, LinearizationOrder,
};
use tensor4all_interpolativeqtt::{interpolate_patched_nd, PatchedInterpolativeOptions};
use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
use tensor4all_quanticstransform::{
    patched_fourier_transform, FourierOptions, PatchedFourierOptions,
};
use tensor4all_tensorbackend::CpuEngine;
use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext};
use tensor4all_treetn::{SiteIndexNetwork, SplitOptions};

fn green(point: &[f64]) -> Complex64 {
    let energy = (2.0 * std::f64::consts::PI * point[0]).cos()
        + (2.0 * std::f64::consts::PI * point[1]).cos();
    Complex64::new(1.0, 0.0) / Complex64::new(0.2 - energy, 0.1)
}

fn main() -> Result<(), Box<dyn Error>> {
    // ANCHOR: construction
    let options = PatchedInterpolativeOptions {
        tolerance: 1e-8,
        max_bond_dim: Some(1),
        ..Default::default()
    };
    // The caller owns the execution context; construction never creates a backend.
    let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
    let patches = interpolate_patched_nd(
        &context,
        |points, _exec| Ok::<_, Infallible>(points.data().chunks(2).map(green).collect()),
        &[0.0, 0.0],
        &[1.0, 1.0],
        2,
        3,
        &options,
    )?;
    assert_eq!(patches.len(), 4);
    assert!(patches
        .iter()
        .all(|patch| patch.prefix.iter().all(|axis| axis.len() == 1)));
    // ANCHOR_END: construction
    let patch_count = patches.len();
    let sites: Vec<_> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let mut target = SiteIndexNetwork::new();
    for (node, site) in sites.iter().enumerate() {
        target.add_node(node, HashSet::from([site.clone()]))?;
        if node > 0 {
            target.add_edge(&(node - 1), &node)?;
        }
    }
    let mut subdomains = Vec::new();
    for patch in patches {
        let depth = patch.prefix[0].len();
        let mut tree = patch.tree;
        // All physical axes must exist before SubDomainTreeTN applies its mask.
        let mut first = tree.node_index(&0).ok_or("missing first QTT node")?;
        for level in (0..depth).rev() {
            let link = DynIndex::new_dyn(1);
            let unit = IdxTensor::ones(std::slice::from_ref(&link))?;
            let endpoint = tree.tensor(first).ok_or("missing QTT endpoint tensor")?;
            tree.replace_tensor(first, outer_product(endpoint, &unit)?)?;
            let prefix = IdxTensor::onehot(&[
                (sites[2 * level].clone(), patch.prefix[0][level]),
                (sites[2 * level + 1].clone(), patch.prefix[1][level]),
                (link.clone(), 0),
            ])?
            .scale(AnyScalar::new_complex(1.0, 0.0))?;
            let node = tree.add_tensor(patch.site_indices.len() + level, prefix)?;
            tree.connect(node, &link, first, &link)?;
            first = node;
        }
        for (level, site) in patch.site_indices.iter().enumerate() {
            let start = 2 * (depth + level);
            tree = tree.replace_site_index_with_indices(
                site,
                &sites[start..start + 2],
                LinearizationOrder::ColumnMajor,
            )?;
        }
        let tree = tree.split_to(&target, &SplitOptions::default())?;
        let projector =
            Projector::from_pairs(patch.prefix.iter().enumerate().flat_map(|(axis, bits)| {
                let sites = &sites;
                bits.iter()
                    .enumerate()
                    .map(move |(level, &bit)| (sites[2 * level + axis].clone(), bit))
            }))?;
        subdomains.push(SubDomainTreeTN::new(tree, projector)?);
    }
    let state = PartitionedTreeTN::from_subdomains(subdomains)?;
    // Exhaustive validation is intentionally restricted to this 4 x 4 reference.
    let points: Vec<_> = (0..16)
        .flat_map(|flat| (0..4).map(move |axis| (flat >> axis) & 1))
        .collect();
    let values = state.evaluate_batched(&sites, ColMajorArrayRef::new(&points, &[4, 16])?)?;
    let input: Vec<_> = (0..16)
        .map(|flat| {
            let kx = 2 * (flat & 1) + ((flat >> 2) & 1);
            let ky = 2 * ((flat >> 1) & 1) + ((flat >> 3) & 1);
            green(&[kx as f64 / 4.0, ky as f64 / 4.0])
        })
        .collect();
    let mut input_error = 0.0_f64;
    for (actual, &expected) in values.iter().zip(&input) {
        input_error = input_error.max((actual.real() - expected.re).abs());
        input_error = input_error.max((actual.imag() - expected.im).abs());
    }
    assert!(input_error < 1e-8, "input residual {input_error}");

    let axes = vec![
        vec![sites[0].clone(), sites[2].clone()],
        vec![sites[1].clone(), sites[3].clone()],
    ];
    let reconstruction = PatchedFourierOptions::default();
    let transformed = patched_fourier_transform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &reconstruction,
        &mut CpuEngine::serial(),
    )?;
    let mut dense: Option<IdxTensor> = None;
    for (_, terms) in transformed.regions() {
        for term in terms {
            let value = term.data().to_dense()?;
            dense = Some(match dense {
                None => value,
                Some(total) => total.add(&value)?,
            });
        }
    }
    let expected: Vec<Complex64> = (0..16)
        .map(|r| {
            // Fourier output reverses significance within each physical axis.
            let rx = 2 * ((r >> 2) & 1) + (r & 1);
            let ry = 2 * ((r >> 3) & 1) + ((r >> 1) & 1);
            input
                .iter()
                .enumerate()
                .map(|(k, &value)| {
                    let kx = 2 * (k & 1) + ((k >> 2) & 1);
                    let ky = 2 * ((k >> 1) & 1) + ((k >> 3) & 1);
                    value
                        * Complex64::from_polar(
                            0.25,
                            -2.0 * std::f64::consts::PI * (kx * rx + ky * ry) as f64 / 4.0,
                        )
                })
                .sum()
        })
        .collect();
    let oracle = IdxTensor::from_dense(sites, expected)?;
    let fourier_error = dense
        .ok_or("expected Fourier output")?
        .sub(&oracle)?
        .maxabs()?;
    assert!(fourier_error < 2e-9, "Fourier residual {fourier_error}");
    println!("patches={patch_count}, input residual={input_error:.3e}, Fourier residual={fourier_error:.3e}");
    Ok(())
}
