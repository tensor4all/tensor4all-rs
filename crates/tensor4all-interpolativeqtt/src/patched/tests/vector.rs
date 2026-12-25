use super::*;
use num_complex::Complex64;
use std::convert::Infallible;
use tensor4all_core::IndexLike;
use tensor4all_tensorbackend::{CpuBackend, CpuEngine};

trait SameBits: InterpolativeScalar + std::fmt::Debug {
    fn same_bits(self, other: Self) -> bool;
}

impl SameBits for f64 {
    fn same_bits(self, other: Self) -> bool {
        self.to_bits() == other.to_bits()
    }
}

impl SameBits for Complex64 {
    fn same_bits(self, other: Self) -> bool {
        self.re.to_bits() == other.re.to_bits() && self.im.to_bits() == other.im.to_bits()
    }
}

fn engine() -> CpuEngine {
    CpuBackend::with_threads(1).unwrap().into_engine()
}

fn batch_vector<T: InterpolativeScalar>(
    points: ColMajorArrayRef<'_, f64>,
    f: impl Fn(&[f64], &mut Vec<T>),
    num_components: usize,
) -> std::result::Result<Vec<T>, Infallible> {
    let mut out = Vec::with_capacity(num_components * points.shape()[1]);
    for pt in points.data().chunks_exact(points.shape()[0]) {
        f(pt, &mut out);
    }
    Ok(out)
}

fn assert_patch_external_layout(patch: &InterpolativePatch, expected_components: usize) {
    let ext = patch
        .external_index
        .as_ref()
        .expect("vector patch must return external_index");
    assert_eq!(ext.dim(), expected_components);
    let node0 = patch.tree.node_index(&0).unwrap();
    let tensor0 = patch.tree.tensor(node0).unwrap();
    let indices = tensor0.indices();
    if patch.site_indices.len() > 1 {
        assert_eq!(indices.len(), 3);
        assert_eq!(&indices[0], ext);
        assert_eq!(indices[1], patch.site_indices[0]);
        let edge = patch.tree.edge_between(&0, &1).unwrap();
        assert_eq!(&indices[2], patch.tree.bond_index(edge).unwrap());
    } else {
        assert_eq!(indices.len(), 2);
        assert_eq!(&indices[0], ext);
        assert_eq!(indices[1], patch.site_indices[0]);
    }
}

fn patch_node_values<T: InterpolativeScalar>(patch: &InterpolativePatch, node: usize) -> Vec<T> {
    let idx = patch.tree.node_index(&node).unwrap();
    patch
        .tree
        .tensor(idx)
        .unwrap()
        .with_dense_host_slice::<T, _>(|slice| slice.to_vec())
        .unwrap()
}

fn eval_patched_vector_on_grid<T: InterpolativeScalar>(
    patches: &[InterpolativePatch],
    bits: usize,
    indices: &[u64],
    component: usize,
) -> T {
    let ndims = indices.len();
    for patch in patches {
        let depth = patch.prefix[0].len();
        let matches = (0..ndims).all(|d| {
            (0..depth).all(|level| {
                ((indices[d] >> (bits - 1 - level)) & 1) as usize == patch.prefix[d][level]
            })
        });
        if matches {
            let ext = patch.external_index.as_ref().unwrap().clone();
            let mut all_indices = Vec::with_capacity(1 + patch.site_indices.len());
            all_indices.push(ext);
            all_indices.extend(patch.site_indices.iter().cloned());
            let mut coords = Vec::with_capacity(1 + patch.site_indices.len());
            coords.push(component);
            for level in depth..bits {
                let shift = bits - 1 - level;
                let digit = (0..ndims)
                    .map(|d| (((indices[d] >> shift) & 1) as usize) << d)
                    .sum();
                coords.push(digit);
            }
            let shape = [all_indices.len(), 1];
            let arr = ColMajorArrayRef::new(&coords, &shape).unwrap();
            return TreeTNCachedEvaluator::new(
                &patch.tree,
                &all_indices,
                CachedEvaluatorOptions::default(),
            )
            .unwrap()
            .evaluate_batched_typed::<T>(arr, EvaluationHint::default())
            .unwrap()[0];
        }
    }
    panic!("grid index {indices:?} not covered by any patch")
}

fn eval_patched_scalar_on_grid<T: InterpolativeScalar>(
    patches: &[InterpolativePatch],
    bits: usize,
    indices: &[u64],
) -> T {
    let ndims = indices.len();
    for patch in patches {
        let depth = patch.prefix[0].len();
        let matches = (0..ndims).all(|d| {
            (0..depth).all(|level| {
                ((indices[d] >> (bits - 1 - level)) & 1) as usize == patch.prefix[d][level]
            })
        });
        if matches {
            let mut coords = Vec::with_capacity(patch.site_indices.len());
            for level in depth..bits {
                let shift = bits - 1 - level;
                let digit = (0..ndims)
                    .map(|d| (((indices[d] >> shift) & 1) as usize) << d)
                    .sum();
                coords.push(digit);
            }
            let shape = [patch.site_indices.len(), 1];
            let arr = ColMajorArrayRef::new(&coords, &shape).unwrap();
            return TreeTNCachedEvaluator::new(
                &patch.tree,
                &patch.site_indices,
                CachedEvaluatorOptions::default(),
            )
            .unwrap()
            .evaluate_batched_typed::<T>(arr, EvaluationHint::default())
            .unwrap()[0];
        }
    }
    panic!("grid index {indices:?} not covered by any patch")
}

fn assert_patches_bitwise_equal<T: SameBits>(
    lhs: &[InterpolativePatch],
    rhs: &[InterpolativePatch],
) {
    assert_eq!(lhs.len(), rhs.len());
    for (a, b) in lhs.iter().zip(rhs) {
        assert_eq!(a.prefix, b.prefix);
        assert_eq!(a.error_estimate.to_bits(), b.error_estimate.to_bits());
        assert_eq!(a.tree.node_count(), b.tree.node_count());
        assert_eq!(a.tree.link_dims(), b.tree.link_dims());
        for node in 0..a.tree.node_count() {
            let va = patch_node_values::<T>(a, node);
            let vb = patch_node_values::<T>(b, node);
            assert_eq!(va.len(), vb.len(), "patch {:?} node {node}", a.prefix);
            for (i, (&x, &y)) in va.iter().zip(&vb).enumerate() {
                assert!(
                    x.same_bits(y),
                    "patch {:?} node {node} idx {i}: {x:?} != {y:?}",
                    a.prefix
                );
            }
        }
    }
}

#[test]
fn vector_patched_agrees_with_separate_scalar_runs_real_and_complex() {
    let options = PatchedInterpolativeOptions {
        tolerance: 1e-5,
        ..Default::default()
    };

    // 1D real: 3 distinct functions (smooth + oscillatory + localized Lorentzian)
    let f0 = |x: &[f64]| 1.0 + 0.5 * x[0] - x[0] * x[0];
    let f1 = |x: &[f64]| (4.0 * x[0]).sin();
    let f2 = |x: &[f64]| lorentzian(x);

    let vec_patches = interpolate_patched_nd_vector(
        &mut engine(),
        |p, _| {
            batch_vector(
                p,
                |x, out| {
                    out.push(f0(x));
                    out.push(f1(x));
                    out.push(f2(x));
                },
                3,
            )
        },
        3,
        &[0.0],
        &[1.0],
        5,
        5,
        &options,
    )
    .unwrap();

    // All patches must share the same external index of dimension 3 on node 0.
    let shared_ext = vec_patches[0].external_index.clone().unwrap();
    for patch in &vec_patches {
        assert_patch_external_layout(patch, 3);
        assert_eq!(patch.external_index.as_ref(), Some(&shared_ext));
        assert!(patch.error_estimate <= options.tolerance);
    }

    let s0 = serial(|p, _| batch(p, f0), &[0.0], &[1.0], 5, 5, &options).unwrap();
    let s1 = serial(|p, _| batch(p, f1), &[0.0], &[1.0], 5, 5, &options).unwrap();
    let s2 = serial(|p, _| batch(p, f2), &[0.0], &[1.0], 5, 5, &options).unwrap();

    for k in 0..32u64 {
        let v0 = eval_patched_vector_on_grid::<f64>(&vec_patches, 5, &[k], 0);
        let v1 = eval_patched_vector_on_grid::<f64>(&vec_patches, 5, &[k], 1);
        let v2 = eval_patched_vector_on_grid::<f64>(&vec_patches, 5, &[k], 2);
        let e0 = eval_patched_scalar_on_grid::<f64>(&s0, 5, &[k]);
        let e1 = eval_patched_scalar_on_grid::<f64>(&s1, 5, &[k]);
        let e2 = eval_patched_scalar_on_grid::<f64>(&s2, 5, &[k]);
        assert!((v0 - e0).abs() <= 2.0 * options.tolerance, "comp 0 at {k}");
        assert!((v1 - e1).abs() <= 2.0 * options.tolerance, "comp 1 at {k}");
        assert!((v2 - e2).abs() <= 2.0 * options.tolerance, "comp 2 at {k}");
    }

    // 2D complex: 2 distinct complex functions
    let c0 = |x: &[f64]| Complex64::new(1.0 + x[0] * x[1], -0.5 * x[0] + x[1]);
    let c1 = |x: &[f64]| Complex64::new(lorentzian(x), 0.5 * lorentzian(&[x[1]]));
    let opts_2d = PatchedInterpolativeOptions {
        tolerance: 1e-4,
        ..Default::default()
    };
    let vec_c = interpolate_patched_nd_vector(
        &mut engine(),
        |p, _| {
            batch_vector(
                p,
                |x, out| {
                    out.push(c0(x));
                    out.push(c1(x));
                },
                2,
            )
        },
        2,
        &[0.0, 0.0],
        &[1.0, 1.0],
        4,
        4,
        &opts_2d,
    )
    .unwrap();
    let shared_ext_c = vec_c[0].external_index.clone().unwrap();
    for patch in &vec_c {
        assert_patch_external_layout(patch, 2);
        assert_eq!(patch.external_index.as_ref(), Some(&shared_ext_c));
    }

    let sc0 = serial(
        |p, _| batch(p, c0),
        &[0.0, 0.0],
        &[1.0, 1.0],
        4,
        4,
        &opts_2d,
    )
    .unwrap();
    let sc1 = serial(
        |p, _| batch(p, c1),
        &[0.0, 0.0],
        &[1.0, 1.0],
        4,
        4,
        &opts_2d,
    )
    .unwrap();
    for ix in [0u64, 3, 5, 8, 12, 15] {
        for iy in [0u64, 4, 7, 11, 15] {
            let v0 = eval_patched_vector_on_grid::<Complex64>(&vec_c, 4, &[ix, iy], 0);
            let v1 = eval_patched_vector_on_grid::<Complex64>(&vec_c, 4, &[ix, iy], 1);
            let e0 = eval_patched_scalar_on_grid::<Complex64>(&sc0, 4, &[ix, iy]);
            let e1 = eval_patched_scalar_on_grid::<Complex64>(&sc1, 4, &[ix, iy]);
            assert!((v0 - e0).norm() <= 2.0 * opts_2d.tolerance);
            assert!((v1 - e1).norm() <= 2.0 * opts_2d.tolerance);
        }
    }
}

#[test]
fn patched_splitting_follows_worst_component_and_handles_single_site() {
    let options = PatchedInterpolativeOptions {
        tolerance: 1e-4,
        ..Default::default()
    };
    let smooth = |x: &[f64]| 1.0 + 2.0 * x[0];
    let sharp = |x: &[f64]| lorentzian(x);

    let smooth_only = serial(|p, _| batch(p, smooth), &[0.0], &[1.0], 5, 5, &options).unwrap();
    let sharp_only = serial(|p, _| batch(p, sharp), &[0.0], &[1.0], 5, 5, &options).unwrap();
    let combined = interpolate_patched_nd_vector(
        &mut engine(),
        |p, _| {
            batch_vector(
                p,
                |x, out| {
                    out.push(smooth(x));
                    out.push(sharp(x));
                },
                2,
            )
        },
        2,
        &[0.0],
        &[1.0],
        5,
        5,
        &options,
    )
    .unwrap();
    assert_eq!(smooth_only.len(), 1);
    assert!(sharp_only.len() > 1);
    assert_eq!(
        combined.iter().map(|p| &p.prefix).collect::<Vec<_>>(),
        sharp_only.iter().map(|p| &p.prefix).collect::<Vec<_>>(),
        "combined patches must split identically to the worst component"
    );

    // Single-site (remaining == 1) exact patch with M = 2.
    let single = interpolate_patched_nd_vector(
        &mut engine(),
        |p, _| {
            batch_vector(
                p,
                |x, out| {
                    out.push(1.0 + x[0]);
                    out.push(3.0 - 2.0 * x[0]);
                },
                2,
            )
        },
        2,
        &[0.0],
        &[1.0],
        1,
        2,
        &options,
    )
    .unwrap();
    assert_eq!(single.len(), 1);
    assert_eq!(single[0].error_estimate, 0.0);
    assert_patch_external_layout(&single[0], 2);
    assert_eq!(eval_patched_vector_on_grid::<f64>(&single, 1, &[0], 0), 1.0);
    assert_eq!(eval_patched_vector_on_grid::<f64>(&single, 1, &[1], 0), 1.5);
    assert_eq!(eval_patched_vector_on_grid::<f64>(&single, 1, &[0], 1), 3.0);
    assert_eq!(eval_patched_vector_on_grid::<f64>(&single, 1, &[1], 1), 2.0);
}

#[test]
fn patched_m1_is_bitwise_equal_to_scalar_path() {
    let options = PatchedInterpolativeOptions {
        tolerance: 1e-4,
        ..Default::default()
    };

    // Real 1D localized (multi-patch, multi-depth)
    let scalar = serial(|p, _| batch(p, lorentzian), &[0.0], &[1.0], 5, 5, &options).unwrap();
    let vector = interpolate_patched_nd_vector(
        &mut engine(),
        |p, _| batch(p, lorentzian),
        1,
        &[0.0],
        &[1.0],
        5,
        5,
        &options,
    )
    .unwrap();
    assert!(scalar.iter().all(|p| p.external_index.is_none()));
    for p in &vector {
        assert_patch_external_layout(p, 1);
    }
    assert_patches_bitwise_equal::<f64>(&scalar, &vector);

    // Complex 2D localized
    let f_c = |x: &[f64]| Complex64::new(lorentzian(x), 0.5 * lorentzian(&[x[1]]));
    let scalar_c = serial(
        |p, _| batch(p, f_c),
        &[0.0, 0.0],
        &[1.0, 1.0],
        4,
        4,
        &options,
    )
    .unwrap();
    let vector_c = interpolate_patched_nd_vector(
        &mut engine(),
        |p, _| batch(p, f_c),
        1,
        &[0.0, 0.0],
        &[1.0, 1.0],
        4,
        4,
        &options,
    )
    .unwrap();
    for p in &vector_c {
        assert_patch_external_layout(p, 1);
    }
    assert_patches_bitwise_equal::<Complex64>(&scalar_c, &vector_c);

    // Single-site M = 1
    let scalar_1 = serial(|p, _| batch(p, lorentzian), &[0.0], &[1.0], 1, 2, &options).unwrap();
    let vector_1 = interpolate_patched_nd_vector(
        &mut engine(),
        |p, _| batch(p, lorentzian),
        1,
        &[0.0],
        &[1.0],
        1,
        2,
        &options,
    )
    .unwrap();
    assert_patch_external_layout(&vector_1[0], 1);
    assert_patches_bitwise_equal::<f64>(&scalar_1, &vector_1);
}

#[test]
fn vector_patched_rejects_invalid_component_count_batch_length_and_nonfinite() {
    let options = PatchedInterpolativeOptions::default();
    assert!(matches!(
        interpolate_patched_nd_vector(
            &mut engine(),
            |_, _| Ok::<Vec<f64>, Infallible>(vec![]),
            0,
            &[0.0],
            &[1.0],
            3,
            2,
            &options,
        ),
        Err(InterpolativeQttError::InvalidArgument { .. })
    ));
    assert!(matches!(
        interpolate_patched_nd_vector(
            &mut engine(),
            |p, _| Ok::<Vec<f64>, Infallible>(vec![0.0; p.shape()[1]]),
            2,
            &[0.0],
            &[1.0],
            3,
            2,
            &options,
        ),
        Err(InterpolativeQttError::BatchLength { .. })
    ));
    assert!(matches!(
        interpolate_patched_nd_vector(
            &mut engine(),
            |p, _| {
                Ok::<Vec<f64>, Infallible>(
                    p.data().iter().flat_map(|&x| [1.0 + x, f64::NAN]).collect(),
                )
            },
            2,
            &[0.0],
            &[1.0],
            3,
            2,
            &options,
        ),
        Err(InterpolativeQttError::NonFinite)
    ));
}

#[cfg(feature = "parallel")]
#[test]
fn vector_patched_serial_and_lanes_match_bitwise_real_and_complex() {
    use hataori_tenferro::TenferroLanes;

    let options = PatchedInterpolativeOptions {
        tolerance: 1e-4,
        ..Default::default()
    };

    // Real 1D and 2D with M = 2
    for dims in [1, 2] {
        let lower = vec![0.0; dims];
        let upper = vec![1.0; dims];
        let eval_real = |p: ColMajorArrayRef<'_, f64>, _exec: Exec<'_>| {
            batch_vector(
                p,
                |x, out| {
                    out.push(lorentzian(x));
                    out.push(1.0 + x.iter().sum::<f64>());
                },
                2,
            )
        };
        let serial_res = interpolate_patched_nd_vector(
            &mut engine(),
            eval_real,
            2,
            &lower,
            &upper,
            4,
            4,
            &options,
        )
        .unwrap();
        assert!(serial_res.len() > 1);
        for (p_count, b_threads) in [(1, 1), (2, 1), (2, 2)] {
            let engines = (0..p_count)
                .map(|_| CpuBackend::with_threads(b_threads).unwrap().into_engine())
                .collect();
            let mut lanes = TenferroLanes::new(engines).unwrap();
            let lane_res = interpolate_patched_nd_vector_on_lanes(
                &mut lanes,
                |pts, exec| {
                    assert_eq!(exec.budget().get(), b_threads);
                    eval_real(pts, exec)
                },
                2,
                &lower,
                &upper,
                4,
                4,
                &options,
            )
            .unwrap();
            let shared_ext = lane_res[0].external_index.clone().unwrap();
            for patch in &lane_res {
                assert_patch_external_layout(patch, 2);
                assert_eq!(patch.external_index.as_ref(), Some(&shared_ext));
            }
            assert_patches_bitwise_equal::<f64>(&serial_res, &lane_res);
        }
    }

    // Complex 2D with M = 2
    let eval_complex = |p: ColMajorArrayRef<'_, f64>, _exec: Exec<'_>| {
        batch_vector(
            p,
            |x, out| {
                out.push(Complex64::new(lorentzian(x), 0.25 * x[1]));
                out.push(Complex64::new(1.0 - x[0], lorentzian(&[x[1]])));
            },
            2,
        )
    };
    let serial_c = interpolate_patched_nd_vector(
        &mut engine(),
        eval_complex,
        2,
        &[0.0, 0.0],
        &[1.0, 1.0],
        4,
        4,
        &options,
    )
    .unwrap();
    let engines = (0..2)
        .map(|_| CpuBackend::with_threads(2).unwrap().into_engine())
        .collect();
    let mut lanes = TenferroLanes::new(engines).unwrap();
    let lane_c = interpolate_patched_nd_vector_on_lanes(
        &mut lanes,
        eval_complex,
        2,
        &[0.0, 0.0],
        &[1.0, 1.0],
        4,
        4,
        &options,
    )
    .unwrap();
    assert_patches_bitwise_equal::<Complex64>(&serial_c, &lane_c);
}

#[test]
fn patches_are_canonical_at_the_last_site_and_own_their_site_indices() {
    use std::collections::HashSet;
    use tensor4all_core::IndexLike;
    let options = PatchedInterpolativeOptions {
        tolerance: 1e-4,
        ..Default::default()
    };
    let vector = interpolate_patched_nd_vector(
        &mut engine(),
        |p, _| {
            batch_vector(
                p,
                |x, out: &mut Vec<f64>| out.extend([lorentzian(x), x[0]]),
                2,
            )
        },
        2,
        &[0.0],
        &[1.0],
        5,
        5,
        &options,
    )
    .unwrap();
    let scalar = serial(|p, _| batch(p, lorentzian), &[0.0], &[1.0], 5, 5, &options).unwrap();
    for patches in [vector, scalar] {
        assert!(patches.len() > 1);
        let mut sites = HashSet::new();
        for patch in &patches {
            let last = patch.site_indices.len() - 1;
            for site in &patch.site_indices {
                assert!(sites.insert(*site.id()), "site shared between patches");
            }
            if last == 0 {
                continue;
            }
            assert_eq!(patch.tree.canonical_region(), &HashSet::from([last]));
            assert_eq!(
                patch.tree.canonical_form(),
                Some(tensor4all_treetn::CanonicalForm::Unitary)
            );
            patch.tree.validate_ortho_consistency().unwrap();
            // The center carries the norm only if every other core is an isometry.
            let center = patch.tree.tensor_by_name(&last).unwrap().norm().unwrap();
            let norm = patch.tree.contract_to_tensor().unwrap().norm().unwrap();
            assert!((center - norm).abs() <= 1e-13 * norm);
        }
    }
}
