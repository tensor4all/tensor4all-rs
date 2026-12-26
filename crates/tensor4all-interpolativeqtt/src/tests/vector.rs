use num_complex::Complex64;
use tensor4all_core::{ColMajorArrayRef, IdxTensor, IndexLike, TensorContractionLike};
use tensor4all_treetn::TreeTN;

use super::*;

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

fn eval_vector_points<T: InterpolativeScalar>(
    qtt: &VectorInterpolativeQtt,
    quantics_points: &[Vec<usize>],
) -> Vec<Vec<T>> {
    let m = qtt.external_index.dim();
    let sites = qtt.site_indices.len();
    let mut all_indices = Vec::with_capacity(1 + sites);
    all_indices.push(qtt.external_index.clone());
    all_indices.extend(qtt.site_indices.iter().cloned());

    let mut coords = Vec::with_capacity((1 + sites) * m * quantics_points.len());
    for point in quantics_points {
        for comp in 0..m {
            coords.push(comp);
            coords.extend_from_slice(point);
        }
    }
    let shape = [1 + sites, m * quantics_points.len()];
    let array = ColMajorArrayRef::new(&coords, &shape).unwrap();
    let flat =
        TreeTNCachedEvaluator::new(&qtt.tree, &all_indices, CachedEvaluatorOptions::default())
            .unwrap()
            .evaluate_batched_typed::<T>(array, EvaluationHint::default())
            .unwrap();
    flat.chunks_exact(m).map(|chunk| chunk.to_vec()).collect()
}

fn assert_external_core_layout(qtt: &VectorInterpolativeQtt, expected_components: usize) {
    assert_eq!(qtt.external_index.dim(), expected_components);
    let node0 = qtt.tree.node_index(&0).unwrap();
    let tensor0 = qtt.tree.tensor(node0).unwrap();
    let indices = tensor0.indices();
    if qtt.site_indices.len() > 1 {
        assert_eq!(
            indices.len(),
            3,
            "node 0 must have (external, site0, right_bond)"
        );
        assert_eq!(indices[0], qtt.external_index);
        assert_eq!(indices[1], qtt.site_indices[0]);
        let edge = qtt.tree.edge_between(&0, &1).unwrap();
        assert_eq!(&indices[2], qtt.tree.bond_index(edge).unwrap());
    } else {
        assert_eq!(
            indices.len(),
            2,
            "single-site node 0 must have (external, site0)"
        );
        assert_eq!(indices[0], qtt.external_index);
        assert_eq!(indices[1], qtt.site_indices[0]);
    }
}

fn core_dense_values<T: InterpolativeScalar>(
    tree: &TreeTN<IdxTensor, usize>,
    node: usize,
) -> Vec<T> {
    let idx = tree.node_index(&node).unwrap();
    tree.tensor(idx)
        .unwrap()
        .with_dense_host_slice::<T, _>(|slice| slice.to_vec())
        .unwrap()
}

fn assert_m1_bitwise_equal<T: SameBits>(
    scalar: &InterpolativeQtt,
    vector: &VectorInterpolativeQtt,
) {
    assert_external_core_layout(vector, 1);
    assert_eq!(scalar.0.node_count(), vector.tree.node_count());
    assert_eq!(scalar.0.link_dims(), vector.tree.link_dims());
    assert_eq!(
        scalar.1.iter().map(IndexLike::dim).collect::<Vec<_>>(),
        vector
            .site_indices
            .iter()
            .map(IndexLike::dim)
            .collect::<Vec<_>>()
    );
    for node in 0..scalar.0.node_count() {
        let s_vals = core_dense_values::<T>(&scalar.0, node);
        let v_vals = core_dense_values::<T>(&vector.tree, node);
        assert_eq!(s_vals.len(), v_vals.len(), "core {node} length mismatch");
        for (i, (&a, &b)) in s_vals.iter().zip(&v_vals).enumerate() {
            assert!(a.same_bits(b), "core {node} entry {i}: {a:?} != {b:?}");
        }
    }
}

fn sample_quantics_points(num_bits: usize, site_dim: usize) -> Vec<Vec<usize>> {
    // Deterministic spread of grid points covering boundaries, midpoint and interiors.
    let mut points = Vec::new();
    for a in 0..site_dim {
        points.push(vec![a; num_bits]);
    }
    for pattern in [
        [0, 1, 0, 1],
        [1, 0, 1, 0],
        [0, 0, 1, 1],
        [1, 1, 0, 0],
        [1, 0, 0, 1],
    ] {
        let pt: Vec<usize> = (0..num_bits)
            .map(|level| pattern[level % pattern.len()] % site_dim)
            .collect();
        points.push(pt);
    }
    points
}

#[test]
fn single_scale_vector_matches_scalar_runs_real_and_complex() {
    let options = InterpolativeQttOptions::default().with_tolerance(1e-12);
    let num_bits = 4;
    let degree = 8;

    // 1D real: M = 3 distinct functions
    let f0 = |x: f64| (-x * x).exp();
    let f1 = |x: f64| (2.5 * x).sin() + 0.3;
    let f2 = |x: f64| 1.0 + x - 0.5 * x * x;

    let qtt = on_test_engine(|exec| {
        super::interpolate_single_scale_vector(
            exec,
            |xs| xs.iter().flat_map(|&x| [f0(x), f1(x), f2(x)]).collect(),
            3,
            -1.0,
            1.0,
            num_bits,
            degree,
            &options,
        )
    })
    .unwrap();
    assert_external_core_layout(&qtt, 3);

    let s0 = interpolate_single_scale(f0, -1.0, 1.0, num_bits, degree, &options).unwrap();
    let s1 = interpolate_single_scale(f1, -1.0, 1.0, num_bits, degree, &options).unwrap();
    let s2 = interpolate_single_scale(f2, -1.0, 1.0, num_bits, degree, &options).unwrap();

    let pts = sample_quantics_points(num_bits, 2);
    let vec_vals = eval_vector_points::<f64>(&qtt, &pts);
    for (pt, vals) in pts.iter().zip(&vec_vals) {
        let e0: f64 = evaluate(&s0, pt);
        let e1: f64 = evaluate(&s1, pt);
        let e2: f64 = evaluate(&s2, pt);
        assert!((vals[0] - e0).abs() < 1e-10, "comp 0 at {pt:?}");
        assert!((vals[1] - e1).abs() < 1e-10, "comp 1 at {pt:?}");
        assert!((vals[2] - e2).abs() < 1e-10, "comp 2 at {pt:?}");
    }

    // 2D complex: M = 2 distinct complex functions
    let c0 = |x: &[f64]| Complex64::new((x[0] + x[1]).cos(), (x[0] - x[1]).sin());
    let c1 =
        |x: &[f64]| Complex64::new(1.0 / (1.0 + x[0] * x[0] + x[1] * x[1]), -0.4 * x[0] * x[1]);
    let qtt_c = on_test_engine(|exec| {
        super::interpolate_single_scale_nd_vector(
            exec,
            |points| {
                points
                    .data()
                    .chunks_exact(points.shape()[0])
                    .flat_map(|p| [c0(p), c1(p)])
                    .collect()
            },
            2,
            &[0.0, 0.0],
            &[1.0, 1.0],
            3,
            5,
            &options,
        )
    })
    .unwrap();
    assert_external_core_layout(&qtt_c, 2);

    let sc0 = interpolate_single_scale_nd(c0, &[0.0, 0.0], &[1.0, 1.0], 3, 5, &options).unwrap();
    let sc1 = interpolate_single_scale_nd(c1, &[0.0, 0.0], &[1.0, 1.0], 3, 5, &options).unwrap();
    let pts_2d = sample_quantics_points(3, 4);
    let vec_vals_c = eval_vector_points::<Complex64>(&qtt_c, &pts_2d);
    for (pt, vals) in pts_2d.iter().zip(&vec_vals_c) {
        let e0: Complex64 = evaluate(&sc0, pt);
        let e1: Complex64 = evaluate(&sc1, pt);
        assert!((vals[0] - e0).norm() < 1e-10, "comp 0 at {pt:?}");
        assert!((vals[1] - e1).norm() < 1e-10, "comp 1 at {pt:?}");
    }
}

#[test]
fn sparse_single_scale_vector_matches_scalar_runs_real_and_complex() {
    let options = InterpolativeQttOptions::default().with_tolerance(1e-12);

    let f0 = |x: f64| x.cos();
    let f1 = |x: f64| (1.0 + x).exp();
    let qtt = on_test_engine(|exec| {
        super::interpolate_single_scale_sparse_vector(
            exec,
            |xs| xs.iter().flat_map(|&x| [f0(x), f1(x)]).collect(),
            2,
            0.0,
            1.0,
            4,
            8,
            2,
            &options,
        )
    })
    .unwrap();
    assert_external_core_layout(&qtt, 2);

    let s0 = interpolate_single_scale_sparse(f0, 0.0, 1.0, 4, 8, 2, &options).unwrap();
    let s1 = interpolate_single_scale_sparse(f1, 0.0, 1.0, 4, 8, 2, &options).unwrap();
    let pts = sample_quantics_points(4, 2);
    for (pt, vals) in pts.iter().zip(eval_vector_points::<f64>(&qtt, &pts)) {
        let e0: f64 = evaluate(&s0, pt);
        let e1: f64 = evaluate(&s1, pt);
        assert!((vals[0] - e0).abs() < 1e-10);
        assert!((vals[1] - e1).abs() < 1e-10);
    }

    let c0 = |x: &[f64]| Complex64::new(x[0] + 2.0 * x[1], 1.0 - x[0] * x[1]);
    let c1 = |x: &[f64]| Complex64::new(x[0].cos(), x[1].sin());
    let qtt_c = on_test_engine(|exec| {
        super::interpolate_single_scale_sparse_nd_vector(
            exec,
            |points| {
                points
                    .data()
                    .chunks_exact(points.shape()[0])
                    .flat_map(|p| [c0(p), c1(p)])
                    .collect()
            },
            2,
            &[0.0, 0.0],
            &[1.0, 1.0],
            3,
            6,
            2,
            &options,
        )
    })
    .unwrap();
    assert_external_core_layout(&qtt_c, 2);

    let sc0 = interpolate_single_scale_sparse_nd(c0, &[0.0, 0.0], &[1.0, 1.0], 3, 6, 2, &options)
        .unwrap();
    let sc1 = interpolate_single_scale_sparse_nd(c1, &[0.0, 0.0], &[1.0, 1.0], 3, 6, 2, &options)
        .unwrap();
    let pts_2d = sample_quantics_points(3, 4);
    for (pt, vals) in pts_2d
        .iter()
        .zip(eval_vector_points::<Complex64>(&qtt_c, &pts_2d))
    {
        let e0: Complex64 = evaluate(&sc0, pt);
        let e1: Complex64 = evaluate(&sc1, pt);
        assert!((vals[0] - e0).norm() < 1e-10);
        assert!((vals[1] - e1).norm() < 1e-10);
    }
}

#[test]
fn multi_scale_vector_matches_scalar_runs_real_and_complex() {
    let options = InterpolativeQttOptions::default().with_tolerance(1e-12);

    // 1D real with cusp at 0.0 (exercises unsafe transitions across multiple levels)
    let f0 = |x: f64| x.abs();
    let f1 = |x: f64| 1.0 / (x.abs() + 0.15);
    let f2 = |x: f64| (-x * x).exp();
    let qtt = on_test_engine(|exec| {
        super::interpolate_multi_scale_vector(
            exec,
            |xs| xs.iter().flat_map(|&x| [f0(x), f1(x), f2(x)]).collect(),
            3,
            -1.0,
            1.0,
            5,
            8,
            &[0.0],
            &options,
        )
    })
    .unwrap();
    assert_external_core_layout(&qtt, 3);

    let s0 = interpolate_multi_scale(f0, -1.0, 1.0, 5, 8, &[0.0], &options).unwrap();
    let s1 = interpolate_multi_scale(f1, -1.0, 1.0, 5, 8, &[0.0], &options).unwrap();
    let s2 = interpolate_multi_scale(f2, -1.0, 1.0, 5, 8, &[0.0], &options).unwrap();
    let pts = sample_quantics_points(5, 2);
    for (pt, vals) in pts.iter().zip(eval_vector_points::<f64>(&qtt, &pts)) {
        let e0: f64 = evaluate(&s0, pt);
        let e1: f64 = evaluate(&s1, pt);
        let e2: f64 = evaluate(&s2, pt);
        assert!((vals[0] - e0).abs() < 1e-9, "comp 0 at {pt:?}");
        assert!((vals[1] - e1).abs() < 1e-9, "comp 1 at {pt:?}");
        assert!((vals[2] - e2).abs() < 1e-9, "comp 2 at {pt:?}");
    }

    // 2D complex with cusp at [0.0, 0.0]
    let c0 = |x: &[f64]| {
        let r = (x[0] * x[0] + x[1] * x[1]).sqrt();
        Complex64::new(r, 1.0 / (r + 0.25))
    };
    let c1 = |x: &[f64]| Complex64::new(x[0] + 2.0 * x[1], -(x[0] * x[0] + x[1] * x[1]));
    let cusps = [vec![0.0, 0.0]];
    let qtt_c = on_test_engine(|exec| {
        super::interpolate_multi_scale_nd_vector(
            exec,
            |points| {
                points
                    .data()
                    .chunks_exact(points.shape()[0])
                    .flat_map(|p| [c0(p), c1(p)])
                    .collect()
            },
            2,
            &[-1.0, -1.0],
            &[1.0, 1.0],
            3,
            4,
            &cusps,
            &options,
        )
    })
    .unwrap();
    assert_external_core_layout(&qtt_c, 2);

    let sc0 =
        interpolate_multi_scale_nd(c0, &[-1.0, -1.0], &[1.0, 1.0], 3, 4, &cusps, &options).unwrap();
    let sc1 =
        interpolate_multi_scale_nd(c1, &[-1.0, -1.0], &[1.0, 1.0], 3, 4, &cusps, &options).unwrap();
    let pts_2d = sample_quantics_points(3, 4);
    for (pt, vals) in pts_2d
        .iter()
        .zip(eval_vector_points::<Complex64>(&qtt_c, &pts_2d))
    {
        let e0: Complex64 = evaluate(&sc0, pt);
        let e1: Complex64 = evaluate(&sc1, pt);
        assert!((vals[0] - e0).norm() < 1e-9);
        assert!((vals[1] - e1).norm() < 1e-9);
    }
}

#[test]
fn adaptive_vector_follows_worst_component_and_matches_scalar_runs() {
    let options = InterpolativeQttOptions::default().with_tolerance(1e-12);
    // Component 0 is a low-degree polynomial (smooth everywhere);
    // component 1 has a sharp peak at x = 0.27 requiring adaptive refinement.
    let smooth = |x: f64| 1.0 + 0.5 * x - 0.25 * x * x;
    let sharp = |x: f64| 1.0 / (1.0 + ((x - 0.27) / 0.03).powi(2));

    let qtt_vec = on_test_engine(|exec| {
        super::interpolate_adaptive_vector(
            exec,
            |xs| xs.iter().flat_map(|&x| [smooth(x), sharp(x)]).collect(),
            2,
            0.0,
            1.0,
            6,
            4,
            1e-5,
            &[],
            &options,
        )
    })
    .unwrap();
    assert_external_core_layout(&qtt_vec, 2);

    let qtt_smooth = interpolate_adaptive(smooth, 0.0, 1.0, 6, 4, 1e-5, &[], &options).unwrap();
    let qtt_sharp = interpolate_adaptive(sharp, 0.0, 1.0, 6, 4, 1e-5, &[], &options).unwrap();

    // Uncompressed check: adaptive vector must refine where `sharp` fails,
    // unlike `smooth` alone which falls back to single-scale.
    let no_compress = InterpolativeQttOptions::default().with_tolerance(0.0);
    let smooth_raw = interpolate_adaptive(smooth, 0.0, 1.0, 6, 4, 1e-5, &[], &no_compress).unwrap();
    let vec_raw = on_test_engine(|exec| {
        super::interpolate_adaptive_vector(
            exec,
            |xs| xs.iter().flat_map(|&x| [smooth(x), sharp(x)]).collect(),
            2,
            0.0,
            1.0,
            6,
            4,
            1e-5,
            &[],
            &no_compress,
        )
    })
    .unwrap();
    assert_eq!(smooth_raw.0.link_dims(), vec![5, 5, 5, 5, 5]);
    assert!(
        vec_raw.tree.link_dims().iter().any(|&d| d > 5),
        "worst component must trigger adaptive refinement: {:?}",
        vec_raw.tree.link_dims()
    );

    let pts = sample_quantics_points(6, 2);
    for (pt, vals) in pts.iter().zip(eval_vector_points::<f64>(&qtt_vec, &pts)) {
        let e0: f64 = evaluate(&qtt_smooth, pt);
        let e1: f64 = evaluate(&qtt_sharp, pt);
        assert!((vals[0] - e0).abs() < 1e-9, "smooth comp at {pt:?}");
        assert!((vals[1] - e1).abs() < 1e-4, "sharp comp at {pt:?}");
    }

    // 2D complex adaptive
    let c0 = |x: &[f64]| Complex64::new(1.0 + x[0] + x[1], 0.5 - x[0]);
    let c1 = |x: &[f64]| {
        let r2 = (x[0] - 0.3).powi(2) + (x[1] - 0.7).powi(2);
        Complex64::new(1.0 / (r2 + 0.05), -0.5 / (r2 + 0.05))
    };
    let qtt_c = on_test_engine(|exec| {
        super::interpolate_adaptive_nd_vector(
            exec,
            |points| {
                points
                    .data()
                    .chunks_exact(points.shape()[0])
                    .flat_map(|p| [c0(p), c1(p)])
                    .collect()
            },
            2,
            &[0.0, 0.0],
            &[1.0, 1.0],
            4,
            4,
            1e-3,
            &[],
            &options,
        )
    })
    .unwrap();
    assert_external_core_layout(&qtt_c, 2);

    let sc0 =
        interpolate_adaptive_nd(c0, &[0.0, 0.0], &[1.0, 1.0], 4, 4, 1e-3, &[], &options).unwrap();
    let sc1 =
        interpolate_adaptive_nd(c1, &[0.0, 0.0], &[1.0, 1.0], 4, 4, 1e-3, &[], &options).unwrap();
    let pts_2d = sample_quantics_points(4, 4);
    for (pt, vals) in pts_2d
        .iter()
        .zip(eval_vector_points::<Complex64>(&qtt_c, &pts_2d))
    {
        let e0: Complex64 = evaluate(&sc0, pt);
        let e1: Complex64 = evaluate(&sc1, pt);
        assert!((vals[0] - e0).norm() < 1e-9);
        assert!((vals[1] - e1).norm() < 1e-3);
    }
}

#[test]
fn m1_matches_scalar_path_bitwise_across_all_qtt_constructors() {
    let options = InterpolativeQttOptions::default().with_tolerance(1e-12);
    let f1d = |x: f64| (-x * x).exp() + 0.25 * (3.0 * x).sin();
    let c1d = |x: f64| Complex64::new(f1d(x), (1.0 + x).cos());
    let f2d = |x: &[f64]| (-x[0] * x[0] - 0.5 * x[1] * x[1]).exp();
    let c2d = |x: &[f64]| Complex64::new(f2d(x), x[0] - 0.7 * x[1]);

    // Single-scale 1D real & complex
    let s = interpolate_single_scale(f1d, -1.0, 1.0, 4, 6, &options).unwrap();
    let v = on_test_engine(|exec| {
        super::interpolate_single_scale_vector(
            exec,
            |xs| xs.iter().map(|&x| f1d(x)).collect(),
            1,
            -1.0,
            1.0,
            4,
            6,
            &options,
        )
    })
    .unwrap();
    assert_m1_bitwise_equal::<f64>(&s, &v);

    let sc = interpolate_single_scale(c1d, -1.0, 1.0, 4, 6, &options).unwrap();
    let vc = on_test_engine(|exec| {
        super::interpolate_single_scale_vector(
            exec,
            |xs| xs.iter().map(|&x| c1d(x)).collect(),
            1,
            -1.0,
            1.0,
            4,
            6,
            &options,
        )
    })
    .unwrap();
    assert_m1_bitwise_equal::<Complex64>(&sc, &vc);

    // Single-scale ND real & complex
    let s = interpolate_single_scale_nd(f2d, &[0.0, 0.0], &[1.0, 1.0], 3, 4, &options).unwrap();
    let v = on_test_engine(|exec| {
        super::interpolate_single_scale_nd_vector(
            exec,
            |p| p.data().chunks_exact(p.shape()[0]).map(f2d).collect(),
            1,
            &[0.0, 0.0],
            &[1.0, 1.0],
            3,
            4,
            &options,
        )
    })
    .unwrap();
    assert_m1_bitwise_equal::<f64>(&s, &v);

    let sc = interpolate_single_scale_nd(c2d, &[0.0, 0.0], &[1.0, 1.0], 3, 4, &options).unwrap();
    let vc = on_test_engine(|exec| {
        super::interpolate_single_scale_nd_vector(
            exec,
            |p| p.data().chunks_exact(p.shape()[0]).map(c2d).collect(),
            1,
            &[0.0, 0.0],
            &[1.0, 1.0],
            3,
            4,
            &options,
        )
    })
    .unwrap();
    assert_m1_bitwise_equal::<Complex64>(&sc, &vc);

    // Sparse single-scale 1D real & 2D real/complex
    let s = interpolate_single_scale_sparse(f1d, -1.0, 1.0, 4, 8, 2, &options).unwrap();
    let v = on_test_engine(|exec| {
        super::interpolate_single_scale_sparse_vector(
            exec,
            |xs| xs.iter().map(|&x| f1d(x)).collect(),
            1,
            -1.0,
            1.0,
            4,
            8,
            2,
            &options,
        )
    })
    .unwrap();
    assert_m1_bitwise_equal::<f64>(&s, &v);

    let s = interpolate_single_scale_sparse_nd(f2d, &[0.0, 0.0], &[1.0, 1.0], 3, 6, 2, &options)
        .unwrap();
    let v = on_test_engine(|exec| {
        super::interpolate_single_scale_sparse_nd_vector(
            exec,
            |p| p.data().chunks_exact(p.shape()[0]).map(f2d).collect(),
            1,
            &[0.0, 0.0],
            &[1.0, 1.0],
            3,
            6,
            2,
            &options,
        )
    })
    .unwrap();
    assert_m1_bitwise_equal::<f64>(&s, &v);

    let sc = interpolate_single_scale_sparse_nd(c2d, &[0.0, 0.0], &[1.0, 1.0], 3, 6, 2, &options)
        .unwrap();
    let vc = on_test_engine(|exec| {
        super::interpolate_single_scale_sparse_nd_vector(
            exec,
            |p| p.data().chunks_exact(p.shape()[0]).map(c2d).collect(),
            1,
            &[0.0, 0.0],
            &[1.0, 1.0],
            3,
            6,
            2,
            &options,
        )
    })
    .unwrap();
    assert_m1_bitwise_equal::<Complex64>(&sc, &vc);

    // Multiscale 1D real & 2D complex
    let cusp = |x: f64| x.abs() + 0.1 * x * x;
    let s = interpolate_multi_scale(cusp, -1.0, 1.0, 5, 6, &[0.0], &options).unwrap();
    let v = on_test_engine(|exec| {
        super::interpolate_multi_scale_vector(
            exec,
            |xs| xs.iter().map(|&x| cusp(x)).collect(),
            1,
            -1.0,
            1.0,
            5,
            6,
            &[0.0],
            &options,
        )
    })
    .unwrap();
    assert_m1_bitwise_equal::<f64>(&s, &v);

    let sc = interpolate_multi_scale_nd(
        c2d,
        &[-1.0, -1.0],
        &[1.0, 1.0],
        3,
        4,
        &[vec![0.0, 0.0]],
        &options,
    )
    .unwrap();
    let vc = on_test_engine(|exec| {
        super::interpolate_multi_scale_nd_vector(
            exec,
            |p| p.data().chunks_exact(p.shape()[0]).map(c2d).collect(),
            1,
            &[-1.0, -1.0],
            &[1.0, 1.0],
            3,
            4,
            &[vec![0.0, 0.0]],
            &options,
        )
    })
    .unwrap();
    assert_m1_bitwise_equal::<Complex64>(&sc, &vc);

    // Adaptive 1D real (both smooth fallback and refined branch)
    let sharp = |x: f64| 1.0 / (1.0 + ((x - 0.31) / 0.04).powi(2));
    let s = interpolate_adaptive(sharp, 0.0, 1.0, 5, 4, 1e-4, &[], &options).unwrap();
    let v = on_test_engine(|exec| {
        super::interpolate_adaptive_vector(
            exec,
            |xs| xs.iter().map(|&x| sharp(x)).collect(),
            1,
            0.0,
            1.0,
            5,
            4,
            1e-4,
            &[],
            &options,
        )
    })
    .unwrap();
    assert_m1_bitwise_equal::<f64>(&s, &v);

    let s = interpolate_adaptive(f1d, -1.0, 1.0, 4, 8, 1e-3, &[], &options).unwrap();
    let v = on_test_engine(|exec| {
        super::interpolate_adaptive_vector(
            exec,
            |xs| xs.iter().map(|&x| f1d(x)).collect(),
            1,
            -1.0,
            1.0,
            4,
            8,
            1e-3,
            &[],
            &options,
        )
    })
    .unwrap();
    assert_m1_bitwise_equal::<f64>(&s, &v);

    // Adaptive 2D real (refined branch and smooth fallback) & complex
    let sharp_2d = |x: &[f64]| {
        let r2 = (x[0] - 0.31).powi(2) + (x[1] - 0.67).powi(2);
        1.0 / (r2 + 0.03)
    };
    let s = interpolate_adaptive_nd(
        sharp_2d,
        &[0.0, 0.0],
        &[1.0, 1.0],
        4,
        4,
        1e-3,
        &[],
        &options,
    )
    .unwrap();
    let v = on_test_engine(|exec| {
        super::interpolate_adaptive_nd_vector(
            exec,
            |p| p.data().chunks_exact(p.shape()[0]).map(sharp_2d).collect(),
            1,
            &[0.0, 0.0],
            &[1.0, 1.0],
            4,
            4,
            1e-3,
            &[],
            &options,
        )
    })
    .unwrap();
    assert_m1_bitwise_equal::<f64>(&s, &v);

    let s =
        interpolate_adaptive_nd(f2d, &[0.0, 0.0], &[1.0, 1.0], 3, 4, 1e-2, &[], &options).unwrap();
    let v = on_test_engine(|exec| {
        super::interpolate_adaptive_nd_vector(
            exec,
            |p| p.data().chunks_exact(p.shape()[0]).map(f2d).collect(),
            1,
            &[0.0, 0.0],
            &[1.0, 1.0],
            3,
            4,
            1e-2,
            &[],
            &options,
        )
    })
    .unwrap();
    assert_m1_bitwise_equal::<f64>(&s, &v);

    let sc =
        interpolate_adaptive_nd(c2d, &[0.0, 0.0], &[1.0, 1.0], 3, 4, 1e-2, &[], &options).unwrap();
    let vc = on_test_engine(|exec| {
        super::interpolate_adaptive_nd_vector(
            exec,
            |p| p.data().chunks_exact(p.shape()[0]).map(c2d).collect(),
            1,
            &[0.0, 0.0],
            &[1.0, 1.0],
            3,
            4,
            1e-2,
            &[],
            &options,
        )
    })
    .unwrap();
    assert_m1_bitwise_equal::<Complex64>(&sc, &vc);
}

#[test]
fn linear_map_on_external_index_is_one_contraction_on_node_zero() {
    let options = InterpolativeQttOptions::default().with_tolerance(1e-12);
    let qtt = on_test_engine(|exec| {
        super::interpolate_single_scale_vector(
            exec,
            |xs| xs.iter().flat_map(|&x| [1.0 + x, x * x]).collect(),
            2,
            0.0,
            1.0,
            4,
            4,
            &options,
        )
    })
    .unwrap();

    // Apply linear map w = [2.0, -3.0] to the external index directly on node 0.
    let weights =
        IdxTensor::from_dense(vec![qtt.external_index.clone()], vec![2.0_f64, -3.0]).unwrap();
    let mut mapped_tree = qtt.tree.clone();
    let node0 = mapped_tree.node_index(&0).unwrap();
    let contracted = mapped_tree
        .tensor(node0)
        .unwrap()
        .contract_pair(&weights)
        .unwrap();
    mapped_tree.replace_tensor(node0, contracted).unwrap();

    // Check against 2*(1+x) - 3*x^2 at x = 5/16 = 0.3125 -> bits [0, 1, 0, 1].
    let value = mapped_tree
        .evaluate_point(&qtt.site_indices, &[0, 1, 0, 1])
        .unwrap()
        .real();
    let x = 5.0 / 16.0;
    let expected = 2.0 * (1.0 + x) - 3.0 * x * x;
    assert!((value - expected).abs() < 1e-12);
}

#[test]
fn vector_qtt_rejects_zero_components_and_bad_batch_length() {
    let options = InterpolativeQttOptions::default();
    assert!(matches!(
        on_test_engine(|exec| super::interpolate_single_scale_vector(
            exec,
            |_xs| Vec::<f64>::new(),
            0,
            0.0,
            1.0,
            3,
            2,
            &options,
        )),
        Err(InterpolativeQttError::InvalidArgument { .. })
    ));
    assert!(matches!(
        on_test_engine(|exec| super::interpolate_single_scale_vector(
            exec,
            |xs| vec![0.0; xs.len()], // expected 2 * xs.len()
            2,
            0.0,
            1.0,
            3,
            2,
            &options,
        )),
        Err(InterpolativeQttError::BatchLength { .. })
    ));
    assert!(matches!(
        on_test_engine(|exec| super::interpolate_multi_scale_vector(
            exec,
            |xs| vec![0.0; xs.len()],
            2,
            -1.0,
            1.0,
            3,
            2,
            &[0.0],
            &options,
        )),
        Err(InterpolativeQttError::BatchLength { .. })
    ));
    assert!(matches!(
        on_test_engine(|exec| super::interpolate_adaptive_vector(
            exec,
            |xs| vec![0.0; xs.len()],
            2,
            0.0,
            1.0,
            3,
            2,
            1e-6,
            &[],
            &options,
        )),
        Err(InterpolativeQttError::BatchLength { .. })
    ));
}

#[test]
fn single_scale_rejects_non_finite_samples() {
    // With and without compression: the check must not depend on the SVD.
    let compressed = InterpolativeQttOptions::default();
    let uncompressed = InterpolativeQttOptions {
        tolerance: 0.0,
        ..InterpolativeQttOptions::default()
    };
    // Chebyshev-Lobatto nodes include the interval ends, so x = 0 is sampled.
    for options in [&compressed, &uncompressed] {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let f = |x: f64| if x == 0.0 { bad } else { x };
            let g = |x: &[f64]| f(x[0]) + x[1];
            let (lo, hi) = ([0.0; 2], [1.0; 2]);
            let results = [
                interpolate_single_scale(f, 0.0, 1.0, 3, 2, options),
                interpolate_single_scale_nd(g, &lo, &hi, 3, 2, options),
                interpolate_single_scale_sparse(f, 0.0, 1.0, 3, 2, 1, options),
                interpolate_single_scale_sparse_nd(g, &lo, &hi, 3, 2, 1, options),
            ];
            for (constructor, result) in results.into_iter().enumerate() {
                assert!(
                    matches!(result, Err(InterpolativeQttError::NonFinite)),
                    "constructor {constructor}, value {bad}: {result:?}"
                );
            }
        }
        // Only the imaginary part of the second component is bad, at one point.
        let result = on_test_engine(|exec| {
            crate::interpolate_single_scale_vector(
                exec,
                |xs| {
                    xs.iter()
                        .flat_map(|&x| {
                            let im = if x == 1.0 { f64::NAN } else { 0.0 };
                            [Complex64::new(x, 0.0), Complex64::new(x, im)]
                        })
                        .collect()
                },
                2,
                0.0,
                1.0,
                3,
                2,
                options,
            )
        });
        assert!(matches!(result, Err(InterpolativeQttError::NonFinite)));
    }
}

#[test]
fn finite_samples_with_an_overflowing_modulus_are_accepted() {
    let options = InterpolativeQttOptions {
        tolerance: 0.0,
        ..InterpolativeQttOptions::default()
    };
    let large = Complex64::new(1.7e308, 1.7e308);
    assert!(large.norm().is_infinite());
    interpolate_single_scale(|_| large, 0.0, 1.0, 3, 2, &options).unwrap();
}

#[test]
fn adaptive_rejects_nan_when_no_interval_needs_refinement() {
    // NaN never exceeds the tolerance, so the search for intervals to refine does
    // not react to it and the single-scale construction samples it again.
    for tolerance in [0.0, 1.0e-12] {
        let options = InterpolativeQttOptions {
            tolerance,
            ..InterpolativeQttOptions::default()
        };
        let f = |x: f64| if x == 0.0 { f64::NAN } else { x };
        let g = |x: &[f64]| f(x[0]) + x[1];
        let results = [
            interpolate_adaptive(f, 0.0, 1.0, 4, 2, 1.0e-6, &[], &options),
            interpolate_adaptive_nd(g, &[0.0; 2], &[1.0; 2], 4, 2, 1.0e-6, &[], &options),
        ];
        for result in results {
            assert!(
                matches!(result, Err(InterpolativeQttError::NonFinite)),
                "{result:?}"
            );
        }
    }
}
