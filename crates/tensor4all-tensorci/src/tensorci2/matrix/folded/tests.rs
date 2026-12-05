use super::*;
use crate::TCI2Options;
use num_complex::Complex64;

const SHAPE: MatrixShape = MatrixShape { rows: 2, cols: 3 };

/// Scalars the folded-train tests run on.
trait TestScalar: Scalar + TTScalar + PartialEq + std::fmt::Debug {
    fn make(re: f64, im: f64) -> Self;
}

impl TestScalar for f64 {
    fn make(re: f64, _im: f64) -> Self {
        re
    }
}

impl TestScalar for Complex64 {
    fn make(re: f64, im: f64) -> Self {
        Complex64::new(re, im)
    }
}

/// Deterministic, non-trivially rounded core `left x site x right`, so a changed
/// summation order would show up in the low bits.
fn make_core<T: TestScalar>(left: usize, site: usize, right: usize, seed: f64) -> Tensor3<T> {
    let data = (0..left * site * right)
        .map(|i| {
            let t = (i as f64 + seed) * 0.7390851332151607;
            T::make(t.sin() / 3.0, t.cos() / 5.0)
        })
        .collect();
    tensor3_from_data(data, left, site, right).unwrap()
}

/// Unit-boundary chain `[rows, d_1, .., d_L, cols]`; `bonds` is `r_0, .., r_L`.
fn chain<T: TestScalar>(
    shape: MatrixShape,
    dims: &[usize],
    bonds: &[usize],
) -> SimpleTensorTrain<T> {
    assert_eq!(bonds.len(), dims.len() + 1);
    let mut cores = vec![make_core::<T>(1, shape.rows, bonds[0], 1.0)];
    for (k, &d) in dims.iter().enumerate() {
        cores.push(make_core::<T>(bonds[k], d, bonds[k + 1], 2.0 + k as f64));
    }
    cores.push(make_core::<T>(bonds[dims.len()], shape.cols, 1, 9.0));
    SimpleTensorTrain::new(cores).unwrap()
}

/// Folded cores built directly: `bonds` are the internal bonds `r_1, .., r_{L-1}`.
fn folded_cores<T: TestScalar>(dims: &[usize], bonds: &[usize]) -> Vec<Tensor3<T>> {
    assert_eq!(bonds.len() + 1, dims.len());
    let n = dims.len();
    (0..n)
        .map(|k| {
            let left = if k == 0 { SHAPE.rows } else { bonds[k - 1] };
            let right = if k == n - 1 { SHAPE.cols } else { bonds[k] };
            make_core::<T>(left, dims[k], right, 3.0 + k as f64)
        })
        .collect()
}

fn folded_of<T: TestScalar>(dims: &[usize], bonds: &[usize]) -> FoldedMatrixTT<T> {
    FoldedMatrixTT::new(folded_cores(dims, bonds), SHAPE).unwrap()
}

fn is_dimension_mismatch<V: std::fmt::Debug>(result: Result<V>, needle: &str) -> bool {
    match result {
        Err(TCIError::DimensionMismatch { message }) => message.contains(needle),
        _ => false,
    }
}

/// The readout before the storage change: every slab copied out with
/// `slice_site`, then plain column-major products.
fn evaluate_with_copied_slabs<T: TestScalar>(f: &FoldedMatrixTT<T>, x: &[usize]) -> Vec<T> {
    let rows = f.shape().rows;
    let first = f.site_tensor(0);
    let mut current = first.slice_site(x[0]);
    let mut width = first.right_dim();
    for (core, &xk) in f.site_tensors()[1..].iter().zip(&x[1..]) {
        let slab = core.slice_site(xk);
        current = col_major_gemm(&current, rows, width, &slab, core.right_dim());
        width = core.right_dim();
    }
    current
}

/// Element-by-element fold of a chain, summing in the order of the products in
/// `from_tensor_train`: row core first, then column core, ascending index.
fn naive_fold<T: TestScalar>(tt: &SimpleTensorTrain<T>, shape: MatrixShape) -> Vec<Vec<T>> {
    let chain = tt.site_tensors();
    let n = chain.len();
    let (row, col) = (&chain[0], &chain[n - 1]);
    (1..n - 1)
        .map(|k| {
            let core = &chain[k];
            let (l, s, r) = (core.left_dim(), core.site_dim(), core.right_dim());
            let l2 = if k == 1 { shape.rows } else { l };
            let mut stage1 = vec![T::zero(); l2 * s * r];
            for b in 0..r {
                for ss in 0..s {
                    for i in 0..l2 {
                        stage1[i + l2 * (ss + s * b)] = if k == 1 {
                            (0..l).fold(T::zero(), |acc, a| {
                                acc + *row.get3(0, i, a) * *core.get3(a, ss, b)
                            })
                        } else {
                            *core.get3(i, ss, b)
                        };
                    }
                }
            }
            if k != n - 2 {
                return stage1;
            }
            let mut stage2 = vec![T::zero(); l2 * s * shape.cols];
            for j in 0..shape.cols {
                for ss in 0..s {
                    for i in 0..l2 {
                        stage2[i + l2 * (ss + s * j)] = (0..r).fold(T::zero(), |acc, b| {
                            acc + stage1[i + l2 * (ss + s * b)] * *col.get3(b, j, 0)
                        });
                    }
                }
            }
            stage2
        })
        .collect()
}

/// Every physical point of `dims` in lexicographic order.
fn all_points(dims: &[usize]) -> Vec<Vec<usize>> {
    let mut points = vec![vec![]];
    for &d in dims {
        points = points
            .into_iter()
            .flat_map(|prefix| {
                (0..d).map(move |c| {
                    let mut x = prefix.clone();
                    x.push(c);
                    x
                })
            })
            .collect();
    }
    points
}

/// `(physical dims, bonds r_0..r_L)` for `L = 1, 2, 3`.
const CASES: [(&[usize], &[usize]); 3] = [
    (&[3], &[2, 2]),
    (&[3, 4], &[2, 3, 2]),
    (&[3, 2, 4], &[2, 3, 4, 2]),
];

fn new_validates_ends_and_bonds_generic<T: TestScalar>() {
    // Valid: L = 1 and L = 3.
    assert!(FoldedMatrixTT::new(vec![make_core::<T>(2, 4, 3, 1.0)], SHAPE).is_ok());
    assert!(FoldedMatrixTT::new(folded_cores::<T>(&[3, 2, 4], &[3, 5]), SHAPE).is_ok());

    // L == 0.
    assert!(matches!(
        FoldedMatrixTT::<T>::new(vec![], SHAPE),
        Err(TCIError::Empty)
    ));
    // First left is not rows.
    let bad_rows = vec![make_core::<T>(3, 4, 3, 1.0)];
    assert!(is_dimension_mismatch(
        FoldedMatrixTT::new(bad_rows, SHAPE),
        "rows"
    ));
    // Last right is not cols.
    let bad_cols = vec![make_core::<T>(2, 4, 1, 1.0)];
    assert!(is_dimension_mismatch(
        FoldedMatrixTT::new(bad_cols, SHAPE),
        "cols"
    ));
    // Adjacent bonds differ.
    let bad_bond = vec![make_core::<T>(2, 3, 4, 1.0), make_core::<T>(5, 2, 3, 2.0)];
    assert!(is_dimension_mismatch(
        FoldedMatrixTT::new(bad_bond, SHAPE),
        "bond"
    ));
    // A swapped shape is rejected even though the core is otherwise consistent.
    let swapped = vec![make_core::<T>(2, 4, 3, 1.0)];
    assert!(is_dimension_mismatch(
        FoldedMatrixTT::new(swapped, MatrixShape { rows: 3, cols: 2 }),
        "rows"
    ));
}

#[test]
fn new_validates_ends_and_bonds_f64() {
    new_validates_ends_and_bonds_generic::<f64>();
}

#[test]
fn new_validates_ends_and_bonds_complex64() {
    new_validates_ends_and_bonds_generic::<Complex64>();
}

fn from_tensor_train_validates_generic<T: TestScalar>() {
    let good = chain::<T>(SHAPE, &[3, 4], &[2, 3, 2]);
    assert!(FoldedMatrixTT::from_tensor_train(&good, SHAPE).is_ok());

    // Shape against the end sites.
    for wrong in [
        MatrixShape { rows: 3, cols: 3 },
        MatrixShape { rows: 2, cols: 2 },
        MatrixShape { rows: 3, cols: 2 },
    ] {
        assert!(is_dimension_mismatch(
            FoldedMatrixTT::from_tensor_train(&good, wrong),
            "end site dimensions"
        ));
    }

    // Fewer than three cores: L = 0 and a one-core chain.
    let two = SimpleTensorTrain::new(vec![
        make_core::<T>(1, 2, 2, 1.0),
        make_core::<T>(2, 3, 1, 2.0),
    ])
    .unwrap();
    assert!(is_dimension_mismatch(
        FoldedMatrixTT::from_tensor_train(&two, SHAPE),
        "L >= 1"
    ));
    let one = SimpleTensorTrain::new(vec![make_core::<T>(1, 2, 1, 1.0)]).unwrap();
    assert!(is_dimension_mismatch(
        FoldedMatrixTT::from_tensor_train(&one, SHAPE),
        "L >= 1"
    ));

    // A chain broken through `site_tensors_mut`: non-unit boundary bond ...
    let mut broken = good.clone();
    broken.site_tensors_mut()[0] = make_core::<T>(2, 2, 2, 1.0);
    assert!(is_dimension_mismatch(
        FoldedMatrixTT::from_tensor_train(&broken, SHAPE),
        "boundary"
    ));
    let mut broken = good.clone();
    broken.site_tensors_mut()[3] = make_core::<T>(2, 3, 2, 1.0);
    assert!(is_dimension_mismatch(
        FoldedMatrixTT::from_tensor_train(&broken, SHAPE),
        "boundary"
    ));
    // ... a bond next to the row or column core ...
    let mut broken = good.clone();
    broken.site_tensors_mut()[0] = make_core::<T>(1, 2, 5, 1.0);
    assert!(is_dimension_mismatch(
        FoldedMatrixTT::from_tensor_train(&broken, SHAPE),
        "inconsistent"
    ));
    let mut broken = good.clone();
    broken.site_tensors_mut()[3] = make_core::<T>(5, 3, 1, 1.0);
    assert!(is_dimension_mismatch(
        FoldedMatrixTT::from_tensor_train(&broken, SHAPE),
        "inconsistent"
    ));
    // ... and an interior bond, caught by `new` after folding.
    let mut broken = chain::<T>(SHAPE, &[3, 4, 2], &[2, 3, 4, 2]);
    broken.site_tensors_mut()[2] = make_core::<T>(5, 4, 4, 1.0);
    assert!(is_dimension_mismatch(
        FoldedMatrixTT::from_tensor_train(&broken, SHAPE),
        "bond"
    ));
}

#[test]
fn from_tensor_train_validates_f64() {
    from_tensor_train_validates_generic::<f64>();
}

#[test]
fn from_tensor_train_validates_complex64() {
    from_tensor_train_validates_generic::<Complex64>();
}

fn fold_matches_naive_loops_generic<T: TestScalar>() {
    for (dims, bonds) in CASES {
        let tt = chain::<T>(SHAPE, dims, bonds);
        let folded = FoldedMatrixTT::from_tensor_train(&tt, SHAPE).unwrap();
        let expected = naive_fold(&tt, SHAPE);
        assert_eq!(folded.len(), dims.len());
        for (k, core) in folded.site_tensors().iter().enumerate() {
            assert_eq!(
                core.to_col_major_vec(),
                expected[k],
                "core {k}, dims {dims:?}"
            );
        }
    }
}

#[test]
fn fold_matches_naive_loops_f64() {
    fold_matches_naive_loops_generic::<f64>();
}

#[test]
fn fold_matches_naive_loops_complex64() {
    fold_matches_naive_loops_generic::<Complex64>();
}

fn round_trip_generic<T: TestScalar>() {
    // folded -> unfolded -> folded reproduces the cores exactly.
    for (dims, bonds) in CASES {
        let folded =
            FoldedMatrixTT::from_tensor_train(&chain::<T>(SHAPE, dims, bonds), SHAPE).unwrap();
        let tt = folded.to_tensor_train().unwrap();
        assert_eq!(tt.len(), dims.len() + 2);
        let mut site_dims = vec![SHAPE.rows];
        site_dims.extend(dims);
        site_dims.push(SHAPE.cols);
        assert_eq!(tt.site_dims(), site_dims);
        // Row and column sites are identity cores.
        let (row, col) = (tt.site_tensor(0), tt.site_tensor(dims.len() + 1));
        for i in 0..SHAPE.rows {
            for a in 0..SHAPE.rows {
                let want = if i == a { T::one() } else { T::zero() };
                assert_eq!(*row.get3(0, i, a), want);
            }
        }
        for b in 0..SHAPE.cols {
            for j in 0..SHAPE.cols {
                let want = if b == j { T::one() } else { T::zero() };
                assert_eq!(*col.get3(b, j, 0), want);
            }
        }
        let again = FoldedMatrixTT::from_tensor_train(&tt, SHAPE).unwrap();
        assert_eq!(again.site_tensors(), folded.site_tensors(), "{dims:?}");
        assert_eq!(again.shape(), folded.shape());
    }
}

#[test]
fn round_trip_f64() {
    round_trip_generic::<f64>();
}

#[test]
fn round_trip_complex64() {
    round_trip_generic::<Complex64>();
}

/// `1e-10` of the largest entry: the fold only reassociates two products, so
/// the deviation is rounding (~1e-16) and this is loose by six orders.
const FUNCTION_RTOL: f64 = 1e-10;

fn same_function_generic<T: TestScalar>() {
    // unfold(fold(tt)) is a different chain (identity end cores) of the same function.
    for (dims, bonds) in CASES {
        let tt = chain::<T>(SHAPE, dims, bonds);
        let folded = FoldedMatrixTT::from_tensor_train(&tt, SHAPE).unwrap();
        let back = folded.to_tensor_train().unwrap();
        let mut scale = 0.0_f64;
        let mut worst = 0.0_f64;
        for x in all_points(dims) {
            let m = folded.evaluate(&x).unwrap();
            for j in 0..SHAPE.cols {
                for i in 0..SHAPE.rows {
                    let mut point = vec![i];
                    point.extend(&x);
                    point.push(j);
                    let want = tt.evaluate(&point).unwrap();
                    let unfolded = back.evaluate(&point).unwrap();
                    scale = scale.max(want.abs_sq().sqrt());
                    worst = worst
                        .max((want - unfolded).abs_sq().sqrt())
                        .max((want - m[[i, j]]).abs_sq().sqrt());
                }
            }
        }
        assert!(scale > 0.0);
        assert!(
            worst < FUNCTION_RTOL * scale,
            "dims {dims:?}: deviation {worst}, scale {scale}"
        );
        // The cores are not the original ones: the row core is absorbed.
        assert_ne!(back.site_tensor(0), tt.site_tensor(0));
    }
}

#[test]
fn same_function_after_fold_and_unfold_f64() {
    same_function_generic::<f64>();
}

#[test]
fn same_function_after_fold_and_unfold_complex64() {
    same_function_generic::<Complex64>();
}

fn evaluate_equals_copied_slab_readout_generic<T: TestScalar>() {
    for (dims, bonds) in CASES {
        let folded =
            FoldedMatrixTT::from_tensor_train(&chain::<T>(SHAPE, dims, bonds), SHAPE).unwrap();
        for x in all_points(dims) {
            let got = folded.evaluate(&x).unwrap();
            assert_eq!(
                got.as_col_major_slice(),
                &evaluate_with_copied_slabs(&folded, &x)[..],
                "dims {dims:?}, x = {x:?}"
            );
        }
    }
}

#[test]
fn evaluate_equals_copied_slab_readout_f64() {
    evaluate_equals_copied_slab_readout_generic::<f64>();
}

#[test]
fn evaluate_equals_copied_slab_readout_complex64() {
    evaluate_equals_copied_slab_readout_generic::<Complex64>();
}

#[test]
fn evaluate_f64_is_bit_identical_to_copied_slab_readout() {
    for (dims, bonds) in CASES {
        let folded = folded_of::<f64>(dims, &bonds[1..bonds.len() - 1]);
        for x in all_points(dims) {
            let got = folded.evaluate(&x).unwrap();
            let want = evaluate_with_copied_slabs(&folded, &x);
            let got_bits: Vec<u64> = got
                .as_col_major_slice()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let want_bits: Vec<u64> = want.iter().map(|v| v.to_bits()).collect();
            assert_eq!(got_bits, want_bits, "dims {dims:?}, x = {x:?}");
        }
    }
}

fn site_tensors_borrow_generic<T: TestScalar>() {
    let folded = folded_of::<T>(&[3, 2, 4], &[3, 5]);
    let borrowed = folded.site_tensors();
    assert_eq!(borrowed.len(), 3);
    for (k, core) in borrowed.iter().enumerate() {
        assert!(std::ptr::eq(core, folded.site_tensor(k)));
    }
    // The slice views the stored cores, not copies of them.
    let buffers: Vec<*const T> = borrowed
        .iter()
        .map(|c| c.as_col_major_slice().unwrap().as_ptr())
        .collect();
    let snapshot: Vec<Vec<T>> = borrowed.iter().map(|c| c.to_col_major_vec()).collect();
    let owned = folded.into_site_tensors();
    assert_eq!(owned.len(), 3);
    for (k, core) in owned.iter().enumerate() {
        assert_eq!(core.as_col_major_slice().unwrap().as_ptr(), buffers[k]);
        assert_eq!(core.to_col_major_vec(), snapshot[k]);
    }
    // `new` accepts the owned cores back.
    let rebuilt = FoldedMatrixTT::new(owned, SHAPE).unwrap();
    assert_eq!(rebuilt.core_dims(), vec![[2, 3, 3], [3, 2, 5], [5, 4, 3]]);
}

#[test]
fn site_tensors_borrow_f64() {
    site_tensors_borrow_generic::<f64>();
}

#[test]
fn site_tensors_borrow_complex64() {
    site_tensors_borrow_generic::<Complex64>();
}

#[test]
fn links_ranks_and_dims_for_one_two_and_three_cores() {
    // L == 1: no internal bond.
    let one = folded_of::<f64>(&[4], &[]);
    assert_eq!(one.len(), 1);
    assert!(!one.is_empty());
    assert!(one.link_dims().is_empty());
    assert_eq!(one.rank(), 1);
    assert_eq!(one.site_dims(), vec![4]);
    assert_eq!(one.site_dim(0).unwrap(), 4);
    assert_eq!(one.core_dims(), vec![[2, 4, 3]]);

    // L == 2.
    let two = folded_of::<f64>(&[3, 4], &[5]);
    assert_eq!(two.link_dims(), vec![5]);
    assert_eq!(two.link_dim(0).unwrap(), 5);
    assert_eq!(two.rank(), 5);
    assert_eq!((two.site_dim(0).unwrap(), two.site_dim(1).unwrap()), (3, 4));

    // L == 3: rank is the maximum internal bond, not an end leg.
    let three = folded_of::<f64>(&[2, 3, 2], &[4, 6]);
    assert_eq!(three.link_dims(), vec![4, 6]);
    assert_eq!(
        (three.link_dim(0).unwrap(), three.link_dim(1).unwrap()),
        (4, 6)
    );
    assert_eq!(three.rank(), 6);
    assert_eq!(three.core_dims(), vec![[2, 2, 4], [4, 3, 6], [6, 2, 3]]);
    // The end legs (rows = 2, cols = 3) never count as a bond.
    let small = folded_of::<f64>(&[2, 3], &[1]);
    assert_eq!(small.rank(), 1);
}

#[test]
fn retained_bytes_counts_core_numbers() {
    let folded = folded_of::<Complex64>(&[3, 4], &[5]);
    let numbers: usize = folded.core_dims().iter().map(|[l, s, r]| l * s * r).sum();
    assert_eq!(numbers, 2 * 3 * 5 + 5 * 4 * 3);
    assert_eq!(
        folded.retained_bytes(),
        numbers * std::mem::size_of::<Complex64>()
    );
}

#[test]
#[should_panic]
fn site_tensor_panics_out_of_range() {
    let folded = folded_of::<f64>(&[3, 4], &[5]);
    let _ = folded.site_tensor(2);
}

#[test]
fn link_dim_rejects_invalid_links() {
    use tensor4all_simplett::SimpleTensorTrainError;

    let folded = folded_of::<f64>(&[3, 4], &[5]);
    assert_eq!(folded.link_dim(0).unwrap(), 5);
    // i == len - 1 is a valid site but not a valid link.
    for i in [1, 2, usize::MAX] {
        match folded.link_dim(i) {
            Err(TCIError::SimpleTensorTrain(SimpleTensorTrainError::IndexOutOfBounds {
                site,
                index,
                max,
            })) => assert_eq!((site, index, max), (i, i, 2)),
            other => panic!("expected IndexOutOfBounds for link {i}, got {other:?}"),
        }
    }

    // A single core has no link at all.
    let one = folded_of::<f64>(&[4], &[]);
    assert!(one.link_dim(0).is_err());
}

#[test]
fn site_dim_rejects_invalid_sites() {
    use tensor4all_simplett::SimpleTensorTrainError;

    let folded = folded_of::<f64>(&[3, 4], &[5]);
    assert_eq!(folded.site_dim(1).unwrap(), 4);
    for i in [2, usize::MAX] {
        match folded.site_dim(i) {
            Err(TCIError::SimpleTensorTrain(SimpleTensorTrainError::IndexOutOfBounds {
                site,
                index,
                max,
            })) => assert_eq!((site, index, max), (i, i, 2)),
            other => panic!("expected IndexOutOfBounds for site {i}, got {other:?}"),
        }
    }
}

fn scalar_fit() -> TCI2OptimizationResult<f64> {
    crate::crossinterpolate2::<f64, _, fn(&[Vec<usize>]) -> Vec<f64>>(
        |x: &Vec<usize>| x.iter().map(|&c| 1.0 + c as f64).product::<f64>() + x[0] as f64,
        None,
        vec![3, 2, 4],
        vec![],
        TCI2Options {
            seed: Some(5),
            tolerance: 1e-12,
            ..TCI2Options::default()
        },
    )
    .unwrap()
}

#[test]
fn scalar_fit_folds_to_a_one_by_one_train_with_the_same_values() {
    let fit = scalar_fit();
    let tt = fit.tci.to_tensor_train().unwrap();
    let folded = fit.to_folded().unwrap();
    assert_eq!(folded.shape(), MatrixShape { rows: 1, cols: 1 });
    for x in all_points(&[3, 2, 4]) {
        let m = folded.evaluate(&x).unwrap();
        assert_eq!(m[[0, 0]], tt.evaluate(&x).unwrap());
    }
}

#[test]
fn scalar_fit_fold_keeps_length_and_dimensions() {
    let fit = scalar_fit();
    let tt = fit.tci.to_tensor_train().unwrap();
    let folded = fit.to_folded().unwrap();
    assert_eq!(folded.len(), tt.len());
    assert_eq!(folded.site_dims(), tt.site_dims());
    assert_eq!(folded.link_dims(), tt.link_dims());
}

#[test]
fn scalar_fit_fold_unfolds_to_the_padded_chain() {
    let fit = scalar_fit();
    let tt = fit.tci.to_tensor_train().unwrap();
    let chain = fit.to_folded().unwrap().to_tensor_train().unwrap();
    assert_eq!(chain.len(), tt.len() + 2);
    assert_eq!(chain.site_dims()[0], 1);
    assert_eq!(chain.site_dims()[tt.len() + 1], 1);
    for x in all_points(&[3, 2, 4]) {
        let mut padded = vec![0];
        padded.extend(&x);
        padded.push(0);
        let got = chain.evaluate(&padded).unwrap();
        assert!((got - tt.evaluate(&x).unwrap()).abs() < 1e-12);
    }
}

#[test]
fn scalar_fit_fold_reports_the_to_tensor_train_error_without_site_tensors() {
    let mut fit = scalar_fit();
    fit.tci.invalidate_site_tensors();
    let expected = fit.tci.to_tensor_train().unwrap_err();
    let got = fit.to_folded().unwrap_err();
    assert_eq!(got.to_string(), expected.to_string());
}
