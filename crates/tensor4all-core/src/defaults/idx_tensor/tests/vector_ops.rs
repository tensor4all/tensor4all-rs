use super::*;

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-14 * expected.abs(),
        "{actual:e} != {expected:e}"
    );
}

fn check_dense_vectors<T: StorageScalar + std::fmt::Debug>() {
    let indices = vec![DynIndex::new_dyn(2)];
    let x = vec![
        T::from_widened_parts(1.0, 2.0),
        T::from_widened_parts(3.0, -4.0),
    ];
    let y = vec![
        T::from_widened_parts(5.0, -1.0),
        T::from_widened_parts(-2.0, 3.0),
    ];
    let scaled = vec![
        T::from_widened_parts(2.0, 4.0),
        T::from_widened_parts(6.0, -8.0),
    ];
    let combined = vec![
        T::from_widened_parts(-3.0, 5.0),
        T::from_widened_parts(8.0, -11.0),
    ];
    let expected_squared: f64 = if T::IS_COMPLEX { 30.0 } else { 10.0 };
    let expected_dot = if T::IS_COMPLEX {
        Complex64::new(-15.0, -10.0)
    } else {
        Complex64::new(-1.0, 0.0)
    };
    for (lhs, rhs) in [
        (
            IdxTensor::from_dense(indices.clone(), x.clone()).unwrap(),
            IdxTensor::from_dense(indices.clone(), y.clone()).unwrap(),
        ),
        (
            IdxTensor::from_dense_compact(indices.clone(), x.clone()).unwrap(),
            IdxTensor::from_dense_compact(indices.clone(), y.clone()).unwrap(),
        ),
    ] {
        let dtype = lhs.scalar_dtype().unwrap();
        assert_close(
            lhs.try_dense_norm::<true>(dtype, "norm_squared")
                .unwrap()
                .unwrap(),
            expected_squared,
        );
        assert_close(lhs.norm_squared().unwrap(), expected_squared);
        assert_close(lhs.norm().unwrap(), expected_squared.sqrt());
        let scale = lhs.scale(2.0.into()).unwrap();
        assert_eq!(scale.dense_host_values::<T>().unwrap(), scaled);
        assert_eq!(
            matches!(scale.storage, IdxTensorStorage::Compact(_)),
            matches!(lhs.storage, IdxTensorStorage::Materialized(_))
        );
        assert_close(scale.norm_squared().unwrap(), 4.0 * expected_squared);
        let axpby = lhs.axpby(2.0.into(), &rhs, (-1.0).into()).unwrap();
        assert_eq!(axpby.dense_host_values::<T>().unwrap(), combined);
        assert_eq!(
            Complex64::from(lhs.inner_product(&rhs).unwrap()),
            expected_dot
        );
        assert_eq!(
            lhs.inner_product(&rhs)
                .unwrap()
                .as_tensor()
                .unwrap()
                .scalar_dtype()
                .unwrap(),
            dtype
        );
        assert!(lhs.try_dense_scale(&2.0.into()).is_some());
        assert!(lhs.try_dense_inner_product(&rhs).is_some());
        assert_eq!(
            lhs.try_dense_axpby(&2.0.into(), &rhs, &(-1.0).into())
                .is_some(),
            matches!(lhs.storage, IdxTensorStorage::Eager { .. })
        );
    }
}

#[test]
fn dense_vectors_all_floating_dtypes() {
    check_dense_vectors::<f64>();
    check_dense_vectors::<f32>();
    check_dense_vectors::<Complex64>();
    check_dense_vectors::<Complex32>();
}

/// A pair holding the same indices in another order takes the dense kernels
/// and gives what the same pair gives with `rhs` first put in `lhs`'s order.
fn check_pair_in_another_order<T: StorageScalar + std::fmt::Debug>() {
    let (i, j, k) = (
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(3),
        DynIndex::new_dyn(4),
    );
    let value = |n: usize, shift: f64| T::from_widened_parts(n as f64 + shift, 2.0 - n as f64);
    // Column-major [i, j, k]: entry (a, b, c) sits at a + 2 b + 6 c.
    let x: Vec<T> = (0..24).map(|n| value(n, 0.5)).collect();
    let y_ijk: Vec<T> = (0..24).map(|n| value(n, -3.0)).collect();
    // The same y stored as [k, i, j]: entry (c, a, b) sits at c + 4 a + 8 b.
    let mut y_kij = vec![y_ijk[0]; 24];
    for (a, b, c) in (0..2).flat_map(|a| (0..3).flat_map(move |b| (0..4).map(move |c| (a, b, c)))) {
        y_kij[c + 4 * a + 8 * b] = y_ijk[a + 2 * b + 6 * c];
    }
    let ijk = vec![i.clone(), j.clone(), k.clone()];
    let kij = vec![k, i, j];
    let (a, b) = (AnyScalar::new_real(2.0), AnyScalar::new_real(-1.5));
    for (lhs, rhs, aligned) in [
        (
            IdxTensor::from_dense(ijk.clone(), x.clone()).unwrap(),
            IdxTensor::from_dense(kij.clone(), y_kij.clone()).unwrap(),
            IdxTensor::from_dense(ijk.clone(), y_ijk.clone()).unwrap(),
        ),
        (
            IdxTensor::from_dense_compact(ijk.clone(), x.clone()).unwrap(),
            IdxTensor::from_dense_compact(kij.clone(), y_kij.clone()).unwrap(),
            IdxTensor::from_dense_compact(ijk.clone(), y_ijk.clone()).unwrap(),
        ),
    ] {
        let combined = lhs.axpby(a.clone(), &rhs, b.clone()).unwrap();
        assert_eq!(combined.indices(), lhs.indices());
        let expected: Vec<T> = x
            .iter()
            .zip(&y_ijk)
            .map(|(&x, &y)| {
                T::from_widened_parts(2.0, 0.0) * x + T::from_widened_parts(-1.5, 0.0) * y
            })
            .collect();
        assert_eq!(combined.dense_host_values::<T>().unwrap(), expected);
        // `add` and `sub` reach the same kernel, in `lhs`'s order.
        for (result, sign) in [
            (lhs.add(&rhs).unwrap(), 1.0),
            (lhs.sub(&rhs).unwrap(), -1.0),
        ] {
            assert_eq!(result.indices(), lhs.indices());
            let expected: Vec<T> = x
                .iter()
                .zip(&y_ijk)
                .map(|(&x, &y)| {
                    T::from_widened_parts(1.0, 0.0) * x + T::from_widened_parts(sign, 0.0) * y
                })
                .collect();
            assert_eq!(result.dense_host_values::<T>().unwrap(), expected);
        }
        // Unlike a same-order pair, two materialized operands in different
        // orders never reach the compact-storage kernel, so they take the
        // dense one too.
        assert!(lhs.try_dense_axpby(&a, &rhs, &b).is_some());
        assert!(lhs.try_dense_inner_product(&rhs).is_some());
        assert_eq!(
            Complex64::from(lhs.inner_product(&rhs).unwrap()),
            Complex64::from(lhs.inner_product(&aligned).unwrap())
        );
    }
}

#[test]
fn pair_in_another_order_all_floating_dtypes() {
    check_pair_in_another_order::<f64>();
    check_pair_in_another_order::<f32>();
    check_pair_in_another_order::<Complex64>();
    check_pair_in_another_order::<Complex32>();
}

#[test]
fn pair_in_another_order_matches_whole_index_identity() {
    let i = DynIndex::new_dyn(2);
    let j = DynIndex::new_dyn(3);
    let x_values: Vec<f64> = (1..=6).map(f64::from).collect();
    // `x` transposed: column-major [j, i].
    let y_values = vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0];
    let x = IdxTensor::from_dense(vec![i.clone(), j.clone()], x_values.clone()).unwrap();
    let one = AnyScalar::new_real(1.0);

    // Same id as `j` but another prime level, tag set or dimension: `y` is not
    // a permutation of `x`'s indices, and the general path reports it.
    let mut j_tagged = j.clone();
    j_tagged.tags = crate::TagSet::from_tags(&["other"]).unwrap();
    let mut j_wider = j.clone();
    j_wider.dim = 4;
    for other_j in [j.prime(), j_tagged, j_wider] {
        let len = 2 * other_j.dim();
        let y = IdxTensor::from_dense(vec![other_j, i.clone()], vec![1.0_f64; len]).unwrap();
        assert!(x.vector_pair_order(&y).is_none());
        assert!(x.try_dense_axpby(&one, &y, &one).is_none());
        assert!(x.try_dense_inner_product(&y).is_none());
        assert!(x.axpby(one.clone(), &y, one.clone()).is_err());
        assert!(x.add(&y).is_err());
        assert!(x.sub(&y).is_err());
    }

    // A primed index is an index like any other: [i, j'] against [j', i].
    let xp = IdxTensor::from_dense(vec![i.clone(), j.prime()], x_values.clone()).unwrap();
    let yp = IdxTensor::from_dense(vec![j.prime(), i.clone()], y_values).unwrap();
    assert!(xp.try_dense_axpby(&one, &yp, &one).is_some());
    assert_eq!(
        xp.add(&yp).unwrap().to_vec::<f64>().unwrap(),
        x_values.iter().map(|v| 2.0 * v).collect::<Vec<_>>()
    );
    assert_eq!(xp.inner_product(&yp).unwrap().real(), 91.0);

    // `other` repeating an index of `self`'s is no permutation of it.
    let k = DynIndex::new_dyn(2);
    let ik = IdxTensor::from_dense(vec![i.clone(), k.clone()], vec![1.0_f64; 4]).unwrap();
    let repeated = IdxTensor::from_dense(vec![k.clone(), i.clone()], vec![1.0_f64; 4])
        .unwrap()
        .replaceind(&k, &i)
        .unwrap();
    assert!(ik.vector_pair_order(&repeated).is_none());
    assert!(ik.try_dense_axpby(&one, &repeated, &one).is_none());
    assert!(ik.add(&repeated).is_err());
    assert!(ik.sub(&repeated).is_err());
}

#[test]
fn structured_pairs_in_another_order_skip_stride_planning() {
    // Diagonal operands in another order: no gather is planned for them, since
    // only dense payloads are gathered.
    let indices: Vec<DynIndex> = (0..4).map(|_| DynIndex::new_dyn(3)).collect();
    let rotated = vec![
        indices[3].clone(),
        indices[0].clone(),
        indices[1].clone(),
        indices[2].clone(),
    ];
    let x = IdxTensor::from_diag(indices, vec![1.0_f64; 3]).unwrap();
    let y = IdxTensor::from_diag(rotated, vec![2.0_f64; 3]).unwrap();
    let one = AnyScalar::new_real(1.0);
    assert!(x.vector_pair_order(&y).is_none());
    assert!(x.try_dense_axpby(&one, &y, &one).is_none());
    assert!(x.try_dense_inner_product(&y).is_none());

    // Small diagonal pairs in another order keep the general path's results.
    let (i, j) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    let x = IdxTensor::from_diag(vec![i.clone(), j.clone()], vec![3.0_f64, 4.0]).unwrap();
    let y = IdxTensor::from_diag(vec![j, i], vec![3.0_f64, 4.0]).unwrap();
    assert!(x.vector_pair_order(&y).is_none());
    assert_eq!(
        x.axpby(2.0.into(), &y, (-1.0).into())
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        vec![3.0, 0.0, 0.0, 4.0]
    );
    assert_eq!(x.inner_product(&y).unwrap().real(), 25.0);
}

#[test]
fn col_major_strides_reports_overflow() {
    use super::super::vector_ops::col_major_strides;
    assert_eq!(col_major_strides(&[2, 3, 4]), Some(vec![1, 2, 6]));
    assert_eq!(col_major_strides(&[]), Some(vec![]));
    assert_eq!(col_major_strides(&[usize::MAX, 2]), None);
    assert_eq!(col_major_strides(&[100_000; 4]), None);
}

#[test]
fn gather_strided_transposes_and_handles_empty_shapes() {
    use super::super::vector_ops::gather_strided;
    // A 2 x 3 column-major matrix read as its 3 x 2 transpose.
    let values = [1, 2, 3, 4, 5, 6];
    assert_eq!(
        gather_strided(&values, &[3, 2], &[2, 1]),
        vec![1, 3, 5, 2, 4, 6]
    );
    // Identity strides return the payload unchanged.
    assert_eq!(gather_strided(&values, &[2, 3], &[1, 2]), values.to_vec());
    // One axis.
    assert_eq!(gather_strided(&values[..3], &[3], &[1]), vec![1, 2, 3]);
    // Rank 0: the single entry.
    assert_eq!(gather_strided(&[7], &[], &[]), vec![7]);
    // A zero-length axis anywhere: no entries.
    assert!(gather_strided::<i32>(&[], &[0, 3], &[3, 1]).is_empty());
    assert!(gather_strided::<i32>(&[], &[3, 0], &[1, 3]).is_empty());
}

#[test]
fn complex_coefficients_and_dtype_promotion() {
    let i = DynIndex::new_dyn(2);
    let real = IdxTensor::from_dense(vec![i.clone()], vec![1.0_f32, 2.0]).unwrap();
    let complex = IdxTensor::from_dense(
        vec![i.clone()],
        vec![Complex32::new(1.0, 2.0), Complex32::new(3.0, -4.0)],
    )
    .unwrap();
    let alpha = AnyScalar::new_complex(2.0, -1.0);
    assert!(real.try_dense_scale(&alpha).is_none());
    assert_eq!(
        real.scale(alpha.clone())
            .unwrap()
            .to_vec::<Complex32>()
            .unwrap(),
        vec![Complex32::new(2.0, -1.0), Complex32::new(4.0, -2.0)]
    );
    assert_eq!(
        complex
            .scale(alpha.clone())
            .unwrap()
            .to_vec::<Complex32>()
            .unwrap(),
        vec![Complex32::new(4.0, 3.0), Complex32::new(2.0, -11.0)]
    );
    assert_eq!(
        complex
            .axpby(alpha, &complex, 1.0.into())
            .unwrap()
            .to_vec::<Complex32>()
            .unwrap(),
        vec![Complex32::new(5.0, 5.0), Complex32::new(5.0, -15.0)]
    );
    let wide = IdxTensor::from_dense(vec![i], vec![3.0_f64, 4.0]).unwrap();
    assert_eq!(real.inner_product(&wide).unwrap().real(), 11.0);
}

#[test]
fn dense_norm_extreme_and_nonfinite_values() {
    let i = DynIndex::new_dyn(2);
    for scale in [1e200, 1e-200, 1e-155] {
        for tensor in [
            IdxTensor::from_dense(vec![i.clone()], vec![3.0 * scale, 4.0 * scale]).unwrap(),
            IdxTensor::from_dense_compact(
                vec![i.clone()],
                vec![
                    Complex64::new(3.0 * scale, 4.0 * scale),
                    Complex64::new(0.0, 0.0),
                ],
            )
            .unwrap(),
        ] {
            assert_close(tensor.norm().unwrap(), 5.0 * scale);
            let expected = (5.0 * scale) * (5.0 * scale);
            if expected.is_infinite() || expected == 0.0 {
                assert_eq!(tensor.norm_squared().unwrap(), expected);
            } else {
                assert_close(tensor.norm_squared().unwrap(), expected);
            }
        }
    }
    let tiny = IdxTensor::from_dense(vec![DynIndex::new_dyn(16)], vec![1e-162_f64; 16]).unwrap();
    assert_eq!(tiny.norm_squared().unwrap(), (4e-162_f64).powi(2));
    assert_close(tiny.norm().unwrap(), 4e-162);
    for data in [vec![0.0_f64; 2], vec![f64::INFINITY, f64::NEG_INFINITY]] {
        let expected = data[0].abs();
        let x = IdxTensor::from_dense(vec![i.clone()], data).unwrap();
        assert_eq!(x.norm().unwrap(), expected);
        assert_eq!(x.norm_squared().unwrap(), expected);
    }
    let infinite = IdxTensor::from_dense(
        vec![i.clone()],
        vec![
            Complex64::new(f64::INFINITY, 2.0),
            Complex64::new(3.0, f64::NEG_INFINITY),
        ],
    )
    .unwrap();
    assert_eq!(infinite.norm().unwrap(), f64::INFINITY);
    assert_eq!(infinite.norm_squared().unwrap(), f64::INFINITY);
    for tensor in [
        IdxTensor::from_dense(vec![i.clone()], vec![1.0_f64, f64::NAN]).unwrap(),
        IdxTensor::from_dense_compact(
            vec![i.clone()],
            vec![
                Complex64::new(f64::INFINITY, f64::NAN),
                Complex64::new(0.0, 0.0),
            ],
        )
        .unwrap(),
        IdxTensor::from_dense(vec![i.clone()], vec![f32::INFINITY, f32::NAN]).unwrap(),
        IdxTensor::from_dense(vec![i], vec![Complex32::new(f32::NAN, f32::INFINITY); 2]).unwrap(),
    ] {
        assert!(matches!(
            tensor.norm(),
            Err(IdxTensorError::NaNInput { operation: "norm" })
        ));
        assert!(matches!(
            tensor.norm_squared(),
            Err(IdxTensorError::NaNInput {
                operation: "norm_squared"
            })
        ));
    }
}

#[test]
fn dense_nonfinite_arithmetic_matches_general_path() {
    let x = IdxTensor::from_dense(
        vec![DynIndex::new_dyn(3)],
        vec![
            Complex64::new(f64::INFINITY, 2.0),
            Complex64::new(1.0, f64::NAN),
            Complex64::new(-3.0, 4.0),
        ],
    )
    .unwrap();
    let assert_component = |actual: f64, expected: f64| {
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else {
            assert_eq!(actual, expected);
        }
    };
    for coefficient in [0.0.into(), 1.0.into(), AnyScalar::new_complex(2.0, -1.0)] {
        let expected = IdxTensor {
            indices: x.indices.clone(),
            storage: x.storage.scale_eager_payload(&coefficient).unwrap(),
            eager_cache: IdxTensor::empty_eager_cache(),
        };
        let actual = x.scale(coefficient).unwrap();
        for (actual, expected) in actual
            .to_vec::<Complex64>()
            .unwrap()
            .into_iter()
            .zip(expected.to_vec::<Complex64>().unwrap())
        {
            assert_component(actual.re, expected.re);
            assert_component(actual.im, expected.im);
        }
    }
    assert!(x.try_dense_inner_product(&x).is_none());
    let expected = super::super::super::contract::contract_pair_with_operand_options(
        &x,
        &x,
        PairwiseContractionOptions::new().with_lhs_conj(true),
    )
    .unwrap()
    .sum()
    .unwrap();
    let actual = x.inner_product(&x).unwrap();
    assert_component(actual.real(), expected.real());
    assert_component(actual.imag(), expected.imag());
}

#[test]
fn permuted_and_strided_vectors_use_general_arithmetic() {
    let x = IdxTensor::from_dense(
        vec![DynIndex::new_dyn(2), DynIndex::new_dyn(3)],
        vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0],
    )
    .unwrap();
    let view = x.permute(&[1, 0]).unwrap();
    assert!(view.try_dense_norm::<false>(DType::F64, "norm").is_none());
    assert!(view.try_dense_scale(&2.0.into()).is_none());
    assert!(view.try_dense_inner_product(&view).is_none());
    assert!(x.try_dense_axpby(&1.0.into(), &view, &2.0.into()).is_none());
    assert_close(view.norm_squared().unwrap(), 91.0);
    assert_close(view.norm().unwrap(), 91.0_f64.sqrt());
    assert_eq!(
        view.scale(2.0.into()).unwrap().to_vec::<f64>().unwrap(),
        vec![2.0, 6.0, 10.0, 4.0, 8.0, 12.0]
    );
    assert_eq!(
        x.axpby(1.0.into(), &view, 2.0.into())
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        vec![3.0, 6.0, 9.0, 12.0, 15.0, 18.0]
    );
    assert_close(x.inner_product(&view).unwrap().real(), 91.0);
    assert_close(view.inner_product(&view).unwrap().real(), 91.0);
}

#[test]
fn structured_and_deferred_vectors_use_general_path() {
    let indices = vec![DynIndex::new_dyn(2), DynIndex::new_dyn(2)];
    let diagonal = IdxTensor::from_diag(indices.clone(), vec![3.0_f64, 4.0]).unwrap();
    assert!(diagonal.try_dense_scale(&2.0.into()).is_none());
    assert_eq!(diagonal.norm().unwrap(), 5.0);
    assert_eq!(diagonal.norm_squared().unwrap(), 25.0);
    assert_eq!(
        diagonal.scale(2.0.into()).unwrap().to_vec::<f64>().unwrap(),
        vec![6.0, 0.0, 0.0, 8.0]
    );
    assert_eq!(
        diagonal
            .axpby(2.0.into(), &diagonal, (-1.0).into())
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        vec![3.0, 0.0, 0.0, 4.0]
    );
    assert_eq!(diagonal.inner_product(&diagonal).unwrap().real(), 25.0);
    let mut broken = IdxTensor::from_dense(indices, vec![1.0_f64; 4]).unwrap();
    broken.storage = broken
        .storage
        .clone()
        .with_deferred_error(TensorStorageError::Conjugation {
            source: Arc::new(std::io::Error::other("deferred test failure")),
        });
    assert!(broken.norm().is_err());
    assert!(broken.norm_squared().is_err());
    assert!(broken.scale(2.0.into()).is_err());
    assert!(broken.axpby(1.0.into(), &broken, 1.0.into()).is_err());
    assert!(broken.inner_product(&broken).is_err());
}

#[test]
fn tracked_operands_and_coefficients_keep_gradient_paths() {
    let i = DynIndex::new_dyn(2);
    let x = IdxTensor::from_dense(vec![i.clone()], vec![3.0_f64, 4.0])
        .unwrap()
        .enable_grad()
        .unwrap();
    let y = IdxTensor::from_dense(vec![i], vec![1.0_f64, 2.0]).unwrap();
    let a = AnyScalar::new_real(2.0).enable_grad().unwrap();
    assert!(x
        .try_dense_norm::<true>(DType::F64, "norm_squared")
        .is_none());
    assert_eq!(x.norm().unwrap(), 5.0);
    assert_eq!(x.norm_squared().unwrap(), 25.0);
    let scaled = y.scale(a.clone()).unwrap();
    assert_eq!(scaled.to_vec::<f64>().unwrap(), vec![2.0, 4.0]);
    scaled.sum().unwrap().backward().unwrap();
    assert_eq!(a.grad().unwrap().unwrap().real(), 3.0);
    a.clear_grad().unwrap();
    let coefficient_combined = y.axpby(a.clone(), &y, 3.0.into()).unwrap();
    assert_eq!(
        coefficient_combined.to_vec::<f64>().unwrap(),
        vec![5.0, 10.0]
    );
    coefficient_combined.sum().unwrap().backward().unwrap();
    assert_eq!(a.grad().unwrap().unwrap().real(), 3.0);
    let combined = x.axpby(2.0.into(), &y, 3.0.into()).unwrap();
    assert_eq!(combined.to_vec::<f64>().unwrap(), vec![9.0, 14.0]);
    let loss = combined.inner_product(&y).unwrap();
    assert_eq!(loss.real(), 37.0);
    loss.backward().unwrap();
    assert_eq!(
        x.grad().unwrap().unwrap().to_vec::<f64>().unwrap(),
        vec![2.0, 4.0]
    );
}

#[test]
fn dense_vectors_preserve_runtime_ownership_and_mismatch_errors() {
    let context = ExecutionContext::Cpu(Arc::new(CpuExecutionContext::from_backend(
        tensor4all_tensorbackend::CpuBackend::with_threads(1).unwrap(),
    )));
    let index = DynIndex::new_dyn(2);
    let a = IdxTensor::from_dense_in(&context, vec![index.clone()], vec![1.0_f64, 2.0]).unwrap();
    let b = IdxTensor::from_dense_in(&context, vec![index.clone()], vec![3.0_f64, 4.0]).unwrap();
    let result = a.axpby(1.0.into(), &b, 1.0.into()).unwrap();
    result.validate_context(&context).unwrap();
    assert_eq!(result.to_vec::<f64>().unwrap(), vec![4.0, 6.0]);
    let scalar = a.inner_product(&b).unwrap();
    scalar
        .as_tensor()
        .unwrap()
        .validate_context(&context)
        .unwrap();
    assert_eq!(scalar.real(), 11.0);
    let foreign = IdxTensor::from_dense(vec![index], vec![3.0_f64, 4.0]).unwrap();
    assert!(a.try_dense_inner_product(&foreign).is_none());
    assert!(a.inner_product(&foreign).is_err());
    assert!(a
        .try_dense_axpby(&1.0.into(), &foreign, &1.0.into())
        .is_none());
    assert!(a.axpby(1.0.into(), &foreign, 1.0.into()).is_err());
}

#[test]
fn pair_fast_paths_require_identical_unique_index_spaces() {
    let i = DynIndex::new_dyn(2);
    let j = DynIndex::new_dyn(2);
    let x = IdxTensor::from_dense(vec![i.clone()], vec![1.0_f64, 2.0]).unwrap();
    let y = IdxTensor::from_dense(vec![j.clone()], vec![3.0_f64, 4.0]).unwrap();
    assert!(x.try_dense_inner_product(&y).is_none());
    assert_eq!(x.inner_product(&y).unwrap().real(), 21.0);
    assert!(x.axpby(1.0.into(), &y, 1.0.into()).is_err());
    let repeated = IdxTensor::from_dense(vec![i.clone(), j.clone()], vec![1.0_f64; 4])
        .unwrap()
        .replaceind(&j, &i)
        .unwrap();
    assert!(repeated.try_dense_inner_product(&repeated).is_none());
    assert!(repeated.axpby(1.0.into(), &repeated, 1.0.into()).is_err());
}

#[test]
fn coefficients_published_without_a_runtime_use_general_adoption() {
    let x = IdxTensor::from_dense(vec![DynIndex::new_dyn(2)], vec![3.0_f64, 4.0]).unwrap();
    let coefficient = || {
        AnyScalar::from_published(
            2.0_f64,
            IdxTensor::from_dense_compact(vec![], vec![2.0_f64]).unwrap(),
        )
    };
    assert!(x.try_dense_scale(&coefficient()).is_none());
    assert!(x.try_dense_axpby(&coefficient(), &x, &1.0.into()).is_none());
    assert_eq!(
        x.scale(coefficient()).unwrap().to_vec::<f64>().unwrap(),
        vec![6.0, 8.0]
    );
    assert_eq!(
        x.axpby(coefficient(), &x, 1.0.into())
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        vec![9.0, 12.0]
    );
}
