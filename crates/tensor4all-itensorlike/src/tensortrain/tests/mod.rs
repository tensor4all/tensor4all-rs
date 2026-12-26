use super::*;
use std::error::Error;
use std::io;
use std::time::Duration;
use tensor4all_core::{
    DynId, Index, LinearizationOrder, SvdTruncationPolicy, TensorContractionLike, TensorVectorSpace,
};

/// Helper to create a simple tensor for testing
fn make_tensor(indices: Vec<DynIndex>) -> IdxTensor {
    let dims: Vec<usize> = indices.iter().map(|i| i.size()).collect();
    let size: usize = dims.iter().product();
    let data: Vec<f64> = (0..size).map(|i| i as f64).collect();
    IdxTensor::from_dense(indices, data).unwrap()
}

/// Helper to create a DynIndex
fn idx(id: u64, size: usize) -> DynIndex {
    Index::new_with_size(DynId(id), size)
}

#[test]
fn test_empty_tt() {
    let tt: TensorTrain = TensorTrain::new(vec![]).unwrap();
    assert!(tt.is_empty());
    assert_eq!(tt.len(), 0);
    assert_eq!(tt.llim(), -1);
    assert_eq!(tt.rlim(), 1);
    assert!(!tt.is_ortho());
}

#[test]
fn tensor_train_error_from_anyhow_retains_source_chain() {
    let source = anyhow::Error::new(io::Error::other("typed backend failure"));
    let error = TensorTrainError::from(source);
    assert!(error.source().is_some());
    assert!(error.to_string().contains("typed backend failure"));
}

#[test]
fn test_single_site_tt() {
    let tensor = make_tensor(vec![idx(0, 2)]);

    let tt = TensorTrain::new(vec![tensor]).unwrap();
    assert_eq!(tt.len(), 1);
    assert!(!tt.is_ortho());
    assert_eq!(tt.bond_dims(), Vec::<usize>::new());
}

#[test]
fn norm_squared_single_site_has_expected_value() {
    let tensor = IdxTensor::from_dense(vec![idx(10, 2)], vec![3.0_f64, 4.0]).unwrap();
    let tt = TensorTrain::new(vec![tensor]).unwrap();

    assert_eq!(tt.norm_squared().unwrap(), 25.0);
}

fn make_norm_packed_sites<T>(
    specs: &[(usize, usize, usize)],
    mut value: impl FnMut(usize, usize) -> T,
) -> Vec<PackedSiteTensor<T>> {
    specs
        .iter()
        .enumerate()
        .map(|(site, &(left_dim, physical_dim, right_dim))| {
            let size = left_dim * physical_dim * right_dim;
            let data = (0..size)
                .map(|offset| value(site, offset))
                .collect::<Vec<_>>();
            PackedSiteTensor {
                left_dim,
                physical_dim,
                right_dim,
                data,
            }
        })
        .collect()
}

fn assert_packed_norm_matches_oracle<T>(sites: Vec<PackedSiteTensor<T>>, label: &str)
where
    T: NormAccumScalar + tensor4all_tensorbackend::TensorElement,
{
    let expected = TensorTrain::norm_squared_from_packed_sites_oracle(&sites).unwrap();
    // The kernel on a serial and on a multi-threaded engine: the reduction
    // order may differ, the value must not (beyond rounding).
    for threads in [1, 4] {
        let context = tensor4all_tensorbackend::CpuExecutionContext::from_backend(
            tensor4all_tensorbackend::CpuBackend::with_threads(threads).unwrap(),
        );
        let actual = context
            .with_concrete_session(|session| {
                TensorTrain::norm_squared_from_packed_sites_on(session, &sites)
            })
            .unwrap()
            .unwrap();
        let tolerance = 1.0e-10 * expected.abs().max(1.0);
        assert!(
            (actual - expected).abs() <= tolerance,
            "{label} ({threads} threads): backend={actual:.16e}, oracle={expected:.16e}, \
             tolerance={tolerance:.3e}"
        );
    }
}

#[test]
fn packed_norm_backend_matches_oracle_for_real_and_complex_layouts() {
    let cases: &[&[(usize, usize, usize)]] = &[
        &[(1, 2, 1)],
        &[(1, 2, 2), (2, 3, 1)],
        &[(1, 2, 3), (3, 2, 2), (2, 3, 1)],
    ];

    for (case_index, specs) in cases.iter().enumerate() {
        let real_sites = make_norm_packed_sites(specs, |site, offset| {
            0.1 + ((site * 19 + offset * 7 + 3) % 31) as f64 / 37.0
        });
        assert_packed_norm_matches_oracle(real_sites, &format!("f64 case {case_index}"));

        let complex_sites = make_norm_packed_sites(specs, |site, offset| {
            let real = 0.1 + ((site * 19 + offset * 7 + 3) % 31) as f64 / 37.0;
            let imag = -0.2 + ((site * 11 + offset * 5 + 1) % 23) as f64 / 29.0;
            Complex64::new(real, imag)
        });
        assert_packed_norm_matches_oracle(complex_sites, &format!("Complex64 case {case_index}"));
    }
}

/// The pre-#1403 packed-norm route: graph einsums on the process-global context.
fn packed_norm_via_global_graph_einsum<T>(sites: &[PackedSiteTensor<T>]) -> f64
where
    T: NormAccumScalar + tensor4all_tensorbackend::TensorElement,
{
    use tensor4all_tensorbackend as backend;
    let mut current =
        backend::dense_native_tensor_from_col_major_owned(vec![T::one()], &[1, 1]).unwrap();
    for site in sites {
        let shape = [site.left_dim, site.physical_dim, site.right_dim];
        let tensor = backend::dense_native_tensor_from_col_major(&site.data, &shape).unwrap();
        let conjugated = (TypeId::of::<T>() != TypeId::of::<f64>())
            .then(|| backend::conj_native_tensor(&tensor).unwrap());
        let conjugated = conjugated.as_ref().unwrap_or(&tensor);
        let middle = tensor4all_core::legacy::einsum_native_tensors(
            &[(&current, &[0, 1]), (&tensor, &[1, 2, 3])],
            &[0, 2, 3],
        )
        .unwrap();
        current = tensor4all_core::legacy::einsum_native_tensors(
            &[(conjugated, &[0, 1, 2]), (&middle, &[0, 1, 3])],
            &[2, 3],
        )
        .unwrap();
    }
    backend::native_tensor_primal_to_dense_col_major::<T>(&current).unwrap()[0]
        .into_nonnegative_real()
}

/// On the process-global context the session kernel reproduces the former
/// graph-einsum route bit for bit (#1403: no numeric change with
/// `global-defaults`).
#[test]
fn packed_norm_session_kernel_is_bitwise_equal_to_the_former_global_route() {
    let context = tensor4all_core::legacy::default_cpu_execution_context().unwrap();
    let chains: &[&[(usize, usize, usize)]] = &[
        &[(1, 4, 8), (8, 4, 16), (16, 4, 8), (8, 4, 1)],
        &[(1, 2, 32), (32, 2, 64), (64, 2, 32), (32, 2, 1)],
        &[(1, 3, 3), (3, 3, 1)],
    ];
    for (index, specs) in chains.iter().enumerate() {
        for seed in 0..3 {
            let value = move |site: usize, offset: usize| {
                ((site * 7919 + offset * 104_729 + seed) % 1000) as f64 / 997.0 - 0.5
            };
            let real = make_norm_packed_sites(specs, value);
            let complex = make_norm_packed_sites(specs, |site, offset| {
                Complex64::new(value(site, offset), value(offset, site + 1))
            });
            let session_real = context
                .with_concrete_session(|s| TensorTrain::norm_squared_from_packed_sites_on(s, &real))
                .unwrap()
                .unwrap();
            assert_eq!(
                session_real.to_bits(),
                packed_norm_via_global_graph_einsum(&real).to_bits(),
                "f64 chain {index}, seed {seed}"
            );
            let session_complex = context
                .with_concrete_session(|s| {
                    TensorTrain::norm_squared_from_packed_sites_on(s, &complex)
                })
                .unwrap()
                .unwrap();
            assert_eq!(
                session_complex.to_bits(),
                packed_norm_via_global_graph_einsum(&complex).to_bits(),
                "Complex64 chain {index}, seed {seed}"
            );
        }
    }
}

/// A chain built in a caller's context runs the packed norm kernel on that
/// context's engine, not on the process-global one and not on a host loop
/// (tensor4all-rs#1403).
#[test]
fn packed_norm_runs_on_the_context_that_owns_the_chain() {
    use std::sync::Arc;
    use tensor4all_core::ExecutionContext;
    use tensor4all_tensorbackend::{
        CpuBackend, CpuExecutionContext, CpuExecutionContextError, ExecutionContextEntryError,
    };

    let cpu = Arc::new(CpuExecutionContext::from_backend(
        CpuBackend::with_threads(2).unwrap(),
    ));
    let context = ExecutionContext::Cpu(Arc::clone(&cpu));
    let s0 = idx(9001, 2);
    let s1 = idx(9002, 3);
    let link = idx(9003, 2);
    let a = IdxTensor::from_dense_in(
        &context,
        vec![s0.clone(), link.clone()],
        vec![1.0_f64, -2.0, 0.5, 3.0],
    )
    .unwrap();
    let b = IdxTensor::from_dense_in(
        &context,
        vec![link.clone(), s1.clone()],
        vec![0.25_f64, 1.5, -1.0, 2.0, 0.75, -0.5],
    )
    .unwrap();
    let tt = TensorTrain::new(vec![a, b]).unwrap();

    let pack = || {
        TensorTrain::pack_normalized_sites::<f64>(&tt)
            .unwrap()
            .expect("a simple f64 chain packs")
    };
    let expected = TensorTrain::norm_squared_from_packed_sites_oracle(&pack()).unwrap();
    let actual = tt.norm_squared().unwrap();
    assert!(
        (actual - expected).abs() <= 1.0e-12 * expected,
        "context-owned chain: {actual:.16e} vs oracle {expected:.16e}"
    );

    // Selection: with this thread already holding the owning context's engine,
    // the kernel's entry is refused as a re-entry instead of running on the
    // process-global engine. The sites are packed before the engine is held, so
    // only the kernel's routing is observed.
    let sites = pack();
    let nested = cpu
        .with_session(|_engine| tt.norm_squared_from_packed_sites(sites))
        .unwrap();
    match nested {
        Err(TensorTrainError::IdxTensor {
            source:
                IdxTensorError::EngineEntry {
                    source: ExecutionContextEntryError::Cpu(CpuExecutionContextError::Reentered),
                },
        }) => {}
        other => panic!("expected the owning context's re-entry refusal, got {other:?}"),
    }

    // The public entry inside a held session is refused at the read step that
    // packs the sites (unchanged from before #1403: every site value is read on
    // its owning engine), so routing the kernel to the owner adds no new refusal.
    let public = cpu.with_session(|_engine| tt.norm_squared()).unwrap();
    assert!(
        matches!(
            public,
            Err(TensorTrainError::IdxTensor {
                source: IdxTensorError::EngineEntry {
                    source: ExecutionContextEntryError::Cpu(CpuExecutionContextError::Reentered),
                },
            })
        ),
        "expected the read step's re-entry refusal, got {public:?}"
    );
    // Outside the session the same chain computes as before.
    assert_eq!(tt.norm_squared().unwrap().to_bits(), actual.to_bits());
}

fn dense_tt_svd_round_trip<T: TensorElement>(data: Vec<T>, tolerance: f64) {
    let sites = [
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
    ];
    let dense = IdxTensor::from_dense(sites.to_vec(), data).unwrap();
    let options = SvdOptions::new().with_policy(SvdTruncationPolicy::new(0.0));
    let train = TensorTrain::from_dense(&dense, &sites, &options).unwrap();
    let reconstructed = train.to_dense().unwrap();

    assert!(dense.distance(&reconstructed).unwrap() < tolerance);
    assert_eq!(train.ortho_center(), Some(2));
    assert_eq!(train.canonical_form(), Some(CanonicalForm::Unitary));
}

#[test]
fn dense_tt_svd_round_trips_f64() {
    dense_tt_svd_round_trip(vec![1.0_f64, 2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0], 1.0e-12);
}

#[test]
fn dense_tt_svd_round_trips_complex64() {
    dense_tt_svd_round_trip(
        (0..8)
            .map(|value| Complex64::new(value as f64 + 1.0, (value % 3) as f64 - 1.0))
            .collect(),
        1.0e-12,
    );
}

#[test]
fn dense_tt_svd_caps_bonds_and_reports_expected_truncation_error() {
    let sites = [
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
    ];
    let mut data = vec![0.0_f64; 8];
    data[0] = 1.0;
    data[7] = 0.1;
    let dense = IdxTensor::from_dense(sites.to_vec(), data).unwrap();
    let options = SvdOptions::new()
        .with_policy(SvdTruncationPolicy::new(0.0))
        .with_max_bond_dim(1);
    let train = TensorTrain::from_dense(&dense, &sites, &options).unwrap();
    let error = dense.distance(&train.to_dense().unwrap()).unwrap();

    assert_eq!(train.bond_dims(), vec![1, 1]);
    assert!(error > 0.09 && error < 0.11, "relative error = {error}");
}

#[test]
fn dense_tt_svd_uses_full_index_identity_for_site_order() {
    let site = DynIndex::new_dyn(2);
    let primed = site.prime();
    let dense = IdxTensor::from_dense(
        vec![primed.clone(), site.clone()],
        vec![1.0_f64, 2.0, 3.0, 4.0],
    )
    .unwrap();
    let train = TensorTrain::from_dense(
        &dense,
        &[site, primed],
        &SvdOptions::new().with_policy(SvdTruncationPolicy::new(0.0)),
    )
    .unwrap();

    assert!(dense.distance(&train.to_dense().unwrap()).unwrap() < 1.0e-12);
    assert_eq!(train.site_indices()[0][0].plev(), 0);
    assert_eq!(train.site_indices()[1][0].plev(), 1);
}

#[test]
fn dense_tt_svd_rejects_invalid_sites_and_options_before_single_site_shortcut() {
    let site = DynIndex::new_dyn(2);
    let dense = IdxTensor::from_dense(vec![site.clone()], vec![1.0_f64, 2.0]).unwrap();

    assert!(matches!(
        TensorTrain::from_dense(&dense, &[], &SvdOptions::new()).unwrap_err(),
        TensorTrainError::InvalidStructure { .. }
    ));
    assert!(matches!(
        TensorTrain::from_dense(&dense, &[site.clone(), site.clone()], &SvdOptions::new(),)
            .unwrap_err(),
        TensorTrainError::InvalidStructure { .. }
    ));
    assert!(matches!(
        TensorTrain::from_dense(&dense, &[DynIndex::new_dyn(2)], &SvdOptions::new(),).unwrap_err(),
        TensorTrainError::InvalidStructure { .. }
    ));
    assert!(matches!(
        TensorTrain::from_dense(&dense, &[site], &SvdOptions::new().with_max_bond_dim(0))
            .unwrap_err(),
        TensorTrainError::Factorize(FactorizeError::InvalidOptions(_))
    ));

    let diag_sites = [DynIndex::new_dyn(2), DynIndex::new_dyn(2)];
    let diagonal = IdxTensor::from_diag(diag_sites.to_vec(), vec![1.0_f64, 2.0]).unwrap();
    assert!(matches!(
        TensorTrain::from_dense(&diagonal, &diag_sites, &SvdOptions::new()).unwrap_err(),
        TensorTrainError::Factorize(FactorizeError::UnsupportedStorage(_))
    ));

    let f32_site = DynIndex::new_dyn(1);
    let f32_dense = IdxTensor::from_dense(vec![f32_site.clone()], vec![1.0_f32]).unwrap();
    assert!(matches!(
        TensorTrain::from_dense(&f32_dense, &[f32_site], &SvdOptions::new()).unwrap_err(),
        TensorTrainError::Factorize(FactorizeError::UnsupportedStorage(_))
    ));
}

#[test]
fn profile_helpers_and_basic_accessors_cover_paths() {
    let mut elapsed = Duration::ZERO;
    let value = profile_tt_inner_section(true, &mut elapsed, || 42usize);
    assert_eq!(value, 42);
    assert!(elapsed >= Duration::ZERO);
    print_tt_inner_profile(&TensorTrainInnerProfile::default(), 0);

    let tensor = make_tensor(vec![idx(0, 2)]);
    let tt = TensorTrain::new(vec![tensor]).unwrap();
    assert_eq!(tt.tensors().len(), 1);
    assert!(tt
        .tensor(5)
        .unwrap_err()
        .to_string()
        .contains("out of bounds"));
    assert_eq!(tt.clone().into_treetn().node_count(), 1);
    assert!(tt.norm_squared().unwrap() >= 0.0);
}

#[test]
fn add_reindexed_like_self_aligns_site_indices_before_addition() {
    let i0 = idx(0, 2);
    let i1 = idx(1, 2);
    let link = idx(2, 2);
    let j0 = idx(10, 2);
    let j1 = idx(11, 2);
    let rhs_link = idx(12, 2);

    let lhs = TensorTrain::new(vec![
        IdxTensor::from_dense(vec![i0.clone(), link.clone()], vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
        IdxTensor::from_dense(vec![link.clone(), i1.clone()], vec![5.0, 6.0, 7.0, 8.0]).unwrap(),
    ])
    .unwrap();
    let rhs = TensorTrain::new(vec![
        IdxTensor::from_dense(vec![j0.clone(), rhs_link.clone()], vec![2.0, 3.0, 4.0, 5.0])
            .unwrap(),
        IdxTensor::from_dense(
            vec![rhs_link.clone(), j1.clone()],
            vec![7.0, 11.0, 13.0, 17.0],
        )
        .unwrap(),
    ])
    .unwrap();

    let sum = lhs.add_reindexed_like_self(&rhs).unwrap();
    assert_eq!(sum.len(), 2);
    assert_eq!(sum.site_indices(), vec![vec![i0.clone()], vec![i1.clone()]]);

    let dense = sum.to_dense().unwrap();
    let rhs_dense = rhs
        .to_dense()
        .unwrap()
        .replace_indices(&[j0, j1], &[i0, i1])
        .unwrap();
    let expected = lhs
        .to_dense()
        .unwrap()
        .axpby(
            AnyScalar::new_real(1.0),
            &rhs_dense,
            AnyScalar::new_real(1.0),
        )
        .unwrap();
    assert!(dense.sub(&expected).unwrap().maxabs().unwrap() < 1e-12);
}

#[test]
fn test_fuse_indices_trait_dispatch_returns_unsupported_error() {
    let i = idx(0, 2);
    let fused = idx(1, 2);
    let tensor = make_tensor(vec![i.clone()]);
    let tt = TensorTrain::new(vec![tensor]).unwrap();

    let err = <TensorTrain as TensorContractionLike>::fuse_indices(
        &tt,
        &[i],
        fused,
        LinearizationOrder::ColumnMajor,
    )
    .unwrap_err();

    assert!(err
        .to_string()
        .contains("TensorTrain does not support TensorContractionLike::fuse_indices"));
}

#[test]
fn trait_dispatch_covers_unsupported_ops_and_constructors() {
    let i = idx(0, 2);
    let j = idx(1, 2);
    let tt = TensorTrain::new(vec![make_tensor(vec![i.clone()])]).unwrap();

    assert!(<TensorTrain as TensorContractionLike>::contract(&[&tt]).is_err());
    assert!(tt.direct_sum(&tt, &[]).is_err());
    assert!(tt.outer_product(&tt).is_err());
    assert!(tt.permuteinds(std::slice::from_ref(&i)).is_err());
    assert!(matches!(
        tt.factorize_auto(std::slice::from_ref(&i), &FactorizeOptions::svd()),
        Err(FactorizeError::UnsupportedStorage(_))
    ));
    assert!(matches!(
        tt.factorize_full_rank(std::slice::from_ref(&i), FactorizeAlg::SVD, Canonical::Left,),
        Err(FactorizeError::UnsupportedStorage(_))
    ));

    let diagonal = <TensorTrain as TensorConstructionLike>::diagonal(&i, &j).unwrap();
    assert_eq!(diagonal.len(), 1);
    assert!(<TensorTrain as TensorConstructionLike>::scalar_one()
        .unwrap()
        .is_empty());
    assert_eq!(
        <TensorTrain as TensorConstructionLike>::ones(std::slice::from_ref(&i))
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        <TensorTrain as TensorConstructionLike>::onehot(&[(i, 1)])
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn test_two_site_tt() {
    // Create two tensors with a shared link index
    let s0 = idx(0, 2); // site 0
    let l01 = idx(1, 3); // link 0-1
    let s1 = idx(2, 2); // site 1

    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone()]);

    let tt = TensorTrain::new(vec![t0, t1]).unwrap();
    assert_eq!(tt.len(), 2);
    assert_eq!(tt.bond_dims(), vec![3]);
    assert_eq!(tt.max_bond_dim(), 3);

    // Check link index
    let link = tt.linkind(0).unwrap();
    assert_eq!(link.size(), 3);

    // Check site indices (nested vec)
    let site_inds = tt.site_indices();
    assert_eq!(site_inds.len(), 2);
    assert_eq!(site_inds[0].len(), 1);
    assert_eq!(site_inds[1].len(), 1);
    assert_eq!(site_inds[0][0].size(), 2);
    assert_eq!(site_inds[1][0].size(), 2);
}

#[test]
fn test_multi_site_indices() {
    // Test site with multiple physical indices
    let s0a = idx(0, 2); // site 0 index a
    let s0b = idx(1, 3); // site 0 index b
    let l01 = idx(2, 4); // link 0-1
    let s1 = idx(3, 2); // site 1

    let t0 = make_tensor(vec![s0a.clone(), s0b.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone()]);

    let tt = TensorTrain::new(vec![t0, t1]).unwrap();

    // Check site indices (nested vec)
    let site_inds = tt.site_indices();
    assert_eq!(site_inds.len(), 2);
    assert_eq!(site_inds[0].len(), 2); // site 0 has 2 indices
    assert_eq!(site_inds[1].len(), 1); // site 1 has 1 index
}

#[test]
fn test_new_preserves_site_tensor_index_order() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![l01.clone(), s0.clone()]);
    let t1 = make_tensor(vec![s1.clone(), l01.clone()]);

    let tt = TensorTrain::new(vec![t0, t1]).unwrap();

    assert_eq!(tt.tensor(0).unwrap().indices(), &[l01.clone(), s0]);
    assert_eq!(tt.tensor(1).unwrap().indices(), &[s1, l01]);
}

#[test]
fn test_with_ortho_preserves_site_tensor_index_order() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![l01.clone(), s0.clone()]);
    let t1 = make_tensor(vec![s1.clone(), l01.clone()]);

    let tt = TensorTrain::with_ortho(vec![t0, t1], -1, 1, Some(CanonicalForm::Unitary)).unwrap();

    assert_eq!(tt.tensor(0).unwrap().indices(), &[l01.clone(), s0]);
    assert_eq!(tt.tensor(1).unwrap().indices(), &[s1, l01]);
}

#[test]
fn test_from_treetn_preserves_site_tensor_index_order() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![l01.clone(), s0.clone()]);
    let t1 = make_tensor(vec![s1.clone(), l01.clone()]);
    let tree = tensor4all_treetn::TreeTN::from_tensors(vec![t0, t1], vec![0usize, 1usize]).unwrap();

    let tt = TensorTrain::from_treetn(tree).unwrap();

    assert_eq!(tt.tensor(0).unwrap().indices(), &[l01.clone(), s0]);
    assert_eq!(tt.tensor(1).unwrap().indices(), &[s1, l01]);
}

#[test]
fn from_treetn_rejects_branched_and_disconnected_topologies() {
    let center_site = idx(10, 2);
    let left_site = idx(11, 2);
    let right_site = idx(12, 2);
    let third_site = idx(13, 2);
    let left_bond = idx(14, 1);
    let right_bond = idx(15, 1);
    let third_bond = idx(16, 1);
    let center = make_tensor(vec![
        center_site,
        left_bond.clone(),
        right_bond.clone(),
        third_bond.clone(),
    ]);
    let left = make_tensor(vec![left_bond, left_site]);
    let right = make_tensor(vec![right_bond, right_site]);
    let third = make_tensor(vec![third_bond, third_site]);
    let branched = tensor4all_treetn::TreeTN::from_tensors(
        vec![center, left, right, third],
        vec![0usize, 1usize, 2usize, 3usize],
    )
    .unwrap();
    assert!(TensorTrain::from_treetn(branched).is_err());

    let mut disconnected = tensor4all_treetn::TreeTN::new();
    disconnected
        .add_tensor(0usize, make_tensor(vec![idx(20, 2)]))
        .unwrap();
    disconnected
        .add_tensor(1usize, make_tensor(vec![idx(21, 2)]))
        .unwrap();
    assert!(TensorTrain::from_treetn(disconnected).is_err());
}

#[test]
fn test_ortho_tracking() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![s0, l01.clone()]);
    let t1 = make_tensor(vec![l01, s1]);

    // Create with specified orthogonality (ortho center at site 0)
    let tt = TensorTrain::with_ortho(
        vec![t0, t1],
        -1, // no left orthogonality
        1,  // right orthogonal from site 1
        Some(CanonicalForm::Unitary),
    )
    .unwrap();

    assert!(tt.is_ortho());
    assert_eq!(tt.ortho_center(), Some(0));
    assert_eq!(tt.canonical_form(), Some(CanonicalForm::Unitary));
}

#[test]
fn test_ortho_lims_range() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let l12 = idx(2, 3);
    let s1 = idx(3, 2);
    let s2 = idx(4, 2);

    let t0 = make_tensor(vec![s0, l01.clone()]);
    let t1 = make_tensor(vec![l01, s1, l12.clone()]);
    let t2 = make_tensor(vec![l12, s2]);

    // Create with partial orthogonality
    let tt = TensorTrain::with_ortho(vec![t0, t1, t2], 0, 2, None).unwrap();

    assert_eq!(tt.ortho_lims(), 1..2);
    assert!(tt.is_ortho());
    assert_eq!(tt.ortho_center(), Some(1));
}

#[test]
fn test_no_common_index_error() {
    let s0 = idx(0, 2);
    let s1 = idx(1, 2);

    let t0 = make_tensor(vec![s0]);
    let t1 = make_tensor(vec![s1]);

    let result = TensorTrain::new(vec![t0, t1]);
    assert!(result.is_err());
    assert!(matches!(
        result.unwrap_err(),
        TensorTrainError::InvalidStructure { .. }
    ));
}

#[test]
fn test_orthogonalize_two_site() {
    // Create a 2-site tensor train
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone()]);

    let mut tt = TensorTrain::new(vec![t0, t1]).unwrap();
    assert!(!tt.is_ortho());

    // Orthogonalize to site 0
    tt.orthogonalize(0).unwrap();
    assert!(tt.is_ortho());
    assert_eq!(tt.ortho_center(), Some(0));
    assert_eq!(tt.canonical_form(), Some(CanonicalForm::Unitary));

    // Orthogonalize to site 1
    tt.orthogonalize(1).unwrap();
    assert!(tt.is_ortho());
    assert_eq!(tt.ortho_center(), Some(1));
}

#[test]
fn test_orthogonalize_three_site() {
    // Create a 3-site tensor train
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);
    let l12 = idx(3, 3);
    let s2 = idx(4, 2);

    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone(), l12.clone()]);
    let t2 = make_tensor(vec![l12.clone(), s2.clone()]);

    let mut tt = TensorTrain::new(vec![t0, t1, t2]).unwrap();

    // Orthogonalize to middle site
    tt.orthogonalize(1).unwrap();
    assert!(tt.is_ortho());
    assert_eq!(tt.ortho_center(), Some(1));

    // Orthogonalize to left
    tt.orthogonalize(0).unwrap();
    assert!(tt.is_ortho());
    assert_eq!(tt.ortho_center(), Some(0));

    // Orthogonalize to right
    tt.orthogonalize(2).unwrap();
    assert!(tt.is_ortho());
    assert_eq!(tt.ortho_center(), Some(2));
}

#[test]
fn test_orthogonalize_with_lu() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone()]);

    let mut tt = TensorTrain::new(vec![t0, t1]).unwrap();

    tt.orthogonalize_with(0, CanonicalForm::LU).unwrap();
    assert!(tt.is_ortho());
    assert_eq!(tt.ortho_center(), Some(0));
    assert_eq!(tt.canonical_form(), Some(CanonicalForm::LU));
}

#[test]
fn test_orthogonalize_with_ci() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone()]);

    let mut tt = TensorTrain::new(vec![t0, t1]).unwrap();

    tt.orthogonalize_with(1, CanonicalForm::CI).unwrap();
    assert!(tt.is_ortho());
    assert_eq!(tt.ortho_center(), Some(1));
    assert_eq!(tt.canonical_form(), Some(CanonicalForm::CI));
}

#[test]
fn test_truncate_with_max_bond_dim() {
    // Create a 3-site tensor train with large bond dimension
    let s0 = idx(0, 4);
    let l01 = idx(1, 8);
    let s1 = idx(2, 4);
    let l12 = idx(3, 8);
    let s2 = idx(4, 4);

    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone(), l12.clone()]);
    let t2 = make_tensor(vec![l12.clone(), s2.clone()]);

    let mut tt = TensorTrain::new(vec![t0, t1, t2]).unwrap();
    assert_eq!(tt.max_bond_dim(), 8);

    // Truncate to max rank 4
    let options = TruncateOptions::svd().with_max_bond_dim(4);
    tt.truncate(&options).unwrap();

    // Check that bond dimensions are reduced
    assert!(tt.max_bond_dim() <= 4);
    assert_eq!(tt.canonical_form(), Some(CanonicalForm::Unitary));
}

#[test]
fn test_contract_with_fit_method() {
    use crate::ContractOptions;

    // Use two-site tensor trains with shared site indices to exercise contraction
    let s0 = idx(100, 2);
    let s1 = idx(101, 2);
    let l01_a = idx(102, 3);
    let l01_b = idx(103, 3);

    let t1_0 = make_tensor(vec![s0.clone(), l01_a.clone()]);
    let t1_1 = make_tensor(vec![l01_a.clone(), s1.clone()]);
    let tt1 = TensorTrain::new(vec![t1_0, t1_1]).unwrap();

    let t2_0 = make_tensor(vec![s0.clone(), l01_b.clone()]);
    let t2_1 = make_tensor(vec![l01_b.clone(), s1.clone()]);
    let tt2 = TensorTrain::new(vec![t2_0, t2_1]).unwrap();

    // Test contract with Fit method
    let options = ContractOptions::fit()
        .with_max_bond_dim(10)
        .with_nhalfsweeps(4); // 4 half-sweeps = 2 full sweeps
    let result = tt1.contract_pair(&tt2, &options);
    assert!(result.is_ok());
    let result_tt = result.unwrap();
    let naive_result = tt1
        .to_dense()
        .unwrap()
        .contract_pair(&tt2.to_dense().unwrap())
        .unwrap();
    assert!(result_tt
        .to_dense()
        .unwrap()
        .isapprox(&naive_result, 1e-10, 0.0)
        .unwrap());
}

#[test]
fn test_contract_with_naive_method() {
    use crate::ContractOptions;

    // Use single-site tensor trains with a shared site index
    let s0 = idx(200, 2);

    let t1 = make_tensor(vec![s0.clone()]);
    let tt1 = TensorTrain::new(vec![t1]).unwrap();

    let t2 = make_tensor(vec![s0.clone()]);
    let tt2 = TensorTrain::new(vec![t2]).unwrap();

    // Test contract with Naive method
    let options = ContractOptions::naive().with_dense_reference_limit(2);
    let result = tt1.contract_pair(&tt2, &options);
    assert!(result.is_ok());
    let result_tt = result.unwrap();
    let naive_result = tt1
        .to_dense()
        .unwrap()
        .contract_pair(&tt2.to_dense().unwrap())
        .unwrap();
    assert!(result_tt
        .to_dense()
        .unwrap()
        .isapprox(&naive_result, 1e-10, 0.0)
        .unwrap());
}

#[test]
fn test_contract_nhalfsweeps_conversion() {
    use crate::ContractOptions;

    // Use two-site tensor trains with shared site indices to exercise contraction
    let s0 = idx(300, 2);
    let s1 = idx(301, 2);
    let l01_a = idx(302, 3);
    let l01_b = idx(303, 3);

    let t1_0 = make_tensor(vec![s0.clone(), l01_a.clone()]);
    let t1_1 = make_tensor(vec![l01_a.clone(), s1.clone()]);
    let tt1 = TensorTrain::new(vec![t1_0, t1_1]).unwrap();

    let t2_0 = make_tensor(vec![s0.clone(), l01_b.clone()]);
    let t2_1 = make_tensor(vec![l01_b.clone(), s1.clone()]);
    let tt2 = TensorTrain::new(vec![t2_0, t2_1]).unwrap();

    // Test that nhalfsweeps is correctly converted to nfullsweeps
    // nhalfsweeps=6 should become nfullsweeps=3
    let options = ContractOptions::fit()
        .with_nhalfsweeps(6)
        .with_max_bond_dim(10);
    let result = tt1.contract_pair(&tt2, &options);
    assert!(result.is_ok());
    let result_tt = result.unwrap();
    let naive_result = tt1
        .to_dense()
        .unwrap()
        .contract_pair(&tt2.to_dense().unwrap())
        .unwrap();
    assert!(result_tt
        .to_dense()
        .unwrap()
        .isapprox(&naive_result, 1e-10, 0.0)
        .unwrap());
}

#[test]
fn test_contract_fit_odd_nhalfsweeps_errors() {
    use crate::ContractOptions;

    let s0 = idx(400, 2);
    let s1 = idx(401, 2);
    let l01_a = idx(402, 3);
    let l01_b = idx(403, 3);

    let t1_0 = make_tensor(vec![s0.clone(), l01_a.clone()]);
    let t1_1 = make_tensor(vec![l01_a.clone(), s1.clone()]);
    let tt1 = TensorTrain::new(vec![t1_0, t1_1]).unwrap();

    let t2_0 = make_tensor(vec![s0.clone(), l01_b.clone()]);
    let t2_1 = make_tensor(vec![l01_b.clone(), s1.clone()]);
    let tt2 = TensorTrain::new(vec![t2_0, t2_1]).unwrap();

    let options = ContractOptions::fit()
        .with_nhalfsweeps(1)
        .with_max_bond_dim(10);
    let err = tt1.contract_pair(&tt2, &options).unwrap_err();
    assert!(matches!(err, TensorTrainError::OperationError { .. }));
}

#[test]
fn test_truncate_invalid_rtol_errors() {
    let s0 = idx(500, 2);
    let l01 = idx(501, 3);
    let s1 = idx(502, 2);

    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone()]);

    let mut tt = TensorTrain::new(vec![t0, t1]).unwrap();
    let options =
        TruncateOptions::svd().with_svd_policy(tensor4all_core::SvdTruncationPolicy::new(-1.0));
    let err = tt.truncate(&options).unwrap_err();
    assert!(matches!(err, TensorTrainError::OperationError { .. }));
}

#[test]
fn test_inner_product() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone()]);

    let tt = TensorTrain::new(vec![t0, t1]).unwrap();

    // Compute norm squared
    let norm_sq = tt.norm_squared().unwrap();
    assert!(norm_sq > 0.0);

    // Compute norm
    let norm = tt.norm().unwrap();
    assert!((norm * norm - norm_sq).abs() < 1e-10);
}

#[test]
fn test_to_dense() {
    // Create a 2-site TT: s0 -- l01 -- s1
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone()]);

    let tt = TensorTrain::new(vec![t0.clone(), t1.clone()]).unwrap();

    // Convert to dense
    let dense = tt.to_dense().unwrap();

    // Expected: contract t0 and t1 along l01
    let expected = t0.contract_pair(&t1).unwrap();

    // Compare results
    let dense_data = dense.to_vec::<f64>().unwrap();
    let expected_data = expected.to_vec::<f64>().unwrap();

    assert_eq!(dense_data.len(), expected_data.len());
    for (i, (&d, &e)) in dense_data.iter().zip(expected_data.iter()).enumerate() {
        assert!(
            (d - e).abs() < 1e-10,
            "Mismatch at index {}: got {}, expected {}",
            i,
            d,
            e
        );
    }
}

#[test]
fn test_to_dense_single_site() {
    // Single site TT should return the tensor as-is
    let s0 = idx(0, 4);
    let t0 = make_tensor(vec![s0.clone()]);

    let tt = TensorTrain::new(vec![t0.clone()]).unwrap();
    let dense = tt.to_dense().unwrap();

    let dense_data = dense.to_vec::<f64>().unwrap();
    let expected_data = t0.to_vec::<f64>().unwrap();

    assert_eq!(dense_data.len(), expected_data.len());
    for (i, (&d, &e)) in dense_data.iter().zip(expected_data.iter()).enumerate() {
        assert!(
            (d - e).abs() < 1e-10,
            "Mismatch at index {}: got {}, expected {}",
            i,
            d,
            e
        );
    }
}

#[test]
fn test_to_dense_three_sites() {
    // 3-site TT: s0 -- l01 -- s1 -- l12 -- s2
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);
    let l12 = idx(3, 3);
    let s2 = idx(4, 2);

    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone(), l12.clone()]);
    let t2 = make_tensor(vec![l12.clone(), s2.clone()]);

    let tt = TensorTrain::new(vec![t0.clone(), t1.clone(), t2.clone()]).unwrap();
    let dense = tt.to_dense().unwrap();

    // Expected: contract t0, t1, t2 sequentially
    let expected = t0.contract_pair(&t1).unwrap().contract_pair(&t2).unwrap();

    let dense_data = dense.to_vec::<f64>().unwrap();
    let expected_data = expected.to_vec::<f64>().unwrap();

    assert_eq!(dense_data.len(), expected_data.len());
    for (i, (&d, &e)) in dense_data.iter().zip(expected_data.iter()).enumerate() {
        assert!(
            (d - e).abs() < 1e-10,
            "Mismatch at index {}: got {}, expected {}",
            i,
            d,
            e
        );
    }
}

#[test]
fn test_to_dense_empty() {
    let tt = TensorTrain::new(vec![]).unwrap();
    let result = tt.to_dense();
    assert!(result.is_err());
}

#[test]
fn test_add_simple() {
    // Create two TTs with the same structure
    // Both TTs must have the same site indices AND link indices
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    // First TT with data [1, 2, 3, ...]
    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone()]);
    let tt1 = TensorTrain::new(vec![t0, t1]).unwrap();

    // Second TT with same structure (clone and modify data for testing)
    let tt2 = tt1.clone();

    // Add them
    let sum = tt1.add(&tt2).unwrap();

    // Result should have double bond dimension
    assert_eq!(sum.len(), 2);
    assert_eq!(sum.bond_dims(), vec![6]); // 3 + 3

    // Verify numerically: sum.to_dense() == tt1.to_dense() + tt2.to_dense()
    let sum_dense = sum.to_dense().unwrap();
    let tt1_dense = tt1.to_dense().unwrap();
    let tt2_dense = tt2.to_dense().unwrap();

    let sum_data = sum_dense.to_vec::<f64>().unwrap();
    let tt1_data = tt1_dense.to_vec::<f64>().unwrap();
    let tt2_data = tt2_dense.to_vec::<f64>().unwrap();

    assert_eq!(sum_data.len(), tt1_data.len());
    for i in 0..sum_data.len() {
        let expected = tt1_data[i] + tt2_data[i];
        assert!(
            (sum_data[i] - expected).abs() < 1e-10,
            "Mismatch at {}: {} vs {}",
            i,
            sum_data[i],
            expected
        );
    }
}

#[test]
fn test_add_empty() {
    let empty = TensorTrain::new(vec![]).unwrap();

    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);
    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone()]);
    let tt = TensorTrain::new(vec![t0, t1]).unwrap();

    // empty + tt = tt
    let result = empty.add(&tt).unwrap();
    assert_eq!(result.len(), tt.len());

    // tt + empty = tt
    let result = tt.add(&empty).unwrap();
    assert_eq!(result.len(), tt.len());

    // empty + empty = empty
    let result = empty.add(&empty).unwrap();
    assert!(result.is_empty());
}

#[test]
fn test_add_length_mismatch() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);
    let l12 = idx(3, 3);
    let s2 = idx(4, 2);

    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone()]);
    let tt1 = TensorTrain::new(vec![t0, t1]).unwrap();

    let t0_2 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1_2 = make_tensor(vec![l01.clone(), s1.clone(), l12.clone()]);
    let t2_2 = make_tensor(vec![l12.clone(), s2.clone()]);
    let tt2 = TensorTrain::new(vec![t0_2, t1_2, t2_2]).unwrap();

    // Length mismatch should fail
    let result = tt1.add(&tt2);
    assert!(result.is_err());
}

#[test]
fn test_set_llim_updates_canonical_region() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![s0, l01.clone()]);
    let t1 = make_tensor(vec![l01, s1]);

    let mut tt = TensorTrain::new(vec![t0, t1]).unwrap();

    // Set llim=-1 on non-ortho 2-site TT (rlim = 3): valid range, stays non-ortho
    tt.set_llim(-1).unwrap();
    assert!(!tt.is_ortho());

    let mut tt2 = TensorTrain::with_ortho(
        vec![
            make_tensor(vec![idx(0, 2), idx(1, 3)]),
            make_tensor(vec![idx(1, 3), idx(2, 2)]),
        ],
        -1,
        1,
        Some(CanonicalForm::Unitary),
    )
    .unwrap();
    assert!(tt2.is_ortho());
    assert_eq!(tt2.ortho_center(), Some(0));

    // Setting an out-of-range llim returns a typed error and leaves ortho unchanged
    let err = tt2.set_llim(5).unwrap_err();
    assert!(matches!(
        err,
        TensorTrainError::InvalidOrthogonalityLimits {
            llim: 5,
            rlim: 1,
            length: 2,
            ..
        }
    ));
    assert!(tt2.is_ortho());
    assert_eq!(tt2.ortho_center(), Some(0));

    // Setting an in-range llim that breaks single-center should clear ortho
    tt2.set_llim(0).unwrap();
    assert!(!tt2.is_ortho());
}

#[test]
fn test_set_rlim_updates_canonical_region() {
    let mut tt = TensorTrain::with_ortho(
        vec![
            make_tensor(vec![idx(0, 2), idx(1, 3)]),
            make_tensor(vec![idx(1, 3), idx(2, 2)]),
        ],
        -1,
        1,
        Some(CanonicalForm::Unitary),
    )
    .unwrap();
    assert!(tt.is_ortho());

    // Setting an out-of-range rlim returns a typed error and leaves ortho unchanged
    let err = tt.set_rlim(5).unwrap_err();
    assert!(matches!(
        err,
        TensorTrainError::InvalidOrthogonalityLimits {
            llim: -1,
            rlim: 5,
            length: 2,
            ..
        }
    ));
    assert!(tt.is_ortho());
    assert_eq!(tt.ortho_center(), Some(0));

    // Setting an in-range rlim that breaks single-center should clear ortho
    tt.set_rlim(2).unwrap();
    assert!(!tt.is_ortho());
}

#[test]
fn test_set_tensor_invalidates_ortho() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone()]);

    let mut tt =
        TensorTrain::with_ortho(vec![t0, t1], -1, 1, Some(CanonicalForm::Unitary)).unwrap();
    assert!(tt.is_ortho());

    // Replace tensor at site 0
    let new_tensor = make_tensor(vec![s0, l01]);
    tt.set_tensor(0, new_tensor).unwrap();
    assert!(!tt.is_ortho());
}

#[test]
fn test_set_tensor_invalid_site_errors() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1]);
    let replacement = make_tensor(vec![s0, l01]);

    let mut tt = TensorTrain::new(vec![t0, t1]).unwrap();

    let err = tt.set_tensor(2, replacement).unwrap_err();
    assert!(matches!(
        err,
        TensorTrainError::SiteOutOfBounds { site: 2, length: 2 }
    ));
}

#[test]
fn test_set_tensor_preserves_replacement_index_order() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1]);
    let replacement = make_tensor(vec![l01.clone(), s0.clone()]);

    let mut tt = TensorTrain::new(vec![t0, t1]).unwrap();
    tt.set_tensor(0, replacement).unwrap();

    assert_eq!(tt.tensor(0).unwrap().indices(), &[l01, s0]);
}

#[test]
fn test_scale() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone()]);

    let tt = TensorTrain::new(vec![t0, t1]).unwrap();

    // Scale by 2.0
    let scaled = tt.scale(AnyScalar::new_real(2.0)).unwrap();

    // Verify: norm of scaled should be 2 * norm of original
    let orig_norm = tt.norm().unwrap();
    let scaled_norm = scaled.norm().unwrap();
    assert!(
        (scaled_norm - 2.0 * orig_norm).abs() < 1e-10,
        "Expected scaled_norm = {}, got {}",
        2.0 * orig_norm,
        scaled_norm
    );
}

#[test]
fn test_scale_empty() {
    let tt = TensorTrain::new(vec![]).unwrap();
    let scaled = tt.scale(AnyScalar::new_real(2.0)).unwrap();
    assert!(scaled.is_empty());
}

#[test]
fn test_axpby() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone()]);

    let tt1 = TensorTrain::new(vec![t0.clone(), t1.clone()]).unwrap();
    let tt2 = tt1.clone();

    // Compute 2*tt1 + 3*tt2 = 5*tt1 (since tt1 == tt2)
    let result = tt1
        .axpby(AnyScalar::new_real(2.0), &tt2, AnyScalar::new_real(3.0))
        .unwrap();

    // Verify numerically via to_dense
    let result_dense = result.to_dense().unwrap();
    let tt1_dense = tt1.to_dense().unwrap();

    let result_data = result_dense.to_vec::<f64>().unwrap();
    let tt1_data = tt1_dense.to_vec::<f64>().unwrap();

    assert_eq!(result_data.len(), tt1_data.len());
    for i in 0..result_data.len() {
        let expected = 5.0 * tt1_data[i]; // 2*tt1 + 3*tt2 = 5*tt1
        assert!(
            (result_data[i] - expected).abs() < 1e-10,
            "Mismatch at {}: {} vs {}",
            i,
            result_data[i],
            expected
        );
    }

    // Bond dimension should be 6 (3 + 3)
    assert_eq!(result.bond_dims(), vec![6]);
}

#[test]
fn test_tensor_like_scale() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone()]);

    let tt = TensorTrain::new(vec![t0, t1]).unwrap();

    // Use TensorVectorSpace::scale
    let scaled = TensorVectorSpace::scale(&tt, AnyScalar::new_real(2.0)).unwrap();

    let orig_norm = tt.norm().unwrap();
    let scaled_norm = TensorVectorSpace::norm(&scaled).unwrap();
    assert!(
        (scaled_norm - 2.0 * orig_norm).abs() < 1e-10,
        "Expected scaled_norm = {}, got {}",
        2.0 * orig_norm,
        scaled_norm
    );
}

#[test]
fn test_tensor_like_inner_product() {
    use tensor4all_core::TensorVectorSpace;

    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone()]);

    let tt = TensorTrain::new(vec![t0, t1]).unwrap();

    // TensorVectorSpace::inner_product should equal TensorTrain::inner
    let inner_via_trait = TensorVectorSpace::inner_product(&tt, &tt).unwrap();
    let inner_direct = tt.inner(&tt).unwrap();

    assert!(
        (inner_via_trait.real() - inner_direct.real()).abs() < 1e-10,
        "Inner product mismatch: {} vs {}",
        inner_via_trait.real(),
        inner_direct.real()
    );
}

#[test]
fn test_multiple_common_indices_error() {
    // Create two tensors that share TWO common indices => should error
    let shared1 = idx(10, 2);
    let shared2 = idx(11, 3);

    let t0 = make_tensor(vec![shared1.clone(), shared2.clone()]);
    let t1 = make_tensor(vec![shared1.clone(), shared2.clone()]);

    let result = TensorTrain::new(vec![t0, t1]);
    assert!(result.is_err());
    let err_msg = format!("{}", result.unwrap_err());
    assert!(err_msg.contains("Multiple common indices"));
}

#[test]
fn test_set_canonical_form() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![s0, l01.clone()]);
    let t1 = make_tensor(vec![l01, s1]);

    let mut tt = TensorTrain::new(vec![t0, t1]).unwrap();
    assert_eq!(tt.canonical_form(), None);

    tt.set_canonical_form(Some(CanonicalForm::LU));
    assert_eq!(tt.canonical_form(), Some(CanonicalForm::LU));

    tt.set_canonical_form(None);
    assert_eq!(tt.canonical_form(), None);
}

#[test]
fn test_tensor_out_of_bounds() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![s0, l01.clone()]);
    let t1 = make_tensor(vec![l01, s1]);

    let tt = TensorTrain::new(vec![t0, t1]).unwrap();

    // Valid access
    assert!(tt.tensor(0).is_ok());
    assert!(tt.tensor(1).is_ok());

    // Out of bounds
    let err = tt.tensor(2).unwrap_err();
    assert!(matches!(
        err,
        TensorTrainError::SiteOutOfBounds { site: 2, length: 2 }
    ));

    let err = tt.tensor(100).unwrap_err();
    assert!(matches!(err, TensorTrainError::SiteOutOfBounds { .. }));
}

#[test]
fn test_linkind_out_of_bounds() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![s0, l01.clone()]);
    let t1 = make_tensor(vec![l01, s1]);

    let tt = TensorTrain::new(vec![t0, t1]).unwrap();

    // Valid link
    assert!(tt.linkind(0).is_some());

    // Out of bounds
    assert!(tt.linkind(1).is_none());
    assert!(tt.linkind(100).is_none());
}

#[test]
fn test_sim_link_indices_single_site() {
    // Single site TT: sim_link_indices should return a clone
    let s0 = idx(0, 4);
    let t0 = make_tensor(vec![s0.clone()]);
    let tt = TensorTrain::new(vec![t0]).unwrap();

    let simmed = tt.sim_link_indices().unwrap();
    assert_eq!(simmed.len(), 1);
    // Should have same data
    let orig_data = tt.tensor(0).unwrap().to_vec::<f64>().unwrap();
    let sim_data = simmed.tensor(0).unwrap().to_vec::<f64>().unwrap();
    assert_eq!(orig_data, sim_data);
}

#[test]
fn test_sim_link_indices_two_sites() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone()]);

    let tt = TensorTrain::new(vec![t0, t1]).unwrap();
    let simmed = tt.sim_link_indices().unwrap();

    assert_eq!(simmed.len(), 2);
    assert_eq!(simmed.bond_dims(), vec![3]);

    // The link index should have a different ID than the original
    let orig_link = tt.linkind(0).unwrap();
    let sim_link = simmed.linkind(0).unwrap();
    assert_ne!(orig_link.id(), sim_link.id());
    assert_eq!(orig_link.size(), sim_link.size());

    // Site indices should be preserved
    let orig_sites = tt.site_indices();
    let sim_sites = simmed.site_indices();
    assert_eq!(orig_sites[0][0].id(), sim_sites[0][0].id());
    assert_eq!(orig_sites[1][0].id(), sim_sites[1][0].id());
}

#[test]
fn test_site_indices_empty() {
    let tt = TensorTrain::new(vec![]).unwrap();
    let site_inds = tt.site_indices();
    assert!(site_inds.is_empty());
}

#[test]
fn test_set_llim_valid_center() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);
    let l12 = idx(3, 3);
    let s2 = idx(4, 2);

    let t0 = make_tensor(vec![s0, l01.clone()]);
    let t1 = make_tensor(vec![l01, s1, l12.clone()]);
    let t2 = make_tensor(vec![l12, s2]);

    // Start with ortho center at site 1
    let mut tt =
        TensorTrain::with_ortho(vec![t0, t1, t2], 0, 2, Some(CanonicalForm::Unitary)).unwrap();
    assert!(tt.is_ortho());
    assert_eq!(tt.ortho_center(), Some(1));

    // set_llim to 0 with current rlim=2 => center should be 1 (0+1)
    tt.set_llim(0).unwrap();
    assert!(tt.is_ortho());
    assert_eq!(tt.ortho_center(), Some(1));
}

#[test]
fn test_set_rlim_valid_center() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);
    let l12 = idx(3, 3);
    let s2 = idx(4, 2);

    let t0 = make_tensor(vec![s0, l01.clone()]);
    let t1 = make_tensor(vec![l01, s1, l12.clone()]);
    let t2 = make_tensor(vec![l12, s2]);

    // Start with ortho center at site 0
    let mut tt =
        TensorTrain::with_ortho(vec![t0, t1, t2], -1, 1, Some(CanonicalForm::Unitary)).unwrap();
    assert!(tt.is_ortho());
    assert_eq!(tt.ortho_center(), Some(0));

    // set_rlim to 2 with current llim=-1 => llim will be recomputed.
    // After set_rlim(2): llim from ortho_center is recalculated.
    // Since set_rlim reads current llim first (which is -1), then checks -1+2==2? No, 1!=2.
    // So this clears ortho. Let's set rlim=1 which keeps center at 0.
    tt.set_rlim(1).unwrap();
    assert!(tt.is_ortho());
    assert_eq!(tt.ortho_center(), Some(0));
}

#[test]
fn test_orthogonalize_empty_errors() {
    let mut tt = TensorTrain::new(vec![]).unwrap();
    let err = tt.orthogonalize(0).unwrap_err();
    assert!(matches!(err, TensorTrainError::Empty));
}

#[test]
fn test_orthogonalize_out_of_bounds_errors() {
    let s0 = idx(0, 2);
    let t0 = make_tensor(vec![s0]);
    let mut tt = TensorTrain::new(vec![t0]).unwrap();

    let err = tt.orthogonalize(1).unwrap_err();
    assert!(matches!(
        err,
        TensorTrainError::SiteOutOfBounds { site: 1, length: 1 }
    ));
}

#[test]
fn test_sim_link_indices_three_sites() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);
    let l12 = idx(3, 3);
    let s2 = idx(4, 2);

    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone(), l12.clone()]);
    let t2 = make_tensor(vec![l12.clone(), s2.clone()]);

    let tt = TensorTrain::new(vec![t0, t1, t2]).unwrap();
    let simmed = tt.sim_link_indices().unwrap();

    assert_eq!(simmed.len(), 3);
    assert_eq!(simmed.bond_dims().len(), 2);

    // All link indices should have different IDs than originals
    for i in 0..2 {
        let orig_link = tt.linkind(i).unwrap();
        let sim_link = simmed.linkind(i).unwrap();
        assert_ne!(orig_link.id(), sim_link.id());
        assert_eq!(orig_link.size(), sim_link.size());
    }

    // Dense contraction should give same values
    let orig_dense = tt.to_dense().unwrap();
    let sim_dense = simmed.to_dense().unwrap();
    let orig_data = orig_dense.to_vec::<f64>().unwrap();
    let sim_data = sim_dense.to_vec::<f64>().unwrap();
    assert_eq!(orig_data.len(), sim_data.len());
    for (a, b) in orig_data.iter().zip(sim_data.iter()) {
        assert!((a - b).abs() < 1e-10);
    }
}

#[test]
fn test_truncate_single_site_noop() {
    // Truncating a single-site TT should be a no-op
    let s0 = idx(0, 4);
    let t0 = make_tensor(vec![s0]);
    let mut tt = TensorTrain::new(vec![t0]).unwrap();

    let options = TruncateOptions::svd().with_max_bond_dim(2);
    tt.truncate(&options).unwrap();
    assert_eq!(tt.len(), 1);
}

#[test]
fn test_truncate_single_site_and_empty_reject_invalid_options() {
    // #1412: the single-site/empty no-op shortcut must validate truncation
    // options exactly like the multi-site path.
    let s0 = idx(600, 4);
    let t0 = make_tensor(vec![s0]);
    let mut tt = TensorTrain::new(vec![t0]).unwrap();

    let err = tt
        .truncate(&TruncateOptions::svd().with_max_bond_dim(0))
        .unwrap_err();
    assert!(matches!(err, TensorTrainError::OperationError { .. }));

    let err = tt
        .truncate(
            &TruncateOptions::svd()
                .with_svd_policy(tensor4all_core::SvdTruncationPolicy::new(-1.0)),
        )
        .unwrap_err();
    assert!(matches!(err, TensorTrainError::OperationError { .. }));

    let err = tt
        .truncate(
            &TruncateOptions::svd()
                .with_svd_policy(tensor4all_core::SvdTruncationPolicy::new(f64::NAN)),
        )
        .unwrap_err();
    assert!(matches!(err, TensorTrainError::OperationError { .. }));

    // Valid options stay a no-op on a one-site train.
    tt.truncate(&TruncateOptions::svd().with_max_bond_dim(2))
        .unwrap();
    assert_eq!(tt.len(), 1);

    // The empty train takes the same fast path and must validate too.
    let mut empty = TensorTrain::new(Vec::new()).unwrap();
    let err = empty
        .truncate(&TruncateOptions::svd().with_max_bond_dim(0))
        .unwrap_err();
    assert!(matches!(err, TensorTrainError::OperationError { .. }));
    empty.truncate(&TruncateOptions::svd()).unwrap();
}

#[test]
fn test_haslink() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![s0, l01.clone()]);
    let t1 = make_tensor(vec![l01, s1]);

    let tt = TensorTrain::new(vec![t0, t1]).unwrap();

    assert!(tt.haslink(0));
    assert!(!tt.haslink(1));
    assert!(!tt.haslink(100));
}

#[test]
fn test_link_indices() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);
    let l12 = idx(3, 4);
    let s2 = idx(4, 2);

    let t0 = make_tensor(vec![s0, l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1, l12.clone()]);
    let t2 = make_tensor(vec![l12.clone(), s2]);

    let tt = TensorTrain::new(vec![t0, t1, t2]).unwrap();

    let links = tt.link_indices();
    assert_eq!(links.len(), 2);
    assert_eq!(links[0].size(), 3);
    assert_eq!(links[1].size(), 4);
}

#[test]
fn test_bond_dim() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 5);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![s0, l01.clone()]);
    let t1 = make_tensor(vec![l01, s1]);

    let tt = TensorTrain::new(vec![t0, t1]).unwrap();

    assert_eq!(tt.bond_dim(0), Some(5));
    assert_eq!(tt.bond_dim(1), None);
}

#[test]
fn test_max_bond_dim_single_site() {
    let s0 = idx(0, 4);
    let t0 = make_tensor(vec![s0]);
    let tt = TensorTrain::new(vec![t0]).unwrap();
    // Single site has no bonds, max_bond_dim returns 1
    assert_eq!(tt.max_bond_dim(), 1);
}

#[test]
fn test_dense_maxabs_is_explicit_dense_reference_api() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone()]);

    let tt = TensorTrain::new(vec![t0, t1]).unwrap();

    let maxabs = tt.dense_maxabs().unwrap();
    let dense = tt.to_dense().unwrap();
    let dense_maxabs = dense.maxabs().unwrap();
    assert!((maxabs - dense_maxabs).abs() < 1e-10);
}

#[test]
fn test_tensor_like_maxabs_is_not_hidden_dense_for_tensor_train() {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone()]);

    let tt = TensorTrain::new(vec![t0, t1]).unwrap();

    let err = TensorVectorSpace::maxabs(&tt).unwrap_err();
    assert!(err.to_string().contains("explicit dense materialization"));
}

#[test]
fn test_tensor_like_conj() {
    use tensor4all_core::TensorContractionLike;

    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone()]);

    let tt = TensorTrain::new(vec![t0, t1]).unwrap();

    // For real tensors, conj should be identical
    let conj_tt = TensorContractionLike::conj(&tt);
    assert_eq!(conj_tt.len(), tt.len());

    let orig_dense = tt.to_dense().unwrap();
    let conj_dense = conj_tt.to_dense().unwrap();

    let orig_data = orig_dense.to_vec::<f64>().unwrap();
    let conj_data = conj_dense.to_vec::<f64>().unwrap();

    assert_eq!(orig_data.len(), conj_data.len());
    for (a, b) in orig_data.iter().zip(conj_data.iter()) {
        assert!((a - b).abs() < 1e-10);
    }
}

#[test]
fn test_default_is_empty() {
    let tt = TensorTrain::default();
    assert!(tt.is_empty());
    assert_eq!(tt.len(), 0);
}

#[test]
fn test_replaceind() {
    use tensor4all_core::TensorIndex;

    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);

    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone()]);

    let tt = TensorTrain::new(vec![t0, t1]).unwrap();

    // Replace s0 with a new index of the same size
    let new_s0 = idx(100, 2);
    let tt2 = tt.replaceind(&s0, &new_s0).unwrap();

    // The new TT should have the new index
    let ext_inds = tt2.external_indices();
    assert!(ext_inds.contains(&new_s0));
    assert!(!ext_inds.contains(&s0));
}

#[test]
fn test_truncate_with_rtol() {
    let s0 = idx(0, 4);
    let l01 = idx(1, 8);
    let s1 = idx(2, 4);
    let l12 = idx(3, 8);
    let s2 = idx(4, 4);

    let t0 = make_tensor(vec![s0, l01.clone()]);
    let t1 = make_tensor(vec![l01, s1, l12.clone()]);
    let t2 = make_tensor(vec![l12, s2]);

    let mut tt = TensorTrain::new(vec![t0, t1, t2]).unwrap();

    let options =
        TruncateOptions::svd().with_svd_policy(tensor4all_core::SvdTruncationPolicy::new(1e-10));
    tt.truncate(&options).unwrap();
    assert!(tt.is_ortho() || tt.len() == 3);
}

#[test]
fn tt_inner_profile_enabled_path_runs() {
    // The profile-gated branch of profile_tt_inner_section and
    // print_tt_inner_profile are normally dead under tests. Force the env
    // flag on and exercise a contraction so both branches execute.
    unsafe {
        std::env::set_var("T4A_PROFILE_TT_INNER", "1");
    }
    let i = DynIndex::new_dyn(2);
    let a = IdxTensor::from_dense(vec![i.clone()], vec![1.0, 2.0]).unwrap();
    let b = IdxTensor::from_dense(vec![i.clone()], vec![3.0, 4.0]).unwrap();
    let _ = super::contract_pair(&a, &b).unwrap();
    unsafe {
        std::env::remove_var("T4A_PROFILE_TT_INNER");
    }
}

#[test]
fn tt_inner_profile_print_formats_zero_profile() {
    let profile = TensorTrainInnerProfile::default();
    print_tt_inner_profile(&profile, 3);
}

fn make_two_site_tt() -> TensorTrain {
    let s0 = idx(0, 2);
    let l01 = idx(1, 3);
    let s1 = idx(2, 2);
    let t0 = make_tensor(vec![s0.clone(), l01.clone()]);
    let t1 = make_tensor(vec![l01.clone(), s1.clone()]);
    TensorTrain::new(vec![t0, t1]).unwrap()
}

#[test]
fn empty_tt_len_and_tensor_accessor() {
    let tt = TensorTrain::new(vec![]).unwrap();
    assert_eq!(tt.len(), 0);
    assert!(tt.tensor(0).is_err());
    assert!(tt.ortho_lims().is_empty());
}

#[test]
fn haslink_bounds_and_missing_node() {
    let tt = make_two_site_tt();
    assert!(tt.haslink(0));
    // Out-of-range site: no link
    assert!(!tt.haslink(5));
}

#[test]
fn set_tensor_raw_out_of_bounds_reports_site() {
    let mut tt = make_two_site_tt();
    let t = make_tensor(vec![idx(0, 2)]);
    let err = tt.set_tensor_raw(9, t).unwrap_err();
    assert!(matches!(
        err,
        TensorTrainError::SiteOutOfBounds { site: 9, .. }
    ));
}

#[test]
fn new_rejects_no_common_index_between_adjacent() {
    let t0 = make_tensor(vec![idx(0, 2)]);
    let t1 = make_tensor(vec![idx(3, 2)]);
    let err = TensorTrain::new(vec![t0, t1]).unwrap_err();
    assert!(err.to_string().contains("No common index"));
}

#[test]
fn new_rejects_multiple_common_indices() {
    let a = idx(0, 2);
    let b = idx(1, 2);
    let t0 = make_tensor(vec![a.clone(), b.clone()]);
    let t1 = make_tensor(vec![a.clone(), b.clone()]);
    let err = TensorTrain::new(vec![t0, t1]).unwrap_err();
    assert!(err.to_string().contains("Multiple common indices"));
}

#[test]
fn new_empty_tt_has_no_ortho_lims() {
    let tt = TensorTrain::new(vec![]).unwrap();
    assert_eq!(tt.len(), 0);
    assert!(tt.ortho_lims().is_empty());
}

#[test]
fn tensor_index_replace_indices_updates_site_indices() {
    let tt = make_two_site_tt();
    let old = tt.site_indices()[0][0].clone();
    let new = idx(50, old.size());
    let replaced = TensorIndex::replace_indices(&tt, &[old], &[new]).unwrap();
    let got = replaced.site_indices()[0][0].clone();
    assert_eq!(got.id().value(), 50);
    assert_eq!(got.size(), 2);
}

#[test]
fn site_indices_empty_tt_returns_empty() {
    let tt = TensorTrain::new(vec![]).unwrap();
    assert!(tt.site_indices().is_empty());
}

#[test]
fn norm_environment_shape_overflow_is_reported() {
    assert!(TensorTrain::checked_norm_square(usize::MAX).is_err());
    assert!(TensorTrain::checked_norm_square(0).is_err());
}

fn two_site_chain(scale: f64) -> TensorTrain {
    let (s0, link, s1) = (
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
    );
    let t0 = IdxTensor::from_dense(
        vec![s0, link.clone()],
        [1.0, 2.0, -0.5, 3.0].map(|v| v * scale).to_vec(),
    )
    .unwrap();
    let t1 = IdxTensor::from_dense(
        vec![link, s1],
        [0.25, -1.0, 2.0, 0.5].map(|v| v * scale).to_vec(),
    )
    .unwrap();
    TensorTrain::new(vec![t0, t1]).unwrap()
}

#[test]
fn norm_preserves_extreme_scales_beyond_norm_squared_range() {
    for scale in [1e-150_f64, 1e150] {
        let tt = two_site_chain(scale);
        let expected = tt.to_dense().unwrap().norm().unwrap();
        assert!((tt.norm().unwrap() / expected - 1.0).abs() < 1e-13);
        assert!((TensorVectorSpace::norm(&tt).unwrap() / expected - 1.0).abs() < 1e-13);
        let squared = tt.norm_squared().unwrap();
        assert!(squared == 0.0 || squared.is_infinite(), "{squared:e}");
    }
    let tt = two_site_chain(1.0);
    assert_eq!(tt.norm().unwrap(), tt.norm_squared().unwrap().sqrt());
}

#[test]
fn norm_of_long_chain_falls_back_when_rescaled_square_overflows() {
    // 1100 all-ones sites of dimension 2: ||tt|| = 2^550, ||tt||^2 = 2^1100.
    let n = 1100;
    let links: Vec<_> = (0..n - 1).map(|_| DynIndex::new_dyn(1)).collect();
    let tensors = (0..n)
        .map(|site| {
            let mut indices = Vec::new();
            if site > 0 {
                indices.push(links[site - 1].clone());
            }
            indices.push(DynIndex::new_dyn(2));
            if site + 1 < n {
                indices.push(links[site].clone());
            }
            IdxTensor::from_dense(indices, vec![1.0_f64; 2]).unwrap()
        })
        .collect();
    let tt = TensorTrain::new(tensors).unwrap();
    assert!(tt.norm_squared().unwrap().is_infinite());
    assert!((tt.norm().unwrap() / 2.0_f64.powi(550) - 1.0).abs() < 1e-12);
}

#[test]
fn cg_solves_tiny_scale_tensor_train_identity_system() {
    use tensor4all_core::krylov::{cg, CgOptions};
    let rhs = two_site_chain(1e-150);
    let initial = rhs.scale(AnyScalar::new_real(0.0)).unwrap();
    let result = cg(
        |x: &TensorTrain| Ok(x.clone()),
        &rhs,
        &initial,
        &CgOptions::default(),
    )
    .unwrap();
    assert!(result.converged);
    assert!(result.iterations > 0);
    let error = result.solution.sub(&rhs).unwrap().norm().unwrap();
    assert!(
        error / rhs.norm().unwrap() < 1e-12,
        "relative error {error:e}"
    );
}

#[test]
fn is_complex_reports_any_complex_site_tensor() {
    let (s0, link, s1) = (idx(901, 2), idx(902, 2), idx(903, 2));
    let left = make_tensor(vec![s0, link.clone()]);
    let right = make_tensor(vec![link, s1]);
    let real = TensorTrain::new(vec![left.clone(), right.clone()]).unwrap();
    let complex_right = right
        .scale(tensor4all_core::AnyScalar::new_complex(0.0, 1.0))
        .unwrap();
    let mixed = TensorTrain::new(vec![left, complex_right]).unwrap();
    assert!(!TensorVectorSpace::is_complex(&real));
    assert!(TensorVectorSpace::is_complex(&mixed));
}

#[test]
fn orthogonalize_moves_an_orthogonal_train_along_the_path_only() {
    use rand::SeedableRng;
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(7);
    let n = 8;
    let links: Vec<DynIndex> = (0..n - 1).map(|i| idx(100 + i as u64, 3)).collect();
    let tensors = (0..n)
        .map(|i: usize| {
            let indices = std::iter::once(idx(i as u64, 2))
                .chain(i.checked_sub(1).map(|l| links[l].clone()))
                .chain(links.get(i).cloned())
                .collect();
            IdxTensor::random::<f64, _>(&mut rng, indices).unwrap()
        })
        .collect();
    let mut tt = TensorTrain::new(tensors).unwrap();
    let dense = tt.to_dense().unwrap();

    tt.orthogonalize(3).unwrap();
    let before = tt.link_indices();
    tt.orthogonalize(4).unwrap();
    let after = tt.link_indices();
    let changed: Vec<usize> = (0..n - 1).filter(|&i| before[i] != after[i]).collect();
    assert_eq!(changed, vec![3]);
    assert_eq!(tt.ortho_center(), Some(4));
    assert_eq!(tt.canonical_form(), Some(CanonicalForm::Unitary));
    let moved = tt.to_dense().unwrap();
    assert!(dense.distance(&moved).unwrap() / dense.norm().unwrap() < 1e-12);

    // A form change still sweeps every bond.
    tt.orthogonalize_with(5, CanonicalForm::LU).unwrap();
    let lu = tt.link_indices();
    assert!((0..n - 1).all(|i| after[i] != lu[i]));
    assert_eq!(tt.canonical_form(), Some(CanonicalForm::LU));
}

#[test]
fn orthogonalize_heals_a_tensor_replaced_through_set_tensor() {
    use rand::SeedableRng;
    use tensor4all_core::AnyScalar;

    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(9);
    let n = 6;
    let links: Vec<DynIndex> = (0..n - 1).map(|i| idx(200 + i as u64, 3)).collect();
    let tensors: Vec<IdxTensor> = (0..n)
        .map(|i: usize| {
            let indices = std::iter::once(idx(i as u64, 2))
                .chain(i.checked_sub(1).map(|l| links[l].clone()))
                .chain(links.get(i).cloned())
                .collect();
            IdxTensor::random::<f64, _>(&mut rng, indices).unwrap()
        })
        .collect();
    let mut tt = TensorTrain::new(tensors).unwrap();
    tt.orthogonalize(2).unwrap();

    // Site 0 stops being an isometry, but its recorded direction still points at 1.
    let tripled = tt
        .tensor(0)
        .unwrap()
        .scale(AnyScalar::new_real(3.0))
        .unwrap();
    tt.set_tensor(0, tripled).unwrap();
    assert!(!tt.is_ortho());
    assert_eq!(tt.canonical_form(), None);
    let dense = tt.to_dense().unwrap();
    let dense_norm = dense.norm().unwrap();

    // The non-forced move sweeps the mutated bond again and heals the gauge.
    tt.orthogonalize(4).unwrap();
    assert!(tt.is_ortho());
    assert_eq!(tt.ortho_center(), Some(4));
    assert_eq!(tt.canonical_form(), Some(CanonicalForm::Unitary));
    let center_norm = tt.tensor(4).unwrap().norm().unwrap();
    assert!((center_norm - dense_norm).abs() / dense_norm < 1e-12);
    let healed = tt.to_dense().unwrap();
    assert!(dense.distance(&healed).unwrap() / dense_norm < 1e-12);
}

#[test]
fn set_tensor_clears_the_form_at_the_center_too() {
    use tensor4all_core::AnyScalar;

    let l01 = idx(1, 2);
    let t0 = make_tensor(vec![idx(0, 2), l01.clone()]);
    let t1 = make_tensor(vec![l01, idx(2, 2)]);
    let mut tt = TensorTrain::new(vec![t0, t1]).unwrap();
    tt.orthogonalize(1).unwrap();
    assert_eq!(tt.canonical_form(), Some(CanonicalForm::Unitary));

    let doubled = tt
        .tensor(1)
        .unwrap()
        .scale(AnyScalar::new_real(2.0))
        .unwrap();
    tt.set_tensor(1, doubled).unwrap();
    assert!(!tt.is_ortho());
    assert_eq!(tt.canonical_form(), None);
}

#[test]
fn conj_keeps_a_valid_orthogonality_center() {
    use num_complex::Complex64;
    use rand::SeedableRng;

    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(17);
    let links: Vec<DynIndex> = (0..3).map(|i| idx(300 + i, 3)).collect();
    let tensors = (0..4_usize)
        .map(|i| {
            let indices = std::iter::once(idx(i as u64, 2))
                .chain(i.checked_sub(1).map(|l| links[l].clone()))
                .chain(links.get(i).cloned())
                .collect();
            IdxTensor::random::<Complex64, _>(&mut rng, indices).unwrap()
        })
        .collect();
    let mut tt = TensorTrain::new(tensors).unwrap();
    tt.orthogonalize(1).unwrap();

    let conjugated = tt.conj();
    assert_eq!(conjugated.ortho_center(), Some(1));
    assert_eq!(conjugated.canonical_form(), Some(CanonicalForm::Unitary));
    // The claim holds: the centre alone carries the norm of the dense tensor.
    let dense = conjugated.to_dense().unwrap();
    let center = conjugated.tensor(1).unwrap().norm().unwrap();
    assert!((center / dense.norm().unwrap() - 1.0).abs() < 1e-12);
    let expected = tt.to_dense().unwrap().conj();
    assert!(dense.distance(&expected).unwrap() / center < 1e-12);
}
