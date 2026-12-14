//! This separate process proves construction never initializes the global backend.
use std::{convert::Infallible, num::NonZeroUsize};
use tensor4all_interpolativeqtt::{
    interpolate_patched_nd, interpolate_patched_nd_vector, PatchedInterpolativeOptions,
};
use tensor4all_tensorbackend::{set_default_cpu_threads, CpuBackend, CpuExecutionContext};

#[test]
fn patched_construction_leaves_global_backend_uninitialized() {
    let options = PatchedInterpolativeOptions {
        max_bond_dim: Some(1),
        ..Default::default()
    };
    let evaluate = |p: tensor4all_core::ColMajorArrayRef<'_, f64>,
                    _: tensor4all_tensorbackend::Exec<'_>| {
        Ok::<_, Infallible>(p.data().iter().map(|x| 1.0 + x).collect())
    };
    let evaluate_vec = |p: tensor4all_core::ColMajorArrayRef<'_, f64>,
                        _: tensor4all_tensorbackend::Exec<'_>| {
        Ok::<_, Infallible>(p.data().iter().flat_map(|&x| [1.0 + x, 2.0 - x]).collect())
    };
    // The serial entry runs in the caller's context: the evaluator sees its
    // two-thread budget, not an internally created one-thread backend.
    let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(2).unwrap());
    let patches = interpolate_patched_nd(
        &context,
        |p, exec: tensor4all_tensorbackend::Exec<'_>| {
            assert_eq!(exec.budget().get(), 2);
            evaluate(p, exec)
        },
        &[0.0],
        &[1.0],
        4,
        3,
        &options,
    )
    .unwrap();
    assert!(patches.len() > 1);
    let mut vec_engine = CpuBackend::with_threads(2).unwrap().into_engine();
    let vec_patches = interpolate_patched_nd_vector(
        &mut vec_engine,
        |p, exec: tensor4all_tensorbackend::Exec<'_>| {
            assert_eq!(exec.budget().get(), 2);
            evaluate_vec(p, exec)
        },
        2,
        &[0.0],
        &[1.0],
        4,
        3,
        &options,
    )
    .unwrap();
    assert!(vec_patches.len() > 1);
    assert!(vec_patches.iter().all(|p| p.external_index.is_some()));
    #[cfg(feature = "parallel")]
    {
        use tensor4all_interpolativeqtt::{
            interpolate_patched_nd_on_lanes, interpolate_patched_nd_vector_on_lanes,
        };
        let mut lanes = hataori_tenferro::TenferroLanes::new(
            (0..2)
                .map(|_| CpuBackend::with_threads(2).unwrap().into_engine())
                .collect(),
        )
        .unwrap();
        let parallel =
            interpolate_patched_nd_on_lanes(&mut lanes, evaluate, &[0.0], &[1.0], 4, 3, &options)
                .unwrap();
        assert_eq!(patches.len(), parallel.len());
        let parallel_vec = interpolate_patched_nd_vector_on_lanes(
            &mut lanes,
            evaluate_vec,
            2,
            &[0.0],
            &[1.0],
            4,
            3,
            &options,
        )
        .unwrap();
        assert_eq!(vec_patches.len(), parallel_vec.len());
    }
    // This setter fails once a process-global backend has been initialized.
    set_default_cpu_threads(NonZeroUsize::new(1).unwrap()).unwrap();
}
