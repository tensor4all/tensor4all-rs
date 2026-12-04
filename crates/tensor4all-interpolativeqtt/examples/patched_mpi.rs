//! Real/complex off-grid interpolation with caller-owned hybrid MPI lanes.
//! Launch with `mpiexec -n 2 .../patched_mpi` after selecting one MPI feature.
use hataori_tenferro::TenferroLanes;
#[cfg(feature = "hataori-mpi-rsmpi-rt")]
use mpi_rt as mpi;
use num_complex::Complex64;
use std::convert::Infallible;
use tensor4all_interpolativeqtt::{interpolate_patched_nd_mpi, PatchedInterpolativeOptions};
use tensor4all_tensorbackend::CpuBackend;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (universe, support) = mpi::initialize_with_threading(mpi::Threading::Funneled)
        .ok_or("MPI was already initialized")?;
    assert!(support >= mpi::Threading::Funneled);
    let engines = (0..2)
        .map(|_| CpuBackend::with_threads(2).map(|b| b.into_engine()))
        .collect::<Result<Vec<_>, _>>()?;
    let mut lanes = TenferroLanes::new(engines)?;
    let patches = interpolate_patched_nd_mpi(
        &universe.world(),
        &mut lanes,
        0,
        |points, exec| {
            assert_eq!(exec.budget().get(), 2);
            Ok::<_, Infallible>(
                points
                    .data()
                    .chunks(2)
                    .map(|p| Complex64::new(1.0 + p[0], 2.0 * p[1]))
                    .collect(),
            )
        },
        &[0.0; 2],
        &[1.0; 2],
        3,
        2,
        &PatchedInterpolativeOptions::default(),
    )?;
    if let Some(patches) = patches {
        assert_eq!(patches.len(), 1);
        let patch = &patches[0];
        assert_eq!(patch.prefix, vec![Vec::<usize>::new(); 2]);
        let value = patch.tree.evaluate_point(&patch.site_indices, &[1, 0, 2])?;
        assert!((value.real() - 1.5).abs() < 1e-10);
        assert!((value.imag() - 0.25).abs() < 1e-10);
    }
    Ok(())
}
