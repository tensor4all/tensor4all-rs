use super::*;
use crate::patched::tests::{batch, check_partition, patch_cores, patch_rank, serial};
use num_complex::Complex64;
use tensor4all_tensorbackend::{explicit::Session, CpuBackend};

fn plan() -> Plan<'static, f64> {
    static OPTIONS: PatchedInterpolativeOptions = PatchedInterpolativeOptions {
        tolerance: 1e-8,
        compression_tolerance: 1e-12,
        max_bond_dim: None,
        max_depth: None,
        max_patches: 4096,
    };
    Plan::new(&[-0.3, 0.2], &[1.1, 1.7], 4, 2, &OPTIONS).unwrap()
}

#[test]
fn wire_prefix_reproduces_recursive_split_rounding_and_rejects_malformed_work() {
    let plan = plan();
    let mut expected = plan.domain.clone();
    for child in [2, 1, 3] {
        expected = expected.split().unwrap().swap_remove(child);
    }
    let decoded = WireBox {
        prefix: vec![vec![0, 1, 1], vec![1, 0, 1]],
        depth: 3,
    }
    .decode(&plan)
    .unwrap();
    assert_eq!(decoded.domain, expected);
    for wire in [
        WireBox {
            prefix: vec![vec![]],
            depth: 0,
        },
        WireBox {
            prefix: vec![vec![0], vec![]],
            depth: 1,
        },
        WireBox {
            prefix: vec![vec![2], vec![0]],
            depth: 1,
        },
        WireBox {
            prefix: vec![vec![0; 4]; 2],
            depth: 4,
        },
    ] {
        assert!(wire.decode(&plan).is_err());
    }
}

fn roundtrip<T: InterpolativeScalar + std::fmt::Debug>() {
    for sites in [1, 3] {
        let mut engine = CpuBackend::with_threads(1).unwrap().into_engine();
        // Nontrivial bond/gauge, plus a separate rank-one case with singleton bonds.
        for bond in [1, 2] {
            let cores = (0..sites)
                .map(|site| {
                    let left = if site == 0 { 1 } else { bond };
                    let right = if site + 1 == sites { 1 } else { bond };
                    let values = (0..left * 2 * right)
                        .map(|x| T::from_f64((x + site + 1) as f64 / 7.0))
                        .collect();
                    ColMajorArray::new(values, vec![left, 2, right]).unwrap()
                })
                .collect();
            let (tree, site_indices) = TreeTN::from_chain_cores(cores).unwrap();
            let tree = tree
                .compress_chain_on_session(1e-12, None, &mut Session::new(&mut engine))
                .unwrap();
            let before = tree.chain_cores::<T>(&site_indices).unwrap();
            let patch = InterpolativePatch {
                prefix: vec![vec![1]],
                tree,
                site_indices,
                external_index: None,
                error_estimate: 0.125,
            };
            let spec = BoxSpec {
                prefix: patch.prefix.clone(),
                depth: 1,
                domain: crate::interval::NInterval::new(&[0.5], &[1.0]).unwrap(),
            };
            let decoded = WirePatch::<T>::encode(patch)
                .unwrap()
                .decode(spec, sites + 1, 2)
                .unwrap()
                .patch
                .unwrap();
            assert_eq!(decoded.error_estimate, 0.125);
            assert_eq!(
                patch_cores::<T>(&decoded),
                before,
                "wire must preserve gauge, values and layout exactly"
            );
        }
    }
}

#[test]
fn host_core_roundtrip_preserves_compressed_real_and_complex_gauge() {
    roundtrip::<f64>();
    roundtrip::<Complex64>();
    // Complex payload with a nonzero imaginary part, including one-site boundaries.
    let (tree, site_indices) = TreeTN::from_chain_cores(vec![ColMajorArray::new(
        vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -4.0)],
        vec![1, 2, 1],
    )
    .unwrap()])
    .unwrap();
    let patch = InterpolativePatch {
        prefix: vec![vec![]],
        tree,
        site_indices,
        external_index: None,
        error_estimate: 0.0,
    };
    let before = patch_cores::<Complex64>(&patch);
    let spec = BoxSpec {
        domain: crate::interval::NInterval::new(&[0.0], &[1.0]).unwrap(),
        prefix: vec![vec![]],
        depth: 0,
    };
    let patch = WirePatch::<Complex64>::encode(patch)
        .unwrap()
        .decode(spec, 1, 2)
        .unwrap()
        .patch
        .unwrap();
    assert_eq!(patch_cores::<Complex64>(&patch), before);
}

fn spec() -> BoxSpec {
    BoxSpec {
        domain: crate::interval::NInterval::new(&[0.0], &[1.0]).unwrap(),
        prefix: vec![vec![]],
        depth: 0,
    }
}

#[test]
fn wire_rejects_invalid_counts_shapes_bonds_and_error_estimates() {
    let wire = |shape: Vec<usize>, len: usize| WirePatch {
        cores: vec![WireCore {
            shape,
            values: vec![0.0_f64; len],
        }],
        error_estimate: 0.0,
    };
    for (shape, len) in [
        (vec![2, 1], 2),
        (vec![1, 3, 1], 3),
        (vec![1, 2, 1], 1),
        (vec![0, 2, 1], 0),
        (vec![2, 2, 1], 4),
        (vec![1, 2, 2], 4),
        (vec![usize::MAX, 2, 1], 0),
    ] {
        assert!(wire(shape, len).decode(spec(), 1, 2).is_err());
    }
    assert!(wire(vec![1, 2, 1], 2).decode(spec(), 2, 2).is_err());
    for error in [-1.0, f64::INFINITY, f64::NAN] {
        let mut invalid = wire(vec![1, 2, 1], 2);
        invalid.error_estimate = error;
        assert!(invalid.decode(spec(), 1, 2).is_err());
    }
    let mismatch = WirePatch {
        cores: vec![
            WireCore {
                shape: vec![1, 2, 2],
                values: vec![0.0_f64; 4],
            },
            WireCore {
                shape: vec![1, 2, 1],
                values: vec![0.0; 2],
            },
        ],
        error_estimate: 0.0,
    };
    assert!(mismatch.decode(spec(), 2, 2).is_err());
}

fn lanes(count: usize, threads: usize) -> TenferroLanes {
    TenferroLanes::new(
        (0..count)
            .map(|_| CpuBackend::with_threads(threads).unwrap().into_engine())
            .collect(),
    )
    .unwrap()
}

fn numerical<T, C>(
    world: &C,
    root: i32,
    count: usize,
    threads: usize,
    dims: usize,
    f: impl Fn(&[f64]) -> T + Sync,
) where
    T: InterpolativeScalar + Send + Sync + Serialize + DeserializeOwned + std::fmt::Debug,
    C: Communicator,
{
    for cap in [None, Some(1)] {
        let options = PatchedInterpolativeOptions {
            max_bond_dim: cap,
            ..Default::default()
        };
        let lower = vec![0.0; dims];
        let upper = vec![1.0; dims];
        let evaluate = |p: ColMajorArrayRef<'_, f64>, exec: Exec<'_>| {
            assert_eq!(exec.budget().get(), threads);
            batch(p, &f)
        };
        let distributed = interpolate_patched_nd_mpi(
            world,
            &mut lanes(count, threads),
            root,
            evaluate,
            &lower,
            &upper,
            3,
            2,
            &options,
        )
        .unwrap();
        if world.rank() == root {
            let distributed = distributed.unwrap();
            let serial = serial(|p, _| batch(p, &f), &lower, &upper, 3, 2, &options).unwrap();
            let local = super::super::interpolate_patched_nd_on_lanes(
                &mut lanes(count, threads),
                evaluate,
                &lower,
                &upper,
                3,
                2,
                &options,
            )
            .unwrap();
            if cap.is_some() {
                assert!(distributed.len() > 1);
            } else {
                assert_eq!(distributed.len(), 1);
            }
            for (actual, (serial, local)) in distributed.iter().zip(serial.iter().zip(&local)) {
                assert_eq!(actual.prefix, serial.prefix);
                assert_eq!(actual.prefix, local.prefix);
                assert_eq!(patch_rank(actual), patch_rank(serial));
                assert_eq!(patch_cores::<T>(actual), patch_cores::<T>(serial));
                assert_eq!(patch_cores::<T>(actual), patch_cores::<T>(local));
                assert_eq!(actual.error_estimate, serial.error_estimate);
            }
            assert_eq!(distributed.len(), serial.len());
            assert_eq!(distributed.len(), local.len());
            check_partition(&distributed, dims, 3, &f, 1e-8);
        } else {
            assert!(distributed.is_none());
        }
    }
}

fn assert_agreed<C: Communicator>(world: &C, error: InterpolativeQttError, contains: &str) {
    let InterpolativeQttError::FanOut { message } = error else {
        panic!("expected FanOut, got {error}");
    };
    assert!(message.contains(contains), "{message}");
    let all = gather(world, 0, message.clone()).unwrap();
    if let Some(all) = all {
        assert!(all.iter().all(|other| other == &message));
    }
}

/// A rendezvous is a protocol assertion, not a performance/timing threshold.
/// Bounded waiting makes missing concurrent lane execution fail without hanging MPI.
fn concurrency<C: Communicator>(world: &C) {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Condvar, Mutex,
    };
    use std::time::Duration;
    let rank = world.rank();
    let arrivals = Mutex::new(0usize);
    let ready = Condvar::new();
    let paired = AtomicBool::new(false);
    let evaluate = |p: ColMajorArrayRef<'_, f64>, _: Exec<'_>| {
        // Root wave spans the whole unit square; later 2D waves contain enough
        // independent boxes for two tasks per rank with batch size two.
        let dims = p.shape()[0];
        let min_x = p
            .data()
            .chunks(dims)
            .map(|x| x[0])
            .fold(f64::INFINITY, f64::min);
        let max_x = p
            .data()
            .chunks(dims)
            .map(|x| x[0])
            .fold(f64::NEG_INFINITY, f64::max);
        if max_x - min_x < 0.26 && !paired.load(Ordering::SeqCst) {
            let mut count = arrivals.lock().unwrap();
            if !paired.load(Ordering::SeqCst) {
                *count += 1;
                if *count == 2 {
                    paired.store(true, Ordering::SeqCst);
                    ready.notify_all();
                } else {
                    let (_count, timeout) = ready
                        .wait_timeout_while(count, Duration::from_secs(10), |_| {
                            !paired.load(Ordering::SeqCst)
                        })
                        .unwrap();
                    assert!(
                        !timeout.timed_out(),
                        "both lanes must enter evaluator concurrently on rank {rank}"
                    );
                }
            }
        }
        Ok::<_, Infallible>(
            p.data()
                .chunks(dims)
                .map(|x| 1.0 + x[0] + 2.0 * x[1])
                .collect(),
        )
    };
    let options = PatchedInterpolativeOptions {
        max_bond_dim: Some(1),
        ..Default::default()
    };
    let result = interpolate_patched_nd_mpi(
        world,
        &mut lanes(2, 1),
        0,
        evaluate,
        &[0.0; 2],
        &[1.0; 2],
        4,
        2,
        &options,
    )
    .unwrap();
    assert!(
        paired.load(Ordering::SeqCst),
        "rank {} did not run both lanes",
        world.rank()
    );
    if let Some(patches) = result {
        check_partition(&patches, 2, 4, |x| 1.0 + x[0] + 2.0 * x[1], 1e-8);
    }
}

#[test]
#[ignore = "initializes MPI: launch with scripts/check-interpolativeqtt-mpi.sh"]
fn launched_mpi() {
    let (universe, support) =
        mpi_api::initialize_with_threading(mpi_api::Threading::Funneled).unwrap();
    assert!(support >= mpi_api::Threading::Funneled);
    let world = universe.world();
    for root in 0..world.size().min(2) {
        for count in [1, 2] {
            for dims in [1, 2] {
                numerical(&world, root, count, 1, dims, |x| {
                    1.0 + x.iter().sum::<f64>()
                });
                numerical(&world, root, count, 2, dims, |x| {
                    Complex64::new(1.0 + x.iter().sum::<f64>(), 0.5 + 2.0 * x[0])
                });
            }
        }
    }
    concurrency(&world);
    invalid_inputs(&world);
    failures(&world);
    root_only_failures(&world);
}

fn invalid_inputs<C: Communicator>(world: &C) {
    let rank = world.rank();
    for case in 0..7 {
        if world.size() == 1 && case >= 3 {
            continue;
        }
        let mut options = PatchedInterpolativeOptions::default();
        let mut root = 0;
        let mut upper = 1.0;
        let mut bits = 3;
        let mut count = 2;
        match case {
            0 => root = -1,
            1 => root = world.size(),
            2 => {
                if rank == world.size() - 1 {
                    bits = 0;
                }
            }
            3 => {
                if rank == 1 {
                    root = 1;
                }
            }
            4 => {
                if rank == 1 {
                    upper = 2.0;
                }
            }
            5 => {
                if rank == 1 {
                    count = 1;
                }
            }
            6 => {
                if rank == 1 {
                    options.tolerance *= 2.0;
                }
            }
            _ => unreachable!(),
        }
        let error = interpolate_patched_nd_mpi(
            world,
            &mut lanes(count, 1),
            root,
            |_, _| -> std::result::Result<Vec<f64>, Infallible> {
                panic!("invalid configuration must not sample")
            },
            &[0.0],
            &[upper],
            bits,
            2,
            &options,
        )
        .unwrap_err();
        assert_agreed(world, error, "validation");
    }
}

fn failures<C: Communicator>(world: &C) {
    for case in 0..5 {
        let mut selected = None;
        for root in 0..world.size().min(2) {
            for count in [1, 2] {
                let options = PatchedInterpolativeOptions {
                    max_bond_dim: Some(1),
                    ..Default::default()
                };
                let error = interpolate_patched_nd_mpi(
                    world,
                    &mut lanes(count, 1),
                    root,
                    |p, _| -> std::result::Result<Vec<f64>, std::io::Error> {
                        if case >= 3
                            || p.data().iter().copied().fold(f64::NEG_INFINITY, f64::max)
                                - p.data().iter().copied().fold(f64::INFINITY, f64::min)
                                < 0.3
                        {
                            match case {
                                0 | 3 => return Err(std::io::Error::other("callback sentinel")),
                                1 | 4 => return Ok(vec![]),
                                _ => return Ok(vec![f64::NAN; p.shape()[1]]),
                            }
                        }
                        Ok(p.data().iter().map(|x| 1.0 + x).collect())
                    },
                    &[0.0],
                    &[1.0],
                    4,
                    2,
                    &options,
                )
                .unwrap_err();
                let message = match case {
                    0 | 3 => "category Evaluation",
                    1 | 4 => "category BatchLength",
                    _ => "category NonFinite",
                };
                assert!(
                    error.source().is_none(),
                    "MPI errors must not retain local callback sources"
                );
                if let InterpolativeQttError::FanOut { message } = &error {
                    assert!(message.contains("wave item 0"), "{message}");
                    assert!(
                        message.contains(if case < 3 {
                            "prefix [[0]]"
                        } else {
                            "prefix [[]]"
                        }),
                        "{message}"
                    );
                    let identity = message.split_once(", wave item").unwrap().1.to_owned();
                    if let Some(previous) = &selected {
                        assert_eq!(&identity, previous);
                    }
                    selected = Some(identity);
                }
                assert_agreed(world, error, message);
            }
        }
    }
    for depth_limit in [true, false] {
        let options = PatchedInterpolativeOptions {
            max_bond_dim: Some(1),
            max_depth: if depth_limit { Some(0) } else { None },
            max_patches: if depth_limit { 4096 } else { 1 },
            ..Default::default()
        };
        let error = interpolate_patched_nd_mpi(
            world,
            &mut lanes(1, 1),
            0,
            |p, _| batch(p, |x| 1.0 + x[0]),
            &[0.0],
            &[1.0],
            4,
            2,
            &options,
        )
        .unwrap_err();
        let diagnostic = match &error {
            InterpolativeQttError::FanOut { message } => message.clone(),
            _ => error.to_string(),
        };
        if world.rank() == 0 {
            if depth_limit {
                assert!(matches!(error, InterpolativeQttError::NotConverged { .. }));
            } else {
                assert!(matches!(
                    error,
                    InterpolativeQttError::PatchLimit { limit: 1 }
                ));
            }
        } else {
            let InterpolativeQttError::FanOut { message } = error else {
                panic!("peer must receive FanOut");
            };
            assert_eq!(diagnostic, message);
        }
        if let Some(messages) = gather(world, 0, diagnostic).unwrap() {
            assert!(messages.iter().all(|message| message == &messages[0]));
        }
    }
}

#[test]
fn a_split_travels_without_a_train_and_only_below_the_depth_limit() {
    for (max_depth, allowed) in [(1, true), (0, false)] {
        let options = PatchedInterpolativeOptions {
            max_depth: Some(max_depth),
            ..Default::default()
        };
        let plan = Plan::<f64>::new(&[0.0], &[1.0], 3, 2, &options).unwrap();
        let decoded = decode_wave::<f64>(vec![Ok(None)], vec![spec()], &plan);
        if allowed {
            let [outcome] = <[_; 1]>::try_from(decoded.unwrap()).unwrap();
            assert!(outcome.patch.is_none());
            assert_eq!(outcome.spec.prefix, spec().prefix);
        } else {
            let error = decoded.unwrap_err().to_string();
            assert!(error.contains("depth limit"), "{error}");
        }
    }
}

fn root_only_failures<C: Communicator>(world: &C) {
    let plan = plan();
    for malformed_count in [true, false] {
        let local = if world.rank() == 0 {
            if malformed_count {
                decode_wave::<f64>(vec![], vec![spec()], &plan).map(|_| ())
            } else {
                let malformed = WirePatch::<f64> {
                    cores: vec![],
                    error_estimate: 0.0,
                };
                decode_wave(vec![Ok(Some(malformed))], vec![spec()], &plan).map(|_| ())
            }
        } else {
            Ok(())
        };
        assert_agreed(
            world,
            agree_root_result(world, 0, local).unwrap_err(),
            "root decode",
        );
    }
    let result: Result<()> = if world.rank() == 0 {
        Err(fan_out("root assembly sentinel"))
    } else {
        Ok(())
    };
    assert_agreed(
        world,
        agree_root_result(world, 0, result).unwrap_err(),
        "root assembly sentinel",
    );
}

#[test]
#[ignore = "initializes MPI: launch with scripts/check-interpolativeqtt-mpi.sh"]
fn launched_execution_ownership() {
    let (universe, _) = mpi_api::initialize_with_threading(mpi_api::Threading::Funneled).unwrap();
    let world = universe.world();
    let result = interpolate_patched_nd_mpi(
        &world,
        &mut lanes(2, 2),
        0,
        |p, exec| {
            assert_eq!(exec.budget().get(), 2);
            batch(p, |x| 1.0 + x[0])
        },
        &[0.0],
        &[1.0],
        1,
        2,
        &Default::default(),
    )
    .unwrap();
    if let Some(patches) = result {
        assert_eq!(patches.len(), 1);
        assert_eq!(patch_cores::<f64>(&patches[0])[0].data(), &[1.0, 1.5]);
    }
    tensor4all_tensorbackend::set_default_cpu_threads(NonZeroUsize::new(1).unwrap()).unwrap();
}

#[test]
#[ignore = "initializes MPI: launch with scripts/check-interpolativeqtt-mpi.sh"]
fn launched_thread_support() {
    let (universe, support) =
        mpi_api::initialize_with_threading(mpi_api::Threading::Single).unwrap();
    if support >= mpi_api::Threading::Funneled {
        return;
    }
    let world = universe.world();
    let error = interpolate_patched_nd_mpi(
        &world,
        &mut lanes(1, 1),
        0,
        |_, _| -> std::result::Result<Vec<f64>, Infallible> {
            panic!("insufficient thread support must not sample")
        },
        &[0.0],
        &[1.0],
        2,
        2,
        &Default::default(),
    )
    .unwrap_err();
    assert_agreed(&world, error, "FUNNELED");
}

#[test]
#[ignore = "initializes MPI: launch with scripts/check-interpolativeqtt-mpi.sh"]
fn launched_entry_thread() {
    let (_universe, support) =
        mpi_api::initialize_with_threading(mpi_api::Threading::Multiple).unwrap();
    if support < mpi_api::Threading::Multiple {
        // A second thread may only call MPI under MULTIPLE; without it this
        // check is not expressible, as in `launched_thread_support`.
        eprintln!("skipping launched_entry_thread: MPI grants {support:?}, not MULTIPLE");
        return;
    }
    // MULTIPLE makes the rejecting collective legal on this non-initializing
    // thread, while the interpolative API still requires initialization-thread entry.
    std::thread::spawn(|| {
        let world = mpi_api::topology::SimpleCommunicator::world();
        let error = interpolate_patched_nd_mpi(
            &world,
            &mut lanes(1, 1),
            0,
            |_, _| -> std::result::Result<Vec<f64>, Infallible> {
                panic!("wrong entry thread must not sample")
            },
            &[0.0],
            &[1.0],
            2,
            2,
            &Default::default(),
        )
        .unwrap_err();
        // Hataori converges the placement preflight before returning.
        assert!(matches!(&error, InterpolativeQttError::FanOut { .. }));
        assert!(error.to_string().contains("main thread"), "{error}");
    })
    .join()
    .unwrap();
}
