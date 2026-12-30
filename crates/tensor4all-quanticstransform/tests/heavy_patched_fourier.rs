#![cfg(feature = "partitioned")]
#[path = "../examples/support/large_fourier.rs"]
mod large_fourier;

use large_fourier::Runs;

// The full 1D/2D R=10/20 grid has up to 2^40 entries, but these tests use
// interpolative construction and 35 cached sample points, never a dense DFT.
#[test]
#[ignore = "heavy: runs in the scheduled heavy-tests workflow (see CONTRIBUTING.md)"]
fn heavy_gaussian_1d_r10_r20() {
    for bits in [10, 20] {
        let measured =
            large_fourier::run_case(bits, 1, false, Runs::ScheduleAndFrontEnd, None).unwrap();
        assert!(measured.reconstruction_bound > 0.0);
        assert!(measured.compressions > 0);
    }
}
#[test]
#[ignore = "heavy: runs in the scheduled heavy-tests workflow (see CONTRIBUTING.md)"]
fn heavy_gaussian_2d_grouped_r10_r20() {
    for bits in [10, 20] {
        let measured =
            large_fourier::run_case(bits, 2, false, Runs::ScheduleAndFrontEnd, None).unwrap();
        assert!(measured.reconstruction_bound > 0.0);
        assert!(measured.compressions > 0);
    }
}

/// Address-space ceiling of the interleaved cases, in KiB: the 8 GiB under
/// which they were accepted (#1279, #1286). The R = 20 certified case keeps it.
const INTERLEAVED_CEILING_KIB: u64 = 8 * 1024 * 1024;
/// Address-space ceiling of the small exact interleaved case, in KiB: the
/// R = 10 ceiling scaled by the physical bond bound `2^R / 2^10` (#1279).
const EXACT_INTERLEAVED_BITS: usize = 6;
const EXACT_INTERLEAVED_CEILING_KIB: u64 =
    INTERLEAVED_CEILING_KIB * (1 << EXACT_INTERLEAVED_BITS) / (1 << 10);
/// Set in the child process that runs an interleaved case under the ceiling.
const INTERLEAVED_CHILD: &str = "T4A_HEAVY_INTERLEAVED_CHILD";

/// Peak resident set size of this process in KiB (`VmHWM`), if the platform
/// reports it.
fn peak_rss_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|line| line.starts_with("VmHWM:"))?;
    line.split_whitespace().nth(1)?.parse().ok()
}

/// Human-readable ceiling for the peak RSS message and failure.
fn ceiling_text(ceiling_kib: u64) -> String {
    if ceiling_kib.is_multiple_of(1024 * 1024) {
        format!("{} GiB", ceiling_kib / (1024 * 1024))
    } else {
        format!("{} MiB", ceiling_kib / 1024)
    }
}

/// Run `case` under the address-space ceiling. On Linux the test re-executes
/// itself as a child with `ulimit -v`, so an allocation above the ceiling fails
/// the child and so this test, instead of the runner's OOM killer ending the
/// job; elsewhere, and inside the child, `case` runs directly and the peak RSS
/// is reported.
fn under_interleaved_ceiling(test: &str, ceiling_kib: u64, case: impl FnOnce()) {
    if std::env::var_os(INTERLEAVED_CHILD).is_some() || !cfg!(target_os = "linux") {
        case();
        match peak_rss_kib() {
            Some(peak) => eprintln!(
                "peak RSS {:.2} GiB (address-space ceiling {})",
                peak as f64 / (1024.0 * 1024.0),
                ceiling_text(ceiling_kib)
            ),
            None => eprintln!("peak RSS not reported on this platform"),
        }
        return;
    }
    // Test names omit the crate, the first segment of `module_path!`.
    let path = module_path!();
    let module = path.split_once("::").map_or(path, |(_, rest)| rest);
    let name = format!("{module}::{test}");
    let status = std::process::Command::new("sh")
        .arg("-c")
        .arg(format!("ulimit -v {ceiling_kib} && exec \"$0\" \"$@\""))
        .arg(std::env::current_exe().unwrap())
        .args([
            "--exact",
            &name,
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(INTERLEAVED_CHILD, "1")
        .status()
        .unwrap();
    assert!(
        status.success(),
        "{test} failed under the {} ceiling: {status}",
        ceiling_text(ceiling_kib)
    );
}

// Two interleaved axes at R = 6, the exact image by zip-up without certified
// truncation: the exact reference application used to form input bond x
// operator bond wide site tensors (19 x 64 = 1216 here) and run out of memory;
// the zip-up keeps every bond at its physical bound, at most `2^R = 64` here
// (#1279), and the exact images factorize by QR (#1285). Its peak follows that
// physical bound, not the compressed rank, so the case runs under the ceiling
// scaled with R from the R = 10 8 GiB ceiling (512 MiB here; the R = 6 peak is
// 0.06 GiB). The R = 10 case alone took 1222 s; R = 6 keeps the same
// exact-image, ceiling and sampled-spectrum check in under a second here.
#[test]
#[ignore = "heavy: runs in the scheduled heavy-tests workflow (see CONTRIBUTING.md)"]
fn heavy_gaussian_2d_interleaved_exact() {
    under_interleaved_ceiling(
        "heavy_gaussian_2d_interleaved_exact",
        EXACT_INTERLEAVED_CEILING_KIB,
        || {
            let measured = large_fourier::run_case(
                EXACT_INTERLEAVED_BITS,
                2,
                true,
                Runs::ScheduleAndFrontEnd,
                None,
            )
            .unwrap();
            assert!(measured.reconstruction_bound > 0.0);
            assert!(measured.compressions > 0);
        },
    );
}

// Two interleaved axes at R = 20, where the exact image itself can be 7200
// wide over the middle of the chain: the leaves are applied with the certified
// truncation (#1286), which never forms that image, given half of the
// allowance. `run_case` checks the sampled spectrum against the reported bound,
// which now includes the certified application bounds. Only the front end runs,
// because each leaf's exact factors take minutes to build.
#[test]
#[ignore = "heavy: runs in the scheduled heavy-tests workflow (see CONTRIBUTING.md)"]
fn heavy_gaussian_2d_interleaved_r20_certified() {
    under_interleaved_ceiling(
        "heavy_gaussian_2d_interleaved_r20_certified",
        INTERLEAVED_CEILING_KIB,
        || {
            let measured =
                large_fourier::run_case(20, 2, true, Runs::FrontEndOnly, Some(0.5)).unwrap();
            // `run_case` (examples/support/large_fourier.rs) already asserts, on the
            // front-end report, `error_bound <= absolute_tolerance` (the allowance,
            // `max(atol, rtol * reference_scale)`) and that the sampled error is within
            // `error_bound` plus its construction allowance.
            assert!(measured.reconstruction_bound > 0.0);
            assert_eq!(measured.certified_share, Some(0.5));
        },
    );
}

#[test]
#[ignore = "heavy: runs in the scheduled heavy-tests workflow (see CONTRIBUTING.md)"]
fn heavy_deep_graded_roundtrip_r20_and_r30_with_volume_budget() {
    use num_complex::Complex64;
    use tensor4all_core::{DynIndex, IdxTensor, SvdTruncationPolicy, TensorVectorSpace};
    use tensor4all_partitionedtreetn::{
        reconstruction::{
            MergeBudget, MergeRefineOptions, OutputRegion, UniformMergeRefineOptions,
        },
        PartitionedTreeTN, Projector, SubDomainTreeTN,
    };
    use tensor4all_quanticstransform::{patched_fourier_transform_uniform, FourierOptions};
    use tensor4all_treetn::{TreeTN, TruncationOptions};

    let graded_periodic_regions = |max_depth: usize| -> Vec<OutputRegion> {
        let mut regions = Vec::with_capacity(2 * max_depth);
        for d in 2..max_depth {
            regions.push(OutputRegion::new(d, 1));
            regions.push(OutputRegion::new(d, (1usize << d) - 2));
        }
        regions.push(OutputRegion::new(max_depth, 0));
        regions.push(OutputRegion::new(max_depth, 1));
        regions.push(OutputRegion::new(max_depth, (1usize << max_depth) - 2));
        regions.push(OutputRegion::new(max_depth, (1usize << max_depth) - 1));
        regions
    };

    let uniform_regions = |depth: usize| -> Vec<OutputRegion> {
        (0..(1usize << depth))
            .map(|prefix| OutputRegion::new(depth, prefix))
            .collect()
    };

    for (r, d_in, d_max) in [(20usize, 5usize, 15usize), (30usize, 5usize, 25usize)] {
        let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
        let alpha = 1.0e-3_f64;
        let mut tree = TreeTN::new();
        let mut prev_bond: Option<DynIndex> = None;
        for (j, site) in sites.iter().enumerate() {
            let weight = 2.0_f64.powi((r - 1 - j) as i32);
            let mut inds = Vec::with_capacity(3);
            if let Some(left) = prev_bond.clone() {
                inds.push(left);
            }
            inds.push(site.clone());
            let next_bond = if j + 1 < r {
                let b = DynIndex::new_dyn(1);
                inds.push(b.clone());
                Some(b)
            } else {
                None
            };
            let tensor = IdxTensor::from_dense_compact(
                inds,
                vec![
                    Complex64::new(1.0, 0.0),
                    Complex64::new((-alpha * weight).exp(), 0.0),
                ],
            )
            .expect("core");
            tree.add_tensor(j, tensor).expect("node");
            if let Some(left) = prev_bond {
                let prev_node = tree.node_index(&(j - 1)).expect("prev");
                let cur_node = tree.node_index(&j).expect("cur");
                tree.connect(prev_node, &left, cur_node, &left)
                    .expect("connect");
            }
            prev_bond = next_bond;
        }
        let base = SubDomainTreeTN::from_treetn(tree).expect("base");
        let mut parts = Vec::new();
        for region in uniform_regions(d_in) {
            let &(depth, prefix) = &region.axes()[0];
            let mut proj = Projector::new();
            for (pos, site) in sites.iter().enumerate().take(depth) {
                proj.insert(site.clone(), (prefix >> (depth - 1 - pos)) & 1)
                    .expect("insert");
            }
            if let Some(sub) = base.project(&proj).expect("project") {
                parts.push(sub);
            }
        }
        let uniform_in = PartitionedTreeTN::from_subdomains(parts).expect("partition");
        let in_norm = uniform_in.norm().expect("in norm");

        let graded_targets = graded_periodic_regions(d_max);
        let fwd_opts = UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                output_depth: Some(d_max),
                output_regions: Some(graded_targets.clone()),
                ..Default::default()
            },
            stop_at_output_regions: true,
            merge_budget: MergeBudget::Volume {
                cutoff: 1.0e-24,
                reference_norm_squared: None,
            },
            truncation: TruncationOptions::default()
                .with_svd_policy(SvdTruncationPolicy::new(1.0e-13))
                .with_max_bond_dim(32),
            compute_error_bound: false,
            ..Default::default()
        };
        let t0 = std::time::Instant::now();
        let fwd = patched_fourier_transform_uniform(
            &uniform_in,
            &0,
            std::slice::from_ref(&sites),
            FourierOptions::forward(),
            &fwd_opts,
        )
        .expect("deep forward");
        let fwd_ms = t0.elapsed().as_millis();
        eprintln!(
            "R={r} fwd: regions={}/{} max_bond={} time={}ms",
            fwd.report().region_count,
            graded_targets.len(),
            fwd.report().max_bond_dim,
            fwd_ms
        );
        assert!(fwd.report().region_count <= graded_targets.len());
        let graded_part = fwd.into_partition().expect("deep forward partition");

        let rev_sites: Vec<DynIndex> = sites.iter().rev().cloned().collect();
        let inv_opts = UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                output_depth: Some(d_max),
                output_regions: Some(uniform_regions(d_in)),
                ..Default::default()
            },
            stop_at_output_regions: true,
            merge_budget: MergeBudget::Volume {
                cutoff: 1.0e-24,
                reference_norm_squared: None,
            },
            truncation: TruncationOptions::default()
                .with_svd_policy(SvdTruncationPolicy::new(1.0e-13))
                .with_max_bond_dim(32),
            compute_error_bound: false,
            ..Default::default()
        };
        let t1 = std::time::Instant::now();
        let inv = patched_fourier_transform_uniform(
            &graded_part,
            &0,
            &[rev_sites],
            FourierOptions::inverse(),
            &inv_opts,
        )
        .expect("deep inverse");
        let inv_ms = t1.elapsed().as_millis();
        let inv_regions = inv.report().region_count;
        let inv_max_bond = inv.report().max_bond_dim;
        let back_part = inv.into_partition().expect("deep inverse partition");
        let diff_norm = back_part
            .sub(&uniform_in)
            .expect("sub")
            .norm()
            .expect("diff norm");
        let rel_err = diff_norm / in_norm;
        eprintln!(
            "R={r} inv: regions={inv_regions} max_bond={inv_max_bond} time={}ms rel_err={rel_err:.3e}",
            inv_ms
        );
        assert!(
            rel_err < 1.0e-10,
            "R={r} deep graded round-trip rel_err={rel_err}"
        );
    }
}

#[test]
#[ignore = "heavy: runs in the scheduled heavy-tests workflow (see CONTRIBUTING.md)"]
fn heavy_heterogeneous_graded_input_depths_2_to_25_norm_budget() {
    use num_complex::Complex64;
    use tensor4all_core::{DynIndex, IdxTensor, SvdTruncationPolicy, TensorVectorSpace};
    use tensor4all_partitionedtreetn::{
        reconstruction::{
            MergeBudget, MergeRefineOptions, OutputRegion, UniformMergeRefineOptions,
        },
        PartitionedTreeTN, Projector, SubDomainTreeTN,
    };
    use tensor4all_quanticstransform::{patched_fourier_transform_uniform, FourierOptions};
    use tensor4all_treetn::{TreeTN, TruncationOptions};

    let (r, d_out, d_max) = (30usize, 5usize, 25usize);
    let mut graded_regions = Vec::with_capacity(2 * d_max);
    for d in 2..d_max {
        graded_regions.push(OutputRegion::new(d, 1));
        graded_regions.push(OutputRegion::new(d, (1usize << d) - 2));
    }
    graded_regions.push(OutputRegion::new(d_max, 0));
    graded_regions.push(OutputRegion::new(d_max, 1));
    graded_regions.push(OutputRegion::new(d_max, (1usize << d_max) - 2));
    graded_regions.push(OutputRegion::new(d_max, (1usize << d_max) - 1));

    let uniform_targets: Vec<OutputRegion> = (0..(1usize << d_out))
        .map(|prefix| OutputRegion::new(d_out, prefix))
        .collect();

    let sites: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    let alpha = 1.0e-3_f64;
    let mut tree = TreeTN::new();
    let mut prev_bond: Option<DynIndex> = None;
    for (j, site) in sites.iter().enumerate() {
        let weight = 2.0_f64.powi((r - 1 - j) as i32);
        let mut inds = Vec::with_capacity(3);
        if let Some(left) = prev_bond.clone() {
            inds.push(left);
        }
        inds.push(site.clone());
        let next_bond = if j + 1 < r {
            let b = DynIndex::new_dyn(1);
            inds.push(b.clone());
            Some(b)
        } else {
            None
        };
        let tensor = IdxTensor::from_dense_compact(
            inds,
            vec![
                Complex64::new(1.0, 0.0),
                Complex64::new((-alpha * weight).exp(), 0.0),
            ],
        )
        .expect("core");
        tree.add_tensor(j, tensor).expect("node");
        if let Some(left) = prev_bond {
            let prev_node = tree.node_index(&(j - 1)).expect("prev");
            let cur_node = tree.node_index(&j).expect("cur");
            tree.connect(prev_node, &left, cur_node, &left)
                .expect("connect");
        }
        prev_bond = next_bond;
    }

    let base = SubDomainTreeTN::from_treetn(tree).expect("base");
    let mut parts = Vec::with_capacity(graded_regions.len());
    for region in &graded_regions {
        let &(depth, prefix) = &region.axes()[0];
        let mut proj = Projector::new();
        for (pos, site) in sites.iter().enumerate().take(depth) {
            proj.insert(site.clone(), (prefix >> (depth - 1 - pos)) & 1)
                .expect("insert");
        }
        if let Some(sub) = base.project(&proj).expect("project") {
            parts.push(sub);
        }
    }
    let graded_in = PartitionedTreeTN::from_subdomains(parts).expect("graded input");
    assert_eq!(graded_in.len(), graded_regions.len());
    let in_norm = graded_in.norm().expect("in norm");

    // Forward: heterogeneous graded input (depths 2..=25) -> uniform (d_out = 5) under MergeBudget::Norm.
    let fwd_opts = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            output_depth: Some(d_max),
            output_regions: Some(uniform_targets.clone()),
            ..Default::default()
        },
        stop_at_output_regions: true,
        merge_budget: MergeBudget::Norm,
        truncation: TruncationOptions::default()
            .with_svd_policy(SvdTruncationPolicy::new(1.0e-12))
            .with_max_bond_dim(32),
        compute_error_bound: false,
        ..Default::default()
    };
    let t0 = std::time::Instant::now();
    let fwd = patched_fourier_transform_uniform(
        &graded_in,
        &0,
        std::slice::from_ref(&sites),
        FourierOptions::forward(),
        &fwd_opts,
    )
    .expect("graded->uniform Norm forward");
    let fwd_ms = t0.elapsed().as_millis();
    assert_eq!(fwd.report().region_count, uniform_targets.len());
    let uniform_mid = fwd.into_partition().expect("uniform mid partition");

    // Inverse: uniform (d_out = 5) -> graded (depths 2..=25) under MergeBudget::Norm.
    let rev_sites: Vec<DynIndex> = sites.iter().rev().cloned().collect();
    let inv_opts = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            output_depth: Some(d_max),
            output_regions: Some(graded_regions.clone()),
            ..Default::default()
        },
        stop_at_output_regions: true,
        merge_budget: MergeBudget::Norm,
        truncation: TruncationOptions::default()
            .with_svd_policy(SvdTruncationPolicy::new(1.0e-12))
            .with_max_bond_dim(32),
        compute_error_bound: false,
        ..Default::default()
    };
    let t1 = std::time::Instant::now();
    let inv = patched_fourier_transform_uniform(
        &uniform_mid,
        &0,
        &[rev_sites],
        FourierOptions::inverse(),
        &inv_opts,
    )
    .expect("uniform->graded Norm inverse");
    let inv_ms = t1.elapsed().as_millis();
    assert_eq!(inv.report().region_count, graded_regions.len());
    let back_part = inv.into_partition().expect("graded back partition");

    let diff_norm = back_part
        .sub(&graded_in)
        .expect("sub")
        .norm()
        .expect("diff norm");
    let rel_err = diff_norm / in_norm;
    eprintln!(
        "R={r} Norm graded(2..={d_max})->uniform({d_out})->graded: fwd={fwd_ms}ms inv={inv_ms}ms rel_err={rel_err:.3e}"
    );
    assert!(
        rel_err < 1.0e-10,
        "R={r} Norm heterogeneous graded round-trip rel_err={rel_err}"
    );
}
