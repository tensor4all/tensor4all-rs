//! Per-cell volume merge budgets of the uniform butterfly schedule
//! (`UniformMergeRefineOptions::merge_budget_sites` with
//! `MergeBudget::Volume`): each budget cell pins its own reference norm, so a
//! weak cell is judged against its own content rather than the whole output's.

use tenferro_cpu::CpuEngine;
use tensor4all_core::{AnyScalar, DynIndex, IdxTensor};
use tensor4all_partitionedtreetn::{
    reconstruction::{
        schedule_merge_refine_uniform, schedule_merge_refine_uniform_on_lanes, MergeBudget,
        MergeRefineOptions, MergeRefineResult, OperatorApplication, OutputRegion,
        ReconstructionTarget, ReconstructionTolerance, SubsetOperatorOptions,
        UniformMergeRefineOptions,
    },
    PartitionedTreeTN, PartitionedTreeTNError, Projector, SubDomainTreeTN,
};
use tensor4all_treetn::LinearOperator;

use crate::uniform_merge_refine::{
    build_diagonal_mpo, chain_from_dense, make_lanes, relative_tail_policy, uniform_partition,
};

const CUTOFF: f64 = 1.0e-6;

/// A mixed-scale input with two budget cells.
///
/// Sites in chain order: `a0 a1 a2` (one selected axis of three bits), `c`
/// (the budget cell, `c = 0` strong and `c = 1` scaled by `weak_scale`), and
/// `y` (a projected spectator bit outside the budget cell, as an untransformed
/// spatial axis is). The input is partitioned on `a0 a1 c y`, so the schedule
/// runs two butterfly levels over four spectator cells `(c, y)` that form two
/// budget cells `c`.
struct MixedScale {
    sites: Vec<DynIndex>,
    selection: Vec<DynIndex>,
    cell: DynIndex,
    untransformed: DynIndex,
    partition: PartitionedTreeTN<usize>,
    preimage: ReconstructionTarget,
    op: LinearOperator<IdxTensor, usize>,
}

fn mixed_scale_fixture(weak_scale: f64) -> MixedScale {
    let sites: Vec<DynIndex> = (0..5).map(|_| DynIndex::new_dyn(2)).collect();
    // Column-major over [a0, a1, a2, c, y]: a generic profile per cell, the
    // c = 1 cell scaled down by `weak_scale`.
    let values: Vec<f64> = (0..32usize)
        .map(|index| {
            let profile =
                (1.3 * index as f64 + 0.4).sin() + 0.5 * (2.1 * (index * index) as f64).cos();
            let c = (index >> 3) & 1;
            if c == 1 {
                weak_scale * profile
            } else {
                profile
            }
        })
        .collect();
    let state = chain_from_dense(&sites, &values);
    let partition = uniform_partition(
        &state,
        &[
            sites[0].clone(),
            sites[1].clone(),
            sites[3].clone(),
            sites[4].clone(),
        ],
    );
    let preimage =
        ReconstructionTarget::from_partition(&partition, &mut CpuEngine::serial()).unwrap();
    MixedScale {
        selection: sites[0..3].to_vec(),
        cell: sites[3].clone(),
        untransformed: sites[4].clone(),
        sites,
        partition,
        preimage,
        op: build_diagonal_mpo(3),
    }
}

/// `fixture` with its `c = 1` cell scaled to exact zeros.
fn with_zero_weak_cell(fixture: MixedScale) -> MixedScale {
    let cell_part = |value: usize| {
        PartitionedTreeTN::from_subdomains(
            fixture
                .partition
                .values()
                .filter(|patch| patch.projector().get(&fixture.cell) == Some(value))
                .cloned()
                .collect(),
        )
        .unwrap()
    };
    let zero = cell_part(1).scale(AnyScalar::new_real(0.0)).unwrap();
    let patches = cell_part(0)
        .values()
        .chain(zero.values())
        .cloned()
        .collect();
    let partition = PartitionedTreeTN::from_subdomains(patches).unwrap();
    let preimage =
        ReconstructionTarget::from_partition(&partition, &mut CpuEngine::serial()).unwrap();
    MixedScale {
        partition,
        preimage,
        ..fixture
    }
}

fn volume_options(budget_sites: Option<Vec<DynIndex>>) -> UniformMergeRefineOptions<usize> {
    UniformMergeRefineOptions {
        merge_budget: MergeBudget::Volume {
            cutoff: CUTOFF,
            reference_norm_squared: None,
        },
        merge_budget_sites: budget_sites,
        truncation: relative_tail_policy(CUTOFF),
        ..Default::default()
    }
}

/// The error of a run that must fail, without printing a whole result.
fn expect_error(
    result: Result<MergeRefineResult<usize>, PartitionedTreeTNError>,
    what: &str,
) -> PartitionedTreeTNError {
    match result {
        Ok(_) => panic!("{what}: expected an error, the run succeeded"),
        Err(error) => error,
    }
}

fn run(
    preimage: &ReconstructionTarget,
    fixture: &MixedScale,
    options: &UniformMergeRefineOptions<usize>,
) -> Result<MergeRefineResult<usize>, PartitionedTreeTNError> {
    schedule_merge_refine_uniform(
        preimage,
        &0,
        &fixture.op,
        &fixture.selection,
        &SubsetOperatorOptions { unitary: true },
        options,
    )
}

/// The dense sum of the stored regions of `result` in budget cell `c = value`,
/// or `None` when that cell stores nothing.
fn cell_dense(
    result: &MergeRefineResult<usize>,
    cell: &DynIndex,
    value: usize,
) -> Option<IdxTensor> {
    let patches: Vec<_> = result
        .clone()
        .into_partition()
        .unwrap()
        .values()
        .filter(|patch| patch.projector().get(cell) == Some(value))
        .cloned()
        .collect();
    if patches.is_empty() {
        return None;
    }
    Some(
        PartitionedTreeTN::from_subdomains(patches)
            .unwrap()
            .to_treetn()
            .unwrap()
            .to_dense()
            .unwrap(),
    )
}

/// `‖result_c − exact_c‖` and `‖exact_c‖` of budget cell `c = value`.
fn cell_error(
    result: &MergeRefineResult<usize>,
    exact: &MergeRefineResult<usize>,
    cell: &DynIndex,
    value: usize,
) -> (f64, f64) {
    let exact_dense = cell_dense(exact, cell, value).expect("the exact run stores every cell");
    let exact_norm = exact_dense.norm().unwrap();
    let error = match cell_dense(result, cell, value) {
        Some(dense) => dense.sub(&exact_dense).unwrap().norm().unwrap(),
        None => exact_norm,
    };
    (error, exact_norm)
}

/// The bits of every stored region of `result` in budget cell `c = value`, in
/// canonical region order.
fn cell_bits(
    result: &MergeRefineResult<usize>,
    cell: &DynIndex,
    value: usize,
) -> Vec<(Projector, Vec<Vec<u64>>)> {
    result
        .regions()
        .filter(|(projector, _)| projector.get(cell) == Some(value))
        .map(|(projector, terms)| {
            let bits = terms
                .iter()
                .flat_map(|term| {
                    let mut nodes = term.data().node_names();
                    nodes.sort();
                    nodes
                        .into_iter()
                        .map(|node| {
                            let index = term.data().node_index(&node).unwrap();
                            term.data()
                                .tensor(index)
                                .unwrap()
                                .to_vec::<f64>()
                                .unwrap()
                                .into_iter()
                                .map(f64::to_bits)
                                .collect::<Vec<u64>>()
                        })
                        .collect::<Vec<_>>()
                })
                .collect();
            (projector.clone(), bits)
        })
        .collect()
}

/// The preimage restricted to budget cell `c = value`, as a target of its own.
fn cell_preimage(fixture: &MixedScale, value: usize) -> ReconstructionTarget {
    let patches: Vec<_> = fixture
        .partition
        .values()
        .filter(|patch| patch.projector().get(&fixture.cell) == Some(value))
        .cloned()
        .collect();
    ReconstructionTarget::from_partition(
        &PartitionedTreeTN::from_subdomains(patches).unwrap(),
        &mut CpuEngine::serial(),
    )
    .unwrap()
}

#[test]
fn per_cell_volume_budget_keeps_a_weak_cell_the_global_reference_drops() {
    let fixture = mixed_scale_fixture(1.0e-4);
    let exact = run(
        &fixture.preimage,
        &fixture,
        &UniformMergeRefineOptions::default(),
    )
    .unwrap();

    // One reference for the whole output: the weak cell's regions fall below
    // their volume share of `cutoff · ‖F‖²` and are dropped entirely.
    let global = run(&fixture.preimage, &fixture, &volume_options(None)).unwrap();
    assert!(
        cell_dense(&global, &fixture.cell, 1).is_none(),
        "the fixture must reproduce the global reference dropping the weak cell"
    );

    // One reference per budget cell `c` (the untransformed bit `y` is outside
    // it): each cell keeps its content to its own relative accuracy.
    let per_cell = run(
        &fixture.preimage,
        &fixture,
        &volume_options(Some(vec![fixture.cell.clone()])),
    )
    .unwrap();
    // Per budget cell `g`, a level's region budgets sum to `cutoff · ‖F_g‖²`.
    // A region's `J ≤ 2` jobs each discard at most `B_r / J` at each of the 4
    // bonds of the chain, and a dropped region at most `B_r`, so a level's
    // error is at most `√((4 J + 1) · cutoff) · ‖F_g‖`; the levels add by the
    // triangle inequality.
    let levels = per_cell.report().levels.len() as f64;
    let bound_factor = levels * ((4.0 * 2.0 + 1.0) * CUTOFF).sqrt();
    for value in 0..2 {
        let (error, norm) = cell_error(&per_cell, &exact, &fixture.cell, value);
        assert!(
            error <= bound_factor * norm,
            "cell c = {value}: error {error:e} exceeds {bound_factor:e} · ‖F_c‖ = {:e}",
            bound_factor * norm
        );
    }
    let (weak_error, weak_norm) = cell_error(&per_cell, &exact, &fixture.cell, 1);
    assert!(weak_norm > 0.0 && weak_error < weak_norm);

    // The per-level budget still totals `cutoff · ‖F‖²`, now as `Σ_g cutoff · ‖F_g‖²`.
    let reference_squared = exact.report().reference_scale.powi(2);
    for level in &per_cell.report().levels {
        let expected = CUTOFF * reference_squared;
        assert!(
            (level.allocated_error_squared - expected).abs() <= 1e-12 * expected,
            "level {}: allocated_error_squared {} differs from cutoff·‖F‖² = {expected}",
            level.level,
            level.allocated_error_squared
        );
    }
}

#[test]
fn per_cell_volume_budget_matches_separate_runs_per_cell_bit_for_bit() {
    let fixture = mixed_scale_fixture(1.0e-4);
    let filters: [Option<Vec<OutputRegion>>; 2] = [
        None,
        // Output selection: one of the two level-1 output regions.
        Some(vec![OutputRegion::per_axis(vec![(1, 1)])]),
    ];
    for regions in filters {
        let with_filter = |budget_sites| {
            let mut options = volume_options(budget_sites);
            options.merge_refine = MergeRefineOptions {
                output_regions: regions.clone(),
                ..Default::default()
            };
            options
        };
        let per_cell = run(
            &fixture.preimage,
            &fixture,
            &with_filter(Some(vec![fixture.cell.clone()])),
        )
        .unwrap();
        for value in 0..2 {
            // A cell run on its own pins its own norm as the whole reference,
            // over the same regions, volumes and jobs.
            let alone = run(
                &cell_preimage(&fixture, value),
                &fixture,
                &with_filter(None),
            )
            .unwrap();
            let grouped_bits = cell_bits(&per_cell, &fixture.cell, value);
            assert!(!grouped_bits.is_empty(), "cell c = {value} stores regions");
            assert_eq!(
                grouped_bits,
                cell_bits(&alone, &fixture.cell, value),
                "cell c = {value}, filter {regions:?}: grouped run differs from the cell run alone"
            );
        }
    }
}

#[test]
fn per_cell_volume_budget_lanes_match_serial_for_any_item_sites() {
    let fixture = mixed_scale_fixture(1.0e-4);
    let options = volume_options(Some(vec![fixture.cell.clone()]));
    let serial = run(&fixture.preimage, &fixture, &options).unwrap();
    let item_groupings: [Option<Vec<DynIndex>>; 4] = [
        None,
        Some(vec![fixture.untransformed.clone()]),
        Some(vec![fixture.cell.clone()]),
        Some(vec![fixture.untransformed.clone(), fixture.cell.clone()]),
    ];
    for n_lanes in [1usize, 2, 4] {
        for item_sites in &item_groupings {
            let mut lanes = make_lanes(n_lanes);
            let on_lanes = schedule_merge_refine_uniform_on_lanes(
                &mut lanes,
                &fixture.preimage,
                &0,
                &fixture.op,
                &fixture.selection,
                &SubsetOperatorOptions { unitary: true },
                &options,
                item_sites.as_deref(),
            )
            .unwrap();
            for value in 0..2 {
                assert_eq!(
                    cell_bits(&on_lanes, &fixture.cell, value),
                    cell_bits(&serial, &fixture.cell, value),
                    "lanes={n_lanes}, item_sites={item_sites:?}, c = {value}"
                );
            }
            assert_eq!(
                on_lanes.report().error_bound.to_bits(),
                serial.report().error_bound.to_bits()
            );
            assert_eq!(
                on_lanes.report().dropped_terms,
                serial.report().dropped_terms
            );
        }
    }
}

#[test]
fn per_cell_volume_budget_with_no_sites_is_the_global_reference() {
    let fixture = mixed_scale_fixture(1.0e-4);
    let global = run(&fixture.preimage, &fixture, &volume_options(None)).unwrap();
    let one_cell = run(
        &fixture.preimage,
        &fixture,
        &volume_options(Some(Vec::new())),
    )
    .unwrap();
    for value in 0..2 {
        assert_eq!(
            cell_bits(&one_cell, &fixture.cell, value),
            cell_bits(&global, &fixture.cell, value)
        );
    }
    assert_eq!(
        one_cell.report().error_bound.to_bits(),
        global.report().error_bound.to_bits()
    );
}

#[test]
fn per_cell_volume_budget_drops_an_all_zero_cell_and_keeps_the_others() {
    let fixture = with_zero_weak_cell(mixed_scale_fixture(1.0e-4));
    let per_cell = run(
        &fixture.preimage,
        &fixture,
        &volume_options(Some(vec![fixture.cell.clone()])),
    )
    .unwrap();
    // The zero cell pins reference 0: its budget is zero, its regions are
    // exactly zero and are dropped.
    assert!(cell_dense(&per_cell, &fixture.cell, 1).is_none());
    let alone = run(&cell_preimage(&fixture, 0), &fixture, &volume_options(None)).unwrap();
    assert_eq!(
        cell_bits(&per_cell, &fixture.cell, 0),
        cell_bits(&alone, &fixture.cell, 0)
    );
}

#[test]
fn per_cell_volume_budget_rejects_invalid_options() {
    let fixture = mixed_scale_fixture(1.0e-4);
    let cell_sites = Some(vec![fixture.cell.clone()]);
    let invalid_options = |options: UniformMergeRefineOptions<usize>, what: &str| {
        let error = expect_error(run(&fixture.preimage, &fixture, &options), what);
        assert!(
            matches!(error, PartitionedTreeTNError::InvalidOptions { .. }),
            "{what}: expected InvalidOptions, got {error:?}"
        );
        let Err(error) = options.validate_for_axes(&[3]) else {
            panic!("{what}: validate_for_axes must reject it too");
        };
        assert!(
            matches!(error, PartitionedTreeTNError::InvalidOptions { .. }),
            "{what}: validate_for_axes must reject it too, got {error:?}"
        );
    };
    // Budget sites group volume budgets only.
    invalid_options(
        UniformMergeRefineOptions {
            merge_budget_sites: cell_sites.clone(),
            ..Default::default()
        },
        "MergeBudget::Norm with budget sites",
    );
    // A caller-supplied whole-output reference cannot serve every cell.
    invalid_options(
        UniformMergeRefineOptions {
            merge_budget: MergeBudget::Volume {
                cutoff: CUTOFF,
                reference_norm_squared: Some(1.0),
            },
            merge_budget_sites: cell_sites.clone(),
            ..Default::default()
        },
        "reference_norm_squared with budget sites",
    );
    // The certified application keeps its own allowance split.
    invalid_options(
        UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                application: OperatorApplication::Certified {
                    share: 0.5,
                    memory_limit: 1 << 20,
                },
                ..Default::default()
            },
            tolerance: Some(ReconstructionTolerance {
                rtol: 1e-6,
                atol: 1e-9,
            }),
            merge_budget_sites: cell_sites.clone(),
            ..Default::default()
        },
        "certified application with budget sites",
    );

    // A selected site is not a spectator.
    let error = expect_error(
        run(
            &fixture.preimage,
            &fixture,
            &volume_options(Some(vec![fixture.selection[0].clone()])),
        ),
        "a selected budget site",
    );
    assert!(
        matches!(error, PartitionedTreeTNError::ItemSitesNotSpectators { ref index } if *index == fixture.selection[0]),
        "expected ItemSitesNotSpectators, got {error:?}"
    );
    // A site outside the layout, and a layout site no patch projects (the
    // same input partitioned without `y`).
    let foreign = DynIndex::new_dyn(2);
    let without_y = ReconstructionTarget::from_partition(
        &uniform_partition(
            &fixture.partition.to_treetn().unwrap(),
            &[
                fixture.sites[0].clone(),
                fixture.sites[1].clone(),
                fixture.cell.clone(),
            ],
        ),
        &mut CpuEngine::serial(),
    )
    .unwrap();
    for (preimage, site) in [
        (&fixture.preimage, foreign),
        (&without_y, fixture.untransformed.clone()),
    ] {
        let error = expect_error(
            run(
                preimage,
                &fixture,
                &volume_options(Some(vec![site.clone()])),
            ),
            "an unprojected budget site",
        );
        assert!(
            matches!(error, PartitionedTreeTNError::InvalidItemSites { ref index } if *index == site),
            "expected InvalidItemSites, got {error:?}"
        );
    }
    // A target whose scale is propagated through an operator has no measured
    // patch norms to pin per-cell references from.
    let propagated = ReconstructionTarget::from_subset_operator(
        &fixture.preimage,
        &0,
        &fixture.op,
        &fixture.selection,
        &SubsetOperatorOptions { unitary: true },
    )
    .unwrap();
    let error = expect_error(
        run(&propagated, &fixture, &volume_options(cell_sites)),
        "a propagated-scale preimage",
    );
    assert!(
        matches!(error, PartitionedTreeTNError::InvalidOptions { .. }),
        "expected InvalidOptions for a propagated-scale preimage, got {error:?}"
    );
}

#[test]
fn per_cell_volume_budget_scales_each_reference_by_the_amplification() {
    // `unitary: false` scales every reference by the operator's Frobenius
    // norm (here `2`), so each group's reference and budget must carry it.
    let fixture = mixed_scale_fixture(1.0e-4);
    let run_frobenius = |preimage: &ReconstructionTarget,
                         options: &UniformMergeRefineOptions<usize>| {
        schedule_merge_refine_uniform(
            preimage,
            &0,
            &fixture.op,
            &fixture.selection,
            &SubsetOperatorOptions { unitary: false },
            options,
        )
        .unwrap()
    };
    let per_cell = run_frobenius(
        &fixture.preimage,
        &volume_options(Some(vec![fixture.cell.clone()])),
    );
    for value in 0..2 {
        let alone = run_frobenius(&cell_preimage(&fixture, value), &volume_options(None));
        assert_eq!(
            cell_bits(&per_cell, &fixture.cell, value),
            cell_bits(&alone, &fixture.cell, value),
            "c = {value}: grouped run differs from the cell run alone"
        );
    }
    let one_group = run_frobenius(&fixture.preimage, &volume_options(Some(Vec::new())));
    let global = run_frobenius(&fixture.preimage, &volume_options(None));
    for value in 0..2 {
        assert_eq!(
            cell_bits(&one_group, &fixture.cell, value),
            cell_bits(&global, &fixture.cell, value)
        );
    }
    for (one, whole) in one_group
        .report()
        .levels
        .iter()
        .zip(&global.report().levels)
    {
        assert_eq!(
            one.allocated_error_squared.to_bits(),
            whole.allocated_error_squared.to_bits()
        );
    }
}

#[test]
fn per_cell_volume_budget_reads_the_patch_norms_of_from_partition_on_lanes() {
    let fixture = mixed_scale_fixture(1.0e-4);
    let options = volume_options(Some(vec![fixture.cell.clone()]));
    let serial_target = run(&fixture.preimage, &fixture, &options).unwrap();
    let lanes_preimage =
        ReconstructionTarget::from_partition_on_lanes(&mut make_lanes(2), &fixture.partition)
            .unwrap();
    let lanes_target = run(&lanes_preimage, &fixture, &options).unwrap();
    for value in 0..2 {
        assert!(!cell_bits(&lanes_target, &fixture.cell, value).is_empty());
        assert_eq!(
            cell_bits(&lanes_target, &fixture.cell, value),
            cell_bits(&serial_target, &fixture.cell, value),
            "c = {value}: from_partition_on_lanes preimage differs from from_partition"
        );
    }
}

/// Tensor-product patches `left(a0, a1) ⊗ right(c, y)` on two nodes
/// (node 0 holds `a0` and `c`, node 1 holds `a1` and `y`): the left factor is
/// projected on the selected bit `a0`, the right one on the budget site `c`,
/// and the `c = 1` right factor is scaled by `weak_scale`. The pairs come in
/// reverse canonical order, so a patch norm kept in input order would land
/// on another group's patch.
struct ProductCells {
    pairs: Vec<(SubDomainTreeTN<usize>, SubDomainTreeTN<usize>)>,
    selection: Vec<DynIndex>,
    cell: DynIndex,
    op: LinearOperator<IdxTensor, usize>,
}

fn product_cells(weak_scale: f64) -> ProductCells {
    let (a0, a1, c, y) = (
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
    );
    // Column-major over [a0, a1] and over [c, y]: generic rank-2 profiles.
    let left_values: Vec<f64> = (0..4usize)
        .map(|index| (1.7 * index as f64 + 0.3).sin() + 0.4 * (0.9 * (index * index) as f64).cos())
        .collect();
    let right_values: Vec<f64> = (0..4usize)
        .map(|index| {
            let profile =
                (2.3 * index as f64 + 0.8).cos() + 0.6 * (1.1 * (index * index) as f64).sin();
            if index & 1 == 1 {
                weak_scale * profile
            } else {
                profile
            }
        })
        .collect();
    let left =
        SubDomainTreeTN::from_treetn(chain_from_dense(&[a0.clone(), a1.clone()], &left_values))
            .unwrap();
    let right =
        SubDomainTreeTN::from_treetn(chain_from_dense(&[c.clone(), y.clone()], &right_values))
            .unwrap();
    let mut pairs = Vec::new();
    for a_value in [1usize, 0] {
        for c_value in [1usize, 0] {
            let left_patch = left
                .project(&Projector::from_pairs([(a0.clone(), a_value)]).unwrap())
                .unwrap()
                .unwrap();
            let right_patch = right
                .project(&Projector::from_pairs([(c.clone(), c_value)]).unwrap())
                .unwrap()
                .unwrap();
            pairs.push((left_patch, right_patch));
        }
    }
    ProductCells {
        pairs,
        selection: vec![a0, a1],
        cell: c,
        op: build_diagonal_mpo(2),
    }
}

#[test]
fn per_cell_volume_budget_reads_the_patch_norms_of_from_tensor_products() {
    let cells = product_cells(1.0e-4);
    let run_products = |pairs: Vec<(SubDomainTreeTN<usize>, SubDomainTreeTN<usize>)>,
                        budget_sites: Option<Vec<DynIndex>>| {
        schedule_merge_refine_uniform(
            &ReconstructionTarget::from_tensor_products(pairs).unwrap(),
            &0,
            &cells.op,
            &cells.selection,
            &SubsetOperatorOptions { unitary: true },
            &volume_options(budget_sites),
        )
        .unwrap()
    };
    let exact = schedule_merge_refine_uniform(
        &ReconstructionTarget::from_tensor_products(cells.pairs.clone()).unwrap(),
        &0,
        &cells.op,
        &cells.selection,
        &SubsetOperatorOptions { unitary: true },
        &UniformMergeRefineOptions::default(),
    )
    .unwrap();
    let per_cell = run_products(cells.pairs.clone(), Some(vec![cells.cell.clone()]));
    for value in 0..2 {
        let cell_pairs: Vec<_> = cells
            .pairs
            .iter()
            .filter(|(_, right)| right.projector().get(&cells.cell) == Some(value))
            .cloned()
            .collect();
        let alone = run_products(cell_pairs, None);
        let alone_dense =
            cell_dense(&alone, &cells.cell, value).expect("the cell alone stores regions");
        let grouped_dense =
            cell_dense(&per_cell, &cells.cell, value).expect("the grouped cell stores regions");
        let exact_norm = cell_dense(&exact, &cells.cell, value)
            .unwrap()
            .norm()
            .unwrap();
        let difference = grouped_dense.sub(&alone_dense).unwrap().norm().unwrap();
        assert!(
            difference <= 1.0e-12 * exact_norm,
            "c = {value}: grouped cell differs from the cell alone by {difference:e} (norm {exact_norm:e})"
        );
    }
}
