//! `UniformMergeRefineOptions::max_parallel_merges` bounds how many butterfly
//! jobs run at once on lanes; it must never change a result.

use std::num::NonZeroUsize;

use tenferro_cpu::CpuEngine;
use tensor4all_core::DynIndex;
use tensor4all_partitionedtreetn::reconstruction::{
    schedule_merge_refine_uniform, schedule_merge_refine_uniform_on_lanes, MergeBudget,
    MergeRefineResult, ReconstructionTarget, SubsetOperatorOptions, UniformMergeRefineOptions,
};

use crate::uniform_merge_refine::{
    build_diagonal_mpo, chain_from_dense, make_lanes, relative_tail_policy, uniform_partition,
};

const LANES: usize = 4;

/// The bits of every tensor of every stored region, in canonical order.
fn region_bits(result: &MergeRefineResult<usize>) -> Vec<(String, Vec<Vec<u64>>)> {
    result
        .regions()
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
            (format!("{projector:?}"), bits)
        })
        .collect()
}

/// Every cap — none, one, two, the lane count and more than the lane count —
/// gives the serial schedule's tensors bit for bit and the same report, with
/// exact merges and with truncated merges under the volume budget, whose drop
/// judge runs its own lane fan-outs.
#[test]
fn every_max_parallel_merges_gives_bit_identical_results() {
    // Sites in chain order: `a0 a1 a2` (one selected axis of three bits) and
    // two spectator bits `c y`. The input is partitioned on `a0 a1 c y`, so
    // two butterfly levels each run one merge job or more per spectator cell,
    // more jobs than the smaller caps.
    let sites: Vec<DynIndex> = (0..5).map(|_| DynIndex::new_dyn(2)).collect();
    let values: Vec<f64> = (0..32usize)
        .map(|index| (1.3 * index as f64 + 0.4).sin() + 0.5 * (2.1 * (index * index) as f64).cos())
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
    let selection = sites[0..3].to_vec();
    let op = build_diagonal_mpo(3);
    let volume = |budget_sites| UniformMergeRefineOptions {
        merge_budget: MergeBudget::Volume {
            cutoff: 1.0e-4,
            reference_norm_squared: None,
        },
        merge_budget_sites: budget_sites,
        truncation: relative_tail_policy(1.0e-4),
        ..Default::default()
    };
    let variants = [
        ("exact", UniformMergeRefineOptions::default()),
        ("volume", volume(None)),
        ("volume per cell", volume(Some(vec![sites[3].clone()]))),
    ];

    for (name, base) in variants {
        let serial = schedule_merge_refine_uniform(
            &preimage,
            &0,
            &op,
            &selection,
            &SubsetOperatorOptions { unitary: true },
            &base,
        )
        .unwrap();
        assert!(serial.report().region_count > 1, "{name}");
        let mut reference_report = None;
        for cap in [None, Some(1), Some(2), Some(LANES), Some(LANES + 3)] {
            let options = UniformMergeRefineOptions {
                max_parallel_merges: cap.and_then(NonZeroUsize::new),
                ..base.clone()
            };
            let on_lanes = schedule_merge_refine_uniform_on_lanes(
                &mut make_lanes(LANES),
                &preimage,
                &0,
                &op,
                &selection,
                &SubsetOperatorOptions { unitary: true },
                &options,
                None,
            )
            .unwrap();
            assert_eq!(
                region_bits(&on_lanes),
                region_bits(&serial),
                "{name}: max_parallel_merges = {cap:?}"
            );
            let report = format!("{:?}", on_lanes.report());
            match &reference_report {
                None => reference_report = Some(report),
                Some(reference) => {
                    assert_eq!(&report, reference, "{name}: max_parallel_merges = {cap:?}")
                }
            }
        }
    }
}
