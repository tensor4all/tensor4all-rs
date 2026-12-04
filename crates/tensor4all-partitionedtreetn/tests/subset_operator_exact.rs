//! The exact subset-operator application (#1279) against a dense reference.
//!
//! `ReconstructionTarget::from_subset_operator` applies the operator to every
//! patch with an exact zip-up centred at the balanced node. These tests check its
//! images against the dense product of the dense operator and the dense state,
//! on a chain whose balanced centre is a spectator node and on a branched tree
//! with a spectator branch and a node carrying two selected sites, for real and
//! complex data.
//!
//! The exact application factorizes every zip-up block by QR (#1285). The same
//! shapes also run through `schedule_merge_refine` with an untruncated SVD
//! zip-up as its measured application: the schedule then measures, per image, the
//! distance between the QR image and the SVD image, so a tight tolerance checks
//! that the two factorizations give the same images to roundoff.

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::{mpsc, Arc};
use std::time::Duration;

use hataori_tenferro::TenferroLanes;
use num_complex::Complex64;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use tensor4all_core::{
    contract, AnyScalar, DynIndex, IdxTensor, IndexLike, SvdTruncationPolicy, TensorElement,
};
use tensor4all_partitionedtreetn::{
    reconstruction::*, PartitionedTreeTN, PartitionedTreeTNError, Projector, SubDomainTreeTN,
    TreeTN,
};
use tensor4all_tensorbackend::{with_default_backend, CpuEngine};
use tensor4all_treetn::{ApplyOptions, IndexMapping, LinearOperator};

#[derive(Debug)]
struct NeverAllocates {
    id: tenferro_tensor::AllocationDomainId,
}

impl tenferro_tensor::SharedTensorAllocationDomain for NeverAllocates {
    fn id(&self) -> tenferro_tensor::AllocationDomainId {
        self.id
    }

    fn allocate(
        &self,
        _dtype: tenferro_tensor::DType,
        _shape: &[usize],
    ) -> tenferro_tensor::Result<tenferro_tensor::Tensor> {
        Err(tenferro_tensor::Error::unsupported(
            "NeverAllocates::allocate",
            "the test engine is rejected before allocation",
        ))
    }
}

/// A tree tensor network with the given sites per node and edges, filled with
/// seeded random entries; bond dimensions are 3.
pub(crate) fn random_tree<T: TensorElement>(
    sites: &[Vec<DynIndex>],
    edges: &[(usize, usize)],
    entry: fn(&mut ChaCha8Rng) -> T,
    random: &mut ChaCha8Rng,
) -> TreeTN<IdxTensor, usize> {
    let mut legs: Vec<Vec<DynIndex>> = sites.to_vec();
    for &(left, right) in edges {
        let bond = DynIndex::new_dyn(3);
        legs[left].push(bond.clone());
        legs[right].push(bond);
    }
    let tensors = legs
        .into_iter()
        .map(|indices| {
            let size = indices.iter().map(IndexLike::dim).product();
            let data = (0..size).map(|_| entry(random)).collect();
            IdxTensor::from_dense(indices, data).unwrap()
        })
        .collect();
    TreeTN::from_tensors(tensors, (0..sites.len()).collect()).unwrap()
}

/// A chain MPO with one random two-by-two node per selected site, bond 2.
///
/// Node `k` acts on `selection[k]`, so the caller orders `selection` along a
/// path of the state.
pub(crate) fn random_operator<T: TensorElement>(
    selection: &[DynIndex],
    entry: fn(&mut ChaCha8Rng) -> T,
    random: &mut ChaCha8Rng,
) -> LinearOperator<IdxTensor, usize> {
    let internal: Vec<(DynIndex, DynIndex)> = selection
        .iter()
        .map(|site| (DynIndex::new_dyn(site.dim()), DynIndex::new_dyn(site.dim())))
        .collect();
    let bonds: Vec<DynIndex> = (1..selection.len()).map(|_| DynIndex::new_dyn(2)).collect();
    let tensors = internal
        .iter()
        .enumerate()
        .map(|(node, (input, output))| {
            let mut indices = vec![input.clone(), output.clone()];
            indices.extend(node.checked_sub(1).map(|left| bonds[left].clone()));
            indices.extend(bonds.get(node).cloned());
            let size = indices.iter().map(IndexLike::dim).product();
            let data = (0..size).map(|_| entry(random)).collect();
            IdxTensor::from_dense(indices, data).unwrap()
        })
        .collect();
    let mpo = TreeTN::from_tensors(tensors, (0..selection.len()).collect()).unwrap();
    let mut inputs = HashMap::new();
    let mut outputs = HashMap::new();
    for (node, (input, output)) in internal.into_iter().enumerate() {
        inputs.insert(
            node,
            IndexMapping {
                true_index: DynIndex::new_dyn(input.dim()),
                internal_index: input,
            },
        );
        outputs.insert(
            node,
            IndexMapping {
                true_index: DynIndex::new_dyn(output.dim()),
                internal_index: output,
            },
        );
    }
    LinearOperator::new(mpo, inputs, outputs)
}

/// The dense `A x`: the dense operator contracted with the dense state over the
/// selected sites, the output written back onto the same site indices.
pub(crate) fn dense_reference(
    operator: &LinearOperator<IdxTensor, usize>,
    state: &TreeTN<IdxTensor, usize>,
    selection: &[DynIndex],
) -> IdxTensor {
    let mut dense_operator = operator.mpo().to_dense().unwrap();
    let mut outputs = Vec::with_capacity(selection.len());
    for (node, site) in selection.iter().enumerate() {
        let input = &operator.get_input_mapping(&node).unwrap().internal_index;
        let output = &operator.get_output_mapping(&node).unwrap().internal_index;
        let fresh = DynIndex::new_dyn(site.dim());
        dense_operator = dense_operator
            .replaceind(input, site)
            .unwrap()
            .replaceind(output, &fresh)
            .unwrap();
        outputs.push(fresh);
    }
    let dense_state = state.to_dense().unwrap();
    let mut product = contract(&[&dense_state, &dense_operator]).unwrap();
    for (fresh, site) in outputs.iter().zip(selection) {
        product = product.replaceind(fresh, site).unwrap();
    }
    product
}

/// The sum of the target's images, recovered exactly (zero tolerance).
fn dense_images(target: &ReconstructionTarget, template: &TreeTN<IdxTensor, usize>) -> IdxTensor {
    let output = reconstruct(
        target,
        &0,
        ReconstructionTolerance {
            rtol: 0.0,
            atol: 0.0,
        },
        &ReconstructionOptions {
            target_bond_dim: Some(1),
            max_regions: 256,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(output.report().error_bound, 0.0);
    let mut sum = template.scale(AnyScalar::new_real(0.0)).unwrap();
    for (_, terms) in output.regions() {
        for term in terms {
            sum = sum.add(term.data()).unwrap();
        }
    }
    sum.to_dense().unwrap()
}

fn dense_result(
    result: &MergeRefineResult<usize>,
    template: &TreeTN<IdxTensor, usize>,
) -> IdxTensor {
    let mut sum = template.scale(AnyScalar::new_real(0.0)).unwrap();
    for (_, terms) in result.regions() {
        for term in terms {
            sum = sum.add(term.data()).unwrap();
        }
    }
    sum.to_dense().unwrap()
}

/// Apply a random operator to `selection` of a random state split into two
/// patches on `split`, and compare the images with the dense reference.
fn check<T: TensorElement>(
    sites: &[Vec<DynIndex>],
    edges: &[(usize, usize)],
    selection: &[DynIndex],
    split: &DynIndex,
    entry: fn(&mut ChaCha8Rng) -> T,
) {
    let mut random = ChaCha8Rng::seed_from_u64(0x1279);
    let state = random_tree(sites, edges, entry, &mut random);
    let operator = random_operator(selection, entry, &mut random);
    let patch = |value| {
        SubDomainTreeTN::new(
            state.clone(),
            Projector::from_pairs([(split.clone(), value)]).unwrap(),
        )
        .unwrap()
    };
    let preimage = ReconstructionTarget::from_partition(
        &PartitionedTreeTN::from_subdomains(vec![patch(0), patch(1)]).unwrap(),
    )
    .unwrap();
    let target = ReconstructionTarget::from_subset_operator(
        &preimage,
        &0,
        &operator,
        selection,
        &SubsetOperatorOptions::default(),
    )
    .unwrap();

    let expected = dense_reference(&operator, &state, selection);
    let actual = dense_images(&target, &state);
    let scale = expected.maxabs().unwrap();
    let error = actual.sub(&expected).unwrap().maxabs().unwrap();
    assert!(scale > 0.0);
    assert!(
        error <= 1e-12 * scale,
        "max error {error:e} against max entry {scale:e}"
    );

    // QR images against untruncated SVD images (#1285). The smallest positive
    // threshold keeps every nonzero singular value. The schedule charges the
    // measured distance of every image pair to its bound and rejects a pair
    // above the allowance, so success under `rtol = 1e-12` with no rank goal
    // means each QR image equals its SVD image to roundoff. The schedule needs
    // every patch to fix a prefix of the selected bits, so this preimage splits
    // the same state on the first selected index.
    let prefix_patch = |value| {
        SubDomainTreeTN::new(
            state.clone(),
            Projector::from_pairs([(selection[0].clone(), value)]).unwrap(),
        )
        .unwrap()
    };
    let preimage = ReconstructionTarget::from_partition(
        &PartitionedTreeTN::from_subdomains(vec![prefix_patch(0), prefix_patch(1)]).unwrap(),
    )
    .unwrap();
    let tolerance = ReconstructionTolerance {
        rtol: 1e-12,
        atol: 0.0,
    };
    let compared = schedule_merge_refine(
        &preimage,
        &0,
        &operator,
        selection,
        &SubsetOperatorOptions::default(),
        tolerance,
        &MergeRefineOptions {
            application: OperatorApplication::Measured(ApplyOptions {
                svd_policy: Some(SvdTruncationPolicy::new(f64::MIN_POSITIVE)),
                max_bond_dim: None,
                ..ApplyOptions::zipup()
            }),
            ..Default::default()
        },
    )
    .unwrap();
    let report = compared.report();
    assert_eq!(report.applied_operator_count, 2);
    assert_eq!(report.compression_attempts, 0);
    assert!(
        report.error_bound <= report.absolute_tolerance,
        "QR and SVD images differ by {:e} against an allowance of {:e}",
        report.error_bound,
        report.absolute_tolerance
    );
}

pub(crate) fn real(random: &mut ChaCha8Rng) -> f64 {
    random.random_range(-1.0..1.0)
}

pub(crate) fn complex(random: &mut ChaCha8Rng) -> Complex64 {
    Complex64::new(
        random.random_range(-1.0..1.0),
        random.random_range(-1.0..1.0),
    )
}

/// Chain 0 - 1 - 2 - 3 - 4, one binary site per node, the operator on nodes 0
/// and 1: the balanced centre is node 2, a spectator, so the zip-up carries the
/// operator's remainder through spectator nodes. The split is on a spectator.
fn chain_case<T: TensorElement>(entry: fn(&mut ChaCha8Rng) -> T) {
    let sites: Vec<Vec<DynIndex>> = (0..5).map(|_| vec![DynIndex::new_dyn(2)]).collect();
    let edges = [(0, 1), (1, 2), (2, 3), (3, 4)];
    let selection = [sites[0][0].clone(), sites[1][0].clone()];
    check(&sites, &edges, &selection, &sites[3][0], entry);
}

/// Hub 0 with branches {1}, {2} and {3 - 4}. Node 1 carries two selected sites,
/// node 0 and node 3 one each; node 2 and node 4 are spectator leaves, so the
/// zip-up emits them unchanged. The operator chain runs 1a - 1b - 0 - 3 along
/// the tree, and the split is on a selected site.
fn branched_case<T: TensorElement>(entry: fn(&mut ChaCha8Rng) -> T) {
    let sites: Vec<Vec<DynIndex>> = [1, 2, 1, 1, 1]
        .iter()
        .map(|&count| (0..count).map(|_| DynIndex::new_dyn(2)).collect())
        .collect();
    let edges = [(0, 1), (0, 2), (0, 3), (3, 4)];
    let selection = [
        sites[1][0].clone(),
        sites[1][1].clone(),
        sites[0][0].clone(),
        sites[3][0].clone(),
    ];
    check(&sites, &edges, &selection, &sites[0][0], entry);
}

#[test]
fn chain_with_a_spectator_centre_matches_the_dense_reference_real() {
    chain_case(real);
}

#[test]
fn chain_with_a_spectator_centre_matches_the_dense_reference_complex() {
    chain_case(complex);
}

#[test]
fn branched_tree_with_a_multi_site_node_matches_the_dense_reference_real() {
    branched_case(real);
}

#[test]
fn branched_tree_with_a_multi_site_node_matches_the_dense_reference_complex() {
    branched_case(complex);
}

#[test]
fn explicit_target_rejects_norm_of_an_implicit_identity_patch() {
    let site = DynIndex::new_dyn(2);
    let bond = DynIndex::new_dyn(1);
    let tree = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![site, bond.clone()], vec![3.0_f64, 4.0]).unwrap(),
            IdxTensor::from_dense(vec![bond], vec![1.0_f64]).unwrap(),
        ],
        vec![0usize, 1usize],
    )
    .unwrap();
    let patch =
        SubDomainTreeTN::with_implicit_identity_nodes(tree, Projector::new(), [1usize]).unwrap();
    let partition = PartitionedTreeTN::from_subdomain(patch).unwrap();

    assert!(matches!(
        ReconstructionTarget::from_partition(&partition),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
            operation: "norm",
            ..
        })
    ));

    let mut engine = CpuEngine::serial();
    assert!(matches!(
        ReconstructionTarget::from_partition_with_engine(&partition, &mut engine),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
            operation: "norm",
            ..
        })
    ));

    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial()]).unwrap();
    assert!(matches!(
        ReconstructionTarget::from_partition_on_lanes(&mut lanes, &partition),
        Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
            operation: "norm",
            ..
        })
    ));
}

#[test]
fn explicit_subset_application_materializes_products_on_the_engine() {
    let sites = [DynIndex::new_dyn(2), DynIndex::new_dyn(2)];
    let factor = |site, values| {
        let tensor = IdxTensor::from_dense(vec![site], values).unwrap();
        let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).unwrap();
        SubDomainTreeTN::from_treetn(tree).unwrap()
    };
    let left = factor(sites[0].clone(), vec![1.0, 3.0]);
    let right = factor(sites[1].clone(), vec![2.0, 5.0]);
    let target = ReconstructionTarget::from_tensor_products(vec![(left, right)]).unwrap();
    let operator = random_operator(&sites, real, &mut ChaCha8Rng::seed_from_u64(0x1607));
    let dense = IdxTensor::from_dense(sites.to_vec(), vec![2.0, 6.0, 5.0, 15.0]).unwrap();
    let tree = TreeTN::from_tensors(vec![dense], vec![0usize]).unwrap();
    let expected = dense_reference(&operator, &tree, &sites);

    let (ready, held) = mpsc::channel();
    let (release, done) = mpsc::channel();
    let holder = std::thread::spawn(move || {
        with_default_backend(|_| {
            ready.send(()).unwrap();
            done.recv_timeout(Duration::from_secs(30)).is_ok()
        })
    });
    held.recv().unwrap();
    let result = schedule_merge_refine_with_engine(
        &target,
        &0,
        &operator,
        &sites,
        &SubsetOperatorOptions::default(),
        ReconstructionTolerance::default(),
        &MergeRefineOptions::default(),
        &mut CpuEngine::serial(),
    );
    let _ = release.send(());
    assert!(
        holder.join().unwrap(),
        "the application waited for the global backend"
    );

    let result = result.unwrap();
    assert_eq!(result.report().applied_operator_count, 1);
    let actual = result.into_partition().unwrap().to_dense::<f64>().unwrap();
    assert!(actual.sub(&expected).unwrap().maxabs().unwrap() < 1e-12);
}

#[test]
fn measured_partial_application_on_session_handles_spectator_identities() {
    let mut random = ChaCha8Rng::seed_from_u64(0x1608);
    let sites: Vec<Vec<DynIndex>> = (0..4).map(|_| vec![DynIndex::new_dyn(2)]).collect();
    let edges = [(0, 1), (1, 2), (2, 3)];
    let state = random_tree(&sites, &edges, real, &mut random);
    let selection: Vec<_> = sites[..3].iter().map(|site| site[0].clone()).collect();
    let operator = random_operator(&selection, real, &mut random);
    let patch = |pairs: Vec<(DynIndex, usize)>| {
        SubDomainTreeTN::new(state.clone(), Projector::from_pairs(pairs).unwrap()).unwrap()
    };
    let preimage = ReconstructionTarget::from_partition(
        &PartitionedTreeTN::from_subdomains(vec![
            patch(vec![(selection[0].clone(), 0)]),
            patch(vec![(selection[0].clone(), 1), (sites[3][0].clone(), 0)]),
            patch(vec![(selection[0].clone(), 1), (sites[3][0].clone(), 1)]),
        ])
        .unwrap(),
    )
    .unwrap();
    let expected = dense_reference(&operator, &state, &selection);
    let scale = expected.norm().unwrap();
    let tolerance = ReconstructionTolerance {
        rtol: 0.0,
        atol: 10.0,
    };

    for (name, apply_options) in [
        ("naive", ApplyOptions::naive()),
        ("zip-up", ApplyOptions::zipup().with_max_bond_dim(3)),
        ("fit", ApplyOptions::fit().with_max_bond_dim(3)),
    ] {
        let options = MergeRefineOptions {
            application: OperatorApplication::Measured(apply_options),
            ..Default::default()
        };
        let serial = schedule_merge_refine(
            &preimage,
            &0,
            &operator,
            &selection,
            &SubsetOperatorOptions::default(),
            tolerance,
            &options,
        )
        .unwrap_or_else(|error| panic!("serial {name} application failed: {error}"));
        let explicit = schedule_merge_refine_with_engine(
            &preimage,
            &0,
            &operator,
            &selection,
            &SubsetOperatorOptions::default(),
            tolerance,
            &options,
            &mut CpuEngine::serial(),
        )
        .unwrap_or_else(|error| panic!("session {name} application failed: {error}"));

        assert_eq!(
            explicit.report().applied_operator_count,
            serial.report().applied_operator_count,
            "{name} applied operator count differs by route",
        );
        assert_eq!(
            explicit.report().max_bond_dim,
            serial.report().max_bond_dim,
            "{name} maximum bond differs by route",
        );
        assert!(
            (explicit.report().application_error_bound - serial.report().application_error_bound)
                .abs()
                <= 1e-12 * scale,
            "{name} application bound differs by route",
        );
        assert!(
            (explicit.report().error_bound - serial.report().error_bound).abs() <= 1e-12 * scale,
            "{name} total bound differs by route",
        );

        for result in [&serial, &explicit] {
            let actual = dense_result(result, &state);
            let residual = actual.sub(&expected).unwrap().norm().unwrap();
            assert!(
                residual <= result.report().error_bound + 1e-11 * scale,
                "{name} residual {residual:e} exceeds measured bound {:e}",
                result.report().error_bound,
            );
        }
        let serial_dense = dense_result(&serial, &state);
        let explicit_dense = dense_result(&explicit, &state);
        let route_difference = serial_dense.sub(&explicit_dense).unwrap().norm().unwrap();
        assert!(
            route_difference <= 1e-11 * scale,
            "{name} serial/session difference {route_difference:e} exceeds scale {scale:e}",
        );
    }
}

#[test]
fn explicit_subset_application_rejects_a_tracked_preimage_or_operator() {
    let site = DynIndex::new_dyn(2);
    let state_tensor = IdxTensor::from_dense(vec![site.clone()], vec![3.0, 4.0]).unwrap();
    let preimage = |tensor| {
        let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).unwrap();
        let patch = SubDomainTreeTN::from_treetn(tree).unwrap();
        ReconstructionTarget::from_partition(&PartitionedTreeTN::from_subdomain(patch).unwrap())
            .unwrap()
    };
    let input = DynIndex::new_dyn(2);
    let output = DynIndex::new_dyn(2);
    let identity = IdxTensor::from_dense(
        vec![input.clone(), output.clone()],
        vec![1.0, 0.0, 0.0, 1.0],
    )
    .unwrap();
    let operator = |tensor| {
        LinearOperator::new(
            TreeTN::from_tensors(vec![tensor], vec![0usize]).unwrap(),
            [(
                0,
                IndexMapping {
                    true_index: site.clone(),
                    internal_index: input.clone(),
                },
            )]
            .into(),
            [(
                0,
                IndexMapping {
                    true_index: site.clone(),
                    internal_index: output.clone(),
                },
            )]
            .into(),
        )
    };
    let mut engine = CpuEngine::serial();
    for (preimage, operator) in [
        (
            preimage(state_tensor.clone().enable_grad().unwrap()),
            operator(identity.clone()),
        ),
        (
            preimage(state_tensor),
            operator(identity.enable_grad().unwrap()),
        ),
    ] {
        let result = schedule_merge_refine_with_engine(
            &preimage,
            &0,
            &operator,
            std::slice::from_ref(&site),
            &SubsetOperatorOptions { unitary: true },
            ReconstructionTolerance::default(),
            &MergeRefineOptions::default(),
            &mut engine,
        );
        assert!(matches!(
            result,
            Err(PartitionedTreeTNError::InvalidOptions { reason, .. })
                if reason.contains("untracked tensors")
        ));
    }
}

#[test]
fn explicit_subset_application_rejects_a_non_host_engine() {
    let site = DynIndex::new_dyn(2);
    let state = IdxTensor::from_dense(vec![site.clone()], vec![3.0, 4.0]).unwrap();
    let tree = TreeTN::from_tensors(vec![state], vec![0usize]).unwrap();
    let patch = SubDomainTreeTN::from_treetn(tree).unwrap();
    let partition = PartitionedTreeTN::from_subdomain(patch).unwrap();
    let preimage = ReconstructionTarget::from_partition(&partition).unwrap();

    let input = DynIndex::new_dyn(2);
    let output = DynIndex::new_dyn(2);
    let identity = IdxTensor::from_dense(
        vec![input.clone(), output.clone()],
        vec![1.0, 0.0, 0.0, 1.0],
    )
    .unwrap();
    let operator = LinearOperator::new(
        TreeTN::from_tensors(vec![identity], vec![0usize]).unwrap(),
        [(
            0,
            IndexMapping {
                true_index: site.clone(),
                internal_index: input,
            },
        )]
        .into(),
        [(
            0,
            IndexMapping {
                true_index: site.clone(),
                internal_index: output,
            },
        )]
        .into(),
    );

    let domain: Arc<dyn tenferro_tensor::SharedTensorAllocationDomain> = Arc::new(NeverAllocates {
        id: tenferro_tensor::AllocationDomainId::fresh(),
    });
    let mut engine = CpuEngine::serial().with_allocation_domain(domain);
    let result = schedule_merge_refine_with_engine(
        &preimage,
        &0,
        &operator,
        &[site],
        &SubsetOperatorOptions { unitary: true },
        ReconstructionTolerance::default(),
        &MergeRefineOptions::default(),
        &mut engine,
    );

    assert!(matches!(
        result,
        Err(PartitionedTreeTNError::InvalidOptions { reason, .. })
            if reason.contains("host execution engine")
    ));

    assert!(matches!(
        ReconstructionTarget::from_partition_with_engine(&partition, &mut engine),
        Err(PartitionedTreeTNError::InvalidOptions { reason, .. })
            if reason.contains("host execution engine")
    ));
}

#[test]
fn explicit_rank_goal_handles_a_branched_multi_site_tree() {
    let sites: Vec<Vec<DynIndex>> = [1, 2, 1, 1, 1]
        .iter()
        .map(|&count| (0..count).map(|_| DynIndex::new_dyn(2)).collect())
        .collect();
    let edges = [(0, 1), (0, 2), (0, 3), (3, 4)];
    let selection = [
        sites[1][0].clone(),
        sites[1][1].clone(),
        sites[0][0].clone(),
        sites[3][0].clone(),
    ];
    let mut random = ChaCha8Rng::seed_from_u64(0x1607_1607);
    let state = random_tree(&sites, &edges, real, &mut random);
    let operator = random_operator(&selection, real, &mut random);
    let partition =
        PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(state.clone()).unwrap())
            .unwrap();
    let serial_target = ReconstructionTarget::from_partition(&partition).unwrap();
    let options = MergeRefineOptions {
        merge_policy: MergePolicy::RankGoal(NonZeroUsize::new(4).unwrap()),
        ..Default::default()
    };
    let tolerance = ReconstructionTolerance::default();
    let serial = schedule_merge_refine(
        &serial_target,
        &0,
        &operator,
        &selection,
        &SubsetOperatorOptions::default(),
        tolerance,
        &options,
    )
    .unwrap();
    let serial_dense = dense_result(&serial, &state);
    let expected = dense_reference(&operator, &state, &selection);

    let (ready, held) = mpsc::channel();
    let (release, done) = mpsc::channel();
    let holder = std::thread::spawn(move || {
        with_default_backend(|_| {
            ready.send(()).unwrap();
            done.recv_timeout(Duration::from_secs(30)).is_ok()
        })
    });
    held.recv().unwrap();
    let mut engine = CpuEngine::serial();
    let target = ReconstructionTarget::from_partition_with_engine(&partition, &mut engine).unwrap();
    let explicit = schedule_merge_refine_with_engine(
        &target,
        &0,
        &operator,
        &selection,
        &SubsetOperatorOptions::default(),
        tolerance,
        &options,
        &mut engine,
    );
    let _ = release.send(());
    assert!(
        holder.join().unwrap(),
        "the rank-goal schedule waited for the global backend"
    );

    let explicit = explicit.unwrap();
    let actual = dense_result(&explicit, &state);
    let scale = expected.maxabs().unwrap();
    assert!(
        actual.sub(&serial_dense).unwrap().maxabs().unwrap() <= 1e-11 * scale,
        "explicit and serial rank-goal results differ"
    );
    assert!(
        actual.sub(&expected).unwrap().maxabs().unwrap() <= 1e-10 * scale,
        "explicit result differs from the dense operator application"
    );
    assert_eq!(explicit.report().max_bond_dim, serial.report().max_bond_dim);
}
