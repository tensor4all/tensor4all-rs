mod exact_local;
mod src_session;
mod structured_delta;

use super::*;
use num_complex::Complex64;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use tensor4all_core::{
    DynIndex, IdxTensor, IndexLike, SvdTruncationPolicy, TensorContractionLike, TensorIndex,
};

/// Helper to create a simple 2-node TreeTN: A -- bond -- B
fn make_two_node_treetn() -> (TreeTN<IdxTensor, String>, DynIndex, DynIndex, DynIndex) {
    let s0 = DynIndex::new_dyn(2);
    let bond = DynIndex::new_dyn(3);
    let s1 = DynIndex::new_dyn(2);

    let t0 = IdxTensor::from_dense(
        vec![s0.clone(), bond.clone()],
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    )
    .unwrap();
    let t1 = IdxTensor::from_dense(
        vec![bond.clone(), s1.clone()],
        vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    )
    .unwrap();

    let tn = TreeTN::<IdxTensor, String>::from_tensors(
        vec![t0, t1],
        vec!["A".to_string(), "B".to_string()],
    )
    .unwrap();

    (tn, s0, bond, s1)
}

#[test]
fn test_contraction_method_default() {
    let method = ContractionMethod::default();
    assert_eq!(method, ContractionMethod::Zipup);
}

#[test]
fn test_contraction_options_default() {
    let opts = ContractionOptions::default();
    assert_eq!(opts.method, ContractionMethod::Zipup);
    assert!(opts.max_bond_dim.is_none());
    assert!(opts.svd_policy.is_none());
    assert!(opts.qr_rtol.is_none());
    assert_eq!(opts.nfullsweeps, 1);
    assert!(opts.convergence_tol.is_none());
    assert!(opts.dense_reference_limit.is_none());
    assert!(opts.mismatched_topology_dense_limit.is_none());
    assert!(opts.initial_max_bond_dim.is_none());
}

#[test]
fn test_contraction_options_new() {
    let opts = ContractionOptions::new(ContractionMethod::Fit);
    assert_eq!(opts.method, ContractionMethod::Fit);
}

#[test]
fn test_contraction_options_zipup() {
    let opts = ContractionOptions::zipup();
    assert_eq!(opts.method, ContractionMethod::Zipup);
}

#[test]
fn test_contraction_options_fit() {
    let opts = ContractionOptions::fit();
    assert_eq!(opts.method, ContractionMethod::Fit);
}

#[test]
fn test_src_options_cover_fixed_and_adaptive_modes() {
    let fixed = SrcOptions::fixed().with_seed(17).with_final_svd(false);
    assert!(fixed.rtol.is_none());
    assert_eq!(fixed.seed, 17);
    assert!(!fixed.final_svd);
    assert!(fixed.validate(Some(4)).is_ok());

    let adaptive = SrcOptions::adaptive(1.0e-8, 12)
        .with_atol(1.0e-10)
        .with_min_rank(2)
        .with_rank_increment(3);
    assert_eq!(adaptive.rtol, Some(1.0e-8));
    assert_eq!(adaptive.max_rank, Some(12));
    assert!(adaptive.validate(Some(12)).is_ok());

    let options = ContractionOptions::src()
        .with_max_bond_dim(4)
        .with_src_options(adaptive.clone());
    assert_eq!(options.method, ContractionMethod::Src);
    assert_eq!(options.src_options, adaptive);
}

#[test]
fn test_src_options_reject_invalid_adaptive_parameters() {
    assert!(SrcOptions::adaptive(f64::NAN, 4).validate(Some(4)).is_err());
    assert!(SrcOptions::adaptive(-1.0, 4).validate(Some(4)).is_err());
    assert!(SrcOptions::adaptive(1.0e-8, 0).validate(Some(4)).is_err());
    assert!(SrcOptions::adaptive(1.0e-8, 4)
        .with_min_rank(5)
        .validate(Some(4))
        .is_err());
    assert!(SrcOptions::adaptive(1.0e-8, 4)
        .with_rank_increment(0)
        .validate(Some(4))
        .is_err());
    assert!(SrcOptions::adaptive(1.0e-8, 5)
        .with_final_svd(false)
        .validate(Some(4))
        .is_err());
    assert!(SrcOptions::fixed().validate(None).is_err());
    assert!(SrcOptions::fixed()
        .with_atol(1.0e-8)
        .validate(Some(4))
        .is_err());
}

#[test]
fn test_contraction_options_builders() {
    let policy = SvdTruncationPolicy::new(1e-8)
        .with_squared_values()
        .with_discarded_tail_sum();
    let opts = ContractionOptions::zipup()
        .with_max_bond_dim(10)
        .with_svd_policy(policy)
        .with_nfullsweeps(3)
        .with_convergence_tol(1e-6)
        .with_factorize_alg(FactorizeAlg::LU)
        .with_dense_reference_limit(128)
        .with_mismatched_topology_dense_limit(64);

    assert_eq!(opts.max_bond_dim, Some(10));
    assert_eq!(opts.svd_policy, Some(policy));
    assert_eq!(opts.qr_rtol, None);
    assert_eq!(opts.nfullsweeps, 3);
    assert_eq!(opts.convergence_tol, Some(1e-6));
    assert_eq!(opts.factorize_alg, FactorizeAlg::LU);
    assert_eq!(opts.dense_reference_limit, Some(128));
    assert_eq!(opts.mismatched_topology_dense_limit, Some(64));

    let budgeted = ContractionOptions::default()
        .with_dense_reference_budget(DenseElementBudget::new(256))
        .with_mismatched_topology_dense_budget(DenseElementBudget::new(512));
    assert_eq!(budgeted.dense_reference_limit, Some(256));
    assert_eq!(budgeted.mismatched_topology_dense_limit, Some(512));
}

#[test]
fn test_contraction_options_qr_builder() {
    let opts = ContractionOptions::fit()
        .with_factorize_alg(FactorizeAlg::QR)
        .with_qr_rtol(1e-7);

    assert_eq!(opts.factorize_alg, FactorizeAlg::QR);
    assert_eq!(opts.qr_rtol, Some(1e-7));
    assert!(opts.svd_policy.is_none());
}

#[test]
fn test_contract_to_tensor_empty_error() {
    let tn = TreeTN::<IdxTensor, String>::new();
    let result = tn.contract_to_tensor();
    assert!(result.is_err());
    assert!(result.unwrap_err().to_string().contains("empty"));
}

#[test]
fn test_contract_to_tensor_single_node() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(3);
    let t = IdxTensor::from_dense(
        vec![s0.clone(), s1.clone()],
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    )
    .unwrap();
    let tn = TreeTN::<IdxTensor, String>::from_tensors(vec![t], vec!["A".to_string()]).unwrap();

    let result = tn.contract_to_tensor().unwrap();
    assert_eq!(result.external_indices().len(), 2);

    // Verify the contracted single-node TN returns the tensor data itself
    let result_data = result.to_vec::<f64>().unwrap();
    let expected = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    assert_eq!(result_data.len(), expected.len());
    for (i, (&got, &exp)) in result_data.iter().zip(expected.iter()).enumerate() {
        assert!(
            (got - exp).abs() < 1e-10,
            "Element {} mismatch: got {} expected {}",
            i,
            got,
            exp
        );
    }
}

#[test]
fn test_contract_to_tensor_two_nodes() {
    let (tn, s0, _bond, s1) = make_two_node_treetn();
    let result = tn.contract_to_tensor().unwrap();

    // Result should have the two site indices
    let ext_ids: Vec<_> = result.external_indices().iter().map(|i| *i.id()).collect();
    assert_eq!(ext_ids.len(), 2);
    assert!(ext_ids.contains(s0.id()));
    assert!(ext_ids.contains(s1.id()));

    // Verify values against the equivalent high-level tensor contraction.
    let t0 = IdxTensor::from_dense(
        vec![s0.clone(), _bond.clone()],
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    )
    .unwrap();
    let t1 = IdxTensor::from_dense(
        vec![_bond.clone(), s1.clone()],
        vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    )
    .unwrap();
    let expected = t0.contract_pair(&t1).unwrap().to_vec::<f64>().unwrap();

    let result_data = result.to_vec::<f64>().unwrap();
    assert_eq!(result_data.len(), expected.len());
    for (i, (&got, &exp)) in result_data.iter().zip(expected.iter()).enumerate() {
        assert!(
            (got - exp).abs() < 1e-10,
            "Element {} mismatch: got {} expected {}",
            i,
            got,
            exp
        );
    }
}

#[test]
fn test_sim_internal_inds() {
    let (tn, s0, bond, s1) = make_two_node_treetn();
    let sim_tn = tn.sim_internal_inds();

    // Site indices should remain the same
    assert_eq!(sim_tn.node_count(), 2);
    assert_eq!(sim_tn.edge_count(), 1);

    // The bond index should have a different ID
    let edge = sim_tn.graph.graph().edge_indices().next().unwrap();
    let new_bond = sim_tn.bond_index(edge).unwrap();
    assert_ne!(*new_bond.id(), *bond.id());

    // Site indices should still exist (same IDs)
    let site_a = sim_tn.site_space(&"A".to_string()).unwrap();
    let site_a_ids: Vec<_> = site_a.iter().map(|i| *i.id()).collect();
    assert!(site_a_ids.contains(s0.id()));

    let site_b = sim_tn.site_space(&"B".to_string()).unwrap();
    let site_b_ids: Vec<_> = site_b.iter().map(|i| *i.id()).collect();
    assert!(site_b_ids.contains(s1.id()));
}

#[test]
fn test_validate_ortho_consistency_uncanonicalized() {
    let (tn, _s0, _bond, _s1) = make_two_node_treetn();
    // Not canonicalized, no ortho_towards set
    assert!(tn.validate_ortho_consistency().is_ok());
}

#[test]
fn test_validate_ortho_consistency_empty_region_with_ortho() {
    let (mut tn, _s0, _bond, _s1) = make_two_node_treetn();
    // Set ortho_towards without a canonical_region -> should fail
    let edge = tn.graph.graph().edge_indices().next().unwrap();
    let bond = tn.bond_index(edge).unwrap().clone();
    tn.ortho_towards.insert(bond, "A".to_string());

    let result = tn.validate_ortho_consistency();
    assert!(result.is_err());
}

#[test]
fn test_contract_naive_topology_mismatch() {
    let (tn1, _s0, _bond, _s1) = make_two_node_treetn();

    // Create a single-node TN (different topology)
    let s = DynIndex::new_dyn(2);
    let t = IdxTensor::from_dense(vec![s.clone()], vec![1.0, 0.0]).unwrap();
    let tn2 = TreeTN::<IdxTensor, String>::from_tensors(vec![t], vec!["X".to_string()]).unwrap();

    let result = tn1.contract_naive(&tn2);
    assert!(result.is_err());
}

#[test]
fn test_contract_zipup_topology_mismatch() {
    let (tn1, _s0, _bond, _s1) = make_two_node_treetn();

    let s = DynIndex::new_dyn(2);
    let t = IdxTensor::from_dense(vec![s.clone()], vec![1.0, 0.0]).unwrap();
    let tn2 = TreeTN::<IdxTensor, String>::from_tensors(vec![t], vec!["X".to_string()]).unwrap();

    let result = tn1.contract_zipup(&tn2, &"A".to_string(), None, None);
    assert!(result.is_err());
}

#[test]
fn zipup_chain_result_has_consistent_canonical_center() {
    let site_a = DynIndex::new_dyn(2);
    let site_b = DynIndex::new_dyn(2);
    let output_a = DynIndex::new_dyn(2);
    let output_b = DynIndex::new_dyn(2);
    let bond = DynIndex::new_dyn(2);
    let tensor_a =
        IdxTensor::from_dense(vec![site_a, output_a, bond.clone()], vec![1.0; 8]).unwrap();
    let tensor_b = IdxTensor::from_dense(vec![bond, site_b, output_b], vec![1.0; 8]).unwrap();
    let tn = TreeTN::<IdxTensor, String>::from_tensors(
        vec![tensor_a, tensor_b],
        vec!["A".to_string(), "B".to_string()],
    )
    .unwrap();

    let result = tn
        .contract_zipup(
            &tn,
            &"B".to_string(),
            Some(SvdTruncationPolicy::new(0.0)),
            None,
        )
        .unwrap();

    assert_eq!(
        result.canonical_region(),
        &["B".to_string()].into_iter().collect()
    );
    result.validate_ortho_consistency().unwrap();
}

fn make_chain_pair_with_outputs(
    output_sites: &[bool],
) -> (TreeTN<IdxTensor, String>, TreeTN<IdxTensor, String>) {
    let len = output_sites.len();
    let shared = (0..len).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let output_a = (0..len).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let output_b = (0..len).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let bonds_a = (1..len).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let bonds_b = (1..len).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let names = (0..len).map(|i| format!("S{i}")).collect::<Vec<_>>();
    let build = |bonds: &[DynIndex], outputs: &[DynIndex], offset: f64| {
        let tensors = (0..len)
            .map(|i| {
                let mut indices = Vec::new();
                if i > 0 {
                    indices.push(bonds[i - 1].clone());
                }
                indices.push(shared[i].clone());
                if output_sites[i] {
                    indices.push(outputs[i].clone());
                }
                if i + 1 < len {
                    indices.push(bonds[i].clone());
                }
                let size = indices.iter().map(IndexLike::dim).product();
                IdxTensor::from_dense(
                    indices,
                    (0..size).map(|j| offset + (j + 1) as f64 / 10.0).collect(),
                )
                .unwrap()
            })
            .collect();
        TreeTN::from_tensors(tensors, names.clone()).unwrap()
    };
    (
        build(&bonds_a, &output_a, 1.0),
        build(&bonds_b, &output_b, 2.0),
    )
}

fn assert_zipup_matches_naive(
    actual: &TreeTN<IdxTensor, String>,
    left: &TreeTN<IdxTensor, String>,
    right: &TreeTN<IdxTensor, String>,
) {
    let expected = left.contract_naive(right).unwrap();
    let error = actual
        .to_dense()
        .unwrap()
        .sub(&expected)
        .unwrap()
        .maxabs()
        .unwrap();
    assert!(error < 1e-9, "exact zip-up residual is {error}");
    actual.validate_ortho_consistency().unwrap();
}

#[test]
fn zipup_preserving_topology_keeps_leading_scalar_node() {
    let (left, right) = make_chain_pair_with_outputs(&[false, true, true]);
    let actual = left
        .contract_zipup_preserving_topology_with(
            &right,
            &"S2".to_string(),
            CanonicalForm::Unitary,
            Some(SvdTruncationPolicy::new(0.0)),
            None,
        )
        .unwrap();

    assert_eq!(actual.node_count(), 3);
    assert_eq!(actual.edge_count(), 2);
    assert_zipup_matches_naive(&actual, &left, &right);
}

#[test]
fn zipup_preserving_topology_keeps_scalar_side_of_final_block() {
    for output_sites in [[false, true], [true, false]] {
        let (left, right) = make_chain_pair_with_outputs(&output_sites);
        let actual = left
            .contract_zipup_preserving_topology_with(
                &right,
                &"S1".to_string(),
                CanonicalForm::Unitary,
                Some(SvdTruncationPolicy::new(0.0)),
                None,
            )
            .unwrap();

        assert_eq!(actual.node_count(), 2);
        assert_eq!(actual.edge_count(), 1);
        assert_zipup_matches_naive(&actual, &left, &right);
    }
}

#[test]
fn zipup_prune_mode_keeps_middle_scalar_node_factorized() {
    let (left, right) = make_chain_pair_with_outputs(&[true, false, true]);
    let actual = left
        .contract_zipup(
            &right,
            &"S2".to_string(),
            Some(SvdTruncationPolicy::new(0.0)),
            None,
        )
        .unwrap();

    assert_eq!(actual.node_count(), 3);
    assert_eq!(actual.edge_count(), 2);
    assert_zipup_matches_naive(&actual, &left, &right);
}

fn make_three_node_chain_pair() -> (TreeTN<IdxTensor, String>, TreeTN<IdxTensor, String>) {
    let shared = (0..3).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let output_a = (0..3).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let output_b = (0..3).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let bonds_a = (0..2).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let bonds_b = (0..2).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();

    let tn_a = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(
                vec![shared[0].clone(), output_a[0].clone(), bonds_a[0].clone()],
                (1..=8).map(f64::from).collect(),
            )
            .unwrap(),
            IdxTensor::from_dense(
                vec![
                    bonds_a[0].clone(),
                    shared[1].clone(),
                    output_a[1].clone(),
                    bonds_a[1].clone(),
                ],
                (1..=16).map(|x| f64::from(x) / 3.0).collect(),
            )
            .unwrap(),
            IdxTensor::from_dense(
                vec![bonds_a[1].clone(), shared[2].clone(), output_a[2].clone()],
                (1..=8).map(|x| f64::from(x) / 5.0).collect(),
            )
            .unwrap(),
        ],
        vec!["A".to_string(), "B".to_string(), "C".to_string()],
    )
    .unwrap();
    let tn_b = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(
                vec![shared[0].clone(), output_b[0].clone(), bonds_b[0].clone()],
                (2..=9).map(f64::from).collect(),
            )
            .unwrap(),
            IdxTensor::from_dense(
                vec![
                    bonds_b[0].clone(),
                    shared[1].clone(),
                    output_b[1].clone(),
                    bonds_b[1].clone(),
                ],
                (2..=17).map(|x| f64::from(x) / 4.0).collect(),
            )
            .unwrap(),
            IdxTensor::from_dense(
                vec![bonds_b[1].clone(), shared[2].clone(), output_b[2].clone()],
                (2..=9).map(|x| f64::from(x) / 6.0).collect(),
            )
            .unwrap(),
        ],
        vec!["A".to_string(), "B".to_string(), "C".to_string()],
    )
    .unwrap();
    (tn_a, tn_b)
}

#[test]
fn zipup_chain_matches_naive_without_truncation() {
    let (tn_a, tn_b) = make_three_node_chain_pair();
    let expected = tn_a.contract_naive(&tn_b).unwrap();
    let actual = tn_a
        .contract_zipup(
            &tn_b,
            &"C".to_string(),
            Some(SvdTruncationPolicy::new(0.0)),
            None,
        )
        .unwrap()
        .to_dense()
        .unwrap();
    let error = actual.sub(&expected).unwrap().maxabs().unwrap();
    assert!(error < 1e-9, "exact zip-up residual is {error}");
}

fn max_internal_bond(network: &TreeTN<IdxTensor, String>) -> usize {
    network
        .graph
        .graph()
        .edge_indices()
        .map(|edge| network.bond_index(edge).unwrap().dim())
        .max()
        .unwrap_or(1)
}

fn assert_fixed_src_rank_cap_semantics(
    tn_a: &TreeTN<IdxTensor, String>,
    tn_b: &TreeTN<IdxTensor, String>,
    center: &str,
    support: usize,
) {
    let expected = tn_a.contract_naive(tn_b).unwrap();
    for (requested, final_svd, should_be_exact) in [
        (support - 1, false, false),
        (support, false, true),
        (support * 4, false, true),
        (support * 4, true, true),
    ] {
        let actual = contract(
            tn_a,
            tn_b,
            &center.to_string(),
            ContractionOptions::src()
                .with_max_bond_dim(requested)
                .with_src_options(SrcOptions::fixed().with_seed(123).with_final_svd(final_svd)),
        )
        .unwrap();
        assert!(
            max_internal_bond(&actual) <= requested.min(support),
            "requested={requested}, support={support}, final_svd={final_svd}"
        );
        if should_be_exact {
            let dense = actual.to_dense().unwrap();
            let error = dense.sub(&expected).unwrap().maxabs().unwrap();
            assert!(
                error < 1.0e-8,
                "fixed SRC residual is {error} for requested={requested}, support={support}, final_svd={final_svd}"
            );
        }
    }
}

#[test]
fn src_fixed_chain_clamps_requested_rank_to_cut_support() {
    let (tn_a, tn_b) = make_three_node_chain_pair();
    assert_fixed_src_rank_cap_semantics(&tn_a, &tn_b, "C", 4);
}

#[test]
fn src_adaptive_matches_exact_contraction_on_a_small_chain() {
    // Chain topology with an endpoint center ("C"), unlike the sibling
    // `src_adaptive_matches_naive_on_a_branched_tree_when_probe_cap_is_full`
    // regression, which uses a branched tree with an interior (degree-3)
    // center. The two exercise genuinely different structural paths
    // (endpoint vs. interior canonical center on different topologies),
    // so both are kept as complementary dense-oracle coverage for
    // adaptive-rank SRC.
    let (tn_a, tn_b) = make_three_node_chain_pair();
    let expected = tn_a.contract_naive(&tn_b).unwrap();
    let options = ContractionOptions::src()
        .with_max_bond_dim(4)
        .with_src_options(
            SrcOptions::adaptive(1.0e-8, 4)
                .with_min_rank(1)
                .with_rank_increment(1)
                .with_seed(123)
                .with_final_svd(false),
        );
    let actual = contract(&tn_a, &tn_b, &"C".to_string(), options)
        .unwrap()
        .to_dense()
        .unwrap();

    let error = actual.sub(&expected).unwrap().maxabs().unwrap();
    assert!(error < 1.0e-8, "adaptive SRC residual is {error}");
}

#[test]
fn src_adaptive_global_is_scale_invariant() {
    let (tn_a, tn_b) = make_three_node_chain_pair();
    let run = |scale| {
        let tn_a = tn_a
            .scale(tensor4all_core::AnyScalar::new_real(scale))
            .unwrap();
        let expected = tn_a.contract_naive(&tn_b).unwrap();
        let options = ContractionOptions::src()
            .with_max_bond_dim(4)
            .with_src_options(
                SrcOptions::adaptive(1.0e-8, 4)
                    .with_min_rank(1)
                    .with_rank_increment(1)
                    .with_seed(123)
                    .with_final_svd(false),
            );
        let actual = contract(&tn_a, &tn_b, &"C".to_string(), options).unwrap();
        let bonds = actual
            .graph
            .graph()
            .edge_indices()
            .map(|edge| actual.bond_index(edge).unwrap().dim())
            .collect::<Vec<_>>();
        let error = actual
            .to_dense()
            .unwrap()
            .sub(&expected)
            .unwrap()
            .maxabs()
            .unwrap()
            / expected.maxabs().unwrap();
        (bonds, error)
    };
    let (reference_bonds, reference_error) = run(1.0);
    let (scaled_bonds, scaled_error) = run(1.0e-12);
    assert_eq!(scaled_bonds, reference_bonds);
    assert!(reference_error < 1.0e-8);
    assert!((scaled_error - reference_error).abs() < 1.0e-12);
}

/// Regression for the interior-site adaptive closure's probe batching in
/// `src_chain.rs`: at each growth step the closure fetches one
/// already-batched (batch-indexed) prefix tensor via `PrefixCache::request`
/// and contracts it through the two local site tensors and the right
/// environment with `contract_retaining`, all in one shot -- there is no
/// round trip through single columns at the call site itself, since `request`
/// already returns a single batch-indexed tensor covering the whole requested
/// range. `rank_increment` here is 2 (unlike
/// the sibling `src_adaptive_matches_exact_contraction_on_a_small_chain`,
/// which uses 1 and so never requests a batch wider than a single column),
/// so this forces at least one `request` call for a genuinely multi-column
/// (`width > 1`) batch.
#[test]
fn src_adaptive_matches_exact_contraction_with_a_multi_column_lookahead_batch() {
    let (tn_a, tn_b) = make_three_node_chain_pair();
    let expected = tn_a.contract_naive(&tn_b).unwrap();
    let options = ContractionOptions::src()
        .with_max_bond_dim(4)
        .with_src_options(
            SrcOptions::adaptive(1.0e-8, 4)
                .with_min_rank(1)
                .with_rank_increment(2)
                .with_seed(123)
                .with_final_svd(false),
        );
    let actual = contract(&tn_a, &tn_b, &"C".to_string(), options)
        .unwrap()
        .to_dense()
        .unwrap();

    let error = actual.sub(&expected).unwrap().maxabs().unwrap();
    assert!(
        error < 1.0e-8,
        "adaptive SRC residual with multi-column lookahead batching is {error}"
    );
}

fn random_dense_tensor(indices: Vec<DynIndex>, rng: &mut ChaCha8Rng) -> IdxTensor {
    let elements = indices.iter().map(IndexLike::dim).product();
    let data = (0..elements)
        .map(|_| rng.random_range(-1.0_f64..1.0_f64))
        .collect();
    IdxTensor::from_dense(indices, data).unwrap()
}

/// A 5-site MPO/MPS pair with a shared physical index per site (the MPO's
/// own kept output index and the MPS's contracted input index both carry
/// `physical_dim`), and independent chain bonds of `bond_dim` for each of
/// the two networks -- the same index-construction shape as
/// `make_three_node_chain_pair` above, generalized to 5 sites with
/// `ChaCha8Rng`-seeded random values (mirroring `benchmark_src.rs`'s
/// `make_mpo_mps`) so callers can pick a `physical_dim`/`bond_dim`/`seed`
/// combination that forces a ragged `PrefixCache` segment.
fn make_five_site_chain_pair(
    physical_dim: usize,
    bond_dim: usize,
    seed: u64,
) -> (TreeTN<IdxTensor, String>, TreeTN<IdxTensor, String>) {
    let n_sites = 5;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let shared = (0..n_sites)
        .map(|_| DynIndex::new_dyn(physical_dim))
        .collect::<Vec<_>>();
    let output_a = (0..n_sites)
        .map(|_| DynIndex::new_dyn(physical_dim))
        .collect::<Vec<_>>();
    let bonds_a = (0..n_sites - 1)
        .map(|_| DynIndex::new_dyn(bond_dim))
        .collect::<Vec<_>>();
    let bonds_b = (0..n_sites - 1)
        .map(|_| DynIndex::new_dyn(bond_dim))
        .collect::<Vec<_>>();

    let mut tensors_a = Vec::with_capacity(n_sites);
    let mut tensors_b = Vec::with_capacity(n_sites);
    for site in 0..n_sites {
        let mut indices_a = Vec::with_capacity(4);
        if site > 0 {
            indices_a.push(bonds_a[site - 1].clone());
        }
        indices_a.push(shared[site].clone());
        indices_a.push(output_a[site].clone());
        if site + 1 < n_sites {
            indices_a.push(bonds_a[site].clone());
        }
        tensors_a.push(random_dense_tensor(indices_a, &mut rng));

        let mut indices_b = Vec::with_capacity(3);
        if site > 0 {
            indices_b.push(bonds_b[site - 1].clone());
        }
        indices_b.push(shared[site].clone());
        if site + 1 < n_sites {
            indices_b.push(bonds_b[site].clone());
        }
        tensors_b.push(random_dense_tensor(indices_b, &mut rng));
    }

    let names = (0..n_sites)
        .map(|site| format!("S{site}"))
        .collect::<Vec<_>>();
    (
        TreeTN::from_tensors(tensors_a, names.clone()).unwrap(),
        TreeTN::from_tensors(tensors_b, names).unwrap(),
    )
}

#[test]
fn src_adaptive_chain_reuses_an_aligned_segment_across_sites_and_matches_dense_reference() {
    // A 5-site chain with a physical dimension small enough that an early
    // site's maximum_width ends inside a rank-increment step, while a later
    // site needs the complete cached segment.
    let (mpo, mps) = make_five_site_chain_pair(
        /* physical_dim */ 2, /* bond_dim */ 3, /* seed */ 21,
    );
    let center = mpo.node_names().into_iter().min().unwrap();
    let exact = mpo.contract_naive(&mps).unwrap();

    let result = contract(
        &mpo,
        &mps,
        &center,
        ContractionOptions::src()
            .with_max_bond_dim(9)
            .with_src_options(
                SrcOptions::adaptive(1.0e-8, 9)
                    .with_min_rank(1)
                    .with_rank_increment(2)
                    .with_seed(7),
            ),
    )
    .unwrap();

    let dense = result.to_dense().unwrap();
    let rel_error = dense.sub(&exact).unwrap().maxabs().unwrap() / exact.maxabs().unwrap();
    assert!(rel_error < 1e-6, "relative error {rel_error} too large");
}

/// Assert that every non-center factor of a single-center `Unitary` result is
/// numerically isometric towards the parent recorded in the ortho metadata.
///
/// `validate_ortho_consistency` only checks the connectivity/direction
/// metadata, so this additionally contracts each factor's non-parent indices
/// into a Gram matrix and compares it with the identity on the parent bond.
fn assert_non_center_factors_are_isometric(tn: &TreeTN<IdxTensor, String>, center: &str) {
    tn.validate_ortho_consistency().unwrap();
    for name in tn.node_names() {
        if name == center {
            continue;
        }
        let mut parent_edges = Vec::new();
        for neighbor in tn.site_index_network().neighbors(&name) {
            let edge = tn.edge_between(&name, &neighbor).unwrap();
            if tn.ortho_towards_node(edge) != Some(&name) {
                parent_edges.push(edge);
            }
        }
        assert_eq!(
            parent_edges.len(),
            1,
            "non-center node {name} must have exactly one edge pointing away from it"
        );
        let bond_towards_center = tn.bond_index(parent_edges[0]).unwrap().clone();
        let tensor = tn.tensor(tn.node_index(&name).unwrap()).unwrap();

        // Group every other index into a single "other" axis so the factor is
        // a genuine matrix in (parent bond) x (everything else), then compare
        // M^dagger M with the identity on the parent bond.
        let other_indices: Vec<DynIndex> = tensor
            .indices()
            .iter()
            .filter(|idx| **idx != bond_towards_center)
            .cloned()
            .collect();
        let other_dim: usize = other_indices.iter().map(IndexLike::dim).product();
        let other_fused = DynIndex::new_dyn(other_dim);
        let matricized = tensor
            .fuse_indices(
                &other_indices,
                other_fused,
                tensor4all_core::LinearizationOrder::ColumnMajor,
            )
            .unwrap();

        let bond_prime = bond_towards_center.prime();
        let conj_primed = matricized
            .conj()
            .replaceind(&bond_towards_center, &bond_prime)
            .unwrap();
        let gram = conj_primed.contract_pair(&matricized).unwrap();
        let identity = IdxTensor::diagonal(&bond_prime, &bond_towards_center).unwrap();
        let error = gram.sub(&identity).unwrap().maxabs().unwrap();
        assert!(
            error < 1.0e-8,
            "node {name} is not isometric towards its recorded parent: residual {error}"
        );
    }
}

#[test]
fn src_result_tensor_is_numerically_isometric_for_every_chain_center() {
    // The audit (WS-tests §5c) found that `validate_ortho_consistency` only
    // checks connectivity/direction metadata, never the actual tensor
    // values, so nothing in the suite proved a non-root SRC result tensor is
    // numerically unitary/isometric.
    //
    // Regression for #1635: endpoint centers used to dispatch to the chain
    // recurrence with the path in the opposite order from the canonical
    // sweep, so the recorded center was the endpoint whose factor was *not*
    // the non-isometric one. `norm()` then took the center shortcut and read
    // an unrelated factor norm (sqrt(2) instead of the dense norm). Cover
    // every chain center, including both endpoints, so the chain and rooted
    // tree paths are both checked against the recorded metadata.
    let (tn_a, tn_b) = make_chain_pair_with_outputs(&[true, true, true, true]);

    for center in ["S0", "S1", "S2", "S3"] {
        let options = ContractionOptions::src()
            .with_max_bond_dim(4)
            .with_src_options(SrcOptions::fixed().with_seed(11).with_final_svd(false));
        let mut actual = contract(&tn_a, &tn_b, &center.to_string(), options).unwrap();
        assert_eq!(actual.canonical_region().len(), 1);
        assert!(actual.canonical_region().contains(&center.to_string()));

        assert_non_center_factors_are_isometric(&actual, center);

        let dense_norm = actual.to_dense().unwrap().norm().unwrap();
        let norm = actual.norm().unwrap();
        let relative_error = (norm - dense_norm).abs() / dense_norm;
        assert!(
            relative_error < 1.0e-10,
            "center {center}: norm() {norm:e} differs from dense norm {dense_norm:e}"
        );
    }
}

#[test]
fn src_factors_are_isometric_for_adaptive_rank_branches_and_complex_values() {
    // The SRC error check reads `||Y||` from the center tensor alone, so this
    // gauge must hold on every route, not only on fixed-rank real chains.
    let complex = |(a, b): (TreeTN<IdxTensor, String>, TreeTN<IdxTensor, String>)| {
        let phase = |tn: TreeTN<IdxTensor, String>, angle: f64| {
            let names = tn.node_names();
            let tensors = names
                .iter()
                .map(|name| {
                    let tensor = tn.tensor(tn.node_index(name).unwrap()).unwrap();
                    let values = tensor.to_vec::<f64>().unwrap().into_iter().enumerate();
                    let data = values
                        .map(|(k, x)| Complex64::from_polar(1.0, angle + 0.7 * k as f64) * x)
                        .collect();
                    IdxTensor::from_dense(tensor.indices().to_vec(), data).unwrap()
                })
                .collect();
            TreeTN::from_tensors(tensors, names).unwrap()
        };
        (phase(a, 0.3), phase(b, 1.1))
    };
    let pairs = [
        make_five_site_chain_pair(3, 3, 41),
        complex(make_five_site_chain_pair(3, 3, 42)),
        make_branched_pair(),
        complex(make_branched_pair()),
    ];
    for (tn_a, tn_b) in &pairs {
        for center in tn_a.node_names() {
            for src in [SrcOptions::fixed(), SrcOptions::adaptive(1.0e-2, 4)] {
                let options = ContractionOptions::src()
                    .with_max_bond_dim(4)
                    .with_src_options(src.with_seed(11));
                let mut actual = contract(tn_a, tn_b, &center, options).unwrap();
                assert_non_center_factors_are_isometric(&actual, &center);
                let dense_norm = actual.to_dense().unwrap().norm().unwrap();
                let error = (actual.norm().unwrap() - dense_norm).abs() / dense_norm;
                assert!(error < 1.0e-10, "center {center}: relative error {error:e}");
            }
        }
    }
}

#[test]
fn src_fixed_handles_scalar_sites_in_a_chain() {
    for output_sites in [[false, true, true], [true, false, true]] {
        let (tn_a, tn_b) = make_chain_pair_with_outputs(&output_sites);
        let expected = tn_a.contract_naive(&tn_b).unwrap();
        let actual = contract(
            &tn_a,
            &tn_b,
            &"S2".to_string(),
            ContractionOptions::src()
                .with_max_bond_dim(4)
                .with_src_options(SrcOptions::fixed().with_seed(123).with_final_svd(false)),
        )
        .unwrap();
        let error = actual
            .to_dense()
            .unwrap()
            .sub(&expected)
            .unwrap()
            .maxabs()
            .unwrap();
        assert!(error < 1.0e-8, "scalar-site SRC residual is {error}");
        actual.validate_ortho_consistency().unwrap();
    }
}

#[test]
fn src_dispatch_preserves_public_contract() {
    let (tn_a, tn_b) = make_three_node_chain_pair();
    let expected = tn_a.contract_naive(&tn_b).unwrap();
    let actual = contract(
        &tn_a,
        &tn_b,
        &"C".to_string(),
        ContractionOptions::src()
            .with_max_bond_dim(4)
            .with_src_options(SrcOptions::fixed().with_seed(123).with_final_svd(false)),
    )
    .unwrap();

    let error = actual
        .to_dense()
        .unwrap()
        .sub(&expected)
        .unwrap()
        .maxabs()
        .unwrap();
    assert!(error < 1.0e-8, "public SRC residual is {error}");
    assert_eq!(actual.node_count(), tn_a.node_count());
    assert_eq!(actual.edge_count(), tn_a.edge_count());
    actual.validate_ortho_consistency().unwrap();
}

#[test]
fn src_with_rng_matches_the_seeded_high_level_api() {
    let (tn_a, tn_b) = make_three_node_chain_pair();
    let options = ContractionOptions::src()
        .with_max_bond_dim(4)
        .with_src_options(SrcOptions::fixed().with_seed(123).with_final_svd(false));
    let seeded = contract(&tn_a, &tn_b, &"C".to_string(), options.clone())
        .unwrap()
        .to_dense()
        .unwrap();

    let mut rng = ChaCha8Rng::seed_from_u64(123);
    let supplied = contract_src_with_rng(
        &tn_a,
        &tn_b,
        &"C".to_string(),
        options.with_src_options(SrcOptions::fixed().with_seed(999).with_final_svd(false)),
        &mut rng,
    )
    .unwrap()
    .to_dense()
    .unwrap();

    let error = supplied.sub(&seeded).unwrap().maxabs().unwrap();
    assert!(
        error < 1.0e-12,
        "seeded and caller-owned RNG paths differ by {error}"
    );

    let error = contract_src_with_rng(
        &tn_a,
        &tn_b,
        &"C".to_string(),
        ContractionOptions::zipup(),
        &mut rng,
    )
    .unwrap_err();
    assert!(error
        .to_string()
        .contains("requires ContractionMethod::Src"));
}

#[test]
fn src_adaptive_contracts_and_honors_rank_cap() {
    let (tn_a, tn_b) = make_three_node_chain_pair();
    let options = ContractionOptions::src()
        .with_max_bond_dim(4)
        .with_src_options(
            SrcOptions::adaptive(1.0e-8, 4)
                .with_min_rank(2)
                .with_rank_increment(2)
                .with_seed(123)
                .with_final_svd(false),
        );
    let actual = contract(&tn_a, &tn_b, &"C".to_string(), options).unwrap();

    assert_eq!(actual.node_count(), 3);
    assert!(actual
        .graph
        .graph()
        .edge_indices()
        .all(|edge| actual.bond_index(edge).unwrap().dim() <= 4));
    actual.validate_ortho_consistency().unwrap();
}

/// Regression for `PrefixCache::request`'s two branches, both exercised by
/// the interior-site adaptive closure in `src_chain.rs`: a chain long
/// enough to have multiple interior sites (`(1..last).rev()` visits sites
/// 3, 2, 1 here) sharing one `PrefixCache`. The first site to request a
/// given range causes `request` to grow a fresh segment covering exactly
/// that range and return it directly (the aligned "exact segment match"
/// fast path -- no splitting or restacking). A later site whose own
/// request only partially overlaps segment boundaries already grown by an
/// earlier site's requests instead takes the overlapping column range of each
/// covering segment and concatenates the ranges. Both
/// branches must produce identical, correct results, since they compute
/// the same underlying probe-batch data by construction.
///
/// The dense-oracle assertion uses relative max error because the fixture's
/// values compound across five sites.
#[test]
fn src_adaptive_matches_naive_on_a_longer_chain_with_multiple_interior_sites() {
    let (tn_a, tn_b) = make_chain_pair_with_outputs(&[true, true, true, true, true]);
    let expected = tn_a.contract_naive(&tn_b).unwrap();
    let options = ContractionOptions::src()
        .with_max_bond_dim(4)
        .with_src_options(
            SrcOptions::adaptive(1.0e-8, 4)
                .with_min_rank(2)
                .with_rank_increment(3)
                .with_seed(11)
                .with_final_svd(false),
        );
    let actual = contract(&tn_a, &tn_b, &"S4".to_string(), options)
        .unwrap()
        .to_dense()
        .unwrap();

    let absolute_error = actual.sub(&expected).unwrap().maxabs().unwrap();
    let expected_scale = expected.maxabs().unwrap();
    let relative_error = absolute_error / expected_scale;
    assert!(
        relative_error < 1.0e-10,
        "adaptive SRC relative max error is {relative_error} (absolute={absolute_error}, reference scale={expected_scale})"
    );
}

#[test]
fn src_adaptive_uses_the_minimum_rank_when_the_estimate_is_already_small() {
    let (tn_a, tn_b) = make_three_node_chain_pair();
    let options = ContractionOptions::src()
        .with_max_bond_dim(4)
        .with_src_options(
            SrcOptions::adaptive(1.0e6, 4)
                .with_min_rank(1)
                .with_rank_increment(1)
                .with_seed(123)
                .with_final_svd(false),
        );
    let actual = contract(&tn_a, &tn_b, &"C".to_string(), options).unwrap();

    assert!(actual
        .graph
        .graph()
        .edge_indices()
        .all(|edge| actual.bond_index(edge).unwrap().dim() == 1));
}

fn make_star_pair() -> (TreeTN<IdxTensor, String>, TreeTN<IdxTensor, String>) {
    let shared = [
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
    ];
    let output_a = [
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
    ];
    let output_b = [
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
    ];
    let bonds_a = [DynIndex::new_dyn(2), DynIndex::new_dyn(2)];
    let bonds_b = [DynIndex::new_dyn(2), DynIndex::new_dyn(2)];
    let names = vec!["C".to_string(), "L".to_string(), "R".to_string()];
    let build = |bonds: &[DynIndex; 2], outputs: &[DynIndex; 3], offset: f64| {
        TreeTN::from_tensors(
            vec![
                IdxTensor::from_dense(
                    vec![
                        shared[0].clone(),
                        outputs[0].clone(),
                        bonds[0].clone(),
                        bonds[1].clone(),
                    ],
                    (0..16).map(|i| offset + f64::from(i) / 10.0).collect(),
                )
                .unwrap(),
                IdxTensor::from_dense(
                    vec![shared[1].clone(), outputs[1].clone(), bonds[0].clone()],
                    (0..8).map(|i| offset + f64::from(i) / 7.0).collect(),
                )
                .unwrap(),
                IdxTensor::from_dense(
                    vec![shared[2].clone(), outputs[2].clone(), bonds[1].clone()],
                    (0..8).map(|i| offset + f64::from(i) / 6.0).collect(),
                )
                .unwrap(),
            ],
            names.clone(),
        )
        .unwrap()
    };
    (
        build(&bonds_a, &output_a, 1.0),
        build(&bonds_b, &output_b, 2.0),
    )
}

#[test]
fn src_fixed_traverses_a_branched_tree_without_dense_fallback() {
    let (tn_a, tn_b) = make_star_pair();
    let options = ContractionOptions::src()
        .with_max_bond_dim(2)
        .with_src_options(SrcOptions::fixed().with_seed(77).with_final_svd(false));
    let result = contract(&tn_a, &tn_b, &"C".to_string(), options).unwrap();

    assert_eq!(result.node_count(), 3);
    assert_eq!(result.edge_count(), 2);
    assert!(result
        .graph
        .graph()
        .edge_indices()
        .all(|edge| result.bond_index(edge).unwrap().dim() <= 2));
    result.validate_ortho_consistency().unwrap();
}

#[test]
fn src_adaptive_traverses_a_branched_tree_and_matches_dense_reference() {
    // Same fixture and interior center ("C", not a chain endpoint) as
    // `src_fixed_traverses_a_branched_tree_without_dense_fallback` above, so
    // this also routes through `src_tree.rs`'s general path -- but with
    // `SrcOptions::adaptive`, exercising this task's rewired adaptive branch
    // (`factorize_probe_batches` + `EnvironmentCache::request`) end-to-end
    // against a dense-oracle reference.
    let (tn_a, tn_b) = make_star_pair();
    let exact = tn_a.contract_naive(&tn_b).unwrap();
    let options = ContractionOptions::src()
        .with_max_bond_dim(4)
        .with_src_options(
            SrcOptions::adaptive(1.0e-8, 4)
                .with_min_rank(1)
                .with_rank_increment(2)
                .with_seed(88),
        );
    let result = contract(&tn_a, &tn_b, &"C".to_string(), options).unwrap();
    let error = result
        .to_dense()
        .unwrap()
        .sub(&exact)
        .unwrap()
        .maxabs()
        .unwrap();
    assert!(error < 1e-6, "branched adaptive SRC residual is {error}");
    result.validate_ortho_consistency().unwrap();
}

#[test]
fn src_fixed_tree_clamps_requested_rank_to_cut_support() {
    let (tn_a, tn_b) = make_branched_pair();
    assert_fixed_src_rank_cap_semantics(&tn_a, &tn_b, "C", 4);
}

#[test]
fn src_adaptive_contracts_a_branched_tree_with_a_rank_cap() {
    let (tn_a, tn_b) = make_branched_pair();
    let result = contract(
        &tn_a,
        &tn_b,
        &"C".to_string(),
        ContractionOptions::src()
            .with_max_bond_dim(4)
            .with_src_options(
                SrcOptions::adaptive(1.0e-8, 4)
                    .with_min_rank(1)
                    .with_rank_increment(1)
                    .with_seed(77)
                    .with_final_svd(false),
            ),
    )
    .unwrap();

    assert_eq!(result.node_count(), 4);
    assert_eq!(result.edge_count(), 3);
    assert!(result
        .graph
        .graph()
        .edge_indices()
        .all(|edge| result.bond_index(edge).unwrap().dim() <= 4));
    result.validate_ortho_consistency().unwrap();
}

#[test]
fn src_adaptive_matches_naive_on_a_branched_tree_when_probe_cap_is_full() {
    // Same fixture and interior center ("C", the degree-3 hub) as
    // `src_fixed_tree_clamps_requested_rank_to_cut_support`,
    // but with `SrcOptions::adaptive` so this exercises the `rtol.is_some()`
    // dispatch branch (`EnvironmentCache::request`/`grow_segment`, the
    // batch-native probe path) with a numeric dense-oracle comparison,
    // rather than only the fixed-rank dispatch branch
    // (`directed_messages_batched` via `EnvironmentCache::batch`) that the
    // sibling test above covers.
    let (tn_a, tn_b) = make_branched_pair();
    let expected = tn_a.contract_naive(&tn_b).unwrap();
    let actual = contract(
        &tn_a,
        &tn_b,
        &"C".to_string(),
        ContractionOptions::src()
            .with_max_bond_dim(4)
            .with_src_options(
                SrcOptions::adaptive(1.0e-8, 4)
                    .with_min_rank(1)
                    .with_rank_increment(1)
                    .with_seed(77)
                    .with_final_svd(false),
            ),
    )
    .unwrap();

    let error = actual
        .to_dense()
        .unwrap()
        .sub(&expected)
        .unwrap()
        .maxabs()
        .unwrap();
    assert!(error < 1.0e-8, "branched adaptive SRC residual is {error}");
    actual.validate_ortho_consistency().unwrap();
}

#[test]
fn src_preserves_a_scalar_leaf_on_a_branched_tree() {
    let shared = (0..4).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let output_c = DynIndex::new_dyn(2);
    let output_m = DynIndex::new_dyn(2);
    let output_r = DynIndex::new_dyn(2);
    let bonds_a = (0..3).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let bonds_b = (0..3).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let names = vec![
        "C".to_string(),
        "L".to_string(),
        "M".to_string(),
        "R".to_string(),
    ];
    let build = |bonds: &[DynIndex], offset: f64| {
        TreeTN::from_tensors(
            vec![
                IdxTensor::from_dense(
                    vec![
                        shared[0].clone(),
                        output_c.clone(),
                        bonds[0].clone(),
                        bonds[1].clone(),
                        bonds[2].clone(),
                    ],
                    (0..32).map(|i| offset + f64::from(i) / 10.0).collect(),
                )
                .unwrap(),
                IdxTensor::from_dense(
                    vec![shared[1].clone(), bonds[0].clone()],
                    (0..4).map(|i| offset + f64::from(i) / 7.0).collect(),
                )
                .unwrap(),
                IdxTensor::from_dense(
                    vec![shared[2].clone(), output_m.clone(), bonds[1].clone()],
                    (0..8).map(|i| offset + f64::from(i) / 6.0).collect(),
                )
                .unwrap(),
                IdxTensor::from_dense(
                    vec![shared[3].clone(), output_r.clone(), bonds[2].clone()],
                    (0..8).map(|i| offset + f64::from(i) / 5.0).collect(),
                )
                .unwrap(),
            ],
            names.clone(),
        )
        .unwrap()
    };
    let tn_a = build(&bonds_a, 1.0);
    let tn_b = build(&bonds_b, 2.0);
    let expected = tn_a.contract_naive(&tn_b).unwrap();
    let actual = contract(
        &tn_a,
        &tn_b,
        &"C".to_string(),
        ContractionOptions::src()
            .with_max_bond_dim(4)
            .with_src_options(SrcOptions::fixed().with_seed(91).with_final_svd(false)),
    )
    .unwrap();

    let error = actual
        .to_dense()
        .unwrap()
        .sub(&expected)
        .unwrap()
        .maxabs()
        .unwrap();
    assert!(error < 1.0e-8, "branched scalar-leaf residual is {error}");
    let scalar_edge = actual
        .edge_between(&"C".to_string(), &"L".to_string())
        .unwrap();
    assert_eq!(actual.bond_index(scalar_edge).unwrap().dim(), 1);
    actual.validate_ortho_consistency().unwrap();
}

fn make_branched_pair() -> (TreeTN<IdxTensor, String>, TreeTN<IdxTensor, String>) {
    let shared = (0..4).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let output_a = (0..4).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let output_b = (0..4).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let bonds_a = (0..3).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let bonds_b = (0..3).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let names = vec![
        "C".to_string(),
        "L".to_string(),
        "M".to_string(),
        "R".to_string(),
    ];
    let build = |bonds: &[DynIndex], outputs: &[DynIndex], offset: f64| {
        TreeTN::from_tensors(
            vec![
                IdxTensor::from_dense(
                    vec![
                        shared[0].clone(),
                        outputs[0].clone(),
                        bonds[0].clone(),
                        bonds[1].clone(),
                        bonds[2].clone(),
                    ],
                    (0..32).map(|i| offset + f64::from(i) / 10.0).collect(),
                )
                .unwrap(),
                IdxTensor::from_dense(
                    vec![shared[1].clone(), outputs[1].clone(), bonds[0].clone()],
                    (0..8).map(|i| offset + f64::from(i) / 7.0).collect(),
                )
                .unwrap(),
                IdxTensor::from_dense(
                    vec![shared[2].clone(), outputs[2].clone(), bonds[1].clone()],
                    (0..8).map(|i| offset + f64::from(i) / 6.0).collect(),
                )
                .unwrap(),
                IdxTensor::from_dense(
                    vec![shared[3].clone(), outputs[3].clone(), bonds[2].clone()],
                    (0..8).map(|i| offset + f64::from(i) / 5.0).collect(),
                )
                .unwrap(),
            ],
            names.clone(),
        )
        .unwrap()
    };
    (
        build(&bonds_a, &output_a, 1.0),
        build(&bonds_b, &output_b, 2.0),
    )
}

#[test]
fn src_preserves_scalar_only_subtrees_with_dimension_one_bridges() {
    let shared_leaf = DynIndex::new_dyn(2);
    let shared_root = DynIndex::new_dyn(2);
    let bond_a = DynIndex::new_dyn(2);
    let bond_b = DynIndex::new_dyn(2);
    let leaf_a =
        IdxTensor::from_dense(vec![shared_leaf.clone(), bond_a.clone()], vec![1.0; 4]).unwrap();
    let root_a = IdxTensor::from_dense(vec![bond_a, shared_root.clone()], vec![1.0; 4]).unwrap();
    let leaf_b = IdxTensor::from_dense(vec![shared_leaf, bond_b.clone()], vec![1.0; 4]).unwrap();
    let root_b = IdxTensor::from_dense(vec![bond_b, shared_root], vec![1.0; 4]).unwrap();
    let names = vec!["L".to_string(), "R".to_string()];
    let tn_a = TreeTN::from_tensors(vec![leaf_a, root_a], names.clone()).unwrap();
    let tn_b = TreeTN::from_tensors(vec![leaf_b, root_b], names).unwrap();

    let result = contract(
        &tn_a,
        &tn_b,
        &"R".to_string(),
        ContractionOptions::src()
            .with_max_bond_dim(2)
            .with_src_options(SrcOptions::fixed().with_final_svd(false)),
    )
    .unwrap();

    assert_eq!(result.node_count(), 2);
    assert_eq!(result.edge_count(), 1);
    assert!(result.external_indices().is_empty());
    let edge = result.graph.graph().edge_indices().next().unwrap();
    assert_eq!(result.bond_index(edge).unwrap().dim(), 1);
}

fn make_two_node_complex_pair() -> (TreeTN<IdxTensor, String>, TreeTN<IdxTensor, String>) {
    let shared = [DynIndex::new_dyn(2), DynIndex::new_dyn(2)];
    let output_a = [DynIndex::new_dyn(2), DynIndex::new_dyn(2)];
    let output_b = [DynIndex::new_dyn(2), DynIndex::new_dyn(2)];
    let bond_a = DynIndex::new_dyn(2);
    let bond_b = DynIndex::new_dyn(2);
    let values = |offset: f64| {
        (0..8)
            .map(|i| Complex64::new(offset + f64::from(i), 0.25 * f64::from(i)))
            .collect()
    };
    let tn_a = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(
                vec![shared[0].clone(), output_a[0].clone(), bond_a.clone()],
                values(1.0),
            )
            .unwrap(),
            IdxTensor::from_dense(
                vec![bond_a, shared[1].clone(), output_a[1].clone()],
                values(2.0),
            )
            .unwrap(),
        ],
        vec!["A".to_string(), "B".to_string()],
    )
    .unwrap();
    let tn_b = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(
                vec![shared[0].clone(), output_b[0].clone(), bond_b.clone()],
                values(3.0),
            )
            .unwrap(),
            IdxTensor::from_dense(
                vec![bond_b, shared[1].clone(), output_b[1].clone()],
                values(4.0),
            )
            .unwrap(),
        ],
        vec!["A".to_string(), "B".to_string()],
    )
    .unwrap();

    (tn_a, tn_b)
}

#[test]
fn zipup_complex_chain_matches_naive_without_truncation() {
    let (tn_a, tn_b) = make_two_node_complex_pair();
    let expected = tn_a.contract_naive(&tn_b).unwrap();
    let actual = tn_a
        .contract_zipup(
            &tn_b,
            &"B".to_string(),
            Some(SvdTruncationPolicy::new(0.0)),
            None,
        )
        .unwrap()
        .to_dense()
        .unwrap();
    assert!(actual.distance(&expected).unwrap() < 1e-9);
}

#[test]
fn src_complex_chain_matches_naive_when_probe_cap_is_full() {
    let (tn_a, tn_b) = make_two_node_complex_pair();
    let expected = tn_a.contract_naive(&tn_b).unwrap();
    let options = ContractionOptions::src()
        .with_max_bond_dim(4)
        .with_src_options(SrcOptions::fixed().with_seed(321).with_final_svd(false));
    let actual = contract(&tn_a, &tn_b, &"B".to_string(), options)
        .unwrap()
        .to_dense()
        .unwrap();

    assert!(actual.distance(&expected).unwrap() < 1e-8);
}

#[test]
fn zipup_mpo_mps_long_chain_stays_factorized() {
    let len = 16;
    let shared = (0..len).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let output = (0..len).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let bonds_a = (1..len).map(|_| DynIndex::new_dyn(1)).collect::<Vec<_>>();
    let bonds_b = (1..len).map(|_| DynIndex::new_dyn(1)).collect::<Vec<_>>();
    let names = (0..len).map(|i| format!("S{i}")).collect::<Vec<_>>();
    let mut tensors_a = Vec::with_capacity(len);
    let mut tensors_b = Vec::with_capacity(len);
    for i in 0..len {
        let mut inds_a = Vec::new();
        let mut inds_b = Vec::new();
        if i > 0 {
            inds_a.push(bonds_a[i - 1].clone());
            inds_b.push(bonds_b[i - 1].clone());
        }
        inds_a.extend([shared[i].clone(), output[i].clone()]);
        inds_b.push(shared[i].clone());
        if i + 1 < len {
            inds_a.push(bonds_a[i].clone());
            inds_b.push(bonds_b[i].clone());
        }
        let len_a = inds_a.iter().map(IndexLike::dim).product();
        let len_b = inds_b.iter().map(IndexLike::dim).product();
        tensors_a.push(IdxTensor::from_dense(inds_a, vec![1.0; len_a]).unwrap());
        tensors_b.push(IdxTensor::from_dense(inds_b, vec![1.0; len_b]).unwrap());
    }
    let tn_a = TreeTN::from_tensors(tensors_a, names.clone()).unwrap();
    let tn_b = TreeTN::from_tensors(tensors_b, names.clone()).unwrap();

    let result = tn_a
        .contract_zipup(
            &tn_b,
            names.last().unwrap(),
            Some(SvdTruncationPolicy::new(0.0)),
            Some(4),
        )
        .unwrap();
    assert_eq!(result.node_count(), len);
    assert_eq!(result.edge_count(), len - 1);
    assert!(result
        .graph
        .graph()
        .edge_indices()
        .all(|edge| result.bond_index(edge).unwrap().dim() <= 4));
    assert_eq!(
        result.canonical_region(),
        &[names[len - 1].clone()].into_iter().collect()
    );
    result.validate_ortho_consistency().unwrap();
}

#[test]
fn zipup_chain_moves_interior_center_after_endpoint_sweep() {
    let (tn_a, tn_b) = make_three_node_chain_pair();
    let result = tn_a
        .contract_zipup(
            &tn_b,
            &"B".to_string(),
            Some(SvdTruncationPolicy::new(0.0)),
            None,
        )
        .unwrap();
    assert_eq!(result.node_count(), 3);
    assert_eq!(result.edge_count(), 2);
    assert_eq!(
        result.canonical_region(),
        &["B".to_string()].into_iter().collect()
    );
    result.validate_ortho_consistency().unwrap();
}

#[test]
fn zipup_chain_obeys_cap_and_reports_truncation_error() {
    let (tn_a, tn_b) = make_three_node_chain_pair();
    let expected = tn_a.contract_naive(&tn_b).unwrap();
    let result = tn_a
        .contract_zipup(
            &tn_b,
            &"C".to_string(),
            Some(SvdTruncationPolicy::new(0.0)),
            Some(1),
        )
        .unwrap();
    assert!(result
        .graph
        .graph()
        .edge_indices()
        .all(|edge| result.bond_index(edge).unwrap().dim() <= 1));
    let error = result
        .to_dense()
        .unwrap()
        .sub(&expected)
        .unwrap()
        .maxabs()
        .unwrap();
    let relative_error = error / expected.maxabs().unwrap();
    assert!(
        (1e-8..0.1).contains(&relative_error),
        "capped relative residual is {relative_error}"
    );
}

#[test]
fn zipup_branched_tree_uses_existing_fallback() {
    let shared = (0..4).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let output_a = (0..4).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let output_b = (0..4).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let bonds_a = (0..3).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let bonds_b = (0..3).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let build = |bonds: &[DynIndex], outputs: &[DynIndex]| {
        TreeTN::from_tensors(
            vec![
                IdxTensor::from_dense(
                    vec![
                        bonds[0].clone(),
                        bonds[1].clone(),
                        bonds[2].clone(),
                        shared[0].clone(),
                        outputs[0].clone(),
                    ],
                    (1..=32).map(f64::from).collect(),
                )
                .unwrap(),
                IdxTensor::from_dense(
                    vec![bonds[0].clone(), shared[1].clone(), outputs[1].clone()],
                    (1..=8).map(|x| f64::from(x) / 2.0).collect(),
                )
                .unwrap(),
                IdxTensor::from_dense(
                    vec![bonds[1].clone(), shared[2].clone(), outputs[2].clone()],
                    (1..=8).map(|x| f64::from(x) / 3.0).collect(),
                )
                .unwrap(),
                IdxTensor::from_dense(
                    vec![bonds[2].clone(), shared[3].clone(), outputs[3].clone()],
                    (1..=8).map(|x| f64::from(x) / 4.0).collect(),
                )
                .unwrap(),
            ],
            vec![
                "A".to_string(),
                "B".to_string(),
                "C".to_string(),
                "D".to_string(),
            ],
        )
        .unwrap()
    };
    let tn_a = build(&bonds_a, &output_a);
    let tn_b = build(&bonds_b, &output_b);
    assert!(tn_a.chain_order(&"A".to_string()).is_none());
    let result = tn_a
        .contract_zipup(
            &tn_b,
            &"A".to_string(),
            Some(SvdTruncationPolicy::new(0.0)),
            None,
        )
        .unwrap();
    assert_eq!(result.node_count(), 4);
    assert_eq!(result.edge_count(), 3);
}

/// Reproduces gw-rs's `NBlock`/`Comb` quantics layouts: a chain topology
/// whose node-ID assignment does not follow the graph's path order, so the
/// lexicographically smallest node name ("A") is an interior node rather
/// than an endpoint. `preferred_contraction_center` must pick an actual
/// endpoint ("M", the smaller of the two: "M" and "Z") instead, so that
/// callers like `apply_linear_operator` land on SRC's fast chain path
/// (`chain.last() == center` in `src_tree.rs`) instead of silently falling
/// through to the more expensive general tree path on every call.
#[test]
fn preferred_contraction_center_picks_an_endpoint_even_when_its_name_does_not_sort_smallest() {
    let names = vec!["Z".to_string(), "A".to_string(), "M".to_string()];
    let bonds = (1..3).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let outputs = (0..3).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let tensors = (0..3)
        .map(|i| {
            let mut indices = Vec::new();
            if i > 0 {
                indices.push(bonds[i - 1].clone());
            }
            indices.push(outputs[i].clone());
            if i + 1 < 3 {
                indices.push(bonds[i].clone());
            }
            let size = indices.iter().map(IndexLike::dim).product();
            IdxTensor::from_dense(indices, (0..size).map(|j| (j + 1) as f64).collect()).unwrap()
        })
        .collect();
    let tn = TreeTN::<IdxTensor, String>::from_tensors(tensors, names).unwrap();

    // Sanity check the fixture actually reproduces the bug precondition:
    // "A" is the smallest name, but it is the chain's interior node, so
    // `chain_order`'s fast-path callers (which require `chain.last() ==
    // Some(center)`, e.g. `src_tree.rs`'s SRC dispatch) do NOT accept it as
    // a valid chain root, even though `chain_order` itself still returns
    // `Some` (it always succeeds on a path-graph topology, walking from one
    // endpoint to the other regardless of which node was requested).
    assert_ne!(
        tn.chain_order(&"A".to_string())
            .and_then(|chain| chain.last().cloned()),
        Some("A".to_string())
    );
    assert_eq!(
        tn.chain_order(&"M".to_string())
            .and_then(|chain| chain.last().cloned()),
        Some("M".to_string())
    );

    assert_eq!(
        tn.preferred_contraction_center(),
        Some("M".to_string()),
        "must pick the actual (lexicographically smaller) endpoint, not the \
         globally smallest node name"
    );
}

#[test]
fn zipup_single_node_with_surviving_output_matches_naive() {
    let shared = DynIndex::new_dyn(2);
    let output = DynIndex::new_dyn(2);
    let tn_a = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![shared.clone(), output], vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
        ],
        vec!["A".to_string()],
    )
    .unwrap();
    let tn_b = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(vec![shared], vec![2.0, 3.0]).unwrap()],
        vec!["A".to_string()],
    )
    .unwrap();
    let expected = tn_a.contract_naive(&tn_b).unwrap();
    let actual = tn_a
        .contract_zipup(
            &tn_b,
            &"A".to_string(),
            Some(SvdTruncationPolicy::new(0.0)),
            None,
        )
        .unwrap()
        .to_dense()
        .unwrap();
    assert_eq!(
        actual.to_vec::<f64>().unwrap(),
        expected.to_vec::<f64>().unwrap()
    );
}

#[test]
fn zipup_one_and_two_node_cases_are_correct() {
    let (two_node, _, _, _) = make_two_node_treetn();
    let two_expected = two_node.contract_naive(&two_node).unwrap();
    let two_actual = two_node
        .contract_zipup(
            &two_node,
            &"A".to_string(),
            Some(SvdTruncationPolicy::new(0.0)),
            None,
        )
        .unwrap()
        .to_dense()
        .unwrap();
    assert!(two_actual.distance(&two_expected).unwrap() < 1e-9);

    let site = DynIndex::new_dyn(2);
    let tensor = IdxTensor::from_dense(vec![site], vec![1.0, 2.0]).unwrap();
    let one_node = TreeTN::from_tensors(vec![tensor], vec!["A".to_string()]).unwrap();
    let one_expected = one_node.contract_naive(&one_node).unwrap();
    let one_actual = one_node
        .contract_zipup(
            &one_node,
            &"A".to_string(),
            Some(SvdTruncationPolicy::new(0.0)),
            None,
        )
        .unwrap()
        .to_dense()
        .unwrap();
    assert!(one_actual.distance(&one_expected).unwrap() < 1e-9);
}

#[test]
fn zipup_parent_bond_filter_keeps_same_id_primed_nonbond_index() {
    let site = DynIndex::new_dyn(2);
    let bond_a = DynIndex::new_dyn(2);
    let bond_b = DynIndex::new_dyn(2);
    let bond_a_prime = bond_a.prime();
    let indices = vec![
        site.clone(),
        bond_a.clone(),
        bond_a_prime.clone(),
        bond_b.clone(),
    ];

    let kept = indices_except_exact(&indices, &[bond_a, bond_b]);

    assert_eq!(kept, vec![site, bond_a_prime]);
}

#[test]
fn test_contract_naive_requires_dense_reference_limit() {
    let s = DynIndex::new_dyn(3);
    let t_a = IdxTensor::from_dense(vec![s.clone()], vec![1.0, 2.0, 3.0]).unwrap();
    let t_b = IdxTensor::from_dense(vec![s], vec![1.0, 1.0, 1.0]).unwrap();
    let tn_a = TreeTN::<IdxTensor, String>::from_tensors(vec![t_a], vec!["A".to_string()]).unwrap();
    let tn_b = TreeTN::<IdxTensor, String>::from_tensors(vec![t_b], vec!["A".to_string()]).unwrap();

    let err = contract(
        &tn_a,
        &tn_b,
        &"A".to_string(),
        ContractionOptions::new(ContractionMethod::Naive),
    )
    .unwrap_err();
    assert!(err.to_string().contains("explicit dense/reference limit"));
}

#[test]
fn test_contract_naive_dense_reference_limit_bounds_materialization() {
    let s = DynIndex::new_dyn(3);
    let t_a = IdxTensor::from_dense(vec![s.clone()], vec![1.0, 2.0, 3.0]).unwrap();
    let t_b = IdxTensor::from_dense(vec![s], vec![1.0, 1.0, 1.0]).unwrap();
    let tn_a = TreeTN::<IdxTensor, String>::from_tensors(vec![t_a], vec!["A".to_string()]).unwrap();
    let tn_b = TreeTN::<IdxTensor, String>::from_tensors(vec![t_b], vec!["A".to_string()]).unwrap();

    let err = contract(
        &tn_a,
        &tn_b,
        &"A".to_string(),
        ContractionOptions::new(ContractionMethod::Naive)
            .with_dense_reference_budget(DenseElementBudget::new(2)),
    )
    .unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("3 elements") && msg.contains("exceeding limit 2"),
        "expected actual and limit in message, got: {msg}"
    );

    let result = contract(
        &tn_a,
        &tn_b,
        &"A".to_string(),
        ContractionOptions::new(ContractionMethod::Naive)
            .with_dense_reference_budget(DenseElementBudget::new(3)),
    )
    .unwrap();
    assert_eq!(result.node_count(), 1);
}

#[test]
fn test_naive_contraction_honors_truncation_options() {
    // `tn_a` has a rank-2 A-B cut with singular weights (1, 1e-6); `tn_b` is an
    // all-ones network, so the contracted result keeps that rank-2 cut.
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let a0 = DynIndex::new_dyn(2);
    let a1 = DynIndex::new_dyn(2);
    let b0 = DynIndex::new_dyn(2);
    let b1 = DynIndex::new_dyn(2);
    let bond_a = DynIndex::new_dyn(2);
    let bond_b = DynIndex::new_dyn(2);

    // A[s0, a0, bond] = delta(s0 == a0 == bond)
    let mut data_a = vec![0.0; 8];
    for k in 0..2 {
        data_a[k + 2 * k + 4 * k] = 1.0;
    }
    // B[bond, s1, a1] = weight[a1] * delta(bond == s1 == a1)
    let mut data_b = vec![0.0; 8];
    for (a1_value, weight) in [1.0_f64, 1e-6].into_iter().enumerate() {
        data_b[a1_value + 2 * a1_value + 4 * a1_value] = weight;
    }

    let tn_a = TreeTN::<IdxTensor, String>::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0.clone(), a0, bond_a.clone()], data_a).unwrap(),
            IdxTensor::from_dense(vec![bond_a, s1.clone(), a1], data_b).unwrap(),
        ],
        vec!["A".to_string(), "B".to_string()],
    )
    .unwrap();
    let tn_b = TreeTN::<IdxTensor, String>::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0, b0, bond_b.clone()], vec![1.0; 8]).unwrap(),
            IdxTensor::from_dense(vec![bond_b, s1, b1], vec![1.0; 8]).unwrap(),
        ],
        vec!["A".to_string(), "B".to_string()],
    )
    .unwrap();

    let bond_dims = |result: &TreeTN<IdxTensor, String>| {
        result
            .graph
            .graph()
            .edge_indices()
            .map(|edge| result.bond_index(edge).unwrap().dim())
            .collect::<Vec<_>>()
    };
    let naive_options =
        || ContractionOptions::new(ContractionMethod::Naive).with_dense_reference_limit(64);

    // Without truncation both singular values survive.
    let untruncated = contract(&tn_a, &tn_b, &"A".to_string(), naive_options()).unwrap();
    assert_eq!(bond_dims(&untruncated), vec![2]);

    // `max_bond_dim` caps the decomposition and must no longer be ignored.
    let capped = contract(
        &tn_a,
        &tn_b,
        &"A".to_string(),
        naive_options().with_max_bond_dim(1),
    )
    .unwrap();
    assert_eq!(bond_dims(&capped), vec![1]);

    // A relative cutoff above the discarded singular value truncates it too.
    let cutoff = contract(
        &tn_a,
        &tn_b,
        &"A".to_string(),
        naive_options().with_svd_policy(SvdTruncationPolicy::new(1e-3)),
    )
    .unwrap();
    assert_eq!(bond_dims(&cutoff), vec![1]);

    // `qr_rtol` is QR-specific: reject it instead of silently ignoring it.
    let error = contract(
        &tn_a,
        &tn_b,
        &"A".to_string(),
        naive_options().with_qr_rtol(1e-8),
    )
    .unwrap_err();
    assert!(error.to_string().contains("does not accept qr_rtol"));
}

#[test]
fn test_naive_contraction_validates_options_before_the_scalar_shortcut() {
    /// Renders an error together with its full source chain.
    fn chain(error: &dyn std::error::Error) -> String {
        let mut text = error.to_string();
        let mut source = error.source();
        while let Some(inner) = source {
            text.push_str(" | ");
            text.push_str(&inner.to_string());
            source = inner.source();
        }
        text
    }

    // Single-site, shared index -> rank-0 result, which returns early.
    let s = DynIndex::new_dyn(3);
    let tn_a = TreeTN::<IdxTensor, String>::from_tensors(
        vec![IdxTensor::from_dense(vec![s.clone()], vec![1.0, 2.0, 3.0]).unwrap()],
        vec!["A".to_string()],
    )
    .unwrap();
    let tn_b = TreeTN::<IdxTensor, String>::from_tensors(
        vec![IdxTensor::from_dense(vec![s], vec![1.0, 1.0, 1.0]).unwrap()],
        vec!["A".to_string()],
    )
    .unwrap();

    // Direct callers must see the same validation as the `contract` dispatcher,
    // and the typed source must survive for callers that report error chains.
    let zero_cap =
        contract_naive_to_treetn(&tn_a, &tn_b, &"A".to_string(), Some(0), None, None).unwrap_err();
    assert!(chain(&zero_cap).contains("max_bond_dim must be at least 1"));

    let bad_threshold = contract_naive_to_treetn(
        &tn_a,
        &tn_b,
        &"A".to_string(),
        None,
        Some(SvdTruncationPolicy::new(f64::NAN)),
        None,
    )
    .unwrap_err();
    assert!(chain(&bad_threshold).contains("finite and non-negative"));

    let qr = contract_naive_to_treetn(&tn_a, &tn_b, &"A".to_string(), None, None, Some(1e-8))
        .unwrap_err();
    assert!(qr.to_string().contains("does not accept qr_rtol"));
}

#[test]
fn test_find_common_indices() {
    let s0 = DynIndex::new_dyn(2);
    let bond = DynIndex::new_dyn(3);
    let s1 = DynIndex::new_dyn(4);

    let t_a = IdxTensor::from_dense(vec![s0.clone(), bond.clone()], vec![1.0; 6]).unwrap();
    let t_b = IdxTensor::from_dense(vec![bond.clone(), s1.clone()], vec![1.0; 12]).unwrap();

    let common = find_common_indices(&t_a, &t_b);
    assert_eq!(common.len(), 1);
    assert_eq!(*common[0].id(), *bond.id());
}

#[test]
fn test_find_common_indices_no_common() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(3);

    let t_a = IdxTensor::from_dense(vec![s0.clone()], vec![1.0, 2.0]).unwrap();
    let t_b = IdxTensor::from_dense(vec![s1.clone()], vec![1.0, 2.0, 3.0]).unwrap();

    let common = find_common_indices(&t_a, &t_b);
    assert_eq!(common.len(), 0);
}

/// Regression test for #352: naive contraction fails when result is rank 0 (scalar).
#[test]
fn test_naive_contraction_scalar_result() {
    // Two single-site TreeTNs that share an index → contraction produces a scalar
    let s = DynIndex::new_dyn(3);

    let t_a = IdxTensor::from_dense(vec![s.clone()], vec![1.0, 2.0, 3.0]).unwrap();
    let t_b = IdxTensor::from_dense(vec![s.clone()], vec![1.0, 1.0, 1.0]).unwrap();

    let tn_a = TreeTN::<IdxTensor, String>::from_tensors(vec![t_a], vec!["A".to_string()]).unwrap();
    let tn_b = TreeTN::<IdxTensor, String>::from_tensors(vec![t_b], vec!["A".to_string()]).unwrap();

    // Naive contraction: inner product = 1+2+3 = 6
    let result =
        contract_naive_to_treetn(&tn_a, &tn_b, &"A".to_string(), None, None, None).unwrap();

    assert_eq!(result.node_count(), 1);
    let dense = result.contract_to_tensor().unwrap();
    let val = dense.sum().unwrap().real();
    assert!(
        (val - 6.0).abs() < 1e-10,
        "scalar contraction expected 6.0, got {}",
        val
    );
}

fn cpu_context() -> tensor4all_tensorbackend::ExecutionContext {
    tensor4all_tensorbackend::ExecutionContext::Cpu(std::sync::Arc::new(
        tensor4all_tensorbackend::CpuExecutionContext::from_backend(
            tensor4all_tensorbackend::CpuBackend::with_threads(1).unwrap(),
        ),
    ))
}

/// Two random chains of `n` nodes with bonds `chi`, sharing one summed leg per node and each with one free leg;
/// `build` makes each tensor from its indices and column-major values.
fn make_random_chain_pair_with(
    n: usize,
    chi: usize,
    seed: u64,
    build: &impl Fn(Vec<DynIndex>, Vec<f64>) -> IdxTensor,
) -> (TreeTN<IdxTensor, usize>, TreeTN<IdxTensor, usize>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let shared: Vec<DynIndex> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let mut chain = || {
        let bonds: Vec<DynIndex> = (1..n).map(|_| DynIndex::new_dyn(chi)).collect();
        let tensors = (0..n)
            .map(|i| {
                let mut indices = vec![shared[i].clone(), DynIndex::new_dyn(2)];
                if i > 0 {
                    indices.push(bonds[i - 1].clone());
                }
                if i + 1 < n {
                    indices.push(bonds[i].clone());
                }
                let len = indices.iter().map(IndexLike::dim).product::<usize>();
                let values = (0..len)
                    .map(|_| rng.random_range(-1.0_f64..1.0_f64))
                    .collect();
                build(indices, values)
            })
            .collect();
        TreeTN::<IdxTensor, usize>::from_tensors(tensors, (0..n).collect()).unwrap()
    };
    (chain(), chain())
}

fn make_random_chain_pair(
    n: usize,
    chi: usize,
    seed: u64,
) -> (TreeTN<IdxTensor, usize>, TreeTN<IdxTensor, usize>) {
    make_random_chain_pair_with(n, chi, seed, &|indices, values| {
        IdxTensor::from_dense(indices, values).unwrap()
    })
}

fn all_bonds_at_most(tn: &TreeTN<IdxTensor, usize>, cap: usize) -> bool {
    tn.link_dims().into_iter().all(|d| d <= cap)
}

#[test]
fn test_contract_fit_honors_initial_max_bond_dim() {
    let (a, b) = make_random_chain_pair(4, 3, 7);
    let center = 3usize;
    let fit = || ContractionOptions::fit().with_svd_policy(SvdTruncationPolicy::new(1e-12));

    // zero sweeps return the start: the full zip-up exceeds bond 1, the capped start does not
    let full_start = contract(&a, &b, &center, fit().with_nfullsweeps(0)).unwrap();
    assert!(!all_bonds_at_most(&full_start, 1));
    let capped_start = contract(
        &a,
        &b,
        &center,
        fit().with_nfullsweeps(0).with_initial_max_bond_dim(1),
    )
    .unwrap();
    assert!(all_bonds_at_most(&capped_start, 1));

    // with a tolerance, two sweeps from the rank-1 start recover the exact product
    let exact = a.contract_naive(&b).unwrap();
    let fitted = contract(
        &a,
        &b,
        &center,
        fit().with_nfullsweeps(2).with_initial_max_bond_dim(1),
    )
    .unwrap()
    .to_dense()
    .unwrap();
    let error = exact.distance(&fitted).unwrap();
    assert!(error <= 1e-10, "relative error {error:e}");

    // the zip-up method ignores the option
    let zipup = contract(
        &a,
        &b,
        &center,
        ContractionOptions::zipup().with_initial_max_bond_dim(1),
    )
    .unwrap();
    assert!(!all_bonds_at_most(&zipup, 1));
}

#[test]
fn test_fit_start_cap_is_bounded_by_max_bond_dim_and_kept_without_truncation() {
    let (a, b) = make_random_chain_pair(4, 3, 9);
    let center = 3usize;
    // the start cap never exceeds max_bond_dim
    let start = contract(
        &a,
        &b,
        &center,
        ContractionOptions::fit()
            .with_nfullsweeps(0)
            .with_max_bond_dim(1)
            .with_initial_max_bond_dim(2),
    )
    .unwrap();
    assert!(all_bonds_at_most(&start, 1));
    // without svd_policy or max_bond_dim, the sweeps keep the start's bond dimensions
    let kept = contract(
        &a,
        &b,
        &center,
        ContractionOptions::fit()
            .with_nfullsweeps(2)
            .with_initial_max_bond_dim(1),
    )
    .unwrap();
    assert!(all_bonds_at_most(&kept, 1));
}

#[test]
fn test_initial_max_bond_dim_on_direct_and_context_entries() {
    let (a, b) = make_random_chain_pair(3, 3, 11);
    let center = 2usize;
    let start = crate::treetn::contract_fit(
        &a,
        &b,
        &center,
        FitContractionOptions::new(0).with_initial_max_bond_dim(1),
    )
    .unwrap();
    assert!(all_bonds_at_most(&start, 1));
    let err = crate::treetn::contract_fit(
        &a,
        &b,
        &center,
        FitContractionOptions::new(1).with_initial_max_bond_dim(0),
    )
    .unwrap_err();
    assert!(format!("{err:#}").contains("initial_max_bond_dim"));

    let context = cpu_context();
    let (a, b) = make_random_chain_pair_with(3, 3, 11, &|indices, values| {
        IdxTensor::from_dense_in(&context, indices, values).unwrap()
    });
    let start = crate::treetn::contract_fit_in(
        &a,
        &b,
        &center,
        FitContractionOptions::new(0).with_initial_max_bond_dim(1),
        &context,
    )
    .unwrap();
    assert!(all_bonds_at_most(&start, 1));
    let start = contract_in(
        &a,
        &b,
        &center,
        ContractionOptions::fit()
            .with_nfullsweeps(0)
            .with_initial_max_bond_dim(1),
        &context,
    )
    .unwrap();
    assert!(all_bonds_at_most(&start, 1));
    let err = contract_in(
        &a,
        &b,
        &center,
        ContractionOptions::fit().with_initial_max_bond_dim(0),
        &context,
    )
    .unwrap_err();
    assert!(format!("{err:#}").contains("initial_max_bond_dim"));
}

#[test]
fn test_every_entry_rejects_zero_initial_max_bond_dim() {
    let (a, b) = make_random_chain_pair(2, 2, 1);
    let center = 1usize;
    let err = contract(
        &a,
        &b,
        &center,
        ContractionOptions::fit().with_initial_max_bond_dim(0),
    )
    .unwrap_err();
    assert!(format!("{err:#}").contains("initial_max_bond_dim"));

    let src = || {
        ContractionOptions::src()
            .with_max_bond_dim(4)
            .with_initial_max_bond_dim(0)
    };
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    let err = contract_src_with_rng(&a, &b, &center, src(), &mut rng).unwrap_err();
    assert!(format!("{err:#}").contains("initial_max_bond_dim"));

    let context = cpu_context();
    let (a, b) = make_random_chain_pair_with(2, 2, 1, &|indices, values| {
        IdxTensor::from_dense_in(&context, indices, values).unwrap()
    });
    let err = contract_src_with_rng_in(&a, &b, &center, src(), &mut rng, &context).unwrap_err();
    assert!(format!("{err:#}").contains("initial_max_bond_dim"));
}
mod exact_qr;

mod canonical_metadata;
