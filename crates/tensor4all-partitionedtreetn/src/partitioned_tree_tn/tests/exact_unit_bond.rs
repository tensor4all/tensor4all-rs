//! Exact local patch pairs retain their bonds when already within `max_bond_dim`,
//! and truncate single contributions when `max_bond_dim` is exceeded.

use super::*;
use num_complex::Complex64;
use tensor4all_core::{SvdTruncationPolicy, TensorContractionLike, TensorElement};
use tensor4all_treetn::contraction::{self, ContractionMethod};

fn partition(data: TreeTN<IdxTensor, usize>) -> PartitionedTreeTN {
    PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(data).unwrap()).unwrap()
}

fn truncating(method: ContractionMethod) -> ContractionOptions {
    ContractionOptions {
        method,
        max_bond_dim: Some(1),
        svd_policy: Some(SvdTruncationPolicy::new(0.25)),
        ..Default::default()
    }
}

fn assert_dense(actual: &TreeTN<IdxTensor, usize>, expected: &IdxTensor) {
    let error = actual
        .to_dense()
        .unwrap()
        .sub(expected)
        .unwrap()
        .maxabs()
        .unwrap();
    assert!(error < 1e-11, "dense max absolute error: {error:e}");
}

fn local_pair<T: TensorElement>(value: impl Fn(f64) -> T) {
    // A branched tree also tests a bondless R=1 network through the same path.
    for nodes in [1, 4] {
        let inputs: Vec<_> = (0..nodes).map(|_| DynIndex::new_dyn(2)).collect();
        // Same logical IDs at different prime levels must remain output legs.
        let outputs: Vec<_> = inputs.iter().map(DynIndex::prime).collect();
        let state_bonds: Vec<_> = (1..nodes).map(|_| DynIndex::new_dyn(2)).collect();
        let op_bonds: Vec<_> = (1..nodes).map(|_| DynIndex::new_dyn(1)).collect();
        let state_tensors = (0..nodes)
            .map(|node| {
                let mut indices = vec![inputs[node].clone()];
                if node == 0 {
                    indices.extend(state_bonds.iter().cloned());
                } else {
                    indices.push(state_bonds[node - 1].clone());
                }
                let len: usize = indices.iter().map(|i| i.dim).product();
                let data = (0..len)
                    .map(|i| value((i + node + 1) as f64 / 7.0))
                    .collect();
                IdxTensor::from_dense(indices, data).unwrap()
            })
            .collect();
        let state = TreeTN::from_tensors(state_tensors, (0..nodes).collect()).unwrap();
        // Local signs, a general dense map, and a singular one-hot map. No
        // identity/unitarity/invertibility assumption is valid for this set.
        for local in [
            [1.0, 0.0, 0.0, -1.0],
            [1.0, 2.0, 3.0, 4.0],
            [0.0, 1.0, 0.0, 0.0],
        ] {
            let op_tensors = (0..nodes)
                .map(|node| {
                    let mut indices = vec![inputs[node].clone(), outputs[node].clone()];
                    if node == 0 {
                        indices.extend(op_bonds.iter().cloned());
                    } else {
                        indices.push(op_bonds[node - 1].clone());
                    }
                    IdxTensor::from_dense(indices, local.into_iter().map(&value).collect()).unwrap()
                })
                .collect();
            let operator = TreeTN::from_tensors(op_tensors, (0..nodes).collect()).unwrap();
            let expected = state
                .to_dense()
                .unwrap()
                .contract_pair(&operator.to_dense().unwrap())
                .unwrap();
            let left = partition(state.clone());
            let right = partition(operator);
            if nodes > 1 {
                // Standalone subdomain contraction keeps its previous policy;
                // only the ordinary partition pair loop selects exact pairs.
                let compressed = left
                    .values()
                    .next()
                    .unwrap()
                    .contract(
                        right.values().next().unwrap(),
                        &0,
                        truncating(ContractionMethod::Zipup),
                    )
                    .unwrap()
                    .unwrap();
                assert_eq!(compressed.max_bond_dim(), 1);
            }
            for method in [
                ContractionMethod::Zipup,
                ContractionMethod::Fit,
                ContractionMethod::Src,
            ] {
                for (a, b) in [(&left, &right), (&right, &left)] {
                    for selected in [false, true] {
                        let exact_opts = ContractionOptions {
                            max_bond_dim: Some(2),
                            ..truncating(method)
                        };
                        let result = if selected {
                            a.contract_selected(b, &0, exact_opts, &[Projector::new()])
                        } else {
                            a.contract(b, &0, exact_opts)
                        }
                        .unwrap();
                        let patch = result.get(&Projector::new()).unwrap();
                        assert_eq!(patch.data().link_dims(), vec![2; nodes - 1]);
                        assert!(patch.data().canonical_region().is_empty());
                        assert_dense(patch.data(), &expected);
                    }
                }
            }
        }
    }
}

#[test]
fn exact_unit_bond_arbitrary_local_tensors_real_and_complex() {
    local_pair(|x| x);
    local_pair(|x| Complex64::new(x, 0.2 * x));
}

#[test]
fn exact_unit_bond_three_leg_copy_tensor() {
    let shared = DynIndex::new_dyn(2);
    let out = shared.prime();
    let extra = DynIndex::new_dyn(2);
    let site = DynIndex::new_dyn(2);
    let bond = DynIndex::new_dyn(2);
    let unit = DynIndex::new_dyn(1);
    let state = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![shared.clone(), bond.clone()], vec![1.0, 2.0, 3.0, 5.0])
                .unwrap(),
            IdxTensor::from_dense(vec![bond, site], vec![2.0, 1.0, 4.0, 3.0]).unwrap(),
        ],
        vec![0, 1],
    )
    .unwrap();
    let copy = IdxTensor::from_diag(vec![shared, out, extra], vec![2.0, -3.0]).unwrap();
    assert!(copy.is_diag());
    let op = TreeTN::from_tensors(
        vec![
            copy.contract_pair(&IdxTensor::from_dense(vec![unit.clone()], vec![1.0]).unwrap())
                .unwrap(),
            IdxTensor::from_dense(vec![unit], vec![1.0]).unwrap(),
        ],
        vec![0, 1],
    )
    .unwrap();
    let expected = state
        .to_dense()
        .unwrap()
        .contract_pair(&op.to_dense().unwrap())
        .unwrap();
    let exact_opts = ContractionOptions {
        max_bond_dim: Some(2),
        ..truncating(ContractionMethod::Zipup)
    };
    let result = partition(state)
        .contract(&partition(op), &0, exact_opts)
        .unwrap();
    let patch = result.get(&Projector::new()).unwrap();
    assert_eq!(patch.data().link_dims(), vec![2]);
    assert_dense(patch.data(), &expected);
}

#[test]
fn exact_unit_bond_pairs_sum_exactly_then_truncate_once() {
    let row = DynIndex::new_dyn(2);
    let mid = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);
    let y = DynIndex::new_dyn(2);
    let bond = DynIndex::new_dyn(2);
    let unit = DynIndex::new_dyn(1);
    let state = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(
                vec![row.clone(), mid.clone(), x, bond.clone()],
                vec![
                    1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 4.0, 3.0, 0.0, 1.0, 2.0, 4.0, 3.0, 2.0, 1.0, 0.0,
                ],
            )
            .unwrap(),
            IdxTensor::from_dense(vec![bond, y], vec![1.0, 0.0, 0.0, 1.0]).unwrap(),
        ],
        vec![0, 1],
    )
    .unwrap();
    let left = PartitionedTreeTN::from_subdomains(
        [(0, 0), (0, 1), (1, 0)]
            .into_iter()
            .map(|(r, m)| {
                SubDomainTreeTN::new(
                    state.clone(),
                    Projector::from_pairs([(row.clone(), r), (mid.clone(), m)]).unwrap(),
                )
                .unwrap()
            })
            .collect(),
    )
    .unwrap();
    let right = partition(
        TreeTN::from_tensors(
            vec![
                IdxTensor::from_dense(vec![mid, unit.clone()], vec![1.0, -0.5]).unwrap(),
                IdxTensor::from_dense(vec![unit], vec![1.0]).unwrap(),
            ],
            vec![0, 1],
        )
        .unwrap(),
    );
    let options = truncating(ContractionMethod::Zipup);
    let pairs = left
        .contract_pairs(&right, &0, &options, None, &Default::default())
        .unwrap();
    assert_eq!(pairs.len(), 3);
    for (a, b, c) in &pairs {
        assert_eq!(c.data().link_dims(), vec![2]);
        let expected = a
            .data()
            .to_dense()
            .unwrap()
            .contract_pair(&b.data().to_dense().unwrap())
            .unwrap();
        assert_dense(c.data(), &expected);
    }
    let keys: Vec<_> = (0..2)
        .map(|r| Projector::from_pairs([(row.clone(), r)]).unwrap())
        .collect();
    for engine in [SumEngine::Binary, SumEngine::Nary] {
        for selected in [false, true] {
            let opts = PartitionedContractionOptions {
                group_sum: crate::GroupSum::Exact(engine),
                ..options.clone().into()
            };
            let result = if selected {
                left.contract_selected(&right, &0, opts, &keys)
            } else {
                left.contract(&right, &0, opts)
            }
            .unwrap();
            let terms: Vec<_> = pairs
                .iter()
                .filter(|(_, _, c)| c.projector() == &keys[0])
                .map(|(_, _, c)| c)
                .collect();
            let mut expected = SubDomainTreeTN::exact_sum_checked(&terms, engine).unwrap();
            expected
                .truncate(&0, truncation_options_from_contraction(&options))
                .unwrap();
            let summed = result.get(&keys[0]).unwrap();
            assert_eq!(summed.max_bond_dim(), 1);
            assert_dense(summed.data(), &expected.data().to_dense().unwrap());
            let single = result.get(&keys[1]).unwrap();
            assert_eq!(single.max_bond_dim(), 1);
            let mut exact = pairs
                .iter()
                .find(|(_, _, c)| c.projector() == &keys[1])
                .unwrap()
                .2
                .clone();
            exact
                .truncate(&0, truncation_options_from_contraction(&options))
                .unwrap();
            assert_dense(single.data(), &exact.data().to_dense().unwrap());
        }
    }
}

#[test]
fn exact_unit_bond_does_not_bypass_nonunit_pairs_or_option_validation() {
    let product = BlockProduct::new(None, 1.0);
    let options = truncating(ContractionMethod::Zipup);
    let pairs = product
        .a
        .contract_pairs(&product.b, &0, &options, None, &Default::default())
        .unwrap();
    assert_eq!(pairs.len(), BRANCHES.pow(3));
    for (a, b, c) in pairs {
        assert!(a.max_bond_dim() > 1 && b.max_bond_dim() > 1);
        let expected = contraction::contract(a.data(), b.data(), &0, options.clone()).unwrap();
        assert_eq!(c.data().link_dims(), expected.link_dims());
        assert_eq!(c.max_bond_dim(), 1);
        assert_dense(c.data(), &expected.to_dense().unwrap());
    }
    let site = DynIndex::new_dyn(2);
    let single = partition(
        TreeTN::from_tensors(
            vec![IdxTensor::from_dense(vec![site], vec![1.0, 2.0]).unwrap()],
            vec![0],
        )
        .unwrap(),
    );
    for options in [
        ContractionOptions {
            max_bond_dim: Some(0),
            ..Default::default()
        },
        truncating(ContractionMethod::Naive),
    ] {
        assert!(matches!(
            single.contract(&single, &0, options),
            Err(PartitionedTreeTNError::InvalidOptions { .. })
        ));
    }
}

#[test]
fn exact_unit_bond_validates_method_specific_options_before_shortcuts() {
    let site = DynIndex::new_dyn(2);
    let single = partition(
        TreeTN::from_tensors(
            vec![IdxTensor::from_dense(vec![site], vec![1.0, 2.0]).unwrap()],
            vec![0],
        )
        .unwrap(),
    );
    let invalid = [
        ContractionOptions {
            initial_max_bond_dim: Some(0),
            ..Default::default()
        },
        ContractionOptions {
            factorize_alg: tensor4all_core::FactorizeAlg::RSVD,
            ..Default::default()
        },
        ContractionOptions {
            method: ContractionMethod::Src,
            ..Default::default()
        },
    ];
    for options in invalid {
        assert!(matches!(
            options.validate(),
            Err(tensor4all_treetn::TreeTNOperationError::InvalidConfiguration { .. })
        ));
        for selected in [false, true] {
            let result = if selected {
                // Even no selected outputs must reject invalid options.
                single.contract_selected(&single, &0, options.clone(), &[])
            } else {
                single.contract(&single, &0, options.clone())
            };
            assert!(matches!(
                result,
                Err(PartitionedTreeTNError::TreeTN {
                    source: tensor4all_treetn::TreeTNOperationError::InvalidConfiguration { .. }
                })
            ));
        }
    }
}

fn mixed_scalar_branch(
    summed: bool,
) -> (
    PartitionedTreeTN,
    PartitionedTreeTN,
    Vec<(Projector, IdxTensor)>,
) {
    let mid = DynIndex::new_dyn(2);
    let row = DynIndex::new_dyn(2);
    let shared = DynIndex::new_dyn(2);
    let shared_x = DynIndex::new_dyn(2);
    let shared_y = DynIndex::new_dyn(2);
    let x = DynIndex::new_dyn(2);
    let y = DynIndex::new_dyn(2);
    let build = |sites: Vec<Vec<DynIndex>>, rank: usize, offset: f64| {
        let bonds: Vec<_> = (0..3).map(|_| DynIndex::new_dyn(rank)).collect();
        let tensors = sites
            .into_iter()
            .enumerate()
            .map(|(node, mut indices)| {
                if node == 0 {
                    indices.extend(bonds.iter().cloned());
                } else {
                    indices.push(bonds[node - 1].clone());
                }
                let len = indices.iter().map(|i| i.dim).product();
                let values: Vec<_> = (0..len)
                    .map(|i| (i as f64 + offset + node as f64).cos())
                    .collect();
                IdxTensor::from_dense(indices, values).unwrap()
            })
            .collect();
        TreeTN::from_tensors(tensors, vec![0, 1, 2, 3]).unwrap()
    };
    let left_tree = build(
        vec![
            vec![mid.clone()],
            vec![shared.clone()],
            vec![x, shared_x.clone()],
            vec![y, shared_y.clone()],
        ],
        2,
        0.2,
    );
    let left_dense = left_tree.to_dense().unwrap();
    let left = partition(left_tree);
    let mut patches = Vec::new();
    let mut reference = Vec::new();
    for r in 0..2 {
        let key = Projector::from_pairs([(row.clone(), r)]).unwrap();
        let mut expected: Option<IdxTensor> = None;
        for m in 0..2 {
            if !summed && r != m {
                continue;
            }
            let tree = build(
                vec![
                    vec![mid.clone(), row.clone()],
                    vec![shared.clone()],
                    vec![shared_x.clone()],
                    vec![shared_y.clone()],
                ],
                m + 1,
                0.4 + m as f64,
            );
            let patch = SubDomainTreeTN::new(
                tree,
                Projector::from_pairs([(row.clone(), r), (mid.clone(), m)]).unwrap(),
            )
            .unwrap();
            let dense = left_dense
                .contract_pair(&patch.data().to_dense().unwrap())
                .unwrap();
            expected = Some(match expected {
                Some(previous) => previous.add(&dense).unwrap(),
                None => dense,
            });
            patches.push(patch);
        }
        reference.push((key, expected.unwrap()));
    }
    (
        left,
        PartitionedTreeTN::from_subdomains(patches).unwrap(),
        reference,
    )
}

#[test]
fn exact_unit_bond_mixed_pairs_reconcile_scalar_branches_in_every_output() {
    for summed in [false, true] {
        let (left, right, reference) = mixed_scalar_branch(summed);
        let wanted: Vec<_> = reference.iter().map(|(key, _)| key.clone()).collect();
        for method in [
            ContractionMethod::Zipup,
            ContractionMethod::Fit,
            ContractionMethod::Src,
        ] {
            let options = ContractionOptions::new(method)
                .with_max_bond_dim(8)
                .with_svd_policy(SvdTruncationPolicy::new(0.0));
            let pairs = left
                .contract_pairs(&right, &0, &options, None, &Default::default())
                .unwrap();
            assert_eq!(pairs.len(), if summed { 4 } else { 2 });
            let mut exact_count = 0;
            let mut compressed_count = 0;
            for (a, b, c) in pairs {
                if b.max_bond_dim() == 1 {
                    exact_count += 1;
                    assert!(c.data().link_dims().iter().all(|&dim| dim == 2));
                    let reference = a
                        .data()
                        .to_dense()
                        .unwrap()
                        .contract_pair(&b.data().to_dense().unwrap())
                        .unwrap();
                    assert_dense(c.data(), &reference);
                } else {
                    compressed_count += 1;
                    let reference =
                        contraction::contract(a.data(), b.data(), &0, options.clone()).unwrap();
                    assert_eq!(c.data().node_names(), reference.node_names());
                    assert_dense(c.data(), &reference.to_dense().unwrap());
                }
            }
            assert_eq!(exact_count, if summed { 2 } else { 1 });
            assert_eq!(compressed_count, exact_count);
            for selected in [false, true] {
                let result = if selected {
                    left.contract_selected(&right, &0, options.clone(), &wanted)
                } else {
                    left.contract(&right, &0, options.clone())
                }
                .unwrap();
                assert_eq!(result.len(), 2);
                for (key, expected) in &reference {
                    let patch = result.get(key).unwrap();
                    assert_eq!(
                        patch.data().node_count(),
                        if method == ContractionMethod::Zipup {
                            3
                        } else {
                            4
                        }
                    );
                    assert_eq!(
                        patch.data().node_index(&1).is_none(),
                        method == ContractionMethod::Zipup
                    );
                    assert_dense(patch.data(), expected);
                }
            }
        }
    }
}

#[test]
fn exact_unit_bond_valid_compatible_empty_selection_does_not_contract_a_pair() {
    let site = DynIndex::new_dyn(2);
    let single = partition(
        TreeTN::from_tensors(
            vec![IdxTensor::from_dense(vec![site], vec![1.0, 2.0]).unwrap()],
            vec![0],
        )
        .unwrap(),
    );
    let (result, attempts) =
        count_pairs(|| single.contract_selected(&single, &0, ContractionOptions::default(), &[]));
    assert!(result.unwrap().is_empty());
    assert_eq!(attempts, 0);
    let (result, attempts) =
        count_pairs(|| single.contract_selected(&single, &1, ContractionOptions::default(), &[]));
    assert!(matches!(result, Err(PartitionedTreeTNError::InvalidCenter)));
    assert_eq!(attempts, 0);
}

#[test]
fn single_unit_bond_contribution_truncates_when_max_bond_dim_exceeded() {
    let s0 = DynIndex::new_dyn(4);
    let s1 = DynIndex::new_dyn(4);
    let s0_out = s0.prime();
    let s1_out = s1.prime();
    let bond = DynIndex::new_dyn(4);
    let unit = DynIndex::new_dyn(1);

    // State with bond dim 4 (> cap = 2).
    let state = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(
                vec![s0.clone(), bond.clone()],
                (0..16).map(|i| ((i + 1) as f64).sin()).collect(),
            )
            .unwrap(),
            IdxTensor::from_dense(
                vec![bond, s1.clone()],
                (0..16).map(|i| ((i + 3) as f64).cos()).collect(),
            )
            .unwrap(),
        ],
        vec![0, 1],
    )
    .unwrap();

    // Unit-bond operator (max_bond_dim == 1).
    let op_data: Vec<f64> = (0..16)
        .map(|i| if i % 5 == 0 { 1.0 } else { 0.1 * (i as f64) })
        .collect();
    let op = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0, s0_out, unit.clone()], op_data.clone()).unwrap(),
            IdxTensor::from_dense(vec![s1, s1_out, unit], op_data).unwrap(),
        ],
        vec![0, 1],
    )
    .unwrap();

    let left = partition(state);
    let right = partition(op);
    let key = Projector::new();
    let wanted = vec![key.clone()];

    let cap = 2;
    let options = ContractionOptions::new(ContractionMethod::Zipup)
        .with_max_bond_dim(cap)
        .with_svd_policy(SvdTruncationPolicy::new(1e-12));

    // Independently truncated exact reference.
    let mut expected_truncated = left
        .contract(
            &right,
            &0,
            ContractionOptions::new(ContractionMethod::Zipup),
        )
        .unwrap()
        .get(&key)
        .unwrap()
        .clone();
    expected_truncated
        .truncate(&0, truncation_options_from_contraction(&options))
        .unwrap();
    let expected_dense = expected_truncated.data().to_dense().unwrap();

    let res_contract = left.contract(&right, &0, options.clone()).unwrap();
    let patch_contract = res_contract.get(&key).unwrap();
    assert!(
        patch_contract.max_bond_dim() <= cap,
        "contract: expected max_bond_dim <= {cap}, got {}",
        patch_contract.max_bond_dim()
    );
    assert_dense(patch_contract.data(), &expected_dense);

    let res_selected = left
        .contract_selected(&right, &0, options.clone(), &wanted)
        .unwrap();
    let patch_selected = res_selected.get(&key).unwrap();
    assert!(
        patch_selected.max_bond_dim() <= cap,
        "contract_selected: expected max_bond_dim <= {cap}, got {}",
        patch_selected.max_bond_dim()
    );
    assert_dense(patch_selected.data(), &expected_dense);

    // Already-bounded unit-bond contraction (cap >= D_in) stays exact without SVD.
    let bounded_options = ContractionOptions::new(ContractionMethod::Zipup)
        .with_max_bond_dim(4)
        .with_svd_policy(SvdTruncationPolicy::new(0.25));
    let res_bounded = left.contract(&right, &0, bounded_options).unwrap();
    let patch_bounded = res_bounded.get(&key).unwrap();
    assert_eq!(patch_bounded.max_bond_dim(), 4);
    assert!(patch_bounded.data().canonical_region().is_empty());

    // max_bond_dim: None also stays exact without SVD.
    let unbounded_options = ContractionOptions::new(ContractionMethod::Zipup)
        .with_svd_policy(SvdTruncationPolicy::new(0.25));
    let res_unbounded = left.contract(&right, &0, unbounded_options).unwrap();
    let patch_unbounded = res_unbounded.get(&key).unwrap();
    assert_eq!(patch_unbounded.max_bond_dim(), 4);
    assert!(patch_unbounded.data().canonical_region().is_empty());
}

#[test]
fn single_unit_bond_implicit_identity_contribution_truncates_touched_edge_when_cap_exceeded() {
    // 4-node chain 0 - 1 - 2 - 3. State has bond dim 4 on (0,1), (1,2), (2,3).
    // Operator has unit bonds (max_bond_dim == 1), explicit on nodes 0 and 1,
    // and implicit-identity on nodes 2 and 3.
    let s0 = DynIndex::new_dyn(4);
    let s1 = DynIndex::new_dyn(4);
    let s2 = DynIndex::new_dyn(4);
    let s3 = DynIndex::new_dyn(4);
    let s0_out = s0.prime();
    let s1_out = s1.prime();
    let b01 = DynIndex::new_dyn(4);
    let b12 = DynIndex::new_dyn(4);
    let b23 = DynIndex::new_dyn(4);
    let u01 = DynIndex::new_dyn(1);
    let u12 = DynIndex::new_dyn(1);
    let u23 = DynIndex::new_dyn(1);

    let state = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(
                vec![s0.clone(), b01.clone()],
                (0..16).map(|i| ((i + 1) as f64).sin()).collect(),
            )
            .unwrap(),
            IdxTensor::from_dense(
                vec![b01, s1.clone(), b12.clone()],
                (0..64).map(|i| ((i + 2) as f64).cos()).collect(),
            )
            .unwrap(),
            IdxTensor::from_dense(
                vec![b12, s2, b23.clone()],
                (0..64).map(|i| ((i + 5) as f64).sin()).collect(),
            )
            .unwrap(),
            IdxTensor::from_dense(
                vec![b23, s3],
                (0..16).map(|i| ((i + 7) as f64).cos()).collect(),
            )
            .unwrap(),
        ],
        vec![0, 1, 2, 3],
    )
    .unwrap();

    let op_data: Vec<f64> = (0..16)
        .map(|i| if i % 5 == 0 { 1.0 } else { 0.1 * (i as f64) })
        .collect();
    let op_tree = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0, s0_out.clone(), u01.clone()], op_data.clone()).unwrap(),
            IdxTensor::from_dense(vec![u01, s1, s1_out, u12.clone()], op_data).unwrap(),
            IdxTensor::from_dense(vec![u12, u23.clone()], vec![1.0]).unwrap(),
            IdxTensor::from_dense(vec![u23], vec![1.0]).unwrap(),
        ],
        vec![0, 1, 2, 3],
    )
    .unwrap();

    let left = partition(state);
    let proj = Projector::from_pairs([(s0_out.clone(), 0)]).unwrap();
    let right_patch =
        SubDomainTreeTN::with_implicit_identity_nodes(op_tree, proj.clone(), [2usize, 3usize])
            .unwrap();
    let right = PartitionedTreeTN::from_subdomain(right_patch).unwrap();
    let key = proj;
    let cap = 2;
    let options = ContractionOptions::new(ContractionMethod::Zipup)
        .with_max_bond_dim(cap)
        .with_svd_policy(SvdTruncationPolicy::new(1e-12));

    let res = left.contract(&right, &0, options.clone()).unwrap();
    let patch = res.get(&key).unwrap();
    assert!(
        patch.data().canonical_region().is_empty(),
        "masked output patch must have empty canonical_region after re-masking"
    );
    let node0 = patch
        .data()
        .tensor(patch.data().node_index(&0).unwrap())
        .unwrap();
    let node0_vals = node0.to_vec::<f64>().unwrap();
    let s0_axis = node0
        .indices()
        .iter()
        .position(|idx| idx == &s0_out)
        .unwrap();
    let s0_dim = node0.indices()[s0_axis].dim;
    let stride: usize = node0.indices()[..s0_axis].iter().map(|i| i.dim).product();
    for (flat, &val) in node0_vals.iter().enumerate() {
        let coord = (flat / stride) % s0_dim;
        if coord != 0 {
            assert_eq!(
                val, 0.0,
                "off-projector entry at coord {coord} must be exact 0.0, got {val}"
            );
        }
    }
    let touched_edge = patch.data().edge_between(&0, &1).unwrap();
    let touched_dim = patch.data().bond_index(touched_edge).unwrap().dim;
    assert!(
        touched_dim <= cap,
        "touched edge (0,1) must be truncated to <= {cap}, got {touched_dim}"
    );
    // Untouched edge (2,3) must remain at dim 4.
    let untouched_edge = patch.data().edge_between(&2, &3).unwrap();
    let untouched_dim = patch.data().bond_index(untouched_edge).unwrap().dim;
    assert_eq!(
        untouched_dim, 4,
        "untouched edge (2,3) must stay at 4, got {untouched_dim}"
    );
    // Compare against an independently truncated exact reference (with cap=2 on (0,1) only,
    // which is what standalone SubDomainTreeTN::contract produces).
    let ref_patch = left
        .get(&Projector::new())
        .unwrap()
        .contract(right.get(&key).unwrap(), &0, options.clone())
        .unwrap()
        .unwrap();
    assert_dense(patch.data(), &ref_patch.data().to_dense().unwrap());

    // Multi-contribution check: `contract_pairs` must NOT pre-truncate unit-bond
    // implicit-identity pairs before group summation.
    let pairs = left
        .contract_pairs(&right, &0, &options, None, &Default::default())
        .unwrap();
    assert_eq!(pairs.len(), 1);
    let raw_touched_edge = pairs[0].2.data().edge_between(&0, &1).unwrap();
    assert_eq!(
        pairs[0].2.data().bond_index(raw_touched_edge).unwrap().dim,
        4,
        "contract_pairs must keep unit-bond implicit-identity pair exact before group sum"
    );

    // Case (c): d_touched (2) <= cap (3) < d_untouched (4) must stay zero-SVD.
    let s0b = DynIndex::new_dyn(2);
    let s1b = DynIndex::new_dyn(2);
    let s2b = DynIndex::new_dyn(4);
    let s0b_out = s0b.prime();
    let s1b_out = s1b.prime();
    let b01_small = DynIndex::new_dyn(2);
    let b12_large = DynIndex::new_dyn(4);
    let u01b = DynIndex::new_dyn(1);
    let u12b = DynIndex::new_dyn(1);
    let state_b = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(
                vec![s0b.clone(), b01_small.clone()],
                vec![1.0, 2.0, 3.0, 5.0],
            )
            .unwrap(),
            IdxTensor::from_dense(
                vec![b01_small, s1b.clone(), b12_large.clone()],
                (0..16).map(|i| ((i + 1) as f64).cos()).collect(),
            )
            .unwrap(),
            IdxTensor::from_dense(
                vec![b12_large, s2b],
                (0..16).map(|i| ((i + 3) as f64).sin()).collect(),
            )
            .unwrap(),
        ],
        vec![0, 1, 2],
    )
    .unwrap();
    let op_b = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0b, s0b_out, u01b.clone()], vec![1.0, 0.2, -0.3, 1.0])
                .unwrap(),
            IdxTensor::from_dense(
                vec![u01b, s1b, s1b_out, u12b.clone()],
                vec![1.0, -0.1, 0.4, 1.0],
            )
            .unwrap(),
            IdxTensor::from_dense(vec![u12b], vec![1.0]).unwrap(),
        ],
        vec![0, 1, 2],
    )
    .unwrap();
    let left_b = partition(state_b);
    let right_b = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::with_implicit_identity_nodes(op_b, Projector::new(), [2usize]).unwrap(),
    )
    .unwrap();
    let opts_b = ContractionOptions::new(ContractionMethod::Zipup)
        .with_max_bond_dim(3)
        .with_svd_policy(SvdTruncationPolicy::new(0.25));
    let res_b = left_b.contract(&right_b, &0, opts_b).unwrap();
    let patch_b = res_b.get(&Projector::new()).unwrap();
    assert!(
        patch_b.data().canonical_region().is_empty(),
        "d_touched <= cap < d_untouched must stay zero-SVD"
    );
    let e01 = patch_b.data().edge_between(&0, &1).unwrap();
    let e12 = patch_b.data().edge_between(&1, &2).unwrap();
    assert_eq!(patch_b.data().bond_index(e01).unwrap().dim, 2);
    assert_eq!(patch_b.data().bond_index(e12).unwrap().dim, 4);
}
