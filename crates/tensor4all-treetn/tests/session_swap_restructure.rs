//! Explicit-session `swap_site_indices_on_session`, `restructure_to_on_session`,
//! and `LinearOperator::restructure_to_on_session`.
//!
//! Every concrete-frontend route must run entirely on the supplied session:
//! a worker thread holding its own session must complete while another thread
//! holds the process-global default backend.

use std::collections::{HashMap, HashSet};
use std::sync::mpsc;
use std::time::Duration;

use tensor4all_core::{DynIndex, FactorizeOptions, IdxTensor, SvdTruncationPolicy};
use tensor4all_tensorbackend::{explicit::Session, with_default_backend, CpuBackend};
use tensor4all_treetn::{
    IndexMapping, LinearOperator, RestructureOptions, SiteIndexNetwork, SplitOptions, SwapOptions,
    TreeTN, TreeTopology, TruncationOptions,
};

fn four_site_chain() -> (TreeTN<IdxTensor, String>, [DynIndex; 4]) {
    let sites = [
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
    ];
    let values: Vec<f64> = (0..16)
        .map(|i| ((i * 11 + 5) % 13) as f64 / 6.0 - 0.9)
        .collect();
    let dense = IdxTensor::from_dense(sites.to_vec(), values).expect("dense 4-site tensor");
    let topology = TreeTopology::new(
        [
            ("n0".to_string(), vec![sites[0].clone()]),
            ("n1".to_string(), vec![sites[1].clone()]),
            ("n2".to_string(), vec![sites[2].clone()]),
            ("n3".to_string(), vec![sites[3].clone()]),
        ]
        .into(),
        vec![
            ("n0".to_string(), "n1".to_string()),
            ("n1".to_string(), "n2".to_string()),
            ("n2".to_string(), "n3".to_string()),
        ],
    );
    let tn = tensor4all_treetn::factorize_tensor_to_treetn_with(
        &dense,
        &topology,
        FactorizeOptions::qr(),
        &"n0".to_string(),
    )
    .expect("factorize 4-site chain");
    (tn, sites)
}

fn two_node_groups_of_two() -> (TreeTN<IdxTensor, String>, [DynIndex; 4]) {
    let sites = [
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
    ];
    let values: Vec<f64> = (0..16)
        .map(|i| ((i * 7 + 1) % 17) as f64 / 8.0 - 1.0)
        .collect();
    let dense = IdxTensor::from_dense(sites.to_vec(), values).expect("dense 4-site tensor");
    let topology = TreeTopology::new(
        [
            ("L".to_string(), vec![sites[0].clone(), sites[1].clone()]),
            ("R".to_string(), vec![sites[2].clone(), sites[3].clone()]),
        ]
        .into(),
        vec![("L".to_string(), "R".to_string())],
    );
    let tn = tensor4all_treetn::factorize_tensor_to_treetn_with(
        &dense,
        &topology,
        FactorizeOptions::qr(),
        &"L".to_string(),
    )
    .expect("factorize 2-node grouped chain");
    (tn, sites)
}

fn run_while_global_held<R, F>(label: &str, f: F) -> R
where
    R: Send + 'static,
    F: FnOnce(&mut Session<'_>) -> R + Send + 'static,
{
    with_default_backend(|_global| {
        let (done_tx, done_rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let mut backend = CpuBackend::with_threads(1).expect("create local CpuBackend");
            let mut session = Session::new(backend.engine_mut());
            let out = f(&mut session);
            done_tx.send(out).expect("send worker result");
        });
        let result = done_rx
            .recv_timeout(Duration::from_secs(15))
            .unwrap_or_else(|_| panic!("{label} blocked on the process-global backend"));
        worker.join().expect("join worker thread");
        result
    })
}

#[test]
fn swap_site_indices_on_session_matches_eager_and_never_enters_global_backend() {
    let (tn, sites) = four_site_chain();

    // Reverse all four sites across the chain.
    let mut target = HashMap::new();
    target.insert(sites[0].clone(), "n3".to_string());
    target.insert(sites[1].clone(), "n2".to_string());
    target.insert(sites[2].clone(), "n1".to_string());
    target.insert(sites[3].clone(), "n0".to_string());

    let opts = SwapOptions {
        max_bond_dim: Some(4),
        svd_policy: Some(SvdTruncationPolicy::new(1e-14)),
    };

    let mut eager = tn.clone();
    eager
        .swap_site_indices(&target, &opts)
        .expect("eager swap_site_indices");
    let expected = eager.contract_to_tensor().expect("eager dense");

    let target_clone = target.clone();
    let opts_clone = opts.clone();
    let swapped = run_while_global_held("swap_site_indices_on_session", move |session| {
        let mut working = tn;
        working
            .swap_site_indices_on_session(&target_clone, &opts_clone, session)
            .expect("swap_site_indices_on_session");
        working
    });

    assert!(swapped.is_canonicalized());
    for (site, expected_node) in &target {
        assert_eq!(
            swapped.site_index_network().find_node_by_index(site),
            Some(expected_node)
        );
    }
    let actual = swapped.contract_to_tensor().expect("session dense");
    assert!(
        actual.distance(&expected).expect("distance") < 1e-12,
        "swap_site_indices_on_session diverged from eager"
    );
}

#[test]
fn swap_site_indices_on_session_handles_empty_side_without_global_backend() {
    let (tn, sites) = four_site_chain();

    // Move s0 onto n1, leaving n0 site-free (empty-side factorization path).
    let mut target = HashMap::new();
    target.insert(sites[0].clone(), "n1".to_string());

    let mut eager = tn.clone();
    eager
        .swap_site_indices(&target, &SwapOptions::default())
        .expect("eager empty-side swap");
    let expected = eager.contract_to_tensor().expect("eager dense");

    let target_clone = target.clone();
    let swapped =
        run_while_global_held("swap_site_indices_on_session empty-side", move |session| {
            let mut working = tn;
            working
                .swap_site_indices_on_session(&target_clone, &SwapOptions::default(), session)
                .expect("swap_site_indices_on_session empty-side");
            working
        });

    assert_eq!(
        swapped.site_index_network().find_node_by_index(&sites[0]),
        Some(&"n1".to_string())
    );
    let actual = swapped.contract_to_tensor().expect("session dense");
    assert!(actual.distance(&expected).expect("distance") < 1e-12);
}

#[test]
fn restructure_to_on_session_covers_all_plans_without_global_backend() {
    // 1. FuseOnly: 4-node chain -> 2-node chain
    {
        let (tn, sites) = four_site_chain();
        let mut target = SiteIndexNetwork::new();
        target
            .add_node(
                "A".to_string(),
                HashSet::from([sites[0].clone(), sites[1].clone()]),
            )
            .unwrap();
        target
            .add_node(
                "B".to_string(),
                HashSet::from([sites[2].clone(), sites[3].clone()]),
            )
            .unwrap();
        target.add_edge(&"A".to_string(), &"B".to_string()).unwrap();

        let opts = RestructureOptions {
            final_truncation: Some(TruncationOptions::default().with_max_bond_dim(4)),
            ..RestructureOptions::default()
        };
        let expected = tn
            .restructure_to(&target, &opts)
            .expect("eager FuseOnly")
            .contract_to_tensor()
            .unwrap();

        let target_clone = target.clone();
        let opts_clone = opts.clone();
        let actual = run_while_global_held("restructure_to_on_session FuseOnly", move |session| {
            tn.restructure_to_on_session(&target_clone, &opts_clone, session)
                .expect("session FuseOnly")
        });
        assert!(
            actual
                .contract_to_tensor()
                .unwrap()
                .distance(&expected)
                .unwrap()
                < 1e-12
        );
    }

    // 2. SplitOnly (with final_sweep): 2-node grouped chain -> 4-node chain
    {
        let (tn, sites) = two_node_groups_of_two();
        let mut target = SiteIndexNetwork::new();
        for (i, s) in sites.iter().enumerate() {
            target
                .add_node(format!("s{i}"), HashSet::from([s.clone()]))
                .unwrap();
        }
        target
            .add_edge(&"s0".to_string(), &"s1".to_string())
            .unwrap();
        target
            .add_edge(&"s1".to_string(), &"s2".to_string())
            .unwrap();
        target
            .add_edge(&"s2".to_string(), &"s3".to_string())
            .unwrap();

        let mut split = SplitOptions::default();
        split.final_sweep = true;
        let opts = RestructureOptions {
            split,
            ..RestructureOptions::default()
        };
        let expected = tn
            .restructure_to(&target, &opts)
            .expect("eager SplitOnly")
            .contract_to_tensor()
            .unwrap();

        let target_clone = target.clone();
        let opts_clone = opts.clone();
        let actual = run_while_global_held("restructure_to_on_session SplitOnly", move |session| {
            tn.restructure_to_on_session(&target_clone, &opts_clone, session)
                .expect("session SplitOnly")
        });
        assert!(
            actual
                .contract_to_tensor()
                .unwrap()
                .distance(&expected)
                .unwrap()
                < 1e-12
        );
    }

    // 3. SwapOnly: 4-node chain -> 4-node chain with interleaved sites
    {
        let (tn, sites) = four_site_chain();
        let mut target = SiteIndexNetwork::new();
        target
            .add_node("t0".to_string(), HashSet::from([sites[0].clone()]))
            .unwrap();
        target
            .add_node("t1".to_string(), HashSet::from([sites[2].clone()]))
            .unwrap();
        target
            .add_node("t2".to_string(), HashSet::from([sites[1].clone()]))
            .unwrap();
        target
            .add_node("t3".to_string(), HashSet::from([sites[3].clone()]))
            .unwrap();
        target
            .add_edge(&"t0".to_string(), &"t1".to_string())
            .unwrap();
        target
            .add_edge(&"t1".to_string(), &"t2".to_string())
            .unwrap();
        target
            .add_edge(&"t2".to_string(), &"t3".to_string())
            .unwrap();

        let opts = RestructureOptions::default();
        let expected = tn
            .restructure_to(&target, &opts)
            .expect("eager SwapOnly")
            .contract_to_tensor()
            .unwrap();

        let target_clone = target.clone();
        let actual = run_while_global_held("restructure_to_on_session SwapOnly", move |session| {
            tn.restructure_to_on_session(&target_clone, &RestructureOptions::default(), session)
                .expect("session SwapOnly")
        });
        assert!(
            actual
                .contract_to_tensor()
                .unwrap()
                .distance(&expected)
                .unwrap()
                < 1e-12
        );
    }

    // 4. SwapThenFuse: 4-node chain -> 2-node chain with non-contiguous groups {s0, s2} -- {s1, s3}
    {
        let (tn, sites) = four_site_chain();
        let mut target = SiteIndexNetwork::new();
        target
            .add_node(
                "even".to_string(),
                HashSet::from([sites[0].clone(), sites[2].clone()]),
            )
            .unwrap();
        target
            .add_node(
                "odd".to_string(),
                HashSet::from([sites[1].clone(), sites[3].clone()]),
            )
            .unwrap();
        target
            .add_edge(&"even".to_string(), &"odd".to_string())
            .unwrap();

        let opts = RestructureOptions::default();
        let expected = tn
            .restructure_to(&target, &opts)
            .expect("eager SwapThenFuse")
            .contract_to_tensor()
            .unwrap();

        let target_clone = target.clone();
        let actual =
            run_while_global_held("restructure_to_on_session SwapThenFuse", move |session| {
                tn.restructure_to_on_session(&target_clone, &RestructureOptions::default(), session)
                    .expect("session SwapThenFuse")
            });
        assert!(
            actual
                .contract_to_tensor()
                .unwrap()
                .distance(&expected)
                .unwrap()
                < 1e-12
        );
    }

    // 5. SplitThenFuse: {s0, s1} -- {s2, s3} -> {s0} -- {s1, s2} -- {s3}
    {
        let (tn, sites) = two_node_groups_of_two();
        let mut target = SiteIndexNetwork::new();
        target
            .add_node("left".to_string(), HashSet::from([sites[0].clone()]))
            .unwrap();
        target
            .add_node(
                "mid".to_string(),
                HashSet::from([sites[1].clone(), sites[2].clone()]),
            )
            .unwrap();
        target
            .add_node("right".to_string(), HashSet::from([sites[3].clone()]))
            .unwrap();
        target
            .add_edge(&"left".to_string(), &"mid".to_string())
            .unwrap();
        target
            .add_edge(&"mid".to_string(), &"right".to_string())
            .unwrap();

        let opts = RestructureOptions::default();
        let expected = tn
            .restructure_to(&target, &opts)
            .expect("eager SplitThenFuse")
            .contract_to_tensor()
            .unwrap();

        let target_clone = target.clone();
        let actual =
            run_while_global_held("restructure_to_on_session SplitThenFuse", move |session| {
                tn.restructure_to_on_session(&target_clone, &RestructureOptions::default(), session)
                    .expect("session SplitThenFuse")
            });
        assert!(
            actual
                .contract_to_tensor()
                .unwrap()
                .distance(&expected)
                .unwrap()
                < 1e-12
        );
    }
}

#[test]
fn linear_operator_restructure_to_on_session_matches_eager_without_global_backend() {
    let x_true = DynIndex::new_dyn(2);
    let y_true = DynIndex::new_dyn(2);
    let x_in = DynIndex::new_dyn(2);
    let y_in = DynIndex::new_dyn(2);
    let x_out = DynIndex::new_dyn(2);
    let y_out = DynIndex::new_dyn(2);
    let bond = DynIndex::new_dyn(2);

    let tx = IdxTensor::from_dense(
        vec![x_out.clone(), x_in.clone(), bond.clone()],
        vec![1.0, 0.2, -0.3, 0.8, 0.1, 0.5, 0.4, -0.2],
    )
    .unwrap();
    let ty = IdxTensor::from_dense(
        vec![bond, y_out.clone(), y_in.clone()],
        vec![0.7, -0.1, 0.3, 0.9, -0.4, 0.6, 0.2, 0.5],
    )
    .unwrap();
    let mpo = TreeTN::from_tensors(vec![tx, ty], vec!["x".to_string(), "y".to_string()]).unwrap();

    let mut input = HashMap::new();
    input.insert(
        "x".to_string(),
        IndexMapping {
            true_index: x_true,
            internal_index: x_in.clone(),
        },
    );
    input.insert(
        "y".to_string(),
        IndexMapping {
            true_index: y_true,
            internal_index: y_in.clone(),
        },
    );
    let mut output = HashMap::new();
    output.insert(
        "x".to_string(),
        IndexMapping {
            true_index: DynIndex::new_dyn(2),
            internal_index: x_out.clone(),
        },
    );
    output.insert(
        "y".to_string(),
        IndexMapping {
            true_index: DynIndex::new_dyn(2),
            internal_index: y_out.clone(),
        },
    );
    let op = LinearOperator::new(mpo, input, output).unwrap();

    let mut target = SiteIndexNetwork::new();
    target
        .add_node("left".to_string(), HashSet::from([y_out, y_in]))
        .unwrap();
    target
        .add_node("right".to_string(), HashSet::from([x_out, x_in]))
        .unwrap();
    target
        .add_edge(&"left".to_string(), &"right".to_string())
        .unwrap();

    let eager = op
        .restructure_to(&target, &RestructureOptions::default())
        .expect("eager LinearOperator::restructure_to");
    let expected = eager.mpo().contract_to_tensor().unwrap();

    let target_clone = target.clone();
    let actual = run_while_global_held(
        "LinearOperator::restructure_to_on_session",
        move |session| {
            op.restructure_to_on_session(&target_clone, &RestructureOptions::default(), session)
                .expect("session LinearOperator::restructure_to_on_session")
        },
    );

    assert!(actual.get_input_mapping(&"left".to_string()).is_some());
    assert!(actual.get_input_mapping(&"right".to_string()).is_some());
    assert!(actual.get_output_mapping(&"left".to_string()).is_some());
    assert!(actual.get_output_mapping(&"right".to_string()).is_some());
    assert!(
        actual
            .mpo()
            .contract_to_tensor()
            .unwrap()
            .distance(&expected)
            .unwrap()
            < 1e-12
    );
}

#[test]
fn swap_and_restructure_on_session_support_structured_and_refuse_ad_tracked_tensors() {
    let mut backend = CpuBackend::with_threads(1).unwrap();
    let mut session = Session::new(backend.engine_mut());

    // Helper that verifies both `swap_site_indices_on_session` and
    // `restructure_to_on_session` reject a network containing a non-admitted tensor.
    let assert_rejected = |label: &str,
                           t0: IdxTensor,
                           t1: IdxTensor,
                           s0: DynIndex,
                           s1: DynIndex,
                           session: &mut Session<'_>| {
        let tn =
            TreeTN::from_tensors(vec![t0, t1], vec!["A".to_string(), "B".to_string()]).unwrap();

        let mut swap_target = HashMap::new();
        swap_target.insert(s0.clone(), "B".to_string());
        swap_target.insert(s1.clone(), "A".to_string());
        let mut swap_tn = tn.clone();
        assert!(
            swap_tn
                .swap_site_indices_on_session(&swap_target, &SwapOptions::default(), session)
                .is_err(),
            "swap_site_indices_on_session must reject {label} tensors"
        );

        let mut fuse_target = SiteIndexNetwork::new();
        fuse_target
            .add_node("AB".to_string(), HashSet::from([s0, s1]))
            .unwrap();
        assert!(
            tn.restructure_to_on_session(&fuse_target, &RestructureOptions::default(), session)
                .is_err(),
            "restructure_to_on_session must reject {label} tensors"
        );
    };

    let assert_supported = |label: &str,
                            t0: IdxTensor,
                            t1: IdxTensor,
                            s0: DynIndex,
                            s1: DynIndex,
                            session: &mut Session<'_>| {
        let tn =
            TreeTN::from_tensors(vec![t0, t1], vec!["A".to_string(), "B".to_string()]).unwrap();
        let expected = tn.contract_to_tensor().unwrap();

        let mut swap_target = HashMap::new();
        swap_target.insert(s0.clone(), "B".to_string());
        swap_target.insert(s1.clone(), "A".to_string());
        let mut swapped = tn.clone();
        swapped
            .swap_site_indices_on_session(&swap_target, &SwapOptions::default(), session)
            .unwrap_or_else(|error| panic!("{label}: swap failed: {error}"));
        let distance = swapped
            .contract_to_tensor()
            .unwrap()
            .distance(&expected)
            .unwrap();
        assert!(distance < 1e-12, "{label}: swap distance {distance}");

        let mut fuse_target = SiteIndexNetwork::new();
        fuse_target
            .add_node("AB".to_string(), HashSet::from([s0, s1]))
            .unwrap();
        let fused = tn
            .restructure_to_on_session(&fuse_target, &RestructureOptions::default(), session)
            .unwrap_or_else(|error| panic!("{label}: restructure failed: {error}"));
        let distance = fused
            .contract_to_tensor()
            .unwrap()
            .distance(&expected)
            .unwrap();
        assert!(distance < 1e-12, "{label}: restructure distance {distance}");
    };

    // 1. AD-tracked tensor
    {
        let s0 = DynIndex::new_dyn(2);
        let s1 = DynIndex::new_dyn(2);
        let bond = DynIndex::new_dyn(2);
        let t0 = IdxTensor::from_dense(vec![s0.clone(), bond.clone()], vec![1.0, 0.2, -0.3, 0.9])
            .unwrap()
            .enable_grad()
            .unwrap();
        let t1 = IdxTensor::from_dense(vec![bond, s1.clone()], vec![0.5, -0.4, 0.7, 0.8]).unwrap();
        assert_rejected("AD-tracked", t0, t1, s0, s1, &mut session);
    }

    // 2. Diagonal tensor
    {
        let s0 = DynIndex::new_dyn(2);
        let s1 = DynIndex::new_dyn(2);
        let bond = DynIndex::new_dyn(2);
        let t0 = IdxTensor::from_diag(vec![s0.clone(), bond.clone()], vec![1.0_f64, 2.0]).unwrap();
        let t1 = IdxTensor::from_dense(vec![bond, s1.clone()], vec![0.5, -0.4, 0.7, 0.8]).unwrap();
        assert_supported("diagonal", t0, t1, s0, s1, &mut session);
    }

    // 3. Structured tensor whose payload is not uniform. A uniform one is a
    //    scaled Kronecker delta, which the session sweep contracts as an
    //    exact identity (see the next test).
    {
        let s0 = DynIndex::new_dyn(2);
        let s1 = DynIndex::new_dyn(2);
        let bond = DynIndex::new_dyn(2);
        let t0 = IdxTensor::from_structured(
            vec![s0.clone(), bond.clone()],
            vec![1.0_f64, -3.0],
            vec![2],
            vec![1],
            vec![0, 0],
        )
        .unwrap();
        let t1 = IdxTensor::from_dense(vec![bond, s1.clone()], vec![0.5, -0.4, 0.7, 0.8]).unwrap();
        assert_supported("non-uniform structured", t0, t1, s0, s1, &mut session);
    }

    // 4. A unit compact identity next to an AD-tracked tensor. The identity is
    //    absorbed through a session contraction, so the tracked neighbour is
    //    still refused (a two-node fuse runs no factorization afterwards).
    {
        let s0 = DynIndex::new_dyn(2);
        let s1 = DynIndex::new_dyn(2);
        let bond = DynIndex::new_dyn(2);
        let t0 = IdxTensor::from_structured(
            vec![s0.clone(), bond.clone()],
            vec![1.0_f64; 2],
            vec![2],
            vec![1],
            vec![0, 0],
        )
        .unwrap();
        let t1 = IdxTensor::from_dense(vec![bond, s1.clone()], vec![0.5, -0.4, 0.7, 0.8])
            .unwrap()
            .enable_grad()
            .unwrap();
        assert_rejected("identity next to AD-tracked", t0, t1, s0, s1, &mut session);
    }
}

#[test]
fn swap_and_restructure_on_session_contract_uniform_structured_factors_as_identities() {
    // A compact identity, plain or scaled, is a scaled Kronecker delta: the
    // session sweep and fuse contract it as an exact identity instead of
    // refusing it, so the result still represents the same tensor.
    for scale in [1.0_f64, -2.5] {
        let mut backend = CpuBackend::with_threads(1).unwrap();
        let mut session = Session::new(backend.engine_mut());
        let s0 = DynIndex::new_dyn(2);
        let s1 = DynIndex::new_dyn(2);
        let bond = DynIndex::new_dyn(2);
        let t0 = IdxTensor::from_structured(
            vec![s0.clone(), bond.clone()],
            vec![scale; 2],
            vec![2],
            vec![1],
            vec![0, 0],
        )
        .unwrap();
        let t1 = IdxTensor::from_dense(vec![bond, s1.clone()], vec![0.5, -0.4, 0.7, 0.8]).unwrap();
        let tn =
            TreeTN::from_tensors(vec![t0, t1], vec!["A".to_string(), "B".to_string()]).unwrap();
        let expected = tn.contract_to_tensor().unwrap();

        let mut swap_target = HashMap::new();
        swap_target.insert(s0.clone(), "B".to_string());
        swap_target.insert(s1.clone(), "A".to_string());
        let mut swapped = tn.clone();
        swapped
            .swap_site_indices_on_session(&swap_target, &SwapOptions::default(), &mut session)
            .unwrap_or_else(|error| panic!("scale {scale}: swap failed: {error}"));
        let a = swapped.node_index(&"A".to_string()).unwrap();
        let b = swapped.node_index(&"B".to_string()).unwrap();
        assert!(swapped.tensor(a).unwrap().indices().contains(&s1));
        assert!(swapped.tensor(b).unwrap().indices().contains(&s0));
        let distance = swapped
            .contract_to_tensor()
            .unwrap()
            .distance(&expected)
            .unwrap();
        assert!(distance < 1e-12, "scale {scale}: distance {distance}");

        let mut fuse_target = SiteIndexNetwork::new();
        fuse_target
            .add_node("AB".to_string(), HashSet::from([s0.clone(), s1.clone()]))
            .unwrap();
        let fused = tn
            .restructure_to_on_session(&fuse_target, &RestructureOptions::default(), &mut session)
            .unwrap_or_else(|error| panic!("scale {scale}: restructure failed: {error}"));
        assert_eq!(fused.node_count(), 1);
        let distance = fused
            .contract_to_tensor()
            .unwrap()
            .distance(&expected)
            .unwrap();
        assert!(distance < 1e-12, "scale {scale}: fused distance {distance}");
    }
}

fn assert_has_typed_error_source<E: std::error::Error + 'static>(
    label: &str,
    err: &tensor4all_treetn::TreeTNOperationError,
) {
    assert!(
        matches!(
            err,
            tensor4all_treetn::TreeTNOperationError::Operation { .. }
        ),
        "{label}: expected TreeTNOperationError::Operation, got {err:?}"
    );
    let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(err);
    let mut found = false;
    while let Some(source) = cur {
        if source.downcast_ref::<E>().is_some() {
            found = true;
            break;
        }
        cur = source.source();
    }
    assert!(
        found,
        "{label}: expected {} in Error::source() chain, got {err:?}",
        std::any::type_name::<E>()
    );
}

#[test]
fn swap_and_restructure_on_session_preserve_idx_tensor_error_source_chain() {
    let mut backend = CpuBackend::with_threads(1).unwrap();
    let mut session = Session::new(backend.engine_mut());

    // 1. AD-tracked: swap_site_indices_on_session, FuseOnly, LinearOperator::restructure_to_on_session
    {
        let s0 = DynIndex::new_dyn(2);
        let s1 = DynIndex::new_dyn(2);
        let bond = DynIndex::new_dyn(2);
        let t0 = IdxTensor::from_dense(vec![s0.clone(), bond.clone()], vec![1.0, 0.2, -0.3, 0.9])
            .unwrap()
            .enable_grad()
            .unwrap();
        let t1 = IdxTensor::from_dense(vec![bond, s1.clone()], vec![0.5, -0.4, 0.7, 0.8]).unwrap();
        let tn =
            TreeTN::from_tensors(vec![t0, t1], vec!["A".to_string(), "B".to_string()]).unwrap();

        let mut swap_target = HashMap::new();
        swap_target.insert(s0.clone(), "B".to_string());
        swap_target.insert(s1.clone(), "A".to_string());
        let mut swap_tn = tn.clone();
        let err = swap_tn
            .swap_site_indices_on_session(&swap_target, &SwapOptions::default(), &mut session)
            .unwrap_err();
        assert_has_typed_error_source::<tensor4all_core::IdxTensorError>("swap AD-tracked", &err);

        let mut fuse_target = SiteIndexNetwork::new();
        fuse_target
            .add_node("AB".to_string(), HashSet::from([s0.clone(), s1.clone()]))
            .unwrap();
        let err = tn
            .restructure_to_on_session(&fuse_target, &RestructureOptions::default(), &mut session)
            .unwrap_err();
        assert_has_typed_error_source::<tensor4all_core::IdxTensorError>("fuse AD-tracked", &err);

        let mut input = HashMap::new();
        input.insert(
            "A".to_string(),
            IndexMapping {
                true_index: DynIndex::new_dyn(2),
                internal_index: s0.clone(),
            },
        );
        let mut output = HashMap::new();
        output.insert(
            "B".to_string(),
            IndexMapping {
                true_index: DynIndex::new_dyn(2),
                internal_index: s1.clone(),
            },
        );
        let op = LinearOperator::new(tn, input, output).unwrap();
        let err = op
            .restructure_to_on_session(&fuse_target, &RestructureOptions::default(), &mut session)
            .unwrap_err();
        assert_has_typed_error_source::<tensor4all_core::IdxTensorError>(
            "LinearOperator AD-tracked",
            &err,
        );
    }

    // 2. SplitOnly on AD-tracked, diagonal, and structured single-node tensor
    for label in ["AD-tracked", "diagonal", "structured"] {
        let s0 = DynIndex::new_dyn(2);
        let s1 = DynIndex::new_dyn(2);
        let t = match label {
            "AD-tracked" => {
                IdxTensor::from_dense(vec![s0.clone(), s1.clone()], vec![1.0, 0.2, -0.3, 0.9])
                    .unwrap()
                    .enable_grad()
                    .unwrap()
            }
            "diagonal" => {
                IdxTensor::from_diag(vec![s0.clone(), s1.clone()], vec![1.0_f64, 2.0]).unwrap()
            }
            _ => tensor4all_core::structured_identity_tensor(
                std::slice::from_ref(&s0),
                std::slice::from_ref(&s1),
                false,
            )
            .unwrap(),
        };
        let tn = TreeTN::from_tensors(vec![t], vec!["AB".to_string()]).unwrap();
        let mut split_target = SiteIndexNetwork::new();
        split_target
            .add_node("A".to_string(), HashSet::from([s0]))
            .unwrap();
        split_target
            .add_node("B".to_string(), HashSet::from([s1]))
            .unwrap();
        split_target
            .add_edge(&"A".to_string(), &"B".to_string())
            .unwrap();
        let err = tn
            .restructure_to_on_session(&split_target, &RestructureOptions::default(), &mut session)
            .unwrap_err();
        assert_has_typed_error_source::<tensor4all_core::FactorizeError>(
            &format!("split {label}"),
            &err,
        );
    }
}

#[test]
fn swap_and_restructure_on_session_apply_nontrivial_truncation_without_global_backend() {
    // 1. FuseOnly + nontrivial final_truncation (rank 4 -> rank 2)
    {
        let (tn, sites) = four_site_chain();
        let mut target = SiteIndexNetwork::new();
        target
            .add_node(
                "A".to_string(),
                HashSet::from([sites[0].clone(), sites[1].clone()]),
            )
            .unwrap();
        target
            .add_node(
                "B".to_string(),
                HashSet::from([sites[2].clone(), sites[3].clone()]),
            )
            .unwrap();
        target.add_edge(&"A".to_string(), &"B".to_string()).unwrap();

        let opts = RestructureOptions {
            final_truncation: Some(TruncationOptions::default().with_max_bond_dim(2)),
            ..RestructureOptions::default()
        };
        let eager = tn
            .restructure_to(&target, &opts)
            .expect("eager FuseOnly truncated");
        assert_eq!(eager.link_dims(), vec![2]);
        let expected = eager.contract_to_tensor().unwrap();

        let target_clone = target.clone();
        let opts_clone = opts.clone();
        let actual = run_while_global_held(
            "restructure_to_on_session FuseOnly truncated",
            move |session| {
                tn.restructure_to_on_session(&target_clone, &opts_clone, session)
                    .expect("session FuseOnly truncated")
            },
        );
        assert_eq!(actual.link_dims(), vec![2]);
        assert!(
            actual
                .contract_to_tensor()
                .unwrap()
                .distance(&expected)
                .unwrap()
                < 1e-12
        );
    }

    // 2. SplitOnly + nontrivial final_sweep truncation (rank 4 -> <= 2)
    {
        let (tn, sites) = two_node_groups_of_two();
        let mut target = SiteIndexNetwork::new();
        for (i, s) in sites.iter().enumerate() {
            target
                .add_node(format!("s{i}"), HashSet::from([s.clone()]))
                .unwrap();
        }
        target
            .add_edge(&"s0".to_string(), &"s1".to_string())
            .unwrap();
        target
            .add_edge(&"s1".to_string(), &"s2".to_string())
            .unwrap();
        target
            .add_edge(&"s2".to_string(), &"s3".to_string())
            .unwrap();

        let opts = RestructureOptions {
            split: SplitOptions::default()
                .with_final_sweep(true)
                .with_max_bond_dim(2),
            ..RestructureOptions::default()
        };
        let eager = tn
            .restructure_to(&target, &opts)
            .expect("eager SplitOnly truncated");
        assert!(eager.link_dims().iter().all(|&d| d <= 2));
        let expected = eager.contract_to_tensor().unwrap();

        let target_clone = target.clone();
        let opts_clone = opts.clone();
        let actual = run_while_global_held(
            "restructure_to_on_session SplitOnly truncated",
            move |session| {
                tn.restructure_to_on_session(&target_clone, &opts_clone, session)
                    .expect("session SplitOnly truncated")
            },
        );
        assert!(actual.link_dims().iter().all(|&d| d <= 2));
        assert!(
            actual
                .contract_to_tensor()
                .unwrap()
                .distance(&expected)
                .unwrap()
                < 1e-12
        );
    }

    // 3. swap_site_indices_on_session + nontrivial max_bond_dim(2) truncation
    {
        let (tn, sites) = four_site_chain();
        let mut target = HashMap::new();
        target.insert(sites[0].clone(), "n3".to_string());
        target.insert(sites[1].clone(), "n2".to_string());
        target.insert(sites[2].clone(), "n1".to_string());
        target.insert(sites[3].clone(), "n0".to_string());

        let opts = SwapOptions {
            max_bond_dim: Some(2),
            svd_policy: None,
        };
        let mut eager = tn.clone();
        eager
            .swap_site_indices(&target, &opts)
            .expect("eager swap truncated");
        assert!(eager.link_dims().iter().all(|&d| d <= 2));
        let expected = eager.contract_to_tensor().unwrap();

        let target_clone = target.clone();
        let opts_clone = opts.clone();
        let actual =
            run_while_global_held("swap_site_indices_on_session truncated", move |session| {
                let mut working = tn;
                working
                    .swap_site_indices_on_session(&target_clone, &opts_clone, session)
                    .expect("session swap truncated");
                working
            });
        assert!(actual.link_dims().iter().all(|&d| d <= 2));
        assert!(
            actual
                .contract_to_tensor()
                .unwrap()
                .distance(&expected)
                .unwrap()
                < 1e-12
        );
    }
}
