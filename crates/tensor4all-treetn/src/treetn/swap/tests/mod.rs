use super::*;

fn build_chain_topology() -> NodeNameNetwork<String> {
    let mut net = NodeNameNetwork::new();
    net.add_node("A".to_string()).unwrap();
    net.add_node("B".to_string()).unwrap();
    net.add_node("C".to_string()).unwrap();
    net.add_edge(&"A".to_string(), &"B".to_string()).unwrap();
    net.add_edge(&"B".to_string(), &"C".to_string()).unwrap();
    net
}

fn build_chain_topology_with_d() -> NodeNameNetwork<String> {
    let mut net = NodeNameNetwork::new();
    net.add_node("A".to_string()).unwrap();
    net.add_node("B".to_string()).unwrap();
    net.add_node("C".to_string()).unwrap();
    net.add_node("D".to_string()).unwrap();
    net.add_edge(&"A".to_string(), &"B".to_string()).unwrap();
    net.add_edge(&"B".to_string(), &"C".to_string()).unwrap();
    net.add_edge(&"C".to_string(), &"D".to_string()).unwrap();
    net
}

fn build_two_node_topology() -> NodeNameNetwork<String> {
    let mut net = NodeNameNetwork::new();
    net.add_node("A".to_string()).unwrap();
    net.add_node("B".to_string()).unwrap();
    net.add_edge(&"A".to_string(), &"B".to_string()).unwrap();
    net
}

fn build_single_node_topology() -> NodeNameNetwork<String> {
    let mut net = NodeNameNetwork::new();
    net.add_node("A".to_string()).unwrap();
    net
}

fn build_y_topology() -> NodeNameNetwork<String> {
    let mut net = NodeNameNetwork::new();
    net.add_node("C".to_string()).unwrap();
    net.add_node("L0".to_string()).unwrap();
    net.add_node("L1".to_string()).unwrap();
    net.add_node("L2".to_string()).unwrap();
    net.add_edge(&"C".to_string(), &"L0".to_string()).unwrap();
    net.add_edge(&"C".to_string(), &"L1".to_string()).unwrap();
    net.add_edge(&"C".to_string(), &"L2".to_string()).unwrap();
    net
}

#[test]
fn test_indexed_tree_is_on_a_side_chain() {
    let topo = build_chain_topology();
    let tree = IndexedTree::from_topology(&topo, &"A".to_string()).unwrap();
    let a = tree.id_of(&"A".to_string()).unwrap();
    let b = tree.id_of(&"B".to_string()).unwrap();
    let c = tree.id_of(&"C".to_string()).unwrap();

    assert!(tree.is_on_a_side(a, b, a));
    assert!(!tree.is_on_a_side(a, b, b));
    assert!(!tree.is_on_a_side(a, b, c));

    assert!(tree.is_on_a_side(b, c, a));
    assert!(tree.is_on_a_side(b, c, b));
    assert!(!tree.is_on_a_side(b, c, c));

    assert!(!tree.is_on_a_side(b, a, a));
    assert!(tree.is_on_a_side(b, a, b));
    assert!(tree.is_on_a_side(b, a, c));
}

#[test]
fn test_indexed_tree_is_on_a_side_longer_chain() {
    let topo = build_chain_topology_with_d();
    let tree = IndexedTree::from_topology(&topo, &"B".to_string()).unwrap();
    let a = tree.id_of(&"A".to_string()).unwrap();
    let b = tree.id_of(&"B".to_string()).unwrap();
    let c = tree.id_of(&"C".to_string()).unwrap();
    let d = tree.id_of(&"D".to_string()).unwrap();

    assert!(tree.is_on_a_side(b, c, a));
    assert!(!tree.is_on_a_side(b, c, d));
}

#[test]
fn test_indexed_tree_unknown_root() {
    let topo = build_chain_topology();
    let res = IndexedTree::from_topology(&topo, &"Z".to_string());
    assert!(res.is_err());
}

fn simulate_schedule<V, K>(
    topo: &NodeNameNetwork<V>,
    current: &HashMap<K, V>,
    target: &HashMap<K, V>,
    schedule: &SwapSchedule<V, K>,
) -> (HashMap<V, usize>, usize)
where
    V: Clone + Hash + Eq + std::fmt::Debug + Send + Sync,
    K: Clone + Hash + Eq + std::fmt::Debug,
{
    assert!(topo.has_node(&schedule.root));
    let mut at_node: HashMap<V, HashSet<K>> = HashMap::new();
    let mut max_sites: HashMap<V, usize> = HashMap::new();
    for node in topo.node_names() {
        at_node.insert(node.clone(), HashSet::new());
        max_sites.insert(node.clone(), 0);
    }
    for (k, v) in current {
        at_node.get_mut(v).unwrap().insert(k.clone());
    }
    for (v, sites) in &at_node {
        max_sites.insert(v.clone(), sites.len());
    }

    let mut center = schedule.root.clone();
    let mut total_transport_hops = 0usize;

    for step in &schedule.steps {
        if step.transport_path.is_empty() {
            assert!(
                center == step.node_a || center == step.node_b,
                "empty transport_path when center={center:?} is not on ({:?}, {:?})",
                step.node_a,
                step.node_b
            );
        } else {
            assert_eq!(step.transport_path.first(), Some(&center));
            assert_eq!(step.transport_path.last(), Some(&step.node_a));
            for pair in step.transport_path.windows(2) {
                let u = topo.node_index(&pair[0]).unwrap();
                let v = topo.node_index(&pair[1]).unwrap();
                assert!(
                    topo.graph().find_edge(u, v).is_some(),
                    "transport edge ({:?}, {:?}) missing from topology",
                    pair[0],
                    pair[1]
                );
            }
            total_transport_hops += step.transport_path.len() - 1;
        }

        let u_a = topo.node_index(&step.node_a).unwrap();
        let u_b = topo.node_index(&step.node_b).unwrap();
        assert!(
            topo.graph().find_edge(u_a, u_b).is_some(),
            "swap edge ({:?}, {:?}) missing from topology",
            step.node_a,
            step.node_b
        );

        let before: HashSet<K> = at_node[&step.node_a]
            .union(&at_node[&step.node_b])
            .cloned()
            .collect();
        assert!(
            step.a_side_sites.is_disjoint(&step.b_side_sites),
            "a_side_sites and b_side_sites overlap"
        );
        let after: HashSet<K> = step
            .a_side_sites
            .union(&step.b_side_sites)
            .cloned()
            .collect();
        assert_eq!(before, after, "sites on edge not conserved");

        at_node.insert(step.node_a.clone(), step.a_side_sites.clone());
        at_node.insert(step.node_b.clone(), step.b_side_sites.clone());

        let entry_a = max_sites.entry(step.node_a.clone()).or_insert(0);
        *entry_a = (*entry_a).max(step.a_side_sites.len());
        let entry_b = max_sites.entry(step.node_b.clone()).or_insert(0);
        *entry_b = (*entry_b).max(step.b_side_sites.len());

        center = step.node_b.clone();
    }

    for (k, orig_v) in current {
        let expected_v = target.get(k).unwrap_or(orig_v);
        assert!(
            at_node[expected_v].contains(k),
            "site {k:?} expected at {expected_v:?}"
        );
    }

    (max_sites, total_transport_hops)
}

#[test]
fn test_swap_schedule_chain_swap_endpoints() {
    let topo = build_chain_topology();
    let current = HashMap::from([
        ("s_a".to_string(), "A".to_string()),
        ("s_c".to_string(), "C".to_string()),
    ]);
    let target = HashMap::from([
        ("s_a".to_string(), "C".to_string()),
        ("s_c".to_string(), "A".to_string()),
    ]);
    let root = "A".to_string();

    let schedule = SwapSchedule::build(&topo, &current, &target, &root).unwrap();

    assert_eq!(schedule.root, root);
    assert_eq!(schedule.steps.len(), 3);

    assert_eq!(schedule.steps[0].transport_path, Vec::<String>::new());
    assert_eq!(schedule.steps[0].node_a, "A");
    assert_eq!(schedule.steps[0].node_b, "B");
    assert_eq!(schedule.steps[0].a_side_sites, HashSet::new());
    assert_eq!(
        schedule.steps[0].b_side_sites,
        HashSet::from(["s_a".to_string()])
    );

    assert_eq!(schedule.steps[1].transport_path, Vec::<String>::new());
    assert_eq!(schedule.steps[1].node_a, "B");
    assert_eq!(schedule.steps[1].node_b, "C");
    assert_eq!(
        schedule.steps[1].a_side_sites,
        HashSet::from(["s_c".to_string()])
    );
    assert_eq!(
        schedule.steps[1].b_side_sites,
        HashSet::from(["s_a".to_string()])
    );

    assert_eq!(
        schedule.steps[2].transport_path,
        vec!["C".to_string(), "B".to_string()]
    );
    assert_eq!(schedule.steps[2].node_a, "B");
    assert_eq!(schedule.steps[2].node_b, "A");
    assert_eq!(schedule.steps[2].a_side_sites, HashSet::new());
    assert_eq!(
        schedule.steps[2].b_side_sites,
        HashSet::from(["s_c".to_string()])
    );
}

#[test]
fn test_swap_schedule_y_shape() {
    let topo = build_y_topology();
    let current = HashMap::from([
        ("s0".to_string(), "L0".to_string()),
        ("s1".to_string(), "L1".to_string()),
        ("s2".to_string(), "L2".to_string()),
    ]);
    let target = HashMap::from([
        ("s0".to_string(), "L1".to_string()),
        ("s1".to_string(), "L0".to_string()),
    ]);
    let root = "C".to_string();

    let schedule = SwapSchedule::build(&topo, &current, &target, &root).unwrap();

    assert_eq!(schedule.steps.len(), 3);
    let (max_sites, _) = simulate_schedule(&topo, &current, &target, &schedule);
    for (node, max_count) in max_sites {
        assert!(
            max_count <= 1,
            "node {node} exceeded capacity 1 (max_count={max_count})"
        );
    }

    // Edge (C, L2) must never appear in the schedule.
    for step in &schedule.steps {
        let is_c_l2 = step.node_a == "C" && step.node_b == "L2";
        let is_l2_c = step.node_a == "L2" && step.node_b == "C";
        assert!(!is_c_l2 && !is_l2_c, "unexpected edge (C, L2) in schedule");
    }
}

#[test]
fn test_swap_schedule_no_op() {
    let topo = build_chain_topology();
    let current = HashMap::from([
        ("s0".to_string(), "A".to_string()),
        ("s1".to_string(), "B".to_string()),
    ]);
    let target = HashMap::from([
        ("s0".to_string(), "A".to_string()),
        ("s1".to_string(), "B".to_string()),
    ]);
    let root = "A".to_string();

    let schedule = SwapSchedule::build(&topo, &current, &target, &root).unwrap();
    assert!(schedule.steps.is_empty());
}

#[test]
fn test_swap_schedule_partial_assignment_keeps_unassigned_on_current_side() {
    let topo = build_two_node_topology();
    let current = HashMap::from([
        ("s0".to_string(), "A".to_string()),
        ("s1".to_string(), "B".to_string()),
    ]);
    let target = HashMap::from([("s0".to_string(), "B".to_string())]);
    let root = "A".to_string();

    let schedule = SwapSchedule::build(&topo, &current, &target, &root).unwrap();

    assert_eq!(schedule.steps.len(), 1);
    assert_eq!(schedule.steps[0].node_a, "A");
    assert_eq!(schedule.steps[0].node_b, "B");
    assert_eq!(schedule.steps[0].a_side_sites, HashSet::new());
    assert_eq!(
        schedule.steps[0].b_side_sites,
        HashSet::from(["s0".to_string(), "s1".to_string()])
    );
}

#[test]
fn test_swap_schedule_single_node() {
    let topo = build_single_node_topology();
    let current = HashMap::from([("s0".to_string(), "A".to_string())]);
    let target = HashMap::from([("s0".to_string(), "A".to_string())]);
    let root = "A".to_string();

    let schedule = SwapSchedule::build(&topo, &current, &target, &root).unwrap();
    assert!(schedule.steps.is_empty());
}

#[test]
fn test_swap_schedule_multi_site_node() {
    let topo = build_two_node_topology();
    let current = HashMap::from([
        ("s0".to_string(), "A".to_string()),
        ("s1".to_string(), "A".to_string()),
        ("s2".to_string(), "B".to_string()),
    ]);
    let target = HashMap::from([
        ("s0".to_string(), "B".to_string()),
        ("s2".to_string(), "A".to_string()),
    ]);
    let root = "A".to_string();

    let schedule = SwapSchedule::build(&topo, &current, &target, &root).unwrap();

    assert_eq!(schedule.steps.len(), 1);
    assert_eq!(
        schedule.steps[0].a_side_sites,
        HashSet::from(["s1".to_string(), "s2".to_string()])
    );
    assert_eq!(
        schedule.steps[0].b_side_sites,
        HashSet::from(["s0".to_string()])
    );
}

#[test]
fn test_swap_schedule_transit_node_zero_to_n_to_zero() {
    let topo = build_chain_topology();
    let current = HashMap::from([
        ("s0".to_string(), "A".to_string()),
        ("s1".to_string(), "A".to_string()),
    ]);
    let target = HashMap::from([
        ("s0".to_string(), "C".to_string()),
        ("s1".to_string(), "C".to_string()),
    ]);
    let root = "A".to_string();

    let schedule = SwapSchedule::build(&topo, &current, &target, &root).unwrap();

    // Sites cross transit node B one at a time without bunching both on B.
    let (max_sites, _) = simulate_schedule(&topo, &current, &target, &schedule);
    assert_eq!(max_sites[&"B".to_string()], 1);
    assert_eq!(max_sites[&"A".to_string()], 2);
    assert_eq!(max_sites[&"C".to_string()], 2);
}

#[test]
fn test_swap_schedule_invalid_target_node() {
    let topo = build_chain_topology();
    let current = HashMap::from([("s0".to_string(), "A".to_string())]);
    let target = HashMap::from([("s0".to_string(), "Z".to_string())]);

    let res = SwapSchedule::build(&topo, &current, &target, &"A".to_string());
    assert!(res.is_err());
}

#[test]
fn test_swap_schedule_unknown_index_in_target() {
    let topo = build_chain_topology();
    let current = HashMap::from([("s0".to_string(), "A".to_string())]);
    let target = HashMap::from([("s1".to_string(), "B".to_string())]);

    let res = SwapSchedule::build(&topo, &current, &target, &"A".to_string());
    assert!(res.is_err());
}

#[test]
fn test_swap_schedule_disconnected_topology() {
    let mut topo = NodeNameNetwork::new();
    topo.add_node("A".to_string()).unwrap();
    topo.add_node("B".to_string()).unwrap();
    let current = HashMap::from([("s0".to_string(), "A".to_string())]);
    let target = HashMap::from([("s0".to_string(), "B".to_string())]);

    let res = SwapSchedule::build(&topo, &current, &target, &"A".to_string());
    assert!(res.is_err());
}

#[test]
fn test_swap_schedule_54_node_chain_no_bunching() {
    let bits = 27usize;
    let n = 2 * bits;
    let mut topo = NodeNameNetwork::new();
    for i in 0..n {
        topo.add_node(i).unwrap();
    }
    for i in 0..(n - 1) {
        topo.add_edge(&i, &(i + 1)).unwrap();
    }

    let mut current = HashMap::new();
    let mut target = HashMap::new();
    for node in 0..n {
        let site = if node % 2 == 0 {
            format!("r{}", node / 2)
        } else {
            format!("c{}", node / 2)
        };
        let dst = if node % 2 == 0 {
            bits - 1 - node / 2
        } else {
            bits + node / 2
        };
        current.insert(site.clone(), node);
        target.insert(site, dst);
    }

    let schedule = SwapSchedule::build(&topo, &current, &target, &0).unwrap();

    // Exact inversion count for [r0, c0, ..., r26, c26] -> [r26, ..., r0, c0, ..., c26]
    // is C(27, 2) + C(27, 2) = 702.
    assert_eq!(schedule.steps.len(), 702);
    for (i, step) in schedule.steps.iter().enumerate() {
        assert_eq!(
            step.a_side_sites.len(),
            1,
            "step {i} bunched {} sites on node_a",
            step.a_side_sites.len()
        );
        assert_eq!(
            step.b_side_sites.len(),
            1,
            "step {i} bunched {} sites on node_b",
            step.b_side_sites.len()
        );
    }

    let (max_sites, total_transport_hops) = simulate_schedule(&topo, &current, &target, &schedule);
    assert!(max_sites.values().all(|&c| c <= 1));
    assert!(
        total_transport_hops < schedule.steps.len(),
        "unexpectedly large total transport hops: {total_transport_hops}"
    );
}

#[test]
fn test_swap_schedule_star_occupied_center_no_bunching() {
    let mut topo = NodeNameNetwork::new();
    topo.add_node("C".to_string()).unwrap();
    for i in 0..4 {
        let leaf = format!("L{i}");
        topo.add_node(leaf.clone()).unwrap();
        topo.add_edge(&"C".to_string(), &leaf).unwrap();
    }

    // Center site stays at home while all 4 leaves rotate cyclically.
    let current = HashMap::from([
        ("sc".to_string(), "C".to_string()),
        ("s0".to_string(), "L0".to_string()),
        ("s1".to_string(), "L1".to_string()),
        ("s2".to_string(), "L2".to_string()),
        ("s3".to_string(), "L3".to_string()),
    ]);
    let target = HashMap::from([
        ("sc".to_string(), "C".to_string()),
        ("s0".to_string(), "L1".to_string()),
        ("s1".to_string(), "L2".to_string()),
        ("s2".to_string(), "L3".to_string()),
        ("s3".to_string(), "L0".to_string()),
    ]);

    let schedule = SwapSchedule::build(&topo, &current, &target, &"C".to_string()).unwrap();
    let (max_sites, _) = simulate_schedule(&topo, &current, &target, &schedule);
    for (node, count) in max_sites {
        assert!(count <= 1, "star node {node} held {count} sites");
    }
}

#[test]
fn test_swap_schedule_binary_tree_full_reversal_no_bunching() {
    let n = 15usize;
    let mut topo = NodeNameNetwork::new();
    for i in 0..n {
        topo.add_node(i).unwrap();
    }
    for i in 0..n {
        let left = 2 * i + 1;
        let right = 2 * i + 2;
        if left < n {
            topo.add_edge(&i, &left).unwrap();
        }
        if right < n {
            topo.add_edge(&i, &right).unwrap();
        }
    }

    let mut current = HashMap::new();
    let mut target = HashMap::new();
    for i in 0..n {
        let site = format!("s{i}");
        current.insert(site.clone(), i);
        target.insert(site, n - 1 - i);
    }

    let schedule = SwapSchedule::build(&topo, &current, &target, &0).unwrap();
    let (max_sites, _) = simulate_schedule(&topo, &current, &target, &schedule);
    for (node, count) in max_sites {
        assert!(count <= 1, "binary tree node {node} held {count} sites");
    }
}

#[test]
fn test_swap_schedule_tree_count_transfer_capacity_bounded() {
    // Tree: 0 - 1 - 2 - 3 - 4, with branch 2 - 5 - 6
    let mut topo = NodeNameNetwork::new();
    for i in 0..7 {
        topo.add_node(i).unwrap();
    }
    for (u, v) in [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5), (5, 6)] {
        topo.add_edge(&u, &v).unwrap();
    }

    // Node 0 starts with 3 sites, node 1 has 1 site, node 2 is empty,
    // node 3 has 1 site, node 4 is empty, node 5 has 1 site, node 6 is empty.
    // Targets concentrate 3 sites at node 6 and 2 sites at node 4, leaving 1 at node 1.
    let current = HashMap::from([
        ("a0", 0usize),
        ("a1", 0usize),
        ("a2", 0usize),
        ("b0", 1usize),
        ("d0", 3usize),
        ("f0", 5usize),
    ]);
    let target = HashMap::from([
        ("a0", 6usize),
        ("a1", 6usize),
        ("a2", 4usize),
        ("b0", 6usize),
        ("d0", 1usize),
        ("f0", 4usize),
    ]);

    let schedule = SwapSchedule::build(&topo, &current, &target, &0).unwrap();
    let (max_sites, _) = simulate_schedule(&topo, &current, &target, &schedule);

    let mut c_init = HashMap::new();
    let mut c_target = HashMap::new();
    for &v in current.values() {
        *c_init.entry(v).or_insert(0usize) += 1;
    }
    for &v in target.values() {
        *c_target.entry(v).or_insert(0usize) += 1;
    }

    for v in 0..7 {
        let cap = c_init
            .get(&v)
            .copied()
            .unwrap_or(0)
            .max(c_target.get(&v).copied().unwrap_or(0))
            .max(1);
        assert!(
            max_sites[&v] <= cap,
            "node {v} held {} sites, exceeding bound {cap}",
            max_sites[&v]
        );
    }
}

#[test]
fn test_swap_schedule_multi_site_tree_permutation() {
    let topo = build_y_topology();
    let current = HashMap::from([
        ("c0", "C".to_string()),
        ("c1", "C".to_string()),
        ("l0a", "L0".to_string()),
        ("l0b", "L0".to_string()),
        ("l1a", "L1".to_string()),
        ("l1b", "L1".to_string()),
        ("l2a", "L2".to_string()),
        ("l2b", "L2".to_string()),
    ]);
    let target = HashMap::from([
        ("c0", "L2".to_string()),
        ("c1", "L0".to_string()),
        ("l0a", "L1".to_string()),
        ("l0b", "C".to_string()),
        ("l1a", "L2".to_string()),
        ("l1b", "L0".to_string()),
        ("l2a", "C".to_string()),
        ("l2b", "L1".to_string()),
    ]);

    let schedule = SwapSchedule::build(&topo, &current, &target, &"C".to_string()).unwrap();
    let (max_sites, _) = simulate_schedule(&topo, &current, &target, &schedule);
    for (node, count) in max_sites {
        assert!(count <= 2, "node {node} held {count} sites (cap 2)");
    }
}
