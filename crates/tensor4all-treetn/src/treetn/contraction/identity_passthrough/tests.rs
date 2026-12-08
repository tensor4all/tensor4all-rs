use super::*;

fn id_map(entries: &[(&str, usize)]) -> IdentityNodes<usize, String> {
    entries
        .iter()
        .map(|(name, n_pairs)| {
            let pairs = (0..*n_pairs).map(|i| (i, i + 100)).collect();
            ((*name).to_string(), pairs)
        })
        .collect()
}

#[test]
fn marks_center_hanging_subtrees_independent_of_edge_order() {
    // Tree rooted at "hub":
    //   op1 -> op0 -> hub
    //   b1  -> b0  -> hub (all skippable)
    //   g1  -> gap -> hub (`gap` has 0 site pairs -> blocks `g1`)
    //   c1  -> c0  -> hub (`c0` is skippable, `c1` is not -> blocks both)
    let post_order = vec![
        ("op1".to_string(), "op0".to_string()),
        ("op0".to_string(), "hub".to_string()),
        ("b1".to_string(), "b0".to_string()),
        ("b0".to_string(), "hub".to_string()),
        ("g1".to_string(), "gap".to_string()),
        ("gap".to_string(), "hub".to_string()),
        ("c1".to_string(), "c0".to_string()),
        ("c0".to_string(), "hub".to_string()),
    ];
    let mut reversed = post_order.clone();
    reversed.reverse();
    let interleaved = vec![
        post_order[3].clone(), // (b0, hub) BEFORE (b1, b0)
        post_order[7].clone(), // (c0, hub) BEFORE (c1, c0)
        post_order[5].clone(), // (gap, hub) BEFORE (g1, gap)
        post_order[1].clone(),
        post_order[2].clone(),
        post_order[6].clone(),
        post_order[4].clone(),
        post_order[0].clone(),
    ];

    let identity = id_map(&[
        ("b0", 1),
        ("b1", 1),
        ("gap", 0),
        ("g1", 1),
        ("c0", 1),
        ("hub", 1),
    ]);
    let expected: HashSet<String> = ["b0".to_string(), "b1".to_string()].into_iter().collect();

    for edges in [&post_order, &reversed, &interleaved] {
        let marked = center_hanging_identity_subtree_nodes(edges, &"hub".to_string(), &identity);
        assert_eq!(marked, expected);
    }
}
