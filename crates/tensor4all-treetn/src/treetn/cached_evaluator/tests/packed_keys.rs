//! The packed-`u64` subtree key (#1475) must group points exactly as the
//! `IndexKey` path does, and wide or high-dimension subtrees must keep using
//! the `IndexKey` path.

use super::*;

/// Chain of `dims.len()` sites with bond 2 and deterministic complex data.
fn chain(dims: &[usize]) -> (TreeTN<IdxTensor, usize>, Vec<DynIndex>) {
    let n = dims.len();
    let phys: Vec<DynIndex> = dims.iter().map(|&d| DynIndex::new_dyn(d)).collect();
    let bonds: Vec<DynIndex> = (0..n - 1).map(|_| DynIndex::new_dyn(2)).collect();
    let mut state = 0x2545F4914F6CDD1Du64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        0.4 + (state >> 11) as f64 / (1u64 << 53) as f64 * 0.5
    };
    let tensors = (0..n)
        .map(|i| {
            let mut ix = Vec::new();
            if i > 0 {
                ix.push(bonds[i - 1].clone());
            }
            ix.push(phys[i].clone());
            if i + 1 < n {
                ix.push(bonds[i].clone());
            }
            let len: usize = ix.iter().map(|x| x.dim).product();
            let data: Vec<Complex64> = (0..len)
                .map(|_| Complex64::new(next(), next() - 0.65))
                .collect();
            IdxTensor::from_dense(ix, data).unwrap()
        })
        .collect();
    (
        TreeTN::from_tensors(tensors, (0..n).collect()).unwrap(),
        phys,
    )
}

fn points(dims: &[usize], n_points: usize) -> Vec<usize> {
    let mut state = 0x9E3779B97F4A7C15u64;
    let mut data = Vec::new();
    for _ in 0..n_points {
        for &d in dims {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            data.push((state >> 20) as usize % d);
        }
    }
    // Repeat a block so assignments are shared between points.
    let block = data[..dims.len() * (n_points / 4)].to_vec();
    data[dims.len() * (n_points / 2)..dims.len() * (n_points / 2 + n_points / 4)]
        .copy_from_slice(&block);
    data
}

fn evaluate(
    tree: &TreeTN<IdxTensor, usize>,
    phys: &[DynIndex],
    data: &[usize],
    n_points: usize,
    center: usize,
) -> Vec<Complex64> {
    let mut evaluator = TreeTNCachedEvaluator::new(
        tree,
        phys,
        CachedEvaluatorOptions {
            center: Some(center),
            ..Default::default()
        },
    )
    .unwrap();
    let shape = [phys.len(), n_points];
    let values = ColMajorArrayRef::new(data, &shape).unwrap();
    evaluator
        .evaluate_batched_typed::<Complex64>(values, EvaluationHint::default())
        .unwrap()
}

/// 70 binary sites (two components wider than 64 bits) plus a mixed
/// dimension chain: packed and fallback layouts coexist in one evaluator, and
/// the results and assignment batches equal the pure-`IndexKey` ones bit for bit.
#[test]
fn packed_keys_match_index_key_path_and_wide_subtrees_fall_back() {
    let wide: Vec<usize> = vec![2; 70];
    let mixed: Vec<usize> = (0..24).map(|i| [2, 5, 3, 7][i % 4]).collect();
    for (dims, expect_wide) in [(wide, true), (mixed, false)] {
        let (tree, phys) = chain(&dims);
        let n_points = 64;
        let data = points(&dims, n_points);
        let center = dims.len() / 2;

        let evaluator = TreeTNCachedEvaluator::new(
            &tree,
            &phys,
            CachedEvaluatorOptions {
                center: Some(center),
                ..Default::default()
            },
        )
        .unwrap();
        let layouts = evaluator.directed_component_layouts();
        let packed = layouts.values().filter(|l| l.packed.is_some()).count();
        let unpacked = layouts.len() - packed;
        assert!(packed > 0, "packed path not exercised");
        assert_eq!(unpacked > 0, expect_wide, "fallback path coverage");

        let packed_values = evaluate(&tree, &phys, &data, n_points, center);
        let packed_batches = {
            let shape = [phys.len(), n_points];
            let values = ColMajorArrayRef::new(&data, &shape).unwrap();
            let plan = evaluator.plan.rooted_plan_for_center(&center).unwrap();
            evaluator
                .build_message_assignment_batches(&plan, values)
                .unwrap()
        };

        PACKED_KEYS_DISABLED.with(|flag| flag.set(true));
        let reference_values = evaluate(&tree, &phys, &data, n_points, center);
        let reference_evaluator = TreeTNCachedEvaluator::new(
            &tree,
            &phys,
            CachedEvaluatorOptions {
                center: Some(center),
                ..Default::default()
            },
        )
        .unwrap();
        PACKED_KEYS_DISABLED.with(|flag| flag.set(false));
        assert!(reference_evaluator
            .directed_component_layouts()
            .values()
            .all(|l| l.packed.is_none()));
        let reference_batches = {
            let shape = [phys.len(), n_points];
            let values = ColMajorArrayRef::new(&data, &shape).unwrap();
            let plan = reference_evaluator
                .plan
                .rooted_plan_for_center(&center)
                .unwrap();
            reference_evaluator
                .build_message_assignment_batches(&plan, values)
                .unwrap()
        };

        for (a, b) in packed_values.iter().zip(&reference_values) {
            assert_eq!(a.re.to_bits(), b.re.to_bits());
            assert_eq!(a.im.to_bits(), b.im.to_bits());
        }
        assert_eq!(packed_batches.len(), reference_batches.len());
        for (node, batch) in &packed_batches {
            let reference = &reference_batches[node];
            assert_eq!(batch.point_to_assignment, reference.point_to_assignment);
            assert_eq!(batch.first_points, reference.first_points);
            assert_eq!(batch.keys, reference.keys);
        }

        // Out-of-range coordinates still error on the packed path.
        let mut bad = data.clone();
        bad[0] = dims[0];
        let mut evaluator2 = TreeTNCachedEvaluator::new(
            &tree,
            &phys,
            CachedEvaluatorOptions {
                center: Some(center),
                ..Default::default()
            },
        )
        .unwrap();
        let shape = [phys.len(), n_points];
        let values = ColMajorArrayRef::new(&bad, &shape).unwrap();
        let error = evaluator2.evaluate_batched(values).unwrap_err();
        assert!(error.to_string().contains("out of range"), "{error}");
    }
}

/// A component exactly 64 bits wide followed by a child with zero key bits
/// (a single dim-1 site) puts that child's shift at 64. `child_key << 64`
/// overflows (panics in debug builds); the packed path must skip it. Run in the
/// debug profile (plain `cargo test`) to exercise the overflow check.
#[test]
fn packed_key_with_zero_bit_child_after_64_bit_component_does_not_overflow_shift() {
    // The child order follows the node ids, so cover both orders of the
    // dim-1 leaf relative to the chain.
    for b_last in [false, true] {
        zero_bit_child_case(b_last);
    }
}

fn zero_bit_child_case(b_last: bool) {
    // Node ids: 0 = center leaf C, 1 = hub H (no physical index), B is the
    // dim-1 leaf, the chain of 64 binary sites hangs off H.
    let (b_id, chain_base) = if b_last { (66, 2) } else { (2, 3) };
    let n_chain = 64usize;
    let c_phys = DynIndex::new_dyn(2);
    let b_phys = DynIndex::new_dyn(1);
    let chain_phys: Vec<DynIndex> = (0..n_chain).map(|_| DynIndex::new_dyn(2)).collect();
    let bond_hc = DynIndex::new_dyn(2);
    let bond_hb = DynIndex::new_dyn(2);
    let bond_h_chain = DynIndex::new_dyn(2);
    let chain_bonds: Vec<DynIndex> = (0..n_chain - 1).map(|_| DynIndex::new_dyn(2)).collect();

    let mut state = 0x2545F4914F6CDD1Du64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        0.4 + (state >> 11) as f64 / (1u64 << 53) as f64 * 0.5
    };
    let mut make = |ix: Vec<DynIndex>| {
        let len: usize = ix.iter().map(|x| x.dim).product();
        let data: Vec<Complex64> = (0..len)
            .map(|_| Complex64::new(next(), next() - 0.65))
            .collect();
        IdxTensor::from_dense(ix, data).unwrap()
    };
    let mut tensors = vec![
        make(vec![bond_hc.clone(), c_phys.clone()]),
        make(vec![bond_hc.clone(), bond_hb.clone(), bond_h_chain.clone()]),
        make(vec![bond_hb.clone(), b_phys.clone()]),
    ];
    let mut names = vec![0usize, 1, b_id];
    for i in 0..n_chain {
        let mut ix = Vec::new();
        ix.push(if i == 0 {
            bond_h_chain.clone()
        } else {
            chain_bonds[i - 1].clone()
        });
        ix.push(chain_phys[i].clone());
        if i + 1 < n_chain {
            ix.push(chain_bonds[i].clone());
        }
        tensors.push(make(ix));
        names.push(chain_base + i);
    }
    let tree = TreeTN::from_tensors(tensors, names).unwrap();
    let mut phys = vec![c_phys, b_phys];
    phys.extend(chain_phys);
    // Site order of `phys` is (C, B, chain...); data is column-major
    // [n_sites, n_points].
    let dims: Vec<usize> = phys.iter().map(|p| p.dim).collect();
    let n_points = 32;
    let data = points(&dims, n_points);

    let evaluator = TreeTNCachedEvaluator::new(
        &tree,
        &phys,
        CachedEvaluatorOptions {
            center: Some(0),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        evaluator
            .directed_component_layouts()
            .values()
            .any(|l| l.packed.as_ref().is_some_and(|p| p.total_bits == 64)),
        "a 64-bit packed component is required"
    );

    let packed_values = evaluate(&tree, &phys, &data, n_points, 0);
    PACKED_KEYS_DISABLED.with(|flag| flag.set(true));
    let reference_values = evaluate(&tree, &phys, &data, n_points, 0);
    PACKED_KEYS_DISABLED.with(|flag| flag.set(false));
    for (a, b) in packed_values.iter().zip(&reference_values) {
        assert_eq!(a.re.to_bits(), b.re.to_bits());
        assert_eq!(a.im.to_bits(), b.im.to_bits());
    }
}

/// A dim-1 own site placed after 64 bits has shift 64 and value 0; it must not
/// overflow the shift either.
#[test]
fn packed_own_dim1_site_after_64_bits_does_not_overflow_shift() {
    let mut dims = vec![2usize; 64];
    dims.push(1);
    let packed = PackedComponentKey::try_new(&dims).unwrap();
    assert_eq!((packed.total_bits, packed.shifts[64]), (64, 64));
    let positions: Vec<usize> = (0..dims.len()).collect();
    let data: Vec<usize> = (0..dims.len()).map(|i| usize::from(i == 63)).collect();
    let shape = [dims.len(), 1];
    let values = ColMajorArrayRef::new(&data, &shape).unwrap();
    let mut keys = vec![0u64];
    TreeTNCachedEvaluator::<usize>::or_packed_site_keys(
        &packed,
        &positions,
        0..dims.len(),
        values,
        &mut keys,
    )
    .unwrap();
    assert_eq!(keys, vec![1u64 << 63]);
}
