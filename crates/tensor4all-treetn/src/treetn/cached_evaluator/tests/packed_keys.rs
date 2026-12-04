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
