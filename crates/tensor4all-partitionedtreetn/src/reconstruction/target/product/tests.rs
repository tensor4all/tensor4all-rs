use super::*;

fn image(error: f64) -> PreparedImage<usize> {
    let index = DynIndex::new_dyn(2);
    let tensor = IdxTensor::from_dense(vec![index], vec![1.0, 0.0]).unwrap();
    let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).unwrap();
    PreparedImage {
        source: crate::Projector::new(),
        image: SubDomainTreeTN::from_treetn(tree).unwrap(),
        error,
    }
}

#[test]
fn rounded_remaining_budget_replays_the_last_candidate() {
    let budget = 0.1;
    let nominal = budget / 4.0;
    let candidates = vec![
        Ok(image(nominal)),
        Ok(image(nominal)),
        Ok(image(nominal)),
        Err(PartitionedTreeTNError::Empty),
    ];
    let mut replays = Vec::new();
    let images = assemble_product_candidates(candidates, nominal, budget, |index, allowance| {
        replays.push((index, allowance));
        Ok(image(allowance))
    })
    .unwrap();
    assert_eq!(images.len(), 4);
    assert_eq!(replays.len(), 1);
    assert_eq!(replays[0].0, 3);
    assert!(replays[0].1 < nominal);
    assert_eq!(images[3].error.to_bits(), replays[0].1.to_bits());
    assert!(images.iter().map(|entry| entry.error).sum::<f64>() <= budget);
}

#[test]
fn earlier_candidate_or_replay_errors_preserve_canonical_order() {
    let budget = 0.1;
    let nominal = budget / 4.0;
    let candidates = vec![Ok(image(nominal)), Err(PartitionedTreeTNError::Empty)];
    let result = assemble_product_candidates(candidates, nominal, budget, |_, _| {
        panic!("a later replay cannot precede the canonical error")
    });
    assert!(matches!(result, Err(PartitionedTreeTNError::Empty)));

    let candidates = (0..4).map(|_| Ok(image(nominal))).collect();
    let result = assemble_product_candidates(candidates, nominal, budget, |_, _| {
        Err(PartitionedTreeTNError::Empty)
    });
    assert!(matches!(result, Err(PartitionedTreeTNError::Empty)));
}
