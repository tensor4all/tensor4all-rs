//! The projection on the sketch basis in blocks of columns (#1917).

use num_complex::Complex64;
use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_tensorbackend::{explicit::Session, CpuEngine, StorageScalar, TensorElement};

use super::super::{
    project_in_blocks, project_terms_using, projection_blocks, projection_elements, ContextSrcOps,
    SrcOps, MIN_PROJECTION_BLOCK_ELEMENTS,
};
use crate::treetn::contraction::SessionViewLeaves;

const COLUMNS: usize = 7;

fn tensor<T: TensorElement + StorageScalar>(
    indices: &[&DynIndex],
    value: impl Fn(usize) -> T,
) -> IdxTensor {
    let indices = indices.iter().copied().cloned().collect::<Vec<_>>();
    let len = indices.iter().map(|index| index.dim).product::<usize>();
    IdxTensor::from_dense(indices, (0..len).map(value).collect()).unwrap()
}

fn check_blocks<T: TensorElement + StorageScalar>(
    ops: &dyn SrcOps<IdxTensor>,
    value: impl Fn(usize) -> T + Copy,
) {
    let index = DynIndex::new_dyn;
    let (input, output, cap, right_cap) = (index(2), index(3), index(COLUMNS), index(4));
    let (left_a, right_a) = (index(2), index(3));
    let factor = tensor(&[&output, &right_cap, &cap], value);
    // Two terms whose bonds with the state differ, as in a sum, and one whose
    // state is not connected to the operator.
    let mut terms = Vec::new();
    for (left_x, right_x, connected) in [(2, 5, true), (4, 3, true), (3, 2, false)] {
        let (left_x, right_x) = (index(left_x), index(right_x));
        let state = if connected {
            tensor(&[&left_x, &input, &right_x], value)
        } else {
            tensor(&[&left_x], value)
        };
        let environment = if connected {
            tensor(&[&right_a, &right_x, &right_cap], value)
        } else {
            tensor(&[&right_a, &right_cap], value)
        };
        let operator = if connected {
            tensor(&[&left_a, &input, &output, &right_a], value)
        } else {
            tensor(&[&left_a, &output, &right_a], value)
        };
        terms.push([state, operator, environment]);
    }
    let sources = terms
        .iter()
        .map(|term| term.iter().collect::<Vec<_>>())
        .collect::<Vec<_>>();

    let whole = project_in_blocks(&sources, &factor, &cap, 1, ops).unwrap();
    for (projection, source) in whole.iter().zip(&sources) {
        assert!(projection.indices().contains(&cap));
        let elements = projection.dims().iter().product::<usize>();
        assert_eq!(projection_elements(source, &factor).unwrap(), elements);
    }
    // More blocks than columns, uneven blocks, and one column per block.
    for blocks in [2, 3, 5, COLUMNS, 2 * COLUMNS] {
        let parts = project_in_blocks(&sources, &factor, &cap, blocks, ops).unwrap();
        assert_eq!(parts.len(), whole.len());
        for (part, whole) in parts.iter().zip(&whole) {
            assert_eq!(part.indices(), whole.indices());
            assert!(part.distance(whole).unwrap() < 1.0e-14, "{blocks} blocks");
        }
    }
    let chosen = project_terms_using(&sources, &factor, &cap, ops).unwrap();
    assert!(chosen[0].distance(&whole[0]).unwrap() < 1.0e-14);
}

#[test]
fn blocks_of_columns_give_the_projection_of_the_whole_basis() {
    let context = tensor4all_tensorbackend::ExecutionContext::Cpu(
        tensor4all_tensorbackend::default_cpu_execution_context(),
    );
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let session_ops = SessionViewLeaves::new(&mut session);
    let routes: [&dyn SrcOps<IdxTensor>; 2] = [&ContextSrcOps(&context), &session_ops];
    for ops in routes {
        let value = |k: usize| ((k * k + 3 * k) % 101) as f64 / 101.0 - 0.4;
        check_blocks(ops, value);
        // The basis enters conjugated, so the imaginary part matters.
        check_blocks(ops, |k| Complex64::new(value(k), value(k + 5)));
    }
}

#[test]
fn only_large_projections_are_divided() {
    let block = MIN_PROJECTION_BLOCK_ELEMENTS;
    assert_eq!(projection_blocks(0, 100), 1);
    assert_eq!(projection_blocks(2 * block - 1, 100), 1);
    assert_eq!(projection_blocks(3 * block, 100), 3);
    assert_eq!(projection_blocks(1000 * block, 100), 8);
    assert_eq!(projection_blocks(1000 * block, 5), 5);
}
