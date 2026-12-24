use tensor4all_tensorbackend::CpuEngine;

use super::*;

/// Address of the basis buffer of a growth on a session.
fn address(growth: ProbeBatchGrowth<IdxTensor>) -> (ProbeBatchGrowth<IdxTensor>, *const f64) {
    let (growth, basis) = growth.take_session_basis();
    let basis = basis.unwrap();
    let BasisValues::F64(values) = &basis.q else {
        panic!("complex basis");
    };
    let address = values.as_ptr();
    (growth.with_session_basis(basis), address)
}

/// A step appends to the buffer of the previous one instead of copying it (#1900).
#[test]
fn growth_reuses_the_basis_buffer() {
    let left = [DynIndex::new_dyn(8)];
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let mut step = |previous, column: usize| {
        let batch = DynIndex::new_dyn(1);
        let mut values = vec![0.0_f64; 8];
        values[column] = 1.0;
        let sketch =
            IdxTensor::from_dense_compact(vec![left[0].clone(), batch.clone()], values).unwrap();
        grow_src_batch_on_session(&mut session, previous, &sketch, &batch, &left).unwrap()
    };
    let (growth, basis) = step(None, 0).take_session_basis();
    let mut basis = basis.unwrap();
    let BasisValues::F64(values) = &mut basis.q else {
        panic!("complex basis");
    };
    // With room for all columns no step has a reason to move the buffer.
    values.reserve_exact(64);
    let (mut growth, start) = address(growth.with_session_basis(basis));
    for column in 1..8 {
        let (next, now) = address(step(Some(growth), column));
        assert_eq!(next.rank, column + 1);
        assert_eq!(now, start, "step {column} moved the basis");
        growth = next;
    }
}
