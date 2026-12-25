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

/// The estimate leaves the inverse of the whole right factor in the growth value,
/// and a step hands it on.
#[test]
fn growth_keeps_the_inverse_between_estimates() {
    let left = [DynIndex::new_dyn(6)];
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let mut growth = None;
    for step in 0..3 {
        let batch = DynIndex::new_dyn(2);
        let mut values = vec![0.25_f64; 12];
        values[2 * step] = 2.0;
        values[6 + 2 * step + 1] = -3.0;
        let sketch =
            IdxTensor::from_dense_compact(vec![left[0].clone(), batch.clone()], values).unwrap();
        let mut next =
            grow_src_batch_on_session(&mut session, growth, &sketch, &batch, &left).unwrap();
        let rank = |growth: &mut ProbeBatchGrowth<IdxTensor>| {
            let kept = growth.take_inverse_adjoint();
            let rank = match &kept {
                Some(InverseAdjoint::F64(kept)) => kept.nrows(),
                Some(InverseAdjoint::C64(_)) => panic!("complex inverse"),
                None => 0,
            };
            growth.set_inverse_adjoint(kept);
            rank
        };
        assert_eq!(rank(&mut next), 2 * step);
        src_batch_error_estimate_on_session(&mut session, &mut next).unwrap();
        assert_eq!(rank(&mut next), 2 * step + 2);
        growth = Some(next);
    }
}
