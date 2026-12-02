use crate::error::PartitionedTreeTNError;
use crate::partitioned_tree_tn::lanes_summaries::treetn_inner_scalar_on_session;
use crate::subdomain_tree_tn::ScalarKind;
use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
use tensor4all_treetn::{TreeTN, TreeTNOperationError};

#[test]
fn treetn_inner_scalar_on_session_returns_invalid_graph_on_site_network_mismatch() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let left = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(vec![s0], vec![1.0_f64, 2.0]).unwrap()],
        vec![0usize],
    )
    .unwrap();
    let right = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(vec![s1], vec![1.0_f64, 2.0]).unwrap()],
        vec![0usize],
    )
    .unwrap();

    let mut backend = CpuBackend::with_threads(1).unwrap();
    let mut session = Session::new(backend.engine_mut());
    let err = treetn_inner_scalar_on_session(&left, &right, Some(ScalarKind::F64), &mut session)
        .expect_err("mismatched site index networks must return InvalidGraph");
    assert!(
        matches!(
            err,
            PartitionedTreeTNError::TreeTN {
                source: TreeTNOperationError::InvalidGraph { .. },
            }
        ),
        "expected TreeTNOperationError::InvalidGraph, got {err:?}"
    );
}
