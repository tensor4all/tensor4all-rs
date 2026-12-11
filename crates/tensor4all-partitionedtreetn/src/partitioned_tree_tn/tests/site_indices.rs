use super::super::ensure_site_indices_match;
use crate::PartitionedTreeTNError;
use tensor4all_core::DynIndex;

#[test]
fn repeated_index_cannot_stand_in_for_a_distinct_site_index() {
    let first = DynIndex::new_dyn(2);
    let second = DynIndex::new_dyn(2);
    assert!(matches!(
        ensure_site_indices_match(&[first.clone(), second], &[first.clone(), first]),
        Err(PartitionedTreeTNError::SiteIndexMismatch)
    ));
}
