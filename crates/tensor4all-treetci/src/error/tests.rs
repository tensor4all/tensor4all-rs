use super::*;

#[test]
fn variant_displays_are_stable() {
    assert_eq!(
        TreeTciError::InvalidGraph {
            message: "disconnected".to_string(),
        }
        .to_string(),
        "invalid tree-TCI graph: disconnected"
    );
    assert_eq!(
        TreeTciError::IndexOutOfBounds {
            message: "site 3".to_string(),
        }
        .to_string(),
        "index out of bounds: site 3"
    );
    assert_eq!(
        TreeTciError::from(anyhow::anyhow!("backend failed")).to_string(),
        "tree-TCI operation failed: backend failed"
    );
}

#[test]
fn from_conversions_preserve_source() {
    let e = TreeTciError::from(anyhow::anyhow!("root cause"));
    assert_eq!(
        <dyn std::error::Error>::source(&e).unwrap().to_string(),
        "root cause"
    );

    let dyn_err =
        TreeTciError::from(tensor4all_core::IdxTensorError::NaNInput { operation: "test" });
    assert!(dyn_err.to_string().contains("tree-TCI operation failed"));
}

#[test]
fn from_treetn_operation_error_preserves_source() {
    let e = TreeTciError::from(tensor4all_treetn::TreeTNOperationError::from(
        anyhow::anyhow!("treetn root cause"),
    ));
    assert!(e.to_string().contains("tree-TCI operation failed"));
    let source = <dyn std::error::Error>::source(&e).unwrap().to_string();
    assert!(source.contains("TreeTN operation failed: treetn root cause"));
}

#[test]
fn start_and_cache_variants_display_and_keep_their_source() {
    assert_eq!(
        TreeTciError::ZeroStart.to_string(),
        "initial pivots must not all evaluate to zero"
    );
    assert_eq!(
        TreeTciError::NonFiniteStart { pivot: 2 }.to_string(),
        "initial pivot 2 evaluated to a non-finite value or magnitude"
    );
    let e = TreeTciError::CacheKey {
        source: tensor4all_core::CacheKeyError::SideKeyUnsupported { key_type: "U256" },
    };
    let source = <dyn std::error::Error>::source(&e).unwrap();
    assert!(source
        .downcast_ref::<tensor4all_core::CacheKeyError>()
        .is_some());
    assert!(e
        .to_string()
        .starts_with("tree-TCI evaluation cache cannot key"));
}
