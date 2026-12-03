//! Derived-region metadata and refusal-by-default checks for
//! [`PartitionedTreeTN`](super::PartitionedTreeTN).
//!
//! A partition may carry a canonicalized list of [`DerivedRegion`] entries
//! describing subdomains whose values are not stored as patches because they
//! are derived from other regions by a caller-defined rule. Upstream records
//! and reports this metadata only; it never applies or verifies the derivation
//! rule.

use std::collections::HashSet;

use tensor4all_core::DynIndex;

use crate::error::{PartitionedTreeTNError, Result};
use crate::partitioned_tree_tn::coverage::{
    canonicalize_coverage, ensure_covered, validate_coverage,
};
use crate::projector::Projector;

/// Opaque caller-chosen identifier grouping related [`DerivedRegion`] entries.
///
/// Multiple tags may coexist on one [`PartitionedTreeTN`](super::PartitionedTreeTN).
/// Callers can strip all regions carrying a given tag with
/// [`PartitionedTreeTN::without_derived_tag`](super::PartitionedTreeTN::without_derived_tag).
///
/// # Examples
///
/// ```
/// use tensor4all_partitionedtreetn::DerivedTag;
///
/// let tag = DerivedTag(1);
/// assert_eq!(tag.0, 1);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DerivedTag(pub u64);

/// Whether a [`DerivedRegion`] represents an exact or approximate caller rule.
///
/// This enum is **caller metadata only**: upstream records and reports it
/// (for example in [`PartitionedTreeTNError::DerivedRegion`]), and never
/// applies or verifies the derivation rule.
///
/// # Examples
///
/// ```
/// use tensor4all_partitionedtreetn::DerivationKind;
///
/// assert_ne!(DerivationKind::Exact, DerivationKind::Approximate);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DerivationKind {
    /// The caller's derivation rule is exact (for example a symmetry relation).
    Exact,
    /// The caller's derivation rule is approximate (for example an extrapolation).
    Approximate,
}

/// Record of one unstored subdomain whose values are derived from other regions.
///
/// Every `target` in a partition's derived-region list is disjoint from all
/// stored patches, disjoint from all other derived `target`s, and inside the
/// partition's [`PartitionedTreeTN::coverage`](super::PartitionedTreeTN::coverage)
/// when coverage is explicit. Operations that would otherwise read an absent
/// patch as zero refuse with [`PartitionedTreeTNError::DerivedRegion`] when
/// they encounter a derived region.
///
/// # Examples
///
/// ```
/// use tensor4all_core::DynIndex;
/// use tensor4all_partitionedtreetn::{DerivationKind, DerivedRegion, DerivedTag, Projector};
///
/// let x = DynIndex::new_dyn(2);
/// let region = DerivedRegion {
///     target: Projector::from_pairs([(x.clone(), 1)])?,
///     sources: vec![Projector::from_pairs([(x, 0)])?],
///     tag: DerivedTag(1),
///     tag_name: "mirror".to_string(),
///     kind: DerivationKind::Exact,
/// };
/// assert_eq!(region.kind, DerivationKind::Exact);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DerivedRegion {
    /// The unstored subdomain described by this record.
    pub target: Projector,
    /// Source subdomains from which `target` is derived (caller metadata).
    pub sources: Vec<Projector>,
    /// Opaque caller-defined tag identifying the derivation rule or group.
    pub tag: DerivedTag,
    /// Human-readable name for `tag`, included in diagnostics.
    pub tag_name: String,
    /// Caller metadata classifying the rule as exact or approximate.
    pub kind: DerivationKind,
}

/// Canonicalize a list of derived regions: canonicalize each entry's `sources`
/// and sort entries deterministically by `target` using [`Projector::canonical_cmp`].
pub(crate) fn canonicalize_derived_regions(mut regions: Vec<DerivedRegion>) -> Vec<DerivedRegion> {
    for region in &mut regions {
        region.sources = canonicalize_coverage(std::mem::take(&mut region.sources));
    }
    regions.sort_by(|a, b| {
        a.target
            .canonical_cmp(&b.target)
            .then_with(|| a.tag.cmp(&b.tag))
            .then_with(|| a.tag_name.cmp(&b.tag_name))
    });
    regions
}

/// Validate a canonicalized list of derived regions against site indices,
/// optional coverage, and stored patches.
pub(crate) fn validate_derived_regions(
    regions: &[DerivedRegion],
    site_indices: Option<&[DynIndex]>,
    coverage: Option<&[Projector]>,
    stored_projectors: impl Iterator<Item = impl std::borrow::Borrow<Projector>>,
) -> Result<()> {
    let stored: Vec<Projector> = stored_projectors.map(|p| p.borrow().clone()).collect();

    if let Some(sites) = site_indices {
        let mut all_projectors = Vec::new();
        for region in regions {
            all_projectors.push(region.target.clone());
            all_projectors.extend(region.sources.iter().cloned());
        }
        validate_coverage(
            &all_projectors,
            Some(sites),
            std::iter::empty::<Projector>(),
        )?;
    }

    let targets: Vec<Projector> = regions.iter().map(|r| r.target.clone()).collect();
    if !Projector::are_disjoint(&targets) {
        return Err(PartitionedTreeTNError::OverlappingProjectors);
    }

    for region in regions {
        for patch in &stored {
            if region.target.intersection(patch).is_some() {
                return Err(PartitionedTreeTNError::OverlappingProjectors);
            }
        }
        ensure_covered(&region.target, coverage)?;
    }

    Ok(())
}

/// Build a [`PartitionedTreeTNError::DerivedRegion`] from a [`DerivedRegion`].
pub(crate) fn derived_region_error(region: &DerivedRegion) -> PartitionedTreeTNError {
    PartitionedTreeTNError::DerivedRegion {
        projector: region.target.clone(),
        tag: region.tag,
        tag_name: region.tag_name.clone(),
        kind: region.kind,
    }
}

/// Refuse with [`PartitionedTreeTNError::DerivedRegion`] if `derived_regions`
/// is non-empty, reporting the first entry in canonical order.
pub(crate) fn ensure_no_derived_regions(derived_regions: &[DerivedRegion]) -> Result<()> {
    if let Some(first) = derived_regions.first() {
        return Err(derived_region_error(first));
    }
    Ok(())
}

/// Refuse with [`PartitionedTreeTNError::DerivedRegion`] if `target` overlaps
/// any entry in `derived_regions`, reporting the first conflicting entry in
/// canonical order.
pub(crate) fn ensure_disjoint_from_derived(
    target: &Projector,
    derived_regions: &[DerivedRegion],
) -> Result<()> {
    for region in derived_regions {
        if target.intersection(&region.target).is_some() {
            return Err(derived_region_error(region));
        }
    }
    Ok(())
}

/// Check whether two operands' derived regions permit a contraction with
/// uncontracted `output_sites` and optional `wanted` output projectors.
///
/// When `wanted` is `None`, any derived region on either operand is refused.
/// When `wanted` is `Some(wanted_set)`, a derived region is refused if it
/// constrains any contracted index (absent from `output_sites`) or overlaps
/// any projector in `wanted_set`.
pub(crate) fn ensure_contraction_derived_allowed(
    left: &[DerivedRegion],
    right: &[DerivedRegion],
    output_sites: &[DynIndex],
    wanted: Option<&[Projector]>,
) -> Result<()> {
    if left.is_empty() && right.is_empty() {
        return Ok(());
    }
    let Some(wanted_set) = wanted else {
        ensure_no_derived_regions(left)?;
        ensure_no_derived_regions(right)?;
        return Ok(());
    };
    let output_set: HashSet<&DynIndex> = output_sites.iter().collect();
    for regions in [left, right] {
        for region in regions {
            let constrains_contracted = region
                .target
                .projected_indices()
                .any(|idx| !output_set.contains(idx));
            if constrains_contracted
                || wanted_set
                    .iter()
                    .any(|w| w.intersection(&region.target).is_some())
            {
                return Err(derived_region_error(region));
            }
        }
    }
    Ok(())
}

/// Re-validate `source_derived` on `mapped` per record and attach it if every
/// record remains valid on `mapped`'s site space and coverage.
pub(crate) fn preserve_derived_regions_after_map<V>(
    mapped: crate::partitioned_tree_tn::PartitionedTreeTN<V>,
    source_derived: &[DerivedRegion],
) -> Result<crate::partitioned_tree_tn::PartitionedTreeTN<V>>
where
    V: Clone + std::hash::Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    if source_derived.is_empty() {
        return Ok(mapped);
    }
    let site_indices = if let Some(template) = mapped.values().next() {
        let (sites, _) = template
            .data()
            .all_site_indices()
            .map_err(PartitionedTreeTNError::from)?;
        Some(sites)
    } else {
        None
    };
    for region in source_derived {
        if validate_derived_regions(
            std::slice::from_ref(region),
            site_indices.as_deref(),
            mapped.coverage(),
            mapped.projectors(),
        )
        .is_err()
        {
            return Err(derived_region_error(region));
        }
    }
    Ok(mapped.with_canonical_derived_regions(source_derived.to_vec()))
}
