//! Coverage metadata and set algebra for [`PartitionedTreeTN`](super::PartitionedTreeTN).
//!
//! A partition's optional coverage is a canonicalized list of [`Projector`]s
//! describing the region on which the partition is defined:
//! - inside the coverage, an absent patch is an exact zero;
//! - outside the coverage, the value is unknown (uncomputed);
//! - `None` means the partition is defined everywhere.

use rustc_hash::FxHashMap;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fmt::Debug;
use std::hash::Hash;

use tensor4all_core::DynIndex;

use crate::error::{PartitionedTreeTNError, Result};
use crate::partitioned_tree_tn::PartitionedTreeTN;
use crate::projector::{canonical_index_cmp, Projector};

/// Canonicalize a list of coverage projectors: deterministic order, no duplicates.
pub(crate) fn canonicalize_coverage(mut coverage: Vec<Projector>) -> Vec<Projector> {
    coverage.sort_by(Projector::canonical_cmp);
    coverage.dedup();
    coverage
}

/// Return a deterministic sub-projector of `target` not covered by the union
/// of `coverage`, or `None` when `target` is completely covered.
///
/// Uses depth-first branching over the highest-frequency projected site among
/// active covers, pruning any branch covered by a single projector and
/// returning immediately on the first uncovered branch.
pub(crate) fn first_uncovered_in(target: &Projector, coverage: &[Projector]) -> Option<Projector> {
    let (witness, _) = first_uncovered_in_counted(target, coverage);
    witness
}

pub(crate) fn first_uncovered_in_counted(
    target: &Projector,
    coverage: &[Projector],
) -> (Option<Projector>, usize) {
    let active: Vec<&Projector> = coverage
        .iter()
        .filter(|cov| target.is_compatible_with(cov))
        .collect();
    if active.is_empty() {
        return (Some(target.clone()), 0);
    }
    if active.iter().any(|cov| target.is_subset_of(cov)) {
        return (None, 0);
    }
    let mut current = target.clone();
    let mut visits = 0;
    let witness = first_uncovered_dfs(&mut current, &active, &mut visits);
    (witness, visits)
}

fn first_uncovered_dfs(
    current: &mut Projector,
    active: &[&Projector],
    visits: &mut usize,
) -> Option<Projector> {
    *visits += 1;
    // Pick the unfixed site index referenced by the largest number of active
    // covers, tie-breaking deterministically by canonical index order.
    let mut counts: FxHashMap<&DynIndex, usize> = FxHashMap::default();
    for cov in active {
        for idx in cov.projected_indices() {
            if !current.is_projected_at(idx) {
                *counts.entry(idx).or_insert(0) += 1;
            }
        }
    }

    let mut best: Option<(&DynIndex, usize)> = None;
    for (idx, count) in counts {
        let better = match best {
            None => true,
            Some((best_idx, best_count)) => {
                count > best_count
                    || (count == best_count && canonical_index_cmp(idx, best_idx) == Ordering::Less)
            }
        };
        if better {
            best = Some((idx, count));
        }
    }

    let (split_idx, _) = best?;
    let split_idx = split_idx.clone();
    let dim = split_idx.dim;

    let mut by_val: FxHashMap<usize, Vec<&Projector>> = FxHashMap::default();
    let mut wildcards: Vec<&Projector> = Vec::new();
    for &cov in active {
        match cov.get(&split_idx) {
            Some(v) => by_val.entry(v).or_default().push(cov),
            None => wildcards.push(cov),
        }
    }

    // Fast witness: if no wildcard cover leaves `split_idx` free and some
    // coordinate `v` has no cover fixing `split_idx = v`, return immediately.
    if wildcards.is_empty() && by_val.len() < dim {
        for v in 0..dim {
            if !by_val.contains_key(&v) {
                let mut witness = current.clone();
                let _ = witness.insert(split_idx, v);
                return Some(witness);
            }
        }
    }

    for v in 0..dim {
        let _ = current.insert(split_idx.clone(), v);
        let matching = by_val.remove(&v).unwrap_or_default();
        let covered = matching.iter().any(|cov| current.is_subset_of(cov));
        if !covered {
            let mut child_active = matching;
            child_active.extend(wildcards.iter().copied());
            if child_active.is_empty() {
                let witness = current.clone();
                current.remove(&split_idx);
                return Some(witness);
            }
            if let Some(witness) = first_uncovered_dfs(current, &child_active, visits) {
                current.remove(&split_idx);
                return Some(witness);
            }
        }
        current.remove(&split_idx);
    }

    None
}

/// Return whether `target` is completely covered by the union of `coverage`.
pub(crate) fn projector_covered_by(target: &Projector, coverage: &[Projector]) -> bool {
    first_uncovered_in(target, coverage).is_none()
}

/// Return whether a pairwise-disjoint `coverage` completely covers the full
/// domain (`Projector::new()`).
///
/// # Precondition
///
/// Callers must guarantee that `coverage` is pairwise disjoint (for example
/// via [`Projector::are_disjoint`]).
///
/// When all projected indices have dimension 1 or 2, decides full coverage in
/// `O(sum |p| + k_max)` time and `O(k_max)` memory using an exact carry-bit
/// binary volume sum with zero overflow for arbitrary depth `k_max`. Falls
/// back to [`projector_covered_by`] when any projected index has `dim > 2` or
/// `dim == 0`.
pub(crate) fn projector_covered_by_disjoint(coverage: &[Projector]) -> bool {
    if coverage.is_empty() {
        return false;
    }

    let mut depths: Vec<usize> = Vec::with_capacity(coverage.len());
    let mut max_depth: usize = 0;

    for projector in coverage {
        let mut binary_depth: usize = 0;
        for (idx, _) in projector.iter() {
            match idx.dim {
                1 => {}
                2 => binary_depth += 1,
                _ => return projector_covered_by(&Projector::new(), coverage),
            }
        }
        if binary_depth == 0 {
            return true;
        }
        if binary_depth > max_depth {
            max_depth = binary_depth;
        }
        depths.push(binary_depth);
    }

    // Carry-bit radix accumulator: `bits[b]` represents `2^(-b)`, so `bits[0]`
    // represents volume `1`. Adding `2^(-k)` flips `bits[k]` and propagates
    // carries toward `0`.
    let mut bits = vec![false; max_depth + 1];
    for depth in depths {
        let mut pos = depth;
        while bits[pos] {
            bits[pos] = false;
            if pos == 0 {
                return false;
            }
            pos -= 1;
        }
        bits[pos] = true;
    }

    bits[0] && bits[1..].iter().all(|&b| !b)
}

/// Decompose the union of `coverage` into pairwise-disjoint projectors in
/// canonical order.
pub(crate) fn disjoint_cover(coverage: &[Projector]) -> Vec<Projector> {
    let mut cells: Vec<Projector> = Vec::new();
    for cov in coverage {
        let mut pending = vec![cov.clone()];
        for cell in &cells {
            pending = pending
                .into_iter()
                .flat_map(|piece| match piece.split_by(cell) {
                    Some(pieces) => pieces.into_iter().skip(1).collect(),
                    None => vec![piece],
                })
                .collect();
        }
        cells.extend(pending);
    }
    cells.sort_by(Projector::canonical_cmp);
    cells
}

/// Ensure `target` lies completely inside `coverage` (`None` covers everything).
pub(crate) fn ensure_covered(target: &Projector, coverage: Option<&[Projector]>) -> Result<()> {
    let Some(cov) = coverage else {
        return Ok(());
    };
    if let Some(offending) = first_uncovered_in(target, cov) {
        return Err(PartitionedTreeTNError::OutsideCoverage {
            projector: offending,
        });
    }
    Ok(())
}

/// Intersect two optional coverages.
///
/// `None` represents the whole domain, so `None ∩ Some(c) = Some(c)` and
/// `None ∩ None = None`.
pub(crate) fn intersect_coverages(
    left: Option<&[Projector]>,
    right: Option<&[Projector]>,
) -> Option<Vec<Projector>> {
    match (left, right) {
        (None, None) => None,
        (Some(l), None) => Some(canonicalize_coverage(l.to_vec())),
        (None, Some(r)) => Some(canonicalize_coverage(r.to_vec())),
        (Some(l), Some(r)) => {
            let mut out = Vec::new();
            for p in l {
                for q in r {
                    if let Some(inter) = p.intersection(q) {
                        out.push(inter);
                    }
                }
            }
            Some(canonicalize_coverage(out))
        }
    }
}

/// Refine an optional coverage onto a layout by intersecting with `layout`.
pub(crate) fn refine_coverage(
    coverage: Option<&[Projector]>,
    layout: &[Projector],
) -> Option<Vec<Projector>> {
    let cov = coverage?;
    intersect_coverages(Some(cov), Some(layout))
}

/// Derive the output coverage of contracting two partitions with optional
/// coverages, given the contraction's uncontracted `output_sites`.
///
/// Conservative rule: if either operand's coverage contains a projector that
/// constrains any contracted index (an index absent from `output_sites`),
/// returns [`PartitionedTreeTNError::OutsideCoverage`] naming the first such
/// projector in canonical order. Otherwise every coverage projector lives on
/// `output_sites`, and the output coverage is their intersection.
pub(crate) fn derive_contraction_coverage(
    left: Option<&[Projector]>,
    right: Option<&[Projector]>,
    output_sites: &[DynIndex],
) -> Result<Option<Vec<Projector>>> {
    let output_set: HashSet<&DynIndex> = output_sites.iter().collect();
    for cov in [left, right].into_iter().flatten() {
        for projector in cov {
            if projector
                .projected_indices()
                .any(|index| !output_set.contains(index))
            {
                return Err(PartitionedTreeTNError::OutsideCoverage {
                    projector: projector.clone(),
                });
            }
        }
    }
    Ok(intersect_coverages(left, right))
}

/// Validate a coverage list against a partition's site space and stored patches.
pub(crate) fn validate_coverage(
    coverage: &[Projector],
    site_indices: Option<&[DynIndex]>,
    stored_projectors: impl Iterator<Item = impl std::borrow::Borrow<Projector>>,
) -> Result<()> {
    if let Some(sites) = site_indices {
        let dims: HashMap<&DynIndex, usize> = sites.iter().map(|idx| (idx, idx.dim)).collect();
        for projector in coverage {
            for (index, &value) in projector.iter() {
                let Some(&dim) = dims.get(index) else {
                    return Err(PartitionedTreeTNError::ProjectorIndexNotFound {
                        index: index.clone(),
                    });
                };
                if dim != index.dim {
                    return Err(PartitionedTreeTNError::SiteIndexMismatch);
                }
                if value >= dim {
                    return Err(PartitionedTreeTNError::ProjectorCoordinateOutOfBounds {
                        index: index.clone(),
                        value,
                        dim,
                    });
                }
            }
        }
    }

    for stored in stored_projectors {
        ensure_covered(stored.borrow(), Some(coverage))?;
    }
    Ok(())
}

impl<V> PartitionedTreeTN<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    /// Preserve `coverage` on `self` when `coverage` remains valid on `self`'s
    /// site space, rejecting any stored patch projector that reaches outside it.
    ///
    /// If `coverage` is `None`, or if `coverage` references a site index no
    /// longer compatible with `self`'s site space, returns `self` with no
    /// coverage.
    pub(crate) fn preserve_compatible_coverage(
        self,
        coverage: Option<&[Projector]>,
    ) -> Result<Self> {
        self.transport_coverage(coverage, false)
    }

    /// Like [`Self::preserve_compatible_coverage`], but returns
    /// [`PartitionedTreeTNError::CoverageSiteSpaceChanged`] instead of dropping
    /// coverage when `coverage` is `Some` and no longer fits `self`'s site space.
    pub(crate) fn transport_coverage_strict(self, coverage: Option<&[Projector]>) -> Result<Self> {
        self.transport_coverage(coverage, true)
    }

    fn transport_coverage(self, coverage: Option<&[Projector]>, strict: bool) -> Result<Self> {
        let Some(cov) = coverage else {
            return Ok(self);
        };
        let site_indices = if let Some(template) = self.data.values().next() {
            let (sites, _) = template
                .data()
                .all_site_indices()
                .map_err(PartitionedTreeTNError::from)?;
            Some(sites)
        } else {
            None
        };
        if validate_coverage(
            cov,
            site_indices.as_deref(),
            std::iter::empty::<&Projector>(),
        )
        .is_ok()
        {
            for (projector, _) in self.iter() {
                ensure_covered(projector, Some(cov))?;
            }
            return Ok(self.with_canonical_coverage(Some(cov.to_vec())));
        }
        if strict {
            return Err(PartitionedTreeTNError::CoverageSiteSpaceChanged);
        }
        Ok(self)
    }
}

#[cfg(test)]
mod tests;
