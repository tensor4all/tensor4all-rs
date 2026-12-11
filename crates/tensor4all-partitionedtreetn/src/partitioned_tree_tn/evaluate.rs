//! Point evaluation of a partition.

use std::collections::HashMap;
use std::fmt::Debug;
use std::hash::{BuildHasherDefault, Hash, Hasher};

use hataori_tenferro::TenferroLanes;
use num_complex::{Complex32, Complex64};
use tensor4all_core::{AnyScalar, ColMajorArrayRef, DynIndex};
use tensor4all_treetn::{
    CachedEvaluatorOptions, CachedEvaluatorPlan, EvaluationHint, TreeTNCachedEvaluator,
};

use super::lanes_map::run_in_lanes_lpt;
use super::{derived_region_error, PartitionedTreeTN};
use crate::error::{PartitionedTreeTNError, Result};
use crate::lpt::WorkCost;
use crate::projector::Projector;
use crate::subdomain_tree_tn::{ScalarKind, SubDomainTreeTN};

/// Hash of the values a point takes on `rows`, computed straight from the
/// point with a fixed multiplicative mix (no allocation, no per-call seed).
fn hash_values(values: impl Iterator<Item = usize>) -> u64 {
    let mut hash = 0x9e37_79b9_7f4a_7c15_u64;
    for value in values {
        hash = (hash.rotate_left(5) ^ value as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    // Spread the high bits down: the table indexes by the low bits.
    hash ^ (hash >> 32)
}

/// Hasher for keys that are already hashed `u64`s: passes the key through.
///
/// The lookup tables insert and probe `u64` keys only, so every hash takes
/// the [`Hasher::write_u64`] fast path and the state is the key itself. The
/// byte path folds the bytes with the mix of `hash_values` instead of
/// panicking, which keeps the hasher a total implementation of [`Hasher`]
/// without changing a single `u64` hash.
#[derive(Default)]
struct PassThroughHasher(u64);

impl Hasher for PassThroughHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(byte)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }
}

/// Patches of one group by the hash of their fixed values. A bucket holds the
/// patches whose values collide; a lookup confirms the values element-wise.
type PatchLookup = HashMap<u64, Vec<(Box<[usize]>, usize)>, BuildHasherDefault<PassThroughHasher>>;

/// Finds the patch of a partition that covers a point, by hashing.
///
/// Patches are grouped by the rows (site positions) their projectors fix;
/// within a group the fixed values identify the patch. A point is looked up
/// once per group, hashing as many coordinates as the group fixes, until a
/// group matches; the patches are disjoint, so at most one does. The cost per
/// point is therefore at most the total size of the distinct fixed-site
/// sets, independent of how many patches share a set: a layout whose patches
/// all fix the same sites costs one lookup, while an irregular layout can
/// have as many sets as patches.
pub(crate) struct PatchLocator<'a, V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    patches: Vec<&'a SubDomainTreeTN<V>>,
    groups: Vec<(Vec<usize>, PatchLookup)>,
}

impl<'a, V> PatchLocator<'a, V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    /// A locator over the patches of `partition` in canonical order, with
    /// `positions` mapping each site index to its row in a point.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::SiteIndexMismatch`] when a projector
    /// fixes an index absent from `positions`.
    pub(crate) fn new(
        partition: &'a PartitionedTreeTN<V>,
        positions: &HashMap<&DynIndex, usize>,
    ) -> Result<Self> {
        Self::from_patches(partition.ordered_patches(), positions)
    }

    fn from_patches(
        patches: Vec<&'a SubDomainTreeTN<V>>,
        positions: &HashMap<&DynIndex, usize>,
    ) -> Result<Self> {
        let mut groups: HashMap<Vec<usize>, PatchLookup> = HashMap::new();
        for (patch_id, patch) in patches.iter().enumerate() {
            let mut entries: Vec<(usize, usize)> = patch
                .projector()
                .iter()
                .map(|(index, &value)| {
                    positions
                        .get(index)
                        .map(|&row| (row, value))
                        .ok_or(PartitionedTreeTNError::SiteIndexMismatch)
                })
                .collect::<Result<_>>()?;
            entries.sort_unstable();
            let (rows_fixed, fixed_values): (Vec<usize>, Vec<usize>) = entries.into_iter().unzip();
            let hash = hash_values(fixed_values.iter().copied());
            groups
                .entry(rows_fixed)
                .or_default()
                .entry(hash)
                .or_default()
                .push((fixed_values.into_boxed_slice(), patch_id));
        }
        let mut groups: Vec<(Vec<usize>, PatchLookup)> = groups.into_iter().collect();
        groups.sort_by(|left, right| left.0.cmp(&right.0));
        Ok(Self { patches, groups })
    }

    /// The id of the patch covering the point `column` (one value per row),
    /// or `None` when no patch covers it.
    pub(crate) fn owner(&self, column: &[usize]) -> Option<usize> {
        self.groups.iter().find_map(|(rows_fixed, lookup)| {
            let hash = hash_values(rows_fixed.iter().map(|&row| column[row]));
            lookup
                .get(&hash)?
                .iter()
                .find(|(fixed_values, _)| {
                    rows_fixed
                        .iter()
                        .zip(fixed_values.iter())
                        .all(|(&row, &value)| column[row] == value)
                })
                .map(|&(_, patch_id)| patch_id)
        })
    }

    /// The patch with id `patch_id`.
    pub(crate) fn patch(&self, patch_id: usize) -> &'a SubDomainTreeTN<V> {
        self.patches[patch_id]
    }
}

fn invalid(reason: &'static str) -> PartitionedTreeTNError {
    PartitionedTreeTNError::InvalidOptions {
        operation: "PartitionedTreeTN::evaluate_batched",
        reason,
    }
}

fn invalid_on_lanes(reason: &'static str) -> PartitionedTreeTNError {
    PartitionedTreeTNError::InvalidOptions {
        operation: "PartitionedTreeTN::evaluate_batched_on_lanes",
        reason,
    }
}

impl<V> PartitionedTreeTN<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    /// Evaluate the partition at many points.
    ///
    /// Each point is evaluated by the one patch whose projector it satisfies,
    /// through that patch's [`TreeTN::evaluate`](tensor4all_treetn::TreeTN::evaluate).
    /// A point that no patch covers evaluates to zero, because a partition
    /// treats an absent patch as zero. The patches are disjoint, so no point
    /// is covered twice.
    ///
    /// The owning patch of a point is found by hashing: patches are grouped by
    /// the set of sites their projectors fix, and a point is looked up once per
    /// group until one matches. The cost per point is at most the total size
    /// of the distinct fixed-site sets, independent of how many patches share
    /// a set; an irregular layout can have as many sets as patches. Points of
    /// one patch are evaluated together with one evaluator.
    ///
    /// # Arguments
    ///
    /// * `indices` - Every site index of the partition exactly once, in the
    ///   order of the rows of `values`; the dimension must match the
    ///   partition's.
    /// * `values` - Column-major array of shape `[indices.len(), n_points]`;
    ///   `values.get(&[i, p])` is the value of `indices[i]` at point `p`, below
    ///   that index's dimension.
    ///
    /// # Returns
    ///
    /// One value per point, in point order: real ([`AnyScalar::new_real`]
    /// representation) for a real partition, complex for a complex one. An
    /// empty partition has no dtype and no site space: it checks `values`
    /// against `indices` (shape, repeated indices, bounds), not against a site
    /// space, and returns real zeros.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when any
    /// patch carries implicit-identity nodes.
    ///
    /// Returns [`PartitionedTreeTNError::DerivedRegion`] when any evaluation point falls in a derived region.
    ///
    /// Returns [`PartitionedTreeTNError::InvalidOptions`] when `values` is not
    /// two-dimensional, its row count differs from `indices.len()`, `indices`
    /// repeats an index, or a value is out of bounds (checked for every point,
    /// covered or not); [`PartitionedTreeTNError::SiteIndexMismatch`] when
    /// `indices` is not the partition's site space or a dimension differs;
    /// [`PartitionedTreeTNError::OutsideCoverage`] when the partition carries a
    /// [`Self::coverage`] and any requested point lies outside it (leaving the
    /// partition untouched); and [`PartitionedTreeTNError::TreeTN`] when a
    /// patch evaluation fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{ColMajorArrayRef, DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// // f(x, y) = 10 x + y on a 2 x 3 grid, stored only on the patch x = 1.
    /// let (x, y) = (DynIndex::new_dyn(2), DynIndex::new_dyn(3));
    /// let values: Vec<f64> = (0..6).map(|i| (10 * (i % 2) + i / 2) as f64).collect();
    /// let tensor = IdxTensor::from_dense(vec![x.clone(), y.clone()], values)?;
    /// let tree = TreeTN::from_tensors(vec![tensor], vec![0usize])?;
    /// let patch = SubDomainTreeTN::new(tree, Projector::from_pairs([(x.clone(), 1)])?)?;
    /// let partition = PartitionedTreeTN::from_subdomain(patch)?;
    ///
    /// // Rows follow `indices` (here y before x); the point x = 0 is not
    /// // covered by any patch and evaluates to zero.
    /// let points = [2usize, 1, 0, 0];
    /// let shape = [2usize, 2];
    /// let result = partition
    ///     .evaluate_batched(&[y, x], ColMajorArrayRef::new(&points, &shape)?)?;
    /// assert_eq!(result[0].real(), 12.0);
    /// assert_eq!(result[1].real(), 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn evaluate_batched(
        &self,
        indices: &[DynIndex],
        values: ColMajorArrayRef<'_, usize>,
    ) -> Result<Vec<AnyScalar>> {
        self.ensure_no_implicit_identity("evaluate_batched")?;
        let &[rows, n_points] = values.shape() else {
            return Err(invalid("values must be a two-dimensional array"));
        };
        if rows != indices.len() {
            return Err(invalid(
                "values must have one row per index (shape [indices.len(), n_points])",
            ));
        }
        let mut positions: HashMap<&DynIndex, usize> = HashMap::with_capacity(rows);
        for (row, index) in indices.iter().enumerate() {
            if positions.insert(index, row).is_some() {
                return Err(invalid("indices must list every site index exactly once"));
            }
        }
        let data = values.data();
        for (row, index) in indices.iter().enumerate() {
            if (0..n_points).any(|point| data[row + point * rows] >= index.dim) {
                return Err(invalid("a point value is out of bounds for its site index"));
            }
        }

        let patches: Vec<&SubDomainTreeTN<V>> = self.ordered_patches();
        if let Some(template) = patches.first() {
            let (sites, _) = template.data().all_site_indices()?;
            if sites.len() != rows {
                return Err(PartitionedTreeTNError::SiteIndexMismatch);
            }
            for site in &sites {
                match positions.get(site) {
                    Some(&row) if indices[row].dim == site.dim => {}
                    _ => return Err(PartitionedTreeTNError::SiteIndexMismatch),
                }
            }
        }

        if let Some(cov) = self.coverage() {
            for point in 0..n_points {
                let col = &data[point * rows..(point + 1) * rows];
                let covered = cov.iter().any(|projector| {
                    projector
                        .iter()
                        .all(|(idx, &val)| positions.get(idx).is_some_and(|&row| col[row] == val))
                });
                if !covered {
                    let offending = Projector::from_entries(
                        indices
                            .iter()
                            .enumerate()
                            .map(|(row, idx)| (idx.clone(), col[row])),
                    );
                    return Err(PartitionedTreeTNError::OutsideCoverage {
                        projector: offending,
                    });
                }
            }
        }

        if !self.derived_regions().is_empty() {
            for point in 0..n_points {
                let col = &data[point * rows..(point + 1) * rows];
                for region in self.derived_regions() {
                    let matches = region
                        .target
                        .iter()
                        .all(|(idx, &val)| positions.get(idx).is_some_and(|&row| col[row] == val));
                    if matches {
                        return Err(derived_region_error(region));
                    }
                }
            }
        }

        let Some(template) = patches.first() else {
            return Ok(vec![AnyScalar::new_real(0.0); n_points]);
        };

        let locator = PatchLocator::from_patches(patches.clone(), &positions)?;
        let mut owned: Vec<Vec<usize>> = vec![Vec::new(); patches.len()];
        for point in 0..n_points {
            if let Some(patch_id) = locator.owner(&data[point * rows..(point + 1) * rows]) {
                owned[patch_id].push(point);
            }
        }

        let zero = match template.scalar_kind()? {
            Some(ScalarKind::C32 | ScalarKind::C64) => AnyScalar::new_complex(0.0, 0.0),
            _ => AnyScalar::new_real(0.0),
        };
        let mut result = vec![zero; n_points];
        let mut columns = Vec::new();
        for (patch, points) in patches.iter().zip(&owned) {
            if points.is_empty() {
                continue;
            }
            columns.clear();
            for &point in points {
                columns.extend_from_slice(&data[point * rows..(point + 1) * rows]);
            }
            let shape = [rows, points.len()];
            let batch = ColMajorArrayRef::new(&columns, &shape).map_err(|source| {
                PartitionedTreeTNError::TensorConstruction {
                    source: anyhow::Error::new(source),
                }
            })?;
            let patch_values = patch.data().evaluator(indices)?.evaluate_batched(batch)?;
            for (&point, value) in points.iter().zip(patch_values) {
                result[point] = value;
            }
        }
        Ok(result)
    }

    /// Evaluate the partition at many points on caller-owned scheduler lanes.
    ///
    /// This is the lanes counterpart of [`Self::evaluate_batched`]: points are
    /// validated and binned to their owning patches in canonical order, and
    /// non-empty patch batches are evaluated in parallel over `lanes` through
    /// [`TreeTNCachedEvaluator::evaluate_batched_typed_on_session`] with one
    /// explicit [`Session`](tensor4all_tensorbackend::explicit::Session) per
    /// lane item, never entering the process-global backend. Results are
    /// reassembled in point order on the caller thread so outputs are
    /// bit-identical across lane counts (`1`, `2`, `4`, ...) for `f64`,
    /// `Complex64`, `f32`, and `Complex32` (with exact `0.0` on absent
    /// patches), while multi-node contractions agree with
    /// [`Self::evaluate_batched`] up to floating-point contraction order
    /// (`TreeTNCachedEvaluator` batched contractions versus `TreeTNEvaluator`
    /// per-point contractions).
    ///
    /// # Arguments
    ///
    /// * `indices` - Every site index of the partition exactly once, in the
    ///   order of the rows of `values`; the dimension must match the
    ///   partition's.
    /// * `values` - Column-major array of shape `[indices.len(), n_points]`;
    ///   `values.get(&[i, p])` is the value of `indices[i]` at point `p`, below
    ///   that index's dimension.
    /// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
    ///
    /// # Returns
    ///
    /// One value per point, in point order: real ([`AnyScalar::new_real`]
    /// representation) for a real partition, complex for a complex one. An
    /// empty partition has no dtype and no site space: it checks `values`
    /// against `indices` (shape, repeated indices, bounds), not against a site
    /// space, and returns real zeros.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when any
    /// patch carries implicit-identity nodes.
    ///
    /// Returns [`PartitionedTreeTNError::InvalidOptions`] when `values` is not
    /// two-dimensional, its row count differs from `indices.len()`, `indices`
    /// repeats an index, or a value is out of bounds (checked for every point,
    /// covered or not); [`PartitionedTreeTNError::SiteIndexMismatch`] when
    /// `indices` is not the partition's site space or a dimension differs;
    /// [`PartitionedTreeTNError::OutsideCoverage`] when the partition carries a
    /// [`Self::coverage`] and any requested point lies outside it (leaving the
    /// partition untouched); [`PartitionedTreeTNError::DerivedRegion`] when any
    /// requested point falls in a derived region; [`PartitionedTreeTNError::LaneFanOut`] when the
    /// lane executor fails; [`PartitionedTreeTNError::TensorConstruction`] when
    /// constructing a per-patch batch view fails; and
    /// [`PartitionedTreeTNError::TreeTN`] (first error in canonical patch
    /// order) when a patch evaluation fails, including explicit-`Session`
    /// operand refusals (structured/diagonal, gradient-tracking, or
    /// device-resident patch tensors).
    ///
    /// # Examples
    ///
    /// ```
    /// use hataori_tenferro::TenferroLanes;
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_core::{ColMajorArrayRef, DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// // f(x, y) = 10 x + y on a 2 x 3 grid, stored only on the patch x = 1.
    /// let (x, y) = (DynIndex::new_dyn(2), DynIndex::new_dyn(3));
    /// let values: Vec<f64> = (0..6).map(|i| (10 * (i % 2) + i / 2) as f64).collect();
    /// let tensor = IdxTensor::from_dense(vec![x.clone(), y.clone()], values)?;
    /// let tree = TreeTN::from_tensors(vec![tensor], vec![0usize])?;
    /// let patch = SubDomainTreeTN::new(tree, Projector::from_pairs([(x.clone(), 1)])?)?;
    /// let partition = PartitionedTreeTN::from_subdomain(patch)?;
    /// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
    ///
    /// // Rows follow `indices` (here y before x); the point x = 0 is not
    /// // covered by any patch and evaluates to zero.
    /// let points = [2usize, 1, 0, 0];
    /// let shape = [2usize, 2];
    /// let result = partition.evaluate_batched_on_lanes(
    ///     &[y, x],
    ///     ColMajorArrayRef::new(&points, &shape)?,
    ///     &mut lanes,
    /// )?;
    /// assert_eq!(result[0].real(), 12.0);
    /// assert_eq!(result[1].real(), 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn evaluate_batched_on_lanes(
        &self,
        indices: &[DynIndex],
        values: ColMajorArrayRef<'_, usize>,
        lanes: &mut TenferroLanes,
    ) -> Result<Vec<AnyScalar>> {
        self.ensure_no_implicit_identity("evaluate_batched_on_lanes")?;
        let &[rows, n_points] = values.shape() else {
            return Err(invalid_on_lanes("values must be a two-dimensional array"));
        };
        if rows != indices.len() {
            return Err(invalid_on_lanes(
                "values must have one row per index (shape [indices.len(), n_points])",
            ));
        }
        let mut positions: HashMap<&DynIndex, usize> = HashMap::with_capacity(rows);
        for (row, index) in indices.iter().enumerate() {
            if positions.insert(index, row).is_some() {
                return Err(invalid_on_lanes(
                    "indices must list every site index exactly once",
                ));
            }
        }
        let data = values.data();
        for (row, index) in indices.iter().enumerate() {
            if (0..n_points).any(|point| data[row + point * rows] >= index.dim) {
                return Err(invalid_on_lanes(
                    "a point value is out of bounds for its site index",
                ));
            }
        }

        let patches: Vec<&SubDomainTreeTN<V>> = self.ordered_patches();
        if let Some(template) = patches.first() {
            let (sites, _) = template.data().all_site_indices()?;
            if sites.len() != rows {
                return Err(PartitionedTreeTNError::SiteIndexMismatch);
            }
            for site in &sites {
                match positions.get(site) {
                    Some(&row) if indices[row].dim == site.dim => {}
                    _ => return Err(PartitionedTreeTNError::SiteIndexMismatch),
                }
            }
        }

        if let Some(cov) = self.coverage() {
            for point in 0..n_points {
                let col = &data[point * rows..(point + 1) * rows];
                let covered = cov.iter().any(|projector| {
                    projector
                        .iter()
                        .all(|(idx, &val)| positions.get(idx).is_some_and(|&row| col[row] == val))
                });
                if !covered {
                    let offending = Projector::from_entries(
                        indices
                            .iter()
                            .enumerate()
                            .map(|(row, idx)| (idx.clone(), col[row])),
                    );
                    return Err(PartitionedTreeTNError::OutsideCoverage {
                        projector: offending,
                    });
                }
            }
        }

        if !self.derived_regions().is_empty() {
            for point in 0..n_points {
                let col = &data[point * rows..(point + 1) * rows];
                for region in self.derived_regions() {
                    let matches = region
                        .target
                        .iter()
                        .all(|(idx, &val)| positions.get(idx).is_some_and(|&row| col[row] == val));
                    if matches {
                        return Err(derived_region_error(region));
                    }
                }
            }
        }

        let Some(&template) = patches.first() else {
            return Ok(vec![AnyScalar::new_real(0.0); n_points]);
        };

        let locator = PatchLocator::from_patches(patches.clone(), &positions)?;
        let mut owned: Vec<Vec<usize>> = vec![Vec::new(); patches.len()];
        for point in 0..n_points {
            if let Some(patch_id) = locator.owner(&data[point * rows..(point + 1) * rows]) {
                owned[patch_id].push(point);
            }
        }

        let scalar_kind = template.scalar_kind()?;
        let zero = match scalar_kind {
            Some(ScalarKind::C32 | ScalarKind::C64) => AnyScalar::new_complex(0.0, 0.0),
            _ => AnyScalar::new_real(0.0),
        };
        let mut result = vec![zero; n_points];

        let mut work_items: Vec<(&SubDomainTreeTN<V>, Vec<usize>, Vec<usize>)> = Vec::new();
        for (patch, points) in patches.into_iter().zip(owned) {
            if points.is_empty() {
                continue;
            }
            let mut columns = Vec::with_capacity(rows * points.len());
            for &point in &points {
                columns.extend_from_slice(&data[point * rows..(point + 1) * rows]);
            }
            work_items.push((patch, points, columns));
        }

        if work_items.is_empty() {
            return Ok(result);
        }

        enum LanePatchValues {
            Real(Vec<f64>),
            Complex(Vec<Complex64>),
        }

        let plan = CachedEvaluatorPlan::new(template.data(), indices)?;
        let lane_results = run_in_lanes_lpt(
            lanes,
            work_items,
            |(patch, points, _)| WorkCost::of_subdomain(patch).scale(points.len()),
            |(patch, points, columns), session| {
                let shape = [rows, points.len()];
                let batch = ColMajorArrayRef::new(&columns, &shape).map_err(|source| {
                    PartitionedTreeTNError::TensorConstruction {
                        source: anyhow::Error::new(source),
                    }
                })?;
                let mut evaluator = TreeTNCachedEvaluator::with_plan(
                    patch.data(),
                    &plan,
                    CachedEvaluatorOptions::default(),
                )?;
                let patch_values = match scalar_kind {
                    Some(ScalarKind::F32) => LanePatchValues::Real(
                        evaluator
                            .evaluate_batched_typed_on_session::<f32>(
                                session,
                                batch,
                                EvaluationHint::default(),
                            )?
                            .into_iter()
                            .map(f64::from)
                            .collect(),
                    ),
                    Some(ScalarKind::F64) | None => {
                        LanePatchValues::Real(evaluator.evaluate_batched_typed_on_session::<f64>(
                            session,
                            batch,
                            EvaluationHint::default(),
                        )?)
                    }
                    Some(ScalarKind::C32) => LanePatchValues::Complex(
                        evaluator
                            .evaluate_batched_typed_on_session::<Complex32>(
                                session,
                                batch,
                                EvaluationHint::default(),
                            )?
                            .into_iter()
                            .map(|z| Complex64::new(f64::from(z.re), f64::from(z.im)))
                            .collect(),
                    ),
                    Some(ScalarKind::C64) => LanePatchValues::Complex(
                        evaluator.evaluate_batched_typed_on_session::<Complex64>(
                            session,
                            batch,
                            EvaluationHint::default(),
                        )?,
                    ),
                };
                Ok((points, patch_values))
            },
        )?;

        for item_result in lane_results {
            let (points, patch_values) = item_result?;
            match patch_values {
                LanePatchValues::Real(values) => {
                    for (point, value) in points.into_iter().zip(values) {
                        result[point] = AnyScalar::new_real(value);
                    }
                }
                LanePatchValues::Complex(values) => {
                    for (point, value) in points.into_iter().zip(values) {
                        result[point] = AnyScalar::new_complex(value.re, value.im);
                    }
                }
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::PassThroughHasher;
    use std::hash::Hasher;

    /// The byte path of [`PassThroughHasher`] is a total hash (no panic) and
    /// depends on every byte and on their order; `write_u64` still passes the
    /// key through, so the lookup stays bit-identical.
    #[test]
    fn pass_through_hasher_hashes_bytes_and_passes_u64_through() {
        let hash = |bytes: &[u8]| {
            let mut hasher = PassThroughHasher::default();
            hasher.write(bytes);
            hasher.finish()
        };
        assert_eq!(hash(b"abc"), hash(b"abc"));
        assert_ne!(hash(b"abc"), hash(b"abd"));
        assert_ne!(hash(b"abc"), hash(b"cba"));
        assert_ne!(hash(b"ab"), hash(b"abc"));

        let mut hasher = PassThroughHasher::default();
        hasher.write_u64(0x0f1e_2d3c_4b5a_6978);
        assert_eq!(hasher.finish(), 0x0f1e_2d3c_4b5a_6978);
    }
}
