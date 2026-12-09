//! Patch-wise scaling and truncated linear combination (`axpby`) on
//! caller-owned scheduler lanes (#1495, #1498, #1575).

use std::collections::HashMap;
use std::fmt::Debug;
use std::hash::Hash;
use std::sync::Mutex;

use hataori::{map_in_lanes, MapInError};
use hataori_tenferro::TenferroLanes;
use tensor4all_core::{AnyScalar, DynIndex};
use tensor4all_treetn::{SumEngine, TreeTN, TruncationOptions};

use super::lanes_add::{
    group_patch_keys, patch_logical_key, resolve_item_sites, template_site_positions,
};
use super::{
    disjoint_cover, ensure_center, ensure_no_derived_regions, ensure_refinement_within,
    ensure_same_dtype, ensure_same_tree_structure, ensure_union_disjoint, intersect_coverages,
    nonempty_templates, projector_covered_by, validate_truncation_options, PartitionedTreeTN,
    AUTOMATIC_REFINEMENT_LIMIT,
};
use crate::error::{PartitionedTreeTNError, Result};
use crate::projector::Projector;
use crate::subdomain_tree_tn::SubDomainTreeTN;

impl<V> PartitionedTreeTN<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    /// Scale every patch by `scalar` on caller-owned scheduler lanes.
    ///
    /// This is the lanes counterpart of [`Self::scale`]: it validates the
    /// partition, preserves [`Self::coverage`], and distributes patch scaling
    /// over `lanes` using [`TreeTN::scale_on_session`] and
    /// [`SubDomainTreeTN::new_on_session`], with no `lanes.len() == 1` special
    /// case.
    ///
    /// Results are bit-identical across lane counts (`1`, `2`, `4`, ...) for
    /// all four scalar types (`f64`, `Complex64`, `f32`, and `Complex32`),
    /// bit-identical to serial [`Self::scale`] for `f64`, `Complex64`, and
    /// `f32` (including promoting a single-node real partition with a complex
    /// scalar), and within `1` ULP of serial [`Self::scale`] for `Complex32`
    /// with a complex scalar.
    ///
    /// # Arguments
    ///
    /// * `scalar` - Scalar multiplier applied to every patch.
    /// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when an
    /// implicit-identity patch carries a non-admitted explicit tensor.
    ///
    /// Returns the validation errors of [`Self::norm_squared`] when the
    /// partition is inconsistent, [`PartitionedTreeTNError::LaneFanOut`] when
    /// the lane executor fails, [`PartitionedTreeTNError::TreeTN`] when
    /// scaling a patch fails, or [`SubDomainTreeTN::new_on_session`] errors
    /// (including [`PartitionedTreeTNError::DTypeMismatch`] when scaling a
    /// multi-node real partition by a complex scalar,
    /// [`PartitionedTreeTNError::TensorConstruction`], and
    /// [`PartitionedTreeTNError::TensorStorage`]), reported in canonical
    /// logical patch order.
    ///
    /// # Examples
    ///
    /// ```
    /// use hataori_tenferro::TenferroLanes;
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_core::{AnyScalar, DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![site.clone()], vec![3.0_f64, 4.0])?],
    ///     vec![0usize],
    /// )?;
    /// let p = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(
    ///     tree,
    ///     Projector::from_pairs([(site, 0)])?,
    /// )?)?;
    /// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
    ///
    /// let scaled = p.scale_on_lanes(AnyScalar::new_real(2.0), &mut lanes)?;
    /// assert!((scaled.norm()? - 6.0).abs() < 1.0e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn scale_on_lanes(&self, scalar: AnyScalar, lanes: &mut TenferroLanes) -> Result<Self> {
        self.validate_contents()?;
        let Some(template) = self.data.values().next() else {
            return Ok(Self {
                data: HashMap::new(),
                coverage: self.coverage.clone(),
                derived_regions: self.derived_regions.clone(),
                site_indices: self.site_indices.clone(),
            });
        };

        let site_positions = template_site_positions(template.data());
        let mut keys: Vec<Projector> = self.data.keys().cloned().collect();
        keys.sort_by_key(|key| patch_logical_key(key, &site_positions));

        let indexed_keys: Vec<(usize, Projector)> = keys.into_iter().enumerate().collect();
        let errors: Mutex<Vec<Option<PartitionedTreeTNError>>> =
            Mutex::new((0..indexed_keys.len()).map(|_| None).collect());

        let outcome = map_in_lanes(lanes, indexed_keys, |(idx, projector), lane| {
            tensor4all_tensorbackend::with_lane_scope(|| {
                let mut session = tensor4all_tensorbackend::explicit::Session::new(lane);
                let record_err = |err: PartitionedTreeTNError| -> String {
                    let msg = err.to_string();
                    if let Ok(mut slots) = errors.lock()
                        && let Some(slot) = slots.get_mut(idx)
                    {
                        *slot = Some(err);
                    }
                    msg
                };

                let Some(patch) = self.data.get(&projector) else {
                    return Err(record_err(PartitionedTreeTNError::LaneFanOut {
                        message: "missing patch for scheduled projector".to_string(),
                    }));
                };
                let subdomain = if patch.has_implicit_identity_nodes() {
                    match crate::subdomain_tree_tn::implicit_identity::scale_implicit_identity_patch(
                        patch,
                        scalar.clone(),
                        Some(&mut session),
                        "scale_on_lanes",
                    ) {
                        Ok(sub) => sub,
                        Err(err) => return Err(record_err(err)),
                    }
                } else {
                    let scaled = match patch
                        .data()
                        .scale_on_session(scalar.clone(), &mut session)
                        .map_err(PartitionedTreeTNError::from)
                    {
                        Ok(tree) => tree,
                        Err(err) => return Err(record_err(err)),
                    };
                    match SubDomainTreeTN::new_on_session(scaled, projector.clone(), &mut session) {
                        Ok(sub) => sub,
                        Err(err) => return Err(record_err(err)),
                    }
                };
                Ok((projector, subdomain))
            })
        });

        let results = match outcome {
            Ok(results) => results,
            Err(MapInError::Callback(error)) => {
                let stored = errors
                    .into_inner()
                    .unwrap_or_default()
                    .into_iter()
                    .flatten()
                    .next();
                return match stored {
                    Some(err) => Err(err),
                    None => Err(PartitionedTreeTNError::LaneFanOut {
                        message: format!(
                            "a lane callback failed without a recorded error: {error}"
                        ),
                    }),
                };
            }
            Err(error) => {
                return Err(PartitionedTreeTNError::LaneFanOut {
                    message: format!("the lane executor failed: {error}"),
                });
            }
        };

        let mut data = HashMap::with_capacity(self.data.len());
        for (projector, patch) in results {
            data.insert(projector, patch);
        }
        Ok(Self {
            data,
            coverage: self.coverage.clone(),
            derived_regions: self.derived_regions.clone(),
            site_indices: self.site_indices.clone(),
        })
    }

    /// Compute the truncated linear combination `a * self + b * other` on the
    /// common refinement of both partitions, truncating each output patch once
    /// at `center`, on caller-owned scheduler lanes.
    ///
    /// This is the lanes counterpart of [`Self::axpby_truncated`]: it performs
    /// the same validation, automatic common refinement, and coverage
    /// intersection and clipping, then distributes patch projection, scaling,
    /// summation, and truncation over `lanes` through
    /// [`SubDomainTreeTN::project_on_session`], [`TreeTN::scale_on_session`],
    /// [`TreeTN::exact_sum_on_session`], [`SubDomainTreeTN::new_on_session`],
    /// and [`SubDomainTreeTN::truncate_on_session`], with no `lanes.len() == 1`
    /// special case.
    ///
    /// See [`Self::add_on_lanes`] for `item_sites` grouping semantics and the
    /// deterministic ordering contract.
    ///
    /// # Rounding and scalar types
    ///
    /// Results are bit-identical across lane counts and `item_sites` groupings.
    /// For `f64` and `Complex64` operands, results agree with eager
    /// [`Self::axpby_truncated`] up to the floating-point rounding difference
    /// documented on [`TreeTN::truncate_on_session`] (verified within `1e-12`
    /// relative tolerance in tests).
    ///
    /// Unlike eager [`Self::axpby_truncated`], which rejects `f32` and
    /// `Complex32` operands during eager factorization,
    /// `axpby_truncated_on_lanes` truncates through
    /// [`SubDomainTreeTN::truncate_on_session`], so `f32` and `Complex32`
    /// operands succeed and preserve their operand dtype (promoting real
    /// operands to complex when `a` or `b` is complex).
    ///
    /// # Arguments
    ///
    /// * `a` - Scalar multiplier for `self`.
    /// * `other` - Right-hand partition.
    /// * `b` - Scalar multiplier for `other`.
    /// * `center` - Node of the shared topology that each output patch is
    ///   canonicalized towards.
    /// * `options` - Truncation applied to every output patch.
    /// * `item_sites` - Optional subset of projected sites carried by every
    ///   patch that defines one parallel item, or `None` for one patch per
    ///   item.
    /// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::DerivedRegion`] when either operand carries derived regions.
    ///
    /// Returns [`PartitionedTreeTNError::InvalidOptions`] for an invalid
    /// truncation option before any other check,
    /// [`PartitionedTreeTNError::Empty`] for an empty operand,
    /// [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when one operand
    /// carries implicit-identity nodes and the other is a full partition,
    /// [`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::SiteIndexMismatch`],
    /// [`PartitionedTreeTNError::DTypeMismatch`],
    /// [`PartitionedTreeTNError::InvalidCenter`],
    /// [`PartitionedTreeTNError::OverlappingProjectors`],
    /// [`PartitionedTreeTNError::RefinementTooLarge`],
    /// [`PartitionedTreeTNError::InvalidItemSites`],
    /// [`PartitionedTreeTNError::LaneFanOut`], or
    /// [`PartitionedTreeTNError::TreeTN`] when patch projection, scaling,
    /// summation, or truncation fails (reported in canonical first-error
    /// order).
    ///
    /// # Examples
    ///
    /// ```
    /// use hataori_tenferro::TenferroLanes;
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_core::{AnyScalar, DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::{TreeTN, TruncationOptions};
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![site.clone()], vec![3.0_f64, 4.0])?],
    ///     vec![0usize],
    /// )?;
    /// let p = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(
    ///     tree,
    ///     Projector::from_pairs([(site, 0)])?,
    /// )?)?;
    /// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
    ///
    /// let comb = p.axpby_truncated_on_lanes(
    ///     AnyScalar::new_real(2.0),
    ///     &p,
    ///     AnyScalar::new_real(-1.0),
    ///     &0usize,
    ///     TruncationOptions::default(),
    ///     None,
    ///     &mut lanes,
    /// )?;
    /// assert!((comb.norm()? - 3.0).abs() < 1.0e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn axpby_truncated_on_lanes(
        &self,
        a: AnyScalar,
        other: &Self,
        b: AnyScalar,
        center: &V,
        options: TruncationOptions,
        item_sites: Option<&[DynIndex]>,
        lanes: &mut TenferroLanes,
    ) -> Result<Self> {
        validate_truncation_options(&options)?;
        self.validate_contents()?;
        other.validate_contents()?;
        ensure_no_derived_regions(self.derived_regions())?;
        ensure_no_derived_regions(other.derived_regions())?;
        let (left_template, right_template) = nonempty_templates(self, other)?;
        let left_imp = self.has_implicit_identity_patches();
        let right_imp = other.has_implicit_identity_patches();
        if !left_imp && !right_imp {
            ensure_same_tree_structure(left_template.data(), right_template.data())?;
        } else {
            crate::subdomain_tree_tn::ensure_same_topology(
                left_template.data(),
                right_template.data(),
            )?;
        }
        ensure_same_dtype(left_template.scalar_kind()?, right_template.scalar_kind()?)?;
        ensure_center(left_template.data(), center)?;
        ensure_center(right_template.data(), center)?;

        let site_positions = if left_imp || right_imp {
            let mut merged = self.union_node_sites();
            for (node, sites) in other.union_node_sites() {
                let entry = merged.entry(node).or_default();
                for s in sites {
                    if !entry.contains(&s) {
                        entry.push(s);
                    }
                }
            }
            let mut positions = HashMap::new();
            for (name, sites) in merged {
                for (axis, index) in sites.into_iter().enumerate() {
                    positions.insert(index.clone(), (name.clone(), axis, index.dim));
                }
            }
            positions
        } else {
            template_site_positions(left_template.data())
        };

        let unclipped_keys: Vec<Projector> =
            if ensure_union_disjoint(&self.data, &other.data).is_ok() {
                let mut keys: Vec<Projector> = self.data.keys().cloned().collect();
                for key in other.data.keys() {
                    if !self.data.contains_key(key) {
                        keys.push(key.clone());
                    }
                }
                keys
            } else {
                let atoms = Self::common_refinement(&[self, other])?;
                ensure_refinement_within(atoms.len(), AUTOMATIC_REFINEMENT_LIMIT)?;
                atoms
            };

        if let Some(sites) = item_sites {
            let resolved = resolve_item_sites(&site_positions, sites)?;
            for (_, _, site) in &resolved {
                if unclipped_keys.iter().any(|key| !key.is_projected_at(site)) {
                    return Err(PartitionedTreeTNError::InvalidItemSites {
                        index: site.clone(),
                    });
                }
            }
        }

        let result_coverage = intersect_coverages(self.coverage(), other.coverage());
        let target_keys: Vec<Projector> = if let Some(ref cov) = result_coverage {
            let needs_clip = unclipped_keys
                .iter()
                .any(|projector| !projector_covered_by(projector, cov));
            if needs_clip {
                let cells = disjoint_cover(cov);
                let mut clipped: Vec<Projector> = Vec::new();
                for key in &unclipped_keys {
                    for cell in &cells {
                        if let Some(inter) = key.intersection(cell)
                            && !clipped.contains(&inter)
                        {
                            clipped.push(inter);
                        }
                    }
                }
                clipped
            } else {
                unclipped_keys
            }
        } else {
            unclipped_keys
        };

        let groups = group_patch_keys(&site_positions, target_keys, item_sites)?;
        let indexed_groups: Vec<(usize, Vec<Projector>)> = groups.into_iter().enumerate().collect();
        let errors: Mutex<Vec<Option<PartitionedTreeTNError>>> =
            Mutex::new((0..indexed_groups.len()).map(|_| None).collect());

        let outcome = map_in_lanes(lanes, indexed_groups, |(group_idx, keys), lane| {
            tensor4all_tensorbackend::with_lane_scope(|| {
                let mut session = tensor4all_tensorbackend::explicit::Session::new(lane);
                let mut results: Vec<(Projector, SubDomainTreeTN<V>)> =
                    Vec::with_capacity(keys.len());
                let record_err = |err: PartitionedTreeTNError| -> String {
                    let msg = err.to_string();
                    if let Ok(mut slots) = errors.lock()
                        && let Some(slot) = slots.get_mut(group_idx)
                    {
                        *slot = Some(err);
                    }
                    msg
                };
                let resolve_patch =
                    |partition: &Self,
                     projector: &Projector,
                     session: &mut tensor4all_tensorbackend::explicit::Session<'_>|
                     -> Result<Option<SubDomainTreeTN<V>>> {
                        if let Some(exact) = partition.data.get(projector) {
                            return Ok(Some(exact.clone()));
                        }
                        for src in partition.data.values() {
                            if src.projector().intersection(projector).is_some() {
                                return src.project_on_session(projector, session);
                            }
                        }
                        Ok(None)
                    };

                for projector in keys {
                    let left_patch = match resolve_patch(self, &projector, &mut session) {
                        Ok(patch) => patch,
                        Err(err) => return Err(record_err(err)),
                    };
                    let right_patch = match resolve_patch(other, &projector, &mut session) {
                        Ok(patch) => patch,
                        Err(err) => return Err(record_err(err)),
                    };
                    let mut combined = match (left_patch, right_patch) {
                        (Some(left), Some(right)) => {
                            if left.has_implicit_identity_nodes()
                                != right.has_implicit_identity_nodes()
                            {
                                return Err(record_err(
                                PartitionedTreeTNError::ImplicitIdentityUnsupported {
                                    operation: "axpby_truncated_on_lanes",
                                    reason:
                                        "cannot combine an implicit-identity patch with a full patch",
                                },
                            ));
                            }
                            if left.has_implicit_identity_nodes() {
                                match crate::subdomain_tree_tn::implicit_identity::ensure_compatible_implicit_structure(
                                &left, &right,
                            )
                            .and_then(|()| {
                                crate::subdomain_tree_tn::implicit_identity::axpby_implicit_identity_patches(
                                    &left,
                                    &right,
                                    Some((a.clone(), b.clone())),
                                    Some(&mut session),
                                    "axpby_truncated_on_lanes",
                                )
                            }) {
                                Ok(sub) => sub,
                                Err(err) => return Err(record_err(err)),
                            }
                            } else {
                                if let Err(err) =
                                    ensure_same_tree_structure(left.data(), right.data())
                                {
                                    return Err(record_err(err));
                                }
                                let lhs = match left
                                    .data()
                                    .scale_on_session(a.clone(), &mut session)
                                    .map_err(PartitionedTreeTNError::from)
                                {
                                    Ok(tree) => tree,
                                    Err(err) => return Err(record_err(err)),
                                };
                                let rhs = match right
                                    .data()
                                    .scale_on_session(b.clone(), &mut session)
                                    .map_err(PartitionedTreeTNError::from)
                                {
                                    Ok(tree) => tree,
                                    Err(err) => return Err(record_err(err)),
                                };
                                let sum = match TreeTN::exact_sum_on_session(
                                    &[&lhs, &rhs],
                                    SumEngine::Binary,
                                    &mut session,
                                )
                                .map_err(PartitionedTreeTNError::from)
                                {
                                    Ok(exact) => exact.network,
                                    Err(err) => return Err(record_err(err)),
                                };
                                match SubDomainTreeTN::new_on_session(
                                    sum,
                                    projector.clone(),
                                    &mut session,
                                ) {
                                    Ok(sub) => sub,
                                    Err(err) => return Err(record_err(err)),
                                }
                            }
                        }
                        (Some(left), None) => {
                            if left.has_implicit_identity_nodes() {
                                match crate::subdomain_tree_tn::implicit_identity::scale_implicit_identity_patch(
                                &left,
                                a.clone(),
                                Some(&mut session),
                                "axpby_truncated_on_lanes",
                            ) {
                                Ok(sub) => sub,
                                Err(err) => return Err(record_err(err)),
                            }
                            } else {
                                let scaled = match left
                                    .data()
                                    .scale_on_session(a.clone(), &mut session)
                                    .map_err(PartitionedTreeTNError::from)
                                {
                                    Ok(tree) => tree,
                                    Err(err) => return Err(record_err(err)),
                                };
                                match SubDomainTreeTN::new_on_session(
                                    scaled,
                                    projector.clone(),
                                    &mut session,
                                ) {
                                    Ok(sub) => sub,
                                    Err(err) => return Err(record_err(err)),
                                }
                            }
                        }
                        (None, Some(right)) => {
                            if right.has_implicit_identity_nodes() {
                                match crate::subdomain_tree_tn::implicit_identity::scale_implicit_identity_patch(
                                &right,
                                b.clone(),
                                Some(&mut session),
                                "axpby_truncated_on_lanes",
                            ) {
                                Ok(sub) => sub,
                                Err(err) => return Err(record_err(err)),
                            }
                            } else {
                                let scaled = match right
                                    .data()
                                    .scale_on_session(b.clone(), &mut session)
                                    .map_err(PartitionedTreeTNError::from)
                                {
                                    Ok(tree) => tree,
                                    Err(err) => return Err(record_err(err)),
                                };
                                match SubDomainTreeTN::new_on_session(
                                    scaled,
                                    projector.clone(),
                                    &mut session,
                                ) {
                                    Ok(sub) => sub,
                                    Err(err) => return Err(record_err(err)),
                                }
                            }
                        }
                        (None, None) => continue,
                    };

                    if let Err(err) = combined.truncate_on_session(center, options, &mut session) {
                        return Err(record_err(err));
                    }
                    results.push((projector, combined));
                }
                Ok(results)
            })
        });

        let group_results = match outcome {
            Ok(results) => results,
            Err(MapInError::Callback(error)) => {
                let stored = errors
                    .into_inner()
                    .unwrap_or_default()
                    .into_iter()
                    .flatten()
                    .next();
                return match stored {
                    Some(err) => Err(err),
                    None => Err(PartitionedTreeTNError::LaneFanOut {
                        message: format!(
                            "a lane callback failed without a recorded error: {error}"
                        ),
                    }),
                };
            }
            Err(error) => {
                return Err(PartitionedTreeTNError::LaneFanOut {
                    message: format!("the lane executor failed: {error}"),
                });
            }
        };

        let mut data = HashMap::with_capacity(self.data.len() + other.data.len());
        for group in group_results {
            for (projector, patch) in group {
                data.insert(projector, patch);
            }
        }
        Ok(Self {
            data,
            coverage: result_coverage,
            derived_regions: Vec::new(),
            site_indices: self
                .site_indices
                .clone()
                .or_else(|| other.site_indices.clone()),
        })
    }
}
