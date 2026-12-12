//! Batched BLAS3 grouped miss contraction for [`TTCache`](super::TTCache).
//!
//! Splits a batch at `split`, probes the persistent left/right caches once per
//! unique prefix/suffix (borrowing hits without cloning when the whole batch is
//! warm), discovers only the missing prefix/suffix frontier top-down, and sweeps
//! bottom-up grouping misses by local site index so sufficiently large groups
//! contract via BLAS3 GEMMs (`tensor4all_core::legacy::mat_mul`) when that
//! process-global bridge exists, and through the inline mat-vec loops otherwise.

use std::collections::hash_map::Entry;

use rustc_hash::FxHashMap;
use tensor4all_core::index_key::IndexKey;
use tensor4all_core::legacy::{mat_mul, GLOBAL_DEFAULTS};
use tensor4all_tensorbackend::{invariant_violated, Matrix};

use super::{cache_key_error, ensure_indexer, TTCache};
use crate::einsum_helper::{matrix_times_col_vector, row_vector_times_matrix};
use crate::error::{Result, SimpleTensorTrainError};
use crate::traits::TTScalar;
use crate::types::{LocalIndex, MultiIndex, Tensor3, Tensor3Ops};

/// Minimum multiply-add count (`n_group * left_dim * right_dim`) before a
/// grouped contraction dispatches through BLAS3 `mat_mul` instead of inline
/// mat-vec loops. Below this threshold (and for `n_group <= 1` or rank-1
/// bonds), backend dispatch overhead exceeds the inline loop cost.
const GEMM_MIN_OPS: usize = 2048;

#[inline]
pub(super) fn should_use_gemm(n_group: usize, left_dim: usize, right_dim: usize) -> bool {
    // `mat_mul` is the process-global bridge: without the `global-defaults`
    // feature it is the refusing stand-in, so the inline loops are the only
    // route there (tensor4all-rs#627). This crate's default features do not
    // enable `global-defaults`.
    GLOBAL_DEFAULTS
        && n_group >= 2
        && left_dim >= 2
        && right_dim >= 2
        && n_group.saturating_mul(left_dim).saturating_mul(right_dim) >= GEMM_MIN_OPS
}

#[derive(Debug, Clone, Copy)]
enum ParentSource {
    Root,
    Cached(usize),
    Miss(usize),
}

struct MissNode {
    sample_idx: usize,
    key: IndexKey,
    local_idx: LocalIndex,
    parent: ParentSource,
}

#[inline]
fn resolve_parent<'a, T>(
    source: ParentSource,
    misses: &'a [Vec<T>],
    cached: &'a [Vec<T>],
) -> &'a [T] {
    match source {
        ParentSource::Miss(id) => &misses[id],
        ParentSource::Cached(id) => &cached[id],
        ParentSource::Root => invariant_violated(
            "non-leaf miss node missing parent link",
            "expected Miss or Cached parent source",
        ),
    }
}

fn group_by_local_index(nodes: &[MissNode], site_dim: usize) -> Vec<(LocalIndex, Vec<usize>)> {
    if site_dim <= 64 {
        let mut buckets: Vec<Vec<usize>> = (0..site_dim).map(|_| Vec::new()).collect();
        for (node_id, node) in nodes.iter().enumerate() {
            buckets[node.local_idx].push(node_id);
        }
        buckets
            .into_iter()
            .enumerate()
            .filter(|(_, group)| !group.is_empty())
            .collect()
    } else {
        let mut buckets: FxHashMap<LocalIndex, Vec<usize>> = FxHashMap::default();
        for (node_id, node) in nodes.iter().enumerate() {
            buckets.entry(node.local_idx).or_default().push(node_id);
        }
        buckets.into_iter().collect()
    }
}

/// Extract the `(right_dim, left_dim)` column-major transpose of `tensor[:, s, :]`.
///
/// For the left sweep, `out_j = v_j * B` with `v_j` stored as columns of
/// `V: (left_dim, n_group)` equals `C = B^T * V: (right_dim, n_group)`,
/// keeping both gather (`V`) and scatter (`C`) contiguous column copies.
fn left_site_slice_transposed<T: TTScalar>(
    tensor: &Tensor3<T>,
    s: LocalIndex,
) -> Result<Matrix<T>> {
    let left_dim = tensor.left_dim();
    let site_dim = tensor.site_dim();
    let right_dim = tensor.right_dim();
    let len = right_dim.checked_mul(left_dim).ok_or_else(|| {
        SimpleTensorTrainError::InvalidOperation {
            message: "transposed site slice shape product overflowed usize".to_string(),
        }
    })?;
    let host = tensor.host_buffer()?;
    let mut data = vec![T::zero(); len];
    for r in 0..right_dim {
        let src_start = left_dim * (s + site_dim * r);
        let src_col = &host[src_start..src_start + left_dim];
        for (l, &val) in src_col.iter().enumerate() {
            data[r + right_dim * l] = val;
        }
    }
    Ok(Matrix::from_col_major_vec(right_dim, left_dim, data))
}

fn pair_and_dot<T: TTScalar, L: AsRef<[T]>, R: AsRef<[T]>>(
    idx_to_left: &[usize],
    idx_to_right: &[usize],
    left_envs: &[L],
    right_envs: &[R],
) -> Result<Vec<T>> {
    // The environments must pair up element for element: `zip` would silently
    // truncate a malformed train's final bond to its `r == 0` component, which
    // is the projection the reductions must not return either (issue #913).
    for (&il, &ir) in idx_to_left.iter().zip(idx_to_right) {
        let (left, right) = (left_envs[il].as_ref(), right_envs[ir].as_ref());
        if left.len() != right.len() {
            return Err(SimpleTensorTrainError::InvalidOperation {
                message: format!(
                    "Final environment has {} left and {} right elements, expected equal lengths",
                    left.len(),
                    right.len()
                ),
            });
        }
    }

    Ok(idx_to_left
        .iter()
        .zip(idx_to_right)
        .map(|(&il, &ir)| {
            let left_env = left_envs[il].as_ref();
            let right_env = right_envs[ir].as_ref();
            // contraction-kernel-ok: 1-D environment dot per caller point;
            // points need not form a Cartesian product, so an outer L^T * R
            // GEMM would turn O(B * chi) into O(B^2 * chi).
            left_env
                .iter()
                .zip(right_env.iter())
                .fold(T::zero(), |acc, (&l, &r)| acc + l * r)
        })
        .collect())
}

struct TopMiss {
    target_id: usize,
    sample_idx: usize,
    key: IndexKey,
}

impl<T: TTScalar> TTCache<T> {
    /// Evaluate a validated batch split at `split` (`1 <= split < self.len()`).
    pub(super) fn evaluate_many_split(
        &mut self,
        indices: &[MultiIndex],
        split: usize,
    ) -> Result<Vec<T>> {
        // Ensure top-level indexers exist before the read-only probe pass.
        ensure_indexer(&mut self.left_indexers[split - 1], &self.tensors[..split])?;
        ensure_indexer(&mut self.right_indexers[split], &self.tensors[split..])?;

        // Probe both persistent top-level caches without cloning hit vectors
        // unless at least one side has misses that require mutating the caches.
        let (idx_to_left, idx_to_right, mut left_envs, mut right_envs, left_misses, right_misses) = {
            let left_indexer = self.left_indexers[split - 1].as_ref().unwrap_or_else(|| {
                invariant_violated("left top indexer missing", "initialized immediately above")
            });
            let right_indexer = self.right_indexers[split].as_ref().unwrap_or_else(|| {
                invariant_violated("right top indexer missing", "initialized immediately above")
            });
            let left_top_cache = &self.cache_left[split - 1];
            let right_top_cache = &self.cache_right[split];

            let mut left_key_to_id: FxHashMap<IndexKey, usize> =
                FxHashMap::with_capacity_and_hasher(indices.len(), Default::default());
            let mut right_key_to_id: FxHashMap<IndexKey, usize> =
                FxHashMap::with_capacity_and_hasher(indices.len(), Default::default());
            let mut idx_to_left = Vec::with_capacity(indices.len());
            let mut idx_to_right = Vec::with_capacity(indices.len());
            let mut left_borrowed: Vec<Option<&[T]>> = Vec::new();
            let mut right_borrowed: Vec<Option<&[T]>> = Vec::new();
            let mut left_misses: Vec<TopMiss> = Vec::new();
            let mut right_misses: Vec<TopMiss> = Vec::new();
            let mut local_hits = 0u64;

            for (sample_idx, idx) in indices.iter().enumerate() {
                let left_key = left_indexer
                    .encode(&idx[..split])
                    .map_err(cache_key_error)?;
                let next_left = left_key_to_id.len();
                let lid = match left_key_to_id.entry(left_key) {
                    Entry::Occupied(entry) => *entry.get(),
                    Entry::Vacant(entry) => {
                        if let Some(cached) = left_top_cache.get(entry.key()) {
                            local_hits += 1;
                            left_borrowed.push(Some(cached.as_slice()));
                        } else {
                            left_misses.push(TopMiss {
                                target_id: next_left,
                                sample_idx,
                                key: entry.key().clone(),
                            });
                            left_borrowed.push(None);
                        }
                        *entry.insert(next_left)
                    }
                };
                idx_to_left.push(lid);

                let right_key = right_indexer
                    .encode(&idx[split..])
                    .map_err(cache_key_error)?;
                let next_right = right_key_to_id.len();
                let rid = match right_key_to_id.entry(right_key) {
                    Entry::Occupied(entry) => *entry.get(),
                    Entry::Vacant(entry) => {
                        if let Some(cached) = right_top_cache.get(entry.key()) {
                            local_hits += 1;
                            right_borrowed.push(Some(cached.as_slice()));
                        } else {
                            right_misses.push(TopMiss {
                                target_id: next_right,
                                sample_idx,
                                key: entry.key().clone(),
                            });
                            right_borrowed.push(None);
                        }
                        *entry.insert(next_right)
                    }
                };
                idx_to_right.push(rid);
            }

            if left_misses.is_empty() && right_misses.is_empty() {
                let left_slices: Vec<&[T]> = left_borrowed
                    .into_iter()
                    .map(|slot| {
                        slot.unwrap_or_else(|| {
                            invariant_violated("missing left hit", "left_misses is empty")
                        })
                    })
                    .collect();
                let right_slices: Vec<&[T]> = right_borrowed
                    .into_iter()
                    .map(|slot| {
                        slot.unwrap_or_else(|| {
                            invariant_violated("missing right hit", "right_misses is empty")
                        })
                    })
                    .collect();
                let results =
                    pair_and_dot(&idx_to_left, &idx_to_right, &left_slices, &right_slices);
                self.counters.hits += local_hits;
                return results;
            }

            let left_envs: Vec<Vec<T>> = left_borrowed
                .into_iter()
                .map(|slot| slot.map(<[T]>::to_vec).unwrap_or_default())
                .collect();
            let right_envs: Vec<Vec<T>> = right_borrowed
                .into_iter()
                .map(|slot| slot.map(<[T]>::to_vec).unwrap_or_default())
                .collect();
            self.counters.hits += local_hits;
            self.counters.misses += (left_misses.len() + right_misses.len()) as u64;
            (
                idx_to_left,
                idx_to_right,
                left_envs,
                right_envs,
                left_misses,
                right_misses,
            )
        };

        if !left_misses.is_empty() {
            self.compute_left_misses(indices, split, left_misses, &mut left_envs)?;
        }
        if !right_misses.is_empty() {
            self.compute_right_misses(indices, split, right_misses, &mut right_envs)?;
        }

        pair_and_dot(&idx_to_left, &idx_to_right, &left_envs, &right_envs)
    }

    fn compute_left_misses(
        &mut self,
        indices: &[MultiIndex],
        split: usize,
        top_misses: Vec<TopMiss>,
        left_envs: &mut [Vec<T>],
    ) -> Result<()> {
        let mut levels: Vec<Vec<MissNode>> = (0..split).map(|_| Vec::new()).collect();
        let mut top_miss_targets = Vec::with_capacity(top_misses.len());
        levels[split - 1].reserve(top_misses.len());
        for miss in top_misses {
            top_miss_targets.push(miss.target_id);
            levels[split - 1].push(MissNode {
                sample_idx: miss.sample_idx,
                key: miss.key,
                local_idx: indices[miss.sample_idx][split - 1],
                parent: ParentSource::Root,
            });
        }

        // Phase A: discover the miss frontier top-down, stopping at cached prefixes.
        let mut cached_parents: Vec<Vec<Vec<T>>> = (0..split).map(|_| Vec::new()).collect();
        let mut lowest_site = split - 1;
        for child_site in (1..split).rev() {
            if levels[child_site].is_empty() {
                break;
            }
            let parent_site = child_site - 1;
            let parent_ell = child_site;
            let Self {
                tensors,
                cache_left,
                left_indexers,
                counters,
                ..
            } = self;
            let parent_indexer =
                ensure_indexer(&mut left_indexers[parent_site], &tensors[..parent_ell])?;
            let parent_cache = &cache_left[parent_site];
            let (parent_levels, child_levels) = levels.split_at_mut(child_site);
            let parent_nodes = &mut parent_levels[parent_site];
            let child_nodes = &mut child_levels[0];
            let mut parent_dedup: FxHashMap<IndexKey, ParentSource> =
                FxHashMap::with_capacity_and_hasher(child_nodes.len(), Default::default());

            for node in child_nodes.iter_mut() {
                let sample = &indices[node.sample_idx];
                let parent_key = parent_indexer
                    .encode(&sample[..parent_ell])
                    .map_err(cache_key_error)?;
                let source = match parent_dedup.entry(parent_key) {
                    Entry::Occupied(entry) => *entry.get(),
                    Entry::Vacant(entry) => {
                        let source = if let Some(cached) = parent_cache.get(entry.key()) {
                            counters.hits += 1;
                            let cid = cached_parents[parent_site].len();
                            cached_parents[parent_site].push(cached.clone());
                            ParentSource::Cached(cid)
                        } else {
                            counters.misses += 1;
                            let mid = parent_nodes.len();
                            parent_nodes.push(MissNode {
                                sample_idx: node.sample_idx,
                                key: entry.key().clone(),
                                local_idx: sample[parent_site],
                                parent: ParentSource::Root,
                            });
                            ParentSource::Miss(mid)
                        };
                        *entry.insert(source)
                    }
                };
                node.parent = source;
            }

            if !parent_nodes.is_empty() {
                lowest_site = parent_site;
            } else {
                break;
            }
        }

        // Phase B: bottom-up BLAS3 grouped sweep, admitting shortest prefixes first.
        let mut prev_envs: Vec<Vec<T>> = Vec::new();
        for site in lowest_site..split {
            let nodes = std::mem::take(&mut levels[site]);
            let curr_envs = if site == 0 {
                let tensor = &self.tensors[0];
                nodes
                    .iter()
                    .map(|node| tensor.slice_site(node.local_idx))
                    .collect()
            } else {
                let prev_cached = std::mem::take(&mut cached_parents[site - 1]);
                self.contract_left_level(site, &nodes, &prev_envs, &prev_cached)?
            };

            for (node, env) in nodes.into_iter().zip(curr_envs.iter()) {
                if self.admit(env.len()) {
                    self.cache_left[site].insert(node.key, env.clone());
                }
            }
            if site + 1 == split {
                for (&target, env) in top_miss_targets.iter().zip(curr_envs) {
                    left_envs[target] = env;
                }
                prev_envs = Vec::new();
            } else {
                prev_envs = curr_envs;
            }
        }

        Ok(())
    }

    fn contract_left_level(
        &self,
        site: usize,
        nodes: &[MissNode],
        prev_misses: &[Vec<T>],
        prev_cached: &[Vec<T>],
    ) -> Result<Vec<Vec<T>>> {
        let tensor = &self.tensors[site];
        let left_dim = tensor.left_dim();
        let right_dim = tensor.right_dim();
        let site_dim = tensor.site_dim();
        let mut curr_envs = vec![Vec::new(); nodes.len()];
        let groups = group_by_local_index(nodes, site_dim);

        for (s, group_ids) in groups {
            for &node_id in &group_ids {
                let parent = resolve_parent(nodes[node_id].parent, prev_misses, prev_cached);
                if parent.len() != left_dim {
                    return Err(SimpleTensorTrainError::InvalidOperation {
                        message: format!(
                            "Failed to evaluate left environment at site {}: row vector length mismatch: expected {left_dim}, got {}",
                            site + 1,
                            parent.len()
                        ),
                    });
                }
            }

            if should_use_gemm(group_ids.len(), left_dim, right_dim) {
                let b_t = left_site_slice_transposed(tensor, s)?;
                let v_len = left_dim.checked_mul(group_ids.len()).ok_or_else(|| {
                    SimpleTensorTrainError::InvalidOperation {
                        message: format!(
                            "Left batch matrix shape {}x{} overflowed usize at site {}",
                            left_dim,
                            group_ids.len(),
                            site + 1
                        ),
                    }
                })?;
                let mut v_data = Vec::with_capacity(v_len);
                for &node_id in &group_ids {
                    v_data.extend_from_slice(resolve_parent(
                        nodes[node_id].parent,
                        prev_misses,
                        prev_cached,
                    ));
                }
                let v = Matrix::from_col_major_vec(left_dim, group_ids.len(), v_data);
                let product =
                    mat_mul(&b_t, &v).map_err(|err| SimpleTensorTrainError::InvalidOperation {
                        message: format!(
                            "Failed to evaluate left environment at site {}: {err}",
                            site + 1
                        ),
                    })?;
                let prod_slice = product.as_col_major_slice();
                for (col, &node_id) in group_ids.iter().enumerate() {
                    let start = col * right_dim;
                    curr_envs[node_id] = prod_slice[start..start + right_dim].to_vec();
                }
            } else {
                let slice = tensor.slice_site(s);
                for &node_id in &group_ids {
                    let parent = resolve_parent(nodes[node_id].parent, prev_misses, prev_cached);
                    curr_envs[node_id] =
                        row_vector_times_matrix(parent, &slice, left_dim, right_dim).map_err(
                            |err| SimpleTensorTrainError::InvalidOperation {
                                message: format!(
                                    "Failed to evaluate left environment at site {}: {err}",
                                    site + 1
                                ),
                            },
                        )?;
                }
            }
        }

        Ok(curr_envs)
    }

    fn compute_right_misses(
        &mut self,
        indices: &[MultiIndex],
        split: usize,
        top_misses: Vec<TopMiss>,
        right_envs: &mut [Vec<T>],
    ) -> Result<()> {
        let n = self.len();
        let depth = n - split;
        // levels[offset] corresponds to site = split + offset.
        let mut levels: Vec<Vec<MissNode>> = (0..depth).map(|_| Vec::new()).collect();
        let mut top_miss_targets = Vec::with_capacity(top_misses.len());
        levels[0].reserve(top_misses.len());
        for miss in top_misses {
            top_miss_targets.push(miss.target_id);
            levels[0].push(MissNode {
                sample_idx: miss.sample_idx,
                key: miss.key,
                local_idx: indices[miss.sample_idx][split],
                parent: ParentSource::Root,
            });
        }

        // Phase A: discover the miss frontier from `split` toward `n - 1`.
        let mut cached_children: Vec<Vec<Vec<T>>> = (0..depth).map(|_| Vec::new()).collect();
        let mut highest_offset = 0usize;
        for offset in 0..depth - 1 {
            if levels[offset].is_empty() {
                break;
            }
            let child_offset = offset + 1;
            let child_site = split + child_offset;
            let Self {
                tensors,
                cache_right,
                right_indexers,
                counters,
                ..
            } = self;
            let child_indexer =
                ensure_indexer(&mut right_indexers[child_site], &tensors[child_site..])?;
            let child_cache = &cache_right[child_site];
            let (curr_levels, next_levels) = levels.split_at_mut(child_offset);
            let parent_nodes = &mut curr_levels[offset];
            let child_nodes = &mut next_levels[0];
            let mut child_dedup: FxHashMap<IndexKey, ParentSource> =
                FxHashMap::with_capacity_and_hasher(parent_nodes.len(), Default::default());

            for node in parent_nodes.iter_mut() {
                let sample = &indices[node.sample_idx];
                let child_key = child_indexer
                    .encode(&sample[child_site..])
                    .map_err(cache_key_error)?;
                let source = match child_dedup.entry(child_key) {
                    Entry::Occupied(entry) => *entry.get(),
                    Entry::Vacant(entry) => {
                        let source = if let Some(cached) = child_cache.get(entry.key()) {
                            counters.hits += 1;
                            let cid = cached_children[child_offset].len();
                            cached_children[child_offset].push(cached.clone());
                            ParentSource::Cached(cid)
                        } else {
                            counters.misses += 1;
                            let mid = child_nodes.len();
                            child_nodes.push(MissNode {
                                sample_idx: node.sample_idx,
                                key: entry.key().clone(),
                                local_idx: sample[child_site],
                                parent: ParentSource::Root,
                            });
                            ParentSource::Miss(mid)
                        };
                        *entry.insert(source)
                    }
                };
                node.parent = source;
            }

            if !child_nodes.is_empty() {
                highest_offset = child_offset;
            } else {
                break;
            }
        }

        // Phase B: sweep right-to-left from `highest_offset` back to `0`,
        // admitting shortest suffixes first.
        let mut prev_envs: Vec<Vec<T>> = Vec::new();
        for offset in (0..=highest_offset).rev() {
            let site = split + offset;
            let nodes = std::mem::take(&mut levels[offset]);
            let curr_envs = if site + 1 == n {
                let tensor = &self.tensors[n - 1];
                nodes
                    .iter()
                    .map(|node| tensor.slice_site(node.local_idx))
                    .collect()
            } else {
                let next_cached = std::mem::take(&mut cached_children[offset + 1]);
                self.contract_right_level(site, &nodes, &prev_envs, &next_cached)?
            };

            for (node, env) in nodes.into_iter().zip(curr_envs.iter()) {
                if self.admit(env.len()) {
                    self.cache_right[site].insert(node.key, env.clone());
                }
            }
            if offset == 0 {
                for (&target, env) in top_miss_targets.iter().zip(curr_envs) {
                    right_envs[target] = env;
                }
                prev_envs = Vec::new();
            } else {
                prev_envs = curr_envs;
            }
        }

        Ok(())
    }

    fn contract_right_level(
        &self,
        site: usize,
        nodes: &[MissNode],
        next_misses: &[Vec<T>],
        next_cached: &[Vec<T>],
    ) -> Result<Vec<Vec<T>>> {
        let tensor = &self.tensors[site];
        let left_dim = tensor.left_dim();
        let right_dim = tensor.right_dim();
        let site_dim = tensor.site_dim();
        let mut curr_envs = vec![Vec::new(); nodes.len()];
        let groups = group_by_local_index(nodes, site_dim);

        for (s, group_ids) in groups {
            for &node_id in &group_ids {
                let child = resolve_parent(nodes[node_id].parent, next_misses, next_cached);
                if child.len() != right_dim {
                    return Err(SimpleTensorTrainError::InvalidOperation {
                        message: format!(
                            "Failed to evaluate right environment at site {site}: column vector length mismatch: expected {right_dim}, got {}",
                            child.len()
                        ),
                    });
                }
            }

            let slice = tensor.slice_site(s);
            if should_use_gemm(group_ids.len(), left_dim, right_dim) {
                let b = Matrix::from_col_major_vec(left_dim, right_dim, slice);
                let v_len = right_dim.checked_mul(group_ids.len()).ok_or_else(|| {
                    SimpleTensorTrainError::InvalidOperation {
                        message: format!(
                            "Right batch matrix shape {}x{} overflowed usize at site {site}",
                            right_dim,
                            group_ids.len()
                        ),
                    }
                })?;
                let mut v_data = Vec::with_capacity(v_len);
                for &node_id in &group_ids {
                    v_data.extend_from_slice(resolve_parent(
                        nodes[node_id].parent,
                        next_misses,
                        next_cached,
                    ));
                }
                let v = Matrix::from_col_major_vec(right_dim, group_ids.len(), v_data);
                let product =
                    mat_mul(&b, &v).map_err(|err| SimpleTensorTrainError::InvalidOperation {
                        message: format!(
                            "Failed to evaluate right environment at site {site}: {err}"
                        ),
                    })?;
                let prod_slice = product.as_col_major_slice();
                for (col, &node_id) in group_ids.iter().enumerate() {
                    let start = col * left_dim;
                    curr_envs[node_id] = prod_slice[start..start + left_dim].to_vec();
                }
            } else {
                for &node_id in &group_ids {
                    let child = resolve_parent(nodes[node_id].parent, next_misses, next_cached);
                    curr_envs[node_id] =
                        matrix_times_col_vector(&slice, left_dim, right_dim, child).map_err(
                            |err| SimpleTensorTrainError::InvalidOperation {
                                message: format!(
                                    "Failed to evaluate right environment at site {site}: {err}"
                                ),
                            },
                        )?;
                }
            }
        }

        Ok(curr_envs)
    }
}
