//! Paper-faithful chain specialization of successive randomized compression.
//!
//! Provenance: `contract` implements the right-to-left schedule in Algorithm 1
//! and Sections 3.1-3.5 of Camaño--Epperly--Tropp,
//! [arXiv:2504.06475](https://arxiv.org/abs/2504.06475). Its local contraction
//! ordering and adaptive loop were cross-checked against
//! `chriscamano/RandomMPOMPS/code/tensornetwork/contraction.py`,
//! `random_contraction` (lines 133--353) and `random_contraction_inc`
//! (lines 405--593). Prefix batching and the Q-column reuse optimization are
//! derived implementation choices, not claims that the author code contains
//! the same Rust abstractions; they are labelled `[AI-Supplied]` in the audit.

use anyhow::Result;
use rand::Rng;
use std::hash::Hash;

use tensor4all_core::{IndexLike, SvdTruncationPolicy, TensorLike};

use super::src_check::verify_center;
use super::src_check::ResolvedSrcCheck;
use super::src_probe::{
    batch_range_from_segments, connect_result_edge,
    contract_prefix_with_probed_site_pair_batch_range_using, contract_retaining_using,
    contract_site_pair_using, factorize_probe_batches_using, initial_width, local_output_indices,
    local_site_pairs, mark_result_canonical, maximum_site_width, next_segment_width,
    probed_site_pair_batch_range_using, product_dim, width_after_request, ProbeBank, SrcCenterOps,
    SrcOps,
};
use super::src_sum::{kept_stride, sum_centers, sum_sketches, Cancellation, SketchBatch};
use super::{SrcOptions, TreeTN};

/// Compress `sum_p X_p A` for the `states` `X_p` and the shared `operator` `A`.
///
/// Every state has the topology of the operator and the same external indices.
/// One product is a sum of one term.
// INVARIANT: all modes share the same chain recurrence and ordered probe stream.
#[allow(clippy::too_many_arguments)]
pub(super) fn contract_terms_using<T, V, R>(
    states: &[&TreeTN<T, V>],
    operator: &TreeTN<T, V>,
    center: &V,
    svd_policy: Option<SvdTruncationPolicy>,
    max_bond_dim: usize,
    src_options: &SrcOptions,
    rng: R,
    ops: &impl SrcCenterOps<T, V>,
) -> Result<TreeTN<T, V>>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    R: Rng,
{
    let first = states
        .first()
        .ok_or_else(|| anyhow::anyhow!("contract_src: a sum needs at least one term"))?;
    let mut chain = first
        .chain_order(center)
        .ok_or_else(|| anyhow::anyhow!("contract_src: expected a chain containing center"))?;
    // `chain_order` returns the path ending at the requested center, but the
    // recurrence below places the non-isometric tensor at `chain[0]` and a
    // left-canonical QR factor at every later site. Reverse the path so that
    // the requested center is the recurrence's actual center; otherwise the
    // recorded canonical center and edge directions describe the opposite
    // endpoint.
    chain.reverse();
    if states.iter().any(|state| !state.same_topology(operator)) {
        anyhow::bail!("contract_src: networks have incompatible topologies");
    }
    if chain.is_empty() {
        anyhow::bail!("contract_src: empty chain");
    }
    let check = src_options
        .error_check
        .map(|check| check.resolve(states, operator, ops))
        .transpose()?;

    let states = states
        .iter()
        .map(|state| state.sim_internal_inds())
        .collect::<Vec<_>>();
    let operator = operator.sim_internal_inds();
    let terms = states
        .iter()
        .map(|state| local_site_pairs(state, &operator, &chain))
        .collect::<Result<Vec<_>>>()?;
    let cached_terms = src_options.cached_terms.unwrap_or(terms.len());
    let mut cancellation = Cancellation::new(terms.len());
    if chain.len() == 1 {
        let mut result = TreeTN::new();
        let tensor = sum_centers(terms.len(), &mut cancellation, ops, |term| {
            contract_site_pair_using(terms[term][0].0, terms[term][0].1, &[], ops)
        })?;
        verify_center(&tensor, &cancellation, src_options, check.as_ref(), ops)?;
        result.add_tensor(chain[0].clone(), tensor)?;
        ops.canonicalize(&mut result, center)?;
        return Ok(result);
    }

    // Every term has the same outputs; the order of the first one is used.
    let outputs = chain
        .iter()
        .map(|node| local_output_indices(&states[0], &operator, node))
        .collect::<Result<Vec<_>>>()?;
    let cut_dimensions = chain_cut_dimensions(&states, &operator, &chain)?;
    let probe_indices = outputs[..outputs.len() - 1]
        .iter()
        .flat_map(|site| site.iter().cloned())
        .collect::<Vec<_>>();
    let last_output_dim = product_dim(&outputs[outputs.len() - 1])?;
    let last_maximum_width = maximum_site_width(
        max_bond_dim,
        last_output_dim,
        *cut_dimensions
            .last()
            .ok_or_else(|| anyhow::anyhow!("contract_src: chain has no internal cut"))?,
        src_options,
    );
    if last_maximum_width == 0 {
        anyhow::bail!("contract_src: last-site output space has zero dimension");
    }
    let mut probes = ProbeBank::new(probe_indices, 1, rng)?;
    if src_options.rtol.is_none() {
        return contract_fixed(FixedContractionRequest {
            center,
            svd_policy,
            max_bond_dim,
            chain: &chain,
            terms: &terms,
            cached_terms,
            outputs: &outputs,
            cut_dimensions: &cut_dimensions,
            probes: &mut probes,
            src_options,
            check: check.as_ref(),
            ops,
        });
    }
    let sketch_options = src_options.sketch_options(svd_policy.is_some());
    let mut prefixes = terms
        .iter()
        .enumerate()
        .map(|(term, local)| {
            PrefixCache::new(
                local,
                &outputs,
                sketch_options.rank_increment,
                kept_stride(term, cached_terms, chain.len() - 1),
            )
        })
        .collect::<Vec<_>>();

    let last = chain.len() - 1;
    let mut factors: Vec<Option<T>> = (0..chain.len()).map(|_| None).collect();
    let mut caps: Vec<Option<T::Index>> = (0..chain.len()).map(|_| None).collect();

    let last_initial_width = if sketch_options.rtol.is_some() {
        initial_width(last_maximum_width, &sketch_options)
    } else {
        last_maximum_width
    };
    let (last_factor, last_cap, mut cap_environments) = if outputs[last].is_empty() {
        let cap = T::Index::new_link(1)?;
        let factor = ops.ones(std::slice::from_ref(&cap)).map_err(|error| {
            anyhow::anyhow!("contract_src: scalar last-site cap construction failed: {error}")
        })?;
        let environments = scalar_environments(&terms, last, &factor, ops)?;
        (factor, cap, environments)
    } else {
        factorize_site_adaptive(
            FactorizeSiteRequest {
                outputs: &outputs[last],
                right_cap: None,
                terms: &terms,
                site: last,
                right_environments: None,
                initial_width: last_initial_width,
                maximum_width: last_maximum_width,
                src_options: &sketch_options,
                label: "last-site",
                cancellation: &mut cancellation,
                ops,
            },
            |start, width| {
                probes.extend_to(prefixes[0].width_after_request(start, width)?)?;
                sum_sketches(terms.len(), ops, |term| {
                    let (prefix, batch_index) =
                        prefixes[term].request(last - 1, start, width, &probes, ops)?;
                    let local = terms[term][last];
                    let after_a = contract_retaining_using(&[&prefix, local.0], &batch_index, ops)
                        .map_err(|error| {
                            anyhow::anyhow!(
                                "contract_src: last-site prefix-A contraction failed: {error}"
                            )
                        })?;
                    contract_retaining_using(&[&after_a, local.1], &batch_index, ops)
                        .map(|tensor| (tensor, batch_index))
                        .map_err(|error| {
                            anyhow::anyhow!("contract_src: last-site sketch failed: {error}")
                        })
                })
            },
        )?
    };
    caps[last] = Some(last_cap);
    factors[last] = Some(last_factor);

    for site in (1..last).rev() {
        let right_environments = cap_environments;
        let right_cap = caps[site + 1]
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("contract_src: missing right cap at site {site}"))?;
        let row_dim = product_dim(&outputs[site])?
            .checked_mul(right_cap.dim())
            .ok_or_else(|| {
                anyhow::anyhow!("contract_src: site {site} sketch row dimension overflow")
            })?;
        let cut_dimension = cut_dimensions[site - 1].max(cut_dimensions[site]);
        let site_max_width =
            maximum_site_width(max_bond_dim, row_dim, cut_dimension, &sketch_options);
        if site_max_width == 0 {
            anyhow::bail!("contract_src: site {site} sketch row space is empty");
        }
        let site_initial_width = if sketch_options.rtol.is_some() {
            initial_width(site_max_width, &sketch_options)
        } else {
            site_max_width
        };
        let label = format!("site {site}");
        let (factor, cap, next_environments) = factorize_site_adaptive(
            FactorizeSiteRequest {
                outputs: &outputs[site],
                right_cap: Some(right_cap),
                terms: &terms,
                site,
                right_environments: Some(&right_environments),
                initial_width: site_initial_width,
                maximum_width: site_max_width,
                src_options: &sketch_options,
                label: &label,
                cancellation: &mut cancellation,
                ops,
            },
            |start, width| {
                probes.extend_to(prefixes[0].width_after_request(start, width)?)?;
                sum_sketches(terms.len(), ops, |term| {
                    let (stacked, batch_index) =
                        prefixes[term].request(site - 1, start, width, &probes, ops)?;
                    let local = terms[term][site];
                    let after_a = contract_retaining_using(&[&stacked, local.0], &batch_index, ops)
                        .map_err(|error| {
                            anyhow::anyhow!(
                                "contract_src: site {site} prefix-A contraction failed: {error}"
                            )
                        })?;
                    let after_b = contract_retaining_using(&[&after_a, local.1], &batch_index, ops)
                        .map_err(|error| {
                            anyhow::anyhow!(
                                "contract_src: site {site} prefix-B contraction failed: {error}"
                            )
                        })?;
                    contract_retaining_using(
                        &[&after_b, &right_environments[term]],
                        &batch_index,
                        ops,
                    )
                    .map(|tensor| (tensor, batch_index))
                    .map_err(|error| {
                        anyhow::anyhow!("contract_src: site {site} sketch failed: {error}")
                    })
                })
            },
        )?;
        caps[site] = Some(cap);
        factors[site] = Some(factor);
        cap_environments = next_environments;
    }

    let first = sum_centers(terms.len(), &mut cancellation, ops, |term| {
        let local = terms[term][0];
        contract_site_pair_using(local.0, local.1, &[&cap_environments[term]], ops).map_err(
            |error| anyhow::anyhow!("contract_src: first-site contraction failed: {error}"),
        )
    })?;
    verify_center(&first, &cancellation, src_options, check.as_ref(), ops)?;
    factors[0] = Some(first);

    let mut result = TreeTN::new();
    for (site, node) in chain.iter().enumerate() {
        let tensor = factors[site]
            .take()
            .ok_or_else(|| anyhow::anyhow!("contract_src: missing result tensor at site {site}"))?;
        result.add_tensor(node.clone(), tensor)?;
    }
    for site in 1..chain.len() {
        connect_result_edge(&mut result, &chain[site - 1], &chain[site])?;
    }

    let rooted_edges = chain
        .windows(2)
        .map(|sites| (sites[1].clone(), sites[0].clone()))
        .collect::<Vec<_>>();
    // Recorded first, so that the truncation does not repeat these QRs (#1888).
    mark_result_canonical(&mut result, center, &rooted_edges)?;
    if src_options.final_svd {
        ops.truncate(
            &mut result,
            center,
            svd_policy,
            max_bond_dim,
            "contract_src: final truncate",
        )?;
    }
    Ok(result)
}

/// The local tensors `(X_p, A)` of one term at every site of the chain.
type LocalPairs<'a, T> = Vec<(&'a T, &'a T)>;

struct FixedContractionRequest<'a, T, V, R, Ops>
where
    T: TensorLike,
{
    center: &'a V,
    svd_policy: Option<SvdTruncationPolicy>,
    max_bond_dim: usize,
    chain: &'a [V],
    terms: &'a [LocalPairs<'a, T>],
    cached_terms: usize,
    outputs: &'a [Vec<T::Index>],
    cut_dimensions: &'a [usize],
    probes: &'a mut ProbeBank<T::Index, R>,
    src_options: &'a SrcOptions,
    check: Option<&'a ResolvedSrcCheck>,
    ops: &'a Ops,
}

fn contract_fixed<T, V, R>(
    request: FixedContractionRequest<'_, T, V, R, impl SrcCenterOps<T, V>>,
) -> Result<TreeTN<T, V>>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    R: Rng,
{
    let FixedContractionRequest {
        center,
        svd_policy,
        max_bond_dim,
        chain,
        terms,
        cached_terms,
        outputs,
        cut_dimensions,
        probes,
        src_options,
        check,
        ops,
    } = request;
    let last = chain.len() - 1;
    let final_svd = src_options.final_svd;
    let mut cancellation = Cancellation::new(terms.len());
    let fixed_options = SrcOptions::fixed().with_final_svd(final_svd);
    let last_maximum_width = maximum_site_width(
        max_bond_dim,
        product_dim(&outputs[last])?,
        *cut_dimensions
            .last()
            .ok_or_else(|| anyhow::anyhow!("contract_src: chain has no internal cut"))?,
        &fixed_options,
    );
    if last_maximum_width == 0 {
        anyhow::bail!("contract_src: last-site output space has zero dimension");
    }
    let mut prefixes = terms
        .iter()
        .enumerate()
        .map(|(term, local)| {
            BatchedPrefixCache::new(local, outputs, kept_stride(term, cached_terms, last))
        })
        .collect::<Vec<_>>();
    let mut factors: Vec<Option<T>> = (0..chain.len()).map(|_| None).collect();
    let mut caps: Vec<Option<T::Index>> = (0..chain.len()).map(|_| None).collect();

    let (last_factor, last_cap, mut cap_environments) = if outputs[last].is_empty() {
        let cap = T::Index::new_link(1)?;
        let factor = ops.ones(std::slice::from_ref(&cap)).map_err(|error| {
            anyhow::anyhow!("contract_src: scalar last-site cap construction failed: {error}")
        })?;
        let environments = scalar_environments(terms, last, &factor, ops)?;
        (factor, cap, environments)
    } else {
        probes.extend_to(last_maximum_width)?;
        let (sketch, _, _) = sum_sketches(terms.len(), ops, |term| {
            let (prefix, batch) =
                prefixes[term].batch(last - 1, last_maximum_width, probes, ops)?;
            contract_prefix_with_probed_site_pair_batch_range_using(
                &prefix,
                terms[term][last].0,
                terms[term][last].1,
                &[],
                &*probes,
                0,
                last_maximum_width,
                &batch,
                ops,
            )
            .map(|sketch| (sketch, batch))
            .map_err(|error| anyhow::anyhow!("contract_src: last-site sketch failed: {error}"))
        })?;
        let (factor, cap) = factorize_fixed_batch(&sketch, &outputs[last], "last-site", ops)?;
        let environments = project_terms(terms, last, &factor, None, "last-site", ops)?;
        (factor, cap, environments)
    };
    caps[last] = Some(last_cap);
    factors[last] = Some(last_factor);

    for site in (1..last).rev() {
        let right_environments = cap_environments;
        let right_cap = caps[site + 1]
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("contract_src: missing right cap at site {site}"))?;
        let row_dim = product_dim(&outputs[site])?
            .checked_mul(right_cap.dim())
            .ok_or_else(|| {
                anyhow::anyhow!("contract_src: site {site} sketch row dimension overflow")
            })?;
        let cut_dimension = cut_dimensions[site - 1].max(cut_dimensions[site]);
        let site_max_width =
            maximum_site_width(max_bond_dim, row_dim, cut_dimension, &fixed_options);
        if site_max_width == 0 {
            anyhow::bail!("contract_src: site {site} sketch row space is empty");
        }
        let mut left_indices = outputs[site].clone();
        left_indices.push(right_cap.clone());
        probes.extend_to(site_max_width)?;
        let (sketch, _, _) = sum_sketches(terms.len(), ops, |term| {
            let (prefix, batch) = prefixes[term].batch(site - 1, site_max_width, probes, ops)?;
            let prefix_local = contract_prefix_with_probed_site_pair_batch_range_using(
                &prefix,
                terms[term][site].0,
                terms[term][site].1,
                &[],
                &*probes,
                0,
                site_max_width,
                &batch,
                ops,
            )
            .map_err(|error| {
                anyhow::anyhow!("contract_src: site {site} prefix contraction failed: {error}")
            })?;
            ops.contract(&[&prefix_local, &right_environments[term]])
                .map(|sketch| (sketch, batch))
                .map_err(|error| {
                    anyhow::anyhow!("contract_src: site {site} sketch failed: {error}")
                })
        })?;
        let label = format!("site {site}");
        let (factor, cap) = factorize_fixed_batch(&sketch, &left_indices, &label, ops)?;
        let next_environments =
            project_terms(terms, site, &factor, Some(&right_environments), &label, ops)?;
        caps[site] = Some(cap);
        factors[site] = Some(factor);
        cap_environments = next_environments;
    }

    let first = sum_centers(terms.len(), &mut cancellation, ops, |term| {
        let local = terms[term][0];
        contract_site_pair_using(local.0, local.1, &[&cap_environments[term]], ops).map_err(
            |error| anyhow::anyhow!("contract_src: first-site contraction failed: {error}"),
        )
    })?;
    verify_center(&first, &cancellation, src_options, check, ops)?;
    factors[0] = Some(first);

    let mut result = TreeTN::new();
    for (site, node) in chain.iter().enumerate() {
        let tensor = factors[site]
            .take()
            .ok_or_else(|| anyhow::anyhow!("contract_src: missing result tensor at site {site}"))?;
        result.add_tensor(node.clone(), tensor)?;
    }
    for site in 1..chain.len() {
        connect_result_edge(&mut result, &chain[site - 1], &chain[site])?;
    }
    let rooted_edges = chain
        .windows(2)
        .map(|sites| (sites[1].clone(), sites[0].clone()))
        .collect::<Vec<_>>();
    // Recorded first, so that the truncation does not repeat these QRs (#1888).
    mark_result_canonical(&mut result, center, &rooted_edges)?;
    if final_svd {
        ops.truncate(
            &mut result,
            center,
            svd_policy,
            max_bond_dim,
            "contract_src: final truncate",
        )?;
    }
    Ok(result)
}

/// Largest rank of the summed product at every cut: the ranks of the terms add.
fn chain_cut_dimensions<T, V>(
    states: &[TreeTN<T, V>],
    operator: &TreeTN<T, V>,
    chain: &[V],
) -> Result<Vec<usize>>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let bond_dim = |tree: &TreeTN<T, V>, left: &V, right: &V| {
        let edge = tree
            .edge_between(left, right)
            .ok_or_else(|| anyhow::anyhow!("contract_src: chain edge is missing"))?;
        tree.bond_index(edge)
            .map(IndexLike::dim)
            .ok_or_else(|| anyhow::anyhow!("contract_src: chain bond is missing"))
    };
    chain
        .windows(2)
        .map(|sites| {
            let state_dim = states.iter().try_fold(0usize, |sum, state| {
                sum.checked_add(bond_dim(state, &sites[0], &sites[1])?)
                    .ok_or_else(|| anyhow::anyhow!("contract_src: chain cut dimension overflow"))
            })?;
            state_dim
                .checked_mul(bond_dim(operator, &sites[0], &sites[1])?)
                .ok_or_else(|| anyhow::anyhow!("contract_src: chain cut dimension overflow"))
        })
        .collect()
}

/// Environments of a last site without outputs: the local product of each term
/// with the shared cap `factor`.
fn scalar_environments<T: TensorLike>(
    terms: &[LocalPairs<'_, T>],
    last: usize,
    factor: &T,
    ops: &dyn SrcOps<T>,
) -> Result<Vec<T>> {
    terms
        .iter()
        .map(|local| {
            let product = contract_site_pair_using(local[last].0, local[last].1, &[], ops)?;
            ops.outer(&product, factor).map_err(|error| {
                anyhow::anyhow!(
                    "contract_src: scalar last-site environment construction failed: {error}"
                )
            })
        })
        .collect()
}

/// Project every term on the shared `factor` of `site`.
fn project_terms<T: TensorLike>(
    terms: &[LocalPairs<'_, T>],
    site: usize,
    factor: &T,
    right_environments: Option<&[T]>,
    label: &str,
    ops: &dyn SrcOps<T>,
) -> Result<Vec<T>> {
    let factor_conj = ops.conjugate(factor)?;
    terms
        .iter()
        .enumerate()
        .map(|(term, local)| {
            let mut factors = vec![&factor_conj];
            factors.extend(right_environments.map(|environments| &environments[term]));
            contract_site_pair_using(local[site].0, local[site].1, &factors, ops).map_err(|error| {
                anyhow::anyhow!("contract_src: {label} environment failed: {error}")
            })
        })
        .collect()
}

/// Whether a prefix cache that serves `requested` stores `site`: all sites
/// without a stride, else the multiples of the stride and the requested site.
fn is_stored(stride: Option<usize>, site: usize, requested: usize) -> bool {
    stride.is_none_or(|stride| site == requested || site.is_multiple_of(stride))
}

fn factorize_fixed_batch<T>(
    sketch: &T,
    left_indices: &[T::Index],
    label: &str,
    ops: &dyn SrcOps<T>,
) -> Result<(T, T::Index)>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
{
    let factorized = ops.factorize(sketch, left_indices).map_err(|error| {
        anyhow::anyhow!(
            "contract_src: {label} QR failed: {error}; sketch indices={:?}, left indices={:?}",
            sketch.external_indices(),
            left_indices
        )
    })?;
    Ok((factorized.left, factorized.bond_index))
}

/// Prefix environments of one pair of networks for the adaptive path.
///
/// The cache holds only data of this pair. The probes and the numerical
/// operations are arguments of [`Self::request`], so several caches can read the
/// same probes. The owner of the probes extends them first, to
/// [`Self::width_after_request`].
struct PrefixCache<'a, T>
where
    T: TensorLike,
{
    local: &'a [(&'a T, &'a T)],
    outputs: &'a [Vec<T::Index>],
    batch_size: usize,
    /// Which sites are stored; see [`is_stored`].
    stride: Option<usize>,
    // Per-site list of (batch tensor, batch index, width) segments, storing
    // whatever chunk each `grow_segment` call actually produced. The first
    // segment may be narrower than `batch_size`; subsequent segments stay on
    // the full rank-increment grid.
    segments: Vec<Vec<(T, T::Index, usize)>>,
    segment_total_width: usize,
}

/// Batched (whole-width-at-once) prefix cache for the fixed-rank path.
///
/// Unlike [`PrefixCache`] (used by the adaptive path, which needs individual
/// per-column tensors for its incremental QR), `contract_fixed` always wants
/// one `width`-wide batch-indexed tensor per site. Grows `combined` by
/// concatenating (`concatenate_along_new_index`) exactly one new segment onto
/// the existing combined tensor per width-growth step -- O(1) amortized
/// concatenate calls per site, not the O(segments-seen-so-far) full
/// re-concatenation the earlier version of this cache did, and not the
/// N-reshape-then-concatenate cost `stack_along_new_index` pays per
/// individual column (`EagerTensor::stack` reshapes every input before
/// concatenating; `concatenate_along_new_index` reshapes none, since the
/// segments already carry a batch axis from their own construction).
/// Mirrors how the reference Python implementation's `envs` cache needs no
/// re-concatenation once a column is computed for a site.
///
/// Like [`PrefixCache`], it holds only data of one pair of networks.
struct BatchedPrefixCache<'a, T>
where
    T: TensorLike,
{
    local: &'a [(&'a T, &'a T)],
    outputs: &'a [Vec<T::Index>],
    /// Which sites are stored; see [`is_stored`]. The others are `None` in
    /// `combined`.
    stride: Option<usize>,
    combined: Vec<Option<T>>,
    combined_batch: Option<T::Index>,
    generated_width: usize,
}

impl<'a, T> BatchedPrefixCache<'a, T>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
{
    fn new(
        local: &'a [(&'a T, &'a T)],
        outputs: &'a [Vec<T::Index>],
        stride: Option<usize>,
    ) -> Self {
        Self {
            local,
            outputs,
            stride,
            combined: Vec::new(),
            combined_batch: None,
            generated_width: 0,
        }
    }

    /// Return the first `width` columns of the prefix at `site`. `probes` must
    /// hold at least `width` columns.
    fn batch<R>(
        &mut self,
        site: usize,
        width: usize,
        probes: &ProbeBank<T::Index, R>,
        ops: &dyn SrcOps<T>,
    ) -> Result<(T, T::Index)> {
        if width < self.generated_width {
            // The chain schedule normally grows the requested width while
            // sweeping right-to-left. Reset on a decrease so growth stays a
            // simple monotonic append rather than needing to shrink a
            // combined tensor back down.
            self.combined = Vec::new();
            self.combined_batch = None;
            self.generated_width = 0;
        }
        if width > self.generated_width {
            let start = self.generated_width;
            let segment_width = width - start;
            let segment_batch = T::Index::new_link(segment_width)?;
            let mut prefix = probed_site_pair_batch_range_using(
                self.local[0].0,
                self.local[0].1,
                &self.outputs[0],
                probes,
                start,
                segment_width,
                &segment_batch,
                ops,
            )?;
            let mut segment_prefixes = vec![Some(prefix.clone())];
            // The sweep never returns to a site right of the request.
            let last_prefix = match self.stride {
                Some(_) => site,
                None => self.local.len() - 2,
            };
            for prefix_site in 1..=last_prefix {
                prefix = contract_prefix_with_probed_site_pair_batch_range_using(
                    &prefix,
                    self.local[prefix_site].0,
                    self.local[prefix_site].1,
                    &self.outputs[prefix_site],
                    probes,
                    start,
                    segment_width,
                    &segment_batch,
                    ops,
                )?;
                let stored = is_stored(self.stride, prefix_site, site);
                segment_prefixes.push(stored.then(|| prefix.clone()));
            }
            if start == 0 {
                // The first segment already spans the whole requested width,
                // so it IS the combined tensor -- its own `segment_batch` is
                // the combined batch index, not a fresh one (the tensors in
                // `segment_prefixes` don't carry any other batch index, so
                // claiming a different one here would make every downstream
                // `contract_retaining_using` call fail to find it).
                self.combined = segment_prefixes;
                self.combined_batch = Some(segment_batch);
            } else {
                let previous_batch = self
                    .combined_batch
                    .clone()
                    .ok_or_else(|| anyhow::anyhow!("contract_src: prefix batch is missing"))?;
                let combined_batch = T::Index::new_link(width)?;
                self.combined.truncate(segment_prefixes.len());
                for (combined, segment) in self.combined.iter_mut().zip(segment_prefixes) {
                    if let (Some(old), Some(new)) = (&*combined, &segment) {
                        *combined = Some(ops.concatenate(
                            &[old, new],
                            &[previous_batch.clone(), segment_batch.clone()],
                            combined_batch.clone(),
                        )?);
                    }
                }
                self.combined_batch = Some(combined_batch);
            }
            self.generated_width = width;
        }
        let batch = self
            .combined_batch
            .clone()
            .ok_or_else(|| anyhow::anyhow!("contract_src: prefix batch is missing"))?;
        if self.stride.is_some() {
            self.combined.truncate(site + 1);
        }
        let (nearest, mut prefix) = self
            .combined
            .iter()
            .enumerate()
            .take(site + 1)
            .rev()
            .find_map(|(kept, prefix)| Some((kept, prefix.clone()?)))
            .ok_or_else(|| anyhow::anyhow!("contract_src: prefix batch is missing"))?;
        for next in nearest + 1..=site {
            prefix = contract_prefix_with_probed_site_pair_batch_range_using(
                &prefix,
                self.local[next].0,
                self.local[next].1,
                &self.outputs[next],
                probes,
                0,
                self.generated_width,
                &batch,
                ops,
            )?;
        }
        Ok((prefix, batch))
    }
}

impl<'a, T> PrefixCache<'a, T>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
{
    fn new(
        local: &'a [(&'a T, &'a T)],
        outputs: &'a [Vec<T::Index>],
        batch_size: usize,
        stride: Option<usize>,
    ) -> Self {
        Self {
            local,
            outputs,
            stride,
            batch_size: batch_size.max(1),
            segments: (0..local.len() - 1).map(|_| Vec::new()).collect(),
            segment_total_width: 0,
        }
    }

    /// Compute one new segment covering `[start, start + width)` at site 0.
    /// [`Self::extend_segments_to`] propagates it farther only when requested.
    fn grow_segment<R>(
        &mut self,
        start: usize,
        width: usize,
        probes: &ProbeBank<T::Index, R>,
        ops: &dyn SrcOps<T>,
    ) -> Result<()> {
        let batch = T::Index::new_link(width)?;
        let prefix = probed_site_pair_batch_range_using(
            self.local[0].0,
            self.local[0].1,
            &self.outputs[0],
            probes,
            start,
            width,
            &batch,
            ops,
        )?;
        self.segments[0].push((prefix, batch, width));
        self.segment_total_width += width;
        Ok(())
    }

    /// Extend cached segments just far enough to serve `site` through `end`.
    ///
    /// With a stride, only its multiples and `site` itself are stored. The
    /// sweep never returns to a site right of `site`, so those are dropped.
    fn extend_segments_to<R>(
        &mut self,
        site: usize,
        end: usize,
        probes: &ProbeBank<T::Index, R>,
        ops: &dyn SrcOps<T>,
    ) -> Result<()> {
        if self.stride.is_some() {
            for passed in &mut self.segments[site + 1..] {
                passed.clear();
            }
        }
        let mut covered = 0;
        for segment in 0..self.segments[0].len() {
            if covered >= end {
                break;
            }
            let nearest = (0..=site)
                .rev()
                .find(|&stored| self.segments[stored].len() > segment)
                .ok_or_else(|| anyhow::anyhow!("contract_src: missing prefix segment"))?;
            let (mut prefix, batch, width) = self.segments[nearest][segment].clone();
            for next_site in nearest + 1..=site {
                prefix = contract_prefix_with_probed_site_pair_batch_range_using(
                    &prefix,
                    self.local[next_site].0,
                    self.local[next_site].1,
                    &self.outputs[next_site],
                    probes,
                    covered,
                    width,
                    &batch,
                    ops,
                )?;
                if is_stored(self.stride, next_site, site) {
                    debug_assert_eq!(self.segments[next_site].len(), segment);
                    self.segments[next_site].push((prefix.clone(), batch.clone(), width));
                }
            }
            covered += width;
        }
        Ok(())
    }

    /// Number of columns the cache holds after a request for
    /// `[start, start + width)`, and so the width the probes need for it.
    fn width_after_request(&self, start: usize, width: usize) -> Result<usize> {
        width_after_request(self.segment_total_width, self.batch_size, start, width)
    }

    /// Return `[start, start + width)` as one batch-indexed tensor for
    /// `site`, growing new segments first if the requested range extends
    /// past what is cached.
    ///
    /// The common case (the request is exactly one stored segment) returns that
    /// segment directly. Any other request takes the overlapping column range of
    /// each covering segment in one operation and joins the ranges; see
    /// [`batch_range_from_segments`]. Requests are off the segment grid whenever
    /// a site's first width or its cap is not a multiple of `batch_size`. Only
    /// the initial segment may be narrower than `batch_size`; later growth
    /// deliberately computes a full segment so rank increments remain aligned
    /// across sites.
    fn request<R>(
        &mut self,
        site: usize,
        start: usize,
        width: usize,
        probes: &ProbeBank<T::Index, R>,
        ops: &dyn SrcOps<T>,
    ) -> Result<(T, T::Index)> {
        let requested_end = start
            .checked_add(width)
            .ok_or_else(|| anyhow::anyhow!("contract_src: requested probe range overflows"))?;
        while self.segment_total_width < requested_end {
            let next_start = self.segment_total_width;
            let next_width = next_segment_width(next_start, self.batch_size, requested_end);
            self.grow_segment(next_start, next_width, probes, ops)?;
        }
        self.extend_segments_to(site, requested_end, probes, ops)?;

        let segments = self.segments[site]
            .iter()
            .map(|(tensor, batch, _)| (tensor, batch));
        batch_range_from_segments(segments, start, width, ops).map_err(|error| {
            anyhow::anyhow!(
                "contract_src: site {site} segment request [{start}, {requested_end}) failed: {error}"
            )
        })
    }
}

struct FactorizeSiteRequest<'a, T>
where
    T: TensorLike,
{
    outputs: &'a [T::Index],
    right_cap: Option<&'a T::Index>,
    terms: &'a [LocalPairs<'a, T>],
    site: usize,
    right_environments: Option<&'a [T]>,
    initial_width: usize,
    maximum_width: usize,
    src_options: &'a SrcOptions,
    label: &'a str,
    cancellation: &'a mut Cancellation,
    ops: &'a dyn SrcOps<T>,
}

fn factorize_site_adaptive<T, F>(
    request: FactorizeSiteRequest<'_, T>,
    make_batch: F,
) -> Result<(T, T::Index, Vec<T>)>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
    F: FnMut(usize, usize) -> Result<SketchBatch<T>>,
{
    let FactorizeSiteRequest {
        outputs,
        right_cap,
        terms,
        site,
        right_environments,
        initial_width,
        maximum_width,
        src_options,
        label,
        cancellation,
        ops,
    } = request;
    let mut left = outputs.to_vec();
    if let Some(right_cap) = right_cap {
        left.push(right_cap.clone());
    }
    let (factor, cap) = factorize_probe_batches_using(
        &left,
        initial_width,
        maximum_width,
        src_options,
        label,
        make_batch,
        cancellation,
        ops,
    )?;
    let environments = project_terms(terms, site, &factor, right_environments, label, ops)?;
    Ok((factor, cap, environments))
}

#[cfg(test)]
mod tests;
