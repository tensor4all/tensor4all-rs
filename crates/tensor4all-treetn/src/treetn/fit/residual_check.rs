//! The random-probe residual check of a Fit contraction and of a sum fit.
//!
//! A probe draws a random tensor train `z` of bond dimension `rank` on the
//! fitted network's site indices and compares two overlaps,
//!
//! ```text
//! |⟨z, C⟩ - ⟨z, target⟩| / |⟨z, target⟩|,    target = A B  or  Σᵢ Tᵢ,
//! ```
//!
//! each contracted node by node from the networks themselves, so neither `A B`
//! nor the sum is ever formed.

use std::hash::Hash;

use anyhow::{Context, Result};
use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rustc_hash::{FxHashMap, FxHashSet};
use tensor4all_core::{AnyScalar, IndexLike, TensorLike};

use super::{contract_fit_tensor_refs, tensor_at_node};
use crate::error::TreeTNOperationError;
use crate::linsolve::square::probe::{self, ProbeSpec};
use crate::treetn::contraction::LeafOps;
use crate::treetn::TreeTN;
use crate::ResidualCheck;

/// The outcome of the random-probe residual check of a Fit contraction or a
/// sum fit, requested with [`ResidualCheck::RandomProbe`].
///
/// `estimate` is the largest relative probe residual over the samples; the
/// check passes when it lies below `tol`. It is an estimate, not a bound: one
/// random probe whose overlap with the target is small inflates it, so a failed
/// check is a reason to look at the result, not a proof that it is wrong.
///
/// [`fit_sum_with_report`](crate::fit_sum_with_report) returns it in
/// [`FitSumResult::residual_check`](crate::FitSumResult::residual_check);
/// entries that return a bare network return it inside
/// [`TreeTNOperationError::FitResidualCheckFailed`] when the check fails.
///
/// # Examples
///
/// ```
/// use tensor4all_treetn::FitResidualReport;
///
/// let report = FitResidualReport { estimate: 1.0e-9, tol: 1.0e-6, passed: true };
/// assert!(report.passed);
/// assert!(report.estimate < report.tol);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitResidualReport {
    /// The largest relative probe residual over the samples. A sample whose
    /// overlap is not finite counts as `+inf`.
    pub estimate: f64,
    /// The tolerance of the check, [`ResidualCheck::RandomProbe`]'s `tol`.
    pub tol: f64,
    /// `estimate < tol`.
    pub passed: bool,
}

/// What a fitted network approximates: the product `A B` of a Fit contraction
/// or the sum of the terms of a sum fit.
pub(super) enum FitTarget<'a, T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    /// `A B`, contracted over the site indices the two operands share.
    Product {
        a: &'a TreeTN<T, V>,
        b: &'a TreeTN<T, V>,
    },
    /// `Σᵢ Tᵢ`, each term on the fitted network's topology and site dimensions.
    Sum(&'a [TreeTN<T, V>]),
}

/// Refuse a residual check the Fit routes cannot run.
///
/// [`ResidualCheck::Full`] would form the exact product or sum, which is what
/// a Fit avoids; invalid [`ResidualCheck::RandomProbe`] parameters are refused
/// as [`ResidualCheck::validate`] refuses them. Called before any tensor work.
pub(crate) fn validate_fit_residual_check(
    check: &ResidualCheck,
) -> std::result::Result<(), TreeTNOperationError> {
    if check.is_full() {
        return Err(TreeTNOperationError::invalid_configuration(
            anyhow::anyhow!(
            "ResidualCheck::Full is not supported by Fit or fit_sum, because it forms the exact \
             product or sum; use ResidualCheck::RandomProbe or ResidualCheck::Off"
        ),
        ));
    }
    check
        .validate()
        .map_err(TreeTNOperationError::invalid_configuration)
}

/// Run the check `check` asks for on `fitted`; `None` when it is
/// [`ResidualCheck::Off`].
pub(super) fn check_fit<T, V>(
    fitted: &TreeTN<T, V>,
    target: FitTarget<'_, T, V>,
    check: &ResidualCheck,
    leaves: &dyn LeafOps<T>,
) -> std::result::Result<Option<FitResidualReport>, TreeTNOperationError>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let Some((spec, tol)) = probe::probe_spec(check) else {
        return Ok(None);
    };
    let estimate = probe_estimate(fitted, target, spec, leaves).context("fit residual check")?;
    Ok(Some(FitResidualReport {
        estimate,
        tol,
        passed: estimate < tol,
    }))
}

/// Like [`check_fit`], for an entry that returns a bare network: a failed
/// check becomes [`TreeTNOperationError::FitResidualCheckFailed`].
pub(super) fn enforce_fit_check<T, V>(
    fitted: &TreeTN<T, V>,
    target: FitTarget<'_, T, V>,
    check: &ResidualCheck,
    leaves: &dyn LeafOps<T>,
) -> std::result::Result<(), TreeTNOperationError>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    failed_check(check_fit(fitted, target, check, leaves)?)
}

/// Turn a failed report into [`TreeTNOperationError::FitResidualCheckFailed`].
pub(super) fn failed_check(
    report: Option<FitResidualReport>,
) -> std::result::Result<(), TreeTNOperationError> {
    match report {
        Some(report) if !report.passed => Err(TreeTNOperationError::FitResidualCheckFailed {
            report,
            context: String::new(),
        }),
        _ => Ok(()),
    }
}

/// The largest relative probe residual of `fitted` against `target` over
/// `spec.samples` probes drawn from one ChaCha8 stream seeded with `spec.seed`.
fn probe_estimate<T, V>(
    fitted: &TreeTN<T, V>,
    target: FitTarget<'_, T, V>,
    spec: ProbeSpec,
    leaves: &dyn LeafOps<T>,
) -> Result<f64>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let mut rng = ChaCha8Rng::seed_from_u64(spec.seed);
    let probes = (0..spec.samples)
        .map(|_| probe::random_probe_state(fitted, spec.rank, &mut rng, leaves))
        .collect::<Result<Vec<_>>>()?;
    let overlap =
        |z: &TreeTN<T, V>, kets: &[&TreeTN<T, V>]| overlap(z, kets, leaves).map(Complex64::from);
    let target_overlaps: Vec<Complex64> = match target {
        FitTarget::Product { a, b } => probes
            .iter()
            .map(|z| overlap(z, &[a, b]))
            .collect::<Result<_>>()?,
        FitTarget::Sum(terms) => {
            let mut sums = vec![Complex64::new(0.0, 0.0); probes.len()];
            // One term on the fitted site indices at a time, so the check holds
            // at most one extra copy of a term.
            for term in terms {
                let term = term.reindex_site_space_like(fitted)?;
                for (sum, z) in sums.iter_mut().zip(&probes) {
                    *sum += overlap(z, &[&term])?;
                }
            }
            sums
        }
    };
    let ratios = probes
        .iter()
        .zip(target_overlaps)
        .map(|(z, target_overlap)| Ok(probe::probe_ratio(overlap(z, &[fitted])?, target_overlap)))
        .collect::<Result<Vec<f64>>>()?;
    Ok(probe::max_ratio(ratios))
}

/// The overlap `⟨bra, ket₁ ket₂ …⟩ = Σ conj(bra) ket₁ ket₂ …` of networks with
/// one topology, contracted node by node without forming the product of the
/// kets.
///
/// The kets' internal bonds are replaced by fresh ones, so networks that share
/// bond ids contract correctly. The tree is rooted at the smallest node name
/// and folded in a fixed post order, and each node contracts the kets' tensors,
/// then `conj(bra)`, then its children's environments, so the result is
/// deterministic.
pub(super) fn overlap<T, V>(
    bra: &TreeTN<T, V>,
    kets: &[&TreeTN<T, V>],
    leaves: &dyn LeafOps<T>,
) -> Result<AnyScalar>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    if kets.iter().any(|ket| !bra.same_topology(ket)) {
        anyhow::bail!("overlap requires matching tree topologies");
    }
    let kets: Vec<TreeTN<T, V>> = kets.iter().map(|ket| ket.sim_internal_inds()).collect();
    let network = bra.site_index_network();
    let root = bra
        .node_names()
        .into_iter()
        .min()
        .ok_or_else(|| anyhow::anyhow!("overlap requires a nonempty tree"))?;
    let post_order = network
        .post_order_dfs(&root)
        .ok_or_else(|| anyhow::anyhow!("overlap could not traverse the tree"))?;

    // Children of every node towards the root, in ascending name order.
    let mut children_of: FxHashMap<V, Vec<V>> = FxHashMap::default();
    let mut stack = vec![root.clone()];
    let mut seen: FxHashSet<V> = FxHashSet::default();
    seen.insert(root.clone());
    while let Some(node) = stack.pop() {
        let mut neighbors: Vec<V> = network.neighbors(&node).collect();
        neighbors.sort();
        for neighbor in neighbors {
            if seen.insert(neighbor.clone()) {
                children_of
                    .entry(node.clone())
                    .or_default()
                    .push(neighbor.clone());
                stack.push(neighbor);
            }
        }
    }

    let mut environments: FxHashMap<V, T> = FxHashMap::default();
    for node in &post_order {
        let child_envs = children_of
            .get(node)
            .map(|children| {
                children
                    .iter()
                    .map(|child| {
                        environments.remove(child).ok_or_else(|| {
                            anyhow::anyhow!("overlap is missing a child environment")
                        })
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .unwrap_or_else(|| Ok(Vec::new()))?;
        let bra_conj = leaves.conj(tensor_at_node(bra, node, "bra")?)?;
        let mut refs: Vec<&T> = kets
            .iter()
            .map(|ket| tensor_at_node(ket, node, "ket"))
            .collect::<Result<_>>()?;
        refs.push(&bra_conj);
        refs.extend(child_envs.iter());
        let environment = contract_fit_tensor_refs(&refs, leaves)?;
        environments.insert(node.clone(), environment);
    }
    let scalar = environments
        .remove(&root)
        .ok_or_else(|| anyhow::anyhow!("overlap root environment is missing"))?;
    if !environments.is_empty() {
        anyhow::bail!("overlap left unused environments");
    }
    leaves.read_scalar(&scalar)
}
