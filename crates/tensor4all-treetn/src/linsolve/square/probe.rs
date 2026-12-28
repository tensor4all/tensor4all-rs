//! Randomized low-rank residual probes for `square_linsolve`.
//!
//! A probe draws a small random tensor train `z` on the solution's site
//! indices and estimates the residual from
//!
//! ```text
//! |⟨x, (a₀ + a₁ A)† z⟩ - ⟨b, z⟩| / |⟨b, z⟩|.
//! ```
//!
//! Applying the adjoint keeps the largest tensor train at roughly
//! `probe_rank × operator_bond`, so the probe never forms `A x`, whose bond
//! dimension would be `solution_bond × operator_bond`.

use std::collections::{HashMap, HashSet};
use std::fmt::Debug;
use std::hash::Hash;

use anyhow::{Context, Result};
use num_complex::Complex64;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use tensor4all_core::{AnyScalar, IdxTensor, IndexLike, TensorLike, TensorVectorSpace};
use tensor4all_tensorbackend::explicit::Session;

use crate::linsolve::common::{GlobalProjectedOps, SessionProjectedOps};
use crate::operator::LinearOperator;
use crate::operator::{apply_linear_operator, apply_linear_operator_on_session, ApplyOptions};
use crate::treetn::contraction::{DenseValues, GlobalLeaves, LeafOps, SessionViewLeaves};
use crate::treetn::TreeTN;

/// One random probe sample.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ProbeSample {
    /// Estimated relative residual of this sample.
    pub(crate) value: f64,
    /// Largest bond dimension of `A† z`.
    ///
    /// This is at most `rank × operator_bond` and independent of the solution
    /// bond dimension. For a network without bonds (a single node) it is `1`,
    /// because such a network has no bond dimension at all.
    pub(crate) peak_bond: usize,
}

/// Parameters of a [`ResidualCheck::RandomProbe`](crate::ResidualCheck::RandomProbe).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ProbeSpec {
    pub(crate) rank: usize,
    pub(crate) samples: usize,
    pub(crate) seed: u64,
}

/// Backend used for the tensor work of a probe.
///
/// The same executor builds the probe state, applies the adjoint and contracts
/// the inner products, so a session-backed probe never enters the
/// process-global backend.
trait ProbeBackend<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    /// Draw a probe state for `solution` (see [`random_probe_state`]).
    fn draw(
        &mut self,
        solution: &TreeTN<T, V>,
        rank: usize,
        rng: &mut ChaCha8Rng,
    ) -> Result<TreeTN<T, V>>;

    fn apply(
        &mut self,
        operator: &LinearOperator<T, V>,
        state: &TreeTN<T, V>,
    ) -> Result<TreeTN<T, V>>;

    fn inner(&mut self, lhs: &TreeTN<T, V>, rhs: &TreeTN<T, V>) -> Result<AnyScalar>;
}

struct GlobalProbe;

impl<T, V> ProbeBackend<T, V> for GlobalProbe
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    fn draw(
        &mut self,
        solution: &TreeTN<T, V>,
        rank: usize,
        rng: &mut ChaCha8Rng,
    ) -> Result<TreeTN<T, V>> {
        random_probe_state(solution, rank, rng, &GlobalLeaves)
    }

    fn apply(
        &mut self,
        operator: &LinearOperator<T, V>,
        state: &TreeTN<T, V>,
    ) -> Result<TreeTN<T, V>> {
        apply_linear_operator(operator, state, ApplyOptions::naive()).map_err(anyhow::Error::from)
    }

    fn inner(&mut self, lhs: &TreeTN<T, V>, rhs: &TreeTN<T, V>) -> Result<AnyScalar> {
        inner_with_ops(lhs, rhs, &mut GlobalProjectedOps)
    }
}

struct SessionProbe<'a, 'session> {
    session: &'a mut Session<'session>,
}

impl<V> ProbeBackend<IdxTensor, V> for SessionProbe<'_, '_>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    fn draw(
        &mut self,
        solution: &TreeTN<IdxTensor, V>,
        rank: usize,
        rng: &mut ChaCha8Rng,
    ) -> Result<TreeTN<IdxTensor, V>> {
        random_probe_state(solution, rank, rng, &SessionViewLeaves::new(self.session))
    }

    fn apply(
        &mut self,
        operator: &LinearOperator<IdxTensor, V>,
        state: &TreeTN<IdxTensor, V>,
    ) -> Result<TreeTN<IdxTensor, V>> {
        apply_linear_operator_on_session(operator, state, ApplyOptions::naive(), self.session)
            .map_err(anyhow::Error::from)
    }

    fn inner(
        &mut self,
        lhs: &TreeTN<IdxTensor, V>,
        rhs: &TreeTN<IdxTensor, V>,
    ) -> Result<AnyScalar> {
        let mut ops = SessionProjectedOps::new(self.session);
        inner_with_ops(lhs, rhs, &mut ops)
    }
}

/// Return the Hermitian adjoint `A†` of a linear operator.
///
/// The internal MPO tensors are conjugated and the input/output index mappings
/// are swapped. The caller must pass a state whose site indices are the
/// operator's true *output* indices; the result then has the true input
/// indices as its output.
pub(crate) fn adjoint_operator<T, V>(
    operator: &LinearOperator<T, V>,
) -> Result<LinearOperator<T, V>>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let adjoint = operator.clone().transpose().map_mpo(|mut mpo| {
        for node in mpo.node_indices() {
            let conjugated = mpo
                .tensor(node)
                .context("random probe: adjoint operator node has no tensor")?
                .conj();
            // Conjugation keeps an isometry one.
            mpo.replace_tensor_preserving_gauge(node, conjugated)?;
        }
        Ok::<_, anyhow::Error>(mpo)
    })?;
    Ok(adjoint)
}

pub(crate) fn adjoint_operator_on_session<V>(
    operator: &LinearOperator<IdxTensor, V>,
    session: &mut Session<'_>,
) -> Result<LinearOperator<IdxTensor, V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let adjoint = operator.clone().transpose().map_mpo(|mut mpo| {
        for node in mpo.node_indices() {
            let tensor = mpo
                .tensor(node)
                .context("random probe: adjoint operator node has no tensor")?;
            let conjugated = tensor4all_core::conj_on_session(session, tensor)?;
            // Conjugation keeps an isometry one.
            mpo.replace_tensor_preserving_gauge(node, conjugated)?;
        }
        Ok::<_, anyhow::Error>(mpo)
    })?;
    Ok(adjoint)
}

/// Draw one random probe state `z` with bond dimension `rank`.
///
/// The state uses the exact site indices of `solution`, so it can be
/// contracted with the solution. Bond indices are fresh. Nodes and edges are
/// ordered by the `Debug` text of their node names, and each node's site
/// indices by their position in the solution's node tensor, so equal seeds
/// reproduce the same state for the same network, whatever its index ids.
/// `leaves` builds the tensors, on the route that contracts the state later.
pub(crate) fn random_probe_state<T, V>(
    solution: &TreeTN<T, V>,
    rank: usize,
    rng: &mut impl Rng,
    leaves: &dyn LeafOps<T>,
) -> Result<TreeTN<T, V>>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    anyhow::ensure!(
        solution.node_count() > 0,
        "random probe: the solution network is empty"
    );

    let complex = solution
        .node_indices()
        .into_iter()
        .filter_map(|node| solution.tensor(node))
        .any(TensorVectorSpace::is_complex);

    let mut node_names = solution.node_names();
    node_names.sort_by_key(|name| format!("{name:?}"));

    let mut edges: Vec<(V, V)> = solution.site_index_network().edges().collect();
    edges.sort_by_key(|(left, right)| {
        let left = format!("{left:?}");
        let right = format!("{right:?}");
        if left <= right {
            (left, right)
        } else {
            (right, left)
        }
    });

    // One fresh bond index per edge; every edge index occurs on exactly the two
    // endpoint tensors, which is what `from_tensors` uses to connect them.
    let mut edge_indices = HashMap::with_capacity(edges.len());
    for (left, right) in edges {
        let key = if format!("{left:?}") <= format!("{right:?}") {
            (left, right)
        } else {
            (right, left)
        };
        edge_indices.insert(key, T::Index::new_link(rank)?);
    }

    let mut tensors = Vec::with_capacity(node_names.len());
    for node in &node_names {
        // Site legs in the order the solution's node tensor holds them. An
        // index's `Debug` text has its random id as first field, so ordering
        // by that text would draw another state for the same seed.
        let mut indices: Vec<T::Index> = solution
            .node_site_indices(node)
            .with_context(|| format!("random probe: node {node:?} has no tensor"))?;

        let mut node_bonds: Vec<((V, V), T::Index)> = edge_indices
            .iter()
            .filter(|((left, right), _)| left == node || right == node)
            .map(|(key, bond)| (key.clone(), bond.clone()))
            .collect();
        node_bonds.sort_by_key(|((left, right), _)| (format!("{left:?}"), format!("{right:?}")));
        indices.extend(node_bonds.into_iter().map(|(_, bond)| bond));

        tensors.push(random_tensor(indices, complex, rng, leaves)?);
    }

    TreeTN::from_tensors(tensors, node_names).map_err(anyhow::Error::from)
}

fn random_tensor<T>(
    indices: Vec<T::Index>,
    complex: bool,
    rng: &mut impl Rng,
    leaves: &dyn LeafOps<T>,
) -> Result<T>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + Debug,
{
    let size = indices.iter().try_fold(1usize, |size, index| {
        size.checked_mul(index.dim())
            .context("random probe: dense probe tensor size overflows usize")
    })?;
    let mut draw = || rng.random_range(-1.0..1.0);
    let values = if complex {
        DenseValues::Complex((0..size).map(|_| Complex64::new(draw(), draw())).collect())
    } else {
        DenseValues::Real((0..size).map(|_| draw()).collect())
    };
    leaves.dense_from_values(indices, values)
}

/// Inner product `⟨lhs, rhs⟩` evaluated through projected tensor operations.
///
/// This mirrors [`TreeTN::inner`](crate::TreeTN::inner) but never touches the
/// process-global backend. `rhs` internal bonds are replaced by fresh ones so
/// the two networks can be contracted independently of their identities.
fn inner_with_ops<T, V, O>(lhs: &TreeTN<T, V>, rhs: &TreeTN<T, V>, ops: &mut O) -> Result<AnyScalar>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    O: crate::linsolve::common::ProjectedTensorOps<T>,
{
    if lhs.node_count() == 0 || rhs.node_count() == 0 {
        // Mirrors the empty-network convention of `TreeTN::inner`.
        return Ok(AnyScalar::new_real(1.0));
    }

    let rhs = rhs.sim_internal_inds();
    let mut nodes = lhs.node_names();
    nodes.sort_by_key(|name| format!("{name:?}"));
    let root = nodes
        .first()
        .context("random probe: inner product has no root node")?;
    let order = lhs
        .site_index_network()
        .post_order_dfs(root)
        .context("random probe: inner product node is not in the network")?;

    let mut environments: HashMap<V, T> = HashMap::with_capacity(order.len());
    for node in &order {
        let lhs_tensor = lhs
            .node_index(node)
            .and_then(|node| lhs.tensor(node))
            .with_context(|| format!("random probe: missing lhs tensor at {node:?}"))?;
        let mut environment = ops.conj(lhs_tensor)?;

        // In post-order every neighbour already present is a child of this
        // node; the parent has not been visited yet.
        for neighbor in lhs.site_index_network().neighbors(node) {
            if let Some(child_environment) = environments.remove(&neighbor) {
                environment = ops.contract_or_outer_product(&environment, &child_environment)?;
            }
        }

        let rhs_tensor = rhs
            .node_index(node)
            .and_then(|node| rhs.tensor(node))
            .with_context(|| format!("random probe: missing rhs tensor at {node:?}"))?;
        environment = ops.contract_or_outer_product(&environment, rhs_tensor)?;
        environments.insert(node.clone(), environment);
    }

    let scalar = environments
        .remove(root)
        .context("random probe: inner product root environment is missing")?;
    ops.read_scalar(&scalar)
}

fn probe_sample<T, V, B>(
    backend: &mut B,
    adjoint: &LinearOperator<T, V>,
    solution: &TreeTN<T, V>,
    rhs: &TreeTN<T, V>,
    a0: &AnyScalar,
    a1: &AnyScalar,
    z: &TreeTN<T, V>,
) -> Result<ProbeSample>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    B: ProbeBackend<T, V>,
{
    let adjoint_z = backend.apply(adjoint, z)?;

    // Plain complex numbers from here on: an `AnyScalar` result would be adopted
    // into the process-global runtime.
    let a0 = Complex64::from(a0.clone());
    let a1 = Complex64::from(a1.clone());
    let xz = Complex64::from(backend.inner(solution, z)?);
    let x_adjoint_z = Complex64::from(backend.inner(solution, &adjoint_z)?);
    // ⟨(a₀ + a₁ A)x, z⟩ = conj(a₀)⟨x, z⟩ + conj(a₁)⟨x, A† z⟩: the inner
    // product is conjugate-linear in its first argument.
    let p = a0.conj() * xz + a1.conj() * x_adjoint_z;
    let q = Complex64::from(backend.inner(rhs, z)?);
    let value = probe_ratio(p, q);

    let peak_bond = adjoint_z
        .site_index_network()
        .edges()
        .filter_map(|(left, right)| adjoint_z.edge_between(&left, &right))
        .filter_map(|edge| adjoint_z.bond_index(edge))
        .map(|index| index.dim())
        .max()
        .unwrap_or(1)
        .max(1);

    Ok(ProbeSample { value, peak_bond })
}

/// The relative probe residual `|p - q| / |q|` of one sample, where `p` is the
/// overlap of the probe with the computed network and `q` its overlap with the
/// target.
///
/// `q = 0` gives `0` when `p = q` and `+inf` otherwise. A non-finite overlap
/// (for example `inf / inf`) means the sample is not usable: it is reported as
/// `+inf` rather than `NaN`, so the value fails closed, [`max_probe_ratio`]
/// cannot drop it and `value < tol` is `false`.
pub(crate) fn probe_ratio(p: Complex64, q: Complex64) -> f64 {
    let q_abs = q.norm();
    let difference = (p - q).norm();
    let value = if q_abs == 0.0 {
        if difference == 0.0 {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        difference / q_abs
    };
    if value.is_nan() {
        f64::INFINITY
    } else {
        value
    }
}

fn probe_values<T, V, B>(
    backend: &mut B,
    adjoint: &LinearOperator<T, V>,
    solution: &TreeTN<T, V>,
    rhs: &TreeTN<T, V>,
    a0: &AnyScalar,
    a1: &AnyScalar,
    spec: ProbeSpec,
) -> Result<Vec<ProbeSample>>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    B: ProbeBackend<T, V>,
{
    // A single-node network has no bonds, so `peak_bond` is `1` regardless of
    // `spec.rank`; the bond invariant only applies to networks with an edge.
    let has_bond = solution.site_index_network().edges().next().is_some();
    let mut rng = ChaCha8Rng::seed_from_u64(spec.seed);
    let mut samples = Vec::with_capacity(spec.samples);
    for _ in 0..spec.samples {
        let z = backend.draw(solution, spec.rank, &mut rng)?;
        let sample = probe_sample(backend, adjoint, solution, rhs, a0, a1, &z)?;
        debug_assert!(
            !has_bond || sample.peak_bond >= spec.rank,
            "A†z peak bond {} is smaller than the probe rank {}",
            sample.peak_bond,
            spec.rank
        );
        samples.push(sample);
    }
    Ok(samples)
}

/// Run random probes on the process-global backend.
pub(crate) fn random_probe<T, V>(
    operator: &LinearOperator<T, V>,
    solution: &TreeTN<T, V>,
    rhs: &TreeTN<T, V>,
    a0: AnyScalar,
    a1: AnyScalar,
    spec: ProbeSpec,
) -> Result<Vec<ProbeSample>>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    probe_operator_matches_state(operator, solution)?;
    let adjoint = adjoint_operator(operator)?;
    let mut backend = GlobalProbe;
    probe_values(&mut backend, &adjoint, solution, rhs, &a0, &a1, spec)
}

/// Session counterpart of [`random_probe`].
pub(crate) fn random_probe_on_session<V>(
    operator: &LinearOperator<IdxTensor, V>,
    solution: &TreeTN<IdxTensor, V>,
    rhs: &TreeTN<IdxTensor, V>,
    a0: AnyScalar,
    a1: AnyScalar,
    spec: ProbeSpec,
    session: &mut Session<'_>,
) -> Result<Vec<ProbeSample>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    probe_operator_matches_state(operator, solution)?;
    let adjoint = adjoint_operator_on_session(operator, session)?;
    let mut backend = SessionProbe { session };
    probe_values(&mut backend, &adjoint, solution, rhs, &a0, &a1, spec)
}

/// Return the maximum probe ratio over all samples.
///
/// `f64::max` discards `NaN`, which would silently turn a broken probe into
/// `residual = 0.0` and `converged = true`. A `NaN` sample is therefore mapped
/// to `+inf`, which fails closed.
pub(crate) fn max_probe_ratio(samples: &[ProbeSample]) -> f64 {
    max_ratio(samples.iter().map(|sample| sample.value))
}

/// The maximum of probe ratios, with a `NaN` ratio counted as `+inf` as in
/// [`max_probe_ratio`]. An empty set gives `0`.
pub(crate) fn max_ratio(values: impl IntoIterator<Item = f64>) -> f64 {
    values
        .into_iter()
        .map(|value| if value.is_nan() { f64::INFINITY } else { value })
        .fold(0.0_f64, f64::max)
}

/// Check that every operator output site index is part of the solution's site
/// space, which the adjoint application requires.
pub(crate) fn probe_operator_matches_state<T, V>(
    operator: &LinearOperator<T, V>,
    state: &TreeTN<T, V>,
) -> Result<()>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + Debug,
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let state_sites: HashSet<_> = state
        .node_names()
        .into_iter()
        .filter_map(|node| state.site_space(&node))
        .flat_map(|indices| indices.iter().cloned())
        .collect();
    anyhow::ensure!(
        operator.output_site_indices().is_subset(&state_sites),
        "random probe: the operator output indices are not contained in the solution site space"
    );
    Ok(())
}

#[cfg(test)]
mod tests;

/// Extract the probe specification and tolerance from a residual-check setting.
pub(crate) fn probe_spec(check: &crate::ResidualCheck) -> Option<(ProbeSpec, f64)> {
    match check {
        crate::ResidualCheck::RandomProbe {
            rank,
            samples,
            seed,
            tol,
        } => Some((
            ProbeSpec {
                rank: *rank,
                samples: *samples,
                seed: *seed,
            },
            *tol,
        )),
        _ => None,
    }
}
