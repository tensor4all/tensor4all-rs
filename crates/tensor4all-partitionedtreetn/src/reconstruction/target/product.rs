//! Multi-factor product preparation (certified or isometric passes) and
//! operator spectral bounds.

use std::{collections::HashMap, fmt::Debug, hash::Hash, num::NonZeroUsize};

use hataori_tenferro::TenferroLanes;

use num_complex::Complex64;
use tensor4all_core::{AnyScalar, DynIndex, IdxTensor, IndexLike, TensorIndex};
use tensor4all_tensorbackend::explicit::Session;
use tensor4all_treetn::{
    apply_linear_operator_certified_to_indices_on_session, bind_linear_operator_indices,
    contraction::{contract_local_exact_on_session, ContractionTopology},
    ApplyOptions, CertifiedApplyOptions, LinearOperator, TreeTN, TreeTNOperationError,
};

use super::super::application::{
    certified_failure, remaining_budget, scale_down_budget, scaled_product_upper, LeafApplication,
    PreparedLeafApplication,
};
use super::super::engine::MergeExecution;
use super::super::lanes::{run_bounded_jobs_on_lanes, run_on_one_lane};
use super::super::{absolute_allowance, finite, invalid, IsometricNorm, SubsetOperatorOptions};
use super::{merging, spectator_projector, PreparedImage, PreparedImages, ReconstructionTarget};
use crate::{PartitionedTreeTNError, Result, SubDomainTreeTN};

/// Default memory budget for forming `A^H A - alpha I` when tightening a
/// factor's spectral-norm upper bound beyond its Frobenius norm.
const DEFAULT_DEFECT_MEMORY_LIMIT: usize = 512 << 20;

/// Conservative relative/scale margin covering IEEE `f64` contraction and
/// canonicalization roundoff when turning computed norms into upper bounds.
const NORM_ROUNDOFF_MARGIN: f64 = 1e-11;

fn identity_site_tensor(
    s_row: DynIndex,
    s_col: DynIndex,
    bonds: Vec<DynIndex>,
    complex: bool,
) -> Result<IdxTensor> {
    let dim = s_row.dim();
    let mut indices = Vec::with_capacity(2 + bonds.len());
    indices.push(s_row);
    indices.push(s_col);
    indices.extend(bonds);
    let len = dim
        .checked_mul(dim)
        .ok_or_else(|| invalid("operator site identity dimension overflows usize"))?;
    let tensor = if complex {
        let mut data = vec![Complex64::new(0.0, 0.0); len];
        for i in 0..dim {
            data[i * (dim + 1)] = Complex64::new(1.0, 0.0);
        }
        IdxTensor::from_dense(indices, data)
    } else {
        let mut data = vec![0.0_f64; len];
        for i in 0..dim {
            data[i * (dim + 1)] = 1.0;
        }
        IdxTensor::from_dense(indices, data)
    };
    tensor.map_err(|error| PartitionedTreeTNError::tree(error.to_string()))
}

fn estimate_defect_bytes<OperatorV>(
    mpo: &TreeTN<IdxTensor, OperatorV>,
    site_dims: &HashMap<OperatorV, usize>,
) -> usize
where
    OperatorV: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let complex = mpo
        .node_indices()
        .into_iter()
        .filter_map(|node| mpo.tensor(node))
        .any(IdxTensor::is_complex);
    let elem_bytes: u128 = if complex { 16 } else { 8 };
    let mut total: u128 = 0;
    let mut max_diff: u128 = 0;
    for node_name in mpo.node_names() {
        let d = site_dims.get(&node_name).copied().unwrap_or(1) as u128;
        let d2 = d.saturating_mul(d);
        let mut gram_bond: u128 = 1;
        let mut diff_bond: u128 = 1;
        for neighbor in mpo.site_index_network().neighbors(&node_name) {
            let b = mpo
                .edge_between(&node_name, &neighbor)
                .and_then(|edge| mpo.bond_index(edge))
                .map_or(1, IndexLike::dim) as u128;
            let b2 = b.saturating_mul(b);
            gram_bond = gram_bond.saturating_mul(b2);
            diff_bond = diff_bond.saturating_mul(b2.saturating_add(1));
        }
        let gram_bytes = d2.saturating_mul(gram_bond).saturating_mul(elem_bytes);
        let diff_bytes = d2.saturating_mul(diff_bond).saturating_mul(elem_bytes);
        total = total.saturating_add(gram_bytes).saturating_add(diff_bytes);
        max_diff = max_diff.max(diff_bytes);
    }
    let peak = total.saturating_add(max_diff.saturating_mul(4));
    usize::try_from(peak).unwrap_or(usize::MAX)
}

/// Compute a certified upper bound `M >= ||A||_2` on the spectral norm of `operator`.
///
/// Always verifies `||A||_F` first. When `||A||_F > 1` and exact evaluation of
/// `A^H A - alpha I` fits within `memory_limit.min(DEFAULT_DEFECT_MEMORY_LIMIT)`,
/// computes `min(||A||_F, sqrt(alpha + ||A^H A - alpha I||_F))` with
/// `alpha = ||A||_F^2 / N` plus a conservative floating-point roundoff margin.
/// Falls back to `||A||_F` if the exact defect contraction exceeds the cap.
pub(super) fn operator_spectral_norm_bound_on_session<OperatorV>(
    operator: &LinearOperator<IdxTensor, OperatorV>,
    memory_limit: usize,
    session: &mut Session<'_>,
) -> Result<f64>
where
    OperatorV: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mpo = operator.mpo();
    let mut nodes = mpo.node_names();
    nodes.sort();
    let Some(center) = nodes.first().cloned() else {
        return Err(invalid("operator must contain at least one node"));
    };

    let mut site_dims = HashMap::with_capacity(nodes.len());
    let mut dim_prod = 1.0_f64;
    let mut node_sites = Vec::with_capacity(nodes.len());
    for node in &nodes {
        let inputs = operator
            .get_input_mappings(node)
            .ok_or_else(|| invalid("every operator node needs exactly one input mapping"))?;
        let outputs = operator
            .get_output_mappings(node)
            .ok_or_else(|| invalid("every operator node needs exactly one output mapping"))?;
        let ([input], [output]) = (inputs, outputs) else {
            return Err(invalid(
                "subset operators must carry one input and one output mapping per node",
            ));
        };
        let d_in = input.internal_index.dim();
        let d_out = output.internal_index.dim();
        if d_in != d_out {
            return Err(invalid(
                "sequential product factors must have matching internal input and output dimensions at every node",
            ));
        }
        site_dims.insert(node.clone(), d_in);
        dim_prod *= d_in as f64;
        node_sites.push((node.clone(), input.internal_index.clone(), d_in));
    }

    let frob = finite(mpo.clone().norm_on_session(session).map_err(merging)?)?;
    if frob == 0.0 {
        return Ok(0.0);
    }
    let frob_upper = finite(frob * (1.0 + NORM_ROUNDOFF_MARGIN))?;
    if frob_upper <= 1.0 {
        return Ok(frob_upper);
    }

    let defect_limit = memory_limit.min(DEFAULT_DEFECT_MEMORY_LIMIT);
    let est_bytes = estimate_defect_bytes(mpo, &site_dims);
    if est_bytes > defect_limit || !dim_prod.is_finite() || dim_prod <= 0.0 {
        return Ok(frob_upper);
    }

    let alpha = finite((frob * frob) / dim_prod)?;
    let mut a_rhs = mpo.sim_link_indices().map_err(merging)?;
    let mut a_lhs = mpo.sim_link_indices().map_err(merging)?;
    let mut row_col_sites: HashMap<OperatorV, (DynIndex, DynIndex, bool)> =
        HashMap::with_capacity(nodes.len());

    for (node, s_in, _) in node_sites {
        let s_col = s_in.sim();
        let s_row = s_in.sim();
        a_rhs = a_rhs.replaceind(&s_in, &s_col).map_err(merging)?;
        let node_idx = a_lhs
            .node_index(&node)
            .ok_or_else(|| invalid("operator node missing from conjugate copy"))?;
        let tensor = a_lhs
            .tensor(node_idx)
            .ok_or_else(|| invalid("operator tensor missing from conjugate copy"))?
            .clone();
        let complex = tensor.is_complex();
        let conj_tensor = tensor4all_core::conj_on_session(session, &tensor)
            .map_err(TreeTNOperationError::from)
            .map_err(merging)?;
        let replaced = conj_tensor
            .replaceind(&s_in, &s_row)
            .map_err(TreeTNOperationError::from)
            .map_err(merging)?;
        a_lhs.replace_tensor(node_idx, replaced).map_err(merging)?;
        row_col_sites.insert(node, (s_row, s_col, complex));
    }

    let gram = contract_local_exact_on_session(
        &a_lhs,
        &a_rhs,
        &center,
        ContractionTopology::PreserveInputTopology,
        session,
    )
    .map_err(merging)?;

    let edges: Vec<(OperatorV, OperatorV, DynIndex)> = mpo
        .site_index_network()
        .edges()
        .map(|(u, v)| (u, v, DynIndex::new_dyn(1)))
        .collect();
    let mut node_bonds: HashMap<OperatorV, Vec<DynIndex>> = HashMap::with_capacity(nodes.len());
    for (u, v, bond) in &edges {
        node_bonds.entry(u.clone()).or_default().push(bond.clone());
        node_bonds.entry(v.clone()).or_default().push(bond.clone());
    }

    let mut id = TreeTN::<IdxTensor, OperatorV>::new();
    for node in &nodes {
        let (s_row, s_col, complex) = row_col_sites
            .get(node)
            .ok_or_else(|| invalid("missing row/column indices for identity operator"))?
            .clone();
        let bonds = node_bonds.remove(node).unwrap_or_default();
        let tensor = identity_site_tensor(s_row, s_col, bonds, complex)?;
        id.add_tensor(node.clone(), tensor).map_err(merging)?;
    }
    for (u, v, bond) in edges {
        let u_idx = id
            .node_index(&u)
            .ok_or_else(|| invalid("missing left node in identity operator"))?;
        let v_idx = id
            .node_index(&v)
            .ok_or_else(|| invalid("missing right node in identity operator"))?;
        id.connect(u_idx, &bond, v_idx, &bond).map_err(merging)?;
    }
    let scaled_id = id
        .scale_on_session(AnyScalar::new_real(alpha), session)
        .map_err(merging)?;

    let defect = MergeExecution::Session(session).difference_norm(&gram, &scaled_id)?;
    let defect_upper = finite(
        defect * (1.0 + NORM_ROUNDOFF_MARGIN)
            + NORM_ROUNDOFF_MARGIN * (frob * frob + alpha * dim_prod.sqrt()),
    )?;
    let defect_bound = finite((alpha + defect_upper).sqrt())?;
    Ok(frob_upper.min(defect_bound))
}

impl<V: Clone + Hash + Eq + Ord + Send + Sync + Debug> ReconstructionTarget<V> {
    /// Plan a sequence of square subset operators applied pass by pass without
    /// forming their product MPO.
    ///
    /// A certified product bounds each factor's amplification and propagates
    /// earlier pass errors through the later factors. An isometric product
    /// relies on the caller's bound `defect >= ||A^H A - I||_2` for every
    /// factor, so each later factor amplifies an earlier pass error by at
    /// most `sqrt(1 + defect)`, which is exactly one when `defect = 0`.
    fn prepare_product_on_session<OperatorV>(
        &self,
        center: &V,
        factors: &[(&LinearOperator<IdxTensor, OperatorV>, &[DynIndex])],
        subset: &SubsetOperatorOptions,
        application: LeafApplication<'_, V>,
        session: &mut Session<'_>,
    ) -> Result<PreparedProduct<V>>
    where
        OperatorV: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    {
        let (share, tolerance, spectral_bounds) = match application {
            LeafApplication::Certified {
                share,
                memory_limit,
                tolerance,
            } => {
                let mut spectral_bounds = Vec::with_capacity(factors.len());
                for (position, (operator, _)) in factors.iter().enumerate() {
                    if position == 0 && subset.unitary {
                        // Factor 0's norm does not amplify any earlier pass
                        // error, and `subset.unitary` preserves `self.scale`.
                        spectral_bounds.push(1.0);
                    } else {
                        spectral_bounds.push(operator_spectral_norm_bound_on_session(
                            operator,
                            memory_limit,
                            session,
                        )?);
                    }
                }
                (share, tolerance, spectral_bounds)
            }
            LeafApplication::Isometric {
                share,
                defect,
                tolerance,
                ..
            } => {
                if !subset.unitary {
                    return Err(invalid(
                        "an isometric operator product requires SubsetOperatorOptions::unitary = true",
                    ));
                }
                (
                    share,
                    tolerance,
                    vec![isometric_amplification(defect)?; factors.len()],
                )
            }
            LeafApplication::Exact | LeafApplication::Measured(_) => {
                return Err(invalid(
                    "an operator product requires certified or isometric application",
                ));
            }
        };

        let mut weights = vec![1.0_f64; factors.len()];
        for position in (0..factors.len().saturating_sub(1)).rev() {
            weights[position] = finite(scaled_product_upper(
                weights[position + 1],
                spectral_bounds[position + 1],
            ))?;
        }

        let scale = if subset.unitary {
            self.scale
        } else {
            let mut total_amp = 1.0_f64;
            for &bound in &spectral_bounds {
                total_amp = finite(scaled_product_upper(total_amp, bound))?;
            }
            finite(total_amp * self.scale)?
        };

        let terms = self.materialize_terms_on_session(center, session)?;
        let mut prepared_factors = Vec::with_capacity(factors.len());
        for (operator, indices) in factors {
            let plan = Self::plan_subset_operator(self, operator, indices)?;
            let fused = operator
                .fuse_to_on_session(&plan.target, session)
                .map_err(merging)?;
            let bound = bind_linear_operator_indices(&fused, &plan.input_pairs, &plan.output_pairs)
                .map_err(|error| PartitionedTreeTNError::tree(error.to_string()))?;
            prepared_factors.push(bound);
        }

        let application_budget = finite(share * absolute_allowance(tolerance, scale)?)?;
        let (passes, leaf_budget) = match application.prepare(scale, terms.len())? {
            PreparedLeafApplication::Certified(options) => (
                ProductPasses::Certified {
                    memory_limit: options.memory_limit,
                },
                options.budget,
            ),
            PreparedLeafApplication::Isometric {
                options,
                budget,
                defect,
                norm,
            } => (
                ProductPasses::Isometric {
                    options: Box::new(options.clone()),
                    defect,
                    norm,
                },
                budget,
            ),
            PreparedLeafApplication::Exact | PreparedLeafApplication::Measured(_) => {
                return Err(invalid(
                    "an operator product requires certified or isometric application",
                ));
            }
        };

        Ok(PreparedProduct {
            terms,
            prepared_factors,
            weights,
            scale,
            application_budget,
            leaf_budget,
            passes,
        })
    }

    pub(in super::super) fn prepare_product_images_on_session<OperatorV>(
        &self,
        center: &V,
        factors: &[(&LinearOperator<IdxTensor, OperatorV>, &[DynIndex])],
        selection: &[DynIndex],
        subset: &SubsetOperatorOptions,
        application: LeafApplication<'_, V>,
        session: &mut Session<'_>,
    ) -> Result<PreparedImages<V>>
    where
        OperatorV: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    {
        let mut plan =
            self.prepare_product_on_session(center, factors, subset, application, session)?;
        let mut images = Vec::with_capacity(plan.terms.len());
        let mut total_error = 0.0;
        for term in std::mem::take(&mut plan.terms) {
            let leaf_budget = plan
                .leaf_budget
                .min(remaining_budget(plan.application_budget, total_error));
            let image = apply_product_leaf(term, selection, &plan, leaf_budget, session)?;
            total_error = checked_product_error(
                total_error,
                image.error,
                leaf_budget,
                plan.application_budget,
            )?;
            images.push(image);
        }
        Ok(PreparedImages {
            images,
            scale: plan.scale,
        })
    }

    // INVARIANT: the lane route mirrors serial product preparation and adds
    // only the caller's concurrency cap and executor.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn prepare_product_images_on_lanes<OperatorV>(
        &self,
        center: &V,
        factors: &[(&LinearOperator<IdxTensor, OperatorV>, &[DynIndex])],
        selection: &[DynIndex],
        subset: &SubsetOperatorOptions,
        application: LeafApplication<'_, V>,
        limit: Option<NonZeroUsize>,
        lanes: &mut TenferroLanes,
    ) -> Result<PreparedImages<V>>
    where
        OperatorV: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    {
        let plan = run_on_one_lane(lanes, |session| {
            self.prepare_product_on_session(center, factors, subset, application, session)
        })?;
        // A final rounded remainder can be smaller than the nominal leaf budget.
        // Keep each candidate's source and defer its error until canonical replay.
        // INVARIANT: each job owns its input, while the retained source permits
        // replay if canonical accounting narrows that leaf's allowance.
        let candidates = run_bounded_jobs_on_lanes(
            lanes,
            (0..plan.terms.len()).collect(),
            limit,
            |index, session| {
                Ok(apply_product_leaf(
                    plan.terms[index].clone(),
                    selection,
                    &plan,
                    plan.leaf_budget,
                    session,
                ))
            },
        )?;
        let images = assemble_product_candidates(
            candidates,
            plan.leaf_budget,
            plan.application_budget,
            |index, leaf_budget| {
                run_on_one_lane(lanes, |session| {
                    apply_product_leaf(
                        plan.terms[index].clone(),
                        selection,
                        &plan,
                        leaf_budget,
                        session,
                    )
                })
            },
        )?;
        Ok(PreparedImages {
            images,
            scale: plan.scale,
        })
    }
}

fn assemble_product_candidates<V>(
    candidates: Vec<Result<PreparedImage<V>>>,
    nominal_budget: f64,
    application_budget: f64,
    mut replay: impl FnMut(usize, f64) -> Result<PreparedImage<V>>,
) -> Result<Vec<PreparedImage<V>>>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    let mut images = Vec::with_capacity(candidates.len());
    let mut total_error = 0.0;
    for (index, candidate) in candidates.into_iter().enumerate() {
        let leaf_budget = nominal_budget.min(remaining_budget(application_budget, total_error));
        let image = if leaf_budget < nominal_budget {
            replay(index, leaf_budget)?
        } else {
            candidate?
        };
        total_error =
            checked_product_error(total_error, image.error, leaf_budget, application_budget)?;
        images.push(image);
    }
    Ok(images)
}

struct PreparedProduct<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    terms: Vec<SubDomainTreeTN<V>>,
    prepared_factors: Vec<LinearOperator<IdxTensor, V>>,
    /// Amplification of each pass's error by the later factors.
    weights: Vec<f64>,
    scale: f64,
    application_budget: f64,
    /// Nominal per-leaf budget, before the canonical-order remainder.
    leaf_budget: f64,
    passes: ProductPasses<V>,
}

/// How each pass of a product applies its factor.
enum ProductPasses<V> {
    /// Certified truncation with a proved bound per pass.
    Certified { memory_limit: usize },
    /// Fit with an overlap-measured error plus, unless `||A x||^2` is
    /// measured, the defect term per pass.
    Isometric {
        options: Box<ApplyOptions<V>>,
        defect: f64,
        norm: IsometricNorm,
    },
}

fn apply_product_leaf<V>(
    term: SubDomainTreeTN<V>,
    selection: &[DynIndex],
    plan: &PreparedProduct<V>,
    leaf_budget: f64,
    session: &mut Session<'_>,
) -> Result<PreparedImage<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let source = term.projector().clone();
    let mut data = term.into_data();
    let mut error = 0.0;
    for (position, operator) in plan.prepared_factors.iter().enumerate() {
        let remaining = remaining_budget(leaf_budget, error);
        let rem_passes = (plan.prepared_factors.len() - position) as f64;
        let weight = plan.weights[position];
        let budget = scale_down_budget(remaining / rem_passes, weight);
        let (network, pass_error) = match &plan.passes {
            ProductPasses::Certified { memory_limit } => {
                let certified = apply_linear_operator_certified_to_indices_on_session(
                    operator,
                    &data,
                    &[],
                    &[],
                    CertifiedApplyOptions::new(budget).with_memory_limit(*memory_limit),
                    session,
                )
                .map_err(certified_failure)?;
                let bound = certified.bound();
                (certified.into_network(), bound)
            }
            ProductPasses::Isometric {
                options,
                defect,
                norm,
            } => super::apply_isometric_fit_on_session(
                operator,
                &data,
                &[],
                &[],
                options,
                super::IsometricCharge {
                    budget,
                    defect: *defect,
                    norm: *norm,
                },
                session,
            )?,
        };
        let propagated = finite(scaled_product_upper(weight, pass_error))?;
        error = finite(error + propagated)?;
        data = network;
    }
    Ok(PreparedImage {
        image: SubDomainTreeTN::new_on_session(
            data,
            spectator_projector(&source, selection),
            session,
        )?,
        source,
        error,
    })
}

/// Upper bound `sqrt(1 + defect)` on `||A||_2` for an operator with
/// `||A^H A - I||_2 <= defect`, rounded up by one ULP unless it is exactly 1.
fn isometric_amplification(defect: f64) -> Result<f64> {
    if defect == 0.0 {
        return Ok(1.0);
    }
    let bound = finite((1.0 + defect).sqrt())?;
    Ok(f64::from_bits(bound.to_bits() + 1))
}

fn checked_product_error(total: f64, error: f64, leaf_budget: f64, budget: f64) -> Result<f64> {
    let total = finite(total + error)?;
    if error > leaf_budget || total > budget {
        return Err(invalid(
            "the propagated sum of factor errors exceeds the leaf budget",
        ));
    }
    Ok(total)
}

#[cfg(test)]
mod tests;
