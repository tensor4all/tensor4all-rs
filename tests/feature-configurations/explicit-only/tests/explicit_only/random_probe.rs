//! The random-probe residual check of a Fit, of a sum fit and of the linear
//! solver runs on the caller's session or context: it draws its probes and reads
//! its overlaps without the process-global route, which refuses in this build.

use std::collections::HashMap;
use std::f64::consts::FRAC_1_SQRT_2;

use num_complex::Complex64;
use tensor4all_core::{DynIndex, ExecutionContext, IdxTensor, SvdTruncationPolicy};
use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
use tensor4all_treetn::contraction::{contract_in, contract_on_session, ContractionOptions};
use tensor4all_treetn::{
    fit_sum_with_report_on_session, square_linsolve_on_session, FitOptions, IndexMapping,
    LinsolveOptions, ResidualCheck, TreeTN, TreeTNOperationError,
};

use super::cpu_context;

type Network = TreeTN<IdxTensor, usize>;

const CENTER: usize = 1;

/// A host-only tensor whose entries are `phase` times real numbers; `phase = 1`
/// gives a real tensor.
fn host(indices: Vec<DynIndex>, values: Vec<f64>, phase: Complex64) -> IdxTensor {
    if phase == Complex64::new(1.0, 0.0) {
        IdxTensor::from_dense_compact(indices, values).unwrap()
    } else {
        let values: Vec<Complex64> = values.into_iter().map(|value| phase * value).collect();
        IdxTensor::from_dense_compact(indices, values).unwrap()
    }
}

/// A chain of host-only tensors. Node `k` carries `sites[k]`, the bonds are
/// `bonds`, and node 0 is multiplied by `factor`.
fn chain(sites: &[Vec<DynIndex>], bonds: &[DynIndex], factor: f64, phase: Complex64) -> Network {
    let tensors = (0..sites.len())
        .map(|k| {
            let left = k.checked_sub(1).map(|bond| bonds[bond].clone());
            let indices: Vec<DynIndex> = left
                .into_iter()
                .chain(sites[k].iter().cloned())
                .chain(bonds.get(k).cloned())
                .collect();
            let len: usize = indices.iter().map(DynIndex::size).product();
            let scale = if k == 0 { factor } else { 1.0 };
            let values = (0..len)
                .map(|i| scale * ((i + 3 * k) as f64 * 0.37 + 0.2).sin())
                .collect();
            host(indices, values, phase)
        })
        .collect();
    TreeTN::from_tensors(tensors, (0..sites.len()).collect()).unwrap()
}

fn indices(count: usize) -> Vec<DynIndex> {
    (0..count).map(|_| DynIndex::new_dyn(2)).collect()
}

/// `A` and `B` on three nodes, sharing one contracted index per node.
fn product_pair(phase: Complex64) -> (Network, Network) {
    let (out_a, contracted, out_b) = (indices(3), indices(3), indices(3));
    let sites = |left: &[DynIndex], right: &[DynIndex]| -> Vec<Vec<DynIndex>> {
        left.iter()
            .zip(right)
            .map(|(l, r)| vec![l.clone(), r.clone()])
            .collect()
    };
    (
        chain(&sites(&out_a, &contracted), &indices(2), 1.0, phase),
        chain(&sites(&contracted, &out_b), &indices(2), 1.0, phase),
    )
}

/// `network` with every tensor owned by `context`. The context route brings its
/// operands into QR form on the context that owns them, so it needs one here.
fn owned_by(network: &Network, context: &ExecutionContext) -> Network {
    let names = network.node_names();
    let tensors = names
        .iter()
        .map(|name| {
            let node = network.node_index(name).unwrap();
            let tensor = network.tensor(node).unwrap();
            tensor.adopt_into(context).unwrap()
        })
        .collect();
    TreeTN::from_tensors(tensors, names).unwrap()
}

fn phases() -> [Complex64; 2] {
    [
        Complex64::new(1.0, 0.0),
        Complex64::new(FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
    ]
}

fn on_session<R>(run: impl FnOnce(&mut Session<'_>) -> R) -> R {
    let mut backend = CpuBackend::with_threads(1).unwrap();
    let mut session = Session::new(backend.engine_mut());
    run(&mut session)
}

fn probe(tol: f64) -> ResidualCheck {
    ResidualCheck::random_probe(2, 4, 17, tol)
}

#[test]
fn a_sum_fit_on_a_session_estimates_its_residual_without_the_global_route() {
    let sites: Vec<Vec<DynIndex>> = indices(3).into_iter().map(|site| vec![site]).collect();
    let bonds = indices(2);
    for phase in phases() {
        let term = chain(&sites, &bonds, 1.0, phase);
        let start = chain(&sites, &bonds, 1.25, phase);
        // Zero sweeps return the start, 1.25 times the term: every probe sees 0.25.
        let options = FitOptions::new(0).with_residual_check(probe(1.0e-8));
        let result = on_session(|session| {
            fit_sum_with_report_on_session(&[term], &start, &CENTER, options, session)
        })
        .unwrap();
        let report = result.residual_check.expect("the check ran");
        assert!((report.estimate - 0.25).abs() < 1.0e-12, "{report:?}");
        assert!(!report.passed);
    }
}

/// An exact Fit passes the check, and a Fit cut to bond dimension 1 fails it.
fn assert_fit_is_checked(
    contract: impl Fn(&Network, &Network, ContractionOptions) -> Result<Network, TreeTNOperationError>,
) {
    for phase in phases() {
        let (a, b) = product_pair(phase);
        let options = ContractionOptions::fit()
            .with_nfullsweeps(2)
            .with_svd_policy(SvdTruncationPolicy::new(1.0e-30))
            .with_residual_check(probe(1.0e-8));
        contract(&a, &b, options.clone()).unwrap();
        match contract(&a, &b, options.with_max_bond_dim(1)) {
            Err(TreeTNOperationError::FitResidualCheckFailed { report, .. }) => {
                assert!(report.estimate >= 1.0e-8, "{report:?}");
            }
            Err(error) => panic!("expected a failed residual check, got {error}"),
            Ok(_) => panic!("a Fit cut to bond dimension 1 passed the check"),
        }
    }
}

#[test]
fn a_fit_on_a_session_is_checked_without_the_global_route() {
    assert_fit_is_checked(|a, b, options| {
        on_session(|session| contract_on_session(a, b, &CENTER, options, session))
    });
}

#[test]
fn a_fit_in_a_context_is_checked_without_the_global_route() {
    let (_cpu, context) = cpu_context(1);
    assert_fit_is_checked(|a, b, options| {
        let (a, b) = (owned_by(a, &context), owned_by(b, &context));
        contract_in(&a, &b, &CENTER, options, &context)
    });
}

#[test]
fn the_linear_solver_on_a_session_probes_its_residual_without_the_global_route() {
    let sites = indices(2);
    let site_lists: Vec<Vec<DynIndex>> = sites.iter().map(|site| vec![site.clone()]).collect();
    let bonds = indices(1);
    let identity = |indices| host(indices, vec![1.0, 0.0, 0.0, 1.0], Complex64::new(1.0, 0.0));
    let (inputs, outputs) = (indices(2), indices(2));
    let bond = DynIndex::new_dyn(1);
    let operator = TreeTN::from_tensors(
        vec![
            identity(vec![outputs[0].clone(), inputs[0].clone(), bond.clone()]),
            identity(vec![bond, outputs[1].clone(), inputs[1].clone()]),
        ],
        vec![0usize, 1],
    )
    .unwrap();
    let mapping = |internal: &[DynIndex]| -> HashMap<usize, IndexMapping<DynIndex>> {
        sites
            .iter()
            .zip(internal)
            .enumerate()
            .map(|(node, (true_index, internal_index))| {
                let mapping = IndexMapping {
                    true_index: true_index.clone(),
                    internal_index: internal_index.clone(),
                };
                (node, mapping)
            })
            .collect()
    };
    for phase in phases() {
        // 2 x = b, solved in closed form; the probe still applies the operator.
        let rhs = chain(&site_lists, &bonds, 1.0, phase);
        let options = LinsolveOptions::default()
            .with_coefficients(2.0, 0.0)
            .with_residual_check(probe(1.0e-10));
        let result = on_session(|session| {
            square_linsolve_on_session(
                &operator,
                &rhs,
                rhs.clone(),
                &CENTER,
                options,
                Some(mapping(&inputs)),
                Some(mapping(&outputs)),
                session,
            )
        })
        .unwrap();
        assert!(result.converged, "residual {:?}", result.residual);
        assert!(result.residual.is_some_and(|residual| residual < 1.0e-12));
    }
}
