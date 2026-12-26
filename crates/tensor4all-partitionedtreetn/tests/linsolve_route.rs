//! Tests for `linsolve_route` (#1727): the route reported before a solve is the
//! route the solvers take, the query runs no tensor operation, and it refuses
//! the inputs the solvers refuse. `lanes_linsolve.rs` and `solver.rs` check the
//! same agreement on their two-site fixtures.

use std::collections::HashMap;
use std::sync::mpsc;
use std::time::Duration;

use hataori_tenferro::TenferroLanes;
use tenferro_cpu::CpuEngine;
use tensor4all_core::{AnyScalar, DynIndex, IdxTensor};
use tensor4all_partitionedtreetn::{
    linsolve_route, partitioned_linsolve, partitioned_linsolve_on_lanes, LinsolveRoute,
    PartitionedTreeTN, PartitionedTreeTNError, Projector, SubDomainTreeTN,
};
use tensor4all_tensorbackend::with_default_backend;
use tensor4all_treetn::{IndexMapping, LinsolveOptions, TreeTN};

type Mapping = HashMap<usize, IndexMapping<DynIndex>>;

/// One tree node carrying one site of dimension 2: the state index `site`, and
/// the operator's `input` and `output` index mapped to it.
struct SingleSite {
    site: DynIndex,
    input: DynIndex,
    output: DynIndex,
}

impl SingleSite {
    fn new() -> Self {
        Self {
            site: DynIndex::new_dyn(2),
            input: DynIndex::new_dyn(2),
            output: DynIndex::new_dyn(2),
        }
    }

    /// The state with one patch per coordinate of `site`.
    fn state(&self, values: [f64; 2]) -> PartitionedTreeTN<usize> {
        let patches = (0..2)
            .map(|coord| {
                let mut dense = vec![0.0; 2];
                dense[coord] = values[coord];
                single_node_patch(vec![self.site.clone()], dense, &[(&self.site, coord)])
            })
            .collect();
        PartitionedTreeTN::from_subdomains(patches).unwrap()
    }

    /// The operator with one 1x1 block per `(output, input, value)`.
    fn operator(&self, blocks: &[(usize, usize, f64)]) -> PartitionedTreeTN<usize> {
        let patches = blocks
            .iter()
            .map(|&(row, column, value)| {
                let mut dense = vec![0.0; 4];
                dense[row + 2 * column] = value;
                single_node_patch(
                    vec![self.output.clone(), self.input.clone()],
                    dense,
                    &[(&self.output, row), (&self.input, column)],
                )
            })
            .collect();
        PartitionedTreeTN::from_subdomains(patches).unwrap()
    }

    fn mappings(&self) -> (Mapping, Mapping) {
        let to = |internal: &DynIndex| {
            HashMap::from([(
                0usize,
                IndexMapping {
                    true_index: self.site.clone(),
                    internal_index: internal.clone(),
                },
            )])
        };
        (to(&self.input), to(&self.output))
    }
}

fn single_node_patch(
    indices: Vec<DynIndex>,
    dense: Vec<f64>,
    fixed: &[(&DynIndex, usize)],
) -> SubDomainTreeTN<usize> {
    let tensor = IdxTensor::from_dense(indices, dense).unwrap();
    let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).unwrap();
    let projector =
        Projector::from_pairs(fixed.iter().map(|&(index, coord)| (index.clone(), coord))).unwrap();
    SubDomainTreeTN::new(tree, projector).unwrap()
}

/// Options for `(1 + A) x = b`; a one-node tree needs one-site sweeps.
fn options() -> LinsolveOptions {
    LinsolveOptions::default()
        .with_coefficients(AnyScalar::new_real(1.0), AnyScalar::new_real(1.0))
        .with_nsite(1)
        .with_nfullsweeps(3)
        .with_gmres_tol(1.0e-12)
        .with_convergence_tol(1.0e-10)
}

fn two_lanes() -> TenferroLanes {
    TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap()
}

/// Query the route, then solve `(1 + A) x = b` serially and on two lanes: both
/// solvers must take the reported route and return `expected`.
fn assert_route_is_the_one_taken(
    fixture: &SingleSite,
    operator: &PartitionedTreeTN<usize>,
    rhs: &PartitionedTreeTN<usize>,
    expected_route: LinsolveRoute,
    expected: [f64; 2],
) {
    let (input, output) = fixture.mappings();
    let route = linsolve_route(operator, rhs, Some(&input), Some(&output)).unwrap();
    assert_eq!(route, expected_route);

    let init = rhs.scale(AnyScalar::new_real(0.0)).unwrap();
    let serial = partitioned_linsolve(
        operator,
        rhs,
        init.clone(),
        &0,
        options(),
        Some(input.clone()),
        Some(output.clone()),
    )
    .unwrap();
    let on_lanes = partitioned_linsolve_on_lanes(
        &mut two_lanes(),
        operator,
        rhs,
        init,
        &0,
        options(),
        Some(input),
        Some(output),
        None,
    )
    .unwrap();

    let expected = fixture.state(expected);
    for (entry, result) in [("serial", serial), ("lanes", on_lanes)] {
        assert_eq!(result.route, route, "{entry}");
        for (projector, distance) in result.solution.patch_distances(&expected).unwrap() {
            assert!(
                distance < 1.0e-9,
                "{entry}: patch {projector:?} is off by {distance:e}"
            );
        }
    }
}

#[test]
fn block_between_two_patches_reports_the_global_krylov_route_taken_on_two_lanes() {
    let fixture = SingleSite::new();
    // Input patch 1 feeds output patch 0: x_1 = b_1 and x_0 = b_0 - x_1 / 2.
    assert_route_is_the_one_taken(
        &fixture,
        &fixture.operator(&[(0, 1, 0.5)]),
        &fixture.state([3.0, 2.0]),
        LinsolveRoute::GlobalKrylov,
        [2.0, 2.0],
    );
}

#[test]
fn diagonal_blocks_report_the_patch_local_route_taken_on_two_lanes() {
    let fixture = SingleSite::new();
    // x_0 = b_0 / (1 + 1/2) and x_1 = b_1 / (1 + 1/4).
    assert_route_is_the_one_taken(
        &fixture,
        &fixture.operator(&[(0, 0, 0.5), (1, 1, 0.25)]),
        &fixture.state([3.0, 5.0]),
        LinsolveRoute::PatchLocal,
        [2.0, 4.0],
    );
}

#[test]
fn route_query_never_enters_the_global_backend() {
    let fixture = SingleSite::new();
    let coupled = fixture.operator(&[(0, 1, 0.5)]);
    let diagonal = fixture.operator(&[(0, 0, 0.5), (1, 1, 0.25)]);
    let rhs = fixture.state([3.0, 2.0]);
    let (input, output) = fixture.mappings();

    // The global Krylov solve uses the process-global backend, so a query that
    // started one would block while this thread holds it.
    let routes = with_default_backend(|_global| {
        let (sender, receiver) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let query = |operator| linsolve_route(operator, &rhs, Some(&input), Some(&output));
            let _ = sender.send([query(&coupled).unwrap(), query(&diagonal).unwrap()]);
        });
        let routes = receiver
            .recv_timeout(Duration::from_secs(20))
            .expect("linsolve_route blocked on the global backend");
        worker.join().unwrap();
        routes
    });
    assert_eq!(
        routes,
        [LinsolveRoute::GlobalKrylov, LinsolveRoute::PatchLocal]
    );
}

#[test]
fn route_query_refuses_what_the_solver_refuses() {
    let fixture = SingleSite::new();
    let operator = fixture.operator(&[(0, 1, 0.5)]);
    let rhs = fixture.state([3.0, 2.0]);
    let (input, output) = fixture.mappings();

    for (input, output) in [(Some(&input), None), (None, Some(&output))] {
        assert!(matches!(
            linsolve_route(&operator, &rhs, input, output),
            Err(PartitionedTreeTNError::InvalidOptions {
                operation: "linsolve_route",
                ..
            })
        ));
    }

    let empty = PartitionedTreeTN::new();
    assert!(matches!(
        linsolve_route(&operator, &empty, Some(&input), Some(&output)),
        Err(PartitionedTreeTNError::Empty)
    ));

    let first_patch = Projector::from_pairs([(fixture.site.clone(), 0)]).unwrap();
    let partly_covered = PartitionedTreeTN::from_subdomain(rhs.get(&first_patch).unwrap().clone())
        .unwrap()
        .with_coverage(vec![first_patch])
        .unwrap();
    assert!(matches!(
        linsolve_route(&operator, &partly_covered, Some(&input), Some(&output)),
        Err(PartitionedTreeTNError::OutsideCoverage { .. })
    ));
}
