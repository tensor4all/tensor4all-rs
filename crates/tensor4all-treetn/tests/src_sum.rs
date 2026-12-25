//! SRC for a sum of products with one shared operator, `sum_p A X_p` (#1867).
use std::collections::HashMap;

use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use tenferro_cpu::Pool;
use tensor4all_core::{
    tensor::RandomScalar, AnyScalar, DynIndex, IdxTensor, TensorElement, TensorIndex,
};
use tensor4all_tensorbackend::{explicit::Session, CpuEngine};
use tensor4all_treetn::{
    apply_linear_operator_sum_to_indices_on_session, apply_linear_operator_to_indices,
    apply_linear_operator_to_indices_on_session, ApplyOptions, IndexMapping, LinearOperator,
    LinearOperatorIndexApplyError, SrcErrorCheck, SrcOptions, SrcSumBelowRounding, TreeTN,
};

use crate::{
    src_error_check::{fixed_indices, network},
    src_stopping::Network,
};

type Operator = LinearOperator<IdxTensor, usize>;
type Applied = Result<Network, LinearOperatorIndexApplyError>;

const NODES: usize = 7;
const CHAIN: [(usize, usize); 6] = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6)];
/// Node 1 has degree three, and its branch 2-3-4 has a branch of its own.
const TREE: [(usize, usize); 6] = [(0, 1), (1, 2), (2, 3), (3, 4), (3, 5), (1, 6)];

/// A chain swept to its end, a chain swept to an inner node, and a tree.
const CASES: [(&[(usize, usize)], usize); 4] = [(&CHAIN, 0), (&CHAIN, 3), (&TREE, 0), (&TREE, 2)];

/// A random operator without an output at the nodes `silent`, and `terms`
/// random states of bond dimension three on the same sites.
fn problem<T: RandomScalar>(
    edges: &[(usize, usize)],
    terms: usize,
    silent: &[usize],
) -> (Operator, Vec<Network>) {
    let mut rng = ChaCha8Rng::seed_from_u64(1867);
    let nodes = edges.len() + 1;
    let fixed = |block: usize| fixed_indices((block * nodes) as u64, nodes as u64, 2);
    let (sites, input, output) = (fixed(0), fixed(1), fixed(2));
    let mapping = |internal: &[DynIndex], node: usize| IndexMapping {
        true_index: sites[node].clone(),
        internal_index: internal[node].clone(),
    };
    let has_output = |node: &usize| !silent.contains(node);
    let operator_sites: Vec<_> = (0..nodes)
        .map(|node| {
            let output = has_output(&node).then(|| output[node].clone());
            std::iter::once(input[node].clone()).chain(output).collect()
        })
        .collect();
    let mpo = network::<T>(&operator_sites, edges, &mut rng);
    let inputs: HashMap<_, _> = (0..nodes).map(|n| (n, mapping(&input, n))).collect();
    let outputs: HashMap<_, _> = (0..nodes)
        .filter(has_output)
        .map(|n| (n, mapping(&output, n)))
        .collect();
    let state_sites: Vec<_> = sites.iter().map(|site| vec![site.clone()]).collect();
    let states = (0..terms)
        .map(|_| network::<T>(&state_sites, edges, &mut rng))
        .collect();
    (LinearOperator::new(mpo, inputs, outputs).unwrap(), states)
}

fn options(src: SrcOptions, cap: usize, center: usize) -> ApplyOptions<usize> {
    let mut options = ApplyOptions::src()
        .with_max_bond_dim(cap)
        .with_src_options(src);
    options.center = Some(center);
    options
}

fn apply_sum(operator: &Operator, states: &[&Network], options: ApplyOptions<usize>) -> Applied {
    apply_sum_on(CpuEngine::serial(), operator, states, options)
}

fn apply_sum_on(
    mut engine: CpuEngine,
    operator: &Operator,
    states: &[&Network],
    options: ApplyOptions<usize>,
) -> Applied {
    let mut session = Session::new(&mut engine);
    apply_linear_operator_sum_to_indices_on_session(
        operator,
        states,
        &[],
        &[],
        options,
        &mut session,
    )
}

fn refs(states: &[Network]) -> Vec<&Network> {
    states.iter().collect()
}

fn dense_image(operator: &Operator, state: &Network) -> IdxTensor {
    apply_linear_operator_to_indices(operator, state, &[], &[], ApplyOptions::naive())
        .unwrap()
        .to_dense()
        .unwrap()
}

/// `sum_p A X_p`, formed densely.
fn dense_sum(operator: &Operator, states: &[&Network]) -> IdxTensor {
    states
        .iter()
        .map(|state| dense_image(operator, state))
        .reduce(|sum, image| sum.add(&image).unwrap())
        .unwrap()
}

/// `||a - b||`; `IdxTensor::distance` is relative.
fn difference(a: &IdxTensor, b: &IdxTensor) -> f64 {
    a.sub(b).unwrap().norm().unwrap()
}

/// `a X + b Y` as a direct sum.
fn combine(a: f64, x: &Network, b: f64, y: &Network) -> Network {
    x.axpby(a, y, b).unwrap()
}

fn cancelled(result: Applied) -> SrcSumBelowRounding {
    match result {
        Err(LinearOperatorIndexApplyError::SrcSumBelowRounding(payload)) => payload,
        other => panic!("expected SrcSumBelowRounding, got {other:?}"),
    }
}

fn check_one_term<T: RandomScalar + TensorElement + PartialEq + std::fmt::Debug>() {
    for (edges, center) in CASES {
        let (operator, states) = problem::<T>(edges, 1, &[]);
        for src in [SrcOptions::fixed(), SrcOptions::adaptive(1.0e-3, 8)] {
            let options = options(src.with_seed(5), 8, center);
            let mut engine = CpuEngine::serial();
            let mut session = Session::new(&mut engine);
            let single = apply_linear_operator_to_indices_on_session(
                &operator,
                &states[0],
                &[],
                &[],
                options.clone(),
                &mut session,
            )
            .unwrap();
            let sum = apply_sum(&operator, &refs(&states), options).unwrap();
            for node in 0..NODES {
                let values = |network: &Network| {
                    let index = network.node_index(&node).unwrap();
                    network.tensor(index).unwrap().to_vec::<T>().unwrap()
                };
                assert_eq!(values(&sum), values(&single), "{edges:?} node {node}");
            }
        }
    }
}

#[test]
fn a_sum_of_one_state_is_bitwise_the_single_application() {
    check_one_term::<f64>();
    check_one_term::<Complex64>();
}

/// Without a binding cap the sum is exact for every number of cached terms.
fn check_against_dense<T: RandomScalar>(silent: &[usize]) {
    for (edges, center) in CASES {
        let (operator, states) = problem::<T>(edges, 3, silent);
        let states = refs(&states);
        let exact = dense_sum(&operator, &states);
        let adaptive = SrcOptions::adaptive(1.0e-12, 64);
        for src in [
            SrcOptions::fixed(),
            SrcOptions::fixed().with_cached_terms(1),
            adaptive.clone(),
            adaptive.with_cached_terms(0),
        ] {
            let sum = apply_sum(&operator, &states, options(src.clone(), 64, center)).unwrap();
            let error = difference(&sum.to_dense().unwrap(), &exact);
            assert!(
                error < 1.0e-11 * exact.norm().unwrap(),
                "{edges:?} center {center}, {src:?}: {error:e}"
            );
        }
    }
}

#[test]
fn sums_match_the_dense_reference() {
    check_against_dense::<f64>(&[]);
    check_against_dense::<Complex64>(&[]);
}

#[test]
fn nodes_without_outputs_are_summed_too() {
    // The ends of the chain, a leaf and an inner node of the tree.
    check_against_dense::<f64>(&[0, 6]);
    check_against_dense::<f64>(&[2, 4]);
}

/// With a binding cap the result depends on the random range. The same seed
/// must give the same range for every number of cached terms, for more threads,
/// and for one product with the direct sum of the states.
#[test]
fn truncated_sums_do_not_depend_on_the_schedule() {
    for (edges, center) in CASES {
        let (operator, states) = problem::<f64>(edges, 3, &[]);
        let states = refs(&states);
        let combined = TreeTN::add_many(&states).unwrap();
        for src in [SrcOptions::fixed(), SrcOptions::adaptive(1.0e-2, 5)] {
            let src = src.with_seed(11);
            let run = |src: SrcOptions| {
                let sum = apply_sum(&operator, &states, options(src, 5, center)).unwrap();
                sum.to_dense().unwrap()
            };
            let reference = run(src.clone());
            let scale = reference.norm().unwrap();
            let error = difference(&reference, &dense_sum(&operator, &states));
            assert!(error > 1.0e-4 * scale, "the cap must bind, got {error:e}");
            let same = |other: &IdxTensor, what: &str| {
                let distance = difference(&reference, other);
                assert!(
                    distance < 1.0e-10 * scale,
                    "{edges:?} center {center}, {what}: {distance:e}"
                );
            };
            for cached in 0..3 {
                same(&run(src.clone().with_cached_terms(cached)), "cached terms");
            }
            let threaded = CpuEngine::new(Pool::builder().threads(4).build().unwrap());
            let threaded = apply_sum_on(
                threaded,
                &operator,
                &states,
                options(src.clone(), 5, center),
            );
            same(&threaded.unwrap().to_dense().unwrap(), "four threads");
            let single = apply_sum(&operator, &[&combined], options(src, 5, center)).unwrap();
            same(&single.to_dense().unwrap(), "direct sum");
        }
    }
}

/// `A X + A (delta Y - X)` is `delta A Y`: the images cancel to `delta`.
#[test]
fn cancelling_images_are_accurate_or_refused() {
    for (edges, center) in CASES {
        let (operator, states) = problem::<f64>(edges, 2, &[]);
        let (x, y) = (&states[0], &states[1]);
        let image = dense_image(&operator, y);
        for (delta, rtol) in [(1.0e-3, 1.0e-8), (1.0e-6, 1.0e-5)] {
            let rest = combine(delta, y, -1.0, x);
            let exact = image.scale(AnyScalar::new_real(delta)).unwrap();
            let src = SrcOptions::adaptive(rtol, 64);
            let sum = apply_sum(&operator, &[x, &rest], options(src, 64, center)).unwrap();
            let error = difference(&sum.to_dense().unwrap(), &exact);
            assert!(
                error < 10.0 * rtol * exact.norm().unwrap(),
                "{edges:?} delta {delta:e}: {error:e}"
            );
        }

        let rest = combine(1.0e-12, y, -1.0, x);
        let exact = image.scale(AnyScalar::new_real(1.0e-12)).unwrap();
        let mut ratios: Vec<f64> = (0..9)
            .map(|seed| {
                let src = SrcOptions::adaptive(1.0e-8, 64).with_seed(seed);
                let refused = cancelled(apply_sum(
                    &operator,
                    &[x, &rest],
                    options(src.clone(), 64, center),
                ));
                assert!(refused.rounding_error > refused.tolerance);
                assert!(refused.term_norm > 1.0e10 * refused.sum_norm);
                // The error names an absolute tolerance that is enough.
                let src = src.with_atol(2.0 * refused.rounding_error);
                let sum = apply_sum(&operator, &[x, &rest], options(src, 64, center)).unwrap();
                // Each of the six edges may add its own share of the tolerance.
                let allowed = 6.0_f64.sqrt() * 2.0 * refused.rounding_error;
                difference(&sum.to_dense().unwrap(), &exact) / allowed
            })
            .collect();
        // SRC stops on a randomized estimate of the error, so a single run may
        // exceed the tolerance (up to 3 times in 300 seeds). The median may not.
        ratios.sort_by(f64::total_cmp);
        let median = ratios[ratios.len() / 2];
        assert!(
            median < 1.0,
            "{edges:?} center {center}: median {median} of {ratios:?}"
        );
    }
}

#[test]
fn a_sum_that_is_zero_needs_an_absolute_tolerance() {
    for (edges, center) in CASES {
        let (operator, states) = problem::<f64>(edges, 1, &[]);
        let x = &states[0];
        let negative = x.scale(AnyScalar::new_real(-1.0)).unwrap();
        let scale = dense_image(&operator, x).norm().unwrap();
        let src = SrcOptions::adaptive(1.0e-8, 64);
        let terms = [x, &negative];
        cancelled(apply_sum(
            &operator,
            &terms,
            options(src.clone(), 64, center),
        ));
        for src in [src.with_atol(1.0e-8 * scale), SrcOptions::fixed()] {
            let sum = apply_sum(&operator, &terms, options(src, 64, center)).unwrap();
            assert!(sum.to_dense().unwrap().norm().unwrap() < 1.0e-12 * scale);
        }
    }
}

#[test]
fn the_error_check_of_a_sum_takes_the_norm_of_the_sum() {
    let (operator, states) = problem::<f64>(&TREE, 3, &[]);
    let states = refs(&states);
    let norm = dense_sum(&operator, &states).norm().unwrap();
    let run = |cap, check| {
        let src = SrcOptions::fixed().with_error_check(check);
        apply_sum(&operator, &states, options(src, cap, 0))
    };
    run(64, SrcErrorCheck::given(1.0e-6, norm)).unwrap();
    let error = run(2, SrcErrorCheck::given(1.0e-6, norm)).unwrap_err();
    assert!(
        matches!(error, LinearOperatorIndexApplyError::SrcErrorAboveLimit(_)),
        "{error:?}"
    );
    let error = run(64, SrcErrorCheck::computed(1.0e-6)).unwrap_err();
    assert!(error.to_string().contains("SrcImageNorm::Given"), "{error}");
}

/// Images that cancel hide errors from the lost norm, so a limit that the check
/// can no longer tell from rounding is refused.
#[test]
fn the_error_check_refuses_limits_hidden_by_cancellation() {
    let (operator, states) = problem::<f64>(&CHAIN, 2, &[]);
    let (x, y) = (&states[0], &states[1]);
    let delta = 1.0e-6;
    let rest = combine(delta, y, -1.0, x);
    let norm = delta * dense_image(&operator, y).norm().unwrap();
    let run = |limit| {
        let src = SrcOptions::fixed().with_error_check(SrcErrorCheck::given(limit, norm));
        apply_sum(&operator, &[x, &rest], options(src, 64, 0))
    };
    run(1.0e-2).unwrap();
    let error = run(1.0e-7).unwrap_err();
    assert!(
        error.to_string().contains("terms of the sum cancel"),
        "{error}"
    );
}

/// The images have `2^30` entries and direct-sum bonds, so this only finishes
/// if none of them is formed.
#[test]
fn long_chains_are_summed_without_a_full_product() {
    let edges: Vec<_> = (1..30).map(|node| (node - 1, node)).collect();
    let (operator, states) = problem::<f64>(&edges, 2, &[]);
    let states = refs(&states);
    let run = |src: SrcOptions, states: &[&Network]| {
        apply_sum(&operator, states, options(src, 24, 0)).unwrap()
    };
    let adaptive = SrcOptions::adaptive(1.0e-10, 24);
    let sum = run(adaptive.clone(), &states);
    let released = run(adaptive.with_cached_terms(0), &states);
    // Each term alone has rank at most nine and is exact at this cap.
    let single = states
        .iter()
        .map(|state| run(SrcOptions::fixed(), &[state]));
    let single = single.collect::<Vec<_>>();
    let mut expected = TreeTN::add_many(&single.iter().collect::<Vec<_>>()).unwrap();
    let scale = expected.norm().unwrap();
    for sum in [&sum, &released] {
        let difference = combine(1.0, sum, -1.0, &expected).norm().unwrap();
        assert!(difference < 1.0e-6 * scale, "{difference:e} of {scale:e}");
    }
}

/// The operator covers two nodes; the others pass through unchanged.
#[test]
fn an_operator_on_part_of_the_nodes_acts_on_every_state() {
    let (_, states) = problem::<f64>(&TREE, 3, &[]);
    let site = |node: usize| {
        states[0]
            .site_space(&node)
            .unwrap()
            .iter()
            .next()
            .unwrap()
            .clone()
    };
    let internal = fixed_indices(100, 4, 2);
    let sites = [
        vec![internal[0].clone(), internal[1].clone()],
        vec![internal[2].clone(), internal[3].clone()],
    ];
    let mut rng = ChaCha8Rng::seed_from_u64(2);
    let mpo = network::<f64>(&sites, &[(0, 1)], &mut rng);
    let mapping = |node: usize, offset: usize| {
        let true_index = site(node);
        let internal_index = internal[2 * node + offset].clone();
        (
            node,
            IndexMapping {
                true_index,
                internal_index,
            },
        )
    };
    let inputs = [mapping(0, 0), mapping(1, 0)].into();
    let outputs = [mapping(0, 1), mapping(1, 1)].into();
    let operator = LinearOperator::new(mpo, inputs, outputs).unwrap();
    let states = refs(&states);
    let exact = dense_sum(&operator, &states);
    let sum = apply_sum(&operator, &states, options(SrcOptions::fixed(), 64, 3)).unwrap();
    let error = difference(&sum.to_dense().unwrap(), &exact);
    assert!(error < 1.0e-11 * exact.norm().unwrap(), "{error:e}");
}

#[test]
fn real_and_complex_states_can_be_mixed() {
    let (operator, states) = problem::<f64>(&CHAIN, 2, &[]);
    let rotated = states[1].scale(AnyScalar::new_complex(0.0, 1.0)).unwrap();
    for terms in [[&states[0], &rotated], [&rotated, &states[0]]] {
        let exact = dense_sum(&operator, &terms);
        for src in [SrcOptions::fixed(), SrcOptions::adaptive(1.0e-12, 64)] {
            let sum = apply_sum(&operator, &terms, options(src, 64, 0)).unwrap();
            let error = difference(&sum.to_dense().unwrap(), &exact);
            assert!(error < 1.0e-11 * exact.norm().unwrap(), "{error:e}");
        }
    }
}

#[test]
fn unusable_requests_are_refused() {
    let (operator, states) = problem::<f64>(&CHAIN, 1, &[]);
    let other_sites: Vec<_> = fixed_indices(100, NODES as u64, 2)
        .into_iter()
        .map(|site| vec![site])
        .collect();
    let other_sites = network::<f64>(&other_sites, &CHAIN, &mut ChaCha8Rng::seed_from_u64(1));
    let (_, other_edges) = problem::<f64>(&TREE, 1, &[]);
    let src = || options(SrcOptions::fixed(), 8, 0);
    let state = &states[0];
    for (states, options, text) in [
        (vec![], src(), "at least one state"),
        (vec![state], ApplyOptions::zipup(), "ContractionMethod::Src"),
        (vec![state, &other_sites], src(), "different site indices"),
        (vec![state, &other_edges[0]], src(), "different topologies"),
    ] {
        let error = apply_sum(&operator, &states, options).unwrap_err();
        assert!(
            matches!(error, LinearOperatorIndexApplyError::ApplyFailed { .. })
                && error.to_string().contains(text),
            "{error}"
        );
    }
}

/// Two disjoint single-point peaks: every probe sees them much too large or too
/// small, which must not look like cancellation, even without a tolerance.
#[test]
fn disjoint_peaks_do_not_count_as_cancelling() {
    let nodes = 12;
    let sites: Vec<_> = (0..nodes).map(|_| DynIndex::new_dyn(2)).collect();
    let peak = |bit: usize| {
        let mut left = None;
        let tensors = (0..nodes).map(|node| {
            let right = (node + 1 < nodes).then(|| DynIndex::new_dyn(1));
            let indices = left.take().into_iter().chain([sites[node].clone()]);
            let indices = indices.chain(right.clone()).collect();
            left = right;
            let values = if bit == 0 {
                vec![1.0, 0.0]
            } else {
                vec![0.0, 1.0]
            };
            IdxTensor::from_dense(indices, values).unwrap()
        });
        Network::from_tensors(tensors.collect(), (0..nodes).collect()).unwrap()
    };
    let identity_sites: Vec<_> = (0..nodes)
        .map(|_| (DynIndex::new_dyn(2), DynIndex::new_dyn(2)))
        .collect();
    let mut left = None;
    let tensors = identity_sites.iter().enumerate().map(|(node, (i, o))| {
        let right = (node + 1 < nodes).then(|| DynIndex::new_dyn(1));
        let indices = left.take().into_iter().chain([i.clone(), o.clone()]);
        let indices = indices.chain(right.clone()).collect();
        left = right;
        IdxTensor::from_dense(indices, vec![1.0, 0.0, 0.0, 1.0]).unwrap()
    });
    let mpo = Network::from_tensors(tensors.collect(), (0..nodes).collect()).unwrap();
    let mapping = |output: bool| {
        let pairs = identity_sites.iter().enumerate().map(|(node, (i, o))| {
            let internal_index = if output { o } else { i }.clone();
            let true_index = sites[node].clone();
            (
                node,
                IndexMapping {
                    true_index,
                    internal_index,
                },
            )
        });
        pairs.collect::<HashMap<_, _>>()
    };
    let operator = LinearOperator::new(mpo, mapping(false), mapping(true)).unwrap();
    let peaks = [peak(0), peak(1)];
    for seed in 0..20 {
        let src = SrcOptions::adaptive(0.0, 8).with_seed(seed);
        let sum = apply_sum(&operator, &refs(&peaks), options(src, 8, 0)).unwrap();
        let exact = peaks[0].add(&peaks[1]).unwrap().to_dense().unwrap();
        assert!(difference(&sum.to_dense().unwrap(), &exact) < 1.0e-12);
    }
}

/// The same network with its values rounded to `f32`.
fn single_precision(network: &Network) -> Network {
    let mut rounded = network.clone();
    for name in network.node_names() {
        let node = network.node_index(&name).unwrap();
        let tensor = network.tensor(node).unwrap();
        let values = tensor.to_vec::<f64>().unwrap();
        let values = values.into_iter().map(|value| value as f32).collect();
        let tensor = IdxTensor::from_dense(tensor.external_indices(), values).unwrap();
        rounded.replace_tensor(node, tensor).unwrap();
    }
    rounded
}

/// The probes have double precision, so SRC adds the images of single-precision
/// states in double precision. Its estimate of the rounding error relies on it.
#[test]
fn single_precision_states_are_added_in_double_precision() {
    for (edges, center) in CASES {
        let (operator, states) = problem::<f64>(edges, 2, &[]);
        let mpo = single_precision(operator.mpo());
        let (inputs, outputs) = (operator.input_mappings(), operator.output_mappings());
        let operator = LinearOperator::new_multi(mpo, inputs.clone(), outputs.clone()).unwrap();
        let rest = combine(1.0e-2, &states[1], -1.0, &states[0]);
        let states = [single_precision(&states[0]), single_precision(&rest)];
        for src in [SrcOptions::fixed(), SrcOptions::adaptive(1.0e-7, 64)] {
            let sum = apply_sum(&operator, &refs(&states), options(src, 64, center)).unwrap();
            for node in 0..NODES {
                let node = sum.node_index(&node).unwrap();
                assert!(!sum.tensor(node).unwrap().is_f32());
            }
        }
    }
}

/// A network of one node has no probes, so its single-precision images are
/// added in single precision.
#[test]
fn a_single_node_sum_knows_the_precision_of_its_images() {
    fn check<T: TensorElement>(value: impl Fn(f64) -> T) -> Applied {
        let site = DynIndex::new_dyn(2);
        let network = |indices: Vec<DynIndex>, values: &[f64]| {
            let values = values.iter().map(|&x| value(x)).collect();
            let tensor = IdxTensor::from_dense(indices, values).unwrap();
            Network::from_tensors(vec![tensor], vec![0]).unwrap()
        };
        let (input, output) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
        let mapping = |internal_index: &DynIndex| {
            let mapping = IndexMapping {
                true_index: site.clone(),
                internal_index: internal_index.clone(),
            };
            [(0, mapping)].into()
        };
        let mpo = network(vec![input.clone(), output.clone()], &[1.0, 0.0, 0.0, 1.0]);
        let operator = LinearOperator::new(mpo, mapping(&input), mapping(&output)).unwrap();
        let state = |values: [f64; 2]| network(vec![site.clone()], &values);
        let (x, y) = (state([1.0, 0.3]), state([-0.999, -0.3]));
        let src = SrcOptions::adaptive(1.0e-6, 4);
        apply_sum(&operator, &[&x, &y], options(src, 4, 0))
    }
    let sum = check(|x| x).unwrap().to_dense().unwrap();
    let values = sum.to_vec::<f64>().unwrap();
    assert!((values[0] - 1.0e-3).abs() < 1.0e-15 && values[1] == 0.0);
    let refused = cancelled(check(|x| x as f32));
    assert!(refused.rounding_error > refused.tolerance);
}
