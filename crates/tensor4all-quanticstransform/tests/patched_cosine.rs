//! Patched uniform cosine transform: parity with the patched uniform Fourier
//! transform on periodic-even real inputs, `f64` preservation, lane
//! invariance and rejection of non-`f64` states.
mod support;

use num_complex::Complex64;
use support::*;
use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_quanticstransform::{
    patched_cosine_transform_uniform, patched_cosine_transform_uniform_on_lanes,
    patched_fourier_transform_uniform_on_lanes, AxisBit, AxisOrder, CosineOptions, FourierOptions,
    MergeRefineOptions, MergeRefineResult, OutputRegion, QuanticsTransformError, TenferroLanes,
    UniformMergeRefineOptions,
};
use tensor4all_tensorbackend::CpuEngine;
use tensor4all_treetn::TreeTN;

/// A chain state whose first sites are the bits of `axes` (bit 0 is the most
/// significant bit of its axis) and whose last sites are spectators.
struct EvenChain {
    sites: Vec<DynIndex>,
    axes: Vec<Vec<DynIndex>>,
    spectators: Vec<DynIndex>,
    /// Column-major values over `sites`, even under `x -> (N - x) mod N` on
    /// every axis and arbitrary along the spectators.
    values: Vec<f64>,
}

impl EvenChain {
    fn new(axis_lens: &[usize], n_spectators: usize, seed: u64) -> Self {
        let axes: Vec<Vec<DynIndex>> = axis_lens
            .iter()
            .map(|&len| (0..len).map(|_| DynIndex::new_dyn(2)).collect())
            .collect();
        let spectators: Vec<DynIndex> = (0..n_spectators).map(|_| DynIndex::new_dyn(2)).collect();
        let sites: Vec<DynIndex> = axes.iter().flatten().chain(&spectators).cloned().collect();
        let generic = deterministic_real_values(1usize << sites.len(), seed);
        let axis_offsets: Vec<usize> = axis_lens
            .iter()
            .scan(0, |offset, &len| {
                let start = *offset;
                *offset += len;
                Some(start)
            })
            .collect();
        // Average the generic values over every combination of axis reflections.
        let n_reflections = 1usize << axis_lens.len();
        let values = (0..generic.len())
            .map(|flat| {
                (0..n_reflections)
                    .map(|reflected_axes| {
                        let mut image = flat;
                        for (axis, (&len, &offset)) in
                            axis_lens.iter().zip(&axis_offsets).enumerate()
                        {
                            if (reflected_axes >> axis) & 1 == 1 {
                                image = reflect_axis(image, offset, len);
                            }
                        }
                        generic[image]
                    })
                    .sum::<f64>()
                    / n_reflections as f64
            })
            .collect();
        Self {
            sites,
            axes,
            spectators,
            values,
        }
    }

    fn names(&self) -> Vec<usize> {
        (0..self.sites.len()).collect()
    }

    fn real_tree(&self) -> TreeTN<IdxTensor, usize> {
        chain(&self.sites, &self.values, &self.names())
    }

    fn complex_values(&self) -> Vec<Complex64> {
        self.values
            .iter()
            .map(|&v| Complex64::new(v, 0.0))
            .collect()
    }

    fn complex_tree(&self) -> TreeTN<IdxTensor, usize> {
        chain(&self.sites, &self.complex_values(), &self.names())
    }

    /// Unequal-depth input patches on every axis, split again on the first
    /// spectator when there is one.
    fn prefixes(&self) -> Vec<Vec<(DynIndex, usize)>> {
        let prefixes = asym(&self.axes);
        match self.spectators.first() {
            None => prefixes,
            Some(spectator) => prefixes
                .iter()
                .flat_map(|prefix| {
                    (0..2).map(move |value| {
                        let mut key = prefix.clone();
                        key.push((spectator.clone(), value));
                        key
                    })
                })
                .collect(),
        }
    }

    /// Independent dense DFT of the input along every axis.
    fn dense_dft(&self, normalize: bool) -> IdxTensor {
        let layout: Vec<Option<AxisBit>> = self
            .sites
            .iter()
            .map(|site| {
                self.axes.iter().enumerate().find_map(|(axis, bits)| {
                    bits.iter()
                        .position(|s| s == site)
                        .map(|bit| AxisBit { axis, bit })
                })
            })
            .collect();
        let transformed = dft(&self.complex_values(), &layout, -1.0, normalize);
        let imaginary = transformed
            .iter()
            .map(|z| z.im.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            imaginary < 1e-12,
            "test input is not periodic-even: max |Im DFT| = {imaginary:e}"
        );
        IdxTensor::from_dense(self.sites.clone(), transformed).unwrap()
    }
}

/// Flat index of the point with axis coordinate `x -> (N - x) mod N`, where
/// the axis occupies sites `offset..offset + len` with bit 0 most significant.
fn reflect_axis(flat: usize, offset: usize, len: usize) -> usize {
    let n = 1usize << len;
    let x = (0..len).fold(0usize, |x, bit| 2 * x + ((flat >> (offset + bit)) & 1));
    let reflected = (n - x) % n;
    let mut image = flat;
    for bit in 0..len {
        let value = (reflected >> (len - 1 - bit)) & 1;
        image = (image & !(1 << (offset + bit))) | (value << (offset + bit));
    }
    image
}

/// Cartesian product of one graded periodic tiling per axis: a disjoint cover
/// of the whole output with regions of different depths.
fn graded_regions(axes: &[Vec<DynIndex>]) -> Vec<OutputRegion> {
    axes.iter()
        .fold(vec![Vec::new()], |products, axis| {
            products
                .iter()
                .flat_map(|product: &Vec<(usize, usize)>| {
                    graded_periodic_regions(axis.len())
                        .into_iter()
                        .map(move |region| {
                            let mut next = product.clone();
                            next.push(region.axes()[0]);
                            next
                        })
                })
                .collect()
        })
        .into_iter()
        .map(OutputRegion::per_axis)
        .collect()
}

/// Complex copy of a real dense tensor, for subtraction from a complex one.
fn complex_lift(real: &IdxTensor, sites: &[DynIndex]) -> IdxTensor {
    let values: Vec<Complex64> = real
        .permute_indices(sites)
        .unwrap()
        .to_vec::<f64>()
        .unwrap()
        .into_iter()
        .map(|v| Complex64::new(v, 0.0))
        .collect();
    IdxTensor::from_dense(sites.to_vec(), values).unwrap()
}

fn assert_every_term_f64<V>(result: &MergeRefineResult<V>)
where
    V: Clone + std::hash::Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let mut terms = 0usize;
    for (_, region_terms) in result.regions() {
        for term in region_terms {
            let tree = term.data();
            for node in tree.node_indices() {
                assert!(
                    tree.tensor(node).unwrap().is_f64(),
                    "a patched cosine output tensor is not f64"
                );
            }
            terms += 1;
        }
    }
    assert!(terms > 0, "the patched cosine output is empty");
}

fn serial_lanes(count: usize) -> TenferroLanes {
    TenferroLanes::new((0..count).map(|_| CpuEngine::serial()).collect()).unwrap()
}

#[derive(Clone, Copy, Debug)]
enum OutputLayout {
    /// Default uniform output tiling.
    Uniform,
    /// Graded output regions of different depths that cover the output.
    Graded,
}

fn uniform_options(
    case: &EvenChain,
    axis_order: AxisOrder,
    layout: OutputLayout,
) -> UniformMergeRefineOptions<usize> {
    match layout {
        OutputLayout::Uniform => UniformMergeRefineOptions {
            axis_order,
            ..UniformMergeRefineOptions::default()
        },
        OutputLayout::Graded => UniformMergeRefineOptions {
            axis_order,
            stop_at_output_regions: true,
            merge_refine: MergeRefineOptions {
                output_depth: case.axes.iter().map(Vec::len).max(),
                output_regions: Some(graded_regions(&case.axes)),
                ..MergeRefineOptions::default()
            },
            ..UniformMergeRefineOptions::default()
        },
    }
}

#[test]
fn patched_cosine_matches_patched_fourier_and_dense_dft_on_even_input() {
    let cases = [
        ("one axis, two spectators", EvenChain::new(&[4], 2, 11)),
        ("two axes, one spectator", EvenChain::new(&[3, 3], 1, 23)),
        ("two unequal axes", EvenChain::new(&[2, 3], 0, 37)),
    ];
    for (label, case) in &cases {
        let real_state = partition(&case.real_tree(), &case.prefixes());
        let complex_state = partition(&case.complex_tree(), &case.prefixes());
        for normalize in [true, false] {
            let oracle = case.dense_dft(normalize);
            let scale = oracle.maxabs().unwrap().max(1.0);
            for axis_order in [AxisOrder::Fused, AxisOrder::Sequential] {
                for layout in [OutputLayout::Uniform, OutputLayout::Graded] {
                    let context =
                        format!("{label}, normalize={normalize}, {axis_order:?}, {layout:?}");
                    let uniform = uniform_options(case, axis_order, layout);
                    let cosine = patched_cosine_transform_uniform_on_lanes(
                        &mut serial_lanes(1),
                        &real_state,
                        &0,
                        &case.axes,
                        CosineOptions {
                            normalize,
                            ..CosineOptions::default()
                        },
                        &uniform,
                        None,
                    )
                    .unwrap_or_else(|err| panic!("{context}: cosine failed: {err}"));
                    let fourier = patched_fourier_transform_uniform_on_lanes(
                        &mut serial_lanes(1),
                        &complex_state,
                        &0,
                        &case.axes,
                        FourierOptions {
                            normalize,
                            ..FourierOptions::forward()
                        },
                        &uniform,
                        None,
                    )
                    .unwrap_or_else(|err| panic!("{context}: Fourier failed: {err}"));

                    assert_every_term_f64(&cosine);
                    assert_eq!(
                        cosine.report().region_count,
                        fourier.report().region_count,
                        "{context}: region counts differ"
                    );
                    let cosine_dense = complex_lift(&result_dense(&cosine), &case.sites);
                    let fourier_dense = result_dense(&fourier);
                    let parity = cosine_dense.sub(&fourier_dense).unwrap().maxabs().unwrap();
                    assert!(
                        parity <= ROUND_OFF * scale,
                        "{context}: cosine vs Fourier max error {parity:e}"
                    );
                    let exact = cosine_dense.sub(&oracle).unwrap().maxabs().unwrap();
                    assert!(
                        exact <= ROUND_OFF * scale,
                        "{context}: cosine vs dense DFT max error {exact:e}"
                    );
                }
            }
        }
    }
}

#[test]
fn patched_cosine_is_bit_identical_across_lane_counts_and_entry_points() {
    let case = EvenChain::new(&[3, 3], 1, 41);
    let state = partition(&case.real_tree(), &case.prefixes());
    for axis_order in [AxisOrder::Fused, AxisOrder::Sequential] {
        for layout in [OutputLayout::Uniform, OutputLayout::Graded] {
            let uniform = uniform_options(&case, axis_order, layout);
            let serial = patched_cosine_transform_uniform(
                &state,
                &0,
                &case.axes,
                CosineOptions::default(),
                &uniform,
            )
            .unwrap();
            assert_every_term_f64(&serial);
            let serial_dense = result_dense(&serial);
            for lane_count in [1, 2] {
                let on_lanes = patched_cosine_transform_uniform_on_lanes(
                    &mut serial_lanes(lane_count),
                    &state,
                    &0,
                    &case.axes,
                    CosineOptions::default(),
                    &uniform,
                    None,
                )
                .unwrap();
                assert_every_term_f64(&on_lanes);
                assert_eq!(
                    serial_dense
                        .sub(&result_dense(&on_lanes))
                        .unwrap()
                        .maxabs()
                        .unwrap(),
                    0.0,
                    "{axis_order:?}, {layout:?}, {lane_count} lanes: not bit-identical"
                );
            }
        }
    }
}

fn assert_invalid_configuration<T: std::fmt::Debug>(
    result: Result<T, QuanticsTransformError>,
    expected_message: &str,
    context: &str,
) {
    match result {
        Err(QuanticsTransformError::InvalidConfiguration { message }) => assert!(
            message.contains(expected_message),
            "{context}: message {message:?} does not mention {expected_message:?}"
        ),
        other => panic!("{context}: expected InvalidConfiguration, got {other:?}"),
    }
}

#[test]
fn patched_cosine_rejects_complex_states_and_invalid_options() {
    let case = EvenChain::new(&[2, 2], 0, 53);
    let prefixes = case.prefixes();
    let real_state = partition(&case.real_tree(), &prefixes);
    // Several complex patches whose values are all real: refused, not truncated.
    let complex_state = partition(&case.complex_tree(), &prefixes);
    let uniform = UniformMergeRefineOptions::default();
    assert_invalid_configuration(
        patched_cosine_transform_uniform(
            &complex_state,
            &0,
            &case.axes,
            CosineOptions::default(),
            &uniform,
        ),
        "f64",
        "complex state, serial entry",
    );
    assert_invalid_configuration(
        patched_cosine_transform_uniform_on_lanes(
            &mut serial_lanes(2),
            &complex_state,
            &0,
            &case.axes,
            CosineOptions::default(),
            &uniform,
            None,
        ),
        "f64",
        "complex state, lanes entry",
    );

    for (label, options, expected) in [
        (
            "k = 0",
            CosineOptions {
                k: 0,
                ..CosineOptions::default()
            },
            "k must be positive",
        ),
        (
            "negative tolerance",
            CosineOptions {
                tolerance: -1.0,
                ..CosineOptions::default()
            },
            "tolerance",
        ),
        (
            "zero max_bond_dim",
            CosineOptions {
                max_bond_dim: Some(0),
                ..CosineOptions::default()
            },
            "max_bond_dim",
        ),
    ] {
        assert_invalid_configuration(
            patched_cosine_transform_uniform(&real_state, &0, &case.axes, options, &uniform),
            expected,
            label,
        );
    }

    // Axis and option checks shared with the patched Fourier front end.
    assert_invalid_configuration(
        patched_cosine_transform_uniform(
            &real_state,
            &0,
            &[case.axes[0][..1].to_vec()],
            CosineOptions::default(),
            &uniform,
        ),
        "at least two bits",
        "one-bit axis",
    );
    assert_invalid_configuration(
        patched_cosine_transform_uniform(
            &real_state,
            &99,
            &case.axes,
            CosineOptions::default(),
            &uniform,
        ),
        "center",
        "missing center",
    );
}
