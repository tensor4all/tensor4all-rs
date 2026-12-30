//! Slow patched-cosine witnesses moved out of the default suite (#1977).

use super::*;

#[test]
#[ignore = "heavy: runs in the scheduled heavy-tests workflow (see CONTRIBUTING.md)"]
fn patched_cosine_matches_patched_fourier_and_dense_dft_on_even_input() {
    let cases = [
        ("one axis, two spectators", EvenChain::new(&[4], 2, 11)),
        ("two axes, one spectator", EvenChain::new(&[3, 3], 1, 23)),
        ("two unequal axes", EvenChain::new(&[2, 3], 0, 37)),
    ];
    for (label, case) in &cases {
        assert_matches_patched_fourier_and_dense_dft(label, case);
    }
}

#[test]
#[ignore = "heavy: runs in the scheduled heavy-tests workflow (see CONTRIBUTING.md)"]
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
