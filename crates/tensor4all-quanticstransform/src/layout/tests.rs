use super::*;
use crate::common::binary_cores_to_operator;
use crate::fourier::zero_fourier_core;

#[test]
fn layout_site_dims_are_powers_of_two_of_the_entry_counts() {
    let dims = layout_site_dims(&big_endian_layout_multivar(2, 3)).unwrap();
    assert_eq!(dims, vec![(8, 8); 2]);
}

#[test]
fn layout_site_dims_rejects_an_overflowing_local_dimension() {
    let bits = usize::BITS as usize;
    let wide = NodeAxisBits::same((0..bits).map(|axis| AxisBit { axis, bit: 0 }).collect());
    assert!(matches!(
        layout_site_dims(&[wide]),
        Err(QuanticsTransformError::InvalidConfiguration { .. })
    ));
}

#[test]
fn binary_cores_to_operator_rejects_a_layout_of_another_length() {
    let core = zero_fourier_core(1, 1, "test core").unwrap();
    assert!(binary_cores_to_operator(&[core], &quantics_fourier_layout(2)).is_err());
}
