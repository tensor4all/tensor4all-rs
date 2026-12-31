//! Slow level-pool parity witnesses moved out of the default suite (#1977).

use super::*;

#[test]
#[ignore = "heavy: runs in the scheduled heavy-tests workflow (see CONTRIBUTING.md)"]
fn level_pool_matches_the_serial_schedule_real() {
    pool_matches_serial(&case(real), &[None, Some(0), Some(1), Some(2), Some(3)]);
}

#[test]
#[ignore = "heavy: runs in the scheduled heavy-tests workflow (see CONTRIBUTING.md)"]
fn level_pool_matches_the_serial_schedule_complex() {
    pool_matches_serial(&case(complex), &[None, Some(0), Some(1), Some(2), Some(3)]);
}
