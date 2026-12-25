//! Per-patch distances over borrowed patches (#1720): agreement with
//! `patch_distances` and with dense references, the two `KeySet` rules,
//! canonical order, typed errors, and serial/lanes bit identity.

use hataori_tenferro::TenferroLanes;
use num_complex::Complex64;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use tenferro_cpu::CpuEngine;
use tensor4all_core::{AnyScalar, DynIndex, IdxTensor, TensorElement};
use tensor4all_partitionedtreetn::{
    patch_distances_borrowed, patch_distances_borrowed_on_lanes, KeySet, PartitionedTreeTN,
    PartitionedTreeTNError, Projector, Result, SubDomainTreeTN,
};
use tensor4all_treetn::TreeTN;

type Patch = SubDomainTreeTN<usize>;
type Distances = Vec<(Projector, f64)>;

const BOND_DIM: usize = 3;

fn real(rng: &mut ChaCha8Rng) -> f64 {
    rng.random_range(-1.0..1.0)
}

fn complex(rng: &mut ChaCha8Rng) -> Complex64 {
    Complex64::new(real(rng), real(rng))
}

/// Two-site chain `s0 - s1`; patches fix `s0`, and `s1` where stated.
struct Sites {
    s0: DynIndex,
    s1: DynIndex,
}

impl Sites {
    fn new() -> Self {
        Self {
            s0: DynIndex::new_dyn(4),
            s1: DynIndex::new_dyn(2),
        }
    }

    /// Patch of random entries under the key that fixes `s0` to `coord` and,
    /// if given, `s1` to `fine_coord`.
    fn patch<T: TensorElement>(
        &self,
        coord: usize,
        fine_coord: Option<usize>,
        seed: u64,
        entry: fn(&mut ChaCha8Rng) -> T,
    ) -> Patch {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut entries = |len: usize| (0..len).map(|_| entry(&mut rng)).collect::<Vec<T>>();
        let bond = DynIndex::new_dyn(BOND_DIM);
        let left = entries(self.s0.dim * BOND_DIM);
        let right = entries(BOND_DIM * self.s1.dim);
        let tree = TreeTN::from_tensors(
            vec![
                IdxTensor::from_dense(vec![self.s0.clone(), bond.clone()], left).unwrap(),
                IdxTensor::from_dense(vec![bond, self.s1.clone()], right).unwrap(),
            ],
            vec![0usize, 1],
        )
        .unwrap();
        let fixed = std::iter::once((self.s0.clone(), coord))
            .chain(fine_coord.map(|fine| (self.s1.clone(), fine)));
        SubDomainTreeTN::new(tree, Projector::from_pairs(fixed).unwrap()).unwrap()
    }

    /// One patch per coordinate of `s0` in `coords`, in that order.
    fn patches<T: TensorElement>(
        &self,
        coords: &[usize],
        seed: u64,
        entry: fn(&mut ChaCha8Rng) -> T,
    ) -> Vec<Patch> {
        coords
            .iter()
            .map(|&coord| self.patch(coord, None, seed + coord as u64, entry))
            .collect()
    }

    fn key(&self, coord: usize) -> Projector {
        Projector::from_pairs([(self.s0.clone(), coord)]).unwrap()
    }
}

fn keyed(patches: &[Patch]) -> Vec<(&Projector, &Patch)> {
    patches
        .iter()
        .map(|patch| (patch.projector(), patch))
        .collect()
}

fn distances(left: &[Patch], right: &[Patch], keys: KeySet) -> Result<Distances> {
    patch_distances_borrowed(keyed(left), keyed(right), keys)
}

fn distances_on_lanes(
    left: &[Patch],
    right: &[Patch],
    keys: KeySet,
    lane_count: usize,
) -> Result<Distances> {
    let engines = (0..lane_count).map(|_| CpuEngine::serial()).collect();
    let mut lanes = TenferroLanes::new(engines).unwrap();
    patch_distances_borrowed_on_lanes(keyed(left), keyed(right), keys, &mut lanes)
}

fn partition(patches: &[Patch]) -> PartitionedTreeTN<usize> {
    PartitionedTreeTN::from_subdomains(patches.to_vec()).unwrap()
}

/// `‖A_p − B_p‖` from the dense tensors, leaving out an absent patch.
fn dense_distance(left: &[Patch], right: &[Patch], key: &Projector) -> f64 {
    let dense = |side: &[Patch]| {
        side.iter()
            .find(|patch| patch.projector() == key)
            .map(|patch| patch.data().to_dense().unwrap())
    };
    match (dense(left), dense(right)) {
        (Some(a), Some(b)) => a
            .axpby(AnyScalar::new_real(1.0), &b, AnyScalar::new_real(-1.0))
            .unwrap()
            .norm()
            .unwrap(),
        (Some(present), None) | (None, Some(present)) => present.norm().unwrap(),
        (None, None) => panic!("neither side holds {key:?}"),
    }
}

fn assert_matches_dense(actual: &[(Projector, f64)], left: &[Patch], right: &[Patch]) {
    for (key, distance) in actual {
        let expected = dense_distance(left, right, key);
        assert!(
            expected > 1.0e-3,
            "{key:?}: the reference {expected} is trivial"
        );
        assert!(
            (distance - expected).abs() <= 1.0e-12 * expected.max(1.0),
            "{key:?}: {distance} differs from the dense reference {expected}"
        );
    }
}

fn assert_bit_identical(actual: &[(Projector, f64)], expected: &[(Projector, f64)]) {
    let bits = |distances: &[(Projector, f64)]| -> Vec<(Projector, u64)> {
        distances
            .iter()
            .map(|(key, distance)| (key.clone(), distance.to_bits()))
            .collect()
    };
    assert_eq!(bits(actual), bits(expected));
}

#[test]
fn identical_keys_give_the_distances_of_two_whole_partitions() {
    let sites = Sites::new();
    let left = sites.patches(&[0, 1, 2, 3], 10, real);
    // The order of a borrowed sequence does not matter.
    let right = sites.patches(&[2, 0, 3, 1], 50, real);

    let whole = partition(&left)
        .patch_distances(&partition(&right))
        .unwrap();
    assert_eq!(whole.len(), 4);
    assert_matches_dense(&whole, &left, &right);
    for keys in [KeySet::Identical, KeySet::Union] {
        assert_bit_identical(&distances(&left, &right, keys).unwrap(), &whole);
        assert_bit_identical(&distances_on_lanes(&left, &right, keys, 2).unwrap(), &whole);
    }
}

fn check_union_with_a_key_missing_on_each_side<T: TensorElement>(entry: fn(&mut ChaCha8Rng) -> T) {
    let sites = Sites::new();
    // Only the left side holds key 3, and only the right side holds key 0.
    let left = sites.patches(&[2, 3, 1], 100, entry);
    let right = sites.patches(&[1, 0, 2], 200, entry);

    let union = distances(&left, &right, KeySet::Union).unwrap();
    let keys: Vec<Projector> = union.iter().map(|(key, _)| key.clone()).collect();
    assert_eq!(keys, [0, 1, 2, 3].map(|coord| sites.key(coord)));
    assert_matches_dense(&union, &left, &right);
    assert_eq!(union[0].1.to_bits(), right[1].norm().unwrap().to_bits());
    assert_eq!(union[3].1.to_bits(), left[1].norm().unwrap().to_bits());

    for lane_count in [1, 2, 4] {
        let on_lanes = distances_on_lanes(&left, &right, KeySet::Union, lane_count).unwrap();
        assert_bit_identical(&on_lanes, &union);
    }
}

#[test]
fn union_counts_the_patch_that_is_present_f64() {
    check_union_with_a_key_missing_on_each_side(real);
}

#[test]
fn union_counts_the_patch_that_is_present_c64() {
    check_union_with_a_key_missing_on_each_side(complex);
}

#[test]
fn union_equals_whole_partitions_padded_with_stored_zero_patches() {
    let sites = Sites::new();
    let left = sites.patches(&[0, 1], 300, real);
    let right = sites.patches(&[1, 2], 400, real);
    let zero = |_: &mut ChaCha8Rng| 0.0_f64;
    let pad = |patches: &[Patch], coord: usize| {
        let mut padded = patches.to_vec();
        padded.push(sites.patch(coord, None, 0, zero));
        partition(&padded)
    };

    let padded = pad(&left, 2).patch_distances(&pad(&right, 0)).unwrap();
    let union = distances(&left, &right, KeySet::Union).unwrap();
    assert_eq!(union.len(), padded.len());
    for ((key, distance), (padded_key, padded_distance)) in union.iter().zip(&padded) {
        assert_eq!(key, padded_key);
        assert!((distance - padded_distance).abs() <= 1.0e-12 * padded_distance.max(1.0));
    }
}

#[test]
fn identical_names_the_first_key_that_only_one_side_holds() {
    let sites = Sites::new();
    for (left_coords, right_coords, first) in [
        (&[0, 1, 2][..], &[0, 2][..], 1),
        (&[0, 2][..], &[0, 1, 2][..], 1),
        (&[0, 2][..], &[0, 1][..], 1),
        (&[3, 0][..], &[1, 0][..], 1),
        (&[2][..], &[][..], 2),
        (&[][..], &[2][..], 2),
    ] {
        let left = sites.patches(left_coords, 500, real);
        let right = sites.patches(right_coords, 600, real);
        let serial = distances(&left, &right, KeySet::Identical);
        let on_lanes = distances_on_lanes(&left, &right, KeySet::Identical, 2);
        let whole = partition(&left).patch_distances(&partition(&right));
        for (entry, result) in [("serial", serial), ("lanes", on_lanes), ("whole", whole)] {
            assert!(
                matches!(
                    &result,
                    Err(PartitionedTreeTNError::LayoutMismatch { projector })
                        if *projector == sites.key(first)
                ),
                "{entry}, {left_coords:?} against {right_coords:?}: {result:?}"
            );
        }
    }
}

#[test]
fn identical_names_the_left_key_when_both_sides_hold_an_equally_early_one() {
    // Two site spaces that differ in index identity alone: the canonical patch
    // order, which uses logical labels, cannot tell their patches apart.
    let (ours, theirs) = (Sites::new(), Sites::new());
    let left = ours.patches(&[0, 1], 700, real);
    let right = theirs.patches(&[0, 1], 800, real);
    for (first, second, sites) in [(&left, &right, &ours), (&right, &left, &theirs)] {
        let borrowed = distances(first, second, KeySet::Identical);
        let whole = partition(first).patch_distances(&partition(second));
        for result in [borrowed, whole] {
            assert!(
                matches!(
                    &result,
                    Err(PartitionedTreeTNError::LayoutMismatch { projector })
                        if *projector == sites.key(0)
                ),
                "{result:?}"
            );
        }
    }
}

#[test]
fn empty_sides_have_no_distances_and_union_returns_the_norms_of_the_other_side() {
    let patches = Sites::new().patches(&[0, 1], 900, real);
    for keys in [KeySet::Identical, KeySet::Union] {
        assert!(distances(&[], &[], keys).unwrap().is_empty());
        assert!(distances_on_lanes(&[], &[], keys, 2).unwrap().is_empty());
    }
    let norms = partition(&patches).patch_norms().unwrap();
    assert_bit_identical(&distances(&patches, &[], KeySet::Union).unwrap(), &norms);
    assert_bit_identical(&distances(&[], &patches, KeySet::Union).unwrap(), &norms);
}

/// Assert that both executors refuse the comparison with the expected error.
fn assert_refused(
    left: &[Patch],
    right: &[Patch],
    keys: KeySet,
    expected: fn(&PartitionedTreeTNError) -> bool,
) {
    for (entry, result) in [
        ("serial", distances(left, right, keys)),
        ("lanes", distances_on_lanes(left, right, keys, 2)),
    ] {
        assert!(
            matches!(&result, Err(error) if expected(error)),
            "{entry}, {keys:?}: {result:?}"
        );
    }
}

#[test]
fn overlapping_keys_are_refused() {
    let sites = Sites::new();
    let coarse = sites.patch(0, None, 1, real);
    let same_key = sites.patch(0, None, 2, real);
    let fine = sites.patch(0, Some(1), 3, real);
    let elsewhere = [sites.patch(2, None, 4, real)];
    let is_overlap = |error: &PartitionedTreeTNError| {
        matches!(error, PartitionedTreeTNError::OverlappingProjectors)
    };

    // Within one side: the same key twice, and two overlapping keys.
    for side in [[coarse.clone(), same_key], [coarse.clone(), fine.clone()]] {
        for keys in [KeySet::Identical, KeySet::Union] {
            assert_refused(&side, &elsewhere, keys, is_overlap);
            assert_refused(&elsewhere, &side, keys, is_overlap);
        }
    }

    // Between the sides: neither patch is absent, so neither is zero.
    let (coarse, fine) = ([coarse], [fine]);
    assert_refused(&coarse, &fine, KeySet::Union, is_overlap);
    assert_refused(&fine, &coarse, KeySet::Union, is_overlap);
    assert_refused(&coarse, &fine, KeySet::Identical, |error| {
        matches!(error, PartitionedTreeTNError::LayoutMismatch { .. })
    });
}

#[test]
fn union_without_a_shared_key_still_refuses_incompatible_sides() {
    let sites = Sites::new();
    let left = sites.patches(&[0], 1, real);

    let other_dtype = sites.patches(&[1], 2, complex);
    assert_refused(&left, &other_dtype, KeySet::Union, |error| {
        matches!(error, PartitionedTreeTNError::DTypeMismatch { .. })
    });

    let other_sites = Sites::new().patches(&[1], 3, real);
    assert_refused(&left, &other_sites, KeySet::Union, |error| {
        matches!(error, PartitionedTreeTNError::SiteIndexMismatch)
    });

    let one_node = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(vec![sites.s0.clone()], vec![1.0_f64; sites.s0.dim]).unwrap()],
        vec![0usize],
    )
    .unwrap();
    let other_topology = [SubDomainTreeTN::new(one_node, sites.key(1)).unwrap()];
    assert_refused(&left, &other_topology, KeySet::Union, |error| {
        matches!(error, PartitionedTreeTNError::TopologyMismatch)
    });
}

#[test]
fn a_key_that_is_not_the_projector_of_its_patch_is_refused() {
    let sites = Sites::new();
    let patches = sites.patches(&[0], 1, real);
    let wrong_key = sites.key(1);
    for keys in [KeySet::Identical, KeySet::Union] {
        let result = patch_distances_borrowed([(&wrong_key, &patches[0])], keyed(&patches), keys);
        assert!(
            matches!(
                result,
                Err(PartitionedTreeTNError::InvalidOptions {
                    operation: "patch_distances_borrowed",
                    ..
                })
            ),
            "{keys:?}: {result:?}"
        );
    }
}
