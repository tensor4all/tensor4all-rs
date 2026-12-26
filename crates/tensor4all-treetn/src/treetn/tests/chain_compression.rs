//! `compress_chain_on_session` against the full-rank-then-`index_select` path it replaced.
//!
//! The reference below is the previous implementation, kept verbatim: it
//! materializes the full-rank factors and then copies the retained bond
//! positions with `index_select_on_session`. The production path decides the
//! rank from the same singular values before materializing, so the cores must
//! agree bit for bit.

use super::super::TreeTN;
use crate::CanonicalForm;
use anyhow::Context;
use num_complex::Complex64;
use tensor4all_core::{
    factorize_full_rank_on_session, index_select_on_session, Canonical, ColMajorArray, DynIndex,
    FactorizeAlg, IdxTensor, TensorElement,
};
use tensor4all_tensorbackend::{explicit::Session, CpuBackend, StorageScalar};

/// The previous `compress_chain_on_session` body, apart from input validation.
fn reference_compress(
    mut tree: TreeTN<IdxTensor, usize>,
    tolerance: f64,
    max_bond_dim: Option<usize>,
    session: &mut Session<'_>,
) -> TreeTN<IdxTensor, usize> {
    let count = tree.node_count();
    let nodes: Vec<_> = (0..count)
        .map(|position| tree.node_index(&position).unwrap())
        .collect();
    let operation = "reference_compress";
    tree.canonicalize_impl_on_session(
        [nodes.len() - 1],
        CanonicalForm::Unitary,
        operation,
        session,
    )
    .unwrap();

    for edge in nodes.windows(2).rev() {
        tree.sweep_edge_with_on_session(
            edge[1],
            edge[0],
            FactorizeAlg::SVD,
            operation,
            session,
            |session, tensor, left| {
                let mut factors = factorize_full_rank_on_session(
                    session,
                    tensor,
                    left,
                    FactorizeAlg::SVD,
                    Canonical::Left,
                )?;
                if tolerance == 0.0 && max_bond_dim.is_none() {
                    return Ok(factors);
                }
                let values = factors
                    .singular_values
                    .as_mut()
                    .context("missing SVD spectrum")?;
                let largest = values.first().copied().context("empty SVD spectrum")?;
                let threshold = tolerance * largest;
                let rank = values
                    .iter()
                    .take(max_bond_dim.unwrap_or(values.len()))
                    .take_while(|&&value| value >= threshold)
                    .count()
                    .max(1);
                if rank < factors.rank {
                    let bond = DynIndex::new_bond(rank)?;
                    let kept: Vec<_> = (0..rank).collect();
                    factors.left = index_select_on_session(
                        session,
                        &factors.left,
                        &factors.bond_index,
                        bond.clone(),
                        &kept,
                    )?;
                    factors.right = index_select_on_session(
                        session,
                        &factors.right,
                        &factors.bond_index,
                        bond.clone(),
                        &kept,
                    )?;
                    factors.bond_index = bond;
                    factors.rank = rank;
                    values.truncate(rank);
                }
                Ok(factors)
            },
        )
        .unwrap();
    }
    tree.set_canonical_region([0]).unwrap();
    tree
}

/// Scalars whose IEEE bit patterns can be compared exactly.
trait Bits: Copy {
    fn sample(a: f64, b: f64) -> Self;
    fn bits(self) -> Vec<u64>;
}

impl Bits for f64 {
    fn sample(a: f64, _b: f64) -> Self {
        a
    }
    fn bits(self) -> Vec<u64> {
        vec![self.to_bits()]
    }
}

impl Bits for Complex64 {
    fn sample(a: f64, b: f64) -> Self {
        Complex64::new(a, b)
    }
    fn bits(self) -> Vec<u64> {
        vec![self.re.to_bits(), self.im.to_bits()]
    }
}

/// Deterministic pseudo-random chain with a geometrically decaying bond
/// spectrum, so that relative tolerances truncate.
fn decaying_chain<T: TensorElement + Bits>(
    length: usize,
    site_dim: usize,
    bond_dim: usize,
) -> (TreeTN<IdxTensor, usize>, Vec<DynIndex>) {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    };
    let cores: Vec<_> = (0..length)
        .map(|position| {
            let left = if position == 0 { 1 } else { bond_dim };
            let right = if position + 1 == length { 1 } else { bond_dim };
            let mut data = Vec::with_capacity(left * site_dim * right);
            for r in 0..right {
                let scale = 0.35_f64.powi(r as i32);
                for _site in 0..site_dim {
                    for _l in 0..left {
                        data.push(T::sample(next() * scale, next() * scale));
                    }
                }
            }
            ColMajorArray::new(data, vec![left, site_dim, right]).unwrap()
        })
        .collect();
    TreeTN::from_chain_cores(cores).unwrap()
}

fn assert_bit_identical_to_reference<T: TensorElement + StorageScalar + Bits>(
    tolerance: f64,
    max_bond_dim: Option<usize>,
) -> Vec<Vec<usize>> {
    let (tree, sites) = decaying_chain::<T>(5, 3, 6);
    let mut backend = CpuBackend::with_threads(1).unwrap();
    let expected = {
        let mut session = Session::new(backend.engine_mut());
        reference_compress(tree.clone(), tolerance, max_bond_dim, &mut session)
    };
    let actual = {
        let mut session = Session::new(backend.engine_mut());
        tree.compress_chain_on_session(tolerance, max_bond_dim, &mut session)
            .unwrap()
    };

    let expected_cores = expected.chain_cores::<T>(&sites).unwrap();
    let actual_cores = actual.chain_cores::<T>(&sites).unwrap();
    assert_eq!(expected_cores.len(), actual_cores.len());
    for (position, (want, got)) in expected_cores.iter().zip(&actual_cores).enumerate() {
        assert_eq!(
            want.shape(),
            got.shape(),
            "core {position} shape (tolerance {tolerance:e}, cap {max_bond_dim:?})"
        );
        let want_bits: Vec<_> = want.data().iter().flat_map(|v| v.bits()).collect();
        let got_bits: Vec<_> = got.data().iter().flat_map(|v| v.bits()).collect();
        assert_eq!(
            want_bits, got_bits,
            "core {position} values (tolerance {tolerance:e}, cap {max_bond_dim:?})"
        );

        // Same stored index order (dimensions), site index identity included.
        let node = |tree: &TreeTN<IdxTensor, usize>| {
            tree.tensor(tree.node_index(&position).unwrap())
                .unwrap()
                .indices()
                .to_vec()
        };
        let (want_indices, got_indices) = (node(&expected), node(&actual));
        let dims = |indices: &[DynIndex]| -> Vec<usize> {
            use tensor4all_core::IndexLike;
            indices.iter().map(IndexLike::dim).collect()
        };
        assert_eq!(dims(&want_indices), dims(&got_indices), "core {position}");
        assert!(got_indices.contains(&sites[position]));
        assert!(want_indices.contains(&sites[position]));
    }
    assert_eq!(expected.canonical_form(), actual.canonical_form());
    assert_eq!(expected.canonical_region(), actual.canonical_region());
    expected_cores
        .iter()
        .map(|core| core.shape().to_vec())
        .collect()
}

fn all_cases<T: TensorElement + StorageScalar + Bits>() {
    let full = assert_bit_identical_to_reference::<T>(0.0, None);
    // Tolerances that truncate, a cap, both together, a cap above the full width.
    let truncated = [
        assert_bit_identical_to_reference::<T>(1e-2, None),
        assert_bit_identical_to_reference::<T>(1e-6, None),
        assert_bit_identical_to_reference::<T>(0.0, Some(2)),
        assert_bit_identical_to_reference::<T>(1e-3, Some(4)),
    ];
    assert_bit_identical_to_reference::<T>(0.0, Some(100));
    assert_bit_identical_to_reference::<T>(0.5, Some(1));
    assert!(
        truncated.iter().any(|shapes| shapes != &full),
        "at least one case must actually truncate a bond"
    );
    // A cap of two is binding on every inner bond of the 5-site chain.
    assert!(truncated[2]
        .iter()
        .all(|shape| shape[0] <= 2 && shape[2] <= 2));
}

#[test]
fn compression_cores_are_bit_identical_to_the_index_select_path_f64() {
    all_cases::<f64>();
}

#[test]
fn compression_cores_are_bit_identical_to_the_index_select_path_c64() {
    all_cases::<Complex64>();
}

/// Compress a chain whose center is already on node 0 and compare with the
/// QR route on the same tensor.
fn assert_first_center_route<T: TensorElement + StorageScalar + Bits>(
    conj_mul: impl Fn(T, T) -> Complex64,
) {
    let (tree, sites) = decaying_chain::<T>(5, 3, 6);
    let exact = tree.contract_to_tensor().unwrap();
    let norm = exact.norm().unwrap();
    let bonds = (sites.len() - 1) as f64;
    let mut backend = CpuBackend::with_threads(1).unwrap();
    let mut session = Session::new(backend.engine_mut());
    let mut centered = tree.clone();
    centered
        .canonicalize_impl_on_session([0], CanonicalForm::Unitary, "test", &mut session)
        .unwrap();
    for (tolerance, cap) in [
        (0.0, None),
        (1e-2, None),
        (1e-6, None),
        (0.0, Some(2)),
        (1e-3, Some(4)),
        (0.5, Some(1)),
    ] {
        let mut run = |tree: &TreeTN<IdxTensor, usize>| {
            tree.clone()
                .compress_chain_on_session(tolerance, cap, &mut session)
                .unwrap()
        };
        let (backward, forward) = (run(&tree), run(&centered));
        let label = format!("tolerance {tolerance:e}, cap {cap:?}");
        assert_eq!(backward.canonical_region(), &[0].into(), "{label}");
        assert_eq!(forward.canonical_region(), &[4].into(), "{label}");
        assert_eq!(forward.canonical_form(), Some(CanonicalForm::Unitary));
        forward.validate_ortho_consistency().unwrap();

        let cores = forward.chain_cores::<T>(&sites).unwrap();
        for (core, reference) in cores.iter().zip(backward.chain_cores::<T>(&sites).unwrap()) {
            assert_eq!(core.shape(), reference.shape(), "{label}");
        }
        // Each bond of `backward` has the same rank, so its error is at least
        // the best error of every single cut; a sweep loses at most their sum.
        let error = |tree: &TreeTN<IdxTensor, usize>| {
            let approximation = tree.contract_to_tensor().unwrap();
            exact.sub(&approximation).unwrap().norm().unwrap()
        };
        let (got, reference) = (error(&forward), error(&backward));
        assert!(
            got <= bonds.sqrt() * reference + 1e-12 * norm,
            "{label}: {got:e} against {reference:e}"
        );
        // All cores before the center are isometries from their right bond.
        for (position, core) in cores[..4].iter().enumerate() {
            let columns: Vec<_> = core
                .data()
                .chunks_exact(core.shape()[0] * core.shape()[1])
                .collect();
            for (i, a) in columns.iter().enumerate() {
                for (j, b) in columns.iter().enumerate() {
                    let overlap: Complex64 = a.iter().zip(*b).map(|(&x, &y)| conj_mul(x, y)).sum();
                    let deviation = (overlap - f64::from(u8::from(i == j))).norm();
                    assert!(deviation < 1e-12, "{label}: core {position}, {deviation:e}");
                }
            }
        }
    }
}

#[test]
fn a_center_on_the_first_node_is_moved_to_the_last_f64() {
    assert_first_center_route::<f64>(|x, y| Complex64::new(x * y, 0.0));
}

#[test]
fn a_center_on_the_first_node_is_moved_to_the_last_c64() {
    assert_first_center_route::<Complex64>(|x, y| x.conj() * y);
}

#[test]
fn incomplete_gauge_records_take_the_full_sweep() {
    // The tensors are not canonical, so every incomplete record must be ignored.
    let (tree, sites) = decaying_chain::<f64>(4, 3, 5);
    let recorded = |region: &[usize], form, towards: &dyn Fn(usize) -> Option<usize>| {
        let mut tree = tree.clone();
        for left in 0..3 {
            let edge = tree.edge_between(&left, &(left + 1)).unwrap();
            tree.set_edge_ortho_towards(edge, towards(left)).unwrap();
        }
        tree.set_canonical_region(region.iter().copied()).unwrap();
        tree.set_canonical_form(form);
        tree
    };
    let unitary = Some(CanonicalForm::Unitary);
    let mut backend = CpuBackend::with_threads(1).unwrap();
    let mut session = Session::new(backend.engine_mut());
    let mut compress = |tree: TreeTN<IdxTensor, usize>| {
        let tree = tree
            .compress_chain_on_session(1e-3, None, &mut session)
            .unwrap();
        assert_eq!(tree.canonical_region(), &[0].into());
        tree.chain_cores::<f64>(&sites).unwrap()
    };
    let expected = compress(tree.clone());
    for (case, incomplete) in [
        ("no form", recorded(&[0], None, &Some)),
        ("LU form", recorded(&[0], Some(CanonicalForm::LU), &Some)),
        ("no region", recorded(&[], unitary, &Some)),
        ("other center", recorded(&[3], unitary, &Some)),
        ("wide region", recorded(&[0, 1], unitary, &Some)),
        (
            "missing direction",
            recorded(&[0], unitary, &|left| (left != 1).then_some(left)),
        ),
        (
            "reversed direction",
            recorded(&[0], unitary, &|left| {
                Some(if left == 2 { 3 } else { left })
            }),
        ),
    ] {
        assert_eq!(compress(incomplete), expected, "{case}");
    }
}
