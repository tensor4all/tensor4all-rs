use std::time::Instant;

use tensor4all_core::DynIndex;

use crate::partitioned_tree_tn::coverage::{
    first_uncovered_in, first_uncovered_in_counted, projector_covered_by,
    projector_covered_by_disjoint,
};
use crate::projector::Projector;

/// Build a 1D graded dyadic tiling of `d_max` binary sites:
/// - `d_max` prefixes `0^k 1` for `k = 0..d_max` (depths `1..=d_max`)
/// - plus the deepest cell `0^{d_max}` (depth `d_max`).
///
/// Total: `d_max + 1` pairwise-disjoint projectors covering the full 1D space.
fn graded_1d_axis(sites: &[DynIndex]) -> Vec<Projector> {
    let d_max = sites.len();
    let mut out = Vec::with_capacity(d_max + 1);
    for k in 0..d_max {
        let mut pairs = Vec::with_capacity(k + 1);
        for site in &sites[..k] {
            pairs.push((site.clone(), 0));
        }
        pairs.push((sites[k].clone(), 1));
        out.push(Projector::from_pairs(pairs).unwrap());
    }
    let deepest: Vec<(DynIndex, usize)> = sites.iter().map(|s| (s.clone(), 0)).collect();
    out.push(Projector::from_pairs(deepest).unwrap());
    out
}

/// Build a 1D two-sided graded dyadic tiling of `d_max` binary sites (`d_max >= 2`):
/// refines toward both `0` (on the `0...` half) and `1` (on the `1...` half).
///
/// Total: `2 * d_max` pairwise-disjoint projectors covering the full 1D space.
fn two_sided_graded_1d_axis(sites: &[DynIndex]) -> Vec<Projector> {
    let d_max = sites.len();
    assert!(d_max >= 2);
    let mut out = Vec::with_capacity(2 * d_max);
    // Left half: prefix starts with 0, then grades toward 0...0.
    for k in 1..d_max {
        let mut pairs = Vec::with_capacity(k + 1);
        for site in &sites[..k] {
            pairs.push((site.clone(), 0));
        }
        pairs.push((sites[k].clone(), 1));
        out.push(Projector::from_pairs(pairs).unwrap());
    }
    out.push(Projector::from_pairs(sites.iter().map(|s| (s.clone(), 0))).unwrap());

    // Right half: prefix starts with 1, then grades toward 1...1.
    for k in 1..d_max {
        let mut pairs = Vec::with_capacity(k + 1);
        for site in &sites[..k] {
            pairs.push((site.clone(), 1));
        }
        pairs.push((sites[k].clone(), 0));
        out.push(Projector::from_pairs(pairs).unwrap());
    }
    out.push(Projector::from_pairs(sites.iter().map(|s| (s.clone(), 1))).unwrap());
    out
}

fn cartesian_projectors(xs: &[Projector], ys: &[Projector]) -> Vec<Projector> {
    let mut out = Vec::with_capacity(xs.len() * ys.len());
    for px in xs {
        for py in ys {
            out.push(px.intersection(py).unwrap());
        }
    }
    out
}

#[test]
fn deep_2d_graded_dyadic_complete_and_partial_fast() {
    let d_max = 21;
    let x_sites: Vec<DynIndex> = (0..d_max).map(|_| DynIndex::new_dyn(2)).collect();
    let y_sites: Vec<DynIndex> = (0..d_max).map(|_| DynIndex::new_dyn(2)).collect();

    // Case 1: 22 x 22 = 484 variable-depth projectors (max depth 42).
    let tiling_484 = cartesian_projectors(&graded_1d_axis(&x_sites), &graded_1d_axis(&y_sites));
    assert_eq!(tiling_484.len(), 484);

    // Case 2: 42 x 42 = 1764 variable-depth projectors (max depth 42).
    let tiling_1764 = cartesian_projectors(
        &two_sided_graded_1d_axis(&x_sites),
        &two_sided_graded_1d_axis(&y_sites),
    );
    assert_eq!(tiling_1764.len(), 1764);

    for (label, tiling) in [("484", &tiling_484), ("1764", &tiling_1764)] {
        let t0 = Instant::now();
        let disjoint_full = projector_covered_by_disjoint(tiling);
        let dt_disjoint = t0.elapsed();
        assert!(
            disjoint_full,
            "complete {label} tiling must cover full space"
        );
        assert!(
            dt_disjoint.as_secs() < 5,
            "projector_covered_by_disjoint({label}) took {dt_disjoint:?}"
        );

        let t1 = Instant::now();
        let (general_full_witness, visits_full) =
            first_uncovered_in_counted(&Projector::new(), tiling);
        let dt_general = t1.elapsed();
        assert!(
            general_full_witness.is_none(),
            "general check on {label} must cover full space"
        );
        assert!(
            visits_full <= 2 * tiling.len(),
            "DFS visits on complete {label} tiling exceeded 2*|S|: {visits_full} > {}",
            2 * tiling.len()
        );
        assert!(
            dt_general.as_secs() < 5,
            "projector_covered_by({label}) took {dt_general:?}"
        );

        // Drop the deepest patch (last element) and verify uncovered witness.
        let partial = &tiling[..tiling.len() - 1];
        let missing = &tiling[tiling.len() - 1];

        let t2 = Instant::now();
        assert!(!projector_covered_by_disjoint(partial));
        let dt_disjoint_partial = t2.elapsed();
        assert!(
            dt_disjoint_partial.as_secs() < 5,
            "projector_covered_by_disjoint({label} partial) took {dt_disjoint_partial:?}"
        );

        let t3 = Instant::now();
        let (witness, visits_partial) = first_uncovered_in_counted(&Projector::new(), partial);
        let witness = witness.expect("partial tiling must produce an uncovered witness");
        let dt_general_partial = t3.elapsed();
        assert!(
            visits_partial <= 2 * tiling.len(),
            "DFS visits on partial {label} tiling exceeded 2*|S|: {visits_partial} > {}",
            2 * tiling.len()
        );
        assert!(
            dt_general_partial.as_secs() < 5,
            "first_uncovered_in({label} partial) took {dt_general_partial:?}"
        );
        assert!(
            partial.iter().all(|cov| !witness.is_compatible_with(cov)),
            "witness must be disjoint from every cover"
        );
        assert!(
            witness.is_subset_of(missing),
            "witness must lie inside the single omitted deep patch"
        );

        eprintln!(
            "d_max=21 ({label} projectors): disjoint_full={dt_disjoint:?}, general_full={dt_general:?} (visits={visits_full}), disjoint_partial={dt_disjoint_partial:?}, general_partial={dt_general_partial:?} (visits={visits_partial})"
        );
    }
}

#[test]
fn carry_bit_volume_sum_handles_depth_above_128() {
    let depth = 200;
    let sites: Vec<DynIndex> = (0..depth).map(|_| DynIndex::new_dyn(2)).collect();
    let tiling = graded_1d_axis(&sites);
    assert_eq!(tiling.len(), depth + 1);
    assert!(projector_covered_by_disjoint(&tiling));
    assert!(projector_covered_by(&Projector::new(), &tiling));

    let partial = &tiling[..tiling.len() - 1];
    assert!(!projector_covered_by_disjoint(partial));
    let witness = first_uncovered_in(&Projector::new(), partial).unwrap();
    assert_eq!(witness, tiling[tiling.len() - 1]);
}

#[test]
fn edge_cases_empty_trivial_dim1_and_mixed_dims() {
    let s1 = DynIndex::new_dyn(1);
    let s2 = DynIndex::new_dyn(2);
    let s3 = DynIndex::new_dyn(3);

    // Empty covers
    assert!(!projector_covered_by(&Projector::new(), &[]));
    assert!(!projector_covered_by_disjoint(&[]));
    assert_eq!(
        first_uncovered_in(&Projector::new(), &[]),
        Some(Projector::new())
    );

    // Full-space empty projector in covers
    assert!(projector_covered_by(&Projector::new(), &[Projector::new()]));
    assert!(projector_covered_by_disjoint(&[Projector::new()]));

    // dim == 1 covers full space on its own
    let p_dim1 = Projector::from_pairs([(s1.clone(), 0)]).unwrap();
    assert!(projector_covered_by(
        &Projector::new(),
        std::slice::from_ref(&p_dim1)
    ));
    assert!(projector_covered_by_disjoint(std::slice::from_ref(&p_dim1)));

    // dim == 1 mixed with dim == 2
    let p0 = Projector::from_pairs([(s1.clone(), 0), (s2.clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(s1.clone(), 0), (s2.clone(), 1)]).unwrap();
    assert!(projector_covered_by_disjoint(&[p0.clone(), p1.clone()]));
    assert!(!projector_covered_by_disjoint(std::slice::from_ref(&p0)));

    // dim == 3 (ternary) full and partial
    let t0 = Projector::from_pairs([(s3.clone(), 0)]).unwrap();
    let t1 = Projector::from_pairs([(s3.clone(), 1)]).unwrap();
    let t2 = Projector::from_pairs([(s3.clone(), 2)]).unwrap();
    assert!(projector_covered_by_disjoint(&[
        t0.clone(),
        t1.clone(),
        t2.clone()
    ]));
    assert!(!projector_covered_by_disjoint(&[t0.clone(), t2.clone()]));
    assert_eq!(first_uncovered_in(&Projector::new(), &[t0, t2]), Some(t1));
}

#[test]
fn overlapping_covers_and_nonempty_target() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(3);

    // Overlapping covers that cover the whole space:
    // {s0=0}, {s1=0}, {s0=1, s1=1}, {s0=1, s1=2}
    let c0 = Projector::from_pairs([(s0.clone(), 0)]).unwrap();
    let c1 = Projector::from_pairs([(s1.clone(), 0)]).unwrap();
    let c2 = Projector::from_pairs([(s0.clone(), 1), (s1.clone(), 1)]).unwrap();
    let c3 = Projector::from_pairs([(s0.clone(), 1), (s1.clone(), 2)]).unwrap();

    assert!(projector_covered_by(
        &Projector::new(),
        &[c0.clone(), c1.clone(), c2.clone(), c3.clone()]
    ));

    // Drop c2 -> only (s0=1, s1=1) is uncovered.
    let partial = [c0.clone(), c1.clone(), c3.clone()];
    let witness = first_uncovered_in(&Projector::new(), &partial).unwrap();
    assert_eq!(witness, c2);

    // Non-empty target {s0=1} is covered by [c1, c2, c3] even though c0 is disjoint.
    let target = Projector::from_pairs([(s0.clone(), 1)]).unwrap();
    assert!(projector_covered_by(
        &target,
        &[c0.clone(), c1.clone(), c2.clone(), c3.clone()]
    ));
    let w_target = first_uncovered_in(&target, &[c0, c1, c3]).unwrap();
    assert!(w_target.is_subset_of(&target));
    assert_eq!(w_target, c2);
}
