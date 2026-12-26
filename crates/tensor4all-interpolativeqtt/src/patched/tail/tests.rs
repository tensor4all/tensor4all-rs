use super::*;
use crate::interpolation::build_refined_cores_vector;
use crate::interval::NInterval;
use num_complex::Complex64;
use std::collections::HashSet;
use tensor4all_core::IndexLike;
use tensor4all_tensorbackend::CpuBackend;

/// Trains of every length against the directly assembled refined cores.
fn matches_the_assembled_cores<T: InterpolativeScalar>(value: impl Fn(usize) -> T) {
    let mut backend = CpuBackend::with_threads(1).unwrap();
    let mut session = Session::new(backend.engine_mut());
    for (ndims, degree, components) in [(1, 3, 1), (1, 4, 3), (2, 2, 1), (2, 1, 2), (3, 1, 1)] {
        let basis = crate::get_chebyshev_grid(degree).unwrap();
        let channels = basis.len().pow(ndims as u32);
        let first_dim = components << ndims;
        let longest = if ndims == 1 { 6 } else { 3 };
        let tail = ConstantTail::build::<T>(&basis, ndims, longest - 1, &mut session).unwrap();
        assert_eq!(tail.sites.len(), longest - 1);
        for remaining in 2..=longest {
            let domain = NInterval::new(&vec![0.0; ndims], &vec![1.0; ndims]).unwrap();
            let mut next = 0;
            let cores = build_refined_cores_vector(
                &mut |_| {
                    let start = next;
                    next += components * channels;
                    Ok((start..next).map(&value).collect::<Vec<T>>())
                },
                components,
                &domain,
                remaining,
                &basis,
                |_, _| true,
            )
            .unwrap();
            let first = cores[0].data().to_vec();
            let (expected, expected_sites) = TreeTN::from_chain_cores(cores).unwrap();
            let (train, sites) = tail
                .train(first, first_dim, remaining, &mut session)
                .unwrap();
            let actual = train
                .contract_to_tensor()
                .unwrap()
                .replace_indices(&sites, &expected_sites)
                .unwrap();
            let expected = expected.contract_to_tensor().unwrap();
            let residual = expected.sub(&actual).unwrap().maxabs().unwrap();
            assert!(
                residual <= 1e-13 * expected.maxabs().unwrap(),
                "D={ndims}, p={degree}, M={components}, L={remaining}: {residual:e}"
            );
            assert_eq!(train.canonical_region(), &HashSet::from([0]));
            assert_eq!(train.canonical_form(), Some(CanonicalForm::Unitary));
            train.validate_ortho_consistency().unwrap();
            // The recorded gauge is true: node 0 carries the whole norm.
            let center = train.tensor_by_name(&0).unwrap().norm().unwrap();
            let norm = expected.norm().unwrap();
            assert!((center - norm).abs() <= 1e-13 * norm);
        }
    }
}

#[test]
fn trains_of_every_length_match_the_assembled_cores() {
    matches_the_assembled_cores(|i| (i as f64 + 0.5).sin());
    matches_the_assembled_cores(|i| Complex64::new((i as f64).cos(), (i as f64 + 0.5).sin()));
}

#[test]
fn trains_share_tail_cores_but_no_site_index() {
    let mut backend = CpuBackend::with_threads(1).unwrap();
    let mut session = Session::new(backend.engine_mut());
    let basis = crate::get_chebyshev_grid(2).unwrap();
    let tail = ConstantTail::build::<f64>(&basis, 1, 4, &mut session).unwrap();
    let mut sites = Vec::new();
    for remaining in [5, 5, 3] {
        let (_, train_sites) = tail
            .train(vec![1.0; 6], 2, remaining, &mut session)
            .unwrap();
        assert_eq!(train_sites.len(), remaining);
        sites.extend(train_sites);
    }
    let ids: HashSet<_> = sites.iter().map(|site| *site.id()).collect();
    assert_eq!(ids.len(), sites.len());
    assert!(!ids.contains(tail.site.id()));
}
