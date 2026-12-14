use super::*;
use tensor4all_tensorbackend::default_cpu_execution_context;

fn diagonal_chain(small: f64) -> [ColMajorArray<f64>; 2] {
    let identity = ColMajorArray::new(vec![1.0, 0.0, 0.0, 1.0], vec![1, 2, 2]).unwrap();
    let diagonal = ColMajorArray::new(vec![3.0, 0.0, 0.0, small], vec![2, 2, 1]).unwrap();
    [identity, diagonal]
}

#[test]
fn lu_compression_preserves_thresholds_and_rank_cap() {
    // Holding the global context catches any fallback from the caller's session.
    let context = default_cpu_execution_context();
    for (small, tolerance, max_bond_dim, normalize_error, rank) in [
        (1.0, 0.5, None, true, 1),
        (1.0, 0.5, None, false, 2),
        (1.0, 0.5, Some(1), false, 1),
        (1e-15, 0.0, None, true, 1),
        (1e-15, 0.0, None, false, 1),
    ] {
        for factorization in [ChainLuFactorization::RrLu, ChainLuFactorization::Luci] {
            let options = ChainLuOptions {
                tolerance,
                max_bond_dim,
                normalize_error,
                factorization,
            };
            let mut global = diagonal_chain(small);
            compress_chain_lu_mut(&mut global, &options).unwrap();
            let mut on_session = diagonal_chain(small);
            context
                .with_concrete_session(|session| {
                    compress_chain_lu_on_session(session, &mut on_session, &options)
                })
                .unwrap()
                .unwrap();
            assert_eq!(global, on_session, "{options:?}");

            let cores = global;
            assert_eq!(cores[0].shape(), &[1, 2, rank], "{options:?}");
            assert_eq!(cores[1].shape(), &[rank, 2, 1], "{options:?}");
            let left = Matrix::from_col_major_vec(2, rank, cores[0].data().to_vec());
            let right = Matrix::from_col_major_vec(rank, 2, cores[1].data().to_vec());
            let product = mat_mul(&left, &right).unwrap();
            let retained = if rank == 2 { small } else { 0.0 };
            assert_eq!(
                product.as_col_major_slice(),
                &[3.0, 0.0, 0.0, retained],
                "{options:?}"
            );
        }
    }
}

#[test]
fn lu_compression_rejects_invalid_options_before_touching_cores() {
    for (tolerance, max_bond_dim, message) in [
        (-1e-8, None, "finite and nonnegative, got -0.00000001"),
        (f64::NAN, None, "finite and nonnegative, got NaN"),
        (f64::INFINITY, None, "finite and nonnegative, got inf"),
        (0.0, Some(0), "max_bond_dim must be positive"),
    ] {
        let options = ChainLuOptions {
            tolerance,
            max_bond_dim,
            ..ChainLuOptions::default()
        };
        let mut cores = diagonal_chain(1.0);
        let error = compress_chain_lu_mut(&mut cores, &options).unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
        assert_eq!(cores, diagonal_chain(1.0));
    }
}

#[test]
fn chain_validation_checks_shape_before_sweeping() {
    let invalid = ColMajorArray::new(vec![1.0_f64], vec![1, 1]).unwrap();
    assert!(matches!(
        compress_chain_lu_mut(&mut [invalid], &ChainLuOptions::default()),
        Err(ChainCompressionError::CoreRank { site: 0, rank: 2 })
    ));

    let left = ColMajorArray::new(vec![1.0_f64; 2], vec![1, 1, 2]).unwrap();
    let right = ColMajorArray::new(vec![1.0_f64], vec![1, 1, 1]).unwrap();
    let mut cores = [left, right];
    let before = cores.clone();
    assert!(matches!(
        compress_chain_lu_mut(&mut cores, &ChainLuOptions::default()),
        Err(ChainCompressionError::BondMismatch { site: 0, .. })
    ));
    assert_eq!(cores, before);
}

#[test]
fn unfolds_and_repacks_in_row_major_fused_order() {
    let data: Vec<_> = (0..12).collect();
    let left = swap_blocks(&data, 1, 2, 3).unwrap();
    assert_eq!(left, [0, 2, 4, 1, 3, 5, 6, 8, 10, 7, 9, 11]);
    assert_eq!(swap_blocks(&left, 1, 3, 2).unwrap(), data);
    let right = swap_blocks(&data, 2, 3, 2).unwrap();
    assert_eq!(right, [0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11]);
    assert_eq!(swap_blocks(&right, 2, 2, 3).unwrap(), data);
}

#[test]
fn unfolding_rejects_a_partial_block() {
    let data: Vec<_> = (0..13).collect();
    let error = swap_blocks(&data, 1, 2, 3).unwrap_err();
    assert!(matches!(
        error,
        ChainCompressionError::BufferLength { len: 13, block: 6 }
    ));
    assert!(error
        .to_string()
        .contains("length 13 is not a whole number of 6-element blocks"));
    // A size-one axis leaves the order unchanged but still checks the length.
    assert!(swap_blocks(&data, 2, 1, 3).is_err());
    assert!(swap_blocks(&data, 1, 0, 3).is_err());
}

#[test]
fn rejects_inconsistent_factors_before_multiplication() {
    let core = ColMajorArray::new(vec![1.0_f64], vec![1, 1, 1]).unwrap();
    let mut cores = [core.clone(), core];
    let result = compress_chain_cores_mut(
        &mut cores,
        &mut (),
        |(), _, _| Ok((Matrix::zeros(1, 1), Matrix::zeros(2, 1))),
        |(), _, _| panic!("inconsistent factors must be rejected before matrix multiplication"),
    );
    assert!(matches!(
        result,
        Err(ChainCompressionError::Factorization(
            MatrixCIError::DimensionMismatch {
                expected_rows: 1,
                actual_rows: 2,
                ..
            }
        ))
    ));
    assert!(cores.iter().all(|core| core.data() == [1.0]));
}

/// Owned copy of one observed step: (site, forward, old pair, new pair).
type RecordedStep = (
    usize,
    bool,
    [ColMajorArray<f64>; 2],
    [ColMajorArray<f64>; 2],
);

fn record(step: ChainSweepStep<'_, f64>) -> RecordedStep {
    let owned = |view: ColMajorArrayRef<'_, f64>| {
        ColMajorArray::new(view.data().to_vec(), view.shape().to_vec()).unwrap()
    };
    (
        step.site,
        step.forward,
        [owned(step.old_left), owned(step.old_right)],
        [owned(step.new_left), owned(step.new_right)],
    )
}

fn four_site_chain() -> Vec<ColMajorArray<f64>> {
    // Bonds 3, 3, 3 with a rank deficiency, so both sweeps change shapes.
    let dims = [(1, 3), (3, 3), (3, 3), (3, 1)];
    dims.iter()
        .enumerate()
        .map(|(site, &(left, right))| {
            let len = left * 2 * right;
            let data = (0..len)
                .map(|i| ((i * 7 + site * 3) % 5) as f64 - 2.0 + 0.25 * (i % 2) as f64)
                .collect();
            ColMajorArray::new(data, vec![left, 2, right]).unwrap()
        })
        .collect()
}

#[test]
fn observed_steps_form_a_path_from_the_input_to_the_result() {
    let input = four_site_chain();
    let options = ChainLuOptions::default();
    let mut cores = input.clone();
    let mut steps = Vec::new();
    compress_chain_lu_observed(&mut cores, &options, |step| steps.push(record(step))).unwrap();

    let mut plain = input.clone();
    compress_chain_lu_mut(&mut plain, &options).unwrap();
    assert_eq!(cores, plain);

    // Forward over bonds 0, 1, 2, then backward over 2, 1, 0.
    let order: Vec<_> = steps
        .iter()
        .map(|(site, forward, _, _)| (*site, *forward))
        .collect();
    assert_eq!(
        order,
        vec![
            (0, true),
            (1, true),
            (2, true),
            (2, false),
            (1, false),
            (0, false)
        ]
    );
    // Replaying the reported new cores from the input reproduces each step's
    // old cores and finally the compressed chain.
    let mut replay = input;
    for (site, _, old, new) in steps {
        assert_eq!(replay[site], old[0]);
        assert_eq!(replay[site + 1], old[1]);
        let [left, right] = new;
        replay[site] = left;
        replay[site + 1] = right;
    }
    assert_eq!(replay, cores);
}

#[test]
fn observed_session_steps_match_the_global_steps() {
    let context = default_cpu_execution_context();
    let options = ChainLuOptions::default();
    let mut global = four_site_chain();
    let mut global_steps = Vec::new();
    compress_chain_lu_observed(&mut global, &options, |step| {
        global_steps.push(record(step))
    })
    .unwrap();
    let mut on_session = four_site_chain();
    let mut session_steps = Vec::new();
    context
        .with_concrete_session(|session| {
            compress_chain_lu_on_session_observed(session, &mut on_session, &options, |step| {
                session_steps.push(record(step))
            })
        })
        .unwrap()
        .unwrap();
    assert_eq!(global, on_session);
    assert_eq!(global_steps, session_steps);
}

#[derive(Debug)]
enum ProbeError {
    Chain(
        #[expect(dead_code, reason = "shown only by Debug when a test fails")]
        ChainCompressionError,
    ),
    Unviewable,
}

impl From<ChainCompressionError> for ProbeError {
    fn from(error: ChainCompressionError) -> Self {
        Self::Chain(error)
    }
}

thread_local! {
    static REBUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A core the adapter can rebuild in a format it cannot borrow: every core
/// rebuilt after the first two returns a view error.
#[derive(Debug)]
struct LateUnviewable {
    core: ColMajorArray<f64>,
    viewable: bool,
}

impl ChainCore<f64> for LateUnviewable {
    type Error = ProbeError;

    fn view(&self) -> Result<ColMajorArrayRef<'_, f64>, Self::Error> {
        if self.viewable {
            Ok(self.core.as_ref())
        } else {
            Err(ProbeError::Unviewable)
        }
    }

    fn from_col_major(shape: [usize; 3], data: Vec<f64>) -> Result<Self, Self::Error> {
        let rebuilt = REBUILDS.with(|count| count.replace(count.get() + 1));
        Ok(Self {
            core: <ColMajorArray<f64> as ChainCore<f64>>::from_col_major(shape, data)?,
            viewable: rebuilt < 2,
        })
    }
}

fn late_unviewable_chain() -> Vec<LateUnviewable> {
    REBUILDS.with(|count| count.set(0));
    diagonal_chain(0.5)
        .into_iter()
        .map(|core| LateUnviewable {
            core,
            viewable: true,
        })
        .collect()
}

/// #1777 review: the plain sweeps must not read the replacement cores. On a
/// two-core chain the backward step's two cores (rebuilds 2 and 3) are never
/// read again, so the plain sweeps succeed although the adapter cannot view
/// them; only an observer needs to see them.
#[test]
fn plain_sweeps_never_view_the_replacement_cores() {
    let options = ChainLuOptions::default();
    let mut expected = diagonal_chain(0.5);
    compress_chain_lu_mut(&mut expected, &options).unwrap();

    let mut plain = late_unviewable_chain();
    compress_chain_lu_mut(&mut plain, &options).unwrap();
    let plain: Vec<_> = plain.into_iter().map(|core| core.core).collect();
    assert_eq!(plain, expected);

    let context = default_cpu_execution_context();
    let mut on_session = late_unviewable_chain();
    context
        .with_concrete_session(|session| {
            compress_chain_lu_on_session(session, &mut on_session, &options)
        })
        .unwrap()
        .unwrap();
    let on_session: Vec<_> = on_session.into_iter().map(|core| core.core).collect();
    assert_eq!(on_session, expected);

    // The observer does read them, and the step then stores nothing.
    let mut observed = late_unviewable_chain();
    let mut steps = 0;
    let error = compress_chain_lu_observed(&mut observed, &options, |_| steps += 1).unwrap_err();
    assert!(matches!(error, ProbeError::Unviewable), "{error:?}");
    assert_eq!(steps, 1);
    assert!(observed.iter().all(|core| core.viewable));
}
