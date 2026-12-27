use tensor4all_core::{DynIndex, IdxTensor};

use super::*;

/// A truncation step that keeps the network and hands back a fixed spectrum.
struct FixedSpectrum {
    retained: Option<Vec<f64>>,
    discarded_norm: Option<DiscardedNorm>,
}

impl TruncateStep<IdxTensor, usize> for FixedSpectrum {
    fn truncate_step(
        &mut self,
        subtree: TreeTN<IdxTensor, usize>,
        _step: &LocalUpdateStep<usize>,
    ) -> Result<(TreeTN<IdxTensor, usize>, StepSpectrum), TreeTNOperationError> {
        let spectrum = StepSpectrum {
            retained: self.retained.clone(),
            discarded_norm: self.discarded_norm,
        };
        Ok((subtree, spectrum))
    }
}

/// Run one step over `nodes` and return its error message, or the report.
fn run_step(spectrum: FixedSpectrum, nodes: Vec<usize>) -> Result<TruncationReport<usize>, String> {
    let tensor = IdxTensor::from_dense(vec![DynIndex::new_dyn(2)], vec![1.0, 2.0]).unwrap();
    let tree = TreeTN::from_tensors(vec![tensor], vec![0]).unwrap();
    let step = LocalUpdateStep {
        nodes,
        new_center: 0,
    };
    let mut report = TruncationReport::new();
    let mut updater = ReportingUpdater {
        updater: spectrum,
        report: &mut report,
    };
    updater
        .update(tree.clone(), &step, &tree)
        .map_err(|error| error.to_string())?;
    Ok(report)
}

#[test]
fn a_step_is_recorded_with_the_norm_before_it() {
    let discarded_norm = DiscardedNorm {
        total: 3.0,
        by_max_bond_dim: 1.0,
    };
    let spectrum = FixedSpectrum {
        retained: Some(vec![4.0]),
        discarded_norm: Some(discarded_norm),
    };
    let report = run_step(spectrum, vec![0, 1]).unwrap();
    assert_eq!(report.input_norm, Some(5.0));
    assert_eq!(report.steps.len(), 1);
    assert_eq!(report.steps[0].region, [0, 1]);
    assert_eq!(report.steps[0].discarded_norm, discarded_norm);
}

/// A tensor type whose SVD does not say what it discarded cannot be reported as
/// lossless.
#[test]
fn a_missing_discarded_norm_is_an_error() {
    for retained in [None, Some(vec![1.0])] {
        let spectrum = FixedSpectrum {
            retained,
            discarded_norm: None,
        };
        let error = run_step(spectrum, vec![0, 1]).unwrap_err();
        assert!(error.contains("reports no discarded norm"), "{error}");
    }
}

#[test]
fn a_step_that_is_no_edge_is_an_error() {
    let spectrum = FixedSpectrum {
        retained: Some(vec![1.0]),
        discarded_norm: Some(DiscardedNorm::default()),
    };
    let error = run_step(spectrum, vec![0]).unwrap_err();
    assert!(error.contains("updates 2 nodes, got 1"), "{error}");
}
