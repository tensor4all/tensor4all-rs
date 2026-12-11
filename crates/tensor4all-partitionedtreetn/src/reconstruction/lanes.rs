//! Ordered execution of reconstruction jobs on caller-owned CPU lanes.

use std::num::NonZeroUsize;
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Mutex,
};

use hataori::{map_in_lanes, Lanes, MapInError};
use hataori_tenferro::TenferroLanes;
use tensor4all_tensorbackend::explicit::Session;

use crate::{PartitionedTreeTNError, Result};

/// Multi-lane numerical results must use the same serial CPU profile on each
/// lane. A single lane retains the existing freedom to use a threaded engine.
pub(super) fn ensure_serial_cpu_lanes(
    lanes: &mut TenferroLanes,
    operation: &'static str,
) -> Result<()> {
    if lanes.lane_count() <= 1 {
        return Ok(());
    }
    let non_serial = AtomicBool::new(false);
    lanes
        .run(|_, engine, _| {
            if engine.num_threads() != 1 {
                non_serial.store(true, Ordering::Relaxed);
            }
            Ok::<(), std::convert::Infallible>(())
        })
        .map_err(|error| PartitionedTreeTNError::LaneFanOut {
            message: format!("lane executor failed during profile check: {error}"),
        })?;
    if non_serial.load(Ordering::Relaxed) {
        return Err(PartitionedTreeTNError::InvalidOptions {
            operation,
            reason: "parallel merge-refine requires serial CPU engines (num_threads() == 1) on every lane",
        });
    }
    Ok(())
}

/// Invoke one serial phase on a caller-owned lane.
pub(super) fn run_on_one_lane<Out, F>(lanes: &mut TenferroLanes, f: F) -> Result<Out>
where
    Out: Send,
    F: FnOnce(&mut Session<'_>) -> Result<Out> + Send,
{
    let f = Mutex::new(Some(f));
    let mut results = run_jobs_on_lanes(lanes, vec![()], |(), session| {
        let run = f
            .lock()
            .map_err(|_| PartitionedTreeTNError::LaneFanOut {
                message: "the single-lane callback lock was poisoned".to_string(),
            })?
            .take()
            .ok_or_else(|| PartitionedTreeTNError::LaneFanOut {
                message: "the single-lane callback was invoked more than once".to_string(),
            })?;
        run(session)
    })?;
    results
        .pop()
        .ok_or_else(|| PartitionedTreeTNError::LaneFanOut {
            message: "the single-lane callback produced no output".to_string(),
        })
}

/// Bound the number of in-flight jobs independently of the lane count while
/// retaining canonical job and error order across batches.
pub(super) fn run_bounded_jobs_on_lanes<Job, Out, F>(
    lanes: &mut TenferroLanes,
    jobs: Vec<Job>,
    limit: Option<NonZeroUsize>,
    f: F,
) -> Result<Vec<Out>>
where
    Job: Send,
    Out: Send,
    F: Fn(Job, &mut Session<'_>) -> Result<Out> + Sync,
{
    let batch_size = limit.map_or(lanes.lane_count(), NonZeroUsize::get);
    if batch_size >= lanes.lane_count() {
        return run_jobs_on_lanes(lanes, jobs, f);
    }
    let mut jobs = jobs.into_iter();
    let mut results = Vec::new();
    loop {
        let batch: Vec<_> = jobs.by_ref().take(batch_size).collect();
        if batch.is_empty() {
            break;
        }
        results.extend(run_jobs_on_lanes(lanes, batch, &f)?);
    }
    Ok(results)
}

/// Run `jobs` in parallel across `lanes`, reporting the **first** typed error
/// in canonical job order while cooperatively cancelling any job with index
/// greater than the lowest failing index observed so far.
pub(super) fn run_jobs_on_lanes<Job, Out, F>(
    lanes: &mut TenferroLanes,
    jobs: Vec<Job>,
    f: F,
) -> Result<Vec<Out>>
where
    Job: Send,
    Out: Send,
    F: Fn(Job, &mut Session<'_>) -> Result<Out> + Sync,
{
    if jobs.is_empty() {
        return Ok(Vec::new());
    }
    let n_jobs = jobs.len();
    let indexed_jobs: Vec<(usize, Job)> = jobs.into_iter().enumerate().collect();
    let first_failed = AtomicUsize::new(usize::MAX);
    let errors: Mutex<Vec<Option<PartitionedTreeTNError>>> =
        Mutex::new((0..n_jobs).map(|_| None).collect());

    let outcome = map_in_lanes(lanes, indexed_jobs, |(job_idx, job), lane| {
        tensor4all_tensorbackend::with_lane_scope(|| {
            // Cooperative cancellation: skip any job strictly after an already
            // failed canonical index, while letting earlier indices finish so the
            // first error in canonical order always wins.
            if job_idx > first_failed.load(Ordering::Relaxed) {
                return Ok::<Option<Out>, String>(None);
            }
            let mut session = Session::new(lane);
            match f(job, &mut session) {
                Ok(out) => Ok(Some(out)),
                Err(err) => {
                    first_failed.fetch_min(job_idx, Ordering::Relaxed);
                    if let Ok(mut slots) = errors.lock()
                        && let Some(slot) = slots.get_mut(job_idx)
                    {
                        *slot = Some(err);
                    }
                    Ok(None)
                }
            }
        })
    });

    let results = match outcome {
        Ok(results) => results,
        Err(MapInError::Callback(error)) => {
            return Err(PartitionedTreeTNError::LaneFanOut {
                message: format!("a lane callback failed unexpectedly: {error}"),
            });
        }
        Err(error) => {
            return Err(PartitionedTreeTNError::LaneFanOut {
                message: format!("the lane executor failed: {error}"),
            });
        }
    };

    if first_failed.load(Ordering::Relaxed) != usize::MAX {
        let first_err = errors
            .into_inner()
            .unwrap_or_default()
            .into_iter()
            .flatten()
            .next();
        return match first_err {
            Some(err) => Err(err),
            None => Err(PartitionedTreeTNError::LaneFanOut {
                message: "a lane job failed without a recorded error".to_string(),
            }),
        };
    }

    let mut collected = Vec::with_capacity(n_jobs);
    for item in results {
        let Some(value) = item else {
            return Err(PartitionedTreeTNError::LaneFanOut {
                message: "a lane job produced no output without recording an error".to_string(),
            });
        };
        collected.push(value);
    }
    Ok(collected)
}

#[cfg(test)]
mod tests;
