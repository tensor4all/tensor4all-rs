//! The unpatched reference of the 2D round trip (tensor4all-meta#194): G(k) as
//! one QTT, transformed forward and back by adaptive SRC. It uses the grid,
//! the input tolerance, the site order and the dense error checks of Method C.
use super::method_c::{idft, model_grid};
use super::*;
use tensor4all_quanticstransform::{
    quantics_fourier_operator_along_axis, quantics_fourier_operator_multiaxis, AxisBit,
};
use tensor4all_tensorbackend::explicit::take_step_seconds;
use tensor4all_treetn::{
    apply_linear_operator_to_indices_on_session, contraction::SrcOptions, LinearOperator, TreeTN,
    TruncationOptions,
};

pub(super) type Train = TreeTN<IdxTensor, usize>;

const SRC_CAP: usize = 4096;

/// Probes before the first stopping test, for absolute tolerances:
/// `SRC_MIN_PROBES`, or 30.
fn min_probes() -> Result<usize> {
    Ok(match std::env::var("SRC_MIN_PROBES") {
        Ok(probes) => probes.parse()?,
        Err(_) => 30,
    })
}

/// Sizes of a train with site dimension 2.
fn sizes(train: &Train) -> Value {
    let mut bonds = vec![1usize];
    bonds.extend(train.link_dims());
    bonds.push(1);
    let params: usize = bonds.windows(2).map(|b| 2 * b[0] * b[1]).sum();
    json!({"max_bond": bonds.iter().max(), "params": params})
}

fn dense(
    train: &Train,
    sites: &[DynIndex],
    weight: impl Fn(usize) -> usize,
) -> Result<Vec<Complex64>> {
    let whole = SubDomainTreeTN::from_treetn(train.clone())?;
    dense_values(&PartitionedTreeTN::from_subdomain(whole)?, sites, weight)
}

/// How a transform is applied.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// All axes at once, by the product operator, with tolerances relative to
    /// the largest singular value of every bond.
    Joint,
    /// As `Joint`, with the absolute budgets of the modes below.
    Total,
    /// One axis after the other.
    Axes,
    /// As `Axes`, with the top output bit of every axis fixed: `2^dims`
    /// independent parts, each from the whole input.
    Split,
}

/// One operator between two sets of site indices.
pub(super) struct Step {
    operator: LinearOperator<IdxTensor, usize>,
    inputs: Vec<(DynIndex, DynIndex)>,
    outputs: Vec<(DynIndex, DynIndex)>,
}

/// Sketch settings of SRC with absolute tolerances.
#[derive(Clone, Copy)]
pub(super) struct SrcSettings {
    /// Columns that one expansion of the sketch adds.
    pub increment: usize,
    /// Probes before the first stopping test. Two, the default, can miss a
    /// localized function altogether; its small sketch then passes at once.
    pub probes: usize,
    pub seed: u64,
}

impl Step {
    pub(super) fn new(
        operator: LinearOperator<IdxTensor, usize>,
        from: &[DynIndex],
        to: &[DynIndex],
    ) -> Result<Self> {
        let (mut inputs, mut outputs) = (Vec::new(), Vec::new());
        for node in 0..from.len() {
            let input = operator.get_input_mapping(&node).context("input mapping")?;
            let output = operator
                .get_output_mapping(&node)
                .context("output mapping")?;
            inputs.push((input.true_index.clone(), from[node].clone()));
            outputs.push((output.true_index.clone(), to[node].clone()));
        }
        Ok(Self {
            operator,
            inputs,
            outputs,
        })
    }

    /// The site indices of the result, in chain order.
    pub(super) fn output_sites(&self) -> Vec<DynIndex> {
        self.outputs.iter().map(|(_, site)| site.clone()).collect()
    }

    pub(super) fn bond(&self) -> Option<usize> {
        self.operator.mpo().link_dims().into_iter().max()
    }

    /// SRC, then one SVD sweep if `sweep` is given. With `absolute` settings, both
    /// tolerances are absolute 2-norm errors of the whole result, spread over
    /// its bonds in quadrature. Returns the seconds of both steps and the
    /// squared norm between them.
    pub(super) fn apply(
        &self,
        state: &Train,
        tolerance: f64,
        sweep: Option<f64>,
        absolute: Option<SrcSettings>,
        context: &CpuExecutionContext,
    ) -> Result<(Train, [f64; 3])> {
        let share = (state.node_count() as f64 - 1.0).sqrt().recip();
        let mut src = if absolute.is_some() {
            SrcOptions::adaptive(0.0, SRC_CAP).with_atol(tolerance * share)
        } else {
            SrcOptions::adaptive(tolerance, SRC_CAP)
        }
        .with_final_svd(false);
        // SRC_INCREMENT sets how many columns one expansion of the sketch adds.
        if let Ok(columns) = std::env::var("SRC_INCREMENT") {
            src.rank_increment = columns.parse()?;
        }
        if let Some(settings) = absolute {
            src.min_rank = settings.probes;
            src.rank_increment = settings.increment;
            src.seed = settings.seed;
        }
        if let Ok(seed) = std::env::var("SRC_SEED") {
            src.seed = seed.parse()?;
        }
        let mut options = ApplyOptions::src()
            .with_src_options(src)
            .with_max_bond_dim(SRC_CAP);
        if absolute.is_none() {
            options = options.with_svd_policy(SvdTruncationPolicy::new(tolerance));
        }
        context.with_session(|exec| -> Result<_> {
            let mut session = Session::new(exec);
            let begin = Instant::now();
            let mut image = apply_linear_operator_to_indices_on_session(
                &self.operator,
                state,
                &self.inputs,
                &self.outputs,
                options,
                &mut session,
            )?;
            let src = begin.elapsed().as_secs_f64();
            let norm2 = image.clone().norm_squared_on_session(&mut session)?;
            tensor4all_tensorbackend::explicit::mark_step("norm check");
            let begin = Instant::now();
            match sweep {
                Some(tolerance) if absolute.is_some() => {
                    let policy = SvdTruncationPolicy::new((tolerance * share).powi(2))
                        .with_absolute()
                        .with_squared_values()
                        .with_discarded_tail_sum();
                    let options = TruncationOptions::default().with_svd_policy(policy);
                    image = image.truncate_on_session([0], options, &mut session)?;
                }
                Some(tolerance) => {
                    image = image.compress_chain_on_session(tolerance, None, &mut session)?;
                }
                None => {}
            }
            Ok((image, [src, begin.elapsed().as_secs_f64(), norm2]))
        })?
    }
}

/// The steps of one transform. Every step lists its variants: one, or with
/// [`Mode::Split`] one per value of the top output bit of its axis.
struct Transform {
    steps: Vec<Vec<Step>>,
    mode: Mode,
}

impl Transform {
    /// The transform that reads `from` and writes `to`. The forward input has
    /// its most significant bit first; both directions reverse the order.
    fn new(
        layout: Layout,
        from: &[DynIndex],
        to: &[DynIndex],
        forward: bool,
        mode: Mode,
    ) -> Result<Self> {
        let bits: Vec<AxisBit> = (0..layout.sites())
            .map(|site| {
                let (level, axis) = (site / layout.dims, site % layout.dims);
                let bit = if forward {
                    level
                } else {
                    layout.bits - 1 - level
                };
                AxisBit { axis, bit }
            })
            .collect();
        let options = loosened(if forward {
            FourierOptions::forward()
        } else {
            FourierOptions::inverse()
        });
        if matches!(mode, Mode::Joint | Mode::Total) {
            let operator = quantics_fourier_operator_multiaxis(&bits, options)?;
            let steps = vec![vec![Step::new(operator, from, to)?]];
            return Ok(Self { steps, mode });
        }
        let mut steps = Vec::new();
        let mut current = from.to_vec();
        for axis in 0..layout.dims {
            let next: Vec<DynIndex> = if axis + 1 == layout.dims {
                to.to_vec()
            } else {
                current.iter().map(|_| DynIndex::new_dyn(2)).collect()
            };
            let tops = match mode {
                Mode::Split => vec![Some(0), Some(1)],
                _ => vec![None],
            };
            let variants = tops.into_iter().map(|top| {
                let operator =
                    quantics_fourier_operator_along_axis(&bits, axis, top, options.clone())?;
                Step::new(operator, &current, &next)
            });
            steps.push(variants.collect::<Result<_>>()?);
            current = next;
        }
        Ok(Self { steps, mode })
    }

    /// Apply all steps with `threads` threads. The parts of a step run at the
    /// same time and share the threads. Returns the parts and a report.
    ///
    /// Except with [`Mode::Joint`], the tolerances are relative to the norm of
    /// the input. The steps share them in quadrature, and so do the parts of a
    /// step, which are disjoint (tensor4all-meta#194).
    fn apply(
        &self,
        state: &Train,
        rtol: f64,
        sweep: Option<f64>,
        threads: usize,
    ) -> Result<(Vec<Train>, Value)> {
        let absolute = self.mode != Mode::Joint;
        let norm = state.clone().norm()?;
        take_step_seconds();
        let begin = Instant::now();
        let mut parts = vec![state.clone()];
        let mut reports = Vec::new();
        for variants in &self.steps {
            let step_begin = Instant::now();
            let jobs: Vec<(&Train, &Step)> = parts
                .iter()
                .flat_map(|part| variants.iter().map(move |step| (part, step)))
                .collect();
            let scale = match absolute {
                true => norm / ((self.steps.len() * jobs.len()) as f64).sqrt(),
                false => 1.0,
            };
            let (rtol, sweep) = (rtol * scale, sweep.map(|s| s * scale));
            let workers = threads.min(jobs.len());
            // PART_THREADS=1 keeps every part on one thread when several run at
            // the same time.
            let each = match std::env::var("PART_THREADS") {
                Ok(count) if workers > 1 => count.parse()?,
                _ => threads / workers,
            };
            let settings = match absolute {
                true => Some(SrcSettings {
                    increment: match std::env::var("SRC_INCREMENT") {
                        Ok(columns) => columns.parse()?,
                        Err(_) => 30,
                    },
                    probes: min_probes()?,
                    seed: 0,
                }),
                false => None,
            };
            let next = std::sync::atomic::AtomicUsize::new(0);
            let mut done = std::thread::scope(|scope| -> Result<Vec<_>> {
                let handles: Vec<_> = (0..workers)
                    .map(|_| {
                        scope.spawn(|| -> Result<Vec<_>> {
                            let backend = CpuBackend::with_threads(each)?;
                            let context = CpuExecutionContext::from_backend(backend);
                            let mut own = Vec::new();
                            loop {
                                let job = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let Some((part, step)) = jobs.get(job) else {
                                    return Ok(own);
                                };
                                own.push((job, step.apply(part, rtol, sweep, settings, &context)?));
                            }
                        })
                    })
                    .collect();
                let mut all = Vec::new();
                for handle in handles {
                    all.extend(handle.join().map_err(|_| anyhow!("a worker panicked"))??);
                }
                Ok(all)
            })?;
            done.sort_by_key(|(job, _)| *job);
            reports.push(json!({
                "operator_bond": variants.iter().map(Step::bond).collect::<Vec<_>>(),
                "wall_seconds": step_begin.elapsed().as_secs_f64(),
                "parts": done.iter().map(|(_, (train, [src, sweep, _]))| {
                    let mut part = sizes(train);
                    part["src_seconds"] = json!(src);
                    part["sweep_seconds"] = json!(sweep);
                    part
                }).collect::<Vec<_>>(),
            }));
            parts = done.into_iter().map(|(_, (train, ..))| train).collect();
        }
        let wall = begin.elapsed().as_secs_f64();
        let [contraction, qr, svd] = take_step_seconds();
        let params: usize = parts
            .iter()
            .filter_map(|p| sizes(p)["params"].as_u64())
            .sum::<u64>() as usize;
        let bond = parts.iter().flat_map(TreeTN::link_dims).max();
        let report = json!({
            "wall_seconds": wall, "steps": reports,
            "contraction_seconds": contraction, "qr_seconds": qr, "svd_seconds": svd,
            "output": {"max_bond": bond, "params": params},
        });
        Ok((parts, report))
    }
}

/// The sum of the dense values of all parts.
fn dense_sum(
    parts: &[Train],
    sites: &[DynIndex],
    weight: impl Fn(usize) -> usize + Copy,
) -> Result<Vec<Complex64>> {
    let (first, rest) = parts.split_first().context("no parts")?;
    let mut sum = dense(first, sites, weight)?;
    for part in rest {
        let values = dense(part, sites, weight)?;
        sum.iter_mut().zip(values).for_each(|(s, v)| *s += v);
    }
    Ok(sum)
}

/// `unpatched MODEL R T EPS RULES THREADS`. `EPS` sets the input tolerance as
/// for Method C. A rule is `[MODE:]RTOL[+SWEEP][/RTOL[+SWEEP]]`, forward and
/// inverse (alike if there is no slash), where MODE is `joint` (the default),
/// `total`, `axes` or `split` (see [`Mode`]); rules and thread counts are lists. With `split`, the
/// inverse starts from the result of `axes`, so that both read the same input. Every rule
/// runs with every thread count.
pub(super) fn run(
    name: &str,
    bits: usize,
    temperature: f64,
    eps: f64,
    rules: &str,
    threads: &str,
) -> Result<()> {
    let model = Model::parse(name)?;
    let layout = Layout {
        dims: model.dims(),
        bits,
    };
    let threads: Vec<usize> = threads
        .split(',')
        .map(|t| Ok(t.parse()?))
        .collect::<Result<_>>()?;
    let sites: Vec<DynIndex> = (0..layout.sites()).map(|_| DynIndex::new_dyn(2)).collect();
    let outputs: Vec<DynIndex> = (0..layout.sites()).map(|_| DynIndex::new_dyn(2)).collect();
    let begin = Instant::now();
    let g = model_grid(model, layout, temperature);
    let norm2: f64 = g.iter().map(Complex64::norm_sqr).sum();
    let most = threads.iter().copied().max().context("no thread count")?;
    let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(most)?);
    let total2 = (INPUT_FRACTION * eps).powi(2) * norm2;
    let x = build_patch(&g, layout, &sites, Vec::new(), total2, &context)?
        .tree
        .data()
        .clone();
    drop(context);
    let xd = dense(&x, &sites, |s| layout.weight_in(s))?;
    let input_error = rel_l2(&xd, &g);
    drop(g);
    let input_seconds = begin.elapsed().as_secs_f64();
    eprintln!("input: {} in {input_seconds:.1} s", sizes(&x));
    let mut exact = xd.clone();
    dft(&mut exact, layout);
    let begin = Instant::now();
    let pair = |mode| -> Result<[Transform; 2]> {
        Ok([
            Transform::new(layout, &sites, &outputs, true, mode)?,
            Transform::new(layout, &outputs, &sites, false, mode)?,
        ])
    };
    let joint = pair(Mode::Joint)?;
    let total = pair(Mode::Total)?;
    let axes = pair(Mode::Axes)?;
    let split = pair(Mode::Split)?;
    let operator_seconds = begin.elapsed().as_secs_f64();
    let mut rows = Vec::new();
    let part = |text: &str| -> Result<(f64, Option<f64>)> {
        Ok(match text.split_once('+') {
            Some((rtol, sweep)) => (rtol.parse()?, Some(sweep.parse()?)),
            None => (text.parse()?, None),
        })
    };
    for rule in rules.split(',') {
        let (mode, tolerances) = rule.split_once(':').unwrap_or(("joint", rule));
        let [forward, inverse] = match mode {
            "joint" => &joint,
            "total" => &total,
            "axes" => &axes,
            "split" => &split,
            other => {
                return Err(anyhow!(
                    "unknown mode {other}; use joint, total, axes or split"
                ))
            }
        };
        let (there, back) = tolerances
            .split_once('/')
            .unwrap_or((tolerances, tolerances));
        let (there, back) = (part(there)?, part(back)?);
        let whole = match mode {
            "split" => axes[0].apply(&x, there.0, there.1, most)?.0.pop(),
            _ => None,
        };
        let mut errors = None;
        for &count in &threads {
            let (y, there_report) = forward.apply(&x, there.0, there.1, count)?;
            let from = whole.as_ref().or(y.first()).context("no forward result")?;
            let (z, back_report) = inverse.apply(from, back.0, back.1, count)?;
            let mut row = json!({
                "rule": rule, "threads": count, "forward": there_report,
                "inverse": back_report, "peak_rss_gib": peak_rss_gib(),
            });
            // The errors do not depend on the thread count beyond roundoff.
            if errors.is_none() {
                let mut yd = dense_sum(&y, &outputs, |s| layout.weight_out(s))?;
                let there = rel_l2(&yd, &exact);
                if let Some(whole) = &whole {
                    yd = dense(whole, &outputs, |s| layout.weight_out(s))?;
                }
                idft(&mut yd, layout);
                let zd = dense_sum(&z, &sites, |s| layout.weight_in(s))?;
                errors = Some(json!({"forward_vs_input_dft": there,
                    "inverse_vs_dft": rel_l2(&zd, &yd), "roundtrip_vs_input": rel_l2(&zd, &xd)}));
            }
            row["errors"] = json!(errors);
            eprintln!("{row}");
            rows.push(row);
        }
    }
    println!(
        "{}",
        json!({"command": "unpatched", "model": name, "bits": bits, "temperature": temperature,
            "eps": eps, "input": sizes(&x), "input_error_vs_true": input_error,
            "input_seconds": input_seconds, "operator_seconds": operator_seconds,
            "operator_tolerance": std::env::var("OPERATOR_TOL").ok(), "src_increment": std::env::var("SRC_INCREMENT").ok(), "min_probes_absolute": min_probes()?, "part_threads": std::env::var("PART_THREADS").ok(), "src_seed": std::env::var("SRC_SEED").ok(), "rows": rows})
    );
    Ok(())
}
