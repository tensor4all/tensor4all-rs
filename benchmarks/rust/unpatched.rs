//! The unpatched reference of the 2D round trip (tensor4all-meta#194): G(k) as
//! one QTT, transformed forward and back by adaptive SRC. It uses the grid,
//! the input tolerance, the site order and the dense error checks of Method C.
use super::method_c::{idft, model_grid};
use super::*;
use tensor4all_quanticstransform::{quantics_fourier_operator_multiaxis, AxisBit};
use tensor4all_treetn::{
    apply_linear_operator_to_indices_on_session, contraction::SrcOptions, LinearOperator, TreeTN,
};

type Train = TreeTN<IdxTensor, usize>;

const SRC_CAP: usize = 4096;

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

struct Direction {
    operator: LinearOperator<IdxTensor, usize>,
    inputs: Vec<(DynIndex, DynIndex)>,
    outputs: Vec<(DynIndex, DynIndex)>,
}

impl Direction {
    /// The operator that reads `from` and writes `to`. The forward input has
    /// its most significant bit first; both directions reverse the order.
    fn new(layout: Layout, from: &[DynIndex], to: &[DynIndex], forward: bool) -> Result<Self> {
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
        let mut options = if forward {
            FourierOptions::forward()
        } else {
            FourierOptions::inverse()
        };
        // OPERATOR_TOL loosens the operator, whose bond SRC pays for.
        if let Ok(tolerance) = std::env::var("OPERATOR_TOL") {
            options.tolerance = tolerance.parse()?;
        }
        let operator = quantics_fourier_operator_multiaxis(&bits, options)?;
        let (mut inputs, mut outputs) = (Vec::new(), Vec::new());
        for node in 0..layout.sites() {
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

    /// SRC at `rtol`, then one SVD sweep at `sweep` if given. Returns the
    /// seconds of both steps.
    fn apply(
        &self,
        state: &Train,
        rtol: f64,
        sweep: Option<f64>,
        context: &CpuExecutionContext,
    ) -> Result<(Train, f64, f64)> {
        let mut src = SrcOptions::adaptive(rtol, SRC_CAP).with_final_svd(false);
        // SRC_INCREMENT sets how many columns one expansion of the sketch adds.
        if let Ok(columns) = std::env::var("SRC_INCREMENT") {
            src.rank_increment = columns.parse()?;
        }
        let options = ApplyOptions::src()
            .with_src_options(src)
            .with_max_bond_dim(SRC_CAP)
            .with_svd_policy(SvdTruncationPolicy::new(rtol));
        context.with_session(|exec| -> Result<_> {
            let mut session = Session::new(exec);
            let begin = Instant::now();
            let image = apply_linear_operator_to_indices_on_session(
                &self.operator,
                state,
                &self.inputs,
                &self.outputs,
                options,
                &mut session,
            )?;
            let src = begin.elapsed().as_secs_f64();
            let begin = Instant::now();
            let image = match sweep {
                Some(tolerance) => {
                    image.compress_chain_on_session(tolerance, None, &mut session)?
                }
                None => image,
            };
            Ok((image, src, begin.elapsed().as_secs_f64()))
        })?
    }
}

/// `unpatched MODEL R T EPS RULES THREADS`. `EPS` sets the input tolerance as
/// for Method C. A rule is `RTOL[+SWEEP][/RTOL[+SWEEP]]`, forward and inverse
/// (alike if there is no slash); rules and thread counts are lists. Every rule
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
    let forward = Direction::new(layout, &sites, &outputs, true)?;
    let inverse = Direction::new(layout, &outputs, &sites, false)?;
    let operator_seconds = begin.elapsed().as_secs_f64();
    let mut rows = Vec::new();
    let part = |text: &str| -> Result<(f64, Option<f64>)> {
        Ok(match text.split_once('+') {
            Some((rtol, sweep)) => (rtol.parse()?, Some(sweep.parse()?)),
            None => (text.parse()?, None),
        })
    };
    for rule in rules.split(',') {
        let (there, back) = rule.split_once('/').unwrap_or((rule, rule));
        let (there, back) = (part(there)?, part(back)?);
        let mut errors = None;
        for &count in &threads {
            let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(count)?);
            let (y, src, sweep) = forward.apply(&x, there.0, there.1, &context)?;
            let (z, back_src, back_sweep) = inverse.apply(&y, back.0, back.1, &context)?;
            let mut row = json!({
                "rule": rule, "threads": count,
                "forward": {"src_seconds": src, "sweep_seconds": sweep, "output": sizes(&y)},
                "inverse": {"src_seconds": back_src, "sweep_seconds": back_sweep, "output": sizes(&z)},
                "peak_rss_gib": peak_rss_gib(),
            });
            // The errors do not depend on the thread count beyond roundoff.
            if errors.is_none() {
                let mut yd = dense(&y, &outputs, |s| layout.weight_out(s))?;
                let there = rel_l2(&yd, &exact);
                idft(&mut yd, layout);
                let zd = dense(&z, &sites, |s| layout.weight_in(s))?;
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
            "operator_bond": [forward.operator.mpo().link_dims().into_iter().max(),
                inverse.operator.mpo().link_dims().into_iter().max()],
            "operator_tolerance": std::env::var("OPERATOR_TOL").ok(), "src_increment": std::env::var("SRC_INCREMENT").ok(), "rows": rows})
    );
    Ok(())
}
