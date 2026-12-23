//! The plain 3D baseline of tensor4all-meta#194: G(k) from the patched
//! interpolation, combined into one QTT, then transformed one axis after the
//! other. No patches in the transform, no output split, no merge tree.
use super::unpatched::{SrcSettings, Step, Train};
use super::*;
use std::convert::Infallible;
use tensor4all_core::{ColMajorArrayRef, IndexLike};
use tensor4all_interpolativeqtt::{interpolate_patched_nd_on_lanes, PatchedInterpolativeOptions};
use tensor4all_quanticstransform::{quantics_fourier_operator_along_axis, AxisBit};
use tensor4all_tensorbackend::{
    explicit::{mark_step, take_marks, take_phases, take_step_seconds, PROBE_KIND},
    Matrix,
};
use tensor4all_treetn::{TreeTN, TruncationOptions};

/// One chain core, column-major over (left bond, site, right bond).
struct Core {
    shape: [usize; 3],
    data: Vec<Complex64>,
}

/// The cores of a chain whose nodes `first..first + sites.len()` carry `sites`.
fn chain_cores(train: &Train, first: usize, sites: &[DynIndex]) -> Result<Vec<Core>> {
    let tensors: Vec<&IdxTensor> = (first..first + sites.len())
        .map(|name| {
            let node = train.node_index(&name).context("missing node")?;
            train.tensor(node).context("missing tensor")
        })
        .collect::<Result<_>>()?;
    let bonds: Vec<DynIndex> = tensors
        .windows(2)
        .map(|pair| {
            let right = pair[1].external_indices();
            let shared = pair[0].external_indices();
            let shared = shared.into_iter().find(|index| right.contains(index));
            shared.context("neighbors share no bond")
        })
        .collect::<Result<_>>()?;
    (0..sites.len())
        .map(|n| {
            let left = n.checked_sub(1).map(|b| &bonds[b]);
            let wanted = [left, Some(&sites[n]), bonds.get(n)];
            let indices = tensors[n].external_indices();
            ensure!(
                wanted.iter().flatten().count() == indices.len(),
                "node {n} has other indices"
            );
            let mut stride = vec![0usize; 3];
            let mut shape = [1usize; 3];
            let mut step = 1;
            for index in &indices {
                let axis = wanted.iter().position(|w| *w == Some(index));
                let axis = axis.context("unknown index")?;
                (stride[axis], shape[axis]) = (step, index.dim());
                step *= index.dim();
            }
            let values = tensors[n].to_vec::<Complex64>()?;
            let mut data = Vec::with_capacity(values.len());
            for r in 0..shape[2] {
                for s in 0..shape[1] {
                    for l in 0..shape[0] {
                        data.push(values[l * stride[0] + s * stride[1] + r * stride[2]]);
                    }
                }
            }
            Ok(Core { shape, data })
        })
        .collect()
}

/// A chain from its cores; core `n` becomes node `first + n`.
fn chain_from(cores: Vec<Core>, first: usize, sites: &[DynIndex]) -> Result<Train> {
    let mut tensors = Vec::new();
    let mut left: Option<DynIndex> = None;
    let last = cores.len() - 1;
    for (n, core) in cores.into_iter().enumerate() {
        let right = (n < last).then(|| DynIndex::new_dyn(core.shape[2]));
        let indices = [left.clone(), Some(sites[n].clone()), right.clone()];
        let indices = indices.into_iter().flatten().collect();
        tensors.push(IdxTensor::from_dense(indices, core.data)?);
        left = right;
    }
    let names = (first..first + tensors.len()).collect();
    Ok(TreeTN::from_tensors(tensors, names)?)
}

/// Three binary cores for one core whose site holds one bit of every axis,
/// axis zero fastest. Exact: two of them only regroup indices.
fn split_axes(core: Core) -> [Core; 3] {
    let one = Complex64::new(1.0, 0.0);
    let regroup = |a: usize, b: usize, left: bool| {
        // (a, b, ab) for the left side, (ab, a, b) for the right side.
        let mut data = vec![Complex64::new(0.0, 0.0); (a * b).pow(2)];
        for ab in 0..a * b {
            data[ab + a * b * ab] = one;
        }
        let shape = if left { [a, b, a * b] } else { [a * b, a, b] };
        Core { shape, data }
    };
    let [l, _, r] = core.shape;
    if 2 * l <= r {
        let last = Core {
            shape: [4 * l, 2, r],
            data: core.data,
        };
        [regroup(l, 2, true), regroup(2 * l, 2, true), last]
    } else {
        let middle = Core {
            shape: [2 * l, 2, 2 * r],
            data: core.data,
        };
        [regroup(l, 2, true), middle, regroup(2, r, false)]
    }
}

/// Bond dimensions from the first cut to the last.
fn cuts(train: &Train) -> Result<Vec<usize>> {
    let mut names = train.node_names();
    names.sort_unstable();
    names
        .windows(2)
        .map(|pair| {
            let edge = train.edge_between(&pair[0], &pair[1]);
            let bond = train.bond_index(edge.context("missing edge")?);
            Ok(bond.context("missing bond")?.dim())
        })
        .collect()
}

fn largest(train: &Train) -> Result<usize> {
    Ok(cuts(train)?.into_iter().max().unwrap_or(1))
}

fn parameter_count(bonds: &[usize]) -> usize {
    let bonds: Vec<usize> = [&[1], bonds, &[1]].concat();
    bonds.windows(2).map(|b| 2 * b[0] * b[1]).sum()
}

/// Start a new peak-memory interval.
fn reset_peak() {
    // Give freed pages back first, or they count for the next stage.
    unsafe extern "C" {
        fn malloc_trim(pad: usize) -> i32;
    }
    // SAFETY: glibc's malloc_trim takes no pointers and is thread-safe.
    unsafe { malloc_trim(0) };
    // Writing 5 resets VmHWM; without it a stage only reports an upper bound.
    let _ = std::fs::write("/proc/self/clear_refs", "5");
}

/// A box of the grid that fixes the first sites, and its train on the others.
struct Piece {
    prefix: Vec<usize>,
    train: Train,
    norm2: f64,
}

/// SVD truncation at a relative error of the whole train.
fn truncated(piece: Piece, rtol: f64, session: &mut Session<'_>) -> Result<Piece> {
    let bonds = piece.train.node_count() - 1;
    if bonds == 0 {
        return Ok(piece);
    }
    let policy = SvdTruncationPolicy::new(rtol * rtol * piece.norm2 / bonds as f64)
        .with_absolute()
        .with_squared_values()
        .with_discarded_tail_sum();
    let options = TruncationOptions::default().with_svd_policy(policy);
    let center = piece.prefix.len();
    let train = piece
        .train
        .truncate_on_session([center], options, session)?;
    Ok(Piece { train, ..piece })
}

/// The union of two sibling boxes, one site larger, before truncation.
fn join(zero: &Piece, one: &Piece, sites: &[DynIndex]) -> Result<Train> {
    let node = zero.prefix.len() - 1;
    let grown = |piece: &Piece, bit: usize| -> Result<Train> {
        let mut train = piece.train.clone();
        let first = train
            .node_index(&(node + 1))
            .context("missing first node")?;
        let link = DynIndex::new_dyn(1);
        let unit = IdxTensor::ones(std::slice::from_ref(&link))?;
        let tensor = train.tensor(first).context("missing first tensor")?;
        let tensor = outer_product(tensor, &unit)?;
        train.replace_tensor(first, tensor)?;
        let head = IdxTensor::onehot(&[(sites[node].clone(), bit), (link.clone(), 0)])?
            .scale(AnyScalar::new_complex(1.0, 0.0))?;
        let head = train.add_tensor(node, head)?;
        train.connect(head, &link, first, &link)?;
        Ok(train)
    };
    Ok(TreeTN::add_many(&[&grown(zero, 0)?, &grown(one, 1)?])?)
}

/// Run `work` on all jobs, in order of the results. At least `MANY` jobs share
/// the threads, one each; fewer run in turn with all threads.
fn on_threads<J: Send, R: Send>(
    jobs: Vec<J>,
    threads: usize,
    work: impl Fn(J, &mut Session<'_>) -> Result<R> + Sync,
) -> Result<Vec<R>> {
    const MANY: usize = 4;
    let workers = if jobs.len() >= MANY {
        threads.min(jobs.len())
    } else {
        1
    };
    let each = if jobs.len() >= MANY { 1 } else { threads };
    let count = jobs.len();
    let queue = std::sync::Mutex::new(jobs.into_iter().enumerate());
    let mut done = std::thread::scope(|scope| -> Result<Vec<(usize, R)>> {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| -> Result<Vec<(usize, R)>> {
                    let context =
                        CpuExecutionContext::from_backend(CpuBackend::with_threads(each)?);
                    let mut own = Vec::new();
                    loop {
                        let job = queue.lock().map_err(|_| anyhow!("poisoned queue"))?.next();
                        let Some((position, job)) = job else {
                            return Ok(own);
                        };
                        let result =
                            context.with_session(|exec| work(job, &mut Session::new(exec)))??;
                        own.push((position, result));
                    }
                })
            })
            .collect();
        let mut all = Vec::with_capacity(count);
        for handle in handles {
            all.extend(handle.join().map_err(|_| anyhow!("a worker panicked"))??);
        }
        Ok(all)
    })?;
    done.sort_by_key(|(position, _)| *position);
    Ok(done.into_iter().map(|(_, result)| result).collect())
}

/// Combine the patches of the box `corner` into one train: siblings are added and truncated, one
/// bit after the other, from the finest boxes to the whole box. The relative
/// error `rtol` of the result is shared by all levels in quadrature; within a
/// level the boxes are disjoint, so every box may have the same relative error.
fn combine(
    patches: Vec<tensor4all_interpolativeqtt::InterpolativePatch>,
    corner: &[usize],
    sites: &[DynIndex],
    share: f64,
    threads: usize,
) -> Result<(Piece, Vec<Level>)> {
    let depth = patches.iter().map(|p| 3 * p.prefix[0].len()).max();
    let depth = corner.len() + depth.context("no patches")?;
    let count = patches.len();
    let raw_bond = patches
        .iter()
        .flat_map(|patch| patch.tree.link_dims())
        .max();
    let begin = Instant::now();
    let mut pieces = on_threads(patches, threads, |patch, session| {
        let level = patch.prefix[0].len();
        let own = (0..3 * level).map(|site| patch.prefix[site % 3][site / 3]);
        let prefix: Vec<usize> = corner.iter().copied().chain(own).collect();
        let cores = chain_cores(&patch.tree, 0, &patch.site_indices)?;
        let cores = cores.into_iter().flat_map(split_axes).collect();
        let mut train = chain_from(cores, prefix.len(), &sites[prefix.len()..])?;
        let norm2 = train.norm_squared_on_session(session)?;
        let piece = Piece {
            prefix,
            train,
            norm2,
        };
        truncated(piece, share, session)
    })?;
    let mut after = 0;
    for piece in &pieces {
        after = after.max(largest(&piece.train)?);
    }
    let mut levels = vec![Level {
        fixed_sites: depth,
        patches: true,
        boxes: count,
        before: raw_bond.unwrap_or(1),
        after,
        seconds: begin.elapsed().as_secs_f64(),
    }];
    for fixed in (corner.len() + 1..=depth).rev() {
        pieces = join_level(pieces, fixed, sites, share, threads, &mut levels)?;
    }
    let whole = pieces.pop().context("no box is left")?;
    Ok((whole, levels))
}

/// One level of [`combine`]: the bonds before and after truncation.
struct Level {
    fixed_sites: usize,
    /// The first truncation of the patches, before any join.
    patches: bool,
    boxes: usize,
    before: usize,
    after: usize,
    seconds: f64,
}

/// Join all sibling boxes that fix `fixed` sites; larger boxes stay.
fn join_level(
    mut pieces: Vec<Piece>,
    fixed: usize,
    sites: &[DynIndex],
    share: f64,
    threads: usize,
    levels: &mut Vec<Level>,
) -> Result<Vec<Piece>> {
    let begin = Instant::now();
    pieces.sort_by(|a, b| a.prefix.cmp(&b.prefix));
    let (mut pairs, mut rest) = (Vec::new(), Vec::new());
    let mut queue = pieces.into_iter();
    while let Some(piece) = queue.next() {
        if piece.prefix.len() < fixed {
            rest.push(piece);
            continue;
        }
        let sibling = queue.next().context("a box has no sibling")?;
        ensure!(
            sibling.prefix[..fixed - 1] == piece.prefix[..fixed - 1]
                && sibling.prefix.len() == fixed,
            "the patches are not a dyadic partition"
        );
        pairs.push((piece, sibling));
    }
    let boxes = pairs.len();
    let joined = on_threads(pairs, threads, |(zero, one), session| {
        let train = join(&zero, &one, sites)?;
        let before = largest(&train)?;
        let piece = Piece {
            prefix: zero.prefix[..fixed - 1].to_vec(),
            train,
            norm2: zero.norm2 + one.norm2,
        };
        drop((zero, one));
        Ok((before, truncated(piece, share, session)?))
    })?;
    let mut after = 0;
    for (_, piece) in &joined {
        after = after.max(largest(&piece.train)?);
    }
    levels.push(Level {
        fixed_sites: fixed - 1,
        patches: false,
        boxes,
        before: joined.iter().map(|(bond, _)| *bond).max().unwrap_or(0),
        after,
        seconds: begin.elapsed().as_secs_f64(),
    });
    rest.extend(joined.into_iter().map(|(_, piece)| piece));
    Ok(rest)
}

/// The two halves of a train as matrices: site bits (first site lowest) by the
/// middle bond, and the middle bond by site bits.
fn halves(
    train: &Train,
    sites: &[DynIndex],
    session: &mut Session<'_>,
) -> Result<[Matrix<Complex64>; 2]> {
    let mut cores = chain_cores(train, 0, sites)?;
    let right = cores.split_off(cores.len() / 2);
    let one = || Matrix::from_col_major_vec(1, 1, vec![Complex64::new(1.0, 0.0)]);
    let mut row = one();
    for core in cores {
        let [l, s, r] = core.shape;
        let rows = row.nrows();
        let core = Matrix::from_col_major_vec(l, s * r, core.data);
        let next = session.mat_mul(&row, &core)?;
        row = Matrix::from_col_major_vec(rows * s, r, next.into_col_major_vec());
    }
    let mut column = one();
    for core in right.into_iter().rev() {
        let [l, s, r] = core.shape;
        let columns = column.ncols();
        let core = Matrix::from_col_major_vec(l * s, r, core.data);
        let next = session.mat_mul(&core, &column)?;
        column = Matrix::from_col_major_vec(l, s * columns, next.into_col_major_vec());
    }
    Ok([row, column])
}

/// Hand every dense value to `visit` with its natural index. The values are
/// formed in blocks, so that the whole array is never held here.
fn for_dense(
    train: &Train,
    sites: &[DynIndex],
    weight: impl Fn(usize) -> usize,
    threads: usize,
    mut visit: impl FnMut(usize, Complex64),
) -> Result<()> {
    let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(threads)?);
    context.with_session(|exec| -> Result<()> {
        let mut session = Session::new(exec);
        let [left, right] = halves(train, sites, &mut session)?;
        let bits = |first: usize, count: usize, value: usize| -> usize {
            (0..count)
                .filter(|bit| (value >> bit) & 1 == 1)
                .map(|bit| weight(first + bit))
                .sum()
        };
        let half = sites.len() / 2;
        let rows: Vec<usize> = (0..left.nrows()).map(|i| bits(0, half, i)).collect();
        let (bond, columns) = (right.nrows(), right.ncols());
        let right = right.into_col_major_vec();
        let block = 1024.min(columns);
        for start in (0..columns).step_by(block) {
            let part = right[bond * start..bond * (start + block)].to_vec();
            let part = Matrix::from_col_major_vec(bond, block, part);
            let values = session.mat_mul(&left, &part)?.into_col_major_vec();
            for (j, column) in values.chunks(rows.len()).enumerate() {
                let offset = bits(half, sites.len() - half, start + j);
                for (row, &value) in rows.iter().zip(column) {
                    visit(row + offset, value);
                }
            }
        }
        Ok(())
    })?
}

/// G at the grid point with natural index `natural`.
fn green_at(model: Model, layout: Layout, temperature: f64, natural: usize) -> Complex64 {
    let size = 1usize << layout.bits;
    let k: [f64; 3] = std::array::from_fn(|axis| {
        let n = (natural >> (layout.bits * (2 - axis))) & (size - 1);
        2.0 * PI * n as f64 / size as f64
    });
    model.green(&k, temperature)
}

/// Relative 2-norm distance of two trains, from inner products.
fn train_distance(a: &Train, b: &Train) -> Result<f64> {
    let (mut na, mut nb) = (a.clone(), b.clone());
    let (na, nb) = (na.norm_squared()?, nb.norm_squared()?);
    Ok(((na + nb - 2.0 * a.inner(b)?.real()).max(0.0) / nb).sqrt())
}

/// Root mean square error of `x` at random grid points, relative to the root
/// mean square of G at the same points, and the largest error.
fn sampled_error(
    x: &Train,
    sites: &[DynIndex],
    layout: Layout,
    model: Model,
    temperature: f64,
) -> Result<Value> {
    const POINTS: usize = 4000;
    let mut state = 194u64;
    let mut points = Vec::with_capacity(POINTS * sites.len());
    let mut exact = Vec::with_capacity(POINTS);
    for _ in 0..POINTS {
        // splitmix64
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let natural = ((z ^ (z >> 31)) as usize) & ((1 << layout.sites()) - 1);
        points.extend(
            (0..sites.len()).map(|site| usize::from(natural & layout.weight_in(site) != 0)),
        );
        exact.push(green_at(model, layout, temperature, natural));
    }
    let shape = [sites.len(), POINTS];
    let values = x.evaluate(sites, ColMajorArrayRef::new(&points, &shape)?)?;
    let errors = values
        .iter()
        .zip(&exact)
        .map(|(v, g)| (Complex64::new(v.real(), v.imag()) - g).norm());
    let largest = errors.clone().fold(0.0, f64::max);
    let sum: f64 = errors.map(|e| e * e).sum();
    let norm: f64 = exact.iter().map(Complex64::norm_sqr).sum();
    Ok(json!({"points": POINTS, "relative_rms": (sum / norm).sqrt(), "largest_absolute": largest}))
}

/// The three one-axis steps from `from` to `to`.
fn steps(layout: Layout, from: &[DynIndex], to: &[DynIndex], forward: bool) -> Result<Vec<Step>> {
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
    let mut current = from.to_vec();
    (0..layout.dims)
        .map(|axis| {
            let next: Vec<DynIndex> = if axis + 1 == layout.dims {
                to.to_vec()
            } else {
                current.iter().map(|_| DynIndex::new_dyn(2)).collect()
            };
            let options = loosened(if forward {
                FourierOptions::forward()
            } else {
                FourierOptions::inverse()
            });
            let operator = quantics_fourier_operator_along_axis(&bits, axis, None, options)?;
            let step = Step::new(operator, &current, &next)?;
            current = next;
            Ok(step)
        })
        .collect()
}

/// Apply `steps` one after the other at a total relative error `eps`: `eps` over
/// the square root of the number of steps for each, shared equally in
/// quadrature by SRC and the SVD sweep after it.
fn transform(
    steps: &[Step],
    state: &Train,
    eps: f64,
    threads: usize,
    increment: f64,
    probes: usize,
    seed: u64,
) -> Result<(Train, Vec<Value>)> {
    let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(threads)?);
    let mut train = state.clone();
    let norm = state.clone().norm()?;
    let tolerance = eps * norm / (2.0 * steps.len() as f64).sqrt();
    // SWEEP=0 leaves out the SVD sweep, to test the norm check of SRC alone.
    let sweep_tolerance = (std::env::var("SWEEP").as_deref() != Ok("0")).then_some(tolerance);
    let mut norm2 = norm * norm;
    let mut reports = Vec::new();
    for (axis, step) in steps.iter().enumerate() {
        reset_peak();
        let settings = SrcSettings {
            increment: ((largest(&train)? as f64 * increment).ceil() as usize).max(1),
            probes,
            seed,
        };
        take_step_seconds();
        take_marks();
        take_phases();
        mark_step("start");
        let (next, [src, sweep, projected2]) =
            step.apply(&train, tolerance, sweep_tolerance, Some(settings), &context)?;
        let wall = src + sweep;
        mark_step("end");
        let marks: Vec<Value> = take_marks()
            .into_iter()
            .map(|(label, [wall, contraction, qr, svd])| json!([label, wall, contraction, qr, svd]))
            .collect();
        // Per site and phase: all seconds, then seconds, real operations and
        // calls of matrix products, QR, SVD and solves.
        let phases: Vec<Value> = take_phases()
            .into_iter()
            .map(|mark| {
                let rows: BTreeMap<_, _> = mark
                    .phases
                    .iter()
                    .map(|(name, row)| (*name, json!([row.seconds, row.kernels])))
                    .collect();
                json!({"label": mark.label, "sketches": mark.sketches, "phases": rows})
            })
            .collect();
        // The transform keeps the norm and SRC projects orthogonally, so the lost
        // squared norm estimates the squared error; the same holds for the sweep.
        let swept2 = next.clone().norm_squared()?;
        let lost = |before: f64, after: f64| (before - after) / (norm * norm);
        let (src_loss, sweep_loss) = (lost(norm2, projected2), lost(projected2, swept2));
        norm2 = swept2;
        let bonds = cuts(&next)?;
        let report = json!({
            "axis": (["x", "y", "z"][axis]), "seconds": wall, "src_seconds": src,
            "sweep_seconds": sweep, "increment": settings.increment,
            "operator_bond": step.bond(), "bonds": bonds,
            "largest_bond": bonds.iter().max(), "params": parameter_count(&bonds),
            "peak_rss_gib": peak_rss_gib(), "marks": marks, "phases": phases,
            "src_norm_loss": src_loss, "sweep_norm_loss": sweep_loss,
        });
        let brief: Vec<&Value> = ["axis", "seconds", "src_seconds", "sweep_seconds"]
            .iter()
            .chain(&["increment", "operator_bond", "largest_bond", "peak_rss_gib"])
            .chain(&["src_norm_loss", "sweep_norm_loss"])
            .map(|key| &report[*key])
            .collect();
        eprintln!("transform: {brief:?}");
        reports.push(report);
        train = next;
    }
    Ok((train, reports))
}

/// `baseline MODEL R T EPS INPUT_EPS THREADS CHECK`. `CHECK` is `dense`, `roundtrip`,
/// `both` or `none`. Environment: `OPERATOR_TOL`, `DEGREE` (Chebyshev degree, 8),
/// `SRC_STEP` (sketch increment over the input bond, 0.1), `SRC_MIN_PROBES` (100).
pub(super) fn run(
    name: &str,
    bits: usize,
    temperature: f64,
    eps: f64,
    input_eps: f64,
    threads: usize,
    check: &str,
) -> Result<()> {
    let setting = |key: &str, default: f64| -> Result<f64> {
        Ok(match std::env::var(key) {
            Ok(text) => text.parse()?,
            Err(_) => default,
        })
    };
    let (degree, increment) = (setting("DEGREE", 8.0)? as usize, setting("SRC_STEP", 0.1)?);
    let probes = setting("SRC_MIN_PROBES", 100.0)? as usize;
    let seed = setting("SRC_SEED", 0.0)? as u64;
    let kind = setting("PROBE_KIND", 0.0)? as usize;
    PROBE_KIND.store(kind, std::sync::atomic::Ordering::Relaxed);
    let model = Model::parse(name)?;
    let layout = Layout {
        dims: model.dims(),
        bits,
    };
    ensure!(layout.dims == 3, "the baseline is for three axes");
    let sites: Vec<DynIndex> = (0..layout.sites()).map(|_| DynIndex::new_dyn(2)).collect();
    let outputs: Vec<DynIndex> = (0..layout.sites()).map(|_| DynIndex::new_dyn(2)).collect();

    // Root mean square of G on a grid that resolves the temperature.
    let coarse = Layout {
        dims: 3,
        bits: bits.min(8),
    };
    let points = 1usize << coarse.sites();
    let sum: f64 = (0..points)
        .map(|n| green_at(model, coarse, temperature, n).norm_sqr())
        .sum();
    let rms = (sum / points as f64).sqrt();

    // Half of the input error in the interpolation, the rest (in quadrature) in
    // the truncations while the patches are combined.
    // One octant at a time, to hold fewer patches at once. The whole box splits
    // into its octants in any case, so the patches are the same.
    let tolerance = 0.5 * input_eps * rms;
    let share = 0.75f64.sqrt() * input_eps / (layout.sites() as f64 + 1.0).sqrt();
    let (mut interpolation_seconds, mut combine_seconds) = (0.0, 0.0);
    let (mut interpolation_peak, mut combine_peak) = (0.0f64, 0.0f64);
    let mut depths: BTreeMap<usize, usize> = BTreeMap::new();
    let (mut octants, mut levels) = (Vec::new(), Vec::new());
    for corner in 0..8usize {
        let corner = [corner & 1, (corner >> 1) & 1, corner >> 2];
        let lower = corner.map(|bit| PI * bit as f64);
        reset_peak();
        let begin = Instant::now();
        let mut lanes = TenferroLanes::new((0..threads).map(|_| CpuEngine::serial()).collect())?;
        let patches = interpolate_patched_nd_on_lanes(
            &mut lanes,
            |points: ColMajorArrayRef<'_, f64>, _| {
                let points = points.data().chunks(3);
                Ok::<_, Infallible>(points.map(|k| model.green(k, temperature)).collect())
            },
            &lower,
            &lower.map(|k| k + PI),
            bits - 1,
            degree,
            &PatchedInterpolativeOptions {
                tolerance,
                compression_tolerance: setting("PATCH_CUTOFF", 1e-8)?,
                max_patches: 10_000_000,
                ..Default::default()
            },
        )?;
        drop(lanes);
        interpolation_seconds += begin.elapsed().as_secs_f64();
        interpolation_peak = interpolation_peak.max(peak_rss_gib().unwrap_or(0.0));
        for patch in &patches {
            *depths.entry(1 + patch.prefix[0].len()).or_default() += 1;
        }
        reset_peak();
        let begin = Instant::now();
        let (piece, own) = combine(patches, &corner, &sites, share, threads)?;
        combine_seconds += begin.elapsed().as_secs_f64();
        combine_peak = combine_peak.max(peak_rss_gib().unwrap_or(0.0));
        octants.push(piece);
        levels.extend(own);
    }
    let interpolation = json!({
        "seconds": interpolation_seconds, "patches": depths.values().sum::<usize>(),
        "degree": degree, "absolute_tolerance": tolerance,
        "peak_rss_gib": interpolation_peak, "depths": depths,
    });
    eprintln!("interpolation: {interpolation}");
    reset_peak();
    let begin = Instant::now();
    for fixed in (1..=3).rev() {
        octants = join_level(octants, fixed, &sites, share, threads, &mut levels)?;
    }
    let x = octants.pop().context("no octant")?.train;
    combine_seconds += begin.elapsed().as_secs_f64();
    combine_peak = combine_peak.max(peak_rss_gib().unwrap_or(0.0));
    let mut merged: BTreeMap<(bool, usize), [f64; 4]> = BTreeMap::new();
    for level in levels {
        let sum = merged
            .entry((level.patches, level.fixed_sites))
            .or_default();
        sum[0] += level.boxes as f64;
        sum[1] = sum[1].max(level.before as f64);
        sum[2] = sum[2].max(level.after as f64);
        sum[3] += level.seconds;
    }
    let levels: Vec<Value> = merged
        .iter()
        .rev()
        .map(|((patches, fixed), [boxes, before, after, seconds])| {
            json!({"fixed_sites": fixed, "patches": patches, "boxes": boxes,
                "largest_bond": before, "largest_bond_after": after, "seconds": seconds})
        })
        .collect();
    let bonds = cuts(&x)?;
    let combined = json!({
        "seconds": combine_seconds, "levels": levels, "bonds": bonds,
        "largest_bond": bonds.iter().max(), "params": parameter_count(&bonds),
        "peak_rss_gib": combine_peak,
    });
    eprintln!("combined: {combined}");

    let mut forward = steps(layout, &sites, &outputs, true)?;
    // AXES=1 or 2 stops after x or y, to test the norm check of one step.
    let axes = setting("AXES", 3.0)? as usize;
    forward.truncate(axes);
    let outputs = forward.last().context("no step")?.output_sites();
    // SCAN=KIND:PROBES:SEED,... only reports the norm that SRC loses in every step.
    if let Ok(scan) = std::env::var("SCAN") {
        for entry in scan.split(',') {
            let numbers: Vec<usize> = entry
                .split(':')
                .map(|n| Ok(n.parse()?))
                .collect::<Result<_>>()?;
            let [kind, probes, seed] = numbers[..] else {
                return Err(anyhow!("SCAN needs KIND:PROBES:SEED"));
            };
            PROBE_KIND.store(kind, std::sync::atomic::Ordering::Relaxed);
            let begin = Instant::now();
            let (_, steps) = transform(&forward, &x, eps, threads, increment, probes, seed as u64)?;
            let error = |step: &Value| step["src_norm_loss"].as_f64().map(|v| v.max(0.0).sqrt());
            eprintln!(
                "scan {entry}: {:.1} s, bonds {:?}, src errors {:?}",
                begin.elapsed().as_secs_f64(),
                steps.iter().map(|s| &s["largest_bond"]).collect::<Vec<_>>(),
                steps
                    .iter()
                    .filter_map(error)
                    .map(|e| format!("{e:.2e}"))
                    .collect::<Vec<_>>()
            );
        }
        return Ok(());
    }
    let (y, transforms) = transform(&forward, &x, eps, threads, increment, probes, seed)?;

    let mut errors =
        json!({"input_at_random_points": sampled_error(&x, &sites, layout, model, temperature)?});
    if matches!(check, "roundtrip" | "both") {
        let inverse = steps(layout, &outputs, &sites, false)?;
        let (z, _) = transform(&inverse, &y, eps, threads, increment, probes, seed)?;
        errors["roundtrip"] = json!(train_distance(&z, &x)?);
        eprintln!("errors: {errors}");
    }
    if matches!(check, "dense" | "both") {
        let mut exact = vec![Complex64::new(0.0, 0.0); 1 << layout.sites()];
        let (mut difference, mut norm) = (0.0, 0.0);
        for_dense(
            &x,
            &sites,
            |s| layout.weight_in(s),
            threads,
            |n, value| {
                let g = green_at(model, layout, temperature, n);
                difference += (value - g).norm_sqr();
                norm += g.norm_sqr();
                exact[n] = value;
            },
        )?;
        errors["input_vs_true"] = json!((difference / norm).sqrt());
        dft_axes(&mut exact, layout, 0..axes);
        (difference, norm) = (0.0, 0.0);
        for_dense(
            &y,
            &outputs,
            |s| {
                if s % 3 < axes {
                    layout.weight_out(s)
                } else {
                    layout.weight_in(s)
                }
            },
            threads,
            |n, value| {
                difference += (value - exact[n]).norm_sqr();
                norm += exact[n].norm_sqr();
            },
        )?;
        errors["output_vs_input_dft"] = json!((difference / norm).sqrt());
    }
    eprintln!("errors: {errors}");
    println!(
        "{}",
        json!({"command": "baseline", "model": name, "bits": bits, "temperature": temperature,
            "eps": eps, "input_eps": input_eps, "threads": threads, "rms": rms,
            "operator_tolerance": std::env::var("OPERATOR_TOL").ok(),
            "probe_kind": kind, "seed": seed, "src_step": increment, "min_probes": probes,
            "interpolation": interpolation, "combine": combined, "transforms": transforms,
            "errors": errors})
    );
    Ok(())
}
