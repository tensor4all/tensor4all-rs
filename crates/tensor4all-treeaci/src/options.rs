//! Configuration for tree ACI preparation and execution.

use std::mem::size_of;

use tensor4all_core::IdxTensor;
use tensor4all_treetn::TreeTN;

use crate::{TreeAciNode, TreeAciScalar, TreeAciTraversalStrategy};

/// Share of [`TreeAciOptions::max_working_bytes`] one derived object may claim.
///
/// A local candidate matrix, a node core, and a cached directed frame each
/// coexist with the other transient buffers of a single local update, so no
/// one of them may claim the whole budget. A quarter is the ratio the crate's
/// original hard-coded ceilings had against the original budget (`2^24` f64
/// elements is 128 MiB, against 512 MiB), so deriving at this share leaves the
/// `f64` defaults exactly where they were while making them follow the budget.
const WORKING_BUDGET_OBJECT_SHARE: usize = 4;

/// One source of scale conversions for local factorization and run-wide
/// convergence checks.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TolerancePolicy {
    tolerance: f64,
    relative: bool,
}

impl TolerancePolicy {
    /// Scale used to put a local matrix in factorization units.
    pub(crate) fn local_normalizer(self, sampled_scale: f64) -> f64 {
        if self.relative && sampled_scale > 0.0 {
            sampled_scale
        } else {
            1.0
        }
    }

    /// Absolute pivot threshold in the local matrix's factorization units.
    /// Relative mode divides the matrix by its sampled scale first, so both
    /// modes use the configured tolerance unchanged at the RRLU boundary.
    pub(crate) fn local_threshold(self) -> f64 {
        self.tolerance
    }

    /// Absolute residual threshold for a scale measured in output units.
    pub(crate) fn absolute_threshold(self, scale: f64) -> f64 {
        if self.relative && scale > 0.0 {
            self.tolerance * scale
        } else {
            self.tolerance
        }
    }

    /// Express a residual in units comparable to the configured tolerance.
    pub(crate) fn error_metric(self, error: f64, scale: f64) -> f64 {
        if self.relative && scale > 0.0 {
            error / scale
        } else {
            error
        }
    }

    /// Whether an error exceeds this policy's configured tolerance.
    pub(crate) fn exceeds(self, error: f64, scale: f64) -> bool {
        self.error_metric(error, scale) > self.tolerance
    }
}

/// Controls tree ACI sweeps, global validation, and allocation limits.
///
/// The defaults use per-edge rank stability and conservative
/// hard allocation ceilings. Increase a ceiling explicitly only after the
/// topology preflight identifies the resource that needs it.
///
/// Related types: [`TreeAciTraversalStrategy`] controls only edge scheduling;
/// numerical convergence and resource budgets remain strategy-independent.
///
/// # Examples
///
/// ```
/// use tensor4all_treeaci::{TreeAciOptions, TreeAciTraversalStrategy};
///
/// let options = TreeAciOptions::<usize>::default();
/// assert_eq!(options.max_sweeps, 20);
/// assert!(options.scale_tolerance);
/// assert_eq!(options.traversal_strategy, TreeAciTraversalStrategy::MinimumRetracingWalk);
/// assert!(!options.retain_pivots);
/// ```
#[derive(Clone, Debug)]
pub struct TreeAciOptions<V: TreeAciNode> {
    /// Maximum number of directional passes. Default: `20`.
    ///
    /// Each pass is one forward or one return walk over the tree, so the
    /// default allows 10 forward/return rounds. A cleanup pass that may run
    /// after the last one (see [`TreeAciResult::max_errors`](crate::TreeAciResult::max_errors))
    /// is not counted.
    pub max_sweeps: usize,
    /// Length of the rank-stability window, in passes. Default: `2`.
    ///
    /// The window counts the last pass whose ranks grew on any edge as its
    /// first entry, so a stop needs `min_sweeps - 1` further passes with no
    /// rank growth. A growing cut restarts the window even if the network's
    /// maximum rank stays constant; rank decreases are allowed. With
    /// `min_sweeps = 1` the rank condition cannot fail. The local error and
    /// global-guard criteria must also pass.
    ///
    /// The global guard searches at most once per pass. It is skipped when
    /// [`enable_global_guard`](Self::enable_global_guard) is off, when
    /// [`nsearch_global_pivots`](Self::nsearch_global_pivots) or
    /// [`max_nglobal_pivots`](Self::max_nglobal_pivots) is zero, and on a
    /// rank-limited pass; a skipped search counts as one that found no pivot.
    /// A [`TreeAciTermination::Converged`](crate::TreeAciTermination::Converged)
    /// stop needs no pivot found in each of the last `min_sweeps` passes, so
    /// it rests on at most `min_sweeps` randomized guard searches, and on none
    /// when every one of them was skipped. With `min_sweeps = 1` that is at
    /// most one search, and the stop is not a dense-error certificate.
    pub min_sweeps: usize,
    /// Optional rank cap on every output edge. Default: no explicit cap.
    pub max_bond_dim: Option<usize>,
    /// Relative or absolute local error target. Default: `1e-12`.
    ///
    /// A local update keeps every pivot at or above this target. From the
    /// third pass on, an edge also keeps pivots that fall below it, down to a
    /// quarter of it, as long as the edge already had that many pivots. Ranks
    /// then stop oscillating around the target, at the cost of slightly more
    /// rank than a single truncation would keep.
    ///
    /// The local stop criterion compares the recorded per-edge residuals with
    /// this target. A residual is the output's error at commit time over that
    /// commit's local matrix, provided every bond the commit reads is in the
    /// pivot basis. On a pass that meets every other stop condition, the
    /// residuals that later commits made stale are first re-measured on the
    /// current output over each edge's current local matrix, and the stop is
    /// refused if one exceeds this target. That costs one operator evaluation
    /// per entry of those local matrices, about the evaluations of one forward
    /// pass, on each pass that reaches the stop test. No residual bounds the
    /// dense error away from the local matrices. See
    /// [`TreeAciResult::max_errors`](crate::TreeAciResult::max_errors).
    ///
    /// Known limitation: a pivot kept this way is dropped only once its error
    /// falls below a quarter of the target, so on an edge whose pivot errors
    /// sit close to the target the rank grows and rarely shrinks. A few such
    /// edges can keep gaining a pivot for many passes. Each gain
    /// restarts the [`min_sweeps`](Self::min_sweeps) window, so the run can
    /// end with
    /// [`TreeAciTermination::MaxSweeps`](crate::TreeAciTermination::MaxSweeps)
    /// although its ranks no longer oscillate. See
    /// [tensor4all-rs#1343](https://github.com/tensor4all/tensor4all-rs/issues/1343).
    pub tolerance: f64,
    /// Scale `tolerance` by sampled output magnitude. Default: `true`.
    ///
    /// When `true`, every local update truncates its matrix relative to the
    /// largest `|f|` among that matrix's sampled entries, and the global guard
    /// accepts residuals up to `tolerance * global_tolerance_margin` times the
    /// largest `|f|` among its random starts and the current local matrices.
    /// Results are then invariant under a constant rescaling of a homogeneous
    /// operator such as a Hadamard product. When `false`, `tolerance` is an
    /// absolute threshold for both.
    pub scale_tolerance: bool,
    /// Optional topology-compatible initial output. Default: `None`.
    pub initial_guess: Option<TreeTN<IdxTensor, V>>,
    /// Seed for reproducible randomized choices. Default: `0`.
    pub rng_seed: u64,
    /// Optional initial traversal root. Default: a deterministic diameter endpoint.
    pub root: Option<V>,
    /// Run global-pivot validation before convergence. Default: `true`.
    /// Previously found points are rechecked against the current output;
    /// random misses cannot erase a still-significant known residual.
    ///
    /// One Guard search has up to three stages. A point qualifies when its
    /// residual `|f - output|` exceeds the threshold described under
    /// [`scale_tolerance`](Self::scale_tolerance), times
    /// [`global_tolerance_margin`](Self::global_tolerance_margin).
    ///
    /// 1. The points the previous search returned are evaluated again.
    /// 2. A floating-zone walk runs from each of
    ///    [`nsearch_global_pivots`](Self::nsearch_global_pivots) uniform random
    ///    starts, moving one node at a time to a strictly larger residual.
    /// 3. Only when stages 1 and 2 found nothing, and only on a tree with a
    ///    vertex of local dimension 1 (a node without sites, or whose sites
    ///    all have dimension 1), every configuration of each maximal edge side
    ///    with 2 to 32 local configurations is evaluated around each of the
    ///    same starts, with every other node held at the start (#1466). The
    ///    bound 32 is TreeTCI's (#1440). The stage draws no new random
    ///    numbers, reads no retained point, and evaluates at most
    ///    `nsearch_global_pivots * 2 (n - 1) * 32` points on a tree of `n`
    ///    nodes, in chunks of at most 2^20 coordinates. Its largest chunk is
    ///    charged against [`max_working_bytes`](Self::max_working_bytes)
    ///    before it evaluates anything, and a stage that does not fit fails
    ///    with [`TreeAciError::ResourceLimit`](crate::TreeAciError::ResourceLimit).
    ///
    /// At most [`max_nglobal_pivots`](Self::max_nglobal_pivots) points are
    /// returned, strongest first; every evaluated point counts in
    /// [`TreeAciDiagnostics::evaluated_points`](crate::TreeAciDiagnostics::evaluated_points).
    ///
    /// Stage 3 exists because a walk cannot leave an output that is exactly
    /// zero: every residual off the support is then exactly zero, so a walk
    /// whose start is two or more node changes away from the support never
    /// moves. Stage 3 reaches a support that meets a small side around one of
    /// the starts, but it depends on the starts drawn: the Guard stays a
    /// randomized search, and a run can still stop `Converged` with an output
    /// that misses part of the target. On the #1435 table (three branches of
    /// 5 binary sites joined at a centre of local dimension 1, target
    /// `M[x, z]` on the plane `y = 16`, tolerance `1e-10`, default options), a
    /// start is missed by both its walk and stage 3 when `M` is zero or below
    /// the threshold at the start's `(x, z)` and its walk misses as well:
    /// 8,496 of the 2^15 starts. The first two searches, which see the zero
    /// output, then all miss with probability `(8496 / 2^15)^10 = 1.4e-6`
    /// (exact over all starts), against `(1 - 4824 / 2^15)^10 = 0.20` without
    /// stage 3.
    pub enable_global_guard: bool,
    /// Maximum logical bytes retained by all guard evaluators' persistent
    /// message caches combined. Default: 256 MiB.
    ///
    /// The budget is divided evenly among all input evaluators and the output
    /// evaluator used by global-pivot searches. Each of those evaluators then
    /// spends its portion as one total shared by its directed-edge caches, so a
    /// branch that is actually reused may retain most of the portion while the
    /// idle edges retain nothing. Integer rounding may disable retention for
    /// very small budgets. A finite nonzero value retains
    /// useful reuse while preventing repeated floating-zone scans from
    /// retaining an unbounded set of message payloads. Set it to zero to
    /// disable message retention without disabling the guard itself.
    pub message_cache_max_bytes: usize,
    /// Random starts per global search. Default: `5`.
    ///
    /// Each start is walked, and the same starts anchor the third Guard stage
    /// on trees with a vertex of local dimension 1 (see
    /// [`enable_global_guard`](Self::enable_global_guard)), so the stage's
    /// cost grows linearly with this value. Zero disables the search.
    pub nsearch_global_pivots: usize,
    /// Maximum distinct pivots returned and retained by a global search. Default: `5`.
    /// Still-significant retained points keep their slots until revalidation
    /// resolves them; new discoveries fill the remaining slots. Injection
    /// also depends on each cut's available capacity. The third Guard stage
    /// keeps at most this many of its points, strongest first. Zero disables
    /// the search.
    pub max_nglobal_pivots: usize,
    /// Coordinate sweeps allowed per global-search walk. Default: `100`.
    pub nsweeps_global_search: usize,
    /// Multiplier applied to the global-search acceptance threshold. Default: `10`.
    pub global_tolerance_margin: f64,
    /// Maximum rows in a materialized local candidate matrix. Default: `2^20`.
    ///
    /// This and [`Self::max_candidate_cols`] are shape guards rather than
    /// memory guards: they bound how far candidate enumeration may run away on
    /// one side of an edge, counted in candidates and not in bytes, and they
    /// therefore do not follow [`Self::max_working_bytes`]. What the resulting
    /// matrix may occupy is [`Self::max_local_matrix_elements`], which does.
    pub max_candidate_rows: usize,
    /// Maximum columns in a materialized local candidate matrix. Default: `2^20`.
    ///
    /// The column-side counterpart of [`Self::max_candidate_rows`], with the
    /// same units and the same independence from the working budget.
    pub max_candidate_cols: usize,
    /// Maximum elements in a local candidate matrix, or `None` (the default)
    /// to derive the ceiling from [`Self::max_working_bytes`].
    ///
    /// A derived ceiling is a quarter of the working budget expressed in
    /// elements of the run's scalar type, so raising the budget raises this
    /// ceiling with it; at the default 512 MiB budget it is `2^24` `f64`
    /// elements, the value this field was fixed at before it followed the
    /// budget. Set `Some(n)` only to pin a ceiling that must *not* follow the
    /// budget. [`Self::resolved_max_local_matrix_elements`] returns the value
    /// a run actually enforces.
    pub max_local_matrix_elements: Option<usize>,
    /// Maximum elements in any prepared or output node core, or `None` (the
    /// default) to derive the ceiling from [`Self::max_working_bytes`] exactly
    /// as [`Self::max_local_matrix_elements`] does.
    ///
    /// [`Self::resolved_max_core_elements`] returns the enforced value.
    pub max_core_elements: Option<usize>,
    /// Maximum elements in one cached directed frame, or `None` (the default)
    /// to derive the ceiling from [`Self::max_working_bytes`] exactly as
    /// [`Self::max_local_matrix_elements`] does.
    ///
    /// This bounds a single frame. The frame cache retains one frame per input
    /// per directed edge, so [`Self::max_frame_bytes`] is what bounds the
    /// cache as a whole. [`Self::resolved_max_frame_elements`] returns the
    /// enforced value.
    pub max_frame_elements: Option<usize>,
    /// Maximum logical bytes retained by the directed-frame cache, across every
    /// input and every directed edge, plus the pivot-search candidate-frame
    /// cache that shares this budget. Default: 256 MiB.
    ///
    /// Checked before each frame allocation, so an over-budget run is refused
    /// rather than reaching the ceiling and then reporting it. The candidate
    /// cache degrades instead of refusing: once it would push the combined
    /// total over this ceiling, new candidates are still computed but simply
    /// not cached. Counts the caches' owned payload, not allocator or process
    /// overhead.
    pub max_frame_bytes: usize,
    /// Maximum logical bytes retained by immutable component samples. Default: 256 MiB.
    pub max_sample_arena_bytes: usize,
    /// Maximum estimated temporary working storage. Default: 512 MiB.
    ///
    /// This is the governing budget for one local update's live buffers, and
    /// every element ceiling left unset follows it: raising this field raises
    /// [`Self::max_local_matrix_elements`], [`Self::max_core_elements`], and
    /// [`Self::max_frame_elements`] in step, each to a quarter of the budget
    /// in elements of the run's scalar type. A ceiling set explicitly keeps
    /// overriding the budget in either direction.
    ///
    /// Checks candidate records before enumeration and charges frame and LUCI
    /// phases separately, including the caller's simultaneously live data.
    /// Counts conservative logical storage, not allocator overhead or
    /// provider-private workspace; this field is not a process RSS bound.
    ///
    /// The retention budgets are separate and do not follow this one, because
    /// they bound what is kept *between* updates rather than what one update
    /// may allocate: [`Self::max_frame_bytes`],
    /// [`Self::message_cache_max_bytes`], and
    /// [`Self::max_sample_arena_bytes`].
    pub max_working_bytes: usize,
    /// Edge traversal strategy. Default: continuous minimum-retracing walk.
    pub traversal_strategy: TreeAciTraversalStrategy,
    /// Experimental: whether a local update also offers the edge's current
    /// pivots as candidates. Default: `false`.
    ///
    /// A local update searches the rows formed by the source node's local
    /// coordinate times its other bonds' candidate sets, and the columns
    /// formed the same way on the target node. Once a neighbouring update has
    /// replaced one of those candidate sets, an edge's own current pivots can
    /// fall outside that grid, and the update can then lose them. With this
    /// option they are appended as extra rows and columns of the search, after
    /// the grid, as `TensorCrossInterpolation.jl` does with its previous pivot
    /// sets when nesting is not strict (#1273). Retained pivots already in the
    /// grid are not repeated.
    ///
    /// The extra rows and columns only take part in the pivot search: the
    /// stored cores keep the grid's rows and columns. Their frames are already
    /// stored, so each costs one operator evaluation per entry of its row or
    /// column and no extra contraction. They count toward
    /// [`Self::max_candidate_rows`], [`Self::max_candidate_cols`], and
    /// [`Self::max_local_matrix_elements`].
    ///
    /// Known limitation, and the reason it is off by default: a pivot chosen
    /// among the retained rows or columns is not a row or column of the core
    /// written for it, so the bond leaves the pivot basis that later commits
    /// and the returned tree otherwise keep (#1449, #1450). The approximation
    /// stays a valid interpolation of the sampled local matrices, but the
    /// returned tree is then not guaranteed to be in the pivot basis.
    pub retain_pivots: bool,
}

impl<V: TreeAciNode> Default for TreeAciOptions<V> {
    fn default() -> Self {
        Self {
            max_sweeps: 20,
            min_sweeps: 2,
            max_bond_dim: None,
            tolerance: 1.0e-12,
            scale_tolerance: true,
            initial_guess: None,
            rng_seed: 0,
            root: None,
            enable_global_guard: true,
            message_cache_max_bytes: 256 << 20,
            nsearch_global_pivots: 5,
            max_nglobal_pivots: 5,
            nsweeps_global_search: 100,
            global_tolerance_margin: 10.0,
            max_candidate_rows: 1 << 20,
            max_candidate_cols: 1 << 20,
            max_local_matrix_elements: None,
            max_core_elements: None,
            max_frame_elements: None,
            max_frame_bytes: 256 << 20,
            max_sample_arena_bytes: 256 << 20,
            max_working_bytes: 512 << 20,
            traversal_strategy: TreeAciTraversalStrategy::default(),
            retain_pivots: false,
        }
    }
}

impl<V: TreeAciNode> TreeAciOptions<V> {
    /// These options for node type `W`, without an initial guess or a root,
    /// the two fields that name nodes.
    ///
    /// The exhaustive destructuring makes a new field a compile error here
    /// until it is carried over.
    pub(crate) fn for_nodes<W: TreeAciNode>(&self) -> TreeAciOptions<W> {
        let Self {
            max_sweeps,
            min_sweeps,
            max_bond_dim,
            tolerance,
            scale_tolerance,
            rng_seed,
            enable_global_guard,
            message_cache_max_bytes,
            nsearch_global_pivots,
            max_nglobal_pivots,
            nsweeps_global_search,
            global_tolerance_margin,
            max_candidate_rows,
            max_candidate_cols,
            max_local_matrix_elements,
            max_core_elements,
            max_frame_elements,
            max_frame_bytes,
            max_sample_arena_bytes,
            max_working_bytes,
            traversal_strategy,
            retain_pivots,
            initial_guess: _,
            root: _,
        } = self;
        TreeAciOptions {
            max_sweeps: *max_sweeps,
            min_sweeps: *min_sweeps,
            max_bond_dim: *max_bond_dim,
            tolerance: *tolerance,
            scale_tolerance: *scale_tolerance,
            rng_seed: *rng_seed,
            enable_global_guard: *enable_global_guard,
            message_cache_max_bytes: *message_cache_max_bytes,
            nsearch_global_pivots: *nsearch_global_pivots,
            max_nglobal_pivots: *max_nglobal_pivots,
            nsweeps_global_search: *nsweeps_global_search,
            global_tolerance_margin: *global_tolerance_margin,
            max_candidate_rows: *max_candidate_rows,
            max_candidate_cols: *max_candidate_cols,
            max_local_matrix_elements: *max_local_matrix_elements,
            max_core_elements: *max_core_elements,
            max_frame_elements: *max_frame_elements,
            max_frame_bytes: *max_frame_bytes,
            max_sample_arena_bytes: *max_sample_arena_bytes,
            max_working_bytes: *max_working_bytes,
            traversal_strategy: *traversal_strategy,
            retain_pivots: *retain_pivots,
            initial_guess: None,
            root: None,
        }
    }

    pub(crate) fn tolerance_policy(&self) -> TolerancePolicy {
        TolerancePolicy {
            tolerance: self.tolerance,
            relative: self.scale_tolerance,
        }
    }

    /// Element ceiling a run with scalar `T` enforces for a local candidate
    /// matrix.
    ///
    /// Returns [`Self::max_local_matrix_elements`] when it is set, and the
    /// budget-derived ceiling otherwise.
    ///
    /// # Returns
    ///
    /// The ceiling in elements of `T`, which is what
    /// [`TreeAciError::ResourceLimit`](crate::TreeAciError::ResourceLimit)
    /// reports as `limit` for the `local matrix elements` resource.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treeaci::TreeAciOptions;
    ///
    /// let mut options = TreeAciOptions::<usize>::default();
    /// assert_eq!(options.resolved_max_local_matrix_elements::<f64>(), 1 << 24);
    ///
    /// // The ceiling follows the budget instead of silently overriding it.
    /// options.max_working_bytes *= 4;
    /// assert_eq!(options.resolved_max_local_matrix_elements::<f64>(), 1 << 26);
    ///
    /// // An explicit ceiling still wins, in either direction.
    /// options.max_local_matrix_elements = Some(1024);
    /// assert_eq!(options.resolved_max_local_matrix_elements::<f64>(), 1024);
    /// ```
    pub fn resolved_max_local_matrix_elements<T: TreeAciScalar>(&self) -> usize {
        self.max_local_matrix_elements
            .unwrap_or_else(|| self.derived_element_ceiling::<T>())
    }

    /// Element ceiling a run with scalar `T` enforces for one node core.
    ///
    /// Returns [`Self::max_core_elements`] when it is set, and the
    /// budget-derived ceiling otherwise.
    ///
    /// # Returns
    ///
    /// The ceiling in elements of `T`, reported as `limit` for the
    /// `core elements` resource.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treeaci::TreeAciOptions;
    ///
    /// let mut options = TreeAciOptions::<usize>::default();
    /// assert_eq!(options.resolved_max_core_elements::<f64>(), 1 << 24);
    ///
    /// // Complex runs get the same number of *bytes*, not of elements.
    /// assert_eq!(
    ///     options.resolved_max_core_elements::<num_complex::Complex64>(),
    ///     1 << 23
    /// );
    ///
    /// options.max_core_elements = Some(64);
    /// assert_eq!(options.resolved_max_core_elements::<f64>(), 64);
    /// ```
    pub fn resolved_max_core_elements<T: TreeAciScalar>(&self) -> usize {
        self.max_core_elements
            .unwrap_or_else(|| self.derived_element_ceiling::<T>())
    }

    /// Element ceiling a run with scalar `T` enforces for one cached directed
    /// frame.
    ///
    /// Returns [`Self::max_frame_elements`] when it is set, and the
    /// budget-derived ceiling otherwise.
    ///
    /// # Returns
    ///
    /// The ceiling in elements of `T`, reported as `limit` for the
    /// `frame elements` resource. It bounds one frame; the cache as a whole is
    /// bounded by [`Self::max_frame_bytes`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treeaci::TreeAciOptions;
    ///
    /// let mut options = TreeAciOptions::<usize>::default();
    /// assert_eq!(options.resolved_max_frame_elements::<f64>(), 1 << 24);
    ///
    /// options.max_working_bytes /= 2;
    /// assert_eq!(options.resolved_max_frame_elements::<f64>(), 1 << 23);
    /// ```
    pub fn resolved_max_frame_elements<T: TreeAciScalar>(&self) -> usize {
        self.max_frame_elements
            .unwrap_or_else(|| self.derived_element_ceiling::<T>())
    }

    /// Elements of `T` one object may claim from the working budget.
    ///
    /// The floor of one element keeps a budget smaller than a single scalar
    /// from deriving a zero ceiling, which would refuse every allocation
    /// including the ones the prepared minimum needs;
    /// [`crate::TreeAciError::InvalidOption`] already refuses an explicit zero.
    fn derived_element_ceiling<T: TreeAciScalar>(&self) -> usize {
        (self.max_working_bytes / (WORKING_BUDGET_OBJECT_SHARE * size_of::<T>())).max(1)
    }
}

#[cfg(test)]
mod tests;
