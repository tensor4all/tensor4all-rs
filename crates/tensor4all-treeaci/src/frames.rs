//! Exact per-input contractions for immutable directed component samples.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::mem::size_of;
use std::ops::Index;
use std::rc::Rc;

use tensor4all_core::{DynIndex, IdxTensor, IndexLike};
use tensor4all_tensorbackend::Matrix;

use crate::exec::Exec;
use tensor4all_treetn::TreeTN;

use crate::{
    problem::{
        checked_product, enforce_limit, DirectedEdgeId, LocalPhysicalPlan, PreparedTreeProblem,
    },
    samples::{CandidateSets, ComponentSample, SampleArena, SampleId},
    Result, TreeAciError, TreeAciNode, TreeAciScalar,
};

#[cfg(feature = "diagnostics")]
use crate::problem::DirectedEdge;
#[cfg(feature = "diagnostics")]
use tensor4all_treetn::diagnostics;

#[cfg(feature = "diagnostics")]
struct FrameKernelTimer {
    started: std::time::Instant,
    setup: bool,
}

#[cfg(feature = "diagnostics")]
impl FrameKernelTimer {
    fn new(setup: bool) -> Self {
        Self {
            started: std::time::Instant::now(),
            setup,
        }
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for FrameKernelTimer {
    fn drop(&mut self) {
        let elapsed = u64::try_from(self.started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        diagnostics::record_kernel(diagnostics::KernelDiagnostics {
            setup_ns: if self.setup { elapsed } else { 0 },
            accumulate_ns: if self.setup { 0 } else { elapsed },
            ..Default::default()
        });
    }
}

type OrientedCoreCache<T> = Rc<RefCell<HashMap<DirectedEdgeId, Rc<Matrix<T>>>>>;

fn checked_sum(terms: &[usize], context: &'static str) -> Result<usize> {
    terms.iter().try_fold(0usize, |sum, &term| {
        sum.checked_add(term)
            .ok_or(TreeAciError::SizeOverflow { context })
    })
}

/// Every simultaneously live scalar buffer of one arbitrary-degree incoming
/// batch, in elements.
///
/// The charge covers, for a directed edge whose source node has `q` incoming
/// components with bond dimensions `incoming_dims` and distinct candidate
/// counts `counts`:
///
/// * one packed frame matrix per incoming component (`d_k * n_k`);
/// * the one gathered core block of the first contraction step
///   (`outgoing_dim * d_0`) and that step's per-block product
///   (`outgoing_dim * n_0`);
/// * every intermediate stage buffer
///   (`outgoing_dim * prod_{j<=k} n_j * prod_{j>k} d_j` for each step `k`),
///   the last of which is the returned cross-product batch.
///
/// This is deliberately a sum, not a peak: the two-incoming kernel this
/// generalizes has always charged the same conservative sum, so
/// [`two_incoming_scratch_elements`] is exactly this function at `q = 2` and
/// the degree-two working-byte contract is unchanged.
///
/// # Errors
///
/// Returns [`TreeAciError::SizeOverflow`] when any Cartesian dimension or the
/// total charge overflows `usize`, and [`TreeAciError::InternalInvariant`]
/// when `incoming_dims` and `counts` disagree in length.
fn multi_incoming_scratch_elements(
    outgoing_dim: usize,
    incoming_dims: &[usize],
    counts: &[usize],
) -> Result<usize> {
    if incoming_dims.len() != counts.len() {
        return Err(TreeAciError::InternalInvariant {
            message: "incoming scratch estimate has mismatched dimension and count lists",
        });
    }
    let degree = incoming_dims.len();
    let mut terms = Vec::with_capacity(2 * degree + 2);
    for (dim, count) in incoming_dims.iter().zip(counts) {
        terms.push(checked_product(
            [*dim, *count],
            "incoming batch frame matrix",
        )?);
    }
    if degree > 0 {
        terms.push(checked_product(
            [outgoing_dim, incoming_dims[0]],
            "incoming batch core matrix",
        )?);
        terms.push(checked_product(
            [outgoing_dim, counts[0]],
            "incoming batch stage slice",
        )?);
    }
    for step in 0..degree {
        let mut factors = Vec::with_capacity(degree + 1);
        factors.push(outgoing_dim);
        factors.extend_from_slice(&counts[..=step]);
        factors.extend_from_slice(&incoming_dims[step + 1..]);
        terms.push(checked_product(factors, "incoming batch stage matrix")?);
    }
    checked_sum(&terms, "incoming batch scratch elements")
}

/// The degree-two specialization of [`multi_incoming_scratch_elements`],
/// retained as the named entry point of the exactly-two-incoming kernel.
fn two_incoming_scratch_elements(
    outgoing_dim: usize,
    incoming_dim_1: usize,
    incoming_dim_2: usize,
    n1: usize,
    n2: usize,
) -> Result<usize> {
    multi_incoming_scratch_elements(outgoing_dim, &[incoming_dim_1, incoming_dim_2], &[n1, n2])
}

fn enforce_frame_working_elements<T: TreeAciScalar, V: TreeAciNode>(
    problem: &PreparedTreeProblem<V>,
    elements: usize,
) -> Result<()> {
    enforce_frame_working_elements_with_extra_bytes::<T, V>(problem, elements, 0)
}

fn enforce_frame_working_elements_with_extra_bytes<T: TreeAciScalar, V: TreeAciNode>(
    problem: &PreparedTreeProblem<V>,
    elements: usize,
    extra_bytes: usize,
) -> Result<()> {
    let bytes = elements
        .checked_mul(size_of::<T>())
        .and_then(|bytes| bytes.checked_add(extra_bytes))
        .ok_or(TreeAciError::SizeOverflow {
            context: "candidate frame working bytes",
        })?;
    enforce_limit("working bytes", bytes, problem.max_working_bytes)
}

/// Whether `elements` scalars fit what is left of the working-byte budget after
/// `reserved_bytes`, without raising an error.
///
/// The arbitrary-degree routing contract needs to *choose* a route rather
/// than reject a request, so an overflowing or over-budget estimate reports
/// `false` here and the caller falls back to the scalar path.
///
/// `reserved_bytes` is what the *caller's* own live buffers already claim for
/// the duration of the call, so the route chosen here is affordable in the
/// aggregate and not merely in isolation; see
/// [`InputFrameStore::candidate_frames_for_edge`].
fn frame_working_elements_fit<T: TreeAciScalar, V: TreeAciNode>(
    problem: &PreparedTreeProblem<V>,
    elements: usize,
    reserved_bytes: usize,
) -> bool {
    elements
        .checked_mul(size_of::<T>())
        .and_then(|bytes| bytes.checked_add(reserved_bytes))
        .is_some_and(|bytes| bytes <= problem.max_working_bytes)
}

// [AI Supplied] Test-only A/B switch for aggregate candidate-cache cost.
#[cfg(test)]
fn candidate_cache_enabled() -> bool {
    std::env::var("T4A_TREEACI_DISABLE_CANDIDATE_CACHE").as_deref() != Ok("1")
}

#[cfg(not(test))]
fn candidate_cache_enabled() -> bool {
    true
}

/// Test-only counter of scalar contraction invocations via the
/// memoized `FrameBuilder::compute` path, used to prove
/// `InputFrameStore::extend` recomputes only newly interned samples (see
/// `frames::tests::extend_recomputes_only_the_newly_interned_samples`).
///
/// `thread_local!`, not a process-global `static`: Rust's default test
/// harness runs each `#[test]` fn on its own thread, so a `static` counter
/// is shared -- and raced on -- by every test in the binary that happens to
/// execute concurrently and touch this code path, not just the one test
/// that means to read it.
#[cfg(test)]
pub(crate) mod debug_stats {
    use std::cell::Cell;

    thread_local! {
        static COMPUTE_CALLS: Cell<u64> = const { Cell::new(0) };
        static SCALAR_COMPUTE_CALLS: Cell<u64> = const { Cell::new(0) };
        static BATCHED_COMPUTE_CALLS: Cell<u64> = const { Cell::new(0) };
        static MEMO_HIT_COPIES: Cell<u64> = const { Cell::new(0) };
        static CORE_ELEMENT_READS: Cell<u64> = const { Cell::new(0) };
        static AXIS_LOOKUPS: Cell<u64> = const { Cell::new(0) };
    }

    /// Records how many prepared-core elements a contraction route reads.
    ///
    /// Recorded once per gather or per scalar contraction call, from the
    /// shape that call is about to walk, so the inner reduction loops keep
    /// their exact pre-instrumentation form and the `#713`/`#718` timing
    /// measurements are not perturbed by a per-element counter.
    pub(crate) fn record_core_element_reads(count: usize) {
        CORE_ELEMENT_READS.with(|total| total.set(total.get().saturating_add(count as u64)));
    }

    pub(crate) fn core_element_reads() -> u64 {
        CORE_ELEMENT_READS.with(Cell::get)
    }

    pub(crate) fn record_axis_lookup() {
        AXIS_LOOKUPS.with(|count| count.set(count.get() + 1));
    }

    pub(crate) fn axis_lookups() -> u64 {
        AXIS_LOOKUPS.with(Cell::get)
    }

    pub(crate) fn record_scalar_compute_call() {
        COMPUTE_CALLS.with(|count| count.set(count.get() + 1));
        SCALAR_COMPUTE_CALLS.with(|count| count.set(count.get() + 1));
    }

    pub(crate) fn record_batched_compute_call() {
        COMPUTE_CALLS.with(|count| count.set(count.get() + 1));
        BATCHED_COMPUTE_CALLS.with(|count| count.set(count.get() + 1));
    }

    pub(crate) fn compute_calls() -> u64 {
        COMPUTE_CALLS.with(Cell::get)
    }

    pub(crate) fn scalar_compute_calls() -> u64 {
        SCALAR_COMPUTE_CALLS.with(Cell::get)
    }

    pub(crate) fn batched_compute_calls() -> u64 {
        BATCHED_COMPUTE_CALLS.with(Cell::get)
    }

    pub(crate) fn record_memo_hit_copy() {
        MEMO_HIT_COPIES.with(|count| count.set(count.get() + 1));
    }

    pub(crate) fn memo_hit_copies() -> u64 {
        MEMO_HIT_COPIES.with(Cell::get)
    }

    pub(crate) fn old_values_copied() -> usize {
        crate::state::profile_debug_stats::snapshot().frame_extension_old_values_copied
    }

    pub(crate) fn new_values_copied() -> usize {
        crate::state::profile_debug_stats::snapshot().frame_extension_new_values_copied
    }

    pub(crate) fn reset() {
        COMPUTE_CALLS.with(|count| count.set(0));
        SCALAR_COMPUTE_CALLS.with(|count| count.set(0));
        BATCHED_COMPUTE_CALLS.with(|count| count.set(0));
        MEMO_HIT_COPIES.with(|count| count.set(0));
        CORE_ELEMENT_READS.with(|count| count.set(0));
        AXIS_LOOKUPS.with(|count| count.set(0));
    }
}

/// Test-only routing counters for the arbitrary-degree (three-or-more
/// incoming) candidate-frame route, used to prove which of the two
/// documented routes a degree-`q >= 3` group actually took (see
/// `InputFrameStore::candidate_frames_for_edge_multi_incoming`'s routing
/// contract). `thread_local!` for the same reason as `debug_stats` below.
#[cfg(test)]
pub(crate) mod multi_incoming_debug_stats {
    use std::cell::Cell;

    thread_local! {
        static BATCHED_GROUPS: Cell<u64> = const { Cell::new(0) };
        static SCALAR_GROUPS: Cell<u64> = const { Cell::new(0) };
    }

    pub(crate) fn record_batched_group() {
        BATCHED_GROUPS.with(|count| count.set(count.get() + 1));
    }

    pub(crate) fn record_scalar_group() {
        SCALAR_GROUPS.with(|count| count.set(count.get() + 1));
    }

    pub(crate) fn batched_groups() -> u64 {
        BATCHED_GROUPS.with(Cell::get)
    }

    pub(crate) fn scalar_groups() -> u64 {
        SCALAR_GROUPS.with(Cell::get)
    }

    pub(crate) fn reset() {
        BATCHED_GROUPS.with(|count| count.set(0));
        SCALAR_GROUPS.with(|count| count.set(0));
    }
}

/// Test-only hit/miss counters for the candidate-frame cache, used to prove
/// repeated candidate lookups actually hit the cache (see
/// `frames::tests::candidate_frame_hits_the_cache_on_a_repeated_lookup`).
/// `thread_local!` for the same reason as `debug_stats` above.
#[cfg(test)]
pub(crate) mod candidate_debug_stats {
    use std::cell::Cell;

    thread_local! {
        static HITS: Cell<u64> = const { Cell::new(0) };
        static MISSES: Cell<u64> = const { Cell::new(0) };
    }

    pub(crate) fn record_hit() {
        HITS.with(|count| count.set(count.get() + 1));
    }

    pub(crate) fn record_miss() {
        MISSES.with(|count| count.set(count.get() + 1));
    }

    pub(crate) fn hits() -> u64 {
        HITS.with(Cell::get)
    }

    pub(crate) fn misses() -> u64 {
        MISSES.with(Cell::get)
    }

    pub(crate) fn reset() {
        HITS.with(|count| count.set(0));
        MISSES.with(|count| count.set(0));
    }
}

#[derive(Clone, Debug)]
pub(crate) struct DirectedFrame<T> {
    pub(crate) sample_count: usize,
    pub(crate) bond_dim: usize,
    /// An optional immutable prefix retained by a cut-local extension.
    ///
    /// The prefix is kept as an `Rc` instead of being copied into `values` when
    /// an append-only sample arena grows. This makes a grown frame a persistent
    /// frame segment: old rows remain addressable and only the newly interned
    /// rows consume a new payload allocation. This is an **[AI Supplied]**
    /// storage design; numerical equivalence is established by the differential
    /// frame tests.
    base: Option<Rc<DirectedFrame<T>>>,
    /// Sample-major values for this frame segment, so one sample's bond vector
    /// is contiguous. For a full frame this contains every row; for a grown
    /// frame it contains rows in `base.sample_count..sample_count`.
    pub(crate) values: Vec<T>,
}

impl<T: TreeAciScalar> DirectedFrame<T> {
    fn row_slice(&self, sample: SampleId) -> &[T] {
        if let Some(base) = &self.base {
            if sample < base.sample_count {
                return base.row_slice(sample);
            }
            let start = (sample - base.sample_count) * self.bond_dim;
            return &self.values[start..start + self.bond_dim];
        }
        let start = sample * self.bond_dim;
        &self.values[start..start + self.bond_dim]
    }

    fn row(&self, sample: SampleId) -> Vec<T> {
        self.row_slice(sample).to_vec()
    }
}

/// Compact identity for the common leaf, chain, and trivalent-tree cases.
///
/// The directed edge already fixes the ordered incoming-edge identities, so
/// only their immutable sample IDs belong in the key after that order has
/// been validated. Nodes with three or more incoming cuts deliberately skip
/// this optional cache: retaining an arbitrary `Vec<usize>` key would make
/// every hot lookup hash and allocate an unbounded multi-index.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum CandidateIncomingKey {
    None,
    One(SampleId),
    Two(SampleId, SampleId),
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct CandidateCacheKey {
    input: usize,
    directed_edge: DirectedEdgeId,
    local_coordinate: usize,
    incoming: CandidateIncomingKey,
}

impl CandidateCacheKey {
    /// Whether every incoming sample the key names lies below `kept[edge]`
    /// on its edge; `false` for an edge unknown to `problem`.
    fn names_only_kept<V: TreeAciNode>(
        &self,
        problem: &PreparedTreeProblem<V>,
        kept: &[usize],
    ) -> bool {
        let Some(directed) = problem.directed_edges.get(self.directed_edge) else {
            return false;
        };
        let named = match self.incoming {
            CandidateIncomingKey::None => [None, None],
            CandidateIncomingKey::One(sample) => [Some(sample), None],
            CandidateIncomingKey::Two(first, second) => [Some(first), Some(second)],
        };
        named
            .iter()
            .zip([0, 1])
            .all(|(sample, position)| match sample {
                None => true,
                Some(sample) => directed
                    .incoming_to_from
                    .get(position)
                    .and_then(|incoming| kept.get(*incoming))
                    .is_some_and(|kept| sample < kept),
            })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PackedCandidateFrameLayout {
    BondByCandidate,
    CandidateByBond,
}

/// Column-major storage for a set of candidate frame vectors.
///
/// Each packed column contains one complete frame vector. `candidate_order`
/// records which input candidate each column represents, so grouping and
/// cache lookups cannot silently change candidate order while eliminating the
/// old `Vec<Vec<T>>` intermediate.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PackedCandidateFrames<T> {
    bond_dim: usize,
    candidate_order: Vec<usize>,
    layout: PackedCandidateFrameLayout,
    values: Vec<T>,
}

impl<T> PackedCandidateFrames<T> {
    #[cfg(test)]
    fn try_new(bond_dim: usize, candidate_order: Vec<usize>, values: Vec<T>) -> Result<Self> {
        Self::try_new_with_layout(
            bond_dim,
            candidate_order,
            values,
            PackedCandidateFrameLayout::BondByCandidate,
        )
    }

    fn try_new_with_layout(
        bond_dim: usize,
        candidate_order: Vec<usize>,
        values: Vec<T>,
        layout: PackedCandidateFrameLayout,
    ) -> Result<Self> {
        let candidate_count = candidate_order.len();
        let expected = bond_dim
            .checked_mul(candidate_count)
            .ok_or(TreeAciError::SizeOverflow {
                context: "packed candidate frame elements",
            })?;
        if values.len() != expected {
            return Err(TreeAciError::InternalInvariant {
                message: "packed candidate frame payload has the wrong length",
            });
        }
        Ok(Self {
            bond_dim,
            candidate_order,
            layout,
            values,
        })
    }

    pub(crate) fn bond_dim(&self) -> usize {
        self.bond_dim
    }

    pub(crate) fn candidate_count(&self) -> usize {
        self.candidate_order.len()
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.candidate_count()
    }

    #[cfg(test)]
    fn candidate_order(&self) -> &[usize] {
        &self.candidate_order
    }

    #[cfg(test)]
    pub(crate) fn as_col_major_slice(&self) -> &[T] {
        &self.values
    }

    fn column(&self, packed_column: usize) -> &[T] {
        let start = packed_column * self.bond_dim;
        &self.values[start..start + self.bond_dim]
    }

    #[cfg(test)]
    fn column_for_candidate(&self, candidate: usize) -> Option<&[T]> {
        self.candidate_order
            .iter()
            .position(|&value| value == candidate)
            .map(|column| self.column(column))
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &[T]> {
        self.values.chunks_exact(self.bond_dim.max(1))
    }

    #[cfg(test)]
    pub(crate) fn to_candidate_vecs(&self) -> Vec<Vec<T>>
    where
        T: Clone,
    {
        let candidate_count = self.candidate_count();
        (0..candidate_count)
            .map(|candidate| match self.layout {
                PackedCandidateFrameLayout::BondByCandidate => self.column(candidate).to_vec(),
                PackedCandidateFrameLayout::CandidateByBond => (0..self.bond_dim)
                    .map(|bond| self.values[candidate + candidate_count * bond].clone())
                    .collect(),
            })
            .collect()
    }

    pub(crate) fn into_bond_by_candidate_matrix(self) -> Matrix<T>
    where
        T: Copy + Default,
    {
        let bond_dim = self.bond_dim;
        let candidate_count = self.candidate_count();
        match self.layout {
            PackedCandidateFrameLayout::BondByCandidate => {
                Matrix::from_col_major_vec(bond_dim, candidate_count, self.values)
            }
            PackedCandidateFrameLayout::CandidateByBond => {
                self.into_transposed_matrix(bond_dim, candidate_count)
            }
        }
    }

    /// Transposes the packed candidate columns into a matrix whose rows are
    /// candidates and whose columns are bond coordinates. This is one flat
    /// layout conversion at the dense-matrix boundary; it does not recreate
    /// per-candidate vectors.
    pub(crate) fn into_candidate_by_bond_matrix(self) -> Matrix<T>
    where
        T: Copy + Default,
    {
        let candidate_count = self.candidate_count();
        let bond_dim = self.bond_dim;
        match self.layout {
            PackedCandidateFrameLayout::CandidateByBond => {
                Matrix::from_col_major_vec(candidate_count, bond_dim, self.values)
            }
            PackedCandidateFrameLayout::BondByCandidate => {
                self.into_transposed_matrix(candidate_count, bond_dim)
            }
        }
    }

    fn into_transposed_matrix(self, nrows: usize, ncols: usize) -> Matrix<T>
    where
        T: Copy + Default,
    {
        let mut values = vec![T::default(); self.values.len()];
        for col in 0..ncols {
            for row in 0..nrows {
                values[row + nrows * col] = self.values[col + ncols * row];
            }
        }
        Matrix::from_col_major_vec(nrows, ncols, values)
    }
}

fn pack_candidate_results<T: TreeAciScalar>(
    bond_dim: usize,
    candidate_order: Vec<usize>,
    results: Vec<Option<Rc<[T]>>>,
    layout: PackedCandidateFrameLayout,
) -> Result<PackedCandidateFrames<T>> {
    let candidate_count = candidate_order.len();
    #[cfg(feature = "diagnostics")]
    let _kernel_timer = FrameKernelTimer::new(false);
    if results.len() != candidate_count {
        return Err(TreeAciError::InternalInvariant {
            message: "packed candidate result count differs from its order mapping",
        });
    }
    let expected = bond_dim
        .checked_mul(candidate_count)
        .ok_or(TreeAciError::SizeOverflow {
            context: "packed candidate result elements",
        })?;
    let mut values = vec![T::default(); expected];
    for (candidate, result) in results.into_iter().enumerate() {
        let result = result.ok_or(TreeAciError::InternalInvariant {
            message: "packed candidate result was left unfilled",
        })?;
        if result.len() != bond_dim {
            return Err(TreeAciError::InternalInvariant {
                message: "packed candidate result has the wrong bond dimension",
            });
        }
        match layout {
            PackedCandidateFrameLayout::BondByCandidate => {
                let start = candidate * bond_dim;
                values[start..start + bond_dim].copy_from_slice(&result);
            }
            PackedCandidateFrameLayout::CandidateByBond => {
                for (bond, value) in result.iter().copied().enumerate() {
                    values[candidate + candidate_count * bond] = value;
                }
            }
        }
    }
    PackedCandidateFrames::try_new_with_layout(bond_dim, candidate_order, values, layout)
}

impl<T> Index<usize> for PackedCandidateFrames<T> {
    type Output = [T];

    fn index(&self, index: usize) -> &Self::Output {
        self.column(index)
    }
}

impl<'a, T> IntoIterator for &'a PackedCandidateFrames<T> {
    type Item = &'a [T];
    type IntoIter = std::slice::ChunksExact<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.chunks_exact(self.bond_dim.max(1))
    }
}

impl<T: PartialEq> PartialEq<Vec<Vec<T>>> for PackedCandidateFrames<T> {
    fn eq(&self, other: &Vec<Vec<T>>) -> bool {
        self.candidate_count() == other.len()
            && self
                .iter()
                .zip(other)
                .all(|(packed, scalar)| packed == scalar.as_slice())
    }
}

fn cached_oriented_core<T>(
    cache: &OrientedCoreCache<T>,
    directed_edge: DirectedEdgeId,
    build: impl FnOnce() -> Matrix<T>,
) -> (Rc<Matrix<T>>, bool) {
    if let Some(core) = cache.borrow().get(&directed_edge).cloned() {
        return (core, false);
    }
    let core = Rc::new(build());
    cache.borrow_mut().insert(directed_edge, Rc::clone(&core));
    (core, true)
}

#[derive(Clone, Debug)]
pub(crate) struct InputFrameStore<T> {
    pub(crate) frames: Vec<Vec<Rc<DirectedFrame<T>>>>,
    cores: Vec<Rc<Vec<PreparedCore<T>>>>,
    /// Lazily prepared oriented core matrices, shared by frame construction,
    /// candidate evaluation, and append-only extensions for one input.
    oriented_core_cache: Vec<OrientedCoreCache<T>>,
    /// Number of retained directed frames, across every input and edge.
    records: usize,
    /// Logical payload bytes retained by those frames.
    ///
    /// The cache's own accounting, not an allocator or process measurement:
    /// `sample_count * bond_dim * size_of::<T>()` summed over what is retained.
    retained_bytes: usize,
    /// Memoized `candidate_frame` results, keyed by candidate identity. Each
    /// payload is an `Rc`-owned frame slice so cache hits do not clone a
    /// candidate vector before the caller's packed batch is assembled.
    ///
    /// Unlike `frames`, these candidates are usually never interned into a
    /// `SampleArena` (most are proposed, not selected, by one pivot search),
    /// so they cannot ride the arena's own deduplication. Persisted across
    /// `extend` calls (i.e. across the whole run, not just one local update)
    /// because the same candidate identity recurs across sweeps and across
    /// neighbouring edges once ranks stabilize -- see
    /// `docs/worklogs/2026-08-18-treeaci-message-cache-prototype.md`'s
    /// second #646 continuation for the measured duplication rate (45-65%
    /// of calls). Shares `retained_bytes`'s budget against
    /// `PreparedTreeProblem::max_frame_bytes`: once the combined total would
    /// exceed it, new candidates are still computed but simply not cached,
    /// rather than evicting or erroring.
    ///
    /// `Rc`-shared rather than deep-cloned on `extend`: `extend` runs once
    /// per directed-edge commit, so a deep clone here would reintroduce the
    /// same `O(edges)`-work-repeated-`O(edges)`-times shape this file's
    /// `extend` was written to eliminate for `frames`, just relocated to the
    /// candidate cache instead. An initial deep-clone version was measured
    /// to be a net regression at chi=128 for exactly this reason; see the
    /// worklog for the before/after numbers.
    candidate_cache: Rc<RefCell<HashMap<CandidateCacheKey, Rc<[T]>>>>,
    candidate_cache_bytes: Rc<std::cell::Cell<usize>>,
}

#[derive(Clone, Debug)]
struct PreparedCore<T> {
    indices: Vec<DynIndex>,
    dims: Vec<usize>,
    strides: Vec<usize>,
    values: Vec<T>,
}

impl<T: TreeAciScalar> InputFrameStore<T> {
    pub(crate) fn from_samples<V: TreeAciNode>(
        inputs: &[TreeTN<IdxTensor, V>],
        problem: &PreparedTreeProblem<V>,
        arena: &SampleArena,
        exec: &mut crate::exec::Exec<'_, '_>,
    ) -> Result<Self> {
        Self::build_or_extend(inputs, problem, arena, None, None, exec)
    }

    /// Extends this store to cover every sample now retained by `arena`,
    /// reusing every already-computed frame instead of recomputing it.
    ///
    /// `SampleArena` is append-only and its `SampleId`s are immutable (see
    /// `samples.rs`): a sample already interned when this store was built
    /// names exactly the same component forever. Only samples interned since
    /// then need a fresh scalar contraction call. This is the fix for
    /// the root cause in
    /// `docs/worklogs/2026-08-18-treeaci-message-cache-prototype.md`'s update
    /// on `commit_edge_proposal`: that call site previously discarded this
    /// store and rebuilt every sample on every directed edge from scratch
    /// after every single-edge commit, `O(edges)` work repeated `O(edges)`
    /// times per sweep.
    pub(crate) fn extend<V: TreeAciNode>(
        &self,
        inputs: &[TreeTN<IdxTensor, V>],
        problem: &PreparedTreeProblem<V>,
        arena: &SampleArena,
        exec: &mut crate::exec::Exec<'_, '_>,
    ) -> Result<Self> {
        let previous_counts = self
            .frames
            .iter()
            .map(|edges| edges.iter().map(|frame| frame.sample_count).collect())
            .collect::<Vec<Vec<_>>>();
        self.extend_new_samples(inputs, problem, arena, &previous_counts, exec)
    }

    /// Extends the store using the explicitly supplied append-only prefix
    /// counts.
    ///
    /// `previous_counts[input][edge]` must equal the number of rows retained
    /// by `self.frames[input][edge]`. Only rows in each newly grown range are
    /// contracted and allocated; unchanged edges are `Rc`-shared and grown
    /// edges retain their old prefix through [`DirectedFrame::base`]. The
    /// explicit counts are an internal transaction seam so callers can stage
    /// an arena extension without treating a whole-store rebuild as the
    /// default. The seam and its cost policy are **[AI Supplied]** and are
    /// guarded by complete differential tests.
    pub(crate) fn extend_new_samples<V: TreeAciNode>(
        &self,
        inputs: &[TreeTN<IdxTensor, V>],
        problem: &PreparedTreeProblem<V>,
        arena: &SampleArena,
        previous_counts: &[Vec<usize>],
        exec: &mut crate::exec::Exec<'_, '_>,
    ) -> Result<Self> {
        if previous_counts.len() != self.frames.len()
            || inputs.len() != self.frames.len()
            || self.cores.len() != self.frames.len()
            || self.oriented_core_cache.len() != self.frames.len()
        {
            return Err(TreeAciError::InternalInvariant {
                message: "frame extension prefix counts differ from input count",
            });
        }
        let edge_count = problem.directed_edges.len();
        for (input_index, (counts, frames)) in previous_counts.iter().zip(&self.frames).enumerate()
        {
            if counts.len() != edge_count || frames.len() != edge_count {
                return Err(TreeAciError::InternalInvariant {
                    message: "frame extension prefix counts differ from directed edge count",
                });
            }
            for (edge, (&count, frame)) in counts.iter().zip(frames).enumerate() {
                if count != frame.sample_count {
                    return Err(TreeAciError::InternalInvariant {
                        message: "frame extension prefix count disagrees with stored frame",
                    });
                }
                let current = arena.directed_record_count(edge)?;
                if count > current {
                    return Err(TreeAciError::InternalInvariant {
                        message: "frame extension prefix exceeds the sample arena",
                    });
                }
            }
            let _ = inputs
                .get(input_index)
                .ok_or(TreeAciError::InternalInvariant {
                    message: "frame extension is missing an input tensor",
                })?;
        }
        Self::build_or_extend(
            inputs,
            problem,
            arena,
            Some(self),
            Some(previous_counts),
            exec,
        )
    }

    fn build_or_extend<V: TreeAciNode>(
        inputs: &[TreeTN<IdxTensor, V>],
        problem: &PreparedTreeProblem<V>,
        arena: &SampleArena,
        existing: Option<&Self>,
        previous_counts: Option<&[Vec<usize>]>,
        exec: &mut crate::exec::Exec<'_, '_>,
    ) -> Result<Self> {
        #[cfg(test)]
        let extension_profile = existing.is_some();
        #[cfg(test)]
        let extension_setup_started = std::time::Instant::now();
        let edge_count = problem.directed_edges.len();
        let sample_counts = (0..edge_count)
            .map(|edge| arena.directed_record_count(edge))
            .collect::<Result<Vec<_>>>()?;
        let frame_order = &problem.directed_dependency_order;
        let mut all_inputs = Vec::with_capacity(inputs.len());
        let mut all_cores = Vec::with_capacity(inputs.len());
        let mut all_oriented_core_caches = Vec::with_capacity(inputs.len());
        // `max_frame_elements` bounds one frame; this cache keeps one per input
        // per directed edge, so without an aggregate the retained total grows as
        // inputs x directed_edges x that per-frame ceiling. Accumulated and
        // checked before each allocation, so an over-budget run is refused
        // rather than reaching the ceiling first.
        let mut retained_bytes = 0usize;
        let mut records = 0usize;
        #[cfg(test)]
        if extension_profile {
            crate::state::profile_debug_stats::record(|stats| {
                stats.frame_extension_calls += 1;
                stats.frame_extension_setup += extension_setup_started.elapsed();
            });
        }
        for (input_index, input) in inputs.iter().enumerate() {
            #[cfg(test)]
            let input_setup_started = std::time::Instant::now();
            let existing_input = existing.and_then(|store| store.frames.get(input_index));
            let cores = match existing.and_then(|store| store.cores.get(input_index)) {
                Some(cores) => Rc::clone(cores),
                None => Rc::new(prepare_cores::<T, V>(input, problem, exec)?),
            };
            let oriented_core_cache =
                match existing.and_then(|store| store.oriented_core_cache.get(input_index)) {
                    Some(cache) => Rc::clone(cache),
                    None => Rc::new(RefCell::new(HashMap::new())),
                };
            // Every directed edge gets a memo spine, including the ones this
            // call will reuse wholesale: a grown edge's `compute_batch`
            // priming recursion walks its ancestor chain regardless of
            // whether those ancestor edges are themselves being rebuilt, and
            // `FrameBuilder::compute` needs a slot to memoize each pulled or
            // computed row into. A spine slot is one `Option<Vec<T>>`
            // (a pointer triple), negligible next to the `bond_dim`-wide row
            // it would hold; the reused edges' spines are allocated at full
            // length exactly like every other edge's -- they just stay
            // `None`-filled unless something reads through them.
            //
            // What is deliberately NOT done here any more is the eager seed
            // loop this function used to run: copying every already-known
            // sample's row out of `existing_input` into `memo` up front, for
            // every edge, on every call. That copy was measured at chi=256 to
            // be 17.5% of total ACI wall time, all of it pure data movement.
            // `existing_frames` below replaces it with a lazy pull that only
            // fires for a row something actually reads.
            let memo = sample_counts
                .iter()
                .map(|&count| vec![None; count])
                .collect::<Vec<_>>();
            #[cfg(test)]
            if extension_profile {
                crate::state::profile_debug_stats::record(|stats| {
                    stats.frame_extension_memo_slots += sample_counts.iter().sum::<usize>();
                });
            }
            let mut builder = FrameBuilder {
                input,
                #[cfg(test)]
                input_index,
                problem,
                arena,
                cores,
                oriented_core_cache: Rc::clone(&oriented_core_cache),
                memo,
                existing_frames: existing_input.map(Vec::as_slice),
            };
            let bond_dims = (0..edge_count)
                .map(|edge| builder.outgoing_bond(edge).map(IndexLike::dim))
                .collect::<Result<Vec<_>>>()?;
            #[cfg(test)]
            if extension_profile {
                crate::state::profile_debug_stats::record(|stats| {
                    stats.frame_extension_setup += input_setup_started.elapsed();
                });
            }

            // Pass 1: account for every edge (in edge-index order, so the
            // running `retained_bytes` total and the point at which a
            // resource limit trips are exactly what they were before this
            // function was restructured), then either reuse the previous
            // store's frame for that edge or record that it needs
            // materialization.
            //
            // Results are written into a pre-sized, edge-indexed slot vector
            // rather than pushed: the reuse decision happens here but
            // reconstruction happens in pass 2 below, and two independent
            // `push` sequences over two differently-filtered loops would
            // interleave the two kinds of edge out of edge order.
            let mut input_frames: Vec<Option<Rc<DirectedFrame<T>>>> = vec![None; edge_count];
            let mut frame_elements = vec![0usize; edge_count];
            let mut known_samples = vec![0usize; edge_count];
            #[cfg(test)]
            let scan_started = std::time::Instant::now();
            for edge in 0..edge_count {
                let sample_count = sample_counts[edge];
                let bond_dim = bond_dims[edge];
                let elements =
                    sample_count
                        .checked_mul(bond_dim)
                        .ok_or(TreeAciError::SizeOverflow {
                            context: "directed frame elements",
                        })?;
                frame_elements[edge] = elements;
                if elements > problem.max_frame_elements {
                    return Err(TreeAciError::ResourceLimit {
                        resource: "frame elements",
                        requested: elements,
                        limit: problem.max_frame_elements,
                    });
                }
                let frame_bytes =
                    elements
                        .checked_mul(size_of::<T>())
                        .ok_or(TreeAciError::SizeOverflow {
                            context: "directed frame bytes",
                        })?;
                retained_bytes =
                    retained_bytes
                        .checked_add(frame_bytes)
                        .ok_or(TreeAciError::SizeOverflow {
                            context: "retained frame bytes",
                        })?;
                if retained_bytes > problem.max_frame_bytes {
                    return Err(TreeAciError::ResourceLimit {
                        resource: "frame bytes",
                        requested: retained_bytes,
                        limit: problem.max_frame_bytes,
                    });
                }
                records = records.checked_add(1).ok_or(TreeAciError::SizeOverflow {
                    context: "retained frame count",
                })?;

                let previous = existing_input.and_then(|frames| frames.get(edge));
                let known = previous_counts
                    .and_then(|counts| counts.get(input_index))
                    .and_then(|counts| counts.get(edge))
                    .copied()
                    .unwrap_or_else(|| previous.map_or(0, |frame| frame.sample_count));
                if known > sample_count {
                    return Err(TreeAciError::InternalInvariant {
                        message: "stored frame prefix exceeds the sample arena",
                    });
                }
                if previous.is_some_and(|frame| frame.bond_dim != bond_dim) {
                    return Err(TreeAciError::InternalInvariant {
                        message: "stored frame prefix has a different bond dimension",
                    });
                }
                known_samples[edge] = known;
                // `SampleArena` is append-only with immutable `SampleId`s (see
                // `samples.rs`), so an unchanged sample count means an
                // identical, identically-ordered sample set: the previous
                // store's frame for this edge is already exactly the frame
                // this store needs. Share it instead of recomputing or even
                // re-copying it -- no `compute_batch` call, no memo fill, no
                // fresh buffer. The bytes/records accounted above still
                // count: this store's `frames` genuinely retains them.
                if let Some(previous) = previous.filter(|frame| {
                    frame.sample_count == sample_count && frame.bond_dim == bond_dim
                }) {
                    input_frames[edge] = Some(Rc::clone(previous));
                    continue;
                }
            }
            #[cfg(test)]
            if extension_profile {
                let reused = input_frames.iter().filter(|frame| frame.is_some()).count();
                crate::state::profile_debug_stats::record(|stats| {
                    stats.frame_extension_scan += scan_started.elapsed();
                    stats.frame_extension_scanned_edges += edge_count;
                    stats.frame_extension_reused_edges += reused;
                    stats.frame_extension_grown_edges += edge_count - reused;
                });
            }

            // Materialize missing edges only after their incoming frame
            // dependencies have been materialized. The old edge-index order
            // could call `compute_batch` on an edge before its single-
            // incoming ancestor; that edge then reached the ancestor through
            // scalar priming, defeating the batched path on the ancestor's
            // first materialization. `frame_order` is a topological order of
            // this directed-frame dependency graph, so a single-incoming
            // ancestor is fully batched before it is read by its dependent.
            #[cfg(test)]
            let compute_started = std::time::Instant::now();
            for &edge in frame_order {
                if input_frames[edge].is_some() {
                    continue;
                }
                builder.compute_batch(edge, known_samples[edge]..sample_counts[edge], exec)?;
            }
            #[cfg(test)]
            if extension_profile {
                crate::state::profile_debug_stats::record(|stats| {
                    stats.frame_extension_compute += compute_started.elapsed();
                });
            }

            // Pass 2: rebuild only the edges pass 1 left empty (grown or
            // brand new). Reused edges keep the `Rc` pass 1 put in their slot
            // and are not touched.
            #[cfg(test)]
            let rebuild_started = std::time::Instant::now();
            for edge in 0..edge_count {
                if input_frames[edge].is_some() {
                    continue;
                }
                let sample_count = sample_counts[edge];
                let bond_dim = bond_dims[edge];
                let previous = existing_input.and_then(|frames| frames.get(edge));
                #[cfg(test)]
                if extension_profile {
                    crate::state::profile_debug_stats::record(|stats| {
                        stats.frame_extension_new_values_copied +=
                            (sample_count - known_samples[edge]) * bond_dim;
                    });
                }
                let new_elements = (sample_count - known_samples[edge])
                    .checked_mul(bond_dim)
                    .ok_or(TreeAciError::SizeOverflow {
                        context: "new directed frame elements",
                    })?;
                let mut data = Vec::with_capacity(new_elements);
                for slot in &mut builder.memo[edge][known_samples[edge]..sample_count] {
                    // Only newly interned rows are materialized here. Old rows
                    // remain in `previous` and are addressed through the
                    // persistent prefix rather than copied into this vector.
                    let values = std::mem::take(slot).ok_or(TreeAciError::InternalInvariant {
                        message: "new directed frame memoization left a sample uncomputed",
                    })?;
                    if values.len() != bond_dim {
                        return Err(TreeAciError::InternalInvariant {
                            message: "computed frame length differs from cut bond dimension",
                        });
                    }
                    data.extend(values);
                }
                input_frames[edge] = Some(Rc::new(DirectedFrame {
                    base: previous.cloned(),
                    sample_count,
                    bond_dim,
                    values: data,
                }));
            }
            #[cfg(test)]
            if extension_profile {
                crate::state::profile_debug_stats::record(|stats| {
                    stats.frame_extension_rebuild += rebuild_started.elapsed();
                });
            }

            #[cfg(test)]
            let finalize_started = std::time::Instant::now();
            let input_frames = input_frames
                .into_iter()
                .map(|frame| {
                    frame.ok_or(TreeAciError::InternalInvariant {
                        message: "directed frame reconstruction left an edge unfilled",
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            all_inputs.push(input_frames);
            all_cores.push(builder.cores);
            all_oriented_core_caches.push(oriented_core_cache);
            #[cfg(test)]
            if extension_profile {
                crate::state::profile_debug_stats::record(|stats| {
                    stats.frame_extension_finalize += finalize_started.elapsed();
                });
            }
        }
        let (candidate_cache, candidate_cache_bytes) = match existing {
            Some(store) => (
                Rc::clone(&store.candidate_cache),
                Rc::clone(&store.candidate_cache_bytes),
            ),
            None => (Rc::new(RefCell::new(HashMap::new())), Rc::new(Cell::new(0))),
        };
        let combined_bytes = retained_bytes.checked_add(candidate_cache_bytes.get());
        if combined_bytes.is_none_or(|bytes| bytes > problem.max_frame_bytes) {
            // Base frames are mandatory; candidate frames are only a reusable
            // acceleration. Growth of the arena can therefore reclaim the
            // optional cache before publishing a store whose combined
            // retained payload exceeds `max_frame_bytes`.
            candidate_cache.borrow_mut().clear();
            candidate_cache_bytes.set(0);
        }
        Ok(Self {
            frames: all_inputs,
            cores: all_cores,
            oriented_core_cache: all_oriented_core_caches,
            records,
            retained_bytes,
            candidate_cache,
            candidate_cache_bytes,
        })
    }

    /// Number of retained directed frames.
    pub(crate) fn records(&self) -> usize {
        self.records
    }

    /// Logical payload bytes retained by directed and candidate frames.
    pub(crate) fn retained_bytes(&self) -> usize {
        self.retained_bytes
            .saturating_add(self.candidate_cache_bytes.get())
    }

    #[cfg(test)]
    pub(crate) fn cache_debug_totals(&self) -> (usize, usize, usize) {
        (
            self.retained_bytes,
            self.candidate_cache.borrow().len(),
            self.candidate_cache_bytes.get(),
        )
    }

    fn cache_candidate_if_fits(
        &self,
        problem: &PreparedTreeProblem<impl TreeAciNode>,
        key: CandidateCacheKey,
        values: Rc<[T]>,
    ) {
        if !candidate_cache_enabled() {
            return;
        }
        let Some(entry_bytes) = values
            .len()
            .checked_mul(size_of::<T>())
            .and_then(|bytes| bytes.checked_add(size_of::<CandidateCacheKey>()))
        else {
            return;
        };
        let candidate_bytes = self.candidate_cache_bytes.get();
        let Some(projected) = self
            .retained_bytes
            .checked_add(candidate_bytes)
            .and_then(|bytes| bytes.checked_add(entry_bytes))
        else {
            return;
        };
        if projected <= problem.max_frame_bytes {
            if let std::collections::hash_map::Entry::Vacant(entry) =
                self.candidate_cache.borrow_mut().entry(key)
            {
                // Duplicate candidates in one batched call are all cache
                // misses during grouping. `entry` hashes once and ensures
                // their shared key is stored and charged only once.
                entry.insert(values);
                self.candidate_cache_bytes
                    .set(candidate_bytes + entry_bytes);
            }
        }
    }

    /// Drops every memoized candidate frame that names an incoming sample at
    /// or past `kept[edge]` on its edge, and its charge.
    ///
    /// The memo is keyed by sample ids, and a sample-arena rollback to `kept`
    /// (see [`crate::samples::SampleArenaCheckpoint::record_counts`]) hands
    /// those ids out again for other samples. Call it with the counts of every
    /// rollback after which frames over the removed samples may have been
    /// memoized. An entry on an unknown edge is dropped as well.
    pub(crate) fn forget_candidates_past<V: TreeAciNode>(
        &self,
        problem: &PreparedTreeProblem<V>,
        kept: &[usize],
    ) {
        let mut freed = 0usize;
        self.candidate_cache.borrow_mut().retain(|key, values| {
            let keep = key.names_only_kept(problem, kept);
            if !keep {
                freed = freed.saturating_add(
                    values
                        .len()
                        .saturating_mul(size_of::<T>())
                        .saturating_add(size_of::<CandidateCacheKey>()),
                );
            }
            keep
        });
        self.candidate_cache_bytes
            .set(self.candidate_cache_bytes.get().saturating_sub(freed));
    }

    /// Whether every memoized candidate frame names only incoming samples
    /// below `kept[edge]` on their edges.
    #[cfg(test)]
    pub(crate) fn candidate_cache_names_only_kept(
        &self,
        problem: &PreparedTreeProblem<impl TreeAciNode>,
        kept: &[usize],
    ) -> bool {
        self.candidate_cache
            .borrow()
            .keys()
            .all(|key| key.names_only_kept(problem, kept))
    }

    fn cached_candidate(&self, key: &CandidateCacheKey) -> Option<Rc<[T]>> {
        candidate_cache_enabled()
            .then(|| self.candidate_cache.borrow().get(key).cloned())
            .flatten()
    }

    fn candidate_cache_key<V: TreeAciNode>(
        &self,
        problem: &PreparedTreeProblem<V>,
        input: usize,
        directed_edge: DirectedEdgeId,
        candidate: &ComponentSample,
    ) -> Result<Option<CandidateCacheKey>> {
        let directed =
            problem
                .directed_edges
                .get(directed_edge)
                .ok_or(TreeAciError::InternalInvariant {
                    message: "candidate cache references an unknown directed edge",
                })?;
        if candidate
            .incoming
            .iter()
            .map(|(edge, _)| *edge)
            .ne(directed.incoming_to_from.iter().copied())
        {
            return Err(TreeAciError::InternalInvariant {
                message: "candidate cache key has the wrong ordered incoming branches",
            });
        }
        let incoming = match candidate.incoming.as_slice() {
            [] => CandidateIncomingKey::None,
            [(_, sample)] => CandidateIncomingKey::One(*sample),
            [(_, first), (_, second)] => CandidateIncomingKey::Two(*first, *second),
            // INVARIANT: the general-degree scalar contraction remains
            // correct without retention; candidate row/column limits bound
            // its work. Skipping this optional cache avoids an unbounded
            // vector-valued key in a persistent hot-path HashMap.
            _ => return Ok(None),
        };
        Ok(Some(CandidateCacheKey {
            input,
            directed_edge,
            local_coordinate: candidate.local_coordinate,
            incoming,
        }))
    }

    /// Peak scratch for candidates produced by `enumerate_candidates`,
    /// excluding the returned vectors. That enumerator emits the complete
    /// local-coordinate/incoming-sample Cartesian product, so its group sizes
    /// are available directly from `candidate_sets`; no hot-path regrouping or
    /// hashing is needed merely to enforce the working-byte limit.
    ///
    /// The estimate reports the route
    /// [`Self::candidate_frames_for_edge`] will actually take: the batched
    /// kernel's live buffers for one and two incoming components, and for
    /// three or more the batched charge when the complete Cartesian cross
    /// fits the budget left after `reserved_bytes`, and the per-candidate
    /// scalar charge when it does not (see
    /// [`Self::candidate_frames_for_edge_multi_incoming`]'s routing
    /// contract). This keeps the local update's pre-flight budget and the
    /// kernel's own routing decision from disagreeing.
    ///
    /// # Arguments
    ///
    /// * `reserved_bytes` - what the caller's own live buffers claim for the
    ///   duration of the candidate-frame call, and therefore what is *not*
    ///   available to the batched route. Pass the same value to
    ///   [`Self::candidate_frames_for_edge`], or the two will disagree.
    ///
    /// # Errors
    ///
    /// Returns [`TreeAciError::InternalInvariant`] when the directed edge,
    /// node position, or a candidate set is unknown, and
    /// [`TreeAciError::SizeOverflow`] on checked scratch arithmetic.
    pub(crate) fn enumerated_candidate_frame_scratch_elements<V: TreeAciNode>(
        &self,
        problem: &PreparedTreeProblem<V>,
        input: usize,
        directed_edge: DirectedEdgeId,
        candidate_sets: &CandidateSets,
        reserved_bytes: usize,
    ) -> Result<usize> {
        let directed =
            problem
                .directed_edges
                .get(directed_edge)
                .ok_or(TreeAciError::InternalInvariant {
                    message: "candidate frame references an unknown directed edge",
                })?;
        let outgoing_dim = self.bond_dim(input, directed_edge)?;
        let node =
            *problem
                .node_positions
                .get(&directed.from)
                .ok_or(TreeAciError::InternalInvariant {
                    message: "candidate source has no prepared node position",
                })?;

        match directed.incoming_to_from.as_slice() {
            [] => Ok(0),
            [incoming_edge] => {
                let incoming_dim = self.bond_dim(input, *incoming_edge)?;
                let count = candidate_sets
                    .ids
                    .get(*incoming_edge)
                    .ok_or(TreeAciError::InternalInvariant {
                        message: "candidate sets are missing an incoming directed edge",
                    })?
                    .len();
                checked_sum(
                    &[
                        checked_product(
                            [outgoing_dim, problem.physical[node].local_dim, incoming_dim],
                            "single-incoming candidate core matrix",
                        )?,
                        checked_product(
                            [incoming_dim, count],
                            "single-incoming candidate frame matrix",
                        )?,
                        checked_product(
                            [outgoing_dim, problem.physical[node].local_dim, count],
                            "single-incoming candidate output matrix",
                        )?,
                    ],
                    "single-incoming candidate scratch elements",
                )
            }
            [incoming_edge_1, incoming_edge_2] => {
                let incoming_dim_1 = self.bond_dim(input, *incoming_edge_1)?;
                let incoming_dim_2 = self.bond_dim(input, *incoming_edge_2)?;
                let n1 = candidate_sets
                    .ids
                    .get(*incoming_edge_1)
                    .ok_or(TreeAciError::InternalInvariant {
                        message: "candidate sets are missing the first incoming directed edge",
                    })?
                    .len();
                let n2 = candidate_sets
                    .ids
                    .get(*incoming_edge_2)
                    .ok_or(TreeAciError::InternalInvariant {
                        message: "candidate sets are missing the second incoming directed edge",
                    })?
                    .len();
                two_incoming_scratch_elements(outgoing_dim, incoming_dim_1, incoming_dim_2, n1, n2)
            }
            // Three or more incoming components: report the peak of the
            // route `candidate_frames_for_edge_multi_incoming` will actually
            // take for this edge, so the local update's pre-flight budget and
            // the kernel's own routing decision cannot disagree. The batched
            // charge covers the complete Cartesian candidate cross and every
            // intermediate stage; the scalar charge is the previous
            // per-candidate incoming frame slices.
            incoming_edges => {
                let mut incoming_dims = Vec::with_capacity(incoming_edges.len());
                let mut counts = Vec::with_capacity(incoming_edges.len());
                for &edge in incoming_edges {
                    incoming_dims.push(self.bond_dim(input, edge)?);
                    counts.push(
                        candidate_sets
                            .ids
                            .get(edge)
                            .ok_or(TreeAciError::InternalInvariant {
                                message: "candidate sets are missing an incoming directed edge",
                            })?
                            .len(),
                    );
                }
                let scalar =
                    checked_sum(&incoming_dims, "scalar candidate incoming frame elements")?;
                let batched =
                    multi_incoming_scratch_elements(outgoing_dim, &incoming_dims, &counts)
                        .ok()
                        .filter(|elements| {
                            frame_working_elements_fit::<T, V>(problem, *elements, reserved_bytes)
                        });
                Ok(batched.unwrap_or(scalar))
            }
        }
    }

    pub(crate) fn bond_dim(&self, input: usize, directed_edge: DirectedEdgeId) -> Result<usize> {
        self.frames
            .get(input)
            .and_then(|edges| edges.get(directed_edge))
            .map(|frame| frame.bond_dim)
            .ok_or(TreeAciError::InternalInvariant {
                message: "frame dimension lookup references an unknown input or directed edge",
            })
    }

    fn frame_slice(
        &self,
        input: usize,
        directed_edge: DirectedEdgeId,
        sample: SampleId,
    ) -> Result<&[T]> {
        let frame = self
            .frames
            .get(input)
            .and_then(|edges| edges.get(directed_edge))
            .ok_or(TreeAciError::InternalInvariant {
                message: "frame lookup references an unknown input or directed edge",
            })?;
        if sample >= frame.sample_count {
            return Err(TreeAciError::InternalInvariant {
                message: "frame lookup references an unknown immutable sample ID",
            });
        }
        Ok(frame.row_slice(sample))
    }

    /// The stored frame of an interned sample: its row of the input's
    /// directed-edge frame, one value per bond axis.
    ///
    /// # Errors
    ///
    /// Returns [`TreeAciError::InternalInvariant`] for an unknown input,
    /// directed edge, or sample.
    pub(crate) fn sample_frame(
        &self,
        input: usize,
        directed_edge: DirectedEdgeId,
        sample: SampleId,
    ) -> Result<&[T]> {
        self.frame_slice(input, directed_edge, sample)
    }

    #[cfg(test)]
    pub(crate) fn frame_values(
        &self,
        input: usize,
        directed_edge: DirectedEdgeId,
        sample: SampleId,
    ) -> Result<Vec<T>> {
        Ok(self.frame_slice(input, directed_edge, sample)?.to_vec())
    }

    /// Computes every candidate's frame vector for one input and directed
    /// edge. Dispatches to a batched BLAS path when the edge's source node
    /// has exactly one incoming edge (one `mat_mul` call per distinct
    /// `local_coordinate`), exactly two incoming edges (see
    /// [`Self::candidate_frames_for_edge_two_incoming`] and
    /// [`two_incoming_core_matrix_batched`]), or three or more incoming edges
    /// (see [`Self::candidate_frames_for_edge_multi_incoming`] and
    /// [`incoming_batch_matrix`], which generalize the exactly-two-incoming
    /// decomposition to arbitrary degree -- issues #671 and #713 and
    /// `docs/worklogs/2026-08-22-treeaci-branch-batched-frames.md`). A leaf
    /// edge (zero incoming edges) keeps the scalar [`Self::candidate_frame`]
    /// path, whose contraction is a plain gather that batching cannot
    /// improve, and so does any three-or-more-incoming group whose requested
    /// candidates are not a complete cross or whose intermediates do not fit
    /// the working-byte budget.
    /// Leaves use the compact candidate cache; 3+-incoming candidates skip
    /// it because their exact identity would require an unbounded vector key.
    ///
    /// The batched path also consults `candidate_cache` per candidate before
    /// grouping it into a BLAS call. A one-off instrumented run of
    /// `tree_elementwise` on a 24-node `separated_two_peak_tree` chain (see
    /// Task 4's report) measured a 0% candidate-cache hit rate for that
    /// workload, unlike the 45-65% this file's `candidate_cache` doc cites
    /// from an older worklog measurement. The check is kept anyway: it costs
    /// one `HashMap` lookup per candidate against an `O(bond_dim)`-or-larger
    /// BLAS contraction, negligible even when it never hits, and it keeps
    /// this path's cache semantics identical to the scalar
    /// [`Self::candidate_frame`] path it replaces for other workloads or
    /// call patterns where reuse may still occur.
    /// Candidate frames for one directed edge, packed bond-major.
    ///
    /// # Arguments
    ///
    /// * `reserved_bytes` - bytes of `max_working_bytes` the caller's own live
    ///   buffers hold for the duration of this call. An arbitrary-degree edge
    ///   routes to its batched kernel only when that kernel's live buffers fit
    ///   the budget that remains, so a caller already holding most of the
    ///   budget gets the cheaper-in-memory scalar route instead of an
    ///   aggregate overrun. Pass `0` when nothing else is live. The same value
    ///   must reach
    ///   [`Self::enumerated_candidate_frame_scratch_elements`], which is what
    ///   pre-charges this call.
    ///
    /// # Errors
    ///
    /// Propagates every failure of the selected kernel, including
    /// [`TreeAciError::InternalInvariant`] for an unknown edge or input and
    /// [`TreeAciError::SizeOverflow`] on checked dimension arithmetic.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn candidate_frames_for_edge<V: TreeAciNode>(
        &self,
        inputs: &[TreeTN<IdxTensor, V>],
        problem: &PreparedTreeProblem<V>,
        input: usize,
        directed_edge: DirectedEdgeId,
        candidates: &[ComponentSample],
        reserved_bytes: usize,
        exec: &mut crate::exec::Exec<'_, '_>,
    ) -> Result<PackedCandidateFrames<T>> {
        self.candidate_frames_for_edge_with_layout(
            inputs,
            problem,
            input,
            directed_edge,
            candidates,
            PackedCandidateFrameLayout::BondByCandidate,
            reserved_bytes,
            exec,
        )
    }

    /// The candidate-major counterpart of
    /// [`Self::candidate_frames_for_edge`], with the same `reserved_bytes`
    /// contract.
    ///
    /// # Errors
    ///
    /// Same errors as [`Self::candidate_frames_for_edge`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn candidate_frames_for_edge_rows<V: TreeAciNode>(
        &self,
        inputs: &[TreeTN<IdxTensor, V>],
        problem: &PreparedTreeProblem<V>,
        input: usize,
        directed_edge: DirectedEdgeId,
        candidates: &[ComponentSample],
        reserved_bytes: usize,
        exec: &mut crate::exec::Exec<'_, '_>,
    ) -> Result<PackedCandidateFrames<T>> {
        self.candidate_frames_for_edge_with_layout(
            inputs,
            problem,
            input,
            directed_edge,
            candidates,
            PackedCandidateFrameLayout::CandidateByBond,
            reserved_bytes,
            exec,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn candidate_frames_for_edge_with_layout<V: TreeAciNode>(
        &self,
        inputs: &[TreeTN<IdxTensor, V>],
        problem: &PreparedTreeProblem<V>,
        input: usize,
        directed_edge: DirectedEdgeId,
        candidates: &[ComponentSample],
        layout: PackedCandidateFrameLayout,
        reserved_bytes: usize,
        exec: &mut crate::exec::Exec<'_, '_>,
    ) -> Result<PackedCandidateFrames<T>> {
        let directed =
            problem
                .directed_edges
                .get(directed_edge)
                .ok_or(TreeAciError::InternalInvariant {
                    message: "candidate frame references an unknown directed edge",
                })?;
        if directed.incoming_to_from.len() == 2 {
            return self.candidate_frames_for_edge_two_incoming(
                inputs,
                problem,
                input,
                directed_edge,
                candidates,
                layout,
                exec,
            );
        }
        if directed.incoming_to_from.len() >= 3 {
            return self.candidate_frames_for_edge_multi_incoming(
                inputs,
                problem,
                input,
                directed_edge,
                candidates,
                layout,
                reserved_bytes,
                exec,
            );
        }
        if directed.incoming_to_from.is_empty() {
            let bond_dim = self.bond_dim(input, directed_edge)?;
            let mut results = Vec::with_capacity(candidates.len());
            let mut scalar_layout = None;
            for candidate in candidates {
                let values: Rc<[T]> = self
                    .candidate_frame(
                        inputs,
                        problem,
                        input,
                        directed_edge,
                        candidate,
                        &mut scalar_layout,
                    )?
                    .into();
                results.push(Some(values));
            }
            return pack_candidate_results(
                bond_dim,
                (0..candidates.len()).collect(),
                results,
                layout,
            );
        }

        let node =
            *problem
                .node_positions
                .get(&directed.from)
                .ok_or(TreeAciError::InternalInvariant {
                    message: "candidate source has no prepared node position",
                })?;
        let tree = inputs.get(input).ok_or(TreeAciError::InternalInvariant {
            message: "candidate frame references an unknown input",
        })?;
        let cores = self
            .cores
            .get(input)
            .ok_or(TreeAciError::InternalInvariant {
                message: "candidate frame has no prepared input cores",
            })?;
        let core = cores.get(node).ok_or(TreeAciError::InternalInvariant {
            message: "candidate frame source node has no prepared core",
        })?;
        let outgoing = outgoing_bond(tree, problem, directed_edge)?;
        let outgoing_axis = axis_of(&core.indices, outgoing)?;
        let physical = &problem.physical[node];
        let physical_axes = physical
            .indices
            .iter()
            .map(|index| axis_of(&core.indices, index))
            .collect::<Result<Vec<_>>>()?;
        let incoming_edge = directed.incoming_to_from[0];
        let incoming_bond = outgoing_bond(tree, problem, incoming_edge)?;
        let incoming_axis = axis_of(&core.indices, incoming_bond)?;
        let outgoing_dim = core.dims[outgoing_axis];
        let incoming_dim = core.dims[incoming_axis];

        // Contract all physical coordinates in one matrix multiplication.
        // `enumerate_candidates` emits their Cartesian product with incoming
        // sample IDs, so one `(outgoing * physical) x incoming` core matrix is
        // both simpler and substantially cheaper than one small BLAS dispatch
        // per physical coordinate.
        let mut pending: Vec<(usize, CandidateCacheKey)> = Vec::new();
        let mut results: Vec<Option<Rc<[T]>>> = vec![None; candidates.len()];
        #[cfg(feature = "diagnostics")]
        let diag_start = (std::time::Instant::now(), diagnostics::kernel_snapshot());
        #[cfg(feature = "diagnostics")]
        let (mut diag_hits, mut diag_misses) = (0u64, 0u64);
        #[cfg(test)]
        let cache_scan_started = std::time::Instant::now();
        for (candidate_index, candidate) in candidates.iter().enumerate() {
            let key = self
                .candidate_cache_key(problem, input, directed_edge, candidate)?
                .ok_or(TreeAciError::InternalInvariant {
                    message: "single-incoming candidate has no compact cache key",
                })?;
            if let Some(cached) = self.cached_candidate(&key) {
                #[cfg(test)]
                candidate_debug_stats::record_hit();
                #[cfg(feature = "diagnostics")]
                {
                    diag_hits += 1;
                }
                results[candidate_index] = Some(cached);
                continue;
            }
            #[cfg(test)]
            candidate_debug_stats::record_miss();
            #[cfg(feature = "diagnostics")]
            {
                diag_misses += 1;
            }
            if candidate.local_coordinate >= physical.local_dim
                || candidate.incoming.len() != 1
                || candidate.incoming[0].0 != incoming_edge
            {
                return Err(TreeAciError::InternalInvariant {
                    message: "single-incoming-edge candidate does not match its prepared component",
                });
            }
            pending.push((candidate_index, key));
        }
        #[cfg(test)]
        crate::state::profile_debug_stats::record(|stats| {
            stats.candidate_cache_scan += cache_scan_started.elapsed();
            stats.candidate_scan_items += candidates.len();
        });

        if !pending.is_empty() {
            #[cfg(test)]
            let group_setup_started = std::time::Instant::now();
            let mut incoming_ids = Vec::new();
            let mut incoming_positions = HashMap::new();
            for &(candidate_index, _) in &pending {
                let sample = candidates[candidate_index].incoming[0].1;
                incoming_positions.entry(sample).or_insert_with(|| {
                    incoming_ids.push(sample);
                    incoming_ids.len() - 1
                });
            }
            let scratch = checked_sum(
                &[
                    checked_product(
                        [outgoing_dim, physical.local_dim, incoming_dim],
                        "single-incoming candidate core matrix",
                    )?,
                    checked_product(
                        [incoming_dim, incoming_ids.len()],
                        "single-incoming candidate frame matrix",
                    )?,
                    checked_product(
                        [outgoing_dim, physical.local_dim, incoming_ids.len()],
                        "single-incoming candidate output matrix",
                    )?,
                ],
                "single-incoming candidate scratch elements",
            )?;
            let physical_offset_bytes = checked_product(
                [physical.local_dim, size_of::<usize>()],
                "single-incoming candidate physical-offset bytes",
            )?;
            enforce_frame_working_elements_with_extra_bytes::<T, V>(
                problem,
                scratch,
                physical_offset_bytes,
            )?;
            #[cfg(test)]
            crate::state::profile_debug_stats::record(|stats| {
                stats.candidate_group_setup += group_setup_started.elapsed();
            });
            #[cfg(test)]
            let core_pack_started = std::time::Instant::now();
            let (core_matrix, _core_was_packed) =
                cached_oriented_core(&self.oriented_core_cache[input], directed_edge, || {
                    single_incoming_all_physical_core_matrix(
                        core,
                        outgoing_axis,
                        incoming_axis,
                        physical,
                        &physical_axes,
                        outgoing_dim,
                        incoming_dim,
                    )
                });
            #[cfg(test)]
            if _core_was_packed {
                crate::state::profile_debug_stats::record(|stats| {
                    stats.candidate_core_pack += core_pack_started.elapsed();
                    stats.candidate_core_pack_calls += 1;
                    stats.candidate_core_pack_values +=
                        outgoing_dim * physical.local_dim * incoming_dim;
                });
            }
            #[cfg(test)]
            if _core_was_packed {
                crate::state::profile_debug_stats::record_core_pack_identity(
                    input,
                    directed_edge,
                    outgoing_dim * physical.local_dim * incoming_dim,
                );
            }
            #[cfg(test)]
            let frame_pack_started = std::time::Instant::now();
            let mut frame_data = Vec::with_capacity(incoming_dim * incoming_ids.len());
            for &sample in &incoming_ids {
                let values = self.frame_slice(input, incoming_edge, sample)?;
                if values.len() != incoming_dim {
                    return Err(TreeAciError::InternalInvariant {
                        message: "incoming frame length differs from its bond dimension",
                    });
                }
                frame_data.extend_from_slice(values);
            }
            let frame_matrix =
                Matrix::from_col_major_vec(incoming_dim, incoming_ids.len(), frame_data);
            #[cfg(test)]
            crate::state::profile_debug_stats::record(|stats| {
                stats.candidate_frame_pack += frame_pack_started.elapsed();
            });
            #[cfg(test)]
            let backend_started = std::time::Instant::now();
            // [AI Supplied] Test-only A/B for consuming the two ephemeral
            // matrices instead of copying them through borrowed `mat_mul`.
            #[cfg(test)]
            let batched = if std::env::var("T4A_TREEACI_USE_OWNED_LOCAL_MATMUL").as_deref()
                == Ok("1")
            {
                contract_prepared_core_batched_owned((*core_matrix).clone(), frame_matrix, exec)?
            } else {
                contract_prepared_core_batched(&core_matrix, &frame_matrix, exec)?
            };
            #[cfg(not(test))]
            let batched =
                contract_prepared_core_batched_owned((*core_matrix).clone(), frame_matrix, exec)?;
            #[cfg(test)]
            crate::state::profile_debug_stats::record(|stats| {
                stats.candidate_backend += backend_started.elapsed();
            });
            #[cfg(test)]
            let result_cache_started = std::time::Instant::now();
            for (candidate_index, key) in pending {
                let candidate = &candidates[candidate_index];
                let column = incoming_positions[&candidate.incoming[0].1];
                let values: Rc<[T]> = (0..outgoing_dim)
                    .map(|row| batched[[row + outgoing_dim * candidate.local_coordinate, column]])
                    .collect::<Vec<_>>()
                    .into();
                self.cache_candidate_if_fits(problem, key, Rc::clone(&values));
                results[candidate_index] = Some(values);
            }
            #[cfg(test)]
            crate::state::profile_debug_stats::record(|stats| {
                stats.candidate_result_cache += result_cache_started.elapsed();
            });
        }

        let packed = pack_candidate_results(
            outgoing_dim,
            (0..candidates.len()).collect(),
            results,
            layout,
        )?;

        #[cfg(feature = "diagnostics")]
        diagnostics_record_frame(
            tree,
            problem,
            directed,
            directed_edge,
            input,
            diag_start,
            diag_hits,
            diag_misses,
        );

        Ok(packed)
    }

    /// Arbitrary-degree counterpart to
    /// [`Self::candidate_frames_for_edge_two_incoming`], for directed edges
    /// whose source node has three or more incoming edges.
    ///
    /// # Routing contract
    ///
    /// Candidates are grouped by `local_coordinate` exactly as the one- and
    /// two-incoming paths group them, and each group takes one of exactly two
    /// documented routes:
    ///
    /// * the **batched** route, [`incoming_batch_matrix`], when the group's
    ///   complete Cartesian cross is no larger than the number of candidates
    ///   the caller actually asked for *and* every simultaneously live buffer
    ///   of that cross fits what is left of `max_working_bytes` after the
    ///   caller's own `reserved_bytes` ([`multi_incoming_scratch_elements`]);
    /// * the **scalar** route, the same
    ///   [`contract_core_slice`] accumulator used by
    ///   [`ScalarCoreLayout::contract`] and [`Self::candidate_frame`],
    ///   reusing the group's already resolved layout, otherwise.
    ///
    /// The cross-size condition is what keeps a sparse or diagonal candidate
    /// set from silently materializing the full edge cross: the batched
    /// kernel computes every combination, so it is used only where every
    /// combination was requested. `enumerate_candidates` always emits the
    /// complete cross, so production groups take the batched route whenever
    /// their intermediates are affordable. The budget condition selects a
    /// route instead of raising a limit error, so a tight budget degrades to
    /// the previous per-candidate cost rather than failing. It is evaluated
    /// against the budget that remains after the caller's `reserved_bytes`,
    /// so this degradation happens at exactly the boundary the caller's own
    /// aggregate pre-flight charges: the two cannot disagree in the direction
    /// that would overrun the budget (#726).
    ///
    /// Cache semantics are unchanged from the scalar route this replaces:
    /// three-or-more-incoming candidates are still never cached, because
    /// their exact identity would need an unbounded vector key
    /// ([`Self::candidate_cache_key`]).
    #[allow(clippy::too_many_arguments)]
    fn candidate_frames_for_edge_multi_incoming<V: TreeAciNode>(
        &self,
        inputs: &[TreeTN<IdxTensor, V>],
        problem: &PreparedTreeProblem<V>,
        input: usize,
        directed_edge: DirectedEdgeId,
        candidates: &[ComponentSample],
        layout: PackedCandidateFrameLayout,
        reserved_bytes: usize,
        exec: &mut crate::exec::Exec<'_, '_>,
    ) -> Result<PackedCandidateFrames<T>> {
        let directed =
            problem
                .directed_edges
                .get(directed_edge)
                .ok_or(TreeAciError::InternalInvariant {
                    message: "candidate frame references an unknown directed edge",
                })?;
        let node =
            *problem
                .node_positions
                .get(&directed.from)
                .ok_or(TreeAciError::InternalInvariant {
                    message: "candidate source has no prepared node position",
                })?;
        let tree = inputs.get(input).ok_or(TreeAciError::InternalInvariant {
            message: "candidate frame references an unknown input",
        })?;
        let cores = self
            .cores
            .get(input)
            .ok_or(TreeAciError::InternalInvariant {
                message: "candidate frame has no prepared input cores",
            })?;
        let core = cores.get(node).ok_or(TreeAciError::InternalInvariant {
            message: "candidate frame source node has no prepared core",
        })?;
        let outgoing = outgoing_bond(tree, problem, directed_edge)?;
        let outgoing_axis = axis_of(&core.indices, outgoing)?;
        let outgoing_dim = core.dims[outgoing_axis];
        let physical = &problem.physical[node];
        let physical_axes = physical
            .indices
            .iter()
            .map(|index| axis_of(&core.indices, index))
            .collect::<Result<Vec<_>>>()?;
        let incoming_edges = &directed.incoming_to_from;
        let mut incoming_axes = Vec::with_capacity(incoming_edges.len());
        let mut incoming_dims = Vec::with_capacity(incoming_edges.len());
        for &incoming_edge in incoming_edges {
            let incoming_bond = outgoing_bond(tree, problem, incoming_edge)?;
            let axis = axis_of(&core.indices, incoming_bond)?;
            incoming_axes.push(axis);
            incoming_dims.push(core.dims[axis]);
        }

        let mut groups: std::collections::BTreeMap<usize, Vec<usize>> =
            std::collections::BTreeMap::new();
        #[cfg(feature = "diagnostics")]
        let diag_start = (std::time::Instant::now(), diagnostics::kernel_snapshot());
        for (candidate_index, candidate) in candidates.iter().enumerate() {
            // The same ordered-incoming validation the scalar route performs
            // while deriving its (deliberately absent) cache key.
            if candidate.incoming.len() != incoming_edges.len()
                || candidate
                    .incoming
                    .iter()
                    .map(|(edge, _)| *edge)
                    .ne(incoming_edges.iter().copied())
            {
                return Err(TreeAciError::InternalInvariant {
                    message: "candidate cache key has the wrong ordered incoming branches",
                });
            }
            #[cfg(test)]
            candidate_debug_stats::record_miss();
            groups
                .entry(candidate.local_coordinate)
                .or_default()
                .push(candidate_index);
        }

        let mut results: Vec<Option<Rc<[T]>>> = vec![None; candidates.len()];
        for (local_coordinate, indices) in groups {
            let mut base_offset = 0usize;
            for (physical_axis, &axis) in physical_axes.iter().enumerate() {
                let wanted = (local_coordinate / physical.strides[physical_axis])
                    % physical.dims[physical_axis];
                base_offset += wanted * core.strides[axis];
            }

            let mut ids: Vec<Vec<SampleId>> = vec![Vec::new(); incoming_edges.len()];
            let mut positions: Vec<HashMap<SampleId, usize>> =
                vec![HashMap::new(); incoming_edges.len()];
            for &candidate_index in &indices {
                for (axis_index, &(_, sample)) in
                    candidates[candidate_index].incoming.iter().enumerate()
                {
                    positions[axis_index].entry(sample).or_insert_with(|| {
                        ids[axis_index].push(sample);
                        ids[axis_index].len() - 1
                    });
                }
            }
            let counts = ids.iter().map(Vec::len).collect::<Vec<_>>();
            let cross = checked_product(counts.iter().copied(), "multi-incoming candidate cross")?;
            let scratch = multi_incoming_scratch_elements(outgoing_dim, &incoming_dims, &counts)?;
            let batched = cross <= indices.len()
                && frame_working_elements_fit::<T, V>(problem, scratch, reserved_bytes);

            if !batched {
                #[cfg(test)]
                multi_incoming_debug_stats::record_scalar_group();
                // One bounded adapter per physical group, reused for every
                // scalar candidate and dropped before the next group's setup.
                let mut scalar_incoming = Vec::with_capacity(incoming_edges.len());
                for &candidate_index in &indices {
                    let candidate = &candidates[candidate_index];
                    scalar_incoming.clear();
                    for (&(edge, id), &axis) in candidate.incoming.iter().zip(&incoming_axes) {
                        scalar_incoming.push((axis, self.frame_slice(input, edge, id)?));
                    }
                    // This group already prepared its axes and fixed-physical
                    // offset. Reuse them for every scalar candidate instead
                    // of rediscovering bonds and layout on the fallback path.
                    let values =
                        contract_core_slice(core, outgoing_axis, base_offset, &scalar_incoming)?;
                    results[candidate_index] = Some(values.into());
                }
                continue;
            }

            #[cfg(test)]
            multi_incoming_debug_stats::record_batched_group();
            let mut frame_matrices = Vec::with_capacity(incoming_edges.len());
            for (axis_index, &incoming_edge) in incoming_edges.iter().enumerate() {
                let incoming_dim = incoming_dims[axis_index];
                let mut data = Vec::with_capacity(incoming_dim * counts[axis_index]);
                for &sample in &ids[axis_index] {
                    let values = self.frame_slice(input, incoming_edge, sample)?;
                    if values.len() != incoming_dim {
                        return Err(TreeAciError::InternalInvariant {
                            message: "incoming frame length differs from its bond dimension",
                        });
                    }
                    data.extend_from_slice(values);
                }
                frame_matrices.push(Matrix::from_col_major_vec(
                    incoming_dim,
                    counts[axis_index],
                    data,
                ));
            }

            let batch = incoming_batch_matrix(
                core,
                outgoing_axis,
                &incoming_axes,
                base_offset,
                &frame_matrices,
                exec,
            )?;
            let mut coordinates = vec![0usize; incoming_edges.len()];
            for &candidate_index in &indices {
                for (axis_index, &(_, sample)) in
                    candidates[candidate_index].incoming.iter().enumerate()
                {
                    coordinates[axis_index] = *positions[axis_index].get(&sample).ok_or(
                        TreeAciError::InternalInvariant {
                            message: "multi-incoming candidate lost its packed column",
                        },
                    )?;
                }
                results[candidate_index] = Some(batch.frame(&coordinates)?.into());
            }
        }

        let packed = pack_candidate_results(
            outgoing_dim,
            (0..candidates.len()).collect(),
            results,
            layout,
        )?;

        #[cfg(feature = "diagnostics")]
        diagnostics_record_frame(
            tree,
            problem,
            directed,
            directed_edge,
            input,
            diag_start,
            0,
            candidates.len() as u64,
        );

        Ok(packed)
    }

    /// Batched counterpart to [`Self::candidate_frames_for_edge`]'s
    /// single-incoming-edge path, for directed edges whose source node has
    /// exactly two incoming edges (every hub of a 3-valent tree branch
    /// point). Groups candidates by `local_coordinate` exactly as the
    /// single-incoming path does, then for each group gathers the distinct
    /// sample ids referenced on each incoming edge, builds one frame-vector
    /// matrix per incoming edge, and contracts both via
    /// [`two_incoming_core_matrix_batched`] in one shot -- computing the
    /// full cartesian product of the group's distinct incoming ids (a
    /// superset of the group's actual candidates whenever the group is not
    /// already the full product) and reading back only the entries the
    /// group's candidates actually need.
    #[allow(clippy::too_many_arguments)]
    fn candidate_frames_for_edge_two_incoming<V: TreeAciNode>(
        &self,
        inputs: &[TreeTN<IdxTensor, V>],
        problem: &PreparedTreeProblem<V>,
        input: usize,
        directed_edge: DirectedEdgeId,
        candidates: &[ComponentSample],
        layout: PackedCandidateFrameLayout,
        exec: &mut crate::exec::Exec<'_, '_>,
    ) -> Result<PackedCandidateFrames<T>> {
        let directed =
            problem
                .directed_edges
                .get(directed_edge)
                .ok_or(TreeAciError::InternalInvariant {
                    message: "candidate frame references an unknown directed edge",
                })?;
        let node =
            *problem
                .node_positions
                .get(&directed.from)
                .ok_or(TreeAciError::InternalInvariant {
                    message: "candidate source has no prepared node position",
                })?;
        let tree = inputs.get(input).ok_or(TreeAciError::InternalInvariant {
            message: "candidate frame references an unknown input",
        })?;
        let cores = self
            .cores
            .get(input)
            .ok_or(TreeAciError::InternalInvariant {
                message: "candidate frame has no prepared input cores",
            })?;
        let core = cores.get(node).ok_or(TreeAciError::InternalInvariant {
            message: "candidate frame source node has no prepared core",
        })?;
        let outgoing = outgoing_bond(tree, problem, directed_edge)?;
        let outgoing_axis = axis_of(&core.indices, outgoing)?;
        let physical = &problem.physical[node];
        let physical_axes = physical
            .indices
            .iter()
            .map(|index| axis_of(&core.indices, index))
            .collect::<Result<Vec<_>>>()?;
        let incoming_edge_1 = directed.incoming_to_from[0];
        let incoming_edge_2 = directed.incoming_to_from[1];
        let incoming_bond_1 = outgoing_bond(tree, problem, incoming_edge_1)?;
        let incoming_bond_2 = outgoing_bond(tree, problem, incoming_edge_2)?;
        let incoming_axis_1 = axis_of(&core.indices, incoming_bond_1)?;
        let incoming_axis_2 = axis_of(&core.indices, incoming_bond_2)?;
        let outgoing_dim = core.dims[outgoing_axis];
        let incoming_dim_1 = core.dims[incoming_axis_1];
        let incoming_dim_2 = core.dims[incoming_axis_2];

        let mut groups: std::collections::BTreeMap<usize, Vec<(usize, CandidateCacheKey)>> =
            std::collections::BTreeMap::new();
        let mut results: Vec<Option<Rc<[T]>>> = vec![None; candidates.len()];
        #[cfg(feature = "diagnostics")]
        let diag_start = (std::time::Instant::now(), diagnostics::kernel_snapshot());
        #[cfg(feature = "diagnostics")]
        let (mut diag_hits, mut diag_misses) = (0u64, 0u64);
        for (candidate_index, candidate) in candidates.iter().enumerate() {
            let key = self
                .candidate_cache_key(problem, input, directed_edge, candidate)?
                .ok_or(TreeAciError::InternalInvariant {
                    message: "two-incoming candidate has no compact cache key",
                })?;
            if let Some(cached) = self.cached_candidate(&key) {
                #[cfg(test)]
                candidate_debug_stats::record_hit();
                #[cfg(feature = "diagnostics")]
                {
                    diag_hits += 1;
                }
                results[candidate_index] = Some(cached);
                continue;
            }
            #[cfg(test)]
            candidate_debug_stats::record_miss();
            #[cfg(feature = "diagnostics")]
            {
                diag_misses += 1;
            }
            if candidate.incoming.len() != 2
                || candidate.incoming[0].0 != incoming_edge_1
                || candidate.incoming[1].0 != incoming_edge_2
            {
                return Err(TreeAciError::InternalInvariant {
                    message: "two-incoming-edge candidate does not match the edge's incoming order",
                });
            }
            groups
                .entry(candidate.local_coordinate)
                .or_default()
                .push((candidate_index, key));
        }

        for (local_coordinate, indices) in groups {
            let mut base_offset = 0usize;
            for (physical_axis, &axis) in physical_axes.iter().enumerate() {
                let wanted = (local_coordinate / physical.strides[physical_axis])
                    % physical.dims[physical_axis];
                base_offset += wanted * core.strides[axis];
            }

            let mut ids_1: Vec<SampleId> = Vec::new();
            let mut position_1: HashMap<SampleId, usize> = HashMap::new();
            let mut ids_2: Vec<SampleId> = Vec::new();
            let mut position_2: HashMap<SampleId, usize> = HashMap::new();
            for &(candidate_index, _) in &indices {
                let (_, sample_1) = candidates[candidate_index].incoming[0];
                let (_, sample_2) = candidates[candidate_index].incoming[1];
                position_1.entry(sample_1).or_insert_with(|| {
                    ids_1.push(sample_1);
                    ids_1.len() - 1
                });
                position_2.entry(sample_2).or_insert_with(|| {
                    ids_2.push(sample_2);
                    ids_2.len() - 1
                });
            }

            let n1 = ids_1.len();
            let n2 = ids_2.len();
            let scratch = two_incoming_scratch_elements(
                outgoing_dim,
                incoming_dim_1,
                incoming_dim_2,
                n1,
                n2,
            )?;
            enforce_frame_working_elements::<T, V>(problem, scratch)?;

            let mut v1_data = Vec::with_capacity(incoming_dim_1 * ids_1.len());
            for &sample in &ids_1 {
                let values = self.frame_slice(input, incoming_edge_1, sample)?;
                if values.len() != incoming_dim_1 {
                    return Err(TreeAciError::InternalInvariant {
                        message: "incoming frame length differs from its bond dimension",
                    });
                }
                v1_data.extend_from_slice(values);
            }
            let v1 = Matrix::from_col_major_vec(incoming_dim_1, ids_1.len(), v1_data);

            let mut v2_data = Vec::with_capacity(incoming_dim_2 * ids_2.len());
            for &sample in &ids_2 {
                let values = self.frame_slice(input, incoming_edge_2, sample)?;
                if values.len() != incoming_dim_2 {
                    return Err(TreeAciError::InternalInvariant {
                        message: "incoming frame length differs from its bond dimension",
                    });
                }
                v2_data.extend_from_slice(values);
            }
            let v2 = Matrix::from_col_major_vec(incoming_dim_2, ids_2.len(), v2_data);

            let batched = two_incoming_core_matrix_batched(
                core,
                outgoing_axis,
                incoming_axis_1,
                incoming_axis_2,
                base_offset,
                outgoing_dim,
                incoming_dim_1,
                incoming_dim_2,
                &v1,
                &v2,
                exec,
            )?;

            for &(candidate_index, key) in &indices {
                let (_, sample_1) = candidates[candidate_index].incoming[0];
                let (_, sample_2) = candidates[candidate_index].incoming[1];
                let n1 = position_1[&sample_1];
                let n2 = position_2[&sample_2];
                let values: Rc<[T]> = (0..outgoing_dim)
                    .map(|out| batched[[out + outgoing_dim * n1, n2]])
                    .collect::<Vec<_>>()
                    .into();
                self.cache_candidate_if_fits(problem, key, Rc::clone(&values));
                results[candidate_index] = Some(values);
            }
        }

        let packed = pack_candidate_results(
            outgoing_dim,
            (0..candidates.len()).collect(),
            results,
            layout,
        )?;

        #[cfg(feature = "diagnostics")]
        diagnostics_record_frame(
            tree,
            problem,
            directed,
            directed_edge,
            input,
            diag_start,
            diag_hits,
            diag_misses,
        );

        Ok(packed)
    }

    pub(crate) fn candidate_frame<V: TreeAciNode>(
        &self,
        inputs: &[TreeTN<IdxTensor, V>],
        problem: &PreparedTreeProblem<V>,
        input: usize,
        directed_edge: DirectedEdgeId,
        sample: &ComponentSample,
        scalar_layout: &mut Option<(usize, ScalarCoreLayout)>,
    ) -> Result<Vec<T>> {
        let cache_key = self.candidate_cache_key(problem, input, directed_edge, sample)?;
        // Fetched before the cache-hit check so the diagnostics hit path can
        // read the tree's topology. Safe to hoist: a cache entry can only
        // exist for an `input` that already passed this same fetch when the
        // entry was first computed on the miss path below.
        let tree = inputs.get(input).ok_or(TreeAciError::InternalInvariant {
            message: "candidate frame references an unknown input",
        })?;
        #[cfg(feature = "diagnostics")]
        let diag_start = (std::time::Instant::now(), diagnostics::kernel_snapshot());
        #[cfg(feature = "diagnostics")]
        let directed =
            problem
                .directed_edges
                .get(directed_edge)
                .ok_or(TreeAciError::InternalInvariant {
                    message: "candidate frame references an unknown directed edge",
                })?;
        if let Some(key) = cache_key {
            if let Some(cached) = self.cached_candidate(&key) {
                #[cfg(test)]
                candidate_debug_stats::record_hit();
                #[cfg(feature = "diagnostics")]
                diagnostics_record_frame(
                    tree,
                    problem,
                    directed,
                    directed_edge,
                    input,
                    diag_start,
                    1,
                    0,
                );
                return Ok(cached.to_vec());
            }
        }
        #[cfg(test)]
        candidate_debug_stats::record_miss();
        let cores = self
            .cores
            .get(input)
            .ok_or(TreeAciError::InternalInvariant {
                message: "candidate frame has no prepared input cores",
            })?;
        let incoming = sample
            .incoming
            .iter()
            .map(|&(edge, id)| {
                self.frame_slice(input, edge, id)
                    .map(|values| (edge, values))
            })
            .collect::<Result<Vec<_>>>()?;
        if scalar_layout
            .as_ref()
            .is_some_and(|(prepared_input, layout)| {
                *prepared_input != input || layout.edge != directed_edge
            })
        {
            return Err(TreeAciError::InternalInvariant {
                message: "scalar candidate layout reused for a different input or directed cut",
            });
        }
        let (_, layout) = match scalar_layout {
            Some(prepared) => prepared,
            slot => slot.insert((
                input,
                prepare_scalar_core_layout(
                    tree,
                    problem,
                    cores,
                    directed_edge,
                    incoming.iter().map(|&(edge, _)| edge),
                )?,
            )),
        };
        let values = layout.contract(
            &cores[layout.node],
            &problem.physical[layout.node],
            sample.local_coordinate,
            incoming.iter().copied(),
        )?;
        if let Some(key) = cache_key {
            let values: Rc<[T]> = values.into();
            self.cache_candidate_if_fits(problem, key, Rc::clone(&values));
            #[cfg(feature = "diagnostics")]
            diagnostics_record_frame(
                tree,
                problem,
                directed,
                directed_edge,
                input,
                diag_start,
                0,
                1,
            );
            return Ok(values.to_vec());
        }
        #[cfg(feature = "diagnostics")]
        diagnostics_record_frame(
            tree,
            problem,
            directed,
            directed_edge,
            input,
            diag_start,
            0,
            1,
        );
        Ok(values)
    }
}

struct FrameBuilder<'a, T, V>
where
    T: TreeAciScalar,
    V: TreeAciNode,
{
    input: &'a TreeTN<IdxTensor, V>,
    #[cfg(test)]
    input_index: usize,
    problem: &'a PreparedTreeProblem<V>,
    arena: &'a SampleArena,
    cores: Rc<Vec<PreparedCore<T>>>,
    oriented_core_cache: OrientedCoreCache<T>,
    memo: Vec<Vec<Option<Vec<T>>>>,
    /// The previous `InputFrameStore`'s frames for this same input, indexed
    /// by directed edge, when this builder is extending an existing store.
    ///
    /// `SampleArena` is append-only (see `samples.rs`): a sample already
    /// interned when the previous store was built names exactly the same
    /// component forever, so its frame row can be pulled directly from the
    /// previous store's `Rc`-shared `DirectedFrame` (a single O(bond_dim)
    /// copy via [`DirectedFrame::row`]) instead of recomputed via
    /// scalar contraction. `None` for a from-scratch build, where there
    /// is no previous store to pull from.
    existing_frames: Option<&'a [Rc<DirectedFrame<T>>]>,
}

impl<T: TreeAciScalar, V: TreeAciNode> FrameBuilder<'_, T, V> {
    fn ensure_computed(&mut self, edge: DirectedEdgeId, sample: SampleId) -> Result<()> {
        if self
            .memo
            .get(edge)
            .and_then(|samples| samples.get(sample))
            .is_some_and(Option::is_some)
        {
            return Ok(());
        }
        self.compute(edge, sample).map(|_| ())
    }

    fn compute(&mut self, edge: DirectedEdgeId, sample: SampleId) -> Result<Vec<T>> {
        self.compute_with_scalar_layout(edge, sample, &mut None)
    }

    /// Retains only this batch's immutable axis metadata. Memo hits and old
    /// prefix pulls return before preparation; recursive dependencies use
    /// their own layout, so it can never be applied to another cut.
    fn compute_with_scalar_layout(
        &mut self,
        edge: DirectedEdgeId,
        sample: SampleId,
        layout: &mut Option<ScalarCoreLayout>,
    ) -> Result<Vec<T>> {
        if let Some(values) = self
            .memo
            .get(edge)
            .and_then(|samples| samples.get(sample))
            .and_then(Option::as_ref)
        {
            #[cfg(test)]
            debug_stats::record_memo_hit_copy();
            return Ok(values.clone());
        }
        // A sample already known to the previous store names exactly the
        // same component (see `existing_frames`'s doc comment) -- pull its
        // row directly instead of recomputing it, and memoize the pull so
        // repeat reads within this builder don't pull twice. This must not
        // record a `debug_stats` compute call: that counter tracks genuine
        // scalar contraction invocations only (see
        // `frames::tests::compute_pulls_already_known_samples_from_the_previous_store_without_recomputing`).
        if let Some(values) = self
            .existing_frames
            .and_then(|frames| frames.get(edge))
            .filter(|frame| sample < frame.sample_count)
            .map(|frame| frame.row(sample))
        {
            let slot = self
                .memo
                .get_mut(edge)
                .and_then(|samples| samples.get_mut(sample))
                .ok_or(TreeAciError::InternalInvariant {
                    message: "computed frame has no memoization slot",
                })?;
            *slot = Some(values.clone());
            return Ok(values);
        }
        #[cfg(test)]
        debug_stats::record_scalar_compute_call();
        let record = self.arena.record(edge, sample)?.clone();
        let mut incoming_frames = Vec::with_capacity(record.incoming.len());
        for &(incoming_edge, incoming_sample) in &record.incoming {
            incoming_frames.push((incoming_edge, self.compute(incoming_edge, incoming_sample)?));
        }
        if layout.is_none() {
            *layout = Some(prepare_scalar_core_layout(
                self.input,
                self.problem,
                &self.cores,
                edge,
                record.incoming.iter().map(|&(edge, _)| edge),
            )?);
        }
        let layout = layout.as_ref().ok_or(TreeAciError::InternalInvariant {
            message: "scalar frame batch has no prepared layout",
        })?;
        let values = layout.contract(
            &self.cores[layout.node],
            &self.problem.physical[layout.node],
            record.local_coordinate,
            incoming_frames
                .iter()
                .map(|(edge, values)| (*edge, values.as_slice())),
        )?;
        let slot = self
            .memo
            .get_mut(edge)
            .and_then(|samples| samples.get_mut(sample))
            .ok_or(TreeAciError::InternalInvariant {
                message: "computed frame has no memoization slot",
            })?;
        *slot = Some(values.clone());
        Ok(values)
    }

    /// Computes and memoizes every sample in `samples` for `edge`, using the
    /// batched BLAS path ([`contract_prepared_core_batched`]) when `edge`'s
    /// source node has exactly one incoming edge -- the same precondition and
    /// grouping strategy [`InputFrameStore::candidate_frames_for_edge`]
    /// already uses for pivot-search candidates -- delegating to
    /// [`Self::compute_batch_two_incoming`] for exactly two incoming edges,
    /// and using the scalar accumulator with one batch-local layout otherwise
    /// (0 incoming edges, or 3+). Memo hits and old-prefix pulls prepare no
    /// layout; dependency recursion retains the owned-returning scalar path.
    ///
    /// Unlike `compute`, this has no return value: every result lands in
    /// `self.memo[edge]`, which is where `build_or_extend`'s caller reads
    /// results back from regardless of which path computed them.
    fn compute_batch(
        &mut self,
        edge: DirectedEdgeId,
        samples: std::ops::Range<SampleId>,
        exec: &mut crate::exec::Exec<'_, '_>,
    ) -> Result<()> {
        let directed = &self.problem.directed_edges[edge];
        if directed.incoming_to_from.len() == 2 {
            return self.compute_batch_two_incoming(edge, samples, exec);
        }
        if directed.incoming_to_from.len() != 1 {
            let mut layout = None;
            for sample in samples {
                self.compute_with_scalar_layout(edge, sample, &mut layout)?;
            }
            return Ok(());
        }
        let incoming_edge = directed.incoming_to_from[0];

        // Skip samples already memoized, and fetch each remaining sample's
        // `ComponentSample` exactly once (reused below for both the priming
        // recursion and the local_coordinate grouping, rather than
        // re-fetched from `self.arena` in each of three separate loops).
        //
        // The skip matters for correctness-of-effort, not correctness of
        // result: dependency priming or a direct caller can already have
        // memoized a sample in this range before this batch is assembled.
        // Without this check those samples would be redundantly re-grouped
        // and re-contracted through a second, wasted `mat_mul`. Mirrors
        // `candidate_frames_for_edge`'s existing `candidate_cache` check at
        // the equivalent point in its own loop.
        let mut pending: Vec<(SampleId, ComponentSample)> = Vec::new();
        for sample in samples {
            if self.memo[edge][sample].is_some() {
                continue;
            }
            let record = self.arena.record(edge, sample)?.clone();
            if record.incoming.len() != 1 {
                return Err(TreeAciError::InternalInvariant {
                    message:
                        "single-incoming-edge sample does not have exactly one incoming sample",
                });
            }
            let (incoming_edge_of_sample, _) = record.incoming[0];
            if incoming_edge_of_sample != incoming_edge {
                return Err(TreeAciError::InternalInvariant {
                    message: "single-incoming-edge sample's incoming sample is on the wrong directed edge",
                });
            }
            pending.push((sample, record));
        }
        if pending.is_empty() {
            return Ok(());
        }

        // Ensure every pending sample's single incoming frame is memoized
        // first. This recursion is `compute`'s existing one -- it is already
        // memoized, so a sample whose incoming frame was computed by an
        // earlier call (this one or a sibling directed edge sharing an
        // ancestor) does no repeated work.
        for (_, record) in &pending {
            let (_, incoming_sample) = record.incoming[0];
            self.ensure_computed(incoming_edge, incoming_sample)?;
        }

        let node = *self.problem.node_positions.get(&directed.from).ok_or(
            TreeAciError::InternalInvariant {
                message: "frame source has no prepared node position",
            },
        )?;
        let core = &self.cores[node];
        let outgoing = self.outgoing_bond(edge)?;
        let outgoing_axis = axis_of(&core.indices, outgoing)?;
        let physical = &self.problem.physical[node];
        let physical_axes = physical
            .indices
            .iter()
            .map(|index| axis_of(&core.indices, index))
            .collect::<Result<Vec<_>>>()?;
        let incoming_bond = self.outgoing_bond(incoming_edge)?;
        let incoming_axis = axis_of(&core.indices, incoming_bond)?;
        let outgoing_dim = core.dims[outgoing_axis];
        let incoming_dim = core.dims[incoming_axis];

        let mut incoming_ids = Vec::new();
        let mut incoming_positions = HashMap::new();
        for (_, record) in &pending {
            if record.local_coordinate >= physical.local_dim {
                return Err(TreeAciError::InternalInvariant {
                    message: "single-incoming-edge sample has an invalid local coordinate",
                });
            }
            let incoming_sample = record.incoming[0].1;
            incoming_positions
                .entry(incoming_sample)
                .or_insert_with(|| {
                    incoming_ids.push(incoming_sample);
                    incoming_ids.len() - 1
                });
        }
        let scratch = checked_sum(
            &[
                checked_product(
                    [outgoing_dim, physical.local_dim, incoming_dim],
                    "single-incoming frame core matrix",
                )?,
                checked_product(
                    [incoming_dim, incoming_ids.len()],
                    "single-incoming frame input matrix",
                )?,
                checked_product(
                    [outgoing_dim, physical.local_dim, incoming_ids.len()],
                    "single-incoming frame output matrix",
                )?,
            ],
            "single-incoming frame scratch elements",
        )?;
        let physical_offset_bytes = checked_product(
            [physical.local_dim, size_of::<usize>()],
            "single-incoming physical-offset bytes",
        )?;
        enforce_frame_working_elements_with_extra_bytes::<T, V>(
            self.problem,
            scratch,
            physical_offset_bytes,
        )?;
        #[cfg(test)]
        let core_pack_started = std::time::Instant::now();
        let (core_matrix, _core_was_packed) =
            cached_oriented_core(&self.oriented_core_cache, edge, || {
                single_incoming_all_physical_core_matrix(
                    core,
                    outgoing_axis,
                    incoming_axis,
                    physical,
                    &physical_axes,
                    outgoing_dim,
                    incoming_dim,
                )
            });
        #[cfg(test)]
        if _core_was_packed {
            crate::state::profile_debug_stats::record(|stats| {
                stats.stored_core_pack += core_pack_started.elapsed();
                stats.stored_core_pack_calls += 1;
                stats.stored_core_pack_values += outgoing_dim * physical.local_dim * incoming_dim;
            });
        }
        #[cfg(test)]
        if _core_was_packed {
            crate::state::profile_debug_stats::record_core_pack_identity(
                self.input_index,
                edge,
                outgoing_dim * physical.local_dim * incoming_dim,
            );
        }
        let mut frame_data = Vec::with_capacity(incoming_dim * incoming_ids.len());
        for &incoming_sample in &incoming_ids {
            let values = self.memo[incoming_edge][incoming_sample].as_ref().ok_or(
                TreeAciError::InternalInvariant {
                    message: "incoming sample frame was not memoized before batched contraction",
                },
            )?;
            if values.len() != incoming_dim {
                return Err(TreeAciError::InternalInvariant {
                    message: "incoming frame length differs from its bond dimension",
                });
            }
            frame_data.extend_from_slice(values);
        }
        let frame_matrix = Matrix::from_col_major_vec(incoming_dim, incoming_ids.len(), frame_data);
        // [AI Supplied] Keep the diagnostic A/B switch in tests. In
        // production the frame matrix is consumed; the oriented core cache
        // supplies the already-permuted values and is cloned only at this
        // owned dense boundary.
        #[cfg(test)]
        let batched = if std::env::var("T4A_TREEACI_USE_OWNED_LOCAL_MATMUL").as_deref() == Ok("1") {
            contract_prepared_core_batched_owned((*core_matrix).clone(), frame_matrix, exec)?
        } else {
            contract_prepared_core_batched(&core_matrix, &frame_matrix, exec)?
        };
        #[cfg(not(test))]
        let batched =
            contract_prepared_core_batched_owned((*core_matrix).clone(), frame_matrix, exec)?;
        for (sample, record) in pending {
            let incoming_sample = record.incoming[0].1;
            let column = incoming_positions[&incoming_sample];
            let values: Vec<T> = (0..outgoing_dim)
                .map(|row| batched[[row + outgoing_dim * record.local_coordinate, column]])
                .collect();
            #[cfg(test)]
            debug_stats::record_batched_compute_call();
            let slot = self
                .memo
                .get_mut(edge)
                .and_then(|s| s.get_mut(sample))
                .ok_or(TreeAciError::InternalInvariant {
                    message: "computed frame has no memoization slot",
                })?;
            *slot = Some(values);
        }
        Ok(())
    }

    /// Batched counterpart to [`Self::compute_batch`]'s single-incoming-edge
    /// path, for directed edges whose source node has exactly two incoming
    /// edges. Primes both incoming edges' needed samples via [`Self::compute`]
    /// (as `compute_batch` already does for its one incoming edge), then
    /// groups the pending samples by `local_coordinate` and contracts each
    /// group via [`two_incoming_core_matrix_batched`], mirroring
    /// [`InputFrameStore::candidate_frames_for_edge_two_incoming`]'s
    /// structure but reading incoming frame vectors from `self.memo` instead
    /// of a committed `InputFrameStore`.
    fn compute_batch_two_incoming(
        &mut self,
        edge: DirectedEdgeId,
        samples: std::ops::Range<SampleId>,
        exec: &mut crate::exec::Exec<'_, '_>,
    ) -> Result<()> {
        let directed = &self.problem.directed_edges[edge];
        let incoming_edge_1 = directed.incoming_to_from[0];
        let incoming_edge_2 = directed.incoming_to_from[1];

        let mut pending: Vec<(SampleId, ComponentSample)> = Vec::new();
        for sample in samples {
            if self.memo[edge][sample].is_some() {
                continue;
            }
            let record = self.arena.record(edge, sample)?.clone();
            if record.incoming.len() != 2
                || record.incoming[0].0 != incoming_edge_1
                || record.incoming[1].0 != incoming_edge_2
            {
                return Err(TreeAciError::InternalInvariant {
                    message:
                        "two-incoming-edge sample does not have exactly two incoming samples on the expected edges",
                });
            }
            pending.push((sample, record));
        }
        if pending.is_empty() {
            return Ok(());
        }

        for (_, record) in &pending {
            self.ensure_computed(incoming_edge_1, record.incoming[0].1)?;
            self.ensure_computed(incoming_edge_2, record.incoming[1].1)?;
        }

        let node = *self.problem.node_positions.get(&directed.from).ok_or(
            TreeAciError::InternalInvariant {
                message: "frame source has no prepared node position",
            },
        )?;
        let core = &self.cores[node];
        let outgoing = self.outgoing_bond(edge)?;
        let outgoing_axis = axis_of(&core.indices, outgoing)?;
        let physical = &self.problem.physical[node];
        let physical_axes = physical
            .indices
            .iter()
            .map(|index| axis_of(&core.indices, index))
            .collect::<Result<Vec<_>>>()?;
        let incoming_bond_1 = self.outgoing_bond(incoming_edge_1)?;
        let incoming_bond_2 = self.outgoing_bond(incoming_edge_2)?;
        let incoming_axis_1 = axis_of(&core.indices, incoming_bond_1)?;
        let incoming_axis_2 = axis_of(&core.indices, incoming_bond_2)?;
        let outgoing_dim = core.dims[outgoing_axis];
        let incoming_dim_1 = core.dims[incoming_axis_1];
        let incoming_dim_2 = core.dims[incoming_axis_2];

        let mut groups: std::collections::BTreeMap<usize, Vec<(SampleId, SampleId, SampleId)>> =
            std::collections::BTreeMap::new();
        for (sample, record) in &pending {
            let (_, sample_1) = record.incoming[0];
            let (_, sample_2) = record.incoming[1];
            groups
                .entry(record.local_coordinate)
                .or_default()
                .push((*sample, sample_1, sample_2));
        }

        for (local_coordinate, group_samples) in groups {
            let mut base_offset = 0usize;
            for (physical_axis, &axis) in physical_axes.iter().enumerate() {
                let wanted = (local_coordinate / physical.strides[physical_axis])
                    % physical.dims[physical_axis];
                base_offset += wanted * core.strides[axis];
            }

            let mut ids_1: Vec<SampleId> = Vec::new();
            let mut position_1: HashMap<SampleId, usize> = HashMap::new();
            let mut ids_2: Vec<SampleId> = Vec::new();
            let mut position_2: HashMap<SampleId, usize> = HashMap::new();
            for &(_, sample_1, sample_2) in &group_samples {
                position_1.entry(sample_1).or_insert_with(|| {
                    ids_1.push(sample_1);
                    ids_1.len() - 1
                });
                position_2.entry(sample_2).or_insert_with(|| {
                    ids_2.push(sample_2);
                    ids_2.len() - 1
                });
            }

            let n1 = ids_1.len();
            let n2 = ids_2.len();
            let scratch = two_incoming_scratch_elements(
                outgoing_dim,
                incoming_dim_1,
                incoming_dim_2,
                n1,
                n2,
            )?;
            enforce_frame_working_elements::<T, V>(self.problem, scratch)?;

            let mut v1_data = Vec::with_capacity(incoming_dim_1 * ids_1.len());
            for &sample_1 in &ids_1 {
                let values = self.memo[incoming_edge_1][sample_1].as_ref().ok_or(
                    TreeAciError::InternalInvariant {
                        message:
                            "incoming sample frame was not memoized before batched contraction",
                    },
                )?;
                if values.len() != incoming_dim_1 {
                    return Err(TreeAciError::InternalInvariant {
                        message: "incoming frame length differs from its bond dimension",
                    });
                }
                v1_data.extend_from_slice(values);
            }
            let v1 = Matrix::from_col_major_vec(incoming_dim_1, ids_1.len(), v1_data);

            let mut v2_data = Vec::with_capacity(incoming_dim_2 * ids_2.len());
            for &sample_2 in &ids_2 {
                let values = self.memo[incoming_edge_2][sample_2].as_ref().ok_or(
                    TreeAciError::InternalInvariant {
                        message:
                            "incoming sample frame was not memoized before batched contraction",
                    },
                )?;
                if values.len() != incoming_dim_2 {
                    return Err(TreeAciError::InternalInvariant {
                        message: "incoming frame length differs from its bond dimension",
                    });
                }
                v2_data.extend_from_slice(values);
            }
            let v2 = Matrix::from_col_major_vec(incoming_dim_2, ids_2.len(), v2_data);

            let batched = two_incoming_core_matrix_batched(
                core,
                outgoing_axis,
                incoming_axis_1,
                incoming_axis_2,
                base_offset,
                outgoing_dim,
                incoming_dim_1,
                incoming_dim_2,
                &v1,
                &v2,
                exec,
            )?;

            for (sample, sample_1, sample_2) in group_samples {
                let n1 = position_1[&sample_1];
                let n2 = position_2[&sample_2];
                let values: Vec<T> = (0..outgoing_dim)
                    .map(|out| batched[[out + outgoing_dim * n1, n2]])
                    .collect();
                #[cfg(test)]
                debug_stats::record_batched_compute_call();
                let slot = self
                    .memo
                    .get_mut(edge)
                    .and_then(|s| s.get_mut(sample))
                    .ok_or(TreeAciError::InternalInvariant {
                        message: "computed frame has no memoization slot",
                    })?;
                *slot = Some(values);
            }
        }
        Ok(())
    }

    fn outgoing_bond(&self, edge: DirectedEdgeId) -> Result<&DynIndex> {
        let edge =
            self.problem
                .directed_edges
                .get(edge)
                .ok_or(TreeAciError::InternalInvariant {
                    message: "frame references an unknown directed edge",
                })?;
        let graph_edge = self.input.edge_between(&edge.from, &edge.to).ok_or(
            TreeAciError::InternalInvariant {
                message: "prepared input is missing a directed cut bond",
            },
        )?;
        self.input
            .bond_index(graph_edge)
            .ok_or(TreeAciError::InternalInvariant {
                message: "prepared input edge is missing its bond index",
            })
    }
}

#[cfg(test)]
fn contract_prepared_core_slices<T: TreeAciScalar, V: TreeAciNode>(
    input: &TreeTN<IdxTensor, V>,
    problem: &PreparedTreeProblem<V>,
    cores: &[PreparedCore<T>],
    edge: DirectedEdgeId,
    local_coordinate: usize,
    incoming_frames: &[(DirectedEdgeId, &[T])],
) -> Result<Vec<T>> {
    let layout = prepare_scalar_core_layout(
        input,
        problem,
        cores,
        edge,
        incoming_frames.iter().map(|&(edge, _)| edge),
    )?;
    layout.contract(
        &cores[layout.node],
        &problem.physical[layout.node],
        local_coordinate,
        incoming_frames.iter().copied(),
    )
}

/// Axis metadata for one immutable prepared core and directed cut. Owned only
/// by a scalar batch, with O(physical axes + incoming cuts) storage; it is not
/// retained across updates or replicated for every directed cut.
pub(crate) struct ScalarCoreLayout {
    edge: DirectedEdgeId,
    node: usize,
    outgoing_axis: usize,
    physical_axes: Vec<usize>,
    incoming_axes: Vec<(DirectedEdgeId, usize)>,
}

fn prepare_scalar_core_layout<T: TreeAciScalar, V: TreeAciNode>(
    input: &TreeTN<IdxTensor, V>,
    problem: &PreparedTreeProblem<V>,
    cores: &[PreparedCore<T>],
    edge: DirectedEdgeId,
    incoming_edges: impl Iterator<Item = DirectedEdgeId>,
) -> Result<ScalarCoreLayout> {
    let directed = problem
        .directed_edges
        .get(edge)
        .ok_or(TreeAciError::InternalInvariant {
            message: "frame references an unknown directed edge",
        })?;
    let node =
        *problem
            .node_positions
            .get(&directed.from)
            .ok_or(TreeAciError::InternalInvariant {
                message: "frame source has no prepared node position",
            })?;
    let core = &cores[node];
    let outgoing_axis = axis_of(&core.indices, outgoing_bond(input, problem, edge)?)?;
    let physical_axes = problem.physical[node]
        .indices
        .iter()
        .map(|index| axis_of(&core.indices, index))
        .collect::<Result<Vec<_>>>()?;
    let incoming_axes = incoming_edges
        .map(|edge| {
            axis_of(&core.indices, outgoing_bond(input, problem, edge)?).map(|axis| (edge, axis))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(ScalarCoreLayout {
        edge,
        node,
        outgoing_axis,
        physical_axes,
        incoming_axes,
    })
}

impl ScalarCoreLayout {
    fn contract<'a, T: TreeAciScalar>(
        &self,
        core: &PreparedCore<T>,
        physical: &LocalPhysicalPlan,
        local_coordinate: usize,
        incoming: impl Iterator<Item = (DirectedEdgeId, &'a [T])> + Clone,
    ) -> Result<Vec<T>> {
        if incoming
            .clone()
            .map(|(edge, _)| edge)
            .ne(self.incoming_axes.iter().map(|&(edge, _)| edge))
        {
            return Err(TreeAciError::InternalInvariant {
                message: "scalar frame layout has different ordered incoming cuts",
            });
        }
        let mut base_offset = 0usize;
        for (physical_axis, &axis) in self.physical_axes.iter().enumerate() {
            let wanted =
                (local_coordinate / physical.strides[physical_axis]) % physical.dims[physical_axis];
            base_offset += wanted * core.strides[axis];
        }
        // The iterator is a borrowed slice adapter; no temporary Vec is
        // allocated for each sample. Keep incoming order exactly as supplied.
        contract_core_slice_with_incoming(
            core,
            self.outgoing_axis,
            base_offset,
            self.incoming_axes
                .iter()
                .zip(incoming)
                .map(|(&(_, axis), (_, values))| (axis, values)),
        )
    }
}

/// Contracts one fixed-physical slice with already resolved core axes.
///
/// Incoming vectors remain in their supplied order, preserving the scalar
/// accumulator's exact recursive multiplication and summation order. Batch
/// fallback callers can reuse one group's metadata without retaining another
/// cache or preparing a layout for every candidate.
fn contract_core_slice<T: TreeAciScalar>(
    core: &PreparedCore<T>,
    outgoing_axis: usize,
    base_offset: usize,
    incoming_axes: &[(usize, &[T])],
) -> Result<Vec<T>> {
    contract_core_slice_with_incoming(
        core,
        outgoing_axis,
        base_offset,
        incoming_axes.iter().copied(),
    )
}

fn contract_core_slice_with_incoming<'a, T: TreeAciScalar>(
    core: &PreparedCore<T>,
    outgoing_axis: usize,
    base_offset: usize,
    incoming_axes: impl Iterator<Item = (usize, &'a [T])> + Clone,
) -> Result<Vec<T>> {
    let outgoing_dim = *core
        .dims
        .get(outgoing_axis)
        .ok_or(TreeAciError::InternalInvariant {
            message: "scalar core contraction has an unknown outgoing axis",
        })?;
    for (axis, values) in incoming_axes.clone() {
        if core.dims.get(axis).copied() != Some(values.len()) {
            return Err(TreeAciError::InternalInvariant {
                message: "incoming frame length differs from its bond dimension",
            });
        }
    }
    let outgoing_stride = core.strides[outgoing_axis];

    // `accumulate_incoming` bottoms out in exactly one core read per point of
    // the incoming Cartesian product, for every outgoing coordinate, so the
    // read count of this call is fixed by its shape alone.
    #[cfg(test)]
    debug_stats::record_core_element_reads(
        outgoing_dim
            * incoming_axes
                .clone()
                .map(|(_, values)| values.len())
                .product::<usize>(),
    );

    let mut result = vec![T::default(); outgoing_dim];
    for (outgoing_value, slot) in result.iter_mut().enumerate() {
        let outgoing_offset = base_offset + outgoing_value * outgoing_stride;
        *slot = accumulate_incoming(core, incoming_axes.clone(), outgoing_offset);
    }
    Ok(result)
}

/// Sums `core.values[offset]` over the cartesian product of `incoming_axes`'
/// values, each axis contracted with its frame vector, without ever touching
/// an element the physical/outgoing fixing above did not select.
fn accumulate_incoming<'a, T: TreeAciScalar>(
    core: &PreparedCore<T>,
    mut incoming_axes: impl Iterator<Item = (usize, &'a [T])> + Clone,
    offset: usize,
) -> T {
    let Some((axis, values)) = incoming_axes.next() else {
        return core.values[offset];
    };
    let stride = core.strides[axis];
    let mut sum = T::default();
    for (value_index, &value) in values.iter().enumerate() {
        sum = sum
            + value
                * accumulate_incoming(core, incoming_axes.clone(), offset + value_index * stride);
    }
    sum
}

/// Gathers one fixed-physical, single-incoming core slice into a column-major
/// matrix for the one- and two-incoming batched contraction kernels.
fn single_incoming_core_matrix<T: TreeAciScalar>(
    core: &PreparedCore<T>,
    outgoing_axis: usize,
    incoming_axis: usize,
    physical_base_offset: usize,
    outgoing_dim: usize,
    incoming_dim: usize,
) -> Matrix<T> {
    #[cfg(feature = "diagnostics")]
    let _kernel_timer = FrameKernelTimer::new(true);
    let outgoing_stride = core.strides[outgoing_axis];
    let incoming_stride = core.strides[incoming_axis];
    #[cfg(test)]
    debug_stats::record_core_element_reads(outgoing_dim * incoming_dim);
    let mut data = Vec::with_capacity(outgoing_dim * incoming_dim);
    for incoming_value in 0..incoming_dim {
        for outgoing_value in 0..outgoing_dim {
            let offset = physical_base_offset
                + incoming_value * incoming_stride
                + outgoing_value * outgoing_stride;
            data.push(core.values[offset]);
        }
    }
    Matrix::from_col_major_vec(outgoing_dim, incoming_dim, data)
}

/// Gathers every physical slice of a single-incoming core into one matrix.
///
/// Rows are `(outgoing, local_physical)` in column-major product order, so a
/// single multiplication by incoming frame columns produces all candidate
/// physical coordinates without repeated small BLAS dispatches.
#[allow(clippy::too_many_arguments)]
fn single_incoming_all_physical_core_matrix<T: TreeAciScalar>(
    core: &PreparedCore<T>,
    outgoing_axis: usize,
    incoming_axis: usize,
    physical: &LocalPhysicalPlan,
    physical_axes: &[usize],
    outgoing_dim: usize,
    incoming_dim: usize,
) -> Matrix<T> {
    #[cfg(feature = "diagnostics")]
    let _kernel_timer = FrameKernelTimer::new(true);
    let rows = outgoing_dim * physical.local_dim;
    let outgoing_stride = core.strides[outgoing_axis];
    let incoming_stride = core.strides[incoming_axis];
    let physical_offsets = (0..physical.local_dim)
        .map(|local_coordinate| {
            physical_axes
                .iter()
                .enumerate()
                .map(|(physical_axis, &core_axis)| {
                    let coordinate = (local_coordinate / physical.strides[physical_axis])
                        % physical.dims[physical_axis];
                    coordinate * core.strides[core_axis]
                })
                .sum::<usize>()
        })
        .collect::<Vec<_>>();
    #[cfg(test)]
    debug_stats::record_core_element_reads(rows * incoming_dim);
    let mut data = Vec::with_capacity(rows * incoming_dim);
    for incoming_value in 0..incoming_dim {
        for &physical_offset in &physical_offsets {
            for outgoing_value in 0..outgoing_dim {
                let offset = physical_offset
                    + incoming_value * incoming_stride
                    + outgoing_value * outgoing_stride;
                data.push(core.values[offset]);
            }
        }
    }
    Matrix::from_col_major_vec(rows, incoming_dim, data)
}

/// Contracts a single-incoming-edge core matrix against a batch of candidate
/// incoming frame vectors (one per column) in one BLAS call.
///
/// `core_matrix` is `outgoing_dim x incoming_dim` (from
/// [`single_incoming_core_matrix`]); `incoming_frame_matrix` is
/// `incoming_dim x n_candidates`. Returns `outgoing_dim x n_candidates`,
/// column `c` being the same result [`ScalarCoreLayout::contract`] would have
/// produced for candidate `c` alone.
fn contract_prepared_core_batched<T: TreeAciScalar>(
    core_matrix: &Matrix<T>,
    incoming_frame_matrix: &Matrix<T>,
    exec: &mut Exec<'_, '_>,
) -> Result<Matrix<T>> {
    #[cfg(feature = "diagnostics")]
    let kernel_started = std::time::Instant::now();
    let result = exec
        .mat_mul(core_matrix, incoming_frame_matrix)
        .map_err(|error| TreeAciError::Numerical {
            message: error.to_string(),
        });
    #[cfg(feature = "diagnostics")]
    diagnostics_record_matmul(kernel_started.elapsed(), 1);
    result
}

fn contract_prepared_core_batched_owned<T: TreeAciScalar>(
    core_matrix: Matrix<T>,
    incoming_frame_matrix: Matrix<T>,
    exec: &mut Exec<'_, '_>,
) -> Result<Matrix<T>> {
    #[cfg(feature = "diagnostics")]
    let kernel_started = std::time::Instant::now();
    let result = exec
        .mat_mul_owned(core_matrix, incoming_frame_matrix)
        .map_err(|error| TreeAciError::Numerical {
            message: error.to_string(),
        });
    #[cfg(feature = "diagnostics")]
    diagnostics_record_matmul(kernel_started.elapsed(), 1);
    result
}

#[cfg(feature = "diagnostics")]
fn diagnostics_record_matmul(elapsed: std::time::Duration, calls: usize) {
    diagnostics::record_kernel(diagnostics::KernelDiagnostics {
        matmul_ns: u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX),
        matmul_calls: calls as u64,
        ..Default::default()
    });
}

/// Contracts a core slice's two incoming axes against batches of candidate
/// frame vectors for both incoming edges, computing every combination in
/// the cartesian product of `v1`'s and `v2`'s columns via `incoming_dim_2 + 1`
/// BLAS `mat_mul` calls (`incoming_dim_2` calls fold in `v1` one slice of the
/// second axis at a time, then one final call folds in `v2`) instead of one
/// scalar [`accumulate_incoming`] walk per `(n1, n2)` combination.
///
/// `v1` is `incoming_dim_1 x n1`, `v2` is `incoming_dim_2 x n2`. Returns an
/// `(outgoing_dim * n1) x n2` matrix: column `n2`, rows
/// `[outgoing_dim * n1_index, outgoing_dim * (n1_index + 1))`, holds the
/// `outgoing_dim`-length frame vector [`ScalarCoreLayout::contract`] would
/// produce for the `(n1_index, n2)` candidate alone.
#[allow(clippy::too_many_arguments)]
fn two_incoming_core_matrix_batched<T: TreeAciScalar>(
    core: &PreparedCore<T>,
    outgoing_axis: usize,
    incoming_axis_1: usize,
    incoming_axis_2: usize,
    physical_base_offset: usize,
    outgoing_dim: usize,
    incoming_dim_1: usize,
    incoming_dim_2: usize,
    v1: &Matrix<T>,
    v2: &Matrix<T>,
    exec: &mut crate::exec::Exec<'_, '_>,
) -> Result<Matrix<T>> {
    let n1 = v1.ncols();
    let stride_2 = core.strides[incoming_axis_2];
    let mut stage1_data = Vec::with_capacity(outgoing_dim * n1 * incoming_dim_2);
    for i2 in 0..incoming_dim_2 {
        let core_matrix = single_incoming_core_matrix(
            core,
            outgoing_axis,
            incoming_axis_1,
            physical_base_offset + i2 * stride_2,
            outgoing_dim,
            incoming_dim_1,
        );
        let stage1 = contract_prepared_core_batched(&core_matrix, v1, exec)?;
        stage1_data.extend(stage1.into_col_major_vec());
    }
    let stage1_matrix = Matrix::from_col_major_vec(outgoing_dim * n1, incoming_dim_2, stage1_data);
    contract_prepared_core_batched(&stage1_matrix, v2, exec)
}

/// The complete Cartesian product of candidate frame vectors produced by
/// [`incoming_batch_matrix`] for one fixed physical coordinate.
///
/// The payload is one column-major buffer whose fastest index is the outgoing
/// bond coordinate, followed by one candidate index per incoming component in
/// incoming-edge order. `strides[k] = outgoing_dim * n_0 * ... * n_{k-1}` are
/// therefore the checked prefix strides of that mixed-radix layout, and the
/// frame vector of one candidate combination is a contiguous
/// `outgoing_dim`-length slice.
///
/// This is the degree-generic counterpart of the two matrices the existing
/// one- and two-incoming kernels return: at `q = 1` it is an
/// `outgoing_dim x n_0` matrix and at `q = 2` an `(outgoing_dim * n_0) x n_1`
/// matrix, both read back with exactly the same flat offsets those kernels
/// already use. [`PackedCandidateFrames`] is the caller-facing batch of the
/// candidates actually requested; this type is the intermediate cross the
/// requested candidates are read out of.
#[derive(Clone, Debug)]
pub(crate) struct PackedCandidateBatch<T> {
    outgoing_dim: usize,
    counts: Vec<usize>,
    strides: Vec<usize>,
    values: Vec<T>,
}

impl<T> PackedCandidateBatch<T> {
    /// Wraps a completed cross-product payload, deriving and checking its
    /// prefix strides.
    ///
    /// # Errors
    ///
    /// Returns [`TreeAciError::SizeOverflow`] when the Cartesian element
    /// count overflows `usize`, and [`TreeAciError::InternalInvariant`] when
    /// `values` does not have exactly that many elements.
    fn try_new(outgoing_dim: usize, counts: Vec<usize>, values: Vec<T>) -> Result<Self> {
        let mut strides = Vec::with_capacity(counts.len());
        let mut span = outgoing_dim;
        for &count in &counts {
            strides.push(span);
            span = span.checked_mul(count).ok_or(TreeAciError::SizeOverflow {
                context: "incoming batch cross elements",
            })?;
        }
        if values.len() != span {
            return Err(TreeAciError::InternalInvariant {
                message: "incoming batch payload has the wrong Cartesian length",
            });
        }
        Ok(Self {
            outgoing_dim,
            counts,
            strides,
            values,
        })
    }

    /// Returns the frame vector of one candidate combination, addressed by
    /// one packed column index per incoming component.
    ///
    /// # Errors
    ///
    /// Returns [`TreeAciError::InternalInvariant`] when the coordinate count
    /// differs from the incoming degree or a coordinate is out of range.
    fn frame(&self, coordinates: &[usize]) -> Result<&[T]> {
        if coordinates.len() != self.counts.len() {
            return Err(TreeAciError::InternalInvariant {
                message: "incoming batch lookup has the wrong incoming degree",
            });
        }
        let mut offset = 0usize;
        for ((coordinate, count), stride) in coordinates.iter().zip(&self.counts).zip(&self.strides)
        {
            if coordinate >= count {
                return Err(TreeAciError::InternalInvariant {
                    message: "incoming batch lookup references an unknown packed column",
                });
            }
            offset += coordinate * stride;
        }
        self.values
            .get(offset..offset + self.outgoing_dim)
            .ok_or(TreeAciError::InternalInvariant {
                message: "incoming batch lookup left the packed payload",
            })
    }
}

/// Contracts one fixed-physical core slice against a batch of candidate frame
/// vectors on every incoming component, for an arbitrary incoming degree.
///
/// `incoming_axes` are the core axes of the incoming components in
/// incoming-edge order and `frame_matrices[k]` is the `d_k x n_k` column-major
/// matrix of the `k`-th component's candidate frame vectors.
/// `physical_offset` is the flat core offset that already fixes every
/// physical axis.
///
/// Degrees `0`, `1` and `2` delegate to the existing gather, single-incoming
/// and [`two_incoming_core_matrix_batched`] kernels so their numerics and
/// launch structure are untouched; degree `3` and above extend the same
/// decomposition one incoming component at a time (see
/// [`generalized_incoming_batch`]). All four routes produce the identical
/// column-major layout documented on [`PackedCandidateBatch`].
///
/// # Errors
///
/// Returns [`TreeAciError::InternalInvariant`] when the axis, frame-matrix,
/// or core-offset shapes disagree, [`TreeAciError::SizeOverflow`] on checked
/// Cartesian arithmetic, and [`TreeAciError::Numerical`] when the backend
/// rejects a contraction.
fn incoming_batch_matrix<T: TreeAciScalar>(
    core: &PreparedCore<T>,
    outgoing_axis: usize,
    incoming_axes: &[usize],
    physical_offset: usize,
    frame_matrices: &[Matrix<T>],
    exec: &mut crate::exec::Exec<'_, '_>,
) -> Result<PackedCandidateBatch<T>> {
    if frame_matrices.len() != incoming_axes.len() {
        return Err(TreeAciError::InternalInvariant {
            message: "incoming batch has a frame matrix per incoming axis mismatch",
        });
    }
    let outgoing_dim = *core
        .dims
        .get(outgoing_axis)
        .ok_or(TreeAciError::InternalInvariant {
            message: "incoming batch references an unknown outgoing core axis",
        })?;
    let outgoing_stride =
        *core
            .strides
            .get(outgoing_axis)
            .ok_or(TreeAciError::InternalInvariant {
                message: "incoming batch references an unknown outgoing core axis",
            })?;
    let mut incoming_dims = Vec::with_capacity(incoming_axes.len());
    let mut incoming_strides = Vec::with_capacity(incoming_axes.len());
    for (axis_index, &axis) in incoming_axes.iter().enumerate() {
        let dim = *core.dims.get(axis).ok_or(TreeAciError::InternalInvariant {
            message: "incoming batch references an unknown incoming core axis",
        })?;
        let stride = *core
            .strides
            .get(axis)
            .ok_or(TreeAciError::InternalInvariant {
                message: "incoming batch references an unknown incoming core axis",
            })?;
        if frame_matrices[axis_index].nrows() != dim {
            return Err(TreeAciError::InternalInvariant {
                message: "incoming batch frame matrix has the wrong bond dimension",
            });
        }
        incoming_dims.push(dim);
        incoming_strides.push(stride);
    }
    let counts = frame_matrices.iter().map(Matrix::ncols).collect::<Vec<_>>();

    let values = match incoming_axes.len() {
        0 => (0..outgoing_dim)
            .map(|outgoing_value| {
                #[cfg(test)]
                debug_stats::record_core_element_reads(1);
                core.values
                    .get(physical_offset + outgoing_value * outgoing_stride)
                    .copied()
                    .ok_or(TreeAciError::InternalInvariant {
                        message: "incoming batch left the prepared core payload",
                    })
            })
            .collect::<Result<Vec<_>>>()?,
        1 => {
            let core_matrix = single_incoming_core_matrix(
                core,
                outgoing_axis,
                incoming_axes[0],
                physical_offset,
                outgoing_dim,
                incoming_dims[0],
            );
            contract_prepared_core_batched(&core_matrix, &frame_matrices[0], exec)?
                .into_col_major_vec()
        }
        2 => two_incoming_core_matrix_batched(
            core,
            outgoing_axis,
            incoming_axes[0],
            incoming_axes[1],
            physical_offset,
            outgoing_dim,
            incoming_dims[0],
            incoming_dims[1],
            &frame_matrices[0],
            &frame_matrices[1],
            exec,
        )?
        .into_col_major_vec(),
        _ => generalized_incoming_batch(
            core,
            outgoing_axis,
            incoming_axes,
            &incoming_dims,
            &incoming_strides,
            &counts,
            outgoing_dim,
            physical_offset,
            frame_matrices,
            exec,
        )?,
    };

    PackedCandidateBatch::try_new(outgoing_dim, counts, values)
}

/// Contracts three or more incoming components one at a time, extending the
/// exactly-two-incoming decomposition rather than replacing it.
///
/// Step one reproduces [`two_incoming_core_matrix_batched`]'s first stage: for
/// every combination of the remaining incoming bond coordinates it gathers one
/// `outgoing_dim x d_0` core block and multiplies it by the first component's
/// frame matrix, so the peak gathered core memory stays `outgoing_dim * d_0`
/// and the complete `outgoing_dim * prod d_k` core cross is never
/// materialized. Each later step contracts the next component out of the whole
/// running buffer through one backend einsum: the running buffer is
/// `rows x contracted x blocks` and the frame matrix is shared by every block,
/// so `rkb,kc->rcb` contracts all blocks in one call, with both operands
/// borrowed from the existing buffers and the result buffer moved into the next
/// stage.
///
/// Contraction proceeds in incoming-edge order, the same order and the same
/// association the exactly-two-incoming kernel already uses, so degree three
/// and above are the literal continuation of the accepted degree-two
/// reduction rather than a new one.
///
/// # Errors
///
/// Returns [`TreeAciError::SizeOverflow`] on checked Cartesian arithmetic and
/// [`TreeAciError::Numerical`] when the backend rejects a contraction.
#[allow(clippy::too_many_arguments)]
fn generalized_incoming_batch<T: TreeAciScalar>(
    core: &PreparedCore<T>,
    outgoing_axis: usize,
    incoming_axes: &[usize],
    incoming_dims: &[usize],
    incoming_strides: &[usize],
    counts: &[usize],
    outgoing_dim: usize,
    physical_offset: usize,
    frame_matrices: &[Matrix<T>],
    exec: &mut crate::exec::Exec<'_, '_>,
) -> Result<Vec<T>> {
    let degree = incoming_axes.len();
    let mut remaining = checked_product(
        incoming_dims[1..].iter().copied(),
        "incoming batch stage-one blocks",
    )?;
    let mut rows = checked_product([outgoing_dim, counts[0]], "incoming batch stage-one rows")?;
    let mut stage = Vec::with_capacity(checked_product(
        [rows, remaining],
        "incoming batch stage-one elements",
    )?);
    for block in 0..remaining {
        let mut offset = physical_offset;
        let mut quotient = block;
        for axis_index in 1..degree {
            offset += (quotient % incoming_dims[axis_index]) * incoming_strides[axis_index];
            quotient /= incoming_dims[axis_index];
        }
        let core_matrix = single_incoming_core_matrix(
            core,
            outgoing_axis,
            incoming_axes[0],
            offset,
            outgoing_dim,
            incoming_dims[0],
        );
        let product = contract_prepared_core_batched(&core_matrix, &frame_matrices[0], exec)?;
        stage.extend(product.into_col_major_vec());
    }

    for axis_index in 1..degree {
        let contracted = incoming_dims[axis_index];
        remaining /= contracted.max(1);
        let next_rows = rows
            .checked_mul(counts[axis_index])
            .ok_or(TreeAciError::SizeOverflow {
                context: "incoming batch stage rows",
            })?;
        let next_elements = next_rows
            .checked_mul(remaining)
            .ok_or(TreeAciError::SizeOverflow {
                context: "incoming batch stage elements",
            })?;
        // `stage` is `rows x contracted x blocks` in column-major order and every
        // block multiplies the same `contracted x counts` frame matrix, so the
        // whole stage is one `rkb,kc->rcb` einsum: its `rcb` output is already
        // the column-major `next` buffer. Both operands arrive as borrowed read
        // views over the existing buffers and the result's native buffer is
        // transferred into the next stage, so the step copies neither operand
        // nor its output.
        let next = if !stage.is_empty() && next_elements > 0 {
            let stage_read =
                tensor4all_tensorbackend::dense_native_tensor_read_input_from_col_major(
                    &stage,
                    &[rows, contracted, remaining],
                )
                .map_err(|error| TreeAciError::Numerical {
                    message: error.to_string(),
                })?;
            let frame_read =
                tensor4all_tensorbackend::dense_native_tensor_read_input_from_col_major(
                    frame_matrices[axis_index].as_col_major_slice(),
                    &[contracted, counts[axis_index]],
                )
                .map_err(|error| TreeAciError::Numerical {
                    message: error.to_string(),
                })?;
            let stage_ids = [0usize, 1, 2];
            let frame_ids = [1usize, 3];
            let operands = [
                (&stage_read, stage_ids.as_slice()),
                (&frame_read, frame_ids.as_slice()),
            ];
            #[cfg(feature = "diagnostics")]
            let kernel_started = std::time::Instant::now();
            let values = exec
                .einsum_reads::<T>(&operands, &[0, 3, 2])
                .map_err(|message| TreeAciError::Numerical { message })?;
            #[cfg(feature = "diagnostics")]
            diagnostics_record_matmul(kernel_started.elapsed(), 1);
            values
        } else {
            vec![T::default(); next_elements]
        };
        stage = next;
        rows = next_rows;
    }
    Ok(stage)
}

/// Summarizes a directed edge's source node for the branch diagnostics
/// registry: its registry key, coordination number (incoming edges plus
/// the one outgoing edge), and the bond dimensions of every incident edge
/// (outgoing first, then each incoming edge in order).
///
/// The key is namespaced by the operand index `input` so that identically
/// labelled nodes of two different input trees do not merge into a single
/// registry entry. `bond_dims` always has exactly `coordination_number`
/// entries; an edge whose bond index cannot be resolved contributes a `0`
/// sentinel.
#[cfg(feature = "diagnostics")]
fn diagnostics_node_topology<V: TreeAciNode>(
    tree: &TreeTN<IdxTensor, V>,
    problem: &PreparedTreeProblem<V>,
    directed: &DirectedEdge<V>,
    directed_edge: DirectedEdgeId,
    input: usize,
) -> (String, diagnostics::NodeShape) {
    let coordination_number = directed.incoming_to_from.len() + 1;
    let mut bond_dims = Vec::with_capacity(coordination_number);
    bond_dims.push(outgoing_bond(tree, problem, directed_edge).map_or(0, |index| index.dim()));
    for &incoming in &directed.incoming_to_from {
        bond_dims.push(outgoing_bond(tree, problem, incoming).map_or(0, |index| index.dim()));
    }
    (
        format!("input:{input}:{:?}", directed.from),
        diagnostics::NodeShape {
            physical_dim: problem.physical[problem.node_positions[&directed.from]].local_dim,
            bond_dims,
        },
    )
}

/// Records one batched/single candidate-frame computation into the branch
/// diagnostics registry, keyed by the operand index and the directed edge's
/// source node.
#[cfg(feature = "diagnostics")]
#[allow(clippy::too_many_arguments)]
fn diagnostics_record_frame<V: TreeAciNode>(
    tree: &TreeTN<IdxTensor, V>,
    problem: &PreparedTreeProblem<V>,
    directed: &DirectedEdge<V>,
    directed_edge: DirectedEdgeId,
    input: usize,
    started: (std::time::Instant, diagnostics::KernelDiagnostics),
    hits: u64,
    misses: u64,
) {
    let (node, shape) = diagnostics_node_topology(tree, problem, directed, directed_edge, input);
    diagnostics::record_frame(
        &node,
        shape,
        diagnostics::PhaseMeasurement {
            elapsed: started.0.elapsed(),
            hits,
            misses,
            kernel: diagnostics::kernel_snapshot().since(started.1),
        },
    );
}

fn outgoing_bond<'a, V: TreeAciNode>(
    input: &'a TreeTN<IdxTensor, V>,
    problem: &PreparedTreeProblem<V>,
    edge: DirectedEdgeId,
) -> Result<&'a DynIndex> {
    let edge = problem
        .directed_edges
        .get(edge)
        .ok_or(TreeAciError::InternalInvariant {
            message: "frame references an unknown directed edge",
        })?;
    let graph_edge =
        input
            .edge_between(&edge.from, &edge.to)
            .ok_or(TreeAciError::InternalInvariant {
                message: "prepared input is missing a directed cut bond",
            })?;
    input
        .bond_index(graph_edge)
        .ok_or(TreeAciError::InternalInvariant {
            message: "prepared input edge is missing its bond index",
        })
}

fn prepare_cores<T: TreeAciScalar, V: TreeAciNode>(
    input: &TreeTN<IdxTensor, V>,
    problem: &PreparedTreeProblem<V>,
    exec: &Exec<'_, '_>,
) -> Result<Vec<PreparedCore<T>>> {
    problem
        .node_order
        .iter()
        .map(|node| {
            let node_index = input
                .node_index(node)
                .ok_or(TreeAciError::InternalInvariant {
                    message: "frame input is missing a prepared node",
                })?;
            let tensor = input
                .tensor(node_index)
                .ok_or(TreeAciError::InternalInvariant {
                    message: "frame input is missing a prepared core",
                })?;
            let indices = tensor.indices().to_vec();
            let dims = indices.iter().map(IndexLike::dim).collect::<Vec<_>>();
            let mut strides = Vec::with_capacity(dims.len());
            let mut stride = 1usize;
            for dim in &dims {
                strides.push(stride);
                stride = stride.checked_mul(*dim).ok_or(TreeAciError::SizeOverflow {
                    context: "prepared core strides",
                })?;
            }
            let values = exec
                .values::<T>(tensor)
                .map_err(|error| TreeAciError::ScalarKind {
                    message: error.to_string(),
                })?;
            Ok(PreparedCore {
                indices,
                dims,
                strides,
                values,
            })
        })
        .collect()
}

fn axis_of(indices: &[DynIndex], target: &DynIndex) -> Result<usize> {
    #[cfg(test)]
    debug_stats::record_axis_lookup();
    indices
        .iter()
        .position(|index| index == target)
        .ok_or(TreeAciError::InternalInvariant {
            message: "prepared core is missing a required full-equality index",
        })
}

#[cfg(test)]
mod tests;
