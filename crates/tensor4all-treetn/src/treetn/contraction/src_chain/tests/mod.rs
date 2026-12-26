use std::cell::Cell;

use super::PrefixCache;
use crate::treetn::contraction::src_probe::{
    batch_range_from_segments, ContextSrcOps, ProbeBank, SrcOps,
};
use crate::treetn::contraction::SessionViewLeaves;
use num_complex::Complex64;
use tensor4all_core::{DynIndex, IdxTensor, IndexLike};
use tensor4all_tensorbackend::{explicit::Session, CpuEngine, TensorElement};

fn two_site_local(dim: usize) -> (IdxTensor, IdxTensor, IdxTensor, IdxTensor) {
    let s0_out = DynIndex::new_dyn(dim);
    let s0_in = DynIndex::new_dyn(dim);
    let s1_out = DynIndex::new_dyn(dim);
    let elements = dim * dim;
    let a0 = IdxTensor::from_dense(vec![s0_out, s0_in.clone()], vec![0.1; elements]).unwrap();
    let b0 = IdxTensor::from_dense(vec![s0_in], vec![0.2; dim]).unwrap();
    let a1 = IdxTensor::from_dense(vec![s1_out.clone()], vec![0.3; dim]).unwrap();
    let b1 = IdxTensor::from_dense(vec![s1_out], vec![0.4; dim]).unwrap();
    (a0, b0, a1, b1)
}

#[test]
fn request_grows_a_fresh_segment_and_reuses_a_previously_cached_one() {
    let context = tensor4all_tensorbackend::ExecutionContext::Cpu(
        tensor4all_tensorbackend::default_cpu_execution_context(),
    );
    let (a0, b0, a1, b1) = two_site_local(3);
    let local = vec![(&a0, &b0), (&a1, &b1)];
    let outputs = vec![vec![a0.indices()[0].clone()], vec![a1.indices()[0].clone()]];
    let mut probes = ProbeBank::from_seed(
        outputs.iter().flat_map(|o| o.iter().cloned()).collect(),
        1,
        42,
    )
    .unwrap();
    let ops = ContextSrcOps(&context);
    let mut cache = PrefixCache::new(&local, &outputs, 3, None);

    probes
        .extend_to(cache.width_after_request(0, 3).unwrap())
        .unwrap();
    let (first, first_batch) = cache.request(0, 0, 3, &probes, &ops).unwrap();
    assert_eq!(first_batch.dim(), 3);
    // Site 0's own output index (`s0_out`) is one of `outputs[0]`, so it
    // is contracted away against the probe columns rather than kept --
    // like `s0_in` (the a0/b0 shared bond), it does not survive into the
    // prefix. Only the batch axis remains external.
    assert_eq!(first.dims().len(), 1); // [batch]

    // Requesting the same already-cached range again must not recompute
    // it -- assert the returned tensor is bit-identical (a fresh
    // recomputation of the same probes would also be numerically
    // identical here since ProbeBank is deterministic, so this alone
    // isn't proof of reuse; the ragged-boundary test below adds a
    // segment-count assertion that actually proves it).
    probes
        .extend_to(cache.width_after_request(0, 3).unwrap())
        .unwrap();
    let (again, again_batch) = cache.request(0, 0, 3, &probes, &ops).unwrap();
    assert_eq!(again_batch.dim(), first_batch.dim());
    assert_eq!(
        again.to_vec::<f64>().unwrap(),
        first.to_vec::<f64>().unwrap()
    );
}

#[test]
fn request_overgenerates_a_full_post_initial_segment_for_reuse() {
    let context = tensor4all_tensorbackend::ExecutionContext::Cpu(
        tensor4all_tensorbackend::default_cpu_execution_context(),
    );
    let (a0, b0, a1, b1) = two_site_local(3);
    let local = vec![(&a0, &b0), (&a1, &b1)];
    let outputs = vec![vec![a0.indices()[0].clone()], vec![a1.indices()[0].clone()]];
    let mut probes = ProbeBank::from_seed(
        outputs.iter().flat_map(|o| o.iter().cloned()).collect(),
        1,
        42,
    )
    .unwrap();
    // batch_size 3, first caller only needs width 4. The cache computes
    // a full second increment so a later width-3 request can reuse it.
    let ops = ContextSrcOps(&context);
    let mut cache = PrefixCache::new(&local, &outputs, 3, None);
    probes
        .extend_to(cache.width_after_request(0, 4).unwrap())
        .unwrap();
    let (_first, _) = cache.request(0, 0, 4, &probes, &ops).unwrap();
    assert_eq!(cache.segments[0].len(), 2, "expected two width-3 segments");
    assert_eq!(
        cache.segments[0][1].2, 3,
        "post-initial growth should use the full rank increment"
    );

    // A later caller can reuse that full segment directly.
    probes
        .extend_to(cache.width_after_request(3, 3).unwrap())
        .unwrap();
    let (_second, second_batch) = cache.request(0, 3, 3, &probes, &ops).unwrap();
    assert_eq!(second_batch.dim(), 3);
    assert_eq!(
        cache.segments[0].len(),
        2,
        "re-reading an existing aligned segment must not grow a new one"
    );
}

#[test]
fn request_extends_only_needed_segments_to_requested_site() {
    let context = tensor4all_tensorbackend::ExecutionContext::Cpu(
        tensor4all_tensorbackend::default_cpu_execution_context(),
    );
    let outputs = (0..3).map(|_| DynIndex::new_dyn(3)).collect::<Vec<_>>();
    let inner = (0..3).map(|_| DynIndex::new_dyn(3)).collect::<Vec<_>>();
    let tensors = (0..3)
        .map(|site| {
            (
                IdxTensor::from_dense(
                    vec![outputs[site].clone(), inner[site].clone()],
                    vec![0.1; 9],
                )
                .unwrap(),
                IdxTensor::from_dense(vec![inner[site].clone()], vec![0.2; 3]).unwrap(),
            )
        })
        .collect::<Vec<_>>();
    let local = tensors.iter().map(|(a, b)| (a, b)).collect::<Vec<_>>();
    let site_outputs = outputs
        .iter()
        .cloned()
        .map(|output| vec![output])
        .collect::<Vec<_>>();
    let mut probes = ProbeBank::from_seed(outputs.clone(), 1, 42).unwrap();
    let ops = ContextSrcOps(&context);
    let mut cache = PrefixCache::new(&local, &site_outputs, 2, None);

    probes
        .extend_to(cache.width_after_request(0, 2).unwrap())
        .unwrap();
    cache.request(0, 0, 2, &probes, &ops).unwrap();
    probes
        .extend_to(cache.width_after_request(2, 2).unwrap())
        .unwrap();
    cache.request(0, 2, 2, &probes, &ops).unwrap();
    assert_eq!(cache.segments[0].len(), 2);
    assert!(
        cache.segments[1].is_empty(),
        "site 1 must stay lazy while only site 0 is requested"
    );

    probes
        .extend_to(cache.width_after_request(0, 2).unwrap())
        .unwrap();
    let (lazy, _) = cache.request(1, 0, 2, &probes, &ops).unwrap();
    assert_eq!(
        cache.segments[1].len(),
        1,
        "requesting the first range must not extend a later segment"
    );

    let mut direct_probes = ProbeBank::from_seed(outputs, 1, 42).unwrap();
    let ops = ContextSrcOps(&context);
    let mut direct = PrefixCache::new(&local, &site_outputs, 2, None);
    direct_probes
        .extend_to(direct.width_after_request(0, 2).unwrap())
        .unwrap();
    let (expected, _) = direct.request(1, 0, 2, &direct_probes, &ops).unwrap();
    assert_eq!(
        lazy.to_vec::<f64>().unwrap(),
        expected.to_vec::<f64>().unwrap()
    );

    probes
        .extend_to(cache.width_after_request(4, 2).unwrap())
        .unwrap();
    let (later, _) = cache.request(1, 4, 2, &probes, &ops).unwrap();
    assert_eq!(
        cache.segments[1].len(),
        3,
        "growing while ragged must fill the missing segment before appending"
    );
    probes
        .extend_to(cache.width_after_request(2, 2).unwrap())
        .unwrap();
    let (middle, _) = cache.request(1, 2, 2, &probes, &ops).unwrap();

    direct_probes
        .extend_to(direct.width_after_request(2, 2).unwrap())
        .unwrap();
    let (expected_middle, _) = direct.request(1, 2, 2, &direct_probes, &ops).unwrap();
    direct_probes
        .extend_to(direct.width_after_request(4, 2).unwrap())
        .unwrap();
    let (expected_later, _) = direct.request(1, 4, 2, &direct_probes, &ops).unwrap();
    assert_eq!(
        middle.to_vec::<f64>().unwrap(),
        expected_middle.to_vec::<f64>().unwrap()
    );
    assert_eq!(
        later.to_vec::<f64>().unwrap(),
        expected_later.to_vec::<f64>().unwrap()
    );
}

#[test]
fn request_misaligned_range_spanning_a_segment_boundary_matches_a_direct_reference() {
    let context = tensor4all_tensorbackend::ExecutionContext::Cpu(
        tensor4all_tensorbackend::default_cpu_execution_context(),
    );
    let (a0, b0, a1, b1) = two_site_local(3);
    let local = vec![(&a0, &b0), (&a1, &b1)];
    let outputs = vec![vec![a0.indices()[0].clone()], vec![a1.indices()[0].clone()]];
    let index_list = outputs
        .iter()
        .flat_map(|o| o.iter().cloned())
        .collect::<Vec<_>>();
    let mut probes = ProbeBank::from_seed(index_list.clone(), 1, 42).unwrap();
    // batch_size 2: the first request exactly fills one aligned segment
    // [0,2); the second request [1,3) straddles that segment's right
    // boundary and the freshly grown [2,3) segment, so neither stored
    // segment alone covers [1,3) -- this must hit the misaligned
    // fallback (unlike the ragged-reuse test above, whose second
    // request re-reads an existing segment exactly and so never
    // exercises this branch).
    let ops = ContextSrcOps(&context);
    let mut cache = PrefixCache::new(&local, &outputs, 2, None);
    probes
        .extend_to(cache.width_after_request(0, 2).unwrap())
        .unwrap();
    let (_first, _) = cache.request(0, 0, 2, &probes, &ops).unwrap();
    assert_eq!(
        cache.segments[0].len(),
        1,
        "first request should be a single aligned segment"
    );

    probes
        .extend_to(cache.width_after_request(1, 2).unwrap())
        .unwrap();
    let (misaligned, misaligned_batch) = cache.request(0, 1, 2, &probes, &ops).unwrap();
    assert_eq!(misaligned_batch.dim(), 2);
    assert_eq!(
        cache.segments[0].len(),
        2,
        "the misaligned request should grow a second segment covering [2,3) \
         but still needs to split and join segments, since [1,3) \
         does not align with either stored segment's boundaries"
    );

    // Ground truth: an independent probe bank/prefix computation for the
    // same [1, 3) range, built without going through `PrefixCache` at
    // all.
    let mut reference_probes = ProbeBank::from_seed(index_list, 1, 42).unwrap();
    reference_probes.extend_to(3).unwrap();
    let reference_batch = DynIndex::new_link(2).unwrap();
    let context = tensor4all_tensorbackend::ExecutionContext::Cpu(
        tensor4all_tensorbackend::default_cpu_execution_context(),
    );
    let reference = crate::treetn::contraction::src_probe::probed_site_pair_batch_range(
        &a0,
        &b0,
        &outputs[0],
        &reference_probes,
        1,
        2,
        &reference_batch,
        &context,
    )
    .unwrap();

    assert_eq!(
        misaligned.to_vec::<f64>().unwrap(),
        reference.to_vec::<f64>().unwrap(),
        "misaligned fallback result must match a directly computed reference"
    );
}

/// Counts the column movements a range request asks for and forwards them.
struct CountingOps<'a> {
    inner: &'a dyn SrcOps<IdxTensor>,
    selected_columns: Cell<usize>,
    selections: Cell<usize>,
    concatenations: Cell<usize>,
}

impl SrcOps<IdxTensor> for CountingOps<'_> {
    fn index_select(
        &self,
        tensor: &IdxTensor,
        source: &DynIndex,
        target: DynIndex,
        positions: &[usize],
    ) -> anyhow::Result<IdxTensor> {
        self.selections.set(self.selections.get() + 1);
        self.selected_columns
            .set(self.selected_columns.get() + positions.len());
        self.inner.index_select(tensor, source, target, positions)
    }

    fn concatenate(
        &self,
        tensors: &[&IdxTensor],
        sources: &[DynIndex],
        index: DynIndex,
    ) -> anyhow::Result<IdxTensor> {
        self.concatenations.set(self.concatenations.get() + 1);
        self.inner.concatenate(tensors, sources, index)
    }
}

/// Every range over segments of widths 3, 4 and 2 gives the columns of the
/// whole batch, selects each cut segment once, and joins the pieces once.
fn check_batch_ranges<T>(ops: &dyn SrcOps<IdxTensor>, value: impl Fn(usize) -> T)
where
    T: TensorElement + tensor4all_tensorbackend::StorageScalar + PartialEq + std::fmt::Debug,
{
    const ROWS: usize = 5;
    let row = DynIndex::new_dyn(ROWS);
    let all = (0..9 * ROWS).map(value).collect::<Vec<T>>();
    let bounds = [0, 3, 7, 9];
    let segments = bounds
        .windows(2)
        .map(|range| {
            let batch = DynIndex::new_link(range[1] - range[0]).unwrap();
            let data = all[range[0] * ROWS..range[1] * ROWS].to_vec();
            let tensor = IdxTensor::from_dense(vec![row.clone(), batch.clone()], data).unwrap();
            (tensor, batch)
        })
        .collect::<Vec<_>>();
    let borrowed = || segments.iter().map(|(tensor, batch)| (tensor, batch));

    for start in 0..9 {
        for end in start + 1..=9 {
            let counting = CountingOps {
                inner: ops,
                selected_columns: Cell::new(0),
                selections: Cell::new(0),
                concatenations: Cell::new(0),
            };
            let (tensor, batch) =
                batch_range_from_segments(borrowed(), start, end - start, &counting).unwrap();
            assert_eq!(tensor.indices(), &[row.clone(), batch]);
            assert_eq!(
                tensor.dense_host_values::<T>().unwrap(),
                &all[start * ROWS..end * ROWS],
                "columns [{start}, {end})"
            );
            let overlaps = bounds
                .windows(2)
                .map(|range| (range[0].max(start)..range[1].min(end), range[1] - range[0]))
                .filter(|(columns, _)| !columns.is_empty())
                .collect::<Vec<_>>();
            let cut = overlaps
                .iter()
                .filter(|(columns, width)| columns.len() < *width)
                .map(|(columns, _)| columns.len())
                .collect::<Vec<_>>();
            assert_eq!(counting.selections.get(), cut.len());
            assert_eq!(counting.selected_columns.get(), cut.iter().sum::<usize>());
            assert_eq!(
                counting.concatenations.get(),
                usize::from(overlaps.len() > 1)
            );
        }
    }
    assert!(batch_range_from_segments(borrowed(), 7, 3, ops).is_err());
    assert!(batch_range_from_segments(borrowed(), 2, 0, ops).is_err());
    assert!(batch_range_from_segments(borrowed(), usize::MAX, 2, ops).is_err());
}

#[test]
fn batch_ranges_select_each_cut_segment_once() {
    let context = tensor4all_tensorbackend::ExecutionContext::Cpu(
        tensor4all_tensorbackend::default_cpu_execution_context(),
    );
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let session_ops = SessionViewLeaves::new(&mut session);
    let routes: [&dyn SrcOps<IdxTensor>; 2] = [&ContextSrcOps(&context), &session_ops];
    for ops in routes {
        check_batch_ranges::<f64>(ops, |k| k as f64);
        check_batch_ranges::<Complex64>(ops, |k| Complex64::new(k as f64, -1.0));
    }
}

/// A cache with a stride drops environments and computes them again, but serves
/// the same tensors as one that stores everything, in the order of the sweep.
#[test]
fn stride_serves_the_same_prefixes_with_fewer_stored() {
    use rand::{Rng, SeedableRng};
    let sites = 10;
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1867);
    let mut chain = |inputs: &[DynIndex], outputs: Option<&[DynIndex]>| -> Vec<IdxTensor> {
        let bonds: Vec<_> = (1..sites).map(|_| DynIndex::new_dyn(2)).collect();
        (0..sites)
            .map(|site| {
                let mut indices = vec![inputs[site].clone()];
                indices.extend(outputs.map(|outputs| outputs[site].clone()));
                indices.extend(site.checked_sub(1).map(|left| bonds[left].clone()));
                indices.extend(bonds.get(site).cloned());
                let len = indices.iter().map(|index| index.dim).product::<usize>();
                let values = (0..len).map(|_| rng.random::<f64>() - 0.5).collect();
                IdxTensor::from_dense(indices, values).unwrap()
            })
            .collect()
    };
    let fresh = || (0..sites).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let (inputs, output_sites) = (fresh(), fresh());
    let (state, operator) = (chain(&inputs, None), chain(&inputs, Some(&output_sites)));
    let local: Vec<_> = state.iter().zip(&operator).collect();
    let outputs: Vec<_> = output_sites.iter().map(|o| vec![o.clone()]).collect();
    let context = tensor4all_tensorbackend::ExecutionContext::Cpu(
        tensor4all_tensorbackend::default_cpu_execution_context(),
    );
    let ops = ContextSrcOps(&context);
    let mut probes = ProbeBank::from_seed(output_sites, 1, 7).unwrap();
    probes.extend_to(12).unwrap();
    let same = |(a, a_batch): (IdxTensor, DynIndex), (b, b_batch): (IdxTensor, DynIndex)| {
        let a = a.replaceind(&a_batch, &b_batch).unwrap();
        assert!(a.distance(&b).unwrap() < 1.0e-13);
    };

    // Requests as in the sweep: growing widths, some off the segment grid.
    let requests = [
        (8, 0, 2),
        (8, 2, 3),
        (7, 0, 5),
        (7, 5, 3),
        (5, 0, 3),
        (4, 1, 6),
        (1, 0, 10),
    ];
    let mut full = PrefixCache::new(&local, &outputs, 3, None);
    let mut swept = PrefixCache::new(&local, &outputs, 3, None);
    let mut partial = PrefixCache::new(&local, &outputs, 3, Some(3));
    for (site, start, width) in requests {
        // The sweep is done with everything right of `site`.
        swept.release(site + 1);
        partial.release(site + 1);
        same(
            swept.request(site, start, width, &probes, &ops).unwrap(),
            full.request(site, start, width, &probes, &ops).unwrap(),
        );
        same(
            partial.request(site, start, width, &probes, &ops).unwrap(),
            full.request(site, start, width, &probes, &ops).unwrap(),
        );
        for cache in [&swept, &partial] {
            for (stored, segments) in cache.segments.iter().enumerate() {
                assert!(segments.is_empty() || stored <= site);
            }
        }
    }
    // Only site 0, where every later computation starts, outlives the sweep.
    for cache in [&mut swept, &mut partial] {
        cache.release(0);
        assert!(!cache.segments[0].is_empty());
        assert!(cache.segments[1..].iter().all(Vec::is_empty));
    }

    let mut full = super::BatchedPrefixCache::new(&local, &outputs, None);
    let mut swept = super::BatchedPrefixCache::new(&local, &outputs, None);
    let mut partial = super::BatchedPrefixCache::new(&local, &outputs, Some(3));
    for (site, width) in [(8, 4), (7, 4), (5, 9), (4, 9), (3, 6), (0, 6)] {
        swept.release(site + 1);
        partial.release(site + 1);
        same(
            swept.batch(site, width, &probes, &ops).unwrap(),
            full.batch(site, width, &probes, &ops).unwrap(),
        );
        assert!(swept.combined.len() <= site + 1);
        same(
            partial.batch(site, width, &probes, &ops).unwrap(),
            full.batch(site, width, &probes, &ops).unwrap(),
        );
        assert!(partial.combined.iter().flatten().count() <= 1 + site / 3 + 1);
    }
    swept.release(0);
    assert_eq!(swept.combined.len(), 1);
}
