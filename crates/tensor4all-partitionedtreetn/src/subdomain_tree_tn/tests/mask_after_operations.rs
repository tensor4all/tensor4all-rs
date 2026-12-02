//! The stored-tensor mask invariant across the numerical operations (#1477).
//!
//! [`SubDomainTreeTN`] documents that the stored TreeTN is eagerly masked:
//! every original site axis is retained and values outside the projector are
//! zero. `new`/`from_treetn` establish that invariant by construction; every
//! operation that stores a numerically rewritten network must re-establish it
//! instead of trusting the factorization to leave the off-projector entries
//! exactly zero. These tests pin the invariant after `truncate` (eager and on a
//! session) and after the pair `contract`, and they check that re-establishing
//! it leaves the represented tensor unchanged to roundoff.

use num_complex::Complex64;
use tensor4all_core::{DynIndex, IdxTensor, IndexLike, SvdTruncationPolicy};
use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
use tensor4all_treetn::{contraction::ContractionOptions, SumEngine, TreeTN, TruncationOptions};

use crate::partitioned_tree_tn::PartitionedTreeTN;
use crate::projector::Projector;
use crate::subdomain_tree_tn::SubDomainTreeTN;

/// Largest stored magnitude over the node carrying `site`, and largest stored
/// magnitude there on the axes of `site` away from `value`.
fn stored_off_and_max(patch: &SubDomainTreeTN<usize>, site: &DynIndex, value: usize) -> (f64, f64) {
    let data = patch.data();
    for name in data.node_names() {
        let node = data.node_index(&name).expect("node name has a node index");
        let tensor = data.tensor(node).expect("node has a tensor");
        let Some(axis) = tensor.indices().iter().position(|index| index == site) else {
            continue;
        };
        let dims = tensor.dims();
        // Column-major strides: `axis` counts from the least significant leg.
        let stride: usize = dims[..axis].iter().product();
        let entries = tensor
            .to_vec::<Complex64>()
            .expect("payload is readable on the host");
        let mut off: f64 = 0.0;
        let mut max: f64 = 0.0;
        for (position, entry) in entries.iter().enumerate() {
            max = max.max(entry.norm());
            if (position / stride) % dims[axis] != value {
                off = off.max(entry.norm());
            }
        }
        return (off, max);
    }
    panic!("the site is carried by no node");
}

/// Off-projector norm of the represented tensor, relative to its own norm.
fn represented_off_ratio(patch: &SubDomainTreeTN<usize>, site: &DynIndex, value: usize) -> f64 {
    let dense = patch.data().to_dense().expect("represented tensor");
    let axis = dense
        .indices()
        .iter()
        .position(|index| index == site)
        .expect("the site is part of the represented tensor");
    let dims = dense.dims();
    let stride: usize = dims[..axis].iter().product();
    let entries = dense
        .to_vec::<Complex64>()
        .expect("payload is readable on the host");
    let (mut off, mut total) = (0.0_f64, 0.0_f64);
    for (position, entry) in entries.iter().enumerate() {
        let weight = entry.norm_sqr();
        total += weight;
        if (position / stride) % dims[axis] != value {
            off += weight;
        }
    }
    (off / total).sqrt()
}

/// Deterministic pseudo-random values in `[-1, 1)`.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// A chain with one node per entry of `sites_per_node` and the given bond
/// dimension on every internal bond.
///
/// Each node carries its left bond (except the first), its sites in the given
/// order, then its right bond (except the last). Entry magnitudes fall by
/// `decay` per right-bond coordinate, so the bond spectra decay fast and
/// canonicalization has weight to move off the projected slice.
fn chain(
    sites_per_node: &[Vec<DynIndex>],
    bond: usize,
    seed: u64,
    decay: f64,
) -> TreeTN<IdxTensor, usize> {
    let n = sites_per_node.len();
    let bonds: Vec<DynIndex> = (0..n - 1).map(|_| DynIndex::new_dyn(bond)).collect();
    let mut random = Lcg(seed);
    let mut tensors = Vec::with_capacity(n);
    for (node, sites) in sites_per_node.iter().enumerate() {
        let mut indices = Vec::with_capacity(sites.len() + 2);
        if node > 0 {
            indices.push(bonds[node - 1].clone());
        }
        indices.extend(sites.iter().cloned());
        if node + 1 < n {
            indices.push(bonds[node].clone());
        }
        let len: usize = indices.iter().map(|index| index.dim()).product();
        // The right bond, when present, is the last (fastest) leg.
        let stride = if node + 1 < n { len / bond } else { len };
        let entries = (0..len)
            .map(|position| {
                Complex64::new(random.next(), random.next())
                    * decay.powi((position / stride) as i32)
            })
            .collect();
        tensors.push(IdxTensor::from_dense(indices, entries).expect("valid node tensor"));
    }
    TreeTN::from_tensors(tensors, (0..n).collect()).expect("valid chain")
}

/// The reproducer of #1477: a truncation with a fast-decaying bond spectrum
/// must leave the stored tensor of the projected site exactly zero outside the
/// projector, and must not change the represented tensor beyond roundoff.
#[test]
fn truncate_keeps_the_stored_tensor_of_a_projected_site_masked() {
    let dims = [2usize, 2, 2, 2, 2, 2, 2, 3];
    let sites: Vec<DynIndex> = dims.iter().map(|&dim| DynIndex::new_dyn(dim)).collect();
    let nodes: Vec<Vec<DynIndex>> = sites.iter().map(|site| vec![site.clone()]).collect();
    let tree = chain(&nodes, 8, 1, 1e-2);
    let (site, value) = (&sites[3], 0);
    let projector = Projector::from_pairs([(site.clone(), value)]).expect("valid projector");
    let mut patch = SubDomainTreeTN::new(tree, projector).expect("construction masks exactly");
    let before = patch.data().to_dense().expect("represented tensor");

    let (off, max) = stored_off_and_max(&patch, site, value);
    assert_eq!(
        off, 0.0,
        "construction must mask exactly; tensor max {max:.3e}"
    );

    let policy = SvdTruncationPolicy::new(1e-30)
        .with_squared_values()
        .with_discarded_tail_sum();
    patch
        .truncate(&0, TruncationOptions::new().with_svd_policy(policy))
        .expect("truncation succeeds");

    let (off, max) = stored_off_and_max(&patch, site, value);
    assert_eq!(
        off, 0.0,
        "truncate stored a projected-site tensor with out-of-projector mass {off:.3e} \
         relative to its largest entry {max:.3e}"
    );

    // The represented tensor is a truncation of the same projection, so
    // re-establishing the stored mask must not move it beyond roundoff.
    let after = patch.data().to_dense().expect("represented tensor");
    let ratio = represented_off_ratio(&patch, site, value);
    assert!(
        ratio < 1.0e-12,
        "represented tensor leaves the projector by {ratio:.3e}"
    );
    let change = before.distance(&after).expect("comparable tensors");
    let scale = before
        .norm()
        .expect("norm")
        .max(after.norm().expect("norm"))
        .max(f64::MIN_POSITIVE);
    assert!(
        change / scale < 1.0e-12,
        "masking after truncation moved the represented tensor by {:.3e} relative",
        change / scale
    );
}

/// The same invariant on the explicit-session truncation route, which masks
/// through a different backend path.
#[test]
fn truncate_on_session_keeps_the_stored_tensor_of_a_projected_site_masked() {
    let dims = [2usize, 2, 2, 2, 2, 2, 2, 3];
    let sites: Vec<DynIndex> = dims.iter().map(|&dim| DynIndex::new_dyn(dim)).collect();
    let nodes: Vec<Vec<DynIndex>> = sites.iter().map(|site| vec![site.clone()]).collect();
    let (site, value) = (&sites[3], 0);
    let projector = Projector::from_pairs([(site.clone(), value)]).expect("valid projector");
    let mut patch = SubDomainTreeTN::new(chain(&nodes, 8, 1, 1e-2), projector)
        .expect("construction masks exactly");

    let policy = SvdTruncationPolicy::new(1e-30)
        .with_squared_values()
        .with_discarded_tail_sum();
    let mut backend = CpuBackend::with_threads(1).expect("CPU backend");
    let mut session = Session::new(backend.engine_mut());
    patch
        .truncate_on_session(
            &0,
            TruncationOptions::new().with_svd_policy(policy),
            &mut session,
        )
        .expect("truncation succeeds");

    let (off, max) = stored_off_and_max(&patch, site, value);
    assert_eq!(
        off, 0.0,
        "truncate_on_session stored a projected-site tensor with out-of-projector mass \
         {off:.3e} relative to its largest entry {max:.3e}"
    );
    let ratio = represented_off_ratio(&patch, site, value);
    assert!(
        ratio < 1.0e-12,
        "represented tensor leaves the projector by {ratio:.3e}"
    );
}

/// A pair contraction canonicalizes both networks before contracting them,
/// which can move weight out of the projected slice of a node tensor even
/// though the surrounding tensors cancel it in the represented tensor. The
/// stored tensors of the projected site must be masked again.
#[test]
fn pair_contract_keeps_the_stored_tensor_of_a_projected_site_masked() {
    let left_sites: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let right_sites: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    // Node 1 of both operands carries its own site and the contracted one.
    let shared = DynIndex::new_dyn(2);
    let left = chain(
        &[
            vec![left_sites[0].clone()],
            vec![left_sites[1].clone(), shared.clone()],
            vec![DynIndex::new_dyn(2)],
        ],
        8,
        7,
        0.5,
    );
    let right = chain(
        &[
            vec![right_sites[0].clone()],
            vec![right_sites[1].clone(), shared],
            vec![DynIndex::new_dyn(2)],
        ],
        8,
        23,
        0.5,
    );

    let projected = &left_sites[1];
    let projector = Projector::from_pairs([(projected.clone(), 0)]).expect("valid projector");
    let left = SubDomainTreeTN::new(left, projector).expect("left patch");
    let right = SubDomainTreeTN::new(right, Projector::default()).expect("right patch");

    let contracted = left
        .contract(&right, &1, ContractionOptions::default())
        .expect("compatible pair")
        .expect("compatible projectors");

    let (off, max) = stored_off_and_max(&contracted, projected, 0);
    assert_eq!(
        off, 0.0,
        "pair contract stored a projected-site tensor with out-of-projector mass {off:.3e} \
         relative to its largest entry {max:.3e}"
    );
    let ratio = represented_off_ratio(&contracted, projected, 0);
    assert!(
        ratio < 1.0e-12,
        "represented tensor leaves the projector by {ratio:.3e}"
    );
}

/// Strict addition builds the direct sum of two masked node tensors, so it
/// places the off-projector zero blocks unchanged; the exact sum must keep
/// exactly masked stored tensors without an extra mask.
#[test]
fn exact_sum_keeps_the_stored_tensors_of_a_projected_site_masked() {
    let dims = [2usize, 2, 2, 2];
    let sites: Vec<DynIndex> = dims.iter().map(|&dim| DynIndex::new_dyn(dim)).collect();
    let nodes: Vec<Vec<DynIndex>> = sites.iter().map(|site| vec![site.clone()]).collect();
    let (site, value) = (&sites[2], 1);
    let projector = Projector::from_pairs([(site.clone(), value)]).expect("valid projector");
    let first = SubDomainTreeTN::new(chain(&nodes, 8, 3, 1e-2), projector.clone())
        .expect("first masked patch");
    let second =
        SubDomainTreeTN::new(chain(&nodes, 8, 5, 1e-2), projector).expect("second masked patch");

    let sum = SubDomainTreeTN::exact_sum(&[&first, &second], SumEngine::Binary)
        .expect("compatible terms");

    let (off, max) = stored_off_and_max(&sum, site, value);
    assert_eq!(
        off, 0.0,
        "exact sum stored a projected-site tensor with out-of-projector mass {off:.3e} \
         relative to its largest entry {max:.3e}"
    );
}

/// The partitioned contraction of the issue: two contributions reach one
/// output projector (only the contracted index distinguishes them), are summed
/// exactly, and the sum is truncated. The stored patch of the projected site
/// must stay exactly masked.
#[test]
fn partitioned_contract_keeps_the_stored_tensor_of_a_projected_site_masked() {
    let left_sites: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let right_sites: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let shared = DynIndex::new_dyn(2);
    let left_tree = chain(
        &[
            vec![left_sites[0].clone()],
            vec![left_sites[1].clone(), shared.clone()],
            vec![DynIndex::new_dyn(2)],
        ],
        8,
        7,
        0.5,
    );
    let right_tree = chain(
        &[
            vec![right_sites[0].clone()],
            vec![right_sites[1].clone(), shared.clone()],
            vec![DynIndex::new_dyn(2)],
        ],
        8,
        23,
        0.5,
    );

    let projected = &left_sites[1];
    let left = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            left_tree.clone(),
            Projector::from_pairs([(projected.clone(), 0)]).expect("valid projector"),
        )
        .expect("left patch"),
        SubDomainTreeTN::new(
            left_tree,
            Projector::from_pairs([(projected.clone(), 1)]).expect("valid projector"),
        )
        .expect("left patch"),
    ])
    .expect("disjoint left patches");
    let right = PartitionedTreeTN::from_subdomains(vec![
        SubDomainTreeTN::new(
            right_tree.clone(),
            Projector::from_pairs([(shared.clone(), 0)]).expect("valid projector"),
        )
        .expect("right patch"),
        SubDomainTreeTN::new(
            right_tree,
            Projector::from_pairs([(shared, 1)]).expect("valid projector"),
        )
        .expect("right patch"),
    ])
    .expect("disjoint right patches");

    // The two contributions to each output projector are summed exactly and
    // the bond is truncated afterwards, which is where residue appeared.
    let contracted = left
        .contract(
            &right,
            &1,
            ContractionOptions::default().with_max_bond_dim(2),
        )
        .expect("compatible partitions");

    assert_eq!(contracted.len(), 2);
    for value in [0, 1] {
        let key = Projector::from_pairs([(projected.clone(), value)]).expect("valid projector");
        let patch = contracted.get(&key).expect("output patch");
        let (off, max) = stored_off_and_max(patch, projected, value);
        assert_eq!(
            off, 0.0,
            "contracted patch {value} has out-of-projector mass {off:.3e} relative to its \
             largest entry {max:.3e}"
        );
    }
}
