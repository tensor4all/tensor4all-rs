//! `PatchLocator::owner` against a brute-force projector match and against
//! the earlier `HashMap<Vec<usize>, usize>` lookup (#1597).

use super::*;
use std::collections::HashMap;

/// Dimension of every site index of the fixture.
const DIM: usize = 3;

type LegacyGroups = Vec<(Vec<usize>, HashMap<Vec<usize>, usize>)>;

/// The lookup `PatchLocator` used before #1597: one owned `Vec` key per
/// group and point.
fn legacy_groups(
    patches: &[&SubDomainTreeTN],
    positions: &HashMap<&DynIndex, usize>,
) -> LegacyGroups {
    let mut groups: HashMap<Vec<usize>, HashMap<Vec<usize>, usize>> = HashMap::new();
    for (patch_id, patch) in patches.iter().enumerate() {
        let mut entries: Vec<(usize, usize)> = patch
            .projector()
            .iter()
            .map(|(index, &value)| (positions[index], value))
            .collect();
        entries.sort_unstable();
        let (rows, values): (Vec<usize>, Vec<usize>) = entries.into_iter().unzip();
        groups.entry(rows).or_default().insert(values, patch_id);
    }
    let mut groups: LegacyGroups = groups.into_iter().collect();
    groups.sort_by(|left, right| left.0.cmp(&right.0));
    groups
}

fn legacy_owner(groups: &LegacyGroups, column: &[usize]) -> Option<usize> {
    groups.iter().find_map(|(rows, lookup)| {
        let key: Vec<usize> = rows.iter().map(|&row| column[row]).collect();
        lookup.get(&key).copied()
    })
}

#[test]
fn owner_matches_brute_force_and_legacy_lookup() {
    let (x, y, z) = (
        DynIndex::new_dyn(DIM),
        DynIndex::new_dyn(DIM),
        DynIndex::new_dyn(DIM),
    );
    let tensor = || {
        IdxTensor::from_dense(
            vec![x.clone(), y.clone(), z.clone()],
            vec![1.0_f64; DIM * DIM * DIM],
        )
        .unwrap()
    };
    // Mixed fixed-row sets ({x}, {x, y}, {x, y, z}); the patches are disjoint
    // and leave some points uncovered.
    let fixes: Vec<Vec<(&DynIndex, usize)>> = vec![
        vec![(&x, 0)],
        vec![(&x, 1), (&y, 0)],
        vec![(&x, 1), (&y, 1), (&z, 0)],
        vec![(&x, 2), (&y, 2), (&z, 2)],
        vec![(&x, 2), (&y, 0)],
    ];
    let patches: Vec<SubDomainTreeTN> = fixes
        .iter()
        .map(|fix| {
            let projector =
                Projector::from_pairs(fix.iter().map(|&(index, value)| (index.clone(), value)))
                    .unwrap();
            let tree = TreeTN::from_tensors(vec![tensor()], vec![0usize]).unwrap();
            SubDomainTreeTN::new(tree, projector).unwrap()
        })
        .collect();
    let partition = PartitionedTreeTN::from_subdomains(patches).unwrap();

    // Rows follow (z, x, y), so row order differs from the index order.
    let positions: HashMap<&DynIndex, usize> = [(&z, 0), (&x, 1), (&y, 2)].into_iter().collect();
    let locator = PatchLocator::new(&partition, &positions).unwrap();
    let ordered = partition.ordered_patches();
    let legacy = legacy_groups(&ordered, &positions);

    let (mut covered, mut uncovered) = (0, 0);
    for point in 0..DIM * DIM * DIM {
        let column = [point % DIM, (point / DIM) % DIM, point / (DIM * DIM)]; // (z, x, y)
        let brute = ordered.iter().position(|patch| {
            patch
                .projector()
                .iter()
                .all(|(index, &value)| column[positions[index]] == value)
        });
        let owner = locator.owner(&column);
        assert_eq!(owner, brute, "point {column:?}");
        assert_eq!(owner, legacy_owner(&legacy, &column), "point {column:?}");
        if owner.is_some() {
            covered += 1;
        } else {
            uncovered += 1;
        }
    }
    assert!(covered > 0 && uncovered > 0);
}
