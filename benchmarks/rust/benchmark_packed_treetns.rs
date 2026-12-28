//! Time saving and loading many chain-shaped `TreeTN`s in both HDF5 layouts:
//! one `TreeTN` v1 group per tree, and one packed group for all trees.
//!
//! ```text
//! cargo run --release -p tensor4all-benchmarks --features hdf5 \
//!     --example benchmark_packed_treetns -- \
//!     [trees] [nodes] [bond_dim] [runs] [directory]
//! ```
//!
//! Defaults: 600 trees, 60 nodes, bond dimension 2, 3 runs, the system's
//! temporary directory. The layouts alternate within each run, every save
//! writes a new file, and every loaded value is compared with the original
//! outside the timed sections. Times include closing the file but no `fsync`.

use anyhow::{ensure, Context, Result};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_hdf5::{append_packed_treetns, append_treetns, load_packed_treetns, load_treetns};
use tensor4all_treetn::TreeTN;

type Tree = TreeTN<IdxTensor, usize>;

const SITE_DIM: usize = 2;

/// Chains over common site indices, each with its own bond indices.
fn chains(trees: usize, nodes: usize, bond_dim: usize) -> Result<Vec<Tree>> {
    let sites: Vec<DynIndex> = (0..nodes).map(|_| DynIndex::new_dyn(SITE_DIM)).collect();
    (0..trees)
        .map(|tree| {
            let bonds: Vec<DynIndex> = (1..nodes).map(|_| DynIndex::new_dyn(bond_dim)).collect();
            let tensors = sites
                .iter()
                .enumerate()
                .map(|(node, site)| {
                    let left = node.checked_sub(1).and_then(|bond| bonds.get(bond));
                    let right = bonds.get(node);
                    let indices: Vec<DynIndex> = left
                        .into_iter()
                        .chain([site])
                        .chain(right)
                        .cloned()
                        .collect();
                    let len: usize = indices.iter().map(|index| index.dim).product();
                    let values: Vec<f64> = (0..len)
                        .map(|k| ((tree + 1) * (node + 1)) as f64 / (k + 1) as f64)
                        .collect();
                    Ok(IdxTensor::from_dense(indices, values)?)
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(TreeTN::from_tensors(tensors, (0..nodes).collect())?)
        })
        .collect()
}

fn ensure_equal(loaded: &Tree, expected: &Tree) -> Result<()> {
    ensure!(loaded.node_names() == expected.node_names(), "node names");
    ensure!(loaded.edge_count() == expected.edge_count(), "edges");
    for (a, b) in loaded.node_indices().iter().zip(expected.node_indices()) {
        let a = loaded.tensor(*a).context("loaded tensor")?;
        let b = expected.tensor(b).context("expected tensor")?;
        ensure!(a.indices() == b.indices(), "indices");
        ensure!(a.to_vec::<f64>()? == b.to_vec::<f64>()?, "values");
    }
    Ok(())
}

fn seconds<T>(operation: impl FnOnce() -> Result<T>) -> Result<(f64, T)> {
    let start = Instant::now();
    let result = operation()?;
    Ok((start.elapsed().as_secs_f64(), result))
}

/// Print one table row, then delete the file it describes.
fn report(run: usize, layout: &str, times: [f64; 3], path: &Path) -> Result<()> {
    let [save, load, load_one] = times;
    let megabytes = std::fs::metadata(path)?.len() as f64 / 1e6;
    println!("{run:3}  {layout:6} {save:10.4} {load:14.4} {load_one:12.4} {megabytes:11.2}");
    std::fs::remove_file(path)?;
    Ok(())
}

fn main() -> Result<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let number = |position: usize, default: usize| -> Result<usize> {
        match arguments.get(position) {
            Some(text) => Ok(text.parse()?),
            None => Ok(default),
        }
    };
    let (tree_count, nodes) = (number(0, 600)?, number(1, 60)?);
    let (bond_dim, runs) = (number(2, 2)?, number(3, 3)?);
    ensure!(tree_count > 0 && nodes > 0, "need a tree and a node");
    let directory = arguments
        .get(4)
        .map_or_else(std::env::temp_dir, PathBuf::from);
    let new_path = |layout: &str, run: usize| {
        let process = std::process::id();
        directory.join(format!("benchmark_{layout}_treetns_{process}_{run}.h5"))
    };

    let trees = chains(tree_count, nodes, bond_dim)?;
    let names: Vec<String> = (0..tree_count).map(|k| format!("tree_{k}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let entries: Vec<(&str, &Tree)> = names.iter().copied().zip(&trees).collect();
    let chosen = [names[tree_count / 2]];

    println!("{tree_count} trees, {nodes} nodes, site dimension {SITE_DIM}, bond dimension {bond_dim}, f64");
    println!("run  layout   save [s]   load all [s]   load 1 [s]   file [MB]");
    for run in 1..=runs {
        let path = new_path("v1", run);
        let file = path.to_str().context("non-UTF-8 path")?;
        let (save, ()) = seconds(|| Ok(append_treetns(file, &entries)?))?;
        let (load, loaded) = seconds(|| Ok(load_treetns::<usize>(file, &names)?))?;
        ensure!(loaded.len() == trees.len(), "number of loaded trees");
        for (loaded, expected) in loaded.iter().zip(&trees) {
            ensure_equal(loaded, expected)?;
        }
        drop(loaded);
        let (load_one, _) = seconds(|| Ok(load_treetns::<usize>(file, &chosen)?))?;
        report(run, "v1", [save, load, load_one], &path)?;

        let path = new_path("packed", run);
        let file = path.to_str().context("non-UTF-8 path")?;
        let (save, ()) = seconds(|| Ok(append_packed_treetns(file, "trees", &entries)?))?;
        let (load, loaded) = seconds(|| Ok(load_packed_treetns::<usize>(file, "trees", None)?))?;
        ensure!(loaded.len() == trees.len(), "number of loaded trees");
        for ((_, loaded), expected) in loaded.iter().zip(&trees) {
            ensure_equal(loaded, expected)?;
        }
        drop(loaded);
        let (load_one, _) =
            seconds(|| Ok(load_packed_treetns::<usize>(file, "trees", Some(&chosen))?))?;
        report(run, "packed", [save, load, load_one], &path)?;
    }
    Ok(())
}
