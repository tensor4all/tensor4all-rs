#!/usr/bin/env python3
"""Inspect isolated downstream normal/build graphs for the four patch adapters.

The workspace's tutorial/benchmark dependencies may enable unrelated bridges;
use a separate consumer workspace so their features cannot mask this contract.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    (root / "target").mkdir(exist_ok=True)
    for adapter in ["", "parallel", "hataori-mpi", "hataori-mpi-rsmpi-rt"]:
        with tempfile.TemporaryDirectory(prefix="iqtt-features-", dir=root / "target") as directory:
            probe = Path(directory)
            features = [adapter] if adapter else []
            crate = json.dumps(str(root / "crates/tensor4all-interpolativeqtt"))
            (probe / "Cargo.toml").write_text(
                '[workspace]\n[package]\nname="iqtt-feature-probe"\n'
                'version="0.0.0"\nedition="2024"\n[dependencies]\n'
                'tensor4all-interpolativeqtt={path=' + crate
                + ',default-features=false,features=' + json.dumps(features) + '}\n'
            )
            (probe / "src").mkdir()
            (probe / "src/lib.rs").write_text("")
            # Retain the workspace's resolved dependency identities. Cargo only
            # adds this temporary consumer to its private copy of the lock.
            shutil.copy(root / "Cargo.lock", probe / "Cargo.lock")
            command = ["cargo", "tree", "--manifest-path", str(probe / "Cargo.toml"),
                       "-e", "normal,build,features", "--prefix", "none", "--color", "never"]
            if args.offline:
                command.append("--offline")
            result = subprocess.run(command, text=True, capture_output=True, check=True)
            graph = result.stdout
            lowered = graph.lower()
            for forbidden in ["simplett", "tensor4all-partitionedtreetn", "tensor4all-quanticstransform"]:
                if forbidden in lowered:
                    raise RuntimeError(f"{adapter or 'serial'} depends on {forbidden}:\n{graph}")
            mpi_lines = [line for line in graph.splitlines() if line.startswith("mpi v")]
            runtime_mpi = any("rsmpi-rt" in line for line in mpi_lines)
            system_mpi = any("rsmpi-rt" not in line for line in mpi_lines)
            if adapter == "hataori-mpi" and (runtime_mpi or "mpi-rt-sys v" in graph):
                raise RuntimeError(f"hataori-mpi resolves the runtime MPI backend:\n{graph}")
            if adapter == "hataori-mpi-rsmpi-rt" and system_mpi:
                raise RuntimeError(f"hataori-mpi-rsmpi-rt resolves the system MPI crate:\n{graph}")
            identities = sorted({line.removesuffix(" (*)") for line in graph.splitlines()
                                 if line.startswith(("mpi v", "mpi-rt-sys v", "tenferro-cpu v", "hataori v"))})
            if adapter in ("", "parallel") and any(
                    line.startswith(("mpi v", "mpi-rt-sys v")) for line in identities):
                raise RuntimeError(f"{adapter or 'serial'} unexpectedly requires MPI: {identities}")
            for name in ["mpi", "mpi-rt-sys", "tenferro-cpu", "hataori"]:
                if sum(line.startswith(name + " v") for line in identities) > 1:
                    raise RuntimeError(f"{adapter}: duplicate {name} identities: {identities}")
            print(f"{adapter or 'serial'}: no SimpleTT/partitionedtreetn/quanticstransform; "
                  + "; ".join(identities))


if __name__ == "__main__":
    main()
