#!/usr/bin/env python3
"""Read and write the compact numerical-results bundle used for plotting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

# These are the derived numerical quantities used by the plotting script.  Raw
# molecular inputs are deliberately excluded from this bundle.
PLOT_TABLES = (
    "four_qubit/fig01/per_run.csv",
    "four_qubit/fig01/summary.csv",
    "four_qubit/fig02/actual_per_run.csv",
    "four_qubit/fig02/actual_summary.csv",
    "four_qubit/fig02/surrogate_per_run.csv",
    "four_qubit/fig02/surrogate_summary.csv",
    "four_qubit/fig03/normalized_gradient_norm.csv",
    "four_qubit/fig03/parameter_gradient_profiles.csv",
    "four_qubit/fig04/programming_landscape.csv",
    "molecular/processed/classical_readout_per_run.csv",
    "molecular/processed/main_per_run.csv",
    "molecular/processed/noise_models_per_run.csv",
    "molecular/processed/phase_damping_measurement_basis_per_run.csv",
    "molecular/processed/qm9_n1000_per_run.csv",
    "molecular/processed/qm9_n160_variable_epoch_per_run.csv",
    "molecular/processed/qm9_n80_variable_epoch_per_run.csv",
)


def write_result_bundle(table_root: Path, output: Path) -> None:
    """Collect the plotting tables below ``table_root`` into one JSON file."""
    tables = {}
    for relative in PLOT_TABLES:
        path = table_root / relative
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path, dtype={"k": str})
        # pandas converts missing values to JSON null; loading the resulting
        # object before the final dump also guarantees strict, portable JSON.
        tables[relative] = json.loads(
            frame.to_json(orient="split", index=False, double_precision=15)
        )
    payload = {
        "schema_version": 1,
        "description": (
            "Derived numerical quantities used to draw the paper figures. "
            "They can be regenerated from the released checkpoints."
        ),
        "tables": tables,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(f"wrote {output} ({len(tables)} tables)")


def load_result_bundle(path: Path) -> dict[str, pd.DataFrame]:
    """Load a results bundle as data frames indexed by logical table path."""
    payload = json.loads(path.read_text())
    if payload.get("schema_version") != 1:
        raise ValueError(f"Unsupported result-bundle schema in {path}")
    frames = {}
    for relative, table in payload["tables"].items():
        frames[relative] = pd.DataFrame(table["data"], columns=table["columns"])
    return frames


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--table-root", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data" / "plot_data.json"
    )
    args = parser.parse_args()
    write_result_bundle(args.table_root.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
