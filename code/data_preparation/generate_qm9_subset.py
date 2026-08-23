"""Generate the fixed 500-molecule QM9-HA8 subset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from rdkit import Chem


HARTREE_TO_EV = 27.2114


def heavy_atom_count(smiles: object) -> int:
    mol = Chem.MolFromSmiles(str(smiles))
    return mol.GetNumHeavyAtoms() if mol is not None else -1


def generate_subset(
    input_csv: Path,
    subset_output: Path,
    normalized_output: Path,
    metadata_output: Path,
    sample_size: int = 500,
    dataset_seed: int = 42,
    heavy_atoms: int = 8,
) -> None:
    df = pd.read_csv(input_csv)
    required = {"smiles", "gap"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if "mol_id" not in df.columns:
        df = df.copy()
        df["mol_id"] = [f"mol_{idx}" for idx in range(len(df))]

    counts = df["smiles"].map(heavy_atom_count)
    eligible = df.loc[counts == heavy_atoms]
    if len(eligible) < sample_size:
        raise ValueError(
            f"Requested {sample_size} molecules, but only {len(eligible)} "
            f"have exactly {heavy_atoms} heavy atoms."
        )

    sampled_indices = eligible.sample(
        n=sample_size,
        replace=False,
        random_state=dataset_seed,
    ).index.sort_values()
    subset = df.loc[sampled_indices].copy().reset_index(drop=True)

    subset_output.parent.mkdir(parents=True, exist_ok=True)
    subset.to_csv(subset_output, index=False)

    target_ev = subset["gap"].astype(float) * HARTREE_TO_EV
    normalized = pd.DataFrame(
        {
            "mol_id": subset["mol_id"],
            "smiles": subset["smiles"],
            "target_value": target_ev,
            "target_name": "gap_ev",
            "dataset_name": "qm9_ha8",
        }
    )
    normalized_output.parent.mkdir(parents=True, exist_ok=True)
    normalized.to_csv(normalized_output, index=False)

    metadata = {
        "source_csv": str(input_csv),
        "subset_output": str(subset_output),
        "normalized_output": str(normalized_output),
        "dataset_seed": dataset_seed,
        "sample_size": sample_size,
        "heavy_atom_count": heavy_atoms,
        "eligible_source_molecules": int(len(eligible)),
        "sampling": "without_replacement",
        "row_order": "sorted sampled source indices",
        "target_conversion": f"gap_hartree * {HARTREE_TO_EV} = gap_ev",
    }
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    metadata_output.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"Eligible molecules: {len(eligible)}")
    print(f"Saved full subset: {subset_output}")
    print(f"Saved training CSV: {normalized_output}")
    print(f"Saved metadata: {metadata_output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Full QM9 CSV.")
    parser.add_argument(
        "--subset-output",
        type=Path,
        default=Path("QM9_500_seed42_HA8.csv"),
    )
    parser.add_argument(
        "--normalized-output",
        type=Path,
        default=Path("qm9_ha8_gap.csv"),
    )
    parser.add_argument(
        "--metadata-output",
        type=Path,
        default=Path("QM9_500_seed42_HA8.metadata.json"),
    )
    parser.add_argument("--sample-size", type=int, default=500)
    parser.add_argument("--dataset-seed", type=int, default=42)
    parser.add_argument("--heavy-atoms", type=int, default=8)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    generate_subset(
        input_csv=args.input,
        subset_output=args.subset_output,
        normalized_output=args.normalized_output,
        metadata_output=args.metadata_output,
        sample_size=args.sample_size,
        dataset_seed=args.dataset_seed,
        heavy_atoms=args.heavy_atoms,
    )


if __name__ == "__main__":
    main()
