"""Generate the fixed 500-molecule PCQM4Mv2-HA9 subset."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd
from rdkit import Chem


SUPPORTED_HEAVY_ATOMS = {"C", "N", "O", "F", "S", "Cl"}


def find_column(columns: pd.Index, candidates: list[str], label: str) -> str:
    for candidate in candidates:
        if candidate in columns:
            return candidate
    raise ValueError(
        f"Could not find the {label} column. Tried {candidates}; "
        f"available columns are {list(columns)}."
    )


def generate_subset(
    input_table: Path,
    output_csv: Path,
    sample_size: int = 500,
    heavy_atoms: int = 9,
) -> None:
    if input_table.suffix == ".parquet":
        df = pd.read_parquet(input_table)
    else:
        df = pd.read_csv(input_table, float_precision="round_trip")

    smiles_col = find_column(
        df.columns,
        ["smiles", "SMILES", "mol", "mol_smiles"],
        "SMILES",
    )
    target_col = find_column(
        df.columns,
        ["homolumogap", "homo_lumo_gap", "gap", "target", "target_value", "y"],
        "target",
    )

    rows: list[dict[str, object]] = []
    seen_canonical: set[str] = set()
    skipped = 0

    for source_index, row in df.iterrows():
        if len(rows) >= sample_size:
            break

        try:
            target_value = float(row[target_col])
        except (TypeError, ValueError):
            skipped += 1
            continue
        if not math.isfinite(target_value):
            skipped += 1
            continue

        smiles = str(row[smiles_col])
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumHeavyAtoms() != heavy_atoms:
            skipped += 1
            continue

        atom_symbols = {
            atom.GetSymbol()
            for atom in mol.GetAtoms()
            if atom.GetAtomicNum() > 1
        }
        if not atom_symbols.issubset(SUPPORTED_HEAVY_ATOMS):
            skipped += 1
            continue

        canonical = Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=False,
        )
        if canonical in seen_canonical:
            skipped += 1
            continue
        seen_canonical.add(canonical)

        if "mol_id" in row.index:
            mol_id = row["mol_id"]
        elif "idx" in row.index:
            mol_id = row["idx"]
        else:
            mol_id = f"pcqm4mv2_{source_index}"

        rows.append(
            {
                "mol_id": mol_id,
                "smiles": smiles,
                "target_value": target_value,
                "target_name": "gap_ev",
                "dataset_name": "pcqm4mv2_ha9",
            }
        )

    if len(rows) < sample_size:
        raise ValueError(
            f"Only {len(rows)} eligible unique molecules were found; "
            f"{sample_size} were requested."
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)
    print(f"Saved {len(rows)} molecules to {output_csv}; skipped {skipped}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="PCQM4Mv2 CSV, CSV.GZ, or Parquet table.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("pcqm4mv2_ha9_gap.csv"),
    )
    parser.add_argument("--sample-size", type=int, default=500)
    parser.add_argument("--heavy-atoms", type=int, default=9)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    generate_subset(
        input_table=args.input,
        output_csv=args.output,
        sample_size=args.sample_size,
        heavy_atoms=args.heavy_atoms,
    )


if __name__ == "__main__":
    main()
