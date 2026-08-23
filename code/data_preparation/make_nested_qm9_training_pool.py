#!/usr/bin/env python3
"""Build a 2,000-point nested QM9-HA8 training pool with the fixed test set."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/molecular/raw/qm9.csv"
CURRENT_DATA = ROOT / "data/molecular/inputs/qm9_ha8_2000_gap.csv"
CURRENT_MANIFEST = (
    ROOT / "data/molecular/inputs/qm9_ha8_fixed_split.csv"
)
OUTPUT_DATA = ROOT / "data/molecular/inputs/qm9_ha8_nested_train2000_fixedtest1500_gap.csv"
OUTPUT_MANIFEST = (
    ROOT / "data/molecular/inputs/qm9_ha8_nested_fixed_split.csv"
)
OUTPUT_METADATA = (
    ROOT / "data/molecular/inputs/qm9_ha8_nested_split.json"
)

HARTREE_TO_EV = 27.2114
APPEND_SEED = 52
TRAIN_POOL_SIZE = 2000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def heavy_atom_count(smiles: object) -> int:
    molecule = Chem.MolFromSmiles(str(smiles))
    return molecule.GetNumHeavyAtoms() if molecule is not None else -1


def normalized_raw_rows(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "mol_id": frame["mol_id"].astype(str),
            "smiles": frame["smiles"].astype(str),
            "target_value": frame["gap"].astype(float) * HARTREE_TO_EV,
            "target_name": "gap_ev",
            "dataset_name": "qm9_ha8",
        }
    )


def main() -> None:
    current_data = pd.read_csv(CURRENT_DATA)
    current_data["mol_id"] = current_data["mol_id"].astype(str)
    current_manifest = pd.read_csv(CURRENT_MANIFEST)
    current_manifest["mol_id"] = current_manifest["mol_id"].astype(str)
    current = current_data.merge(
        current_manifest[
            ["mol_id", "split", "train_rank", "row_index", "is_legacy_500"]
        ],
        on="mol_id",
        validate="one_to_one",
    )

    old_train = current.loc[current["split"] == "train_pool"].sort_values(
        "train_rank"
    )
    if len(old_train) != 320 or old_train["train_rank"].tolist() != list(
        range(1, 321)
    ):
        raise RuntimeError("The current 320-point training pool is malformed.")

    raw = pd.read_csv(RAW)
    raw["mol_id"] = raw["mol_id"].astype(str)
    eligible = raw.loc[raw["smiles"].map(heavy_atom_count).eq(8)].copy()
    previously_used = set(current_data["mol_id"])
    eligible = eligible.loc[~eligible["mol_id"].isin(previously_used)]
    append_count = TRAIN_POOL_SIZE - len(old_train)
    if len(eligible) < append_count:
        raise RuntimeError("Insufficient unused QM9-HA8 molecules.")
    appended_raw = (
        eligible.sample(
            n=append_count,
            replace=False,
            random_state=APPEND_SEED,
        )
        .sort_index()
        .reset_index(drop=True)
    )
    appended = normalized_raw_rows(appended_raw)

    train = pd.concat(
        [
            old_train[current_data.columns],
            appended[current_data.columns],
        ],
        ignore_index=True,
    )
    train["split"] = "train_pool"
    train["train_rank"] = np.arange(1, TRAIN_POOL_SIZE + 1)

    retained_parts = []
    for split in ("development", "internal_holdout", "test"):
        part = current.loc[current["split"] == split].sort_values("row_index")
        part = part[current_data.columns].copy()
        part["split"] = split
        part["train_rank"] = -1
        retained_parts.append(part)

    combined = pd.concat([train, *retained_parts], ignore_index=True)
    manifest = pd.DataFrame(
        {
            "row_index": np.arange(len(combined)),
            "mol_id": combined["mol_id"].astype(str),
            "split": combined["split"],
            "train_rank": combined["train_rank"].astype(int),
            "is_legacy_500": combined["mol_id"].isin(
                set(
                    current.loc[current["is_legacy_500"].eq(True), "mol_id"]
                    if "is_legacy_500" in current
                    else []
                )
            ),
            "is_new_nested_train": combined["mol_id"].isin(
                set(appended["mol_id"].astype(str))
            ),
        }
    )
    output_data = combined[current_data.columns].copy()

    split_counts = manifest["split"].value_counts().to_dict()
    expected_counts = {
        "train_pool": 2000,
        "development": 80,
        "internal_holdout": 100,
        "test": 1500,
    }
    if split_counts != expected_counts:
        raise RuntimeError(f"Unexpected split counts: {split_counts}")
    if output_data["mol_id"].duplicated().any():
        raise RuntimeError("Duplicate molecule IDs in nested dataset.")
    train_ids = set(manifest.loc[manifest["split"].eq("train_pool"), "mol_id"])
    test_ids = set(manifest.loc[manifest["split"].eq("test"), "mol_id"])
    if train_ids & test_ids:
        raise RuntimeError("Training/test leakage in nested dataset.")
    current_160 = old_train.iloc[:160]["mol_id"].astype(str).tolist()
    nested_160 = output_data.iloc[:160]["mol_id"].astype(str).tolist()
    if current_160 != nested_160:
        raise RuntimeError("The nested pool does not preserve the current n=160 set.")
    if old_train["mol_id"].astype(str).tolist() != output_data.iloc[:320][
        "mol_id"
    ].astype(str).tolist():
        raise RuntimeError("The nested pool does not preserve the current n=320 order.")

    OUTPUT_DATA.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    output_data.to_csv(OUTPUT_DATA, index=False)
    manifest.to_csv(OUTPUT_MANIFEST, index=False)
    metadata = {
        "construction": (
            "The first 320 training molecules preserve the current fixed train "
            "pool and order. A further 1680 previously unused QM9-HA8 molecules "
            "are sampled without replacement. The existing development, internal "
            "holdout, and 1500-point test sets are retained unchanged."
        ),
        "append_seed": APPEND_SEED,
        "heavy_atom_count": 8,
        "train_pool_size": 2000,
        "preserved_current_train_prefix": 320,
        "new_training_molecules": append_count,
        "development_size": 80,
        "internal_holdout_size": 100,
        "fixed_test_size": 1500,
        "total_rows": len(output_data),
        "train_test_overlap": 0,
        "data_csv": str(OUTPUT_DATA.relative_to(ROOT)),
        "manifest_csv": str(OUTPUT_MANIFEST.relative_to(ROOT)),
        "source_raw_csv": str(RAW),
    }
    OUTPUT_METADATA.write_text(json.dumps(metadata, indent=2) + "\n")
    metadata["data_sha256"] = sha256(OUTPUT_DATA)
    metadata["manifest_sha256"] = sha256(OUTPUT_MANIFEST)
    OUTPUT_METADATA.write_text(json.dumps(metadata, indent=2) + "\n")

    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
