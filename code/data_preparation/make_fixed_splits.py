#!/usr/bin/env python3
"""Build a fixed legacy-500 train split and disjoint 1,500-point external test."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[2]
SPLIT_SEED = 52
DATASETS = {
    "QM9-HA8": {
        "expanded": "data/molecular/inputs/qm9_ha8_2000_gap.csv",
        "legacy": "data/molecular/inputs/qm9_ha8_500_gap.csv",
        "manifest": "data/molecular/inputs/qm9_ha8_fixed_split.csv",
    },
    "PCQM4Mv2-HA9": {
        "expanded": "data/molecular/inputs/pcqm4mv2_ha9_2000_gap.csv",
        "legacy": "data/molecular/inputs/pcqm4mv2_ha9_500_gap.csv",
        "manifest": "data/molecular/inputs/pcqm4mv2_ha9_fixed_split.csv",
    },
}


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    metadata = {
        "split_seed": SPLIT_SEED,
        "construction": (
            "fixed 320/80/100 split inside the legacy 500 molecules; "
            "all 1500 newly added molecules form the common external test"
        ),
        "datasets": {},
    }
    for dataset_name, paths in DATASETS.items():
        expanded_path = ROOT / paths["expanded"]
        legacy_path = ROOT / paths["legacy"]
        manifest_path = ROOT / paths["manifest"]
        expanded = pd.read_csv(expanded_path)
        legacy = pd.read_csv(legacy_path)
        if len(expanded) != 2000 or len(legacy) != 500:
            raise ValueError(f"{dataset_name}: expected expanded/legacy sizes 2000/500.")
        expanded_ids = expanded["mol_id"].astype(str).tolist()
        legacy_ids = legacy["mol_id"].astype(str).tolist()
        if len(set(expanded_ids)) != 2000 or len(set(legacy_ids)) != 500:
            raise ValueError(f"{dataset_name}: molecule IDs must be unique.")
        if not set(legacy_ids).issubset(set(expanded_ids)):
            raise ValueError(f"{dataset_name}: legacy 500 are not contained in expanded 2000.")

        train_val_ids, internal_holdout_ids = train_test_split(
            legacy_ids,
            test_size=0.2,
            random_state=SPLIT_SEED,
            shuffle=True,
        )
        train_ids, development_ids = train_test_split(
            train_val_ids,
            test_size=0.2,
            random_state=SPLIT_SEED,
            shuffle=True,
        )
        external_test_ids = [
            mol_id for mol_id in expanded_ids if mol_id not in set(legacy_ids)
        ]
        if (
            len(train_ids),
            len(development_ids),
            len(internal_holdout_ids),
            len(external_test_ids),
        ) != (320, 80, 100, 1500):
            raise RuntimeError(f"{dataset_name}: unexpected split sizes.")

        split_by_id = {}
        for mol_id in train_ids:
            split_by_id[mol_id] = "train_pool"
        for mol_id in development_ids:
            split_by_id[mol_id] = "development"
        for mol_id in internal_holdout_ids:
            split_by_id[mol_id] = "internal_holdout"
        for mol_id in external_test_ids:
            split_by_id[mol_id] = "test"
        train_rank_by_id = {
            mol_id: rank for rank, mol_id in enumerate(train_ids, start=1)
        }
        manifest = pd.DataFrame(
            {
                "row_index": np.arange(2000),
                "mol_id": expanded_ids,
                "split": [split_by_id[mol_id] for mol_id in expanded_ids],
                "train_rank": [
                    train_rank_by_id.get(mol_id, -1) for mol_id in expanded_ids
                ],
                "is_legacy_500": [
                    mol_id in set(legacy_ids) for mol_id in expanded_ids
                ],
            }
        )
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(manifest_path, index=False)

        train_set = set(train_ids)
        test_set = set(external_test_ids)
        if train_set & test_set:
            raise RuntimeError(f"{dataset_name}: train/test leakage.")
        metadata["datasets"][dataset_name] = {
            "expanded_csv": paths["expanded"],
            "expanded_sha256": sha256(expanded_path),
            "legacy_csv": paths["legacy"],
            "legacy_sha256": sha256(legacy_path),
            "manifest": paths["manifest"],
            "manifest_sha256": sha256(manifest_path),
            "train": 320,
            "development": 80,
            "internal_holdout": 100,
            "common_external_test": 1500,
            "train_external_test_overlap": 0,
            "legacy_external_test_overlap": 0,
        }
        print(f"{dataset_name}: 320/80/100 legacy split + 1500 external test")

    metadata_path = ROOT / "data" / "molecular" / "inputs" / "fixed_split.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {metadata_path}")


if __name__ == "__main__":
    main()
