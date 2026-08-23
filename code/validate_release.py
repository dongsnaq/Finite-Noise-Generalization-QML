#!/usr/bin/env python3
"""Check the released configurations, data files and final checkpoints."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from train_molecular import beta_label, task_table  # noqa: E402
from result_bundle import PLOT_TABLES, load_result_bundle  # noqa: E402


def validate_plot_bundle() -> int:
    path = ROOT / "data" / "plot_data.json"
    frames = load_result_bundle(path)
    if set(frames) != set(PLOT_TABLES):
        raise RuntimeError(
            "plot-data bundle inventory differs from the expected figure tables"
        )
    for relative in PLOT_TABLES:
        reference = pd.read_csv(ROOT / "data" / relative, dtype={"k": str})
        bundled = frames[relative]
        if list(bundled.columns) != list(reference.columns):
            raise RuntimeError(f"{relative}: bundled columns differ from CSV")
        if len(bundled) != len(reference):
            raise RuntimeError(f"{relative}: bundled row count differs from CSV")
        for column in reference.columns:
            if pd.api.types.is_numeric_dtype(reference[column]):
                expected = reference[column].to_numpy(dtype=float)
                observed = bundled[column].to_numpy(dtype=float)
                if not np.allclose(expected, observed, rtol=1e-12, atol=1e-12, equal_nan=True):
                    raise RuntimeError(f"{relative}: bundled values differ in {column}")
            else:
                expected = reference[column].fillna("<NA>").astype(str).tolist()
                observed = bundled[column].fillna("<NA>").astype(str).tolist()
                if expected != observed:
                    raise RuntimeError(f"{relative}: bundled values differ in {column}")
    return len(frames)


def validate_four_qubit() -> int:
    config = json.loads(
        (ROOT / "configs" / "four_qubit" / "paper_experiment.json").read_text()
    )
    checked = 0
    for noise, betas in config["noise_rates"].items():
        expected = {float(beta) for beta in betas}
        folder = ROOT / "checkpoints" / "four_qubit" / noise
        observed = {
            float(path.parent.name.removeprefix("beta_"))
            for path in folder.glob("beta_*/opt_params_10.npy")
        }
        if observed != expected:
            raise RuntimeError(
                f"{noise}: checkpoint grid differs from configuration; "
                f"missing={sorted(expected-observed)}, extra={sorted(observed-expected)}"
            )
        for beta in sorted(expected):
            path = folder / f"beta_{beta:g}" / "opt_params_10.npy"
            parameters = np.load(path, allow_pickle=False)
            expected_shape = (
                int(config["runs"]),
                int(config["trainable_parameters"]),
            )
            if parameters.shape != expected_shape:
                raise RuntimeError(
                    f"{path}: shape {parameters.shape}, expected {expected_shape}"
                )
            if not np.isfinite(parameters).all():
                raise RuntimeError(f"{path}: non-finite parameter value")
            checked += 1
    return checked


def validate_four_qubit_programming() -> int:
    config = json.loads(
        (
            ROOT
            / "configs"
            / "four_qubit"
            / "programming_experiment.json"
        ).read_text()
    )
    checked = 0
    expected_paths = set()
    for noise in config["noise_models"]:
        for beta in config["noise_rates"]:
            for k in config["programming_levels"]:
                k_folder = "k_full" if k == "none" else f"k{k}"
                path = (
                    ROOT
                    / "checkpoints"
                    / "four_qubit_programming"
                    / noise
                    / "9_layers"
                    / k_folder
                    / f"p_{float(beta):g}"
                    / "opt_params_10.npy"
                )
                expected_paths.add(path.resolve())
                if not path.exists():
                    raise FileNotFoundError(path)
                parameters = np.load(path, allow_pickle=False)
                expected_shape = (
                    int(config["runs"]),
                    int(config["trainable_parameters"]),
                )
                if parameters.shape != expected_shape:
                    raise RuntimeError(
                        f"{path}: shape {parameters.shape}, "
                        f"expected {expected_shape}"
                    )
                if not np.isfinite(parameters).all():
                    raise RuntimeError(f"{path}: non-finite parameter value")
                checked += 1
    observed_paths = {
        path.resolve()
        for path in (
            ROOT / "checkpoints" / "four_qubit_programming"
        ).glob("*/9_layers/k*/p_*/opt_params_10.npy")
    }
    if observed_paths != expected_paths:
        raise RuntimeError(
            "programming checkpoint inventory differs from its configuration: "
            f"missing={len(expected_paths-observed_paths)}, "
            f"extra={len(observed_paths-expected_paths)}"
        )
    return checked


def validate_molecular() -> tuple[int, int]:
    checked = 0
    intermediate_checked = 0
    expected_paths = set()
    expected_intermediate_paths = set()
    config_root = ROOT / "configs" / "molecular"
    checkpoint_root = ROOT / "checkpoints" / "molecular"
    for config_path in sorted(config_root.glob("*.json")):
        config = json.loads(config_path.read_text())
        for dataset in config["datasets"].values():
            csv_path = ROOT / dataset["csv"]
            manifest_path = ROOT / dataset["split_manifest"]
            if not csv_path.exists() or not manifest_path.exists():
                raise FileNotFoundError(
                    f"{config_path.name}: missing data or split manifest"
                )
            manifest = pd.read_csv(manifest_path)
            train_ids = set(
                manifest.loc[manifest["split"].eq("train_pool"), "mol_id"].astype(str)
            )
            test_ids = set(
                manifest.loc[manifest["split"].eq("test"), "mol_id"].astype(str)
            )
            if train_ids & test_ids:
                raise RuntimeError(f"{config_path.name}: train/test leakage")

        experiment = str(config["experiment_name"])
        expected_epoch = int(config["training"]["epochs"])
        for task in task_table(config):
            path = (
                checkpoint_root
                / experiment
                / f"seed_{int(task['seed'])}"
                / f"beta_{beta_label(float(task['beta']))}"
                / "model_state.pth"
            )
            expected_paths.add(path.resolve())
            if not path.exists():
                raise FileNotFoundError(path)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            required = {
                "format_version",
                "epoch",
                "model_state_dict",
                "model_initialization_sha256",
            }
            if set(payload) != required:
                raise RuntimeError(f"{path}: unexpected checkpoint fields")
            if int(payload["epoch"]) != expected_epoch:
                raise RuntimeError(
                    f"{path}: epoch {payload['epoch']}, expected {expected_epoch}"
                )
            if not payload["model_state_dict"]:
                raise RuntimeError(f"{path}: empty model state")
            checked += 1
            if experiment in {"qm9_bitflip_n80", "qm9_bitflip_n160"}:
                for epoch in (100, 200):
                    intermediate = path.with_name(f"model_state_epoch_{epoch}.pth")
                    expected_intermediate_paths.add(intermediate.resolve())
                    if not intermediate.exists():
                        raise FileNotFoundError(intermediate)
                    endpoint = torch.load(
                        intermediate, map_location="cpu", weights_only=True
                    )
                    if set(endpoint) != required:
                        raise RuntimeError(
                            f"{intermediate}: unexpected checkpoint fields"
                        )
                    if int(endpoint["epoch"]) != epoch:
                        raise RuntimeError(
                            f"{intermediate}: epoch {endpoint['epoch']}, "
                            f"expected {epoch}"
                        )
                    if set(endpoint["model_state_dict"]) != set(
                        payload["model_state_dict"]
                    ):
                        raise RuntimeError(
                            f"{intermediate}: model state differs from final format"
                        )
                    intermediate_checked += 1
    observed_paths = {
        path.resolve() for path in checkpoint_root.rglob("model_state.pth")
    }
    observed_intermediate_paths = {
        path.resolve() for path in checkpoint_root.rglob("model_state_epoch_*.pth")
    }
    if observed_paths != expected_paths:
        raise RuntimeError(
            "molecular final-checkpoint inventory differs from the configurations: "
            f"missing={len(expected_paths-observed_paths)}, "
            f"extra={len(observed_paths-expected_paths)}"
        )
    if observed_intermediate_paths != expected_intermediate_paths:
        raise RuntimeError(
            "molecular intermediate-checkpoint inventory differs from the "
            f"reported endpoint study: missing="
            f"{len(expected_intermediate_paths-observed_intermediate_paths)}, "
            f"extra={len(observed_intermediate_paths-expected_intermediate_paths)}"
        )
    return checked, intermediate_checked


def main() -> None:
    plot_tables = validate_plot_bundle()
    four_qubit = validate_four_qubit()
    programming = validate_four_qubit_programming()
    molecular, intermediate = validate_molecular()
    print(f"precomputed plotting tables: {plot_tables}")
    print(f"four-qubit checkpoint arrays: {four_qubit}")
    print(f"four-qubit programming checkpoint arrays: {programming}")
    print(f"molecular final checkpoints: {molecular}")
    print(f"molecular intermediate checkpoints: {intermediate}")
    print("release inventory checks passed")


if __name__ == "__main__":
    main()
