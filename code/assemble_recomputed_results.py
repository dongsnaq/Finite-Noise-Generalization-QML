#!/usr/bin/env python3
"""Assemble plotting data from checkpoint-derived outputs.

The script never reads the reference tables shipped under ``data/*/processed``.
Its only numerical inputs are JSON/NPZ/CSV files produced by the checkpoint
evaluation and Jacobian programs in this repository.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

from result_bundle import write_result_bundle


ROOT = Path(__file__).resolve().parents[1]
SETTING = {
    "qm9_bitflip_n80": ("qm9_bf_n80", "bit_flip"),
    "qm9_bitflip_n160": ("qm9_bf_n160", "bit_flip"),
    "qm9_bitflip_n320": ("qm9_bf_n320", "bit_flip"),
    "qm9_bitflip_n1000": ("qm9_bf_n1000", "bit_flip"),
    "pcqm_bitflip_n80": ("pcqm_bf_n80", "bit_flip"),
    "qm9_depolarizing_n160": ("qm9_dp_n160", "depolarizing"),
    "qm9_amplitude_damping_n160": ("qm9_ad_n160", "amplitude_damping"),
    "qm9_phase_damping_n160": ("qm9_pd_n160", "phase_damping"),
    "qm9_phase_damping_x_basis_n160": ("qm9_pd_x_n160", "phase_damping"),
    "qm9_bitflip_n80_mlp128": ("qm9_bf_n80_mlp128", "bit_flip"),
}


def write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    print(f"wrote {path} ({len(frame)} rows)")


def sector_purity(beta: np.ndarray, g: int) -> np.ndarray:
    order = np.arange(g + 1)
    return np.asarray(
        [
            1.0
            if value <= 0.0 or value >= 1.0
            else np.square(binom.pmf(order, g, value)).sum()
            for value in np.asarray(beta, dtype=float)
        ]
    )


def fit_geff(frame: pd.DataFrame, value: str) -> int:
    target = (
        frame.groupby("beta")[value]
        .mean()
        .reset_index()
        .sort_values("beta")
    )
    beta = target.beta.to_numpy()
    observed = target[value].to_numpy()
    losses = [
        np.mean((sector_purity(beta, g) - observed) ** 2)
        for g in range(1, 1001)
    ]
    return int(np.argmin(losses) + 1)


def assemble_four_qubit(results: Path, output: Path) -> None:
    raw = results / "checkpoint_evaluation" / "four_qubit"
    records = []
    jacobians: dict[tuple[str, float, int], np.ndarray] = {}
    for path in sorted(raw.glob("*/beta_*/run_*/metrics.json")):
        row = json.loads(path.read_text())
        records.append(row)
        cache = path.with_name("jacobian_train.npz")
        if not cache.exists():
            raise FileNotFoundError(cache)
        jacobians[(row["noise_model"], float(row["beta"]), int(row["run_index"]))] = np.load(cache)["J"]
    if not records:
        raise RuntimeError(f"No four-qubit checkpoint results under {raw}")
    frame = pd.DataFrame(records).rename(
        columns={"noise_model": "noise_type", "run_index": "run"}
    )
    expected = 128 * 10
    if len(frame) != expected:
        raise RuntimeError(f"Four-qubit endpoint results: found {len(frame)}, expected {expected}")
    frame["generalization_gap_abs"] = frame.test_mse - frame.train_mse
    baseline = (
        frame.loc[np.isclose(frame.beta, 0)]
        .groupby("noise_type")["generalization_gap_abs"]
        .mean()
    )
    frame["normalized_gap"] = [
        row.generalization_gap_abs / baseline[row.noise_type]
        for row in frame.itertuples()
    ]
    fig01 = frame[
        ["noise_type", "beta", "run", "train_mse", "test_mse", "generalization_gap_abs", "normalized_gap"]
    ].sort_values(["noise_type", "beta", "run"])
    summary01 = (
        fig01.groupby(["noise_type", "beta"])
        .agg(
            train_mean=("train_mse", "mean"),
            train_std=("train_mse", "std"),
            test_mean=("test_mse", "mean"),
            test_std=("test_mse", "std"),
            gap_mean_norm=("normalized_gap", "mean"),
            gap_std_norm=("normalized_gap", "std"),
        )
        .reset_index()
    )
    write(fig01, output / "four_qubit/fig01/per_run.csv")
    write(summary01, output / "four_qubit/fig01/summary.csv")

    surrogate_config = json.loads(
        (ROOT / "configs" / "four_qubit" / "surrogate_experiment.json").read_text()
    )
    complexity_betas = np.asarray(surrogate_config["noise_rates"], dtype=float)
    complexity_mask = frame.beta.map(
        lambda beta: np.isclose(beta, complexity_betas, rtol=0.0, atol=1e-12).any()
    )
    complexity_frame = frame.loc[complexity_mask].copy()

    actual = complexity_frame[
        ["noise_type", "beta", "run", "train_size", "trainable_parameters", "noisy_locations", "epsilon", "d_eff"]
    ].rename(columns={"trainable_parameters": "q", "noisy_locations": "g"})
    actual.insert(0, "kind", "actual")
    zero = actual.loc[np.isclose(actual.beta, 0)].set_index(["noise_type", "run"])["d_eff"]
    actual["d_eff_normalized"] = [
        row.d_eff / zero.loc[(row.noise_type, row.run)]
        for row in actual.itertuples()
    ]
    actual_summaries = []
    for noise, group in actual.groupby("noise_type"):
        geff = fit_geff(group, "d_eff_normalized")
        summary = (
            group.groupby("beta")
            .agg(
                d_eff_mean=("d_eff", "mean"),
                d_eff_std=("d_eff", "std"),
                normalized_mean=("d_eff_normalized", "mean"),
                normalized_std=("d_eff_normalized", "std"),
                epsilon=("epsilon", "first"),
                n_train=("train_size", "first"),
                q=("q", "first"),
                g=("g", "first"),
            )
            .reset_index()
        )
        summary["noise_type"] = noise
        summary["g_eff"] = geff
        summary["s2_g_eff"] = sector_purity(summary.beta.to_numpy(), geff)
        actual_summaries.append(summary)
    write(actual.sort_values(["noise_type", "run", "beta"]), output / "four_qubit/fig02/actual_per_run.csv")
    write(pd.concat(actual_summaries, ignore_index=True), output / "four_qubit/fig02/actual_summary.csv")

    profile_betas = {0.0, 0.01, 0.03, 0.1, 0.3, 0.5}
    profile_rows = []
    norm_rows = []
    for noise, noise_frame in complexity_frame.groupby("noise_type"):
        sensitivities: dict[float, list[np.ndarray]] = {}
        for row in noise_frame.itertuples():
            jacobian = jacobians[(noise, float(row.beta), int(row.run))]
            sensitivities.setdefault(float(row.beta), []).append(
                np.sqrt(np.mean(jacobian * jacobian, axis=0))
            )
        reference = np.stack(sensitivities[0.0]).mean()
        for beta, values in sorted(sensitivities.items()):
            array = np.stack(values)
            if beta in profile_betas:
                for parameter_i in range(array.shape[1]):
                    profile_rows.append(
                        {
                            "noise_type": noise,
                            "beta": beta,
                            "parameter_i": parameter_i,
                            "gamma_mean": array[:, parameter_i].mean(),
                            "gamma_std": array[:, parameter_i].std(ddof=1),
                            "n_run": len(array),
                        }
                    )
            if beta > 0:
                norm_rows.append(
                    {
                        "kind": "jacobian",
                        "noise_type": noise,
                        "beta": beta,
                        "normalized_G": array.mean() / reference,
                    }
                )
    write(pd.DataFrame(profile_rows), output / "four_qubit/fig03/parameter_gradient_profiles.csv")
    write(pd.DataFrame(norm_rows), output / "four_qubit/fig03/normalized_gradient_norm.csv")

    programming = []
    program_root = results / "checkpoint_evaluation" / "four_qubit_programming"
    for path in sorted(program_root.glob("*/beta_*/k*/metrics.json")):
        programming.append(json.loads(path.read_text()))
    if len(programming) != 1100:
        raise RuntimeError(f"Programming results: found {len(programming)}, expected 1100")
    write(pd.DataFrame(programming), output / "four_qubit/fig04/programming_landscape.csv")

    surrogate_paths = sorted(
        (results / "four_qubit_surrogate" / "tables").glob(
            "figure4_surrogate_deff_*_run*.csv"
        )
    )
    expected_surrogate = (
        len(surrogate_config["noise_models"])
        * len(surrogate_config["noise_rates"])
        * int(surrogate_config["runs"])
    )
    if len(surrogate_paths) != expected_surrogate:
        raise RuntimeError(
            f"Surrogate tasks: found {len(surrogate_paths)}, "
            f"expected {expected_surrogate}"
        )
    surrogate = pd.concat([pd.read_csv(path) for path in surrogate_paths], ignore_index=True)
    surrogate = surrogate.rename(
        columns={"run_idx": "run", "d_eff_surrogate": "d_eff", "d_eff_normalized": "d_eff_normalized"}
    )
    if surrogate.duplicated(["noise_type", "beta", "run"]).any():
        raise RuntimeError("Duplicate four-qubit surrogate tasks")
    surrogate_zero = surrogate.loc[np.isclose(surrogate.beta, 0)].set_index(
        ["noise_type", "run"]
    )["d_eff"]
    surrogate["d_eff_normalized"] = [
        row.d_eff / surrogate_zero.loc[(row.noise_type, row.run)]
        for row in surrogate.itertuples()
    ]
    surrogate.insert(0, "kind", "surrogate")
    surrogate_summaries = []
    for noise, group in surrogate.groupby("noise_type"):
        geff = fit_geff(group, "d_eff_normalized")
        summary = (
            group.groupby("beta")
            .agg(
                d_eff_mean=("d_eff", "mean"),
                d_eff_std=("d_eff", "std"),
                normalized_mean=("d_eff_normalized", "mean"),
                normalized_std=("d_eff_normalized", "std"),
                epsilon=("ridge", "first"),
                n_train=("n_train", "first"),
                q=("q", "first"),
                g=("g", "first"),
            )
            .reset_index()
        )
        summary["noise_type"] = noise
        summary["g_eff"] = geff
        summary["s2_g_eff"] = sector_purity(summary.beta.to_numpy(), geff)
        surrogate_summaries.append(summary)
    columns = ["kind", "noise_type", "run", "beta", "n_train", "q", "g", "ridge", "d_eff", "d_eff_normalized"]
    write(surrogate[columns].rename(columns={"ridge": "epsilon"}), output / "four_qubit/fig02/surrogate_per_run.csv")
    write(pd.concat(surrogate_summaries, ignore_index=True), output / "four_qubit/fig02/surrogate_summary.csv")


def load_molecular_metrics(results: Path) -> pd.DataFrame:
    rows = []
    root = results / "checkpoint_evaluation"
    for experiment in SETTING:
        experiment_root = root / experiment
        for path in sorted(experiment_root.glob("seed_*/beta_*/metrics.json")):
            row = json.loads(path.read_text())
            row["experiment"] = experiment
            row["setting"], row["noise_model"] = SETTING[experiment]
            row["epochs_trained"] = row["checkpoint_epoch"]
            rows.append(row)
    if not rows:
        raise RuntimeError(f"No molecular checkpoint results under {root}")
    return pd.DataFrame(rows)


def load_molecular_deff(results: Path) -> pd.DataFrame:
    rows = []
    root = results / "checkpoint_deff"
    for experiment in SETTING:
        experiment_root = root / experiment
        for path in sorted(experiment_root.glob("*/train_n*/seed_*/beta_*/deff.json")):
            row = json.loads(path.read_text())
            row["experiment"] = experiment
            rows.append(row)
    return pd.DataFrame(rows)


def normalize_molecular(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["generalization_gap"] = frame.test_mse - frame.train_mse
    for value, output_name in (
        ("generalization_gap", "gap_zero"),
        ("deff_full_predictor", "deff_zero"),
    ):
        if value not in frame:
            continue
        baseline = (
            frame.loc[np.isclose(frame.beta, 0), ["experiment", "seed", value]]
            .set_index(["experiment", "seed"])[value]
        )
        frame[output_name] = [
            baseline.get((row.experiment, row.seed), np.nan)
            for row in frame.itertuples()
        ]
    frame["normalized_gap"] = frame.generalization_gap / frame.gap_zero
    if "deff_full_predictor" in frame:
        frame["normalized_deff"] = frame.deff_full_predictor / frame.deff_zero
    return frame


def assemble_molecular(results: Path, output: Path) -> None:
    metrics = load_molecular_metrics(results)
    deff = load_molecular_deff(results)
    keys = ["experiment", "dataset", "seed", "beta", "train_size"]
    if len(deff):
        keep = keys + [
            "model_epochs_trained",
            "full_parameter_count",
            "quantum_parameter_count",
            "deff_full_predictor",
            "deff_quantum_only",
        ]
        metrics = metrics.merge(deff[keep], on=keys, how="left")
        metrics = metrics.rename(
            columns={
                "full_parameter_count": "total_parameters",
                "quantum_parameter_count": "quantum_parameters",
            }
        )
    metrics = normalize_molecular(metrics)
    main_experiments = {
        "qm9_bitflip_n80",
        "qm9_bitflip_n160",
        "qm9_bitflip_n320",
        "qm9_depolarizing_n160",
        "pcqm_bitflip_n80",
    }
    write(metrics.loc[metrics.experiment.isin(main_experiments)], output / "molecular/processed/main_per_run.csv")
    write(metrics.loc[metrics.experiment.eq("qm9_bitflip_n1000")], output / "molecular/processed/qm9_n1000_per_run.csv")

    classical = metrics.loc[
        metrics.experiment.isin({"qm9_bitflip_n80", "qm9_bitflip_n80_mlp128"})
    ].copy()
    classical["readout"] = np.where(
        classical.experiment.eq("qm9_bitflip_n80"), "Linear", "MLP-128"
    )
    write(classical, output / "molecular/processed/classical_readout_per_run.csv")

    noise = metrics.loc[
        metrics.experiment.isin(
            {
                "qm9_bitflip_n160",
                "qm9_depolarizing_n160",
                "qm9_amplitude_damping_n160",
                "qm9_phase_damping_n160",
            }
        )
    ]
    write(noise, output / "molecular/processed/noise_models_per_run.csv")

    basis = metrics.loc[
        metrics.experiment.isin(
            {"qm9_phase_damping_n160", "qm9_phase_damping_x_basis_n160"}
        )
    ].copy()
    basis["basis"] = np.where(
        basis.experiment.eq("qm9_phase_damping_n160"), "z_basis", "x_basis"
    )
    write(basis, output / "molecular/processed/phase_damping_measurement_basis_per_run.csv")

    endpoint_rows = []
    root = results / "checkpoint_evaluation"
    for experiment in ("qm9_bitflip_n80", "qm9_bitflip_n160"):
        for epoch in (100, 200):
            for path in sorted((root / experiment).glob(f"seed_*/beta_*/epoch_{epoch}/metrics.json")):
                row = json.loads(path.read_text())
                row["epoch"] = epoch
                endpoint_rows.append(row)
        final = metrics.loc[metrics.experiment.eq(experiment)].copy()
        final["epoch"] = 300
        endpoint_rows.extend(final.to_dict("records"))
    endpoint = pd.DataFrame(endpoint_rows)
    for size in (80, 160):
        subset = endpoint.loc[endpoint.train_size.eq(size)].copy()
        expected = 15 * 5 * 3
        if len(subset) != expected:
            raise RuntimeError(f"n={size} endpoint results: found {len(subset)}, expected {expected}")
        write(subset, output / f"molecular/processed/qm9_n{size}_variable_epoch_per_run.csv")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "results" / "recomputed" / "plot_data",
    )
    parser.add_argument(
        "--only", choices=("all", "four_qubit", "molecular"), default="all"
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=ROOT / "results" / "recomputed" / "plot_data.json",
        help="Compact plotting-data bundle written after a complete assembly.",
    )
    args = parser.parse_args()
    if args.only in ("all", "four_qubit"):
        assemble_four_qubit(args.results_root.resolve(), args.output_root.resolve())
    if args.only in ("all", "molecular"):
        assemble_molecular(args.results_root.resolve(), args.output_root.resolve())
    if args.only == "all":
        write_result_bundle(args.output_root.resolve(), args.json_output.resolve())


if __name__ == "__main__":
    main()
