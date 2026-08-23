#!/usr/bin/env python3
"""Compare checkpoint-derived plotting data with the paper reference values."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TABLES = {
    "four_qubit/fig01/per_run.csv": (
        ["noise_type", "beta", "run"],
        ["train_mse", "test_mse", "generalization_gap_abs", "normalized_gap"],
    ),
    "four_qubit/fig01/summary.csv": (
        ["noise_type", "beta"],
        ["train_mean", "train_std", "test_mean", "test_std", "gap_mean_norm", "gap_std_norm"],
    ),
    "four_qubit/fig02/actual_per_run.csv": (
        ["noise_type", "beta", "run"],
        ["d_eff", "d_eff_normalized"],
    ),
    "four_qubit/fig02/actual_summary.csv": (
        ["noise_type", "beta"],
        ["d_eff_mean", "d_eff_std", "normalized_mean", "normalized_std", "g_eff", "s2_g_eff"],
    ),
    "four_qubit/fig02/surrogate_per_run.csv": (
        ["noise_type", "beta", "run"],
        ["d_eff", "d_eff_normalized"],
    ),
    "four_qubit/fig02/surrogate_summary.csv": (
        ["noise_type", "beta"],
        ["d_eff_mean", "d_eff_std", "normalized_mean", "normalized_std", "g_eff", "s2_g_eff"],
    ),
    "four_qubit/fig03/parameter_gradient_profiles.csv": (
        ["noise_type", "beta", "parameter_i"],
        ["gamma_mean", "gamma_std"],
    ),
    "four_qubit/fig03/normalized_gradient_norm.csv": (
        ["kind", "noise_type", "beta"],
        ["normalized_G"],
    ),
    "four_qubit/fig04/programming_landscape.csv": (
        ["noise_type", "beta", "k"],
        ["sigma", "test_mse_mean", "test_mse_std"],
    ),
    "molecular/processed/main_per_run.csv": (
        ["setting", "seed", "beta"],
        ["train_mse", "test_mse", "generalization_gap", "deff_full_predictor", "normalized_deff", "normalized_gap"],
    ),
    "molecular/processed/qm9_n1000_per_run.csv": (
        ["setting", "seed", "beta"],
        ["train_mse", "test_mse", "generalization_gap"],
    ),
    "molecular/processed/classical_readout_per_run.csv": (
        ["readout", "seed", "beta"],
        ["train_mse", "test_mse", "generalization_gap", "deff_full_predictor", "deff_quantum_only"],
    ),
    "molecular/processed/noise_models_per_run.csv": (
        ["noise_model", "seed", "beta"],
        ["train_mse", "test_mse", "generalization_gap", "deff_full_predictor", "normalized_deff"],
    ),
    "molecular/processed/phase_damping_measurement_basis_per_run.csv": (
        ["basis", "seed", "beta"],
        ["train_mse", "test_mse", "generalization_gap", "deff_full_predictor", "normalized_deff", "normalized_gap"],
    ),
    "molecular/processed/qm9_n80_variable_epoch_per_run.csv": (
        ["seed", "beta", "epoch"],
        ["train_mse", "test_mse", "generalization_gap"],
    ),
    "molecular/processed/qm9_n160_variable_epoch_per_run.csv": (
        ["seed", "beta", "epoch"],
        ["train_mse", "test_mse", "generalization_gap"],
    ),
}

# Re-evaluating the molecular checkpoints involves float32 circuit simulation
# and automatic differentiation.  CPU/GPU backend changes therefore produce
# small round-off differences.  Keep the four-qubit checks at the command-line
# tolerance, while allowing only the measured numerical scale for molecular
# quantities.  These tolerances remain far below the plotting resolution.
MOLECULAR_ATOL = {
    "train_mse": 3e-5,
    "test_mse": 3e-5,
    "generalization_gap": 3e-5,
    "normalized_gap": 3e-5,
    "deff_full_predictor": 5e-4,
    "deff_quantum_only": 5e-4,
    "normalized_deff": 3e-5,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--recomputed-root",
        type=Path,
        default=ROOT / "results" / "recomputed" / "plot_data",
    )
    parser.add_argument("--reference-root", type=Path, default=ROOT / "data")
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=1e-6)
    args = parser.parse_args()
    failed = []
    for relative, (keys, values) in TABLES.items():
        reference_path = args.reference_root / relative
        recomputed_path = args.recomputed_root / relative
        reference = pd.read_csv(reference_path, dtype={"k": str})
        recomputed = pd.read_csv(recomputed_path, dtype={"k": str})
        missing_columns = [
            column
            for column in keys + values
            if column not in reference or column not in recomputed
        ]
        if missing_columns:
            failed.append(f"{relative}: missing columns {missing_columns}")
            continue
        joined = reference[keys + values].merge(
            recomputed[keys + values],
            on=keys,
            how="outer",
            suffixes=("_reference", "_recomputed"),
            indicator=True,
        )
        if not joined._merge.eq("both").all():
            failed.append(
                f"{relative}: key mismatch "
                f"{joined._merge.value_counts().to_dict()}"
            )
            continue
        worst = 0.0
        for value in values:
            compared = joined
            if (
                relative == "molecular/processed/main_per_run.csv"
                and value in {"deff_full_predictor", "normalized_deff"}
            ):
                # Fig. 6 uses n=320 only for the error curves; its complexity
                # is neither plotted nor present in the paper reference table.
                compared = joined.loc[~joined.setting.eq("qm9_bf_n320")]
            expected = compared[f"{value}_reference"].to_numpy(dtype=float)
            observed = compared[f"{value}_recomputed"].to_numpy(dtype=float)
            finite = np.isfinite(expected) & np.isfinite(observed)
            both_nan = np.isnan(expected) & np.isnan(observed)
            if not np.all(finite | both_nan):
                failed.append(f"{relative}: incompatible non-finite values in {value}")
                continue
            if finite.any():
                difference = np.abs(expected[finite] - observed[finite])
                worst = max(worst, float(difference.max()))
                atol = args.atol
                if relative.startswith("molecular/"):
                    atol = max(atol, MOLECULAR_ATOL.get(value, args.atol))
                if not np.allclose(
                    expected[finite], observed[finite], atol=atol, rtol=args.rtol
                ):
                    failed.append(
                        f"{relative}: {value} differs; max_abs={difference.max():.3e}, "
                        f"atol={atol:.1e}"
                    )
        print(f"PASS {relative}: {len(joined)} rows, max_abs={worst:.3e}")
    if failed:
        raise RuntimeError("\n".join(failed))
    print("All checkpoint-derived results match the paper reference tables.")


if __name__ == "__main__":
    main()
