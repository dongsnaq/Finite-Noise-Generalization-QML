#!/usr/bin/env python3
"""Recompute one four-qubit programming column from final checkpoints only."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from evaluate_four_qubit_checkpoint import physical_predictions  # noqa: E402
from qnir_four_qubit.datasets import make_diabetes_dataset  # noqa: E402
from qnir_four_qubit.noise_order_dp import Q, REAL  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--noise",
        choices=("depolarizing", "bitflip", "ampl_damp", "phase_damp"),
        required=True,
    )
    parser.add_argument("--beta", type=float, required=True)
    parser.add_argument(
        "--k",
        required=True,
        help="Programming level 1,...,10 or 'none' for the unprogrammed model.",
    )
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=ROOT / "checkpoints" / "four_qubit_programming",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "results" / "checkpoint_evaluation" / "four_qubit_programming",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.k != "none" and args.k not in {str(value) for value in range(1, 11)}:
        raise ValueError("--k must be one of 1,...,10 or 'none'.")
    k_folder = "k_full" if args.k == "none" else f"k{args.k}"
    checkpoint = (
        args.checkpoint_root.resolve()
        / args.noise
        / "9_layers"
        / k_folder
        / f"p_{args.beta:g}"
        / "opt_params_10.npy"
    )
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    output_dir = (
        args.output_root.resolve()
        / args.noise
        / f"beta_{args.beta:g}"
        / k_folder
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "metrics.json"
    if output_path.exists() and not args.force:
        print(f"Already complete: {output_path}")
        return

    started = time.perf_counter()
    _, x_test, _, y_test = make_diabetes_dataset("diabetes")
    x_test_t = torch.tensor(x_test, dtype=REAL)
    all_theta = np.asarray(np.load(checkpoint, allow_pickle=False))
    if all_theta.shape != (10, Q):
        raise ValueError(f"Unexpected checkpoint shape {all_theta.shape}; expected (10, {Q}).")
    rows = []
    for run_index, values in enumerate(all_theta):
        prediction = physical_predictions(
            torch.tensor(values, dtype=REAL),
            x_test_t,
            args.noise,
            args.beta,
        ).detach().cpu().numpy()
        rows.append(
            {
                "noise_type": args.noise,
                "beta": args.beta,
                "k": args.k,
                "run": run_index,
                "test_mse": float(np.mean((prediction - y_test) ** 2)),
            }
        )
    values = np.asarray([row["test_mse"] for row in rows])
    result = {
        "status": "complete",
        "noise_type": args.noise,
        "beta": args.beta,
        "k": args.k,
        "sigma": 0.0 if args.k == "none" else 2.0 ** (-int(args.k)),
        "n_run": len(rows),
        "test_mse_mean": float(values.mean()),
        "test_mse_std": float(values.std(ddof=1)),
        "elapsed_seconds": time.perf_counter() - started,
    }
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    with (output_dir / "per_run.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
