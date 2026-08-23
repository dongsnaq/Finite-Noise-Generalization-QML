#!/usr/bin/env python3
"""Dispatch one task in the checkpoint-to-figure reproduction sweep."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
MOLECULAR_DEFF_EXPERIMENTS = {
    "qm9_bitflip_n80",
    "qm9_bitflip_n160",
    "pcqm_bitflip_n80",
    "qm9_depolarizing_n160",
    "qm9_amplitude_damping_n160",
    "qm9_phase_damping_n160",
    "qm9_phase_damping_x_basis_n160",
    "qm9_bitflip_n80_mlp128",
}


def config_tasks(experiments: set[str] | None = None):
    rows = []
    for config_path in sorted((ROOT / "configs" / "molecular").glob("*.json")):
        config = json.loads(config_path.read_text())
        experiment = str(config["experiment_name"])
        if experiments is not None and experiment not in experiments:
            continue
        task_count = (
            len(config["datasets"])
            * len(config["seeds"])
            * len(config["betas"])
        )
        for local_index in range(task_count):
            rows.append((config_path, experiment, local_index))
    return rows


def molecular_task(config: dict, local_index: int) -> dict[str, float | int | str]:
    table = [
        {"dataset": dataset, "seed": int(seed), "beta": float(beta)}
        for dataset in config["datasets"]
        for seed in config["seeds"]
        for beta in config["betas"]
    ]
    return table[local_index]


def four_qubit_tasks():
    config = json.loads(
        (ROOT / "configs" / "four_qubit" / "paper_experiment.json").read_text()
    )
    return [
        (noise, float(beta))
        for noise, betas in config["noise_rates"].items()
        for beta in betas
    ]


def programming_tasks():
    config = json.loads(
        (
            ROOT
            / "configs"
            / "four_qubit"
            / "programming_experiment.json"
        ).read_text()
    )
    return [
        (noise, float(beta))
        for noise in config["noise_models"]
        for beta in config["noise_rates"]
    ]


def surrogate_tasks():
    config = json.loads(
        (
            ROOT
            / "configs"
            / "four_qubit"
            / "surrogate_experiment.json"
        ).read_text()
    )
    return [
        (noise, float(beta), run)
        for noise in config["noise_models"]
        for beta in config["noise_rates"]
        for run in range(int(config["runs"]))
    ]


def endpoint_tasks():
    rows = []
    for config_path, experiment, local_index in config_tasks(
        {"qm9_bitflip_n80", "qm9_bitflip_n160"}
    ):
        for epoch in (100, 200):
            rows.append((config_path, experiment, local_index, epoch))
    return rows


def tasks(component: str):
    if component == "molecular-inference":
        return config_tasks()
    if component == "molecular-deff":
        return config_tasks(MOLECULAR_DEFF_EXPERIMENTS)
    if component == "four-qubit-physical":
        return four_qubit_tasks()
    if component == "four-qubit-programming":
        return programming_tasks()
    if component == "four-qubit-surrogate":
        return surrogate_tasks()
    if component == "molecular-endpoints":
        return endpoint_tasks()
    raise ValueError(component)


def run(command: list[str]) -> None:
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--component",
        choices=(
            "molecular-inference",
            "molecular-deff",
            "four-qubit-physical",
            "four-qubit-programming",
            "four-qubit-surrogate",
            "molecular-endpoints",
        ),
        required=True,
    )
    parser.add_argument("--task-index", type=int)
    parser.add_argument("--count", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    work = tasks(args.component)
    if args.count:
        print(len(work))
        return
    if args.task_index is None or not 0 <= args.task_index < len(work):
        raise ValueError(f"--task-index must be in 0,...,{len(work)-1}")
    item = work[args.task_index]
    python = sys.executable
    results = args.results_root.resolve()

    if args.component == "molecular-inference":
        config, _, local_index = item
        run(
            [
                python,
                str(CODE / "evaluate_molecular_checkpoint.py"),
                "--config",
                str(config),
                "--task-index",
                str(local_index),
                "--device",
                args.device,
                "--output-root",
                str(results / "checkpoint_evaluation"),
            ]
        )
    elif args.component == "molecular-deff":
        config, experiment, local_index = item
        config_data = json.loads(config.read_text())
        sys.path.insert(0, str(CODE))
        from train_molecular import beta_label

        task = molecular_task(config_data, local_index)
        checkpoint = (
            ROOT
            / "checkpoints"
            / "molecular"
            / experiment
            / f"seed_{int(task['seed'])}"
            / f"beta_{beta_label(float(task['beta']))}"
            / "model_state.pth"
        )
        run(
            [
                python,
                str(CODE / "compute_molecular_deff.py"),
                "--config",
                str(config),
                "--task-index",
                str(local_index),
                "--checkpoint",
                str(checkpoint),
                "--device",
                args.device,
                "--run-root",
                str(results / "checkpoint_deff" / experiment),
            ]
        )
    elif args.component == "four-qubit-physical":
        noise, beta = item
        for run_index in range(10):
            run(
                [
                    python,
                    str(CODE / "evaluate_four_qubit_checkpoint.py"),
                    "--noise",
                    noise,
                    "--beta",
                    str(beta),
                    "--run-index",
                    str(run_index),
                    "--output-root",
                    str(results / "checkpoint_evaluation" / "four_qubit"),
                ]
            )
    elif args.component == "four-qubit-programming":
        noise, beta = item
        for k in [str(value) for value in range(1, 11)] + ["none"]:
            run(
                [
                    python,
                    str(CODE / "evaluate_four_qubit_programming.py"),
                    "--noise",
                    noise,
                    "--beta",
                    str(beta),
                    "--k",
                    k,
                    "--output-root",
                    str(
                        results
                        / "checkpoint_evaluation"
                        / "four_qubit_programming"
                    ),
                ]
            )
    elif args.component == "four-qubit-surrogate":
        noise, beta, run_index = item
        run(
            [
                python,
                str(CODE / "qnir_four_qubit" / "noise_order_dp.py"),
                "--root",
                str(ROOT),
                "--results-root",
                str(results),
                "--noise",
                noise,
                "--beta",
                str(beta),
                "--run-idx",
                str(run_index),
                "--all-betas",
                "--ridge",
                "1e-4",
                "--tail-tol",
                "1e-8",
            ]
        )
    else:
        config, _, local_index, epoch = item
        run(
            [
                python,
                str(CODE / "evaluate_molecular_checkpoint.py"),
                "--config",
                str(config),
                "--task-index",
                str(local_index),
                "--checkpoint-epoch",
                str(epoch),
                "--device",
                args.device,
                "--output-root",
                str(results / "checkpoint_evaluation"),
            ]
        )


if __name__ == "__main__":
    main()
