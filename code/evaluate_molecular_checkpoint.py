#!/usr/bin/env python3
"""Evaluate one released molecular checkpoint without retraining it."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from train_molecular import (  # noqa: E402
    beta_label,
    load_experiment,
    load_fixed_data,
    make_model,
    strict_evaluate,
    task_table,
    write_predictions,
)


def sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--task-index", type=int, required=True)
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=ROOT / "checkpoints" / "molecular",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "results" / "checkpoint_evaluation",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--test-limit", type=int)
    parser.add_argument(
        "--checkpoint-epoch",
        type=int,
        help=(
            "Evaluate model_state_epoch_<epoch>.pth from the released "
            "checkpoint directory instead of the final model_state.pth."
        ),
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config = load_experiment(args.config.resolve())
    tasks = task_table(config)
    if not 0 <= args.task_index < len(tasks):
        raise IndexError(f"task-index must be between 0 and {len(tasks) - 1}.")
    task = tasks[args.task_index]
    dataset_name = task["dataset"]
    seed = int(task["seed"])
    beta = float(task["beta"])
    experiment = str(config["experiment_name"])
    checkpoint_name = (
        "model_state.pth"
        if args.checkpoint_epoch is None
        else f"model_state_epoch_{args.checkpoint_epoch}.pth"
    )
    checkpoint = (
        args.checkpoint_root.resolve()
        / experiment
        / f"seed_{seed}"
        / f"beta_{beta_label(beta)}"
        / checkpoint_name
    )
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    output_dir = (
        args.output_root.resolve()
        / experiment
        / f"seed_{seed}"
        / f"beta_{beta_label(beta)}"
    )
    if args.checkpoint_epoch is not None:
        output_dir = output_dir / f"epoch_{args.checkpoint_epoch}"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "metrics.json"
    checkpoint_hash = sha256(checkpoint)
    if output_path.exists() and not args.force:
        existing = json.loads(output_path.read_text())
        if (
            existing.get("status") == "complete"
            and existing.get("checkpoint_sha256") == checkpoint_hash
        ):
            print(f"Already complete: {output_path}")
            return

    device_name = (
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    started = time.perf_counter()
    train_data, _, test_data = load_fixed_data(
        config,
        dataset_name,
        int(config["train_size"]),
        test_limit=args.test_limit,
    )
    model = make_model(config, dataset_name, beta, seed)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (
        args.checkpoint_epoch is not None
        and int(payload["epoch"]) != args.checkpoint_epoch
    ):
        raise RuntimeError(
            f"{checkpoint} stores epoch {payload['epoch']}, "
            f"expected {args.checkpoint_epoch}."
        )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device)

    train_metrics, train_predictions, train_targets, train_ids = strict_evaluate(
        model, train_data, device
    )
    test_metrics, test_predictions, test_targets, test_ids = strict_evaluate(
        model, test_data, device
    )
    if args.save_predictions:
        write_predictions(
            output_dir / "train_predictions.csv",
            train_ids,
            train_targets,
            train_predictions,
        )
        write_predictions(
            output_dir / "test_predictions.csv",
            test_ids,
            test_targets,
            test_predictions,
        )

    result = {
        "status": "complete",
        "experiment": experiment,
        "dataset": dataset_name,
        "task_index": args.task_index,
        "seed": seed,
        "beta": beta,
        "checkpoint_epoch": int(payload["epoch"]),
        "checkpoint_sha256": checkpoint_hash,
        "train_size": len(train_data),
        "test_size": len(test_data),
        "train_mse": train_metrics["mse"],
        "test_mse": test_metrics["mse"],
        "generalization_gap": test_metrics["mse"] - train_metrics["mse"],
        "torch_device": device.type,
        "runtime_backend": model.runtime_backend_name,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    with (output_dir / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=result.keys())
        writer.writeheader()
        writer.writerow(result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
