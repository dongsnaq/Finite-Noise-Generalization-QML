#!/usr/bin/env python3
"""Train one fixed-split, paired-initialization QGNN experiment task."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch import nn, optim
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from qnir_molecular import model as qgnn  # noqa: E402


def beta_label(beta: float) -> str:
    if beta == 0:
        return "0"
    return f"{beta:.8g}".replace(".", "p").replace("-", "m")


def state_hash(state_dict: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state_dict):
        tensor = state_dict[key].detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def atomic_torch_save(payload: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_experiment(config_path: Path) -> dict[str, Any]:
    return json.loads(config_path.read_text())


def task_table(config: dict[str, Any]) -> list[dict[str, Any]]:
    tasks = []
    for dataset_name in config["datasets"]:
        for seed in config["seeds"]:
            for beta in config["betas"]:
                tasks.append(
                    {
                        "dataset": dataset_name,
                        "seed": int(seed),
                        "beta": float(beta),
                    }
                )
    return tasks


def load_fixed_data(
    config: dict[str, Any],
    dataset_name: str,
    train_size: int,
    test_limit: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    dataset_config = config["datasets"][dataset_name]
    data = qgnn.load_molecular_data(
        str(ROOT / dataset_config["csv"]),
        max_molecules=int(config["pool_size"]),
        target=dataset_config["target"],
    )
    manifest = pd.read_csv(ROOT / dataset_config["split_manifest"])
    if len(data) != len(manifest):
        raise ValueError(
            f"{dataset_name}: loaded data ({len(data)}) and manifest "
            f"({len(manifest)}) differ."
        )
    loaded_ids = [str(item["mol_id"]) for item in data]
    if loaded_ids != manifest["mol_id"].astype(str).tolist():
        raise ValueError(f"{dataset_name}: data order does not match split manifest.")

    train_rows = manifest.loc[
        (manifest["split"] == "train_pool")
        & (manifest["train_rank"] <= int(train_size))
    ].sort_values("train_rank")
    development_rows = manifest.loc[manifest["split"] == "development"]
    test_rows = manifest.loc[manifest["split"] == "test"]
    if test_limit is not None:
        test_rows = test_rows.iloc[: int(test_limit)]

    train_data = [data[int(index)] for index in train_rows["row_index"]]
    development_data = [
        data[int(index)] for index in development_rows["row_index"]
    ]
    test_data = [data[int(index)] for index in test_rows["row_index"]]
    if len(train_data) != train_size:
        raise ValueError(f"Expected {train_size} training samples.")
    return train_data, development_data, test_data


def make_model(
    config: dict[str, Any],
    dataset_name: str,
    beta: float,
    seed: int,
) -> qgnn.QGNN_Model:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model_config = config["model"]
    dataset_config = config["datasets"][dataset_name]
    backend_name = (
        str(model_config.get("noiseless_backend_name", "default.qubit"))
        if float(beta) == 0.0
        else str(model_config["backend_name"])
    )
    return qgnn.QGNN_Model(
        n_qubits=int(dataset_config["n_qubits"]),
        n_layers=int(model_config["n_layers"]),
        use_master=bool(model_config["use_master"]),
        noise_level=float(beta),
        noise_mode=model_config["noise_mode"],
        backend_name=backend_name,
        use_density_matrix=float(beta) > 0.0,
        diff_method=model_config["diff_method"],
        noise_type=model_config["noise_type"],
        true_edu=bool(model_config["true_edu"]),
        n_hidden_layers=int(model_config["n_hidden_layers"]),
        hidden_activation=str(model_config.get("hidden_activation", "relu")),
        readout_mode=str(model_config.get("readout_mode", "full_probabilities")),
        n_quant_bits=int(model_config["n_quant_bits"]),
    )


def strict_train_epoch(
    model: nn.Module,
    data: list[dict[str, Any]],
    optimizer: optim.Optimizer,
    batch_size: int,
    gradient_clip: float,
    order_seed: int,
    device: torch.device,
) -> float:
    permutation = np.random.default_rng(order_seed).permutation(len(data))
    ordered = [data[int(index)] for index in permutation]
    loader = DataLoader(
        qgnn.MolecularDataset(ordered),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=qgnn.custom_collate_fn,
    )
    model.train()
    weighted_loss = torch.zeros((), dtype=torch.float32, device=device)
    seen = 0
    for molecules, targets in loader:
        optimizer.zero_grad(set_to_none=True)
        batch_count = len(molecules)
        batch_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        for molecule, target in zip(molecules, targets):
            target = target.to(device=device, non_blocking=True)
            prediction = model(molecule)
            sample_loss = (prediction - target) ** 2
            # Backpropagate each molecular graph immediately. This is
            # mathematically the same mean minibatch gradient as stacking all
            # losses and calling backward once, but it does not retain 16
            # density-matrix computation graphs simultaneously.
            (sample_loss / batch_count).backward()
            batch_loss_sum = batch_loss_sum + sample_loss.detach()
        if gradient_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()
        weighted_loss = weighted_loss + batch_loss_sum
        seen += batch_count
    if seen != len(data):
        raise RuntimeError(f"Trained on {seen}/{len(data)} samples.")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return float((weighted_loss / seen).detach().cpu())


def strict_evaluate(
    model: nn.Module,
    data: list[dict[str, Any]],
    device: torch.device,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, list[str]]:
    dataset = qgnn.MolecularDataset(data)
    model.eval()
    predictions = []
    targets = []
    with torch.no_grad():
        for index in range(len(dataset)):
            molecule, target = dataset[index]
            target = target.to(device=device, non_blocking=True)
            predictions.append(float(model(molecule).detach().cpu()))
            targets.append(float(target.detach().cpu()))
    prediction_array = np.asarray(predictions)
    target_array = np.asarray(targets)
    if len(prediction_array) != len(data):
        raise RuntimeError("Evaluation did not cover the complete split.")
    residual = prediction_array - target_array
    metrics = {
        "mse": float(mean_squared_error(target_array, prediction_array)),
        "mae": float(mean_absolute_error(target_array, prediction_array)),
        "rmse": float(np.sqrt(np.mean(residual**2))),
    }
    return metrics, prediction_array, target_array, dataset.mol_ids


def write_predictions(
    path: Path,
    mol_ids: list[str],
    targets: np.ndarray,
    predictions: np.ndarray,
) -> None:
    pd.DataFrame(
        {
            "mol_id": mol_ids,
            "target": targets,
            "prediction": predictions,
            "residual": predictions - targets,
        }
    ).to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-index", type=int, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "molecular" / "qm9_bitflip_n80.json",
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--test-limit", type=int)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Training device. 'auto' selects CUDA when it is available.",
    )
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_experiment(config_path)
    tasks = task_table(config)
    if not 0 <= args.task_index < len(tasks):
        raise IndexError(f"task-index must be between 0 and {len(tasks) - 1}.")
    task = tasks[args.task_index]
    dataset_name = task["dataset"]
    seed = task["seed"]
    beta = task["beta"]
    train_size = int(config["train_size"])
    epochs = int(args.epochs or config["training"]["epochs"])
    device_name = (
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")

    output_root = (
        args.output_root.resolve()
        if args.output_root
        else ROOT / "results" / config["experiment_name"] / "runs"
    )
    output_dir = (
        output_root
        / dataset_name
        / f"train_n{train_size}"
        / f"seed_{seed}"
        / f"beta_{beta_label(beta)}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.json"
    if metrics_path.exists():
        existing = json.loads(metrics_path.read_text())
        if existing.get("status") == "complete" and existing.get(
            "epochs_trained"
        ) == epochs:
            print(f"Already complete: {output_dir}")
            return

    train_data, development_data, test_data = load_fixed_data(
        config, dataset_name, train_size, test_limit=args.test_limit
    )
    model = make_model(config, dataset_name, beta, seed)
    training_config = config["training"]
    readout_bias_initialization = str(
        training_config.get("readout_bias_initialization", "pytorch_default")
    )
    training_target_mean = float(
        np.mean([float(item["target"]) for item in train_data])
    )
    if readout_bias_initialization == "training_target_mean":
        linear_layers = [
            module
            for module in model.output_net.modules()
            if isinstance(module, nn.Linear)
        ]
        if not linear_layers or linear_layers[-1].bias is None:
            raise RuntimeError("The final QGNN readout layer has no bias.")
        with torch.no_grad():
            linear_layers[-1].bias.fill_(training_target_mean)
    elif readout_bias_initialization != "pytorch_default":
        raise ValueError(
            "readout_bias_initialization must be 'pytorch_default' or "
            "'training_target_mean'."
        )
    initial_hash = state_hash(model.state_dict())
    model.to(device)
    optimizer = optim.Adam(
        model.parameters(),
        lr=float(training_config["learning_rate"]),
        weight_decay=float(training_config.get("weight_decay", 0.0)),
    )

    run_config = {
        "experiment_config": str(config_path),
        "task_index": args.task_index,
        "dataset": dataset_name,
        "seed": seed,
        "beta": beta,
        "train_size": len(train_data),
        "development_size": len(development_data),
        "test_size": len(test_data),
        "epochs": epochs,
        "model_initialization_sha256": initial_hash,
        "readout_bias_initialization": readout_bias_initialization,
        "training_target_mean": training_target_mean,
        "formal_endpoint": "final fixed epoch",
        "validation_used_for_checkpoint_selection": False,
        "device": device.type,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2) + "\n"
    )

    history = []
    start_epoch = 1
    checkpoint_latest = output_dir / "checkpoint_latest.pth"
    if checkpoint_latest.exists():
        checkpoint = torch.load(checkpoint_latest, map_location="cpu")
        if checkpoint["model_initialization_sha256"] != initial_hash:
            raise RuntimeError("Initialization hash differs from existing checkpoint.")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        history = checkpoint["history"]
        start_epoch = int(checkpoint["epoch"]) + 1
        print(f"Resuming at epoch {start_epoch}.")

    started = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        epoch_started = time.perf_counter()
        empirical_loss = strict_train_epoch(
            model,
            train_data,
            optimizer,
            batch_size=int(training_config["batch_size"]),
            gradient_clip=float(training_config["gradient_clip"]),
            order_seed=seed * 100000 + epoch,
            device=device,
        )
        record = {
            "epoch": epoch,
            "minibatch_train_mse": empirical_loss,
            "seconds": time.perf_counter() - epoch_started,
        }
        diagnostic_interval = int(training_config["diagnostic_interval"])
        if epoch == 1 or epoch % diagnostic_interval == 0 or epoch == epochs:
            train_metrics, _, _, _ = strict_evaluate(model, train_data, device)
            record["full_train_mse"] = train_metrics["mse"]
            print(
                f"epoch={epoch}/{epochs} minibatch_mse={empirical_loss:.6g} "
                f"full_train_mse={train_metrics['mse']:.6g} "
                f"seconds={record['seconds']:.1f}",
                flush=True,
            )
        else:
            print(
                f"epoch={epoch}/{epochs} minibatch_mse={empirical_loss:.6g} "
                f"seconds={record['seconds']:.1f}",
                flush=True,
            )
        history.append(record)

        checkpoint_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
            "model_initialization_sha256": initial_hash,
            "run_config": run_config,
        }
        atomic_torch_save(checkpoint_payload, checkpoint_latest)
        if epoch % int(training_config["checkpoint_interval"]) == 0:
            atomic_torch_save(
                checkpoint_payload,
                output_dir / f"checkpoint_epoch_{epoch:03d}.pth",
            )

    final_payload = {
        "epoch": epochs,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": history,
        "model_initialization_sha256": initial_hash,
        "run_config": run_config,
    }
    atomic_torch_save(final_payload, output_dir / "final_model.pth")

    train_metrics, train_predictions, train_targets, train_ids = strict_evaluate(
        model, train_data, device
    )
    test_metrics, test_predictions, test_targets, test_ids = strict_evaluate(
        model, test_data, device
    )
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
        **run_config,
        "epochs_trained": epochs,
        "train_mse": train_metrics["mse"],
        "train_mae": train_metrics["mae"],
        "test_mse": test_metrics["mse"],
        "test_mae": test_metrics["mae"],
        "generalization_gap": test_metrics["mse"] - train_metrics["mse"],
        "elapsed_seconds": time.perf_counter() - started,
        "runtime_backend": model.runtime_backend_name,
        "torch_device": device.type,
        "cuda_device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else None
        ),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "quantum_parameters": sum(
            p.numel()
            for name, p in model.named_parameters()
            if not name.startswith("output_net.")
        ),
        "readout_parameters": sum(
            p.numel()
            for name, p in model.named_parameters()
            if name.startswith("output_net.")
        ),
    }
    metrics_path.write_text(json.dumps(result, indent=2) + "\n")
    with (output_dir / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=result.keys())
        writer.writeheader()
        writer.writerow(result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
