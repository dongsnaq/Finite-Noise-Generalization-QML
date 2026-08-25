#!/usr/bin/env python3
"""Compute full-predictor and quantum-only effective model complexities for one run."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from train_molecular import (  # noqa: E402
    beta_label,
    load_experiment,
    load_fixed_data,
    make_model,
    task_table,
)


def soft_count(eigenvalues: np.ndarray, epsilon: float) -> float:
    nonnegative = np.clip(np.asarray(eigenvalues, dtype=np.float64), 0.0, None)
    return float(np.sum(nonnegative / (nonnegative + epsilon)))


GRAM_NORMALIZATION = "1/n_train"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def jacobian_rows(
    model: torch.nn.Module,
    data: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    named_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    parameter_names = [name for name, _ in named_parameters]
    parameters = [parameter for _, parameter in named_parameters]
    quantum_mask = [
        not name.startswith("output_net.") for name in parameter_names
    ]
    full_rows = []
    quantum_rows = []
    mol_ids = []
    model.eval()

    for index, item in enumerate(data, start=1):
        model.zero_grad(set_to_none=True)
        if "graph" in item:
            molecule = item["graph"]
        else:
            from rdkit import Chem

            molecule = Chem.MolFromSmiles(item["smiles"])
            if molecule is None:
                raise ValueError(f"Invalid SMILES for {item['mol_id']}.")
        prediction = model(molecule)
        gradients = torch.autograd.grad(
            prediction,
            parameters,
            allow_unused=True,
            create_graph=False,
            retain_graph=False,
        )
        flattened = []
        flattened_quantum = []
        for gradient, parameter, is_quantum in zip(
            gradients, parameters, quantum_mask
        ):
            if gradient is None:
                values = torch.zeros_like(parameter).reshape(-1)
            else:
                values = gradient.detach().reshape(-1)
            flattened.append(values)
            if is_quantum:
                flattened_quantum.append(values)
        full_rows.append(torch.cat(flattened).cpu().double().numpy())
        quantum_rows.append(
            torch.cat(flattened_quantum).cpu().double().numpy()
        )
        mol_ids.append(str(item["mol_id"]))
        print(
            f"Jacobian {index}/{len(data)} mol_id={item['mol_id']}",
            flush=True,
        )

    return (
        np.stack(full_rows),
        np.stack(quantum_rows),
        parameter_names,
        mol_ids,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-index", type=int, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "molecular" / "qm9_bitflip_n80.json",
    )
    parser.add_argument("--run-root", type=Path)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Optional model_state.pth to analyze instead of a training output.",
    )
    parser.add_argument(
        "--checkpoint-epoch",
        type=int,
        help=(
            "Compute d_eff from a stored checkpoint_epoch_XXX.pth without "
            "overwriting the formal-endpoint d_eff cache."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute even when a matching result already exists.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Jacobian device. 'auto' selects CUDA when it is available.",
    )
    args = parser.parse_args()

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

    config = load_experiment(args.config.resolve())
    tasks = task_table(config)
    if not 0 <= args.task_index < len(tasks):
        raise IndexError(f"task-index must be between 0 and {len(tasks) - 1}.")
    task = tasks[args.task_index]
    dataset_name = task["dataset"]
    seed = task["seed"]
    beta = task["beta"]
    train_size = int(config["train_size"])
    epsilon = float(config["effective_dimension"]["epsilon"])
    run_root = (
        args.run_root.resolve()
        if args.run_root
        else ROOT / "results" / config["experiment_name"] / "runs"
    )
    run_dir = (
        run_root
        / dataset_name
        / f"train_n{train_size}"
        / f"seed_{seed}"
        / f"beta_{beta_label(beta)}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.json"
    if args.checkpoint_epoch is None:
        model_path = (
            args.checkpoint.resolve()
            if args.checkpoint is not None
            else run_dir / "final_model.pth"
        )
        output_path = run_dir / "deff.json"
        csv_output_path = run_dir / "deff.csv"
        cache_path = run_dir / "jacobian_train.npz"
    else:
        if args.checkpoint_epoch <= 0:
            raise ValueError("--checkpoint-epoch must be positive.")
        epoch_tag = f"{args.checkpoint_epoch:03d}"
        model_path = run_dir / f"checkpoint_epoch_{epoch_tag}.pth"
        output_path = run_dir / f"deff_epoch_{epoch_tag}.json"
        csv_output_path = run_dir / f"deff_epoch_{epoch_tag}.csv"
        cache_path = run_dir / f"jacobian_train_epoch_{epoch_tag}.npz"
    if not model_path.exists():
        raise FileNotFoundError(f"Training output is incomplete: {run_dir}")
    if args.checkpoint is None and not metrics_path.exists():
        raise FileNotFoundError(f"Training metrics are missing: {metrics_path}")
    model_sha256 = file_sha256(model_path)
    existing = None
    if output_path.exists():
        existing = json.loads(output_path.read_text())
    if existing is not None and not args.force:
        if (
            existing.get("status") == "complete"
            and existing.get("model_sha256") == model_sha256
            and existing.get("gram_normalization") == GRAM_NORMALIZATION
            and np.isclose(float(existing.get("epsilon", np.nan)), epsilon)
        ):
            print(f"Already complete: {output_path}")
            return
        print(
            "Recomputing stale effective-complexity cache: "
            f"{output_path}",
            flush=True,
        )

    train_data, _, _ = load_fixed_data(
        config, dataset_name, train_size, test_limit=1
    )
    model = make_model(config, dataset_name, beta, seed)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    # A completed Jacobian cache is valuable even if the previous process
    # stopped while writing the small JSON/CSV summaries.  This matters when
    # results live on scratch and the code lives under the project directory.
    # New caches carry the model hash explicitly.  For legacy caches produced
    # before that field was added, require the cache to be newer than the model
    # and validate the numerical convention below.
    cached = None
    can_reuse_cache = False
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        cached_hash = (
            str(cached["model_sha256"].item())
            if "model_sha256" in cached.files
            else None
        )
        cache_matches_model = (
            cached_hash == model_sha256
            if cached_hash is not None
            else cache_path.stat().st_mtime >= model_path.stat().st_mtime
        )
        cache_matches_convention = (
            "epsilon" in cached.files
            and "gram_normalization" in cached.files
            and np.isclose(float(cached["epsilon"]), epsilon)
            and str(cached["gram_normalization"].item())
            == GRAM_NORMALIZATION
        )
        can_reuse_cache = cache_matches_model and cache_matches_convention
    if can_reuse_cache:
        full_jacobian = np.asarray(cached["full_jacobian"])
        quantum_jacobian = np.asarray(cached["quantum_jacobian"])
        parameter_names = np.asarray(cached["parameter_names"])
        mol_ids = np.asarray(cached["mol_ids"])
        if full_jacobian.shape[0] != train_size:
            raise ValueError(
                f"Cached Jacobian has {full_jacobian.shape[0]} rows; "
                f"expected {train_size}."
            )
        print(f"Reusing cached Jacobian: {cache_path}", flush=True)
    else:
        (
            full_jacobian,
            quantum_jacobian,
            parameter_names,
            mol_ids,
        ) = jacobian_rows(model, train_data)
    full_eigenvalues = np.linalg.eigvalsh(
        (full_jacobian @ full_jacobian.T) / train_size
    )
    quantum_eigenvalues = np.linalg.eigvalsh(
        (quantum_jacobian @ quantum_jacobian.T) / train_size
    )
    np.savez_compressed(
        cache_path,
        full_jacobian=full_jacobian,
        quantum_jacobian=quantum_jacobian,
        full_eigenvalues=full_eigenvalues,
        quantum_eigenvalues=quantum_eigenvalues,
        parameter_names=np.asarray(parameter_names),
        mol_ids=np.asarray(mol_ids),
        epsilon=np.asarray(epsilon),
        gram_normalization=np.asarray(GRAM_NORMALIZATION),
        model_sha256=np.asarray(model_sha256),
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_seconds = time.perf_counter() - started
    result = {
        "status": "complete",
        "task_index": args.task_index,
        "dataset": dataset_name,
        "seed": seed,
        "beta": beta,
        "train_size": train_size,
        "epsilon": epsilon,
        "gram_normalization": GRAM_NORMALIZATION,
        "model_sha256": model_sha256,
        "model_epochs_trained": int(checkpoint.get("epoch", -1)),
        "full_parameter_count": int(full_jacobian.shape[1]),
        "quantum_parameter_count": int(quantum_jacobian.shape[1]),
        "deff_full_predictor": soft_count(full_eigenvalues, epsilon),
        "deff_quantum_only": soft_count(quantum_eigenvalues, epsilon),
        "full_jacobian_rank": int(np.linalg.matrix_rank(full_jacobian)),
        "quantum_jacobian_rank": int(np.linalg.matrix_rank(quantum_jacobian)),
        "elapsed_seconds": elapsed_seconds,
        "torch_device": device.type,
        "cuda_device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else None
        ),
        # Store the cache relative to the colocated summary, independent of
        # whether the run root is under the project filesystem or scratch.
        "cache": cache_path.name,
    }
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    pd.DataFrame([result]).to_csv(csv_output_path, index=False)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
