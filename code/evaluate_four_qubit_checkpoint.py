#!/usr/bin/env python3
"""Recompute four-qubit endpoint metrics from one released checkpoint.

This script only evaluates stored parameters.  It does not construct an
optimizer or update the checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from qnir_four_qubit.datasets import make_diabetes_dataset  # noqa: E402
from qnir_four_qubit.noise_order_dp import (  # noqa: E402
    COMPLEX,
    G,
    N_QUBITS,
    OBS,
    PARAMS_PER_LAYER,
    PAULI_FULL,
    Q,
    REAL,
    conjugate,
    ising_xx,
    one_wire,
    physical_channel,
    rotation_full,
    ry,
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def physical_predictions(
    theta: torch.Tensor,
    inputs: torch.Tensor,
    noise: str,
    beta: float,
) -> torch.Tensor:
    """Exact density-matrix predictions for a batch of inputs."""
    n_inputs = len(inputs)
    zero = torch.zeros(2**N_QUBITS, dtype=COMPLEX)
    zero[0] = 1.0
    rho = (
        torch.outer(zero, zero.conj())
        .expand(n_inputs, -1, -1)
        .unsqueeze(0)
        .clone()
    )

    def gate(operator: torch.Tensor) -> None:
        nonlocal rho
        rho = conjugate(rho, operator)

    def noisy(wire: int) -> None:
        nonlocal rho
        if beta > 0:
            rho = physical_channel(rho, noise, beta, wire)

    for layer in range(9):
        gate(rotation_full(inputs[:, 0], PAULI_FULL[0][0]))
        noisy(0)
        gate(rotation_full(inputs[:, 1], PAULI_FULL[2][0]))
        noisy(2)
        start = layer * PARAMS_PER_LAYER
        for wire in range(N_QUBITS):
            gate(ising_xx(theta[start + wire], wire, (wire + 1) % N_QUBITS))
            noisy(wire)
            noisy((wire + 1) % N_QUBITS)
        for wire in range(N_QUBITS):
            gate(one_wire(ry(theta[start + N_QUBITS + wire]), wire))
            noisy(wire)
    return torch.einsum("ij,nji->n", OBS, rho[0]).real


def mse(target: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.mean((target - prediction) ** 2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--noise",
        choices=("depolarizing", "bitflip", "ampl_damp", "phase_damp"),
        required=True,
    )
    parser.add_argument("--beta", type=float, required=True)
    parser.add_argument("--run-index", type=int, required=True)
    parser.add_argument("--epsilon", type=float, default=1e-4)
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=ROOT / "checkpoints" / "four_qubit",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "results" / "checkpoint_evaluation" / "four_qubit",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.run_index < 10:
        raise ValueError("--run-index must be in 0,...,9")

    checkpoint = (
        args.checkpoint_root.resolve()
        / args.noise
        / f"beta_{args.beta:g}"
        / "opt_params_10.npy"
    )
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    output_dir = (
        args.output_root.resolve()
        / args.noise
        / f"beta_{args.beta:g}"
        / f"run_{args.run_index}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "metrics.json"
    checkpoint_hash = file_sha256(checkpoint)
    if output_path.exists() and not args.force:
        existing = json.loads(output_path.read_text())
        if (
            existing.get("status") == "complete"
            and existing.get("checkpoint_sha256") == checkpoint_hash
            and np.isclose(existing.get("epsilon", np.nan), args.epsilon)
        ):
            print(f"Already complete: {output_path}")
            return

    started = time.perf_counter()
    x_train, x_test, y_train, y_test = make_diabetes_dataset("diabetes")
    all_theta = np.asarray(np.load(checkpoint, allow_pickle=False))
    if all_theta.shape != (10, Q):
        raise ValueError(f"Unexpected checkpoint shape {all_theta.shape}; expected (10, {Q}).")
    theta = torch.tensor(all_theta[args.run_index], dtype=REAL, requires_grad=True)
    x_train_t = torch.tensor(x_train, dtype=REAL)
    x_test_t = torch.tensor(x_test, dtype=REAL)

    train_prediction_t = physical_predictions(theta, x_train_t, args.noise, args.beta)
    test_prediction_t = physical_predictions(theta, x_test_t, args.noise, args.beta)
    jacobian = torch.autograd.functional.jacobian(
        lambda parameters: physical_predictions(
            parameters, x_train_t, args.noise, args.beta
        ),
        theta,
        vectorize=True,
    ).detach().cpu().numpy()
    eigenvalues = np.linalg.eigvalsh((jacobian @ jacobian.T) / len(x_train))
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    d_eff = float(np.sum(eigenvalues / (eigenvalues + args.epsilon)))
    train_prediction = train_prediction_t.detach().cpu().numpy()
    test_prediction = test_prediction_t.detach().cpu().numpy()
    train_mse = mse(y_train, train_prediction)
    test_mse = mse(y_test, test_prediction)

    np.savez_compressed(
        output_dir / "jacobian_train.npz",
        J=jacobian,
        eigenvalues=eigenvalues,
        epsilon=np.asarray(args.epsilon),
        checkpoint_sha256=np.asarray(checkpoint_hash),
    )
    result = {
        "status": "complete",
        "noise_model": args.noise,
        "beta": args.beta,
        "run_index": args.run_index,
        "checkpoint_sha256": checkpoint_hash,
        "train_size": len(x_train),
        "test_size": len(x_test),
        "trainable_parameters": Q,
        "noisy_locations": G,
        "epsilon": args.epsilon,
        "train_mse": train_mse,
        "test_mse": test_mse,
        "generalization_gap": test_mse - train_mse,
        "d_eff": d_eff,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
