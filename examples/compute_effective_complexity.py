#!/usr/bin/env python3
"""Examples of effective-complexity calculations from saved Jacobians.

This example performs no circuit simulation.  It demonstrates the numerical
definitions used in the paper on one four-qubit Jacobian, one collection of
noise-order Jacobians, and one molecular-QML Jacobian.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def soft_count_from_jacobian(jacobian: np.ndarray, epsilon: float) -> float:
    """Return sum_i lambda_i / (lambda_i + epsilon) for J^T J / n."""
    n_train = jacobian.shape[0]
    # J J^T has the same nonzero spectrum and is cheaper when n_train < q.
    eigenvalues = np.linalg.eigvalsh((jacobian @ jacobian.T) / n_train)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    return float(np.sum(eigenvalues / (eigenvalues + epsilon)))


def noise_order_probabilities(g: int, beta: float, orders: int) -> np.ndarray:
    return np.asarray(
        [
            math.comb(g, m) * beta**m * (1.0 - beta) ** (g - m)
            for m in range(orders)
        ],
        dtype=np.float64,
    )


def surrogate_complexity(
    order_jacobians: np.ndarray,
    beta: float,
    g: int,
    epsilon: float,
) -> tuple[float, float]:
    """Evaluate Tr[(A + epsilon I)^(-1) B] from cached J_m arrays."""
    probabilities = noise_order_probabilities(
        g, beta, order_jacobians.shape[0]
    )
    averaged = np.einsum("m,mnq->nq", probabilities, order_jacobians)
    n_train = order_jacobians.shape[1]
    a_matrix = np.einsum(
        "m,mnq,mnr->qr",
        probabilities,
        order_jacobians,
        order_jacobians,
    ) / n_train
    b_matrix = averaged.T @ averaged / n_train
    a_matrix = 0.5 * (a_matrix + a_matrix.T)
    value = np.trace(
        np.linalg.solve(
            a_matrix + epsilon * np.eye(a_matrix.shape[0]), b_matrix
        )
    )
    return float(value), float(probabilities.sum())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epsilon", type=float, default=1e-4)
    args = parser.parse_args()

    four = ROOT / "examples" / "data" / "four_qubit"
    actual_cache = np.load(four / "actual_jacobian.npz")
    order_cache = np.load(four / "noise_order_jacobians.npz")
    beta = float(order_cache["beta"])

    actual = soft_count_from_jacobian(actual_cache["J"], args.epsilon)
    surrogate, coverage = surrogate_complexity(
        order_cache["J_m"], beta=beta, g=126, epsilon=args.epsilon
    )

    molecular_dir = ROOT / "examples" / "data" / "molecular"
    molecular_cache = np.load(molecular_dir / "jacobian_train.npz")
    reference = json.loads(
        (molecular_dir / "reference_deff.json").read_text()
    )
    molecular_full = soft_count_from_jacobian(
        molecular_cache["full_jacobian"], args.epsilon
    )
    molecular_quantum = soft_count_from_jacobian(
        molecular_cache["quantum_jacobian"], args.epsilon
    )

    print(f"four-qubit actual d_eff       = {actual:.10f}")
    print(f"four-qubit surrogate d_eff    = {surrogate:.10f}")
    print(f"retained noise-order mass      = {coverage:.12f}")
    print(f"molecular full-model d_eff     = {molecular_full:.10f}")
    print(f"molecular quantum-only d_eff   = {molecular_quantum:.10f}")

    if np.isclose(args.epsilon, 1e-4):
        expected = {
            "actual": 20.135382975887982,
            "surrogate": 10.763101593308908,
            "molecular_full": reference["deff_full_predictor"],
            "molecular_quantum": reference["deff_quantum_only"],
        }
        observed = {
            "actual": actual,
            "surrogate": surrogate,
            "molecular_full": molecular_full,
            "molecular_quantum": molecular_quantum,
        }
        for name, target in expected.items():
            if not np.isclose(observed[name], target, rtol=1e-9, atol=1e-9):
                raise RuntimeError(
                    f"{name} mismatch: {observed[name]} != {target}"
                )
        print("reference checks passed")


if __name__ == "__main__":
    main()
