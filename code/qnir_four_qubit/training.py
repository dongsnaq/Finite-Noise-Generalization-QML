"""
train_pipeline.py
=================
Standalone training pipeline for QNIR noise-induced regularization experiments.
"""

from __future__ import annotations

import os
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pennylane as qml

from .datasets import make_sin_dataset, make_diabetes_dataset

jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# Noise channels
# ---------------------------------------------------------------------------

def build_noise_kraus(
    noise_type: str,
    p: float,
    *,
    gamma: float | None = None,
    exc_prob: float | None = None,
    dtype=jnp.complex128,
) -> list:
    I = jnp.array([[1, 0], [0, 1]], dtype=dtype)
    X = jnp.array([[0, 1], [1, 0]], dtype=dtype)
    Y = jnp.array([[0, -1j], [1j, 0]], dtype=dtype)
    Z = jnp.array([[1, 0], [0, -1]], dtype=dtype)

    if noise_type == "depolarizing":
        if not (0.0 <= p <= 1.0):
            raise ValueError("depolarizing: p must be in [0, 1].")
        return [
            jnp.sqrt(1.0 - p) * I,
            jnp.sqrt(p / 3.0) * X,
            jnp.sqrt(p / 3.0) * Y,
            jnp.sqrt(p / 3.0) * Z,
        ]

    elif noise_type == "bitflip":
        if not (0.0 <= p <= 1.0):
            raise ValueError("bitflip: p must be in [0, 1].")
        return [
            jnp.sqrt(1.0 - p) * I,
            jnp.sqrt(p) * X,
        ]

    elif noise_type == "phase_damp":
        if not (0.0 <= p <= 1.0):
            raise ValueError("phase_damp: p must be in [0, 1].")
        return [
            jnp.array([[1.0, 0.0], [0.0, jnp.sqrt(1.0 - p)]], dtype=dtype),
            jnp.array([[0.0, 0.0], [0.0, jnp.sqrt(p)]], dtype=dtype),
        ]

    elif noise_type == "ampl_damp":
        if not (0.0 <= p <= 1.0):
            raise ValueError("ampl_damp: p must be in [0, 1].")
        return [
            jnp.array([[1.0, 0.0], [0.0, jnp.sqrt(1.0 - p)]], dtype=dtype),
            jnp.array([[0.0, jnp.sqrt(p)], [0.0, 0.0]], dtype=dtype),
        ]

    elif noise_type == "gen_ampl_damp":
        if gamma is None:
            gamma = p
        if exc_prob is None:
            exc_prob = 0.5
        if not (0.0 <= gamma <= 1.0):
            raise ValueError("gen_ampl_damp: gamma must be in [0, 1].")
        if not (0.0 <= exc_prob <= 1.0):
            raise ValueError("gen_ampl_damp: exc_prob must be in [0, 1].")
        return [
            jnp.sqrt(exc_prob) * jnp.array([[1.0, 0.0], [0.0, jnp.sqrt(1.0 - gamma)]], dtype=dtype),
            jnp.sqrt(exc_prob) * jnp.array([[0.0, jnp.sqrt(gamma)], [0.0, 0.0]], dtype=dtype),
            jnp.sqrt(1.0 - exc_prob) * jnp.array([[jnp.sqrt(1.0 - gamma), 0.0], [0.0, 1.0]], dtype=dtype),
            jnp.sqrt(1.0 - exc_prob) * jnp.array([[0.0, 0.0], [jnp.sqrt(gamma), 0.0]], dtype=dtype),
        ]

    else:
        raise ValueError(f"Unknown noise_type: {noise_type!r}")


def make_noise_applier(
    noise_type: str,
    p: float,
    *,
    gamma: float | None = None,
    exc_prob: float | None = None,
):
    if p <= 0.0:
        def apply_noise(_wire):
            return None
        return apply_noise

    kraus_ops = build_noise_kraus(noise_type, p, gamma=gamma, exc_prob=exc_prob)

    def apply_noise(wire):
        qml.QubitChannel(kraus_ops, wires=wire)

    return apply_noise


# ---------------------------------------------------------------------------
# Circuit builders
# ---------------------------------------------------------------------------

def create_circuit(n_qubits: int, layers: int, p: float = 0.0, noise_type: str = "depolarizing"):
    params_per_layer = 3 * n_qubits
    dev = qml.device("default.mixed" if p > 0.0 else "default.qubit", wires=n_qubits)
    apply_noise = make_noise_applier(noise_type, p)

    def embedding(x, wires):
        for i, wire in enumerate(wires):
            qml.RY(x[i % len(x)], wires=wire)
            apply_noise(wire)
        for i, wire in enumerate(wires):
            qml.RZ(x[i % len(x)] ** 2, wires=wire)
            apply_noise(wire)

    def var_ansatz(theta, wires, rotations=(qml.RX, qml.RZ, qml.RX)):
        N = len(wires)
        wires = list(wires)
        for in_lay, rot in enumerate(rotations):
            angles = theta[in_lay * N: (in_lay + 1) * N]
            for i, angle in enumerate(angles):
                rot(angle, wires=wires[i])
                apply_noise(wires[i])
            for i in range(N - 1):
                qml.CNOT(wires=[wires[i], wires[i + 1]])
                apply_noise(wires[i])
                apply_noise(wires[i + 1])

    @qml.qnode(dev, interface="jax")
    def circuit(x, theta):
        for i in range(layers):
            embedding(x, wires=range(n_qubits))
            qml.Barrier(only_visual=True)
            var_ansatz(theta[i * params_per_layer: (i + 1) * params_per_layer], wires=range(n_qubits))
            qml.Barrier(only_visual=True)
        return qml.expval(qml.PauliZ(0))

    return circuit


def create_circuit_diabetes(n_qubits: int, layers: int, p: float = 0.0, noise_type: str = "depolarizing"):
    params_per_layer = 2 * n_qubits
    dev = qml.device("default.mixed" if p > 0.0 else "default.qubit", wires=n_qubits)
    apply_noise = make_noise_applier(noise_type, p)

    def embedding(x, wires):
        qml.RX(x[0], wires=wires[0])
        apply_noise(wires[0])
        qml.RX(x[1], wires=wires[2])
        apply_noise(wires[2])
        qml.Barrier(only_visual=True)

    def var_ansatz(theta, wires):
        N = len(wires)
        wires = list(wires)
        for i, wire in enumerate(wires):
            qml.RY(theta[i], wires=wire)
            apply_noise(wire)
        for i in range(N):
            qml.IsingXX(theta[N + i], wires=[i, (i + 1) % N])
            apply_noise(i)
            apply_noise((i + 1) % N)

    @qml.qnode(dev, interface="jax")
    def circuit(x, theta):
        for i in range(layers):
            embedding(x, wires=range(n_qubits))
            var_ansatz(theta[i * params_per_layer: (i + 1) * params_per_layer], wires=range(n_qubits))
        return qml.expval(qml.PauliZ(0) @ qml.PauliZ(1) @ qml.PauliZ(2) @ qml.PauliZ(3))

    return circuit


def create_circuit_diabetes_ry_last(n_qubits: int, layers: int, p: float = 0.0, noise_type: str = "depolarizing"):
    """paper_model_ry_last: same as paper_model but each layer applies
    IsingXX first, then RY.  This ensures the last trainable gates before
    measurement are RY, whose generator Y_i anticommutes with Z_i and
    therefore does NOT commute with the ZZZZ observable, giving non-zero
    gradients for all gate positions."""
    params_per_layer = 2 * n_qubits
    dev = qml.device("default.mixed" if p > 0.0 else "default.qubit", wires=n_qubits)
    apply_noise = make_noise_applier(noise_type, p)

    def embedding(x, wires):
        qml.RX(x[0], wires=wires[0])
        apply_noise(wires[0])
        qml.RX(x[1], wires=wires[2])
        apply_noise(wires[2])
        qml.Barrier(only_visual=True)

    def var_ansatz(theta, wires):
        N = len(wires)
        wires = list(wires)
        # IsingXX first (theta[0..N-1]), then RY (theta[N..2N-1])
        for i in range(N):
            qml.IsingXX(theta[i], wires=[i, (i + 1) % N])
            apply_noise(i)
            apply_noise((i + 1) % N)
        for i, wire in enumerate(wires):
            qml.RY(theta[N + i], wires=wire)
            apply_noise(wire)

    @qml.qnode(dev, interface="jax")
    def circuit(x, theta):
        for i in range(layers):
            embedding(x, wires=range(n_qubits))
            var_ansatz(theta[i * params_per_layer: (i + 1) * params_per_layer], wires=range(n_qubits))
        return qml.expval(qml.PauliZ(0) @ qml.PauliZ(1) @ qml.PauliZ(2) @ qml.PauliZ(3))

    return circuit


# ---------------------------------------------------------------------------
# Fast training core: merged metrics + lax.scan + vmap
# ---------------------------------------------------------------------------

def _make_train_all_seeds(predict_fn, optimizer, X_train, y_train, X_test, y_test, epochs):
    """
    Build a vmapped, scan-compiled training function.
    """
    has_test = (X_test is not None) and (y_test is not None)

    # -- single forward pass computes all six metrics ----------------------
    def _all_metrics(params):
        yp_tr = predict_fn(X_train, params)

        # MSE
        train_mse = jnp.mean((y_train - yp_tr) ** 2)

        # standard R²
        ss_res_tr = jnp.sum((y_train - yp_tr) ** 2)
        ss_tot_tr = jnp.sum((y_train - jnp.mean(y_train)) ** 2)
        train_r2 = jnp.where(ss_tot_tr > 0, 1.0 - ss_res_tr / ss_tot_tr, 0.0)

        # Pearson R²
        dy_tr  = y_train - jnp.mean(y_train)
        dyp_tr = yp_tr   - jnp.mean(yp_tr)
        num_tr   = jnp.sum(dy_tr * dyp_tr)
        denom_tr = jnp.sqrt(jnp.sum(dy_tr ** 2) * jnp.sum(dyp_tr ** 2))
        train_pr2 = jnp.where(denom_tr > 0, (num_tr / denom_tr) ** 2, 0.0)

        if has_test:
            yp_te = predict_fn(X_test, params)

            test_mse = jnp.mean((y_test - yp_te) ** 2)

            ss_res_te = jnp.sum((y_test - yp_te) ** 2)
            ss_tot_te = jnp.sum((y_test - jnp.mean(y_test)) ** 2)
            test_r2 = jnp.where(ss_tot_te > 0, 1.0 - ss_res_te / ss_tot_te, 0.0)

            dy_te  = y_test - jnp.mean(y_test)
            dyp_te = yp_te  - jnp.mean(yp_te)
            num_te   = jnp.sum(dy_te * dyp_te)
            denom_te = jnp.sqrt(jnp.sum(dy_te ** 2) * jnp.sum(dyp_te ** 2))
            test_pr2 = jnp.where(denom_te > 0, (num_te / denom_te) ** 2, 0.0)
        else:
            # fixed-shape nan placeholders so lax.scan output dtype is stable
            test_mse  = jnp.array(jnp.nan)
            test_r2   = jnp.array(jnp.nan)
            test_pr2  = jnp.array(jnp.nan)

        return train_mse, test_mse, train_r2, test_r2, train_pr2, test_pr2

    # -- one scan step: gradient update + metric evaluation ----------------
    def scan_step(carry, _):
        params, opt_state = carry
        # gradient is taken only w.r.t. train MSE
        _, grads = jax.value_and_grad(
            lambda th: jnp.mean((predict_fn(X_train, th) - y_train) ** 2)
        )(params)
        updates, new_opt_state = optimizer.update(grads, opt_state)
        new_params = optax.apply_updates(params, updates)
        metrics = _all_metrics(new_params)
        return (new_params, new_opt_state), metrics

    # -- full training for one seed ----------------------------------------
    def train_one_seed(initial_params):
        opt_state = optimizer.init(initial_params)
        (final_params, _), history = jax.lax.scan(
            scan_step, (initial_params, opt_state), None, length=epochs
        )
        return final_params, history

    # -- vmap over seeds: all seeds run in parallel ------------------------
    train_all_seeds = jax.jit(jax.vmap(train_one_seed))

    return train_all_seeds


# ---------------------------------------------------------------------------
# Dataset loader
# ---------------------------------------------------------------------------

def _load_dataset(dataset: str):
    if dataset == "sin":
        return make_sin_dataset(dataset_size=50, test_size=0.7)
    elif dataset == "sin2":
        return make_sin_dataset(dataset_size=20, test_size=0.25)
    elif dataset in ("diabetes", "diabetes2"):
        return make_diabetes_dataset(dataset)
    else:
        raise ValueError(f"Unknown dataset: {dataset!r}")


# ---------------------------------------------------------------------------
# Merge per-noise-level files into the standard combined dict format
# ---------------------------------------------------------------------------

def merge_results(data_folder: str, n_run: int) -> dict:
    """
    Scan all p_*/ subfolders under data_folder and assemble the standard
    combined dict {p: array} for each metric.

    This is the read path for plot.ipynb and inspect_opt_params.ipynb.
    Call this after all cluster jobs finish, or use it in place of loading
    the old combined .npy files.
    """
    _keys = [
        "train_loss", "test_loss",
        "train_r2", "test_r2",
        "train_pearson_r2", "test_pearson_r2",
        "opt_params",
    ]
    results = {k: {} for k in _keys}

    if not os.path.isdir(data_folder):
        return results

    for entry in sorted(os.listdir(data_folder)):
        if not entry.startswith("p_"):
            continue
        p_str = entry[2:]  # strip "p_"
        try:
            p = float(p_str)
        except ValueError:
            continue

        p_folder = os.path.join(data_folder, entry)
        for k in _keys:
            fpath = os.path.join(p_folder, f"{k}_{n_run}.npy")
            if os.path.isfile(fpath):
                results[k][p] = np.load(fpath, allow_pickle=True)

    return results


# ---------------------------------------------------------------------------
# Merge per-noise-level files into combined .npy files (one-time step)
# ---------------------------------------------------------------------------

def merge_and_save(data_folder: str, n_run: int) -> dict:
    """
    Read all p_*/ subfolders under data_folder and write the standard
    combined .npy files (one dict per metric, keyed by noise level p).
    """
    _keys = [
        "train_loss", "test_loss",
        "train_r2", "test_r2",
        "train_pearson_r2", "test_pearson_r2",
        "opt_params",
    ]

    results = merge_results(data_folder, n_run)

    n_found = len(results["opt_params"])
    if n_found == 0:
        print(f"  No p_*/ subfolders found in {data_folder} — nothing to merge.")
        return results

    os.makedirs(data_folder, exist_ok=True)
    for k in _keys:
        out_path = os.path.join(data_folder, f"{k}_{n_run}.npy")
        np.save(out_path, results[k])

    print(f"  Merged {n_found} noise levels → {data_folder}/{{metric}}_{n_run}.npy")
    return results


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_training(
    dataset: str,
    design: str,
    noise_type: str,
    noise_values: Sequence[float],
    layers: int,
    n_run: int = 10,
    epochs: int = 800,
    seed: int = 12345,
    data_root: str = "./data",
    learning_rate: float = 0.01,
    print_every: int = 50,   # >0 prints start/end per noise level; no per-epoch output
) -> dict:
    """
    Run (or resume) QNIR training for a grid of noise levels.
    """
    np.random.seed(seed)

    noise_values = np.unique(np.round(noise_values, 10))
    noise_values = np.sort(noise_values)

    data_folder = (
        f"{data_root}/regularization/{dataset}/{design}/{noise_type}/{layers}_layers"
    )

    # ------------------------------------------------------------------
    # Per-noise-level files — avoids race conditions when multiple jobs
    # write to the same (noise_type, layers) folder simultaneously.
    #
    # Each noise level p is stored in its own subfolder:
    #   {data_folder}/p_{p}/train_loss_{n_run}.npy  etc.
    #
    # The combined dict format (keyed by p) is assembled by merge_results().
    # ------------------------------------------------------------------
    _keys = [
        "train_loss", "test_loss",
        "train_r2", "test_r2",
        "train_pearson_r2", "test_pearson_r2",
        "opt_params",
    ]

    def _p_folder(p):
        return os.path.join(data_folder, f"p_{p:.10g}")

    def _is_complete(p):
        folder = _p_folder(p)
        return all(
            os.path.isfile(os.path.join(folder, f"{k}_{n_run}.npy"))
            for k in _keys
        )

    pending = [p for p in noise_values if not _is_complete(p)]

    if not pending:
        print("All noise levels already complete. Nothing to run.")
        return merge_results(data_folder, n_run)

    print(f"Noise levels to run: {pending}")

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------
    X_train, X_test, y_train, y_test = _load_dataset(dataset)

    # ------------------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------------------
    optimizer = optax.adam(learning_rate=learning_rate)

    # ------------------------------------------------------------------
    # Generate all initial params upfront (one key per seed)
    # shape: (n_run, n_params)
    # ------------------------------------------------------------------
    keys = jax.random.split(jax.random.PRNGKey(seed), n_run)

    # ------------------------------------------------------------------
    # Loop over pending noise levels
    # ------------------------------------------------------------------
    for p in pending:
        if print_every > 0:
            print(f"\n{'='*60}")
            print(f"noise_type={noise_type}  p={p:.6g}  layers={layers}  "
                  f"dataset={dataset}  design={design}")
            print(f"{'='*60}")

        # Build QNN
        if design == "2design":
            n_qubits = 5
            params_per_layer = 3 * n_qubits
            qnn_raw = create_circuit(n_qubits, layers, p=p, noise_type=noise_type)
        elif design == "paper_model":
            n_qubits = 4
            params_per_layer = 2 * n_qubits
            qnn_raw = create_circuit_diabetes(n_qubits, layers, p=p, noise_type=noise_type)
        elif design == "paper_model_ry_last":
            n_qubits = 4
            params_per_layer = 2 * n_qubits
            qnn_raw = create_circuit_diabetes_ry_last(n_qubits, layers, p=p, noise_type=noise_type)
        else:
            raise ValueError(f"Unknown design: {design!r}")

        n_params = layers * params_per_layer

        qnn_jit = jax.jit(qnn_raw)
        qnn_batched = jax.vmap(qnn_jit, (0, None))
        qnn = jax.jit(qnn_batched)

        def predict(X, theta):
            return jnp.array(qnn(X, theta)).T

        # initial params for all seeds: shape (n_run, n_params)
        all_initial_params = jax.vmap(
            lambda k: jax.random.normal(k, shape=(n_params,))
        )(keys)

        # build the compiled, vmapped trainer for this noise level
        train_all_seeds = _make_train_all_seeds(
            predict, optimizer, X_train, y_train, X_test, y_test, epochs
        )

        if print_every > 0:
            print("  Compiling and running all seeds... ", end="", flush=True)

        # single call runs all seeds in parallel
        # final_params: (n_run, n_params)
        # history:      tuple of 6 arrays each (n_run, epochs)
        final_params, history = train_all_seeds(all_initial_params)

        if print_every > 0:
            print("done.")
            # print final-epoch summary
            tr_mse  = float(jnp.mean(history[0][:, -1]))
            te_mse  = float(jnp.mean(history[1][:, -1]))
            tr_r2   = float(jnp.mean(history[2][:, -1]))
            te_r2   = float(jnp.mean(history[3][:, -1]))
            tr_pr2  = float(jnp.mean(history[4][:, -1]))
            te_pr2  = float(jnp.mean(history[5][:, -1]))
            print(f"  [final epoch mean over {n_run} seeds]")
            print(f"  MSE        train={tr_mse:.5f}  test={te_mse:.5f}")
            print(f"  std-R²     train={tr_r2:.4f}   test={te_r2:.4f}")
            print(f"  Pearson-R² train={tr_pr2:.4f}   test={te_pr2:.4f}")

        # unpack history tuple — each array is (n_run, epochs)
        (train_mse_hist, test_mse_hist,
         train_r2_hist, test_r2_hist,
         train_pr2_hist, test_pr2_hist) = history

        # save to per-noise-level subfolder — safe for concurrent jobs
        p_folder = _p_folder(p)
        os.makedirs(p_folder, 0o755, exist_ok=True)

        np.save(os.path.join(p_folder, f"train_loss_{n_run}.npy"),       np.array(train_mse_hist))
        np.save(os.path.join(p_folder, f"test_loss_{n_run}.npy"),        np.array(test_mse_hist))
        np.save(os.path.join(p_folder, f"train_r2_{n_run}.npy"),         np.array(train_r2_hist))
        np.save(os.path.join(p_folder, f"test_r2_{n_run}.npy"),          np.array(test_r2_hist))
        np.save(os.path.join(p_folder, f"train_pearson_r2_{n_run}.npy"), np.array(train_pr2_hist))
        np.save(os.path.join(p_folder, f"test_pearson_r2_{n_run}.npy"),  np.array(test_pr2_hist))
        np.save(os.path.join(p_folder, f"opt_params_{n_run}.npy"),       np.array(final_params))

        if print_every > 0:
            print(f"  Saved to {p_folder}")

    return merge_results(data_folder, n_run)
