"""
train_pipeline_gaussian.py
==========================
Gaussian-perturbation training pipeline for QNIR experiments.
"""

from __future__ import annotations

import os
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .training import _load_dataset
from .training import (
    create_circuit,
    create_circuit_diabetes,
    create_circuit_diabetes_ry_last,
)

jax.config.update("jax_enable_x64", True)

_KEYS = ["train_loss", "test_loss", "train_r2", "test_r2",
         "train_pearson_r2", "test_pearson_r2", "opt_params"]


# ---------------------------------------------------------------------------
# Path helpers  (same naming convention as quantized pipeline)
# ---------------------------------------------------------------------------

def _k_folder_name(k_dg: int | float | None) -> str:
    if k_dg is None:
        return "k_full"
    if isinstance(k_dg, float):
        return "k" + f"{k_dg}".replace(".", "p")
    return f"k{k_dg}"


def _base_folder(data_root: str, dataset: str, design: str,
                 noise_type: str, layers: int) -> str:
    return f"{data_root}/gaussian/{dataset}/{design}/{noise_type}/{layers}_layers"


def _k_dir(base: str, k_dg: int | float | None) -> str:
    return os.path.join(base, _k_folder_name(k_dg))


def _p_dir(k_dir: str, p: float) -> str:
    return os.path.join(k_dir, f"p_{p:.10g}")


def _is_complete(k_dir: str, p: float, n_run: int) -> bool:
    folder = _p_dir(k_dir, p)
    return all(
        os.path.isfile(os.path.join(folder, f"{metric}_{n_run}.npy"))
        for metric in _KEYS
    )


# ---------------------------------------------------------------------------
# Gaussian-perturbed training core
# ---------------------------------------------------------------------------

def _make_train_all_seeds_gaussian(
    predict_fn,
    optimizer,
    X_train,
    y_train,
    X_test,
    y_test,
    epochs: int,
    k_dg: int | float | None,
):
    """
    Build a vmapped, scan-compiled training function with Gaussian parameter
    perturbation.
    """
    has_test = (X_test is not None) and (y_test is not None)

    def _all_metrics(params):
        yp_tr = predict_fn(X_train, params)

        train_mse = jnp.mean((y_train - yp_tr) ** 2)
        ss_res_tr = jnp.sum((y_train - yp_tr) ** 2)
        ss_tot_tr = jnp.sum((y_train - jnp.mean(y_train)) ** 2)
        train_r2  = jnp.where(ss_tot_tr > 0, 1.0 - ss_res_tr / ss_tot_tr, 0.0)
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
            test_r2   = jnp.where(ss_tot_te > 0, 1.0 - ss_res_te / ss_tot_te, 0.0)
            dy_te  = y_test - jnp.mean(y_test)
            dyp_te = yp_te  - jnp.mean(yp_te)
            num_te   = jnp.sum(dy_te * dyp_te)
            denom_te = jnp.sqrt(jnp.sum(dy_te ** 2) * jnp.sum(dyp_te ** 2))
            test_pr2 = jnp.where(denom_te > 0, (num_te / denom_te) ** 2, 0.0)
        else:
            test_mse = jnp.array(jnp.nan)
            test_r2  = jnp.array(jnp.nan)
            test_pr2 = jnp.array(jnp.nan)

        return train_mse, test_mse, train_r2, test_r2, train_pr2, test_pr2

    # k_dg is Python-static: the if/else resolves at definition time so JAX
    # only ever traces one branch per compiled function.
    if k_dg is None:
        def scan_step(carry, _):
            params, opt_state, key = carry
            _, grads = jax.value_and_grad(
                lambda th: jnp.mean((predict_fn(X_train, th) - y_train) ** 2)
            )(params)
            updates, new_opt_state = optimizer.update(grads, opt_state)
            new_params = optax.apply_updates(params, updates)
            metrics = _all_metrics(new_params)
            return (new_params, new_opt_state, key), metrics
    else:
        # epsilon = 2^{-k_dg}: same scale as the quantization grid spacing at k_dg bits.
        _epsilon = float(2 ** (-k_dg))

        def scan_step(carry, _):
            params, opt_state, key = carry
            _, grads = jax.value_and_grad(
                lambda th: jnp.mean((predict_fn(X_train, th) - y_train) ** 2)
            )(params)
            updates, new_opt_state = optimizer.update(grads, opt_state)
            theta_clean = optax.apply_updates(params, updates)
            key, subkey = jax.random.split(key)
            new_params = theta_clean + _epsilon * jax.random.normal(subkey, theta_clean.shape)
            metrics = _all_metrics(new_params)
            return (new_params, new_opt_state, key), metrics

    def train_one_seed(initial_params, noise_key):
        opt_state = optimizer.init(initial_params)
        (final_params, _, _), history = jax.lax.scan(
            scan_step, (initial_params, opt_state, noise_key), None, length=epochs
        )
        return final_params, history

    return jax.jit(jax.vmap(train_one_seed))


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_gaussian_training(
    dataset: str,
    design: str,
    noise_type: str,
    noise_values: Sequence[float],
    k_dg_values: Sequence[int | float | None],
    layers: int,
    n_run: int = 10,
    epochs: int = 800,
    seed: int = 12345,
    data_root: str = "./data",
    learning_rate: float = 0.01,
    print_every: int = 1,
) -> dict:
    """
    Sweep k_dg x noise_level, training a Gaussian-perturbed QNN for each pair.
    """
    np.random.seed(seed)
    noise_values = list(np.unique(np.round(noise_values, 10)))
    noise_values.sort()

    base = _base_folder(data_root, dataset, design, noise_type, layers)
    optimizer = optax.adam(learning_rate=learning_rate)
    X_train, X_test, y_train, y_test = _load_dataset(dataset)

    if design == "2design":
        n_qubits, params_per_layer = 5, 15
        _build_circuit = create_circuit
    elif design == "paper_model":
        n_qubits, params_per_layer = 4, 8
        _build_circuit = create_circuit_diabetes
    elif design == "paper_model_ry_last":
        n_qubits, params_per_layer = 4, 8
        _build_circuit = create_circuit_diabetes_ry_last
    else:
        raise ValueError(f"Unknown design: {design!r}")

    n_params = layers * params_per_layer

    # Same initial params as quantized pipeline (PRNGKey(seed)) for fair comparison.
    param_keys = jax.random.split(jax.random.PRNGKey(seed), n_run)
    all_initial_params = jax.vmap(
        lambda k: jax.random.normal(k, shape=(n_params,))
    )(param_keys)

    # Independent noise key stream — does not affect initial params.
    noise_keys = jax.random.split(jax.random.PRNGKey(seed + 1), n_run)

    for k_dg in k_dg_values:
        k_dir = _k_dir(base, k_dg)
        pending = [p for p in noise_values if not _is_complete(k_dir, p, n_run)]

        if not pending:
            if print_every > 0:
                print(f"k_dg={_k_folder_name(k_dg)}: all noise levels complete, skipping.")
            continue

        if print_every > 0:
            eps_str = f"2^{{-{k_dg}}} = {float(2**(-k_dg)):.6g}" if k_dg is not None else "N/A"
            print(f"\n{'#' * 65}")
            print(f"k_dg = {_k_folder_name(k_dg)}  (epsilon = {eps_str})")
            print(f"({len(pending)} / {len(noise_values)} noise levels pending)")
            print(f"{'#' * 65}")

        for p in pending:
            if print_every > 0:
                print(f"\n  {'=' * 60}")
                print(f"  k_dg={_k_folder_name(k_dg)}  p={p:.6g}  "
                      f"noise={noise_type}  layers={layers}  "
                      f"dataset={dataset}  design={design}")
                print(f"  {'=' * 60}")

            qnn_raw = _build_circuit(n_qubits, layers, p=p, noise_type=noise_type)
            qnn = jax.jit(jax.vmap(jax.jit(qnn_raw), (0, None)))

            def predict(X, theta, _qnn=qnn):
                return jnp.array(_qnn(X, theta)).T

            train_all_seeds = _make_train_all_seeds_gaussian(
                predict, optimizer, X_train, y_train, X_test, y_test, epochs, k_dg
            )

            if print_every > 0:
                print("  Compiling and running all seeds... ", end="", flush=True)

            final_params, history = train_all_seeds(all_initial_params, noise_keys)

            if print_every > 0:
                print("done.")
                tr_mse = float(jnp.mean(history[0][:, -1]))
                te_mse = float(jnp.mean(history[1][:, -1]))
                tr_r2  = float(jnp.mean(history[2][:, -1]))
                te_r2  = float(jnp.mean(history[3][:, -1]))
                tr_pr2 = float(jnp.mean(history[4][:, -1]))
                te_pr2 = float(jnp.mean(history[5][:, -1]))
                print(f"  [final epoch, mean over {n_run} seeds]")
                print(f"  MSE        train={tr_mse:.5f}  test={te_mse:.5f}")
                print(f"  std-R2     train={tr_r2:.4f}   test={te_r2:.4f}")
                print(f"  Pearson-R2 train={tr_pr2:.4f}   test={te_pr2:.4f}")

            (train_mse_h, test_mse_h,
             train_r2_h, test_r2_h,
             train_pr2_h, test_pr2_h) = history

            p_folder = _p_dir(k_dir, p)
            os.makedirs(p_folder, 0o755, exist_ok=True)

            np.save(os.path.join(p_folder, f"train_loss_{n_run}.npy"),       np.array(train_mse_h))
            np.save(os.path.join(p_folder, f"test_loss_{n_run}.npy"),        np.array(test_mse_h))
            np.save(os.path.join(p_folder, f"train_r2_{n_run}.npy"),         np.array(train_r2_h))
            np.save(os.path.join(p_folder, f"test_r2_{n_run}.npy"),          np.array(test_r2_h))
            np.save(os.path.join(p_folder, f"train_pearson_r2_{n_run}.npy"), np.array(train_pr2_h))
            np.save(os.path.join(p_folder, f"test_pearson_r2_{n_run}.npy"),  np.array(test_pr2_h))
            np.save(os.path.join(p_folder, f"opt_params_{n_run}.npy"),       np.array(final_params))

            if print_every > 0:
                print(f"  Saved -> {p_folder}")

    return load_gaussian_results(base, k_dg_values, noise_values, n_run)


# ---------------------------------------------------------------------------
# Load results from disk
# ---------------------------------------------------------------------------

def load_gaussian_results(
    base_folder: str,
    k_dg_values: Sequence[int | float | None],
    noise_values: Sequence[float],
    n_run: int,
) -> dict:
    """
    Load all saved Gaussian-perturbation results into a nested dict.

    """
    results: dict = {}
    for k_dg in k_dg_values:
        k_dir = _k_dir(base_folder, k_dg)
        results[k_dg] = {}
        for p in noise_values:
            p_folder = _p_dir(k_dir, p)
            entry: dict = {}
            for metric in _KEYS:
                fpath = os.path.join(p_folder, f"{metric}_{n_run}.npy")
                if os.path.isfile(fpath):
                    entry[metric] = np.load(fpath, allow_pickle=True)
            if entry:
                results[k_dg][p] = entry
    return results


# ---------------------------------------------------------------------------
# Build 2D heatmap arrays  (identical API to quantized pipeline)
# ---------------------------------------------------------------------------

def build_heatmap_arrays(
    results: dict,
    k_dg_values: Sequence[int | float | None],
    noise_values: Sequence[float],
    *,
    metric: str = "test_loss",
    epoch: int = -1,
    agg: str = "mean",
) -> np.ndarray:
    """
    Extract a 2D numpy array for heatmap plotting.
    """
    agg_fn = np.mean if agg == "mean" else np.median
    arr = np.full((len(k_dg_values), len(noise_values)), np.nan)
    for i, k in enumerate(k_dg_values):
        for j, p in enumerate(noise_values):
            try:
                data = results[k][p][metric]
                arr[i, j] = float(agg_fn(data[:, epoch]))
            except (KeyError, IndexError, TypeError):
                pass
    return arr
