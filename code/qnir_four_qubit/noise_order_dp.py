"""Exact noise-order surrogate effective complexity for Figure 4.

The code propagates conditional noise-order density matrices with dynamic
programming; it never enumerates the C(g,m) trajectories.  For every trained
checkpoint it computes J_m on the 40 training samples and then

    A = sum_m p_m J_m.T J_m
    J_bar = sum_m p_m J_m
    d_eff = Tr[J_bar (A + epsilon I)^(-1) J_bar.T].

Depolarizing and bit-flip have physical Bernoulli event maps.  Phase and
amplitude damping are represented by the exact affine identity/event split
E_beta = (1-beta) I + beta N_beta.  N_beta is a linear residual map and need
not be a physical channel by itself; the weighted sum is exactly the original
channel.  This preserves the paper's binomial sector weights for all channels.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tqdm.auto import tqdm


RELEASE_ROOT = Path(__file__).resolve().parents[2]


REAL = torch.float64
COMPLEX = torch.complex128
DEVICE = torch.device("cpu")
torch.set_default_dtype(REAL)

N_QUBITS = 4
LAYERS = 9
PARAMS_PER_LAYER = 2 * N_QUBITS
Q = PARAMS_PER_LAYER * LAYERS
G = (2 + 2 * N_QUBITS + N_QUBITS) * LAYERS
N_RUN = 10

NOISE_TYPES = ["depolarizing", "ampl_damp", "phase_damp", "bitflip"]
LABELS = {
    "depolarizing": "Depolarizing",
    "ampl_damp": "Amplitude damping",
    "phase_damp": "Phase damping",
    "bitflip": "Bit flip",
}
COLORS = {
    "depolarizing": "#0072B2",
    "ampl_damp": "#D55E00",
    "phase_damp": "#009E73",
    "bitflip": "#CC79A7",
}
DEFAULT_BETAS = {
    "depolarizing": [0.0, 0.0001],
    "ampl_damp": [0.0, 0.0005],
    "phase_damp": [0.0, 0.0001, 0.008, 0.01],
    "bitflip": [0.0, 0.0005, 0.003],
}


def diabetes_train_data() -> tuple[np.ndarray, np.ndarray]:
    X, y = load_diabetes(return_X_y=True)
    X = X[:, [2, 8]]
    np.random.seed(123)
    drop_items = np.random.choice(range(442), 2)
    X = np.delete(X, drop_items, axis=0)
    y = np.delete(y, drop_items)
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=400 / 440, random_state=52, shuffle=True
    )
    X_train = MinMaxScaler(feature_range=(0.0, np.pi)).fit_transform(X_train)
    y_min, y_max = float(y_train.min()), float(y_train.max())
    y_train = 2.0 * (y_train - y_min) / (y_max - y_min) - 1.0
    return X_train, y_train


def kron_all(parts: list[torch.Tensor]) -> torch.Tensor:
    out = parts[0]
    for part in parts[1:]:
        out = torch.kron(out, part)
    return out


I2 = torch.eye(2, dtype=COMPLEX, device=DEVICE)
X2 = torch.tensor([[0, 1], [1, 0]], dtype=COMPLEX, device=DEVICE)
Y2 = torch.tensor([[0, -1j], [1j, 0]], dtype=COMPLEX, device=DEVICE)
Z2 = torch.tensor([[1, 0], [0, -1]], dtype=COMPLEX, device=DEVICE)
OBS = kron_all([Z2, Z2, Z2, Z2])


def one_wire(op: torch.Tensor, wire: int) -> torch.Tensor:
    return kron_all([op if w == wire else I2 for w in range(N_QUBITS)])


PAULI_FULL = {
    wire: tuple(one_wire(op, wire) for op in (X2, Y2, Z2))
    for wire in range(N_QUBITS)
}


def rx(angle: torch.Tensor) -> torch.Tensor:
    a = angle.to(COMPLEX) / 2
    return torch.cos(a) * I2 - 1j * torch.sin(a) * X2


def ry(angle: torch.Tensor) -> torch.Tensor:
    a = angle.to(COMPLEX) / 2
    return torch.cos(a) * I2 - 1j * torch.sin(a) * Y2


def ising_xx(angle: torch.Tensor, wire_a: int, wire_b: int) -> torch.Tensor:
    a = angle.to(COMPLEX) / 2
    xx = one_wire(X2, wire_a) @ one_wire(X2, wire_b)
    return torch.cos(a) * torch.eye(2**N_QUBITS, dtype=COMPLEX) - 1j * torch.sin(a) * xx


def conjugate(rhos: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
    if op.ndim == 2:
        return op @ rhos @ op.conj().T
    if op.ndim == 3:
        # op: [n, d, d], rhos: [m, n, d, d]
        return torch.einsum("nij,mnjk,nlk->mnil", op, rhos, op.conj())
    raise ValueError(f"Unexpected operator shape: {op.shape}")


def rotation_full(angle: torch.Tensor, pauli_full: torch.Tensor) -> torch.Tensor:
    """Full-system exp(-i angle P/2), supporting a batch of angles."""
    a = angle.to(COMPLEX) / 2
    identity = torch.eye(2**N_QUBITS, dtype=COMPLEX)
    if a.ndim == 0:
        return torch.cos(a) * identity - 1j * torch.sin(a) * pauli_full
    return torch.cos(a)[:, None, None] * identity - 1j * torch.sin(a)[:, None, None] * pauli_full


def physical_channel(rhos: torch.Tensor, noise: str, beta: float, wire: int) -> torch.Tensor:
    if noise == "depolarizing":
        return (1.0 - beta) * rhos + beta * sum(
            conjugate(rhos, p) for p in PAULI_FULL[wire]
        ) / 3.0
    if noise == "bitflip":
        return (1.0 - beta) * rhos + beta * conjugate(rhos, PAULI_FULL[wire][0])

    b = torch.as_tensor(beta, dtype=REAL)
    root = torch.sqrt(1.0 - b)
    if noise == "phase_damp":
        k0 = torch.diag(torch.stack([torch.ones_like(root), root])).to(COMPLEX)
        k1 = torch.diag(torch.stack([torch.zeros_like(root), torch.sqrt(b)])).to(COMPLEX)
    elif noise == "ampl_damp":
        k0 = torch.diag(torch.stack([torch.ones_like(root), root])).to(COMPLEX)
        k1 = torch.stack(
            [torch.stack([torch.zeros_like(root), torch.sqrt(b)]), torch.zeros(2, dtype=REAL)]
        ).to(COMPLEX)
    else:
        raise ValueError(noise)
    k0f, k1f = one_wire(k0, wire), one_wire(k1, wire)
    return conjugate(rhos, k0f) + conjugate(rhos, k1f)


def event_map(rhos: torch.Tensor, noise: str, beta: float, wire: int) -> torch.Tensor:
    if noise == "depolarizing":
        return sum(conjugate(rhos, p) for p in PAULI_FULL[wire]) / 3.0
    if noise == "bitflip":
        return conjugate(rhos, PAULI_FULL[wire][0])
    if beta <= 0:
        raise ValueError("Residual event map is not needed at beta=0")
    # Exact algebraic split E_beta = (1-beta) I + beta N_beta.
    return (physical_channel(rhos, noise, beta, wire) - (1.0 - beta) * rhos) / beta


def apply_noise_location(
    sectors: torch.Tensor,
    noise: str,
    beta: float,
    wire: int,
    location: int,
    max_order: int,
) -> torch.Tensor:
    """Advance conditional sector averages through one noise location."""
    new_max = min(location, max_order)
    new: list[torch.Tensor] = []
    zero = torch.zeros_like(sectors[0])
    for m in range(new_max + 1):
        keep = sectors[m] if m < sectors.shape[0] else zero
        if m == 0:
            new.append(keep)
            continue
        occurred = event_map(sectors[m - 1], noise, beta, wire)
        # Conditional average over all C(location,m) position subsets.
        new.append(((location - m) / location) * keep + (m / location) * occurred)
    return torch.stack(new)


def binomial_probs(beta: float, max_order: int) -> torch.Tensor:
    probs = [math.comb(G, m) * beta**m * (1.0 - beta) ** (G - m) for m in range(max_order + 1)]
    return torch.tensor(probs, dtype=REAL)


def choose_max_order(beta: float, tail_tol: float, hard_cap: int | None) -> tuple[int, float]:
    if beta <= 0:
        return 0, 1.0
    cumulative = 0.0
    selected = G
    for m in range(G + 1):
        cumulative += math.comb(G, m) * beta**m * (1.0 - beta) ** (G - m)
        if cumulative >= 1.0 - tail_tol:
            selected = m
            break
    if hard_cap is not None:
        selected = min(selected, hard_cap)
        cumulative = sum(
            math.comb(G, m) * beta**m * (1.0 - beta) ** (G - m)
            for m in range(selected + 1)
        )
    return selected, cumulative


def sector_predictions(x: torch.Tensor, theta: torch.Tensor, noise: str, beta: float, max_order: int) -> torch.Tensor:
    single_input = x.ndim == 1
    if single_input:
        x = x.unsqueeze(0)
    n_inputs = x.shape[0]
    zero = torch.zeros(2**N_QUBITS, dtype=COMPLEX)
    zero[0] = 1.0
    rho0 = torch.outer(zero, zero.conj()).expand(n_inputs, -1, -1)
    sectors = rho0.unsqueeze(0)
    location = 0

    def gate_then_noise(rhos: torch.Tensor, op: torch.Tensor, wire: int) -> torch.Tensor:
        nonlocal location
        rhos = conjugate(rhos, op)
        location += 1
        if beta <= 0:
            return rhos[:1]
        return apply_noise_location(rhos, noise, beta, wire, location, max_order)

    for layer in range(LAYERS):
        sectors = gate_then_noise(sectors, rotation_full(x[:, 0], PAULI_FULL[0][0]), 0)
        sectors = gate_then_noise(sectors, rotation_full(x[:, 1], PAULI_FULL[2][0]), 2)
        block = theta[layer * PARAMS_PER_LAYER : (layer + 1) * PARAMS_PER_LAYER]
        for wire in range(N_QUBITS):
            op = ising_xx(block[wire], wire, (wire + 1) % N_QUBITS)
            sectors = conjugate(sectors, op)
            for noisy_wire in (wire, (wire + 1) % N_QUBITS):
                location += 1
                if beta > 0:
                    sectors = apply_noise_location(sectors, noise, beta, noisy_wire, location, max_order)
        for wire in range(N_QUBITS):
            sectors = gate_then_noise(sectors, one_wire(ry(block[N_QUBITS + wire]), wire), wire)
    assert location == G, (location, G)
    result = torch.einsum("ij,mnji->mn", OBS, sectors).real
    return result[:, 0] if single_input else result


def sector_predictions_and_jacobian(
    x: torch.Tensor, theta: torch.Tensor, noise: str, beta: float, max_order: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact forward-mode propagation of all q parameter tangents for one input."""
    zero = torch.zeros(2**N_QUBITS, dtype=COMPLEX)
    zero[0] = 1.0
    sectors = torch.outer(zero, zero.conj()).unsqueeze(0)
    tangents = torch.zeros((1, Q, 2**N_QUBITS, 2**N_QUBITS), dtype=COMPLEX)
    location = 0

    def apply_gate(op: torch.Tensor, parameter: int | None = None, generator: torch.Tensor | None = None):
        nonlocal sectors, tangents
        old = sectors
        sectors = conjugate(old, op)
        tangents = conjugate(tangents, op)
        if parameter is not None:
            d_op = (-0.5j) * generator @ op
            tangents[:, parameter] += d_op @ old @ op.conj().T + op @ old @ d_op.conj().T

    def apply_location(wire: int):
        nonlocal sectors, tangents, location
        location += 1
        if beta <= 0:
            sectors = sectors[:1]
            tangents = tangents[:1]
            return
        sectors = apply_noise_location(sectors, noise, beta, wire, location, max_order)
        tangents = apply_noise_location(tangents, noise, beta, wire, location, max_order)

    for layer in range(LAYERS):
        apply_gate(rotation_full(x[0], PAULI_FULL[0][0])); apply_location(0)
        apply_gate(rotation_full(x[1], PAULI_FULL[2][0])); apply_location(2)
        block_start = layer * PARAMS_PER_LAYER
        for wire in range(N_QUBITS):
            parameter = block_start + wire
            generator = one_wire(X2, wire) @ one_wire(X2, (wire + 1) % N_QUBITS)
            apply_gate(ising_xx(theta[parameter], wire, (wire + 1) % N_QUBITS), parameter, generator)
            apply_location(wire); apply_location((wire + 1) % N_QUBITS)
        for wire in range(N_QUBITS):
            parameter = block_start + N_QUBITS + wire
            generator = PAULI_FULL[wire][1]
            apply_gate(one_wire(ry(theta[parameter]), wire), parameter, generator)
            apply_location(wire)
    assert location == G
    predictions = torch.einsum("ij,mji->m", OBS, sectors).real
    jacobian = torch.einsum("ij,mqji->mq", OBS, tangents).real
    return predictions, jacobian


def checkpoint_path(root: Path, noise: str, beta: float) -> Path:
    return (
        root / "checkpoints" / "four_qubit" / noise / f"beta_{beta:g}"
        / f"opt_params_{N_RUN}.npy"
    )


def available_betas(root: Path, noise: str) -> list[float]:
    layer_root = (
        root / "checkpoints" / "four_qubit" / noise
    )
    values = []
    for folder in layer_root.glob("beta_*"):
        try:
            beta = float(folder.name.removeprefix("beta_"))
        except ValueError:
            continue
        if (folder / f"opt_params_{N_RUN}.npy").exists():
            values.append(beta)
    return sorted(set(values))


def compute_jacobians(
    theta_np: np.ndarray,
    X_train: np.ndarray,
    noise: str,
    beta: float,
    max_order: int,
    progress: bool,
) -> np.ndarray:
    theta = torch.tensor(theta_np, dtype=REAL)
    all_j = []
    iterator = tqdm(X_train, desc=f"{noise} beta={beta:g} samples", leave=False, disable=not progress)
    for x_np in iterator:
        x = torch.as_tensor(x_np, dtype=REAL)
        _, jac = sector_predictions_and_jacobian(x, theta, noise, beta, max_order)
        all_j.append(jac.cpu().numpy())
    return np.transpose(np.stack(all_j), (1, 0, 2))


def surrogate_deff(jacobians: np.ndarray, beta: float, ridge: float = 1e-4) -> tuple[float, float]:
    p = binomial_probs(beta, jacobians.shape[0] - 1).numpy()
    coverage = float(p.sum())
    # Do not renormalize silently: truncated tail stays visible in coverage.
    J_bar = np.einsum("m,mnq->nq", p, jacobians)
    n_samples = jacobians.shape[1]
    A = np.einsum("m,mnq,mnr->qr", p, jacobians, jacobians) / n_samples
    B = (J_bar.T @ J_bar) / n_samples
    A_used = A + ridge * np.eye(A.shape[0])
    try:
        d_eff = float(np.trace(np.linalg.solve(A_used, B)))
    except np.linalg.LinAlgError:
        d_eff = float(np.trace(np.linalg.pinv(A_used, rcond=1e-10, hermitian=True) @ B))
    return d_eff, coverage


def run(args: argparse.Namespace) -> pd.DataFrame:
    root = Path(args.root).resolve()
    results_root = (
        Path(args.results_root).resolve()
        if args.results_root is not None
        else root / "results"
    )
    output_name = "four_qubit_surrogate_smoke" if args.smoke else "four_qubit_surrogate"
    out = results_root / output_name
    cache = out / "jacobians"
    figures = out / "figures"
    tables = out / "tables"
    for folder in (cache, figures, tables):
        folder.mkdir(parents=True, exist_ok=True)

    X_train, _ = diabetes_train_data()
    if args.smoke:
        X_train = X_train[:1]
    rows = []
    selected_noises = NOISE_TYPES if args.noise == "all" else [args.noise]
    beta_grid = {
        noise: (
            [float(args.beta)]
            if args.beta is not None
            else available_betas(root, noise)
            if args.all_betas
            else DEFAULT_BETAS[noise]
        )
        for noise in selected_noises
    }
    jobs = [(noise, beta) for noise in selected_noises for beta in beta_grid[noise]]
    print("beta points:", {noise: len(beta_grid[noise]) for noise in selected_noises})
    for noise, beta in tqdm(jobs, desc="noise/beta jobs", disable=not args.progress):
        max_order, expected_coverage = choose_max_order(beta, args.tail_tol, args.max_order)
        ckpt = checkpoint_path(root, noise, beta)
        if not ckpt.exists():
            print(f"SKIP missing checkpoint: {ckpt}")
            continue
        theta = np.asarray(np.load(ckpt, allow_pickle=True))[args.run_idx]
        cache_path = cache / f"{noise}_p{beta:g}_run{args.run_idx}_m{max_order}_n{len(X_train)}.npz"
        started = time.time()
        if cache_path.exists() and not args.overwrite:
            J_m = np.load(cache_path)["J_m"]
            source = "cache"
        else:
            J_m = compute_jacobians(theta, X_train, noise, beta, max_order, args.progress)
            np.savez_compressed(cache_path, J_m=J_m, beta=beta, max_order=max_order)
            source = "computed"
        d_eff, coverage = surrogate_deff(J_m, beta, args.ridge)
        s2 = float(np.sum(binomial_probs(beta, G).numpy() ** 2))
        elapsed = time.time() - started
        row = {
            "noise_type": noise,
            "beta": beta,
            "run_idx": args.run_idx,
            "q": Q,
            "g": G,
            "max_order": max_order,
            "probability_coverage": coverage,
            "expected_coverage": expected_coverage,
            "n_train": len(X_train),
            "ridge": args.ridge,
            "d_eff_surrogate": d_eff,
            "s2": s2,
            "elapsed_seconds": elapsed,
            "source": source,
            "cache": str(cache_path),
        }
        rows.append(row)
        print(
            f"{noise:13s} beta={beta:g} m=0..{max_order} "
            f"coverage={coverage:.8f} d_eff={d_eff:.6g} {source} {elapsed:.1f}s"
        )

    df = pd.DataFrame(rows).sort_values(["noise_type", "beta"])
    if df.empty:
        raise RuntimeError("No checkpoints were found")
    baselines = (
        df[df.beta == 0]
        .set_index("noise_type")["d_eff_surrogate"]
        .to_dict()
    )
    df["d_eff_normalized"] = [
        r.d_eff_surrogate / baselines[r.noise_type]
        if r.noise_type in baselines
        else np.nan
        for r in df.itertuples()
    ]
    beta_suffix = "" if args.beta is None else f"_beta{float(args.beta):g}"
    noise_suffix = "all" if args.noise == "all" else args.noise
    table_path = tables / (
        f"figure4_surrogate_deff_{noise_suffix}_run{args.run_idx}{beta_suffix}.csv"
    )
    df.to_csv(table_path, index=False)
    with open(
        tables / f"run_config_{noise_suffix}_run{args.run_idx}{beta_suffix}.json", "w"
    ) as f:
        json.dump(
            {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            f,
            indent=2,
        )

    if args.beta is not None:
        print(f"Saved table: {table_path}")
        return df

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    fig.subplots_adjust(wspace=0.30)
    for noise in selected_noises:
        group = df[df.noise_type == noise].sort_values("beta")
        axes[0].plot(group.beta, group.d_eff_surrogate, "o-", color=COLORS[noise], label=LABELS[noise])
        axes[1].scatter(group.s2, group.d_eff_normalized, s=48, color=COLORS[noise], label=LABELS[noise])
    axes[0].set_xscale("symlog", linthresh=1e-4)
    axes[0].set_xlabel(r"noise rate $\beta$")
    axes[0].set_ylabel(r"surrogate $d_{\mathrm{eff}}(\beta)$")
    line = np.linspace(0, 1, 300)
    axes[1].plot(line, line, "--", color="0.25", label=r"$y=s_2$")
    axes[1].set_xlabel(r"noise-order purity $s_2(\beta,126)$")
    axes[1].set_ylabel(r"$d_{\mathrm{eff}}(\beta)/d_{\mathrm{eff}}(0)$")
    axes[1].set_xlim(-0.03, 1.03)
    for ax, letter in zip(axes, ("(a)", "(b)")):
        ax.grid(True, alpha=0.23)
        ax.text(0.02, 0.96, letter, transform=ax.transAxes, va="top", fontweight="bold", fontsize=16)
        ax.legend(frameon=True, fontsize=8)
    fig.savefig(figures / "figure4_surrogate_deff_exact.png", dpi=300, bbox_inches="tight")
    fig.savefig(figures / "figure4_surrogate_deff_exact.pdf", bbox_inches="tight")
    print(f"Saved table: {table_path}")
    print(f"Saved figure: {figures / 'figure4_surrogate_deff_exact.png'}")
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(RELEASE_ROOT))
    parser.add_argument(
        "--results-root",
        type=Path,
        help="Output root; defaults to <root>/results.",
    )
    parser.add_argument("--run-idx", type=int, default=0)
    parser.add_argument(
        "--beta",
        type=float,
        help="Run one noise rate. This is used by the checkpoint array driver.",
    )
    parser.add_argument(
        "--ridge",
        type=float,
        default=1e-4,
        help="Soft spectral-counting threshold epsilon (paper value: 1e-4).",
    )
    parser.add_argument("--tail-tol", type=float, default=1e-8)
    parser.add_argument("--exact", action="store_true", help="Retain all m=0..g sectors (can be very expensive)")
    parser.add_argument("--max-order", type=int, default=None, help="Optional approximation cap; omitted means probability-tail selection only")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--all-betas", action="store_true", help="Discover and run every trained beta checkpoint for all four channels")
    parser.add_argument("--noise", choices=["all", *NOISE_TYPES], default="all")
    parser.add_argument("--no-progress", dest="progress", action="store_false")
    parser.add_argument("--smoke", action="store_true", help="Use one training sample for a quick integration test")
    parser.set_defaults(progress=True)
    args = parser.parse_args()
    if args.exact:
        args.tail_tol = 0.0
        args.max_order = None
    return args


if __name__ == "__main__":
    run(parse_args())
