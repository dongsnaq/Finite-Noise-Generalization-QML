"""Molecular QGNN model used in the QM9-HA8 and PCQM4Mv2-HA9 studies.

The circuit size follows the molecular graph (eight or nine qubits in the
reported experiments). Physical noise is inserted after each elementary gate,
and the final computational-basis probabilities feed a trainable readout.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset
import pennylane as qml
import numpy as np
import pandas as pd
from rdkit import Chem
import json

#=====================================
# DATA LOADING
#=====================================

class MolecularDataset(Dataset):
    def __init__(self, data_list):
        self.data = data_list
        self.samples = []
        self.targets = []
        self.mol_ids = []

        for item in data_list:
            if 'graph' in item:
                self.samples.append(item['graph'])
                self.targets.append(item['target'])
                self.mol_ids.append(item.get('mol_id', 'unknown'))
                continue

            mol = Chem.MolFromSmiles(item.get('smiles', ''))
            if mol is not None:
                self.samples.append(mol)
                self.targets.append(item['target'])
                self.mol_ids.append(item.get('mol_id', 'unknown'))

        self.targets = torch.FloatTensor(self.targets)
        print(f"Dataset ready with {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx], self.targets[idx]

def custom_collate_fn(batch):
    samples = []
    targets = []
    for sample, target in batch:
        samples.append(sample)
        targets.append(target)
    return samples, torch.stack(targets)

def _select_target_column(df, target):
    if target in df.columns:
        return target
    if 'target_value' in df.columns:
        return 'target_value'
    if target == 'gap' and 'gap' in df.columns:
        return 'gap'
    raise ValueError(
        f"Could not find target='{target}' in {list(df.columns)}. "
        "Expected the requested target column or 'target_value'."
    )

def load_molecular_data(csv_file, max_molecules=2000, target='gap'):
    print(f"Loading data from {csv_file}...")

    df = pd.read_csv(csv_file)
    print(f"Found {len(df)} rows in file")

    target_col = _select_target_column(df, target)
    target_values = df[target_col].astype(float)
    if target_col == 'gap' and target_values.iloc[0] < 1.0:
        print("Converting from Hartree to eV...")
        HARTREE_TO_EV = 27.2114
        target_values = target_values * HARTREE_TO_EV

    valid_data = []
    skipped = 0

    for idx, row in df.iterrows():
        if len(valid_data) >= max_molecules:
            break
        try:
            if 'graph_json' in df.columns and pd.notna(row.get('graph_json')):
                graph = json.loads(row['graph_json'])
                valid_data.append({
                    'mol_id': row.get('mol_id', f'mol_{idx}'),
                    'graph': graph,
                    'target': float(target_values.iloc[idx]),
                    'n_atoms': len(graph.get('atoms', [])),
                })
                continue

            mol = Chem.MolFromSmiles(row.get('smiles', ''))
            if mol and mol.GetNumHeavyAtoms() <= 9:
                valid_data.append({
                    'mol_id': row.get('mol_id', f'mol_{idx}'),
                    'smiles': row['smiles'],
                    'target': float(target_values.iloc[idx]),
                    'n_atoms': mol.GetNumHeavyAtoms(),
                })
                continue
            skipped += 1
        except:
            skipped += 1
            continue

    print(f"Loaded {len(valid_data)} valid samples, skipped {skipped}")

    values = [d['target'] for d in valid_data]
    print(f"{target} range: [{min(values):.3f}, {max(values):.3f}]")
    print(f"Average {target}: {np.mean(values):.3f} +/- {np.std(values):.3f}")

    return valid_data

#=====================================
# GATE ANGLE QUANTIZATION (STE)
#=====================================

def quantize_angle_ste(theta, n_bits):
    """
    Quantize rotation angle to N-bit resolution using Straight-Through Estimator.

    Forward:  theta_q = round(theta / 2π × 2^N) / 2^N × 2π
    Backward: gradient passes through as if identity (STE).

    n_bits>=16 → disabled for Step 7.01 (returns theta unchanged).
    n_bits=2  → only 4 discrete angles (0, π/2, π, 3π/2).
    """
    if n_bits >= 16:
        return theta
    levels = 2 ** n_bits
    theta_q = torch.round(theta / (2 * np.pi) * levels) / levels * (2 * np.pi)
    # STE: use quantized in forward, original gradient in backward
    return theta + (theta_q - theta).detach()


def _quantize_scalar_angle(value, n_bits):
    """Quantize Python scalars/constants through the same STE-style grid."""
    tensor_value = torch.as_tensor(float(value), dtype=torch.float32)
    return quantize_angle_ste(tensor_value, n_bits)


#=====================================
# EDU-QGC MODEL WITH PER-GATE NOISE
#=====================================

class EDU_QGC_Layer(nn.Module):
    """
    EDU layer with optional per-gate noise injection.

    noise_fn : callable(wire) or None
        Called after every gate. Inserts a noise channel on the given wire.
        Pass None (or leave default) for noiseless operation.
    true_edu : bool
        If True, applies V (RY·RZ) to BOTH qubits i and j before the
        entangling D gate — implementing the correct (V⊗V)·D·(V†⊗V†).
        If False (default), V is applied to j only (original paper code).
    """

    def __init__(self, n_qubits, noise_fn=None, true_edu=False, n_quant_bits=16):
        super().__init__()
        self.n_qubits = n_qubits
        self.noise_fn = noise_fn if noise_fn is not None else (lambda wire: None)
        self.true_edu = true_edu
        self.n_quant_bits = n_quant_bits  # Step 6.1: angle quantization bits

        self.node_params = nn.Parameter(torch.randn(n_qubits, 3) * 0.05)
        self.bond_params = nn.Parameter(torch.randn(4, 2) * 0.05)
        self.diagonal_params = nn.Parameter(torch.randn(4) * 0.05)
        self.phase_params = nn.Parameter(torch.zeros(4))

    def apply_node_layer(self, n_atoms):
        _gn = self.noise_fn
        _q  = lambda t: quantize_angle_ste(t, self.n_quant_bits)
        for i in range(n_atoms):
            qml.Rot(_q(self.node_params[i, 0]),
                    _q(self.node_params[i, 1]),
                    _q(self.node_params[i, 2]),
                    wires=i)
            _gn(i)

    def apply_edu(self, i, j, bond_type, bond_length=None):
        bond_map = {1.0: 0, 1.5: 1, 2.0: 2, 3.0: 3}
        idx = bond_map.get(bond_type, 0)
        _gn = self.noise_fn
        _q  = lambda t: quantize_angle_ste(t, self.n_quant_bits)

        alpha = _q(self.bond_params[idx, 0])
        beta  = _q(self.bond_params[idx, 1])
        gamma = _q(self.diagonal_params[idx])
        phi   = _q(self.phase_params[idx])
        length_angle = None
        if bond_length is not None:
            # Optional conformer-specific geometry signal for MD17/rMD17.
            length_angle = _quantize_scalar_angle(
                np.tanh(float(bond_length) / 2.0) * np.pi / 4.0,
                self.n_quant_bits,
            )

        # V operation on qubit i (true EDU / i+j mode only)
        if self.true_edu:
            qml.RY(alpha, wires=i); _gn(i)
            qml.RZ(beta,  wires=i); _gn(i)

        # V operation on qubit j
        qml.RY(alpha, wires=j); _gn(j)
        qml.RZ(beta,  wires=j); _gn(j)

        # D operation: R_ZZ via CNOT·RZ·CNOT
        qml.CNOT(wires=[i, j]); _gn(i); _gn(j)
        qml.RZ(gamma, wires=j); _gn(j)
        if length_angle is not None:
            qml.RZ(length_angle, wires=j); _gn(j)
        qml.CNOT(wires=[i, j]); _gn(i); _gn(j)

        # Phase correction
        qml.PhaseShift(phi, wires=j); _gn(j)

        # V† operation on qubit j
        qml.RZ(-beta,  wires=j); _gn(j)
        qml.RY(-alpha, wires=j); _gn(j)

        # V† operation on qubit i (true EDU / i+j mode only)
        if self.true_edu:
            qml.RZ(-beta,  wires=i); _gn(i)
            qml.RY(-alpha, wires=i); _gn(i)

    def apply_link_layer(self, bond_list):
        bonds_by_type = {1.0: [], 1.5: [], 2.0: [], 3.0: []}
        for raw_bond in bond_list:
            if len(raw_bond) >= 4:
                i, j, bond_type, bond_length = raw_bond[:4]
            else:
                i, j, bond_type = raw_bond[:3]
                bond_length = None
            if bond_type in bonds_by_type:
                bonds_by_type[bond_type].append((i, j, bond_length))
        for bond_type in [1.0, 1.5, 2.0, 3.0]:
            for i, j, bond_length in bonds_by_type[bond_type]:
                self.apply_edu(i, j, bond_type, bond_length=bond_length)


def _build_output_net(
    dm_dim: int,
    n_hidden: int,
    hidden_activation: str = "relu",
) -> nn.Sequential:
    """Build classical regression head.

    Args:
        dm_dim:   Input dimension (2^n_qubits, e.g. 256 for 8 qubits).
        n_hidden: Number of hidden layers (0, 1, 2, or 3).
                  Widths follow the halving sequence [128, 64, 32, ...].
        hidden_activation: Hidden-layer activation. One of relu, tanh, or
                           sigmoid. It has no effect when n_hidden is zero.
    """
    activation_factories = {
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
    }
    activation_name = str(hidden_activation).lower()
    if activation_name not in activation_factories:
        raise ValueError(
            "hidden_activation must be one of "
            f"{sorted(activation_factories)}, got {hidden_activation!r}."
        )
    widths = [128, 64, 32]
    layers = []
    in_dim = dm_dim
    for i in range(n_hidden):
        out_dim = widths[i] if i < len(widths) else max(8, widths[-1] // (2 ** (i - len(widths) + 1)))
        layers += [nn.Linear(in_dim, out_dim), activation_factories[activation_name]()]
        if i < n_hidden - 1:
            layers.append(nn.Dropout(0.2))
        in_dim = out_dim
    layers.append(nn.Linear(in_dim, 1))
    return nn.Sequential(*layers)


class ParityZReadout(nn.Module):
    """Affine regression on all-qubit parity in the selected measurement basis."""

    def __init__(self, n_qubits: int):
        super().__init__()
        signs = [
            -1.0 if index.bit_count() % 2 else 1.0
            for index in range(2 ** n_qubits)
        ]
        self.register_buffer("parity_signs", torch.tensor(signs))
        self.linear = nn.Linear(1, 1)

    def forward(self, probabilities: torch.Tensor) -> torch.Tensor:
        parity = torch.sum(probabilities * self.parity_signs)
        return self.linear(parity.reshape(1)).squeeze()


class QGNN_Model(nn.Module):
    """QGNN Model with Per-Gate Noise Support"""

    def __init__(self, n_qubits=8, n_layers=1, use_master=False, noise_level=0.0,
                 noise_mode='pennylane_gate', backend_name='lightning.qubit',
                 use_density_matrix=False, diff_method='backprop',
                 noise_type='bit_flip', true_edu=False, n_hidden_layers=3,
                 hidden_activation='relu',
                 readout_mode='full_probabilities',
                 n_quant_bits=16):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.use_master = use_master
        self.noise_level = noise_level
        self.noise_mode = noise_mode
        self.requested_backend_name = backend_name
        self.use_density_matrix = use_density_matrix
        self.noise_type = noise_type
        self.true_edu = true_edu
        self.readout_mode = str(readout_mode)
        self.readout_basis = "x" if self.readout_mode.endswith("_x") else "z"
        self.n_quant_bits = n_quant_bits  # Step 6.1: gate angle quantization bits
        self.runtime_backend_name = None
        self._noise_mode_notice_printed = False
        self.diff_method = self._resolve_diff_method(diff_method)

        if use_master:
            self.n_atom_qubits = n_qubits - 1
            self.master_idx = n_qubits - 1
        else:
            self.n_atom_qubits = n_qubits
            self.master_idx = None

        self.max_atoms = self.n_atom_qubits

        self.dev = self._create_device()

        self.atom_params = nn.ParameterDict({
            'C':  nn.Parameter(torch.tensor([0.1,  0.1])),
            'N':  nn.Parameter(torch.tensor([0.15, 0.1])),
            'O':  nn.Parameter(torch.tensor([0.2,  0.1])),
            'F':  nn.Parameter(torch.tensor([0.25, 0.1])),
            'S':  nn.Parameter(torch.tensor([0.3,  0.1])),
            'Cl': nn.Parameter(torch.tensor([0.35, 0.1]))
        })

        self.hyb_weight = nn.Parameter(torch.tensor(0.5))

        # Build per-gate noise function and pass to every EDU layer.
        _gate_nf = self._make_gate_noise_fn()
        self.edu_layers = nn.ModuleList([
            EDU_QGC_Layer(n_qubits, noise_fn=_gate_nf,
                          true_edu=true_edu, n_quant_bits=n_quant_bits)
            for _ in range(n_layers)
        ])

        if use_master:
            self.master_params = nn.Parameter(torch.randn(n_layers, 3) * 0.05)
            self.master_attention = nn.Parameter(
                torch.ones(n_layers, self.n_atom_qubits) * 0.1
            )

        # Density matrix diagonal: 2^n_qubits features (computational basis probabilities)
        dm_dim = 2 ** n_qubits
        if self.readout_mode in ('full_probabilities', 'full_probabilities_x'):
            self.output_net = _build_output_net(
                dm_dim,
                n_hidden_layers,
                hidden_activation=hidden_activation,
            )
        elif self.readout_mode in ('parity_z', 'parity_x'):
            self.output_net = ParityZReadout(n_qubits)
        else:
            raise ValueError(
                "readout_mode must be 'full_probabilities', "
                "'full_probabilities_x', 'parity_z', or 'parity_x', "
                f"got {self.readout_mode!r}."
            )

        self.qnode = qml.QNode(
            self.quantum_circuit,
            self.dev,
            interface="torch",
            diff_method=self.diff_method
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _make_gate_noise_fn(self):
        """
        Returns a callable  noise_fn(wire)  that inserts the chosen noise
        channel on a single wire.  Returns a no-op if noise is disabled or
        the mode is not pennylane_gate.
        """
        if self.noise_level <= 0 or self.noise_mode != 'pennylane_gate':
            return lambda wire: None

        _max_p = {
            'depolarizing':      0.75,
            'amplitude_damping': 1.0,
            'phase_damping':     1.0,
            'bit_flip':          0.5,
            'phase_flip':        0.5,
        }
        p = min(float(self.noise_level), _max_p.get(self.noise_type, 0.75))
        noise_type = self.noise_type

        def _fn(wire):
            if noise_type == 'depolarizing':
                qml.DepolarizingChannel(p, wires=wire)
            elif noise_type == 'amplitude_damping':
                qml.AmplitudeDamping(p, wires=wire)
            elif noise_type == 'phase_damping':
                qml.PhaseDamping(p, wires=wire)
            elif noise_type == 'bit_flip':
                qml.BitFlip(p, wires=wire)
            elif noise_type == 'phase_flip':
                qml.PhaseFlip(p, wires=wire)
            else:
                qml.DepolarizingChannel(p, wires=wire)

        return _fn

    def _create_device(self):
        backend = self.requested_backend_name or 'lightning.qubit'

        # Quantum channels require density-matrix simulation only when their
        # noise strength is nonzero. At beta=0 the same circuit can use a
        # state-vector backend; default.qubit supports backpropagation.
        requires_mixed_backend = (
            self.noise_level > 0
            and self.noise_mode in ('pennylane_builtin', 'pennylane_gate')
        )

        if requires_mixed_backend and backend in ('lightning.qubit', 'default.qubit'):
            backend = 'default.mixed'

        try:
            dev = qml.device(backend, wires=self.n_qubits)
            self.runtime_backend_name = backend
            return dev
        except Exception as exc:
            if backend == 'default.mixed':
                raise RuntimeError(
                    "noise_mode='pennylane_gate' requires default.mixed backend "
                    "but it could not be created."
                ) from exc
            # Fallback
            try:
                dev = qml.device('default.qubit', wires=self.n_qubits)
                self.runtime_backend_name = 'default.qubit'
                return dev
            except Exception as exc2:
                raise RuntimeError("Could not create any PennyLane device.") from exc2

    def _resolve_diff_method(self, diff_method):
        supported = ('parameter-shift', 'spsa', 'finite-diff', 'best', 'adjoint', 'backprop')
        if diff_method in supported:
            return diff_method
        print(f"Unknown diff_method='{diff_method}'. Falling back to 'spsa'.")
        return 'spsa'

    # ------------------------------------------------------------------
    # Molecular feature extraction
    # ------------------------------------------------------------------

    def get_molecular_info(self, mol):
        if isinstance(mol, dict):
            atoms = []
            for atom in mol.get('atoms', [])[:self.max_atoms]:
                atoms.append({
                    'symbol': atom.get('symbol', 'C'),
                    'degree': int(atom.get('degree', 0)),
                    'aromatic': bool(atom.get('aromatic', False)),
                    'n_hs': int(atom.get('n_hs', 0)),
                    'formal_charge': int(atom.get('formal_charge', 0)),
                    'hybridization': str(atom.get('hybridization', 'SP3')),
                    'coord_norm': float(atom.get('coord_norm', 0.0)),
                    'z_coord': float(atom.get('z_coord', 0.0)),
                })

            bonds = []
            for bond in mol.get('bonds', []):
                i = int(bond.get('i', 0))
                j = int(bond.get('j', 0))
                if i < self.max_atoms and j < self.max_atoms:
                    bt = float(bond.get('bond_type', 1.0))
                    length = bond.get('length', None)
                    if length is None:
                        bonds.append((i, j, bt))
                    else:
                        bonds.append((i, j, bt, float(length)))
            return atoms, bonds

        atoms = []
        bonds = []

        for atom in mol.GetAtoms():
            if len(atoms) >= self.max_atoms:
                break
            atoms.append({
                'symbol':       atom.GetSymbol(),
                'degree':       atom.GetDegree(),
                'aromatic':     atom.GetIsAromatic(),
                'n_hs':         atom.GetTotalNumHs(),
                'formal_charge': atom.GetFormalCharge(),
                'hybridization': str(atom.GetHybridization()),
            })

        bond_type_map = {
            Chem.rdchem.BondType.SINGLE:    1.0,
            Chem.rdchem.BondType.AROMATIC:  1.5,
            Chem.rdchem.BondType.DOUBLE:    2.0,
            Chem.rdchem.BondType.TRIPLE:    3.0,
        }
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            if i < self.max_atoms and j < self.max_atoms:
                bt = bond_type_map.get(bond.GetBondType(), 1.0)
                bonds.append((i, j, bt))
                bonds.append((j, i, bt))  # bidirectional

        return atoms[:self.max_atoms], bonds

    # ------------------------------------------------------------------
    # Quantum circuit
    # ------------------------------------------------------------------

    def quantum_circuit(self, mol_data):
        atoms  = mol_data['atoms']
        bonds  = mol_data['bonds']
        n_atoms = len(atoms)

        _hyb_map = {'SP': 0.0, 'SP2': 0.33, 'SP3': 0.67, 'SP3D': 1.0, 'SP3D2': 1.0}

        # Per-gate noise function (no-op when mode != pennylane_gate or p==0)
        _gn = self._make_gate_noise_fn()

        # ── Atom encoding ──────────────────────────────────────────────
        for i, atom in enumerate(atoms):
            symbol = atom['symbol']
            if symbol in self.atom_params:
                params = self.atom_params[symbol]
                _q  = lambda t: quantize_angle_ste(t, self.n_quant_bits)

                n_hs          = atom.get('n_hs', 0)
                degree_factor = (atom['degree'] + n_hs * 0.25) / 4.0
                aromatic_factor = 0.5 if atom['aromatic'] else 0.0

                qml.RY(_q(params[0] * (1 + degree_factor)), wires=i);   _gn(i)
                qml.RZ(_q(params[1] * (1 + aromatic_factor)), wires=i); _gn(i)

                hyb_raw = atom.get('hybridization', '')
                hyb_key = hyb_raw.replace('Hybridization.', '').upper()
                hyb_factor = _hyb_map.get(hyb_key, 0.5)
                qml.RX(_q(self.hyb_weight * float(hyb_factor) * np.pi), wires=i); _gn(i)

                if atom.get('coord_norm', 0.0) != 0.0:
                    coord_angle = _quantize_scalar_angle(
                        np.tanh(float(atom.get('coord_norm', 0.0)) / 3.0) * np.pi / 3.0,
                        self.n_quant_bits,
                    )
                    qml.RY(coord_angle, wires=i); _gn(i)

                if atom.get('z_coord', 0.0) != 0.0:
                    z_angle = _quantize_scalar_angle(
                        np.tanh(float(atom.get('z_coord', 0.0))) * np.pi / 6.0,
                        self.n_quant_bits,
                    )
                    qml.RZ(z_angle, wires=i); _gn(i)

                fc = atom.get('formal_charge', 0)
                if fc != 0:
                    qml.PhaseShift(_quantize_scalar_angle(float(fc) * np.pi / 3.0, self.n_quant_bits), wires=i); _gn(i)

        # ── Master node initialisation ─────────────────────────────────
        if self.use_master:
            qml.Hadamard(wires=self.master_idx); _gn(self.master_idx)

        # ── EDU layers ─────────────────────────────────────────────────
        for layer in range(self.n_layers):
            self.edu_layers[layer].apply_node_layer(n_atoms)

            if bonds:
                self.edu_layers[layer].apply_link_layer(bonds)

            if self.use_master and n_atoms > 0:
                for i in range(n_atoms):
                    weight = torch.sigmoid(self.master_attention[layer, i])
                    qml.CRY(quantize_angle_ste(weight * 2, self.n_quant_bits), wires=[i, self.master_idx])
                    _gn(i); _gn(self.master_idx)

                qml.Rot(quantize_angle_ste(self.master_params[layer, 0], self.n_quant_bits),
                        quantize_angle_ste(self.master_params[layer, 1], self.n_quant_bits),
                        quantize_angle_ste(self.master_params[layer, 2], self.n_quant_bits),
                        wires=self.master_idx)
                _gn(self.master_idx)

            # pennylane_builtin: keep per-layer noise as fallback
            # pennylane_gate:    noise already injected per-gate above
            if self.noise_mode == 'pennylane_builtin':
                self._apply_layer_pennylane_noise(list(range(n_atoms)))

        # Ideal measurement-basis rotation. These gates define the measured
        # observable and are not additional noisy circuit locations.
        if self.readout_basis == 'x':
            for wire in range(self.n_qubits):
                qml.Hadamard(wires=wire)

        # Return full density matrix — its diagonal gives probabilities in the
        # selected Z or X measurement basis.
        # Shape: (2^n_qubits, 2^n_qubits) complex. Processed in forward().
        return qml.density_matrix(wires=range(self.n_qubits))

    # ------------------------------------------------------------------
    # Per-layer noise (kept for pennylane_builtin compatibility)
    # ------------------------------------------------------------------

    def _apply_layer_pennylane_noise(self, active_wires):
        if self.noise_level <= 0 or not active_wires:
            return
        _max_p = {
            'depolarizing': 0.75, 'amplitude_damping': 1.0,
            'phase_damping': 1.0, 'bit_flip': 0.5, 'phase_flip': 0.5,
        }
        p = min(float(self.noise_level), _max_p.get(self.noise_type, 0.75))
        for wire in active_wires:
            if self.noise_type == 'depolarizing':
                qml.DepolarizingChannel(p, wires=wire)
            elif self.noise_type == 'amplitude_damping':
                qml.AmplitudeDamping(p, wires=wire)
            elif self.noise_type == 'phase_damping':
                qml.PhaseDamping(p, wires=wire)
            elif self.noise_type == 'bit_flip':
                qml.BitFlip(p, wires=wire)
            elif self.noise_type == 'phase_flip':
                qml.PhaseFlip(p, wires=wire)
            else:
                qml.DepolarizingChannel(p, wires=wire)

    # ------------------------------------------------------------------
    # Post-measurement transitional noise (fast approximation)
    # ------------------------------------------------------------------

    def apply_simulated_noise(self, quantum_output):
        if self.noise_level == 0:
            return quantum_output
        gates_per_layer = 25
        total_gates = self.n_layers * gates_per_layer
        error_prob = 1 - (1 - self.noise_level) ** total_gates
        signal_attenuation = 1 - error_prob
        noise_magnitude = error_prob * 0.2
        noise = torch.randn_like(quantum_output) * noise_magnitude
        return quantum_output * signal_attenuation + noise

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, mol):
        atoms, bonds = self.get_molecular_info(mol)
        if len(atoms) == 0:
            return torch.tensor(0.0)

        mol_data = {'atoms': atoms, 'bonds': bonds}
        rho = self.qnode(mol_data)   # shape: (2^n_qubits, 2^n_qubits) complex
        # Diagonal of density matrix = computational basis probabilities (real, ≥0, sum=1)
        quantum_out = torch.diag(rho).real.float()   # shape: (2^n_qubits,)

        if self.noise_level > 0:
            if self.noise_mode == 'transitional_simulated':
                quantum_out = self.apply_simulated_noise(quantum_out)
            elif self.noise_mode in ('pennylane_builtin', 'pennylane_gate'):
                pass  # noise already injected in-circuit
            else:
                if not self._noise_mode_notice_printed:
                    print(f"Unknown noise_mode='{self.noise_mode}'; "
                          "falling back to transitional_simulated.")
                    self._noise_mode_notice_printed = True
                quantum_out = self.apply_simulated_noise(quantum_out)

        output = self.output_net(quantum_out)
        return output.squeeze()
