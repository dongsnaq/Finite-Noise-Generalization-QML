# Trained models

The `four_qubit` directory contains the final parameter vectors used for the
ordinary four-qubit noise sweeps. `four_qubit_programming` contains the final
parameter vectors used for the noise-programming landscape. The `molecular`
directory contains the final trained states of the molecular QGNN models.

The ordinary four-qubit files are stored as

```text
four_qubit/<noise model>/beta_<noise rate>/opt_params_10.npy
```

Each array contains the final 72 parameters for all ten runs. The programming
files use

```text
four_qubit_programming/<noise model>/9_layers/k<level>/p_<noise rate>/opt_params_10.npy
```

where `k_full` is the unprogrammed setting. Only the 1,100 arrays used in the
reported programming landscape are included.

Each molecular file is stored as

```text
molecular/<experiment>/seed_<seed>/beta_<noise rate>/model_state.pth
```

and contains the final epoch, the PyTorch model state, and the initialization
hash when available. The `qm9_bitflip_n80` and `qm9_bitflip_n160` directories
also contain `model_state_epoch_100.pth` and `model_state_epoch_200.pth`, which
are required for the optimization-endpoint figure. These are compact model
states; optimizer states and full training histories are not included.

| Experiment | Seeds | Noise rates per seed | Epochs |
|---|---:|---:|---:|
| `qm9_bitflip_n80` | 5 | 15 | 300 |
| `qm9_bitflip_n160` | 5 | 15 | 300 |
| `qm9_bitflip_n320` | 5 | 18 | 300 |
| `qm9_bitflip_n1000` | 5 | 15 | 100 |
| `pcqm_bitflip_n80` | 5 | 19 | 100 |
| `qm9_depolarizing_n160` | 5 | 15 | 300 |
| `qm9_amplitude_damping_n160` | 5 | 22 | 300 |
| `qm9_phase_damping_n160` | 5 | 22 | 300 |
| `qm9_phase_damping_x_basis_n160` | 5 | 22 | 300 |
| `qm9_bitflip_n80_mlp128` | 5 | 15 | 300 |

The corresponding noise rates and training settings are given in
`configs/molecular`.
