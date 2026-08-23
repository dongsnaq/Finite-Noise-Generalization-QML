# Finite-Noise Optima and Generalization in Quantum Machine Learning

This repository contains the numerical code and data used in the paper
*A Theory of Finite-Noise Optima and Generalization in Quantum Machine
Learning*.

The four-qubit calculations study the relation between noise order, effective
model complexity, the generalization gap and noise programming. The molecular
calculations apply the same ideas to QGNN models for QM9-HA8 and
PCQM4Mv2-HA9, including the measurement-basis comparison under phase damping.

## Contents

- `code/qnir_four_qubit`: four-qubit circuits, training, noise programming and
  the noise-order dynamic-programming calculation.
- `code/qnir_molecular`: molecular QGNN model.
- `code/data_preparation`: scripts used to select the molecular subsets and
  construct the fixed training and testing splits.
- `code/train_molecular.py`: molecular training.
- `code/compute_molecular_deff.py`: Jacobian and effective-complexity
  calculation for a trained molecular model.
- `code/evaluate_four_qubit_checkpoint.py`: four-qubit inference and
  effective-complexity calculation from stored parameters.
- `code/evaluate_molecular_checkpoint.py`: molecular inference from a stored
  model state.
- `code/run_checkpoint_sweep.py`: checkpoint-only inference and Jacobian task
  driver.
- `code/assemble_recomputed_results.py`: assembles the checkpoint-derived
  outputs into plotting tables.
- `code/plot_figures.py`: plotting code for the figures in the paper.
- `configs`: parameters for the numerical experiments.
- `data`: fixed molecular data splits and `plot_data.json`, a compact copy of
  the derived numerical results for plotting without rerunning the circuits.
- `checkpoints`: trained parameters required by the reported calculations.
- `examples`: small examples for computing the actual and surrogate effective
  model complexities from saved Jacobians.
- `figures`: figures used in the manuscript.
- `slurm`: NERSC scripts for the full checkpoint-to-figure calculation.

## Installation

The Python environment can be created with

```bash
conda env create -f environment.yml
conda activate qnir
```

The released data splits, plotting bundle and checkpoint inventory can be
checked with

```bash
python code/validate_release.py
```

This check reports both missing and unexpected checkpoints.

## Reproducing the figures from checkpoints

The paper figures are not generated directly from the processed tables under
`data`. The reproduction path is

```text
released checkpoints
  -> inference and Jacobians
  -> derived metrics and plotting tables
  -> paper figures
```

On NERSC Perlmutter, the complete calculation can be submitted from the
repository directory with

```bash
slurm/submit_checkpoint_reproduction.sh \
  <gpu-account> <cpu-account> <python-environment>
```

For example, `<python-environment>` is the directory of an environment created
from `environment.yml`. The script submits independent checkpoint tasks and a
final dependent job that runs

```bash
python code/assemble_recomputed_results.py
python code/plot_figures.py
python code/validate_recomputed_results.py
```

The figures are written to `reproduced_figures`. The last command compares the
newly computed numerical values with the reference values shipped with the
paper; those reference tables are never inputs to the plotting command.
Raw checkpoint-derived outputs are written under `results/checkpoint_evaluation`,
`results/checkpoint_deff` and `results/four_qubit_surrogate`. The temporary
plotting tables assembled from those outputs are written to
`results/recomputed/plot_data`.
The assembly step also writes `results/recomputed/plot_data.json`; this file
has the same schema as the precomputed bundle described below.

## Plotting without recomputing the metrics

For convenience, the derived train and test errors, generalization gaps,
effective model complexities, gradient quantities and programming landscapes
are collected in one file, `data/plot_data.json`. All figures can be drawn
from it with

```bash
python code/plot_figures.py --data-json data/plot_data.json
```

This shortcut does not replace the checkpoint-based reproduction. The JSON
can itself be regenerated from the released checkpoints by the workflow
above, and the same plotting program reads either the regenerated JSON or the
precomputed copy. The individual CSV tables under `data` are retained only
for transparent numerical comparison and inspection.

The complete sweep contains the following independent jobs. Each molecular
job loads one stored model; no optimizer is constructed.

| Component | Jobs | Recommended hardware |
|---|---:|---|
| Molecular train/test inference | 890 | GPU |
| Molecular effective model complexity | 725 | GPU |
| Optimization endpoints at epochs 100 and 200 | 300 | GPU |
| Four-qubit physical-model metrics | 128, each containing 10 runs | CPU |
| Four-qubit programming landscape | 100, each containing 11 levels | CPU |
| Four-qubit noise-order surrogate | 960 | CPU |

Individual array tasks can also be inspected or run manually. For example,

```bash
python code/run_checkpoint_sweep.py --component molecular-inference --count
python code/run_checkpoint_sweep.py \
  --component molecular-inference --task-index 0 --device cuda
```

The complete molecular inference and effective-complexity sweeps are the main
computational cost. In our Perlmutter tests, one QM9-HA8 effective-complexity
task with 80 training molecules took about 43 seconds on one A100 GPU; the
largest checkpoint-inference task, with 1,000 training and 1,500 testing
molecules, took about 11.5 minutes. The measured total GPU node-hours for the
full released sweep depend on queue packing and hardware, but 150--180 A100
GPU-hours is a reasonable planning budget. This corresponds to roughly
38--45 Perlmutter GPU node-hours because one node contains four A100 GPUs.
Queueing time is not included. The noise-order dynamic-programming calculation
runs on CPU nodes and is not included in this GPU estimate.

## Effective model complexity

The examples below use saved Jacobians and do not rerun the quantum-circuit
simulations:

```bash
python examples/compute_effective_complexity.py
python examples/plot_effective_complexity.py --kind actual
python examples/plot_effective_complexity.py --kind surrogate
```

The first script evaluates

\[
d_{\rm eff}=\sum_j\frac{\lambda_j}{\lambda_j+\epsilon}
\]

for the physical model, and

\[
d_{\rm eff}^{\rm sur}=\operatorname{Tr}\left((A+\epsilon I)^{-1}B\right)
\]

for the noise-order surrogate. The reported calculations use
\(\epsilon=10^{-4}\).

## Molecular calculations

The reported endpoints can be evaluated directly without retraining. For
example,

```bash
python code/evaluate_molecular_checkpoint.py \
  --config configs/molecular/qm9_bitflip_n160.json \
  --task-index 0
```

The corresponding Jacobian calculation is

```bash
python code/compute_molecular_deff.py \
  --config configs/molecular/qm9_bitflip_n160.json \
  --task-index 0 \
  --checkpoint checkpoints/molecular/qm9_bitflip_n160/seed_42/beta_0/model_state.pth
```

Both commands accept `--device cpu`, `--device cuda`, or `--device auto`.
They load the stored parameters and never update them. Retraining is not part
of the figure-reproduction workflow.

The training entry point below is included for readers who want to generate a
new experiment; it is not required to reproduce the released endpoints.

Each molecular configuration lists the dataset, noise rates, random seeds and
training parameters. For example, one task from the QM9 bit-flip calculation
can be run with

```bash
python code/train_molecular.py \
  --config configs/molecular/qm9_bitflip_n160.json \
  --task-index 0
```

Different task indices correspond to different dataset, seed and noise-rate
combinations and can be run independently.

## Molecular data

The molecular CSV files in `data/molecular/inputs` contain the subsets used in
the paper. The full QM9 and PCQM4Mv2 databases are not redistributed here.
The scripts in `code/data_preparation` show how the subsets and fixed splits
were constructed from the source databases. The training pools are ordered,
so the calculations with different training-set sizes use nested data. The
testing set is fixed and disjoint from every training set.

## Reference

Please cite the accompanying paper if you use this code or data.
