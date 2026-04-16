# Regularizing CB-SAE Latent Space

This repository contains a clean PyTorch implementation of a **Concept Bottleneck + Sparse Autoencoder (CB-SAE)** pipeline on **dSprites**, focused on interpretability, steerability, and pruning analysis.

The project is organized to make experiments easy to run locally and easy to modify for ablations:
- train a baseline AE
- train an SAE on frozen AE representations
- prune SAE neurons (classical or OT-based)
- optionally train the final CB-SAE
- analyze latent structure and concept alignment

## What is implemented

- **AE / SAE / CB-SAE models**
  - `ae.py`
  - `sae.py`
  - `cbsae.py`
- **Baseline trainer**
  - `trainer_baseline.py`
  - supports staged training, pruning options, detailed loss tracking, and fast AE+SAE-only runs
- **OT pruning**
  - `ot_pruning.py`
  - entropic unbalanced OT with trash concept + rounding helpers
- **Analysis**
  - `baseline_analysis.py`
  - interpretability/steerability metrics, UMAP, CAV density, neuron-concept distribution, soft contribution distribution
- **Ablation runner**
  - `ablation_study.py`
- **Notebook with results**
  - `final_code_XAI_project.ipynb`

## Environment setup

Python 3.10+ recommended.

Install core dependencies:

```bash
pip install torch torchvision numpy pandas matplotlib seaborn tqdm scikit-learn umap-learn
```

## Quick start

### 1) Run from notebook

Open:
- `final_code_XAI_project.ipynb`

This notebook contains training, pruning comparisons, and analysis/plots.

### 2) Run baseline pipeline from Python

```python
from trainer_baseline import TrainerBaseline

trainer = TrainerBaseline(
    subset_fraction=0.2,
    ae_epochs=10,
    sae_epochs=10,
    cb_epochs=10,
    prune_method="classical",  # or "ot"
)
results = trainer.run()
```

### 3) Fast workflow for pruning analysis

Train only AE+SAE once, then create multiple pruned SAE variants without retraining:

```python
from trainer_baseline import TrainerBaseline

trainer = TrainerBaseline(subset_fraction=0.1, ae_epochs=3, sae_epochs=3)
base = trainer.run_ae_sae_only(return_loaders=True)

sae_base = base["sae"]
train_loader = base["loaders"]["train"]

sae_classical, info_classical = trainer.make_pruned_sae_variant(
    sae_base, train_loader, prune_method="classical", num_keep=128
)
sae_ot, info_ot = trainer.make_pruned_sae_variant(
    sae_base, train_loader, prune_method="ot", num_keep=128, ot_tau=5.0
)
```

## Notes

- dSprites is downloaded automatically by the trainer when needed.
- Checkpoints and local artifacts are written under project subfolders (not tracked in Git).
- The code is designed for local experimentation and iterative ablation work.

## Project status

This repository currently focuses on:
- reproducible local training runs
- pruning-method comparisons (classical vs OT)
- interpretable analysis outputs for latent neurons

If you use this code in a report/paper, please describe your exact hyperparameters and pruning configuration for reproducibility.

