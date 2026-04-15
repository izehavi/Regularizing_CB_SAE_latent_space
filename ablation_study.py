"""
Ablation study runner for loss components in the SAE / CBSAE pipeline.

Runs multiple configurations where individual loss weights are toggled on/off,
trains briefly, computes latent interpretability/steerability, and aggregates
results into a Pandas DataFrame for comparison.

Designed for short runs (e.g., subset_fraction=0.05, few epochs). For deeper
training, increase epochs as needed.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List, Dict, Any

import os
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from trainer_baseline import TrainerBaseline
from baseline_analysis import LatentAnalyzer


@dataclass
class AblationConfig:
    name: str
    lambda_recon: float = 1.0
    lambda_sparse: float = 1e-3
    lambda_cycle: float = 1e-2
    lambda_classifier: float = 1e-1
    lambda_concept: float = 1.0
    lambda_steer: float = 1.0
    lambda_cb_sparse: float = 1e-3
    lambda_ae_cycle: float = 1e-2
    lambda_ae_classifier: float = 1e-1


def run_ablation(
    configs: List[AblationConfig],
    subset_fraction: float = 0.05,
    epochs_ae: int = 3,
    epochs_sae: int = 3,
    epochs_cb: int = 3,
    max_batches_metrics: int | None = 20,
    concept_names: List[str] | None = None,
    umap_concepts: List[str] | None = None,
    plot_umap: bool = False,
    plot_cav: bool = False,
    plot_dist_compare: bool = False,
    save_dir: str | None = None,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    analyzer = LatentAnalyzer()
    dist_list = []
    if concept_names is None:
        concept_names = ["square", "ellipse", "heart", "scale", "orientation", "posX", "posY"]
    if umap_concepts is None:
        umap_concepts = ["heart", "square", "ellipse"]
    save_path = Path(save_dir) if save_dir is not None else None
    if save_path:
        save_path.mkdir(parents=True, exist_ok=True)

    for cfg in configs:
        print(f"\n=== Running ablation: {cfg.name} ===")
        trainer = TrainerBaseline(
            subset_fraction=subset_fraction,
            ae_epochs=epochs_ae,
            sae_epochs=epochs_sae,
            cb_epochs=epochs_cb,
            # propagate loss weights
            lambda_recon=cfg.lambda_recon,
            lambda_sparse=cfg.lambda_sparse,
            lambda_cycle=cfg.lambda_cycle,
            lambda_classifier=cfg.lambda_classifier,
            lambda_concept=cfg.lambda_concept,
            lambda_steer=cfg.lambda_steer,
            lambda_cb_sparse=cfg.lambda_cb_sparse,
            lambda_ae_cycle=cfg.lambda_ae_cycle,
            lambda_ae_classifier=cfg.lambda_ae_classifier,
        )

        out = trainer.run()

        # get loaders for plots/metrics (fresh split is fine)
        _, train_set, _, _, train_loader, val_loader, _ = trainer._prepare_data()

        # final epoch metrics from histories
        hist_ae = out["histories"]["ae"]
        hist_sae = out["histories"]["sae"]
        hist_cb = out["histories"]["cbsae"]

        ae_val_recon = hist_ae["val_recon"][-1]
        sae_val_loss = hist_sae["val_loss"][-1]
        cb_val_loss = hist_cb["val_loss"][-1]
        cb_val_recon = hist_cb["val_recon"][-1]

        # interpretability / steerability on SAE using freshly built loader
        _, train_set, _, _, train_loader, _, _ = trainer._prepare_data()
        latent_metrics = analyzer.evaluate_latent_metrics(
            pretrained_sae=out["sae"],
            loader=train_loader,
            num_keep=trainer.num_keep,
            alpha=trainer.prune_alpha,
            max_batches_interp=max_batches_metrics,
            max_batches_proto=max_batches_metrics,
        )

        summary = latent_metrics.mean_summary()

        # always use classical post-pruning association for distribution plots
        dist_mode = "classical"
        dist = LatentAnalyzer.compute_neuron_concept_distribution(
            assigned_concepts=latent_metrics.basic_assigned_concepts,
            model=out["sae"],
            concept_dim=len(concept_names),
            normalize=True,
        )
        dist_list.append((cfg.name, dist))

        # optional visualizations
        if plot_umap:
            try:
                fig_umap = analyzer.plot_umap(
                    out["sae"],
                    val_loader,
                    concept_names=umap_concepts,
                    max_samples=2000,
                    max_batches=10,
                )
                if save_path:
                    fig_umap.savefig(save_path / f"{cfg.name}_umap.png", dpi=200, bbox_inches="tight")
                plt.close(fig_umap)
            except Exception as e:
                print(f"[WARN] UMAP plot failed for {cfg.name}: {e}")

        if plot_cav:
            try:
                fig_cav = analyzer.plot_cav_density(
                    out["sae"], val_loader, concept_names=concept_names, cont_bins=10, max_batches=10
                )
                if save_path:
                    fig_cav.savefig(save_path / f"{cfg.name}_cav_density.png", dpi=200, bbox_inches="tight")
                plt.close(fig_cav)
            except Exception as e:
                print(f"[WARN] CAV density plot failed for {cfg.name}: {e}")

        # distribution plot per config
        if save_path:
            try:
                fig_dist = LatentAnalyzer.plot_neuron_concept_distribution(
                    dist, concept_names, title=f"{cfg.name} neuron→concept"
                )
                fig_dist.savefig(save_path / f"{cfg.name}_concept_dist.png", dpi=200, bbox_inches="tight")
                plt.close(fig_dist)
            except Exception as e:
                print(f"[WARN] Dist plot failed for {cfg.name}: {e}")

        row = {
            "name": cfg.name,
            "ae_val_recon": ae_val_recon,
            "sae_val_loss": sae_val_loss,
            "cb_val_loss": cb_val_loss,
            "cb_val_recon": cb_val_recon,
            "mean_interp": summary["mean_interp"],
            "mean_steer": summary["mean_steer"],
            "mean_combined": summary["mean_combined"],
            "mean_cav_proto_interp": summary.get("mean_cav_proto_interp", float("nan")),
            "mean_cav_svm_interp": summary.get("mean_cav_svm_interp", float("nan")),
            "concept_distribution": dist.tolist(),
            "concept_distribution_source": dist_mode,
        }
        rows.append(row)

    # Combined distribution comparison plot
    if save_path and plot_dist_compare and dist_list:
        try:
            cmap = plt.get_cmap("tab10")
            n_models = len(dist_list)
            n_concepts = len(concept_names)
            width = 0.8 / max(n_models, 1)
            x = np.arange(n_concepts)
            fig, ax = plt.subplots(figsize=(8, 4))
            for i, (name, dist) in enumerate(dist_list):
                offset = (i - (n_models - 1) / 2) * width
                ax.bar(x + offset, dist.numpy(), width=width, label=name, color=cmap(i % 10))
            ax.set_xticks(x)
            ax.set_xticklabels(concept_names, rotation=45, ha="right")
            ax.set_ylabel("Fraction of active neurons")
            ax.set_title("Neuron→Concept distribution across ablations")
            ax.legend()
            fig.tight_layout()
            fig.savefig(save_path / "concept_distribution_comparison.png", dpi=200, bbox_inches="tight")
            plt.close(fig)
        except Exception as e:
            print(f"[WARN] Combined distribution plot failed: {e}")

    return pd.DataFrame(rows)


if __name__ == "__main__":
    configs = [
        AblationConfig(name="full"),  # baseline
        AblationConfig(name="no_sparse", lambda_sparse=0.0),
        AblationConfig(name="no_cycle", lambda_cycle=0.0, lambda_ae_cycle=0.0),
        AblationConfig(name="no_classifier", lambda_classifier=0.0, lambda_ae_classifier=0.0),
        AblationConfig(name="no_cb_sparse", lambda_cb_sparse=0.0),
        AblationConfig(name="no_concept_losses", lambda_concept=0.0, lambda_steer=0.0),
    ]

    df = run_ablation(configs, subset_fraction=0.01, epochs_ae=1, epochs_sae=1, epochs_cb=1)
    print("\nAblation summary:")
    print(df)
