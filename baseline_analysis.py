"""
Baseline analysis utilities for SAE / CBSAE models.

Provides:
  - interpretability + steerability scores
  - UMAP latent topology visualization (cosine)
  - CAV density plots
  - simple conditional generation helper

Intended usage in notebook:
    from baseline_analysis import LatentAnalyzer
    analyzer = LatentAnalyzer(device=trainer.device)
    metrics = analyzer.evaluate_latent_metrics(trainer_results["sae"], train_loader)
    fig_umap = analyzer.plot_umap(trainer_results["sae"], val_loader, concept_names)
    fig_density = analyzer.plot_cav_density(trainer_results["sae"], val_loader, concept_names)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sae import SparseAutoencoder
from cbsae import ConceptBottleneckSAE

try:
    import umap  # type: ignore
except Exception:  # pragma: no cover
    umap = None
    warnings.warn("UMAP not installed; plot_umap will raise if called.", RuntimeWarning)

try:
    from sklearn.svm import LinearSVC  # type: ignore
except Exception:  # pragma: no cover
    LinearSVC = None
    warnings.warn("scikit-learn not installed; SVM CAV interpretability will be skipped.", RuntimeWarning)


@dataclass
class LatentMetrics:
    interp_scores: torch.Tensor
    steer_scores: torch.Tensor
    combined_scores: torch.Tensor
    assigned_concepts: torch.Tensor  # cosine-based
    concept_prototypes: torch.Tensor
    cav_proto_interp_scores: torch.Tensor
    cav_svm_interp_scores: torch.Tensor
    basic_interp_scores: torch.Tensor
    basic_assigned_concepts: torch.Tensor
    basic_corr_matrix: torch.Tensor

    def mean_summary(self) -> Dict[str, float]:
        return {
            "mean_interp": float(self.interp_scores.mean().item()),
            "mean_basic_interp": float(self.basic_interp_scores.mean().item()),
            "mean_steer": float(self.steer_scores.mean().item()),
            "mean_combined": float(self.combined_scores.mean().item()),
            "mean_cav_proto_interp": float(self.cav_proto_interp_scores.mean().item()),
            "mean_cav_svm_interp": float(self.cav_svm_interp_scores.mean().item()),
            "num_active": int(self.combined_scores.numel()),
        }


def _active_mask(model) -> torch.Tensor:
    if hasattr(model, "active_mask"):
        return (model.active_mask.detach().cpu() > 0.5)
    return torch.ones(model.latent_dim, dtype=torch.bool)


class LatentAnalyzer:
    def __init__(self, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # -------------------------
    # Latent collection
    # -------------------------
    @torch.no_grad()
    def collect_latents_and_concepts(
        self,
        model,
        loader,
        latent_key: Optional[str] = None,
        max_batches: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, str]:
        model.eval()
        Z_list, C_list = [], []
        chosen_key = latent_key
        for b_idx, batch in enumerate(loader):
            if max_batches is not None and b_idx >= max_batches:
                break
            x = batch["image"].to(self.device)
            concepts = batch["concepts"].to(self.device).float()
            out = model(x)

            if chosen_key is None:
                if "z_sparse" in out:
                    chosen_key = "z_sparse"
                elif "z" in out:
                    chosen_key = "z"
                else:
                    raise ValueError(f"No latent key found in model output: {list(out.keys())}")

            if chosen_key not in out:
                raise ValueError(f"latent_key='{chosen_key}' not found in model output keys: {list(out.keys())}")

            Z_list.append(out[chosen_key].detach().cpu())
            C_list.append(concepts.detach().cpu())

        if len(Z_list) == 0:
            raise ValueError("No batches collected.")

        Z = torch.cat(Z_list, dim=0)
        C = torch.cat(C_list, dim=0)
        return Z, C, chosen_key

    # -------------------------
    # CAV interpretability (alternative)
    # -------------------------
    @torch.no_grad()
    def compute_cav_interpretability_scores(
        self,
        pretrained_sae: SparseAutoencoder,
        loader,
        max_batches: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Two CAV-based interpretability variants:
          - prototype CAV: weighted mean of z by concept value
          - SVM CAV: LinearSVC separating pos/neg samples per concept; weight vector = CAV direction
        For each, project z onto each CAV, correlate with concept values,
        and score each neuron by max correlation over concepts.
        """
        pretrained_sae.eval()
        Z, C, _ = self.collect_latents_and_concepts(pretrained_sae, loader, latent_key="z", max_batches=max_batches)
        Z = Z.cpu()
        C = C.cpu()

        concept_dim = C.shape[1]
        latent_dim = Z.shape[1]

        cav_proto = []
        cav_svm = []
        for k in range(concept_dim):
            weights = C[:, k].unsqueeze(1)  # [N,1]
            cav_p = (weights * Z).sum(dim=0) / (weights.sum() + 1e-8)
            cav_p = cav_p / (cav_p.norm() + 1e-8)
            cav_proto.append(cav_p)

            # labels: binary >0.5 else median split
            vals = C[:, k]
            if vals.unique().numel() <= 3:
                labels = (vals > 0.5).long()
            else:
                thresh = vals.median()
                labels = (vals >= thresh).long()

            if LinearSVC is None or labels.sum() == 0 or labels.sum() == labels.numel():
                cav_s = cav_p
            else:
                try:
                    clf = LinearSVC(C=1.0, max_iter=5000)
                    clf.fit(Z.numpy(), labels.numpy())
                    w = torch.from_numpy(clf.coef_[0]).float()
                    cav_s = w / (w.norm() + 1e-8)
                except Exception:
                    cav_s = cav_p
            cav_svm.append(cav_s)

        cav_proto = torch.stack(cav_proto, dim=0)    # [K,D]
        cav_svm = torch.stack(cav_svm, dim=0)        # [K,D]

        def _correlate(cavs: torch.Tensor):
            proj = Z @ cavs.T  # [N,K]
            cav_interp = torch.zeros(latent_dim, concept_dim)
            for k in range(concept_dim):
                cvals = C[:, k] - C[:, k].mean()
                pvals = proj[:, k] - proj[:, k].mean()
                denom = (cvals.std() * pvals.std() + 1e-8)
                corr_k = (pvals * cvals).mean() / denom
                cav_interp[:, k] = corr_k
            scores, assigned = cav_interp.max(dim=1)
            return scores, assigned, cav_interp

        proto_scores, proto_assigned, proto_matrix = _correlate(cav_proto)
        svm_scores, svm_assigned, svm_matrix = _correlate(cav_svm)

        return {
            "cav_proto_interp_scores": proto_scores,
            "cav_proto_assigned": proto_assigned,
            "cav_proto_matrix": proto_matrix,
            "cav_svm_interp_scores": svm_scores,
            "cav_svm_assigned": svm_assigned,
            "cav_svm_matrix": svm_matrix,
        }

    @torch.no_grad()
    def compute_steerability_matrix(
        self,
        pretrained_sae: SparseAutoencoder,
        concept_prototypes: torch.Tensor,
        alpha: float = 10.0,
    ) -> torch.Tensor:
        """
        Per-neuron, per-concept steerability matrix.

        Entry (i, k) is the absolute cosine alignment between:
          - image embedding generated by intervening neuron i
          - concept prototype k
        """
        pretrained_sae.eval()
        device = next(pretrained_sae.parameters()).device

        latent_dim = pretrained_sae.latent_dim
        z_unit = torch.zeros(latent_dim, latent_dim, device=device)
        idx = torch.arange(latent_dim, device=device)
        z_unit[idx, idx] = alpha
        z_unit = z_unit * pretrained_sae.active_mask.to(device).unsqueeze(0)

        h_rec = pretrained_sae.decode_sparse(z_unit)
        x_logits = pretrained_sae.decode_image(h_rec)
        x_gen = torch.sigmoid(x_logits)

        h_gen = pretrained_sae.encode_image(x_gen)
        h_gen = ConceptBottleneckSAE._l2_normalize(h_gen, dim=1)

        protos = ConceptBottleneckSAE._l2_normalize(concept_prototypes.to(device), dim=1)
        steer_signed = h_gen @ protos.transpose(0, 1)  # [latent_dim, concept_dim]
        steer_matrix = steer_signed.abs()
        return steer_matrix.detach().cpu()

    @torch.no_grad()
    def compute_soft_concept_contribution_distribution(
        self,
        pretrained_sae: SparseAutoencoder,
        loader,
        alpha: float = 10.0,
        max_batches_interp: Optional[int] = None,
        max_batches_proto: Optional[int] = None,
        interp_source: str = "cosine",
        interp_weight: float = 1.0,
        steer_weight: float = 1.0,
        normalize_each_metric: bool = True,
        active_only: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Soft concept contribution distribution.

        For each neuron i, builds a concept score vector s_i (interp + steer),
        then converts it to contributions that sum to 1:
            contrib_i = s_i / sum_k s_i[k]
        Final distribution is the sum (or mean) of these contributions across
        neurons (optionally only active neurons), normalized to sum to 1.
        """
        pretrained_sae.eval()
        device = next(pretrained_sae.parameters()).device

        if interp_source == "cosine":
            interp_info = ConceptBottleneckSAE.compute_interpretability_scores(
                pretrained_sae=pretrained_sae,
                loader=loader,
                device=device,
                max_batches=max_batches_interp,
            )
            interp_matrix = interp_info["sim_matrix"].detach().cpu()  # absolute cosine
        elif interp_source == "basic_corr":
            interp_info = ConceptBottleneckSAE.compute_basic_interpretability_scores(
                pretrained_sae=pretrained_sae,
                loader=loader,
                device=device,
                max_batches=max_batches_interp,
            )
            interp_matrix = interp_info["corr_matrix"].detach().cpu()  # absolute corr
        else:
            raise ValueError("interp_source must be 'cosine' or 'basic_corr'")

        concept_prototypes = ConceptBottleneckSAE.compute_concept_prototypes(
            pretrained_sae=pretrained_sae,
            loader=loader,
            device=device,
            max_batches=max_batches_proto,
        )
        steer_matrix = self.compute_steerability_matrix(
            pretrained_sae=pretrained_sae,
            concept_prototypes=concept_prototypes,
            alpha=alpha,
        )

        tiny = 1e-8
        if normalize_each_metric:
            interp_used = interp_matrix / (interp_matrix.sum(dim=1, keepdim=True) + tiny)
            steer_used = steer_matrix / (steer_matrix.sum(dim=1, keepdim=True) + tiny)
        else:
            interp_used = interp_matrix
            steer_used = steer_matrix

        combined_scores = interp_weight * interp_used + steer_weight * steer_used
        per_neuron_contrib = combined_scores / (combined_scores.sum(dim=1, keepdim=True) + tiny)

        if active_only:
            mask = _active_mask(pretrained_sae)
            contrib_used = per_neuron_contrib[mask]
        else:
            contrib_used = per_neuron_contrib

        concept_mass = contrib_used.sum(dim=0)
        distribution = concept_mass / concept_mass.sum().clamp_min(tiny)

        return {
            "interp_matrix": interp_matrix,
            "steer_matrix": steer_matrix,
            "interp_used": interp_used,
            "steer_used": steer_used,
            "combined_scores": combined_scores,
            "per_neuron_contrib": per_neuron_contrib,  # each row sums to 1
            "contrib_used": contrib_used,
            "concept_mass": concept_mass,
            "distribution": distribution,  # sums to 1
        }

    @staticmethod
    def compute_basic_interpretability_scores(
        pretrained_sae: SparseAutoencoder,
        loader,
        max_batches: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Basic interpretability (as in the article):
        - Correlation matrix between each neuron activation z_j and each concept c_k.
        - Use absolute correlation for interpretability/assignment.
        - Score per neuron = max_k |corr(j,k)|; assignment = argmax_k |corr(j,k)|.
        """
        pretrained_sae.eval()
        Z_list, C_list = [], []
        device = next(pretrained_sae.parameters()).device

        for b_idx, batch in enumerate(loader):
            if max_batches is not None and b_idx >= max_batches:
                break
            x = batch["image"].to(device)
            concepts = batch["concepts"].to(device).float()
            out = pretrained_sae(x, use_sparse_latent=True)
            z = out["z"]
            Z_list.append(z.detach().cpu())
            C_list.append(concepts.detach().cpu())

        Z = torch.cat(Z_list, dim=0)  # [N,D]
        C = torch.cat(C_list, dim=0)  # [N,K]

        # standardize across samples
        Zs = (Z - Z.mean(dim=0, keepdim=True)) / (Z.std(dim=0, keepdim=True) + 1e-8)
        Cs = (C - C.mean(dim=0, keepdim=True)) / (C.std(dim=0, keepdim=True) + 1e-8)

        # corr matrix = (Zs^T Cs) / (N-1) because both standardized
        corr_matrix_signed = (Zs.t() @ Cs) / (Zs.shape[0] - 1)
        corr_matrix = corr_matrix_signed.abs()
        interp_scores, assigned_concepts = corr_matrix.max(dim=1)

        return {
            "corr_matrix": corr_matrix,
            "corr_matrix_signed": corr_matrix_signed,
            "interp_scores": interp_scores,
            "assigned_concepts": assigned_concepts,
        }

    @staticmethod
    def compute_assignment_distribution(
        assigned_concepts: torch.Tensor,
        concept_dim: int,
        normalize: bool = True,
    ) -> torch.Tensor:
        """
        Distribution from hard concept assignments.
        """
        assignments = assigned_concepts.detach().cpu().long()
        counts = torch.bincount(assignments, minlength=concept_dim).float()
        if normalize and counts.sum() > 0:
            counts = counts / counts.sum()
        return counts

    @staticmethod
    def compute_soft_mass_distribution(
        concept_mass: torch.Tensor,
        normalize: bool = True,
    ) -> torch.Tensor:
        """
        Distribution from OT soft concept masses.
        """
        mass = concept_mass.detach().cpu().float()
        if normalize and mass.sum() > 0:
            mass = mass / mass.sum()
        return mass

    @staticmethod
    def compute_neuron_concept_distribution(
        assigned_concepts: torch.Tensor,
        model: SparseAutoencoder,
        concept_dim: int,
        normalize: bool = True,
    ) -> torch.Tensor:
        """
        Count (or normalized) distribution of active neurons over concepts.
        """
        mask = _active_mask(model)
        active_assignments = assigned_concepts.detach().cpu()[mask]
        return LatentAnalyzer.compute_assignment_distribution(
            assigned_concepts=active_assignments,
            concept_dim=concept_dim,
            normalize=normalize,
        )

    @staticmethod
    def plot_neuron_concept_distribution(
        distribution: torch.Tensor, concept_names: List[str], title: str = ""
    ):
        fig, ax = plt.subplots(figsize=(6, 3))
        x = np.arange(len(distribution))
        cmap = plt.get_cmap("tab20")
        colors = cmap.colors[: len(distribution)]
        ax.bar(x, distribution.numpy(), color=colors)
        ax.set_xticks(x)
        ax.set_xticklabels(concept_names, rotation=45, ha="right")
        ax.set_ylabel("Fraction of active neurons")
        if title:
            ax.set_title(title)
        fig.tight_layout()
        return fig

    # -------------------------
    # Quantitative metrics
    # -------------------------
    def evaluate_latent_metrics(
        self,
        pretrained_sae: SparseAutoencoder,
        loader,
        num_keep: Optional[int] = None,
        alpha: float = 10.0,
        max_batches_interp: Optional[int] = None,
        max_batches_proto: Optional[int] = None,
    ) -> LatentMetrics:
        metrics = ConceptBottleneckSAE.score_and_prune_pretrained_sae(
            pretrained_sae=pretrained_sae,
            loader=loader,
            device=self.device,
            num_keep=num_keep or pretrained_sae.latent_dim,
            alpha=alpha,
            max_batches_interp=max_batches_interp,
            max_batches_proto=max_batches_proto,
        )
        cav_metrics = self.compute_cav_interpretability_scores(
            pretrained_sae=pretrained_sae,
            loader=loader,
            max_batches=max_batches_interp,
        )
        basic_metrics = self.compute_basic_interpretability_scores(
            pretrained_sae=pretrained_sae,
            loader=loader,
            max_batches=max_batches_interp,
        )
        return LatentMetrics(
            interp_scores=metrics["interp_scores"],
            steer_scores=metrics["steer_scores"],
            combined_scores=metrics["combined_scores"],
            assigned_concepts=metrics["assigned_concepts"],
            concept_prototypes=metrics["concept_prototypes"],
            cav_proto_interp_scores=cav_metrics["cav_proto_interp_scores"],
            cav_svm_interp_scores=cav_metrics["cav_svm_interp_scores"],
            basic_interp_scores=basic_metrics["interp_scores"],
            basic_assigned_concepts=basic_metrics["assigned_concepts"],
            basic_corr_matrix=basic_metrics["corr_matrix"],
        )

    # -------------------------
    # UMAP visualization
    # -------------------------
    def plot_umap(
        self,
        model,
        loader,
        concept_names: Optional[List[str]] = None,
        latent_key: Optional[str] = None,
        max_samples: int = 5000,
        max_batches: Optional[int] = None,
        seed: int = 42,
    ):
        if umap is None:
            raise ImportError("umap-learn is not installed. pip install umap-learn")

        Z, C, key = self.collect_latents_and_concepts(model, loader, latent_key, max_batches)
        if len(Z) > max_samples:
            rng = torch.Generator().manual_seed(seed)
            idx = torch.randperm(len(Z), generator=rng)[:max_samples]
            Z = Z[idx]
            C = C[idx]

        reducer = umap.UMAP(metric="cosine", random_state=seed)
        Z_umap = reducer.fit_transform(Z.numpy())

        if concept_names is None:
            concept_names = [f"c{i}" for i in range(C.shape[1])]

        fig, ax = plt.subplots(1, 1, figsize=(6, 5))
        # color by argmax concept
        labels = C.argmax(dim=1).numpy()
        scatter = ax.scatter(Z_umap[:, 0], Z_umap[:, 1], c=labels, cmap="tab10", s=6, alpha=0.8)
        handles, _ = scatter.legend_elements(num=len(concept_names))
        ax.legend(handles, concept_names, title="Concept")
        ax.set_title(f"UMAP of {key} (cosine)")
        ax.set_xlabel("UMAP-1")
        ax.set_ylabel("UMAP-2")
        fig.tight_layout()
        return fig

    # -------------------------
    # CAV density projection
    # -------------------------
    def plot_cav_density(
        self,
        model,
        loader,
        concept_names: List[str],
        latent_key: Optional[str] = None,
        max_batches: Optional[int] = None,
        bins: int = 50,
        cont_bins: int = 10,
        binary_threshold: float = 0.5,
    ):
        """
        For each concept, plot projection densities on its CAV.
          - Binary concepts: present vs absent.
          - Continuous concepts: discretize into `cont_bins` bins and plot all densities.
        """
        Z, C, key = self.collect_latents_and_concepts(model, loader, latent_key, max_batches)
        concept_dim = C.shape[1]

        # simple CAV: weighted mean prototype for each concept
        prototypes = []
        for k in range(concept_dim):
            weights = C[:, k].unsqueeze(1)  # [N,1]
            proto = (weights * Z).sum(dim=0) / (weights.sum() + 1e-8)
            proto = proto / (proto.norm() + 1e-8)
            prototypes.append(proto)
        prototypes = torch.stack(prototypes, dim=0)  # [concept_dim, latent_dim]

        # project each sample onto each CAV
        projections = (Z @ prototypes.T)  # [N, concept_dim]

        fig, axes = plt.subplots(concept_dim, 1, figsize=(6, 2.3 * concept_dim), sharex=True)
        if concept_dim == 1:
            axes = [axes]
        for k, ax in enumerate(axes):
            cname = concept_names[k] if k < len(concept_names) else f"c{k}"
            concept_vals = C[:, k].numpy()

            proj = projections[:, k].numpy()

            unique_vals = np.unique(concept_vals)
            if unique_vals.size <= 3:  # binary / one-hot
                mask_pos = concept_vals > binary_threshold
                mask_neg = ~mask_pos
                sns.kdeplot(proj[mask_pos], ax=ax, color="darkorange", label=f"{cname}: present", bw_adjust=1.0)
                sns.kdeplot(proj[mask_neg], ax=ax, color="steelblue", label=f"{cname}: absent", bw_adjust=1.0)
            else:
                bins_edges = np.linspace(concept_vals.min(), concept_vals.max(), cont_bins + 1)
                cmap = plt.get_cmap("viridis")
                for b in range(cont_bins):
                    mask = (concept_vals >= bins_edges[b]) & (concept_vals < bins_edges[b + 1])
                    if not mask.any():
                        continue
                    color = cmap(b / max(cont_bins - 1, 1))
                    sns.kdeplot(
                        proj[mask],
                        ax=ax,
                        color=color,
                        label=f"{bins_edges[b]:.2f}–{bins_edges[b+1]:.2f}",
                        bw_adjust=1.0,
                    )

            ax.set_title(f"CAV density for {cname} ({key})")
            ax.set_xlabel("Projection value")
            ax.set_ylabel("Density")
            ax.legend()

        fig.tight_layout()
        return fig

    # -------------------------
    # Conditional generation helper (CBSAE only)
    # -------------------------
    @torch.no_grad()
    def conditional_generate_cbsae(
        self,
        cbsae: ConceptBottleneckSAE,
        concept_values: torch.Tensor,
    ) -> torch.Tensor:
        if not hasattr(cbsae, "generate_from_concepts"):
            raise ValueError("Model does not support concept-based generation.")
        return cbsae.generate_from_concepts(concept_values.to(self.device))


if __name__ == "__main__":
    print("baseline_analysis provides LatentAnalyzer for metrics and visualization.")
