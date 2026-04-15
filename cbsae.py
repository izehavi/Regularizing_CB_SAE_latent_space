import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from sae import SparseAutoencoder
from ot_pruning import solve_unbalanced_ot_kl, round_ot_plan

__all__ = ["ConceptBottleneckSAE"]


class ConceptBottleneckSAE(nn.Module):
    """
    CB-SAE: retained sparse AE branch + trainable concept bottleneck branch.

    Structure:
      x -> frozen SAE image encoder -> h
        -> frozen SAE latent encoder/decoder (masked) -> h_sae
        -> concept encoder/decoder -> h_cb
        -> h_hat = h_sae + h_cb -> frozen SAE image decoder -> x_hat
    """

    def __init__(
        self,
        pretrained_sae: SparseAutoencoder,
        concept_dim: int = 7,
        cb_topk: int | None = None,
        freeze_sae: bool = True,
    ):
        super().__init__()

        self.hidden_dim = pretrained_sae.hidden_dim
        self.latent_dim = pretrained_sae.latent_dim
        self.concept_dim = concept_dim
        self.cb_topk = cb_topk

        # Copy SAE modules
        self.image_encoder = copy.deepcopy(pretrained_sae.image_encoder)
        self.latent_encoder = copy.deepcopy(pretrained_sae.latent_encoder)
        self.latent_decoder = copy.deepcopy(pretrained_sae.latent_decoder)
        self.image_decoder = copy.deepcopy(pretrained_sae.image_decoder)

        self.register_buffer(
            "active_mask",
            pretrained_sae.active_mask.detach().clone().float(),
        )

        self.sae_topk = pretrained_sae.topk
        self.sae_use_relu = pretrained_sae.use_relu

        # Concept bottleneck branch
        self.concept_encoder = nn.Linear(self.hidden_dim, concept_dim)
        self.concept_decoder = nn.Linear(concept_dim, self.hidden_dim)

        nn.init.normal_(self.concept_encoder.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.concept_encoder.bias)
        nn.init.zeros_(self.concept_decoder.weight)
        nn.init.zeros_(self.concept_decoder.bias)

        if freeze_sae:
            for module in [
                self.image_encoder,
                self.latent_encoder,
                self.latent_decoder,
                self.image_decoder,
            ]:
                for p in module.parameters():
                    p.requires_grad = False

    # -------------------------
    # SAE retained branch
    # -------------------------
    def sae_sparse_activation(self, z_pre: torch.Tensor) -> torch.Tensor:
        z = F.relu(z_pre) if self.sae_use_relu else z_pre

        if self.sae_topk is None or self.sae_topk >= z.size(1):
            return z

        values, indices = torch.topk(z, k=self.sae_topk, dim=1)
        z_sparse = torch.zeros_like(z)
        z_sparse.scatter_(1, indices, values)
        return z_sparse

    def encode_sae_branch(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_pre = self.latent_encoder(h)
        z = self.sae_sparse_activation(z_pre)
        z = z * self.active_mask.unsqueeze(0)
        h_sae = self.latent_decoder(z)
        return z_pre, z, h_sae

    # -------------------------
    # CB branch
    # -------------------------
    def cb_sparse_activation(self, c: torch.Tensor) -> torch.Tensor:
        if self.cb_topk is None or self.cb_topk >= c.size(1):
            return c

        values, indices = torch.topk(c, k=self.cb_topk, dim=1)
        c_sparse = torch.zeros_like(c)
        c_sparse.scatter_(1, indices, values)
        return c_sparse

    def encode_cb_branch(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c = self.concept_encoder(h)
        c_sparse = self.cb_sparse_activation(c)
        h_cb = self.concept_decoder(c_sparse)
        return c, c_sparse, h_cb

    # -------------------------
    # Forward
    # -------------------------
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.image_encoder(x)

        z_pre, z, h_sae = self.encode_sae_branch(h)
        c, c_sparse, h_cb = self.encode_cb_branch(h)

        h_hat = h_sae + h_cb

        x_logits = self.image_decoder(h_hat)
        x_rec = torch.sigmoid(x_logits)

        c_reenc = self.concept_encoder(h_hat)

        concept_pred = torch.sigmoid(c)
        concept_reenc_pred = torch.sigmoid(c_reenc)

        return {
            "x_logits": x_logits,
            "x_rec": x_rec,
            "h": h,
            "h_sae": h_sae,
            "h_cb": h_cb,
            "h_hat": h_hat,
            "z_pre": z_pre,
            "z": z,
            "c": c,
            "c_sparse": c_sparse,
            "c_reenc": c_reenc,
            "concept_pred": concept_pred,
            "concept_reenc_pred": concept_reenc_pred,
            "active_mask": self.active_mask,
        }

    # -------------------------
    # Losses
    # -------------------------
    @staticmethod
    def reconstruction_loss(
        x_logits: torch.Tensor, x_target: torch.Tensor, reduction: str = "mean"
    ) -> torch.Tensor:
        if reduction == "mean":
            return F.binary_cross_entropy_with_logits(x_logits, x_target, reduction="mean")
        return F.binary_cross_entropy_with_logits(x_logits, x_target, reduction="none")

    @staticmethod
    def concept_loss(concept_logits: torch.Tensor, concept_target: torch.Tensor, shape_dims: int = 3) -> torch.Tensor:
        shape_logits = concept_logits[:, :shape_dims]
        shape_target = concept_target[:, :shape_dims]

        cont_logits = concept_logits[:, shape_dims:]
        cont_target = concept_target[:, shape_dims:]

        loss_shape = F.binary_cross_entropy_with_logits(shape_logits, shape_target)
        cont_pred = torch.sigmoid(cont_logits)
        loss_cont = F.mse_loss(cont_pred, cont_target)

        return loss_shape + loss_cont

    @staticmethod
    def sparsity_loss(c_sparse: torch.Tensor) -> torch.Tensor:
        return c_sparse.abs().mean()

    @torch.no_grad()
    def generate_from_concepts(self, concept_values: torch.Tensor, batch_size: int | None = None) -> torch.Tensor:
        device = next(self.parameters()).device
        concept_values = concept_values.to(device).float()

        if batch_size is not None and concept_values.size(0) != batch_size:
            raise ValueError("batch_size does not match concept_values")

        c_sparse = self.cb_sparse_activation(concept_values)
        h_cb = self.concept_decoder(c_sparse)

        x_logits = self.image_decoder(h_cb)
        return torch.sigmoid(x_logits)

    # =========================================================
    # pruning utilities
    # =========================================================
    @staticmethod
    def _l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
        return x / (x.norm(dim=dim, keepdim=True) + eps)

    @staticmethod
    @torch.no_grad()
    def compute_concept_prototypes(
        pretrained_sae: SparseAutoencoder,
        loader,
        device: torch.device | str,
        max_batches: int | None = None,
    ) -> torch.Tensor:
        """
        Prototype_k = weighted mean hidden embedding, using concept value c_k as weight.
        Returns tensor of shape [concept_dim, hidden_dim].
        """
        pretrained_sae.eval()
        device = torch.device(device)

        proto_sum = None
        weight_sum = None

        for b_idx, batch in enumerate(loader):
            if max_batches is not None and b_idx >= max_batches:
                break

            x = batch["image"].to(device)
            concepts = batch["concepts"].to(device).float()

            h = pretrained_sae.encode_image(x)

            if proto_sum is None:
                concept_dim = concepts.size(1)
                hidden_dim = h.size(1)
                proto_sum = torch.zeros(concept_dim, hidden_dim, device=device)
                weight_sum = torch.zeros(concept_dim, 1, device=device)

            weights = concepts.transpose(0, 1)
            proto_sum += weights @ h
            weight_sum += weights.sum(dim=1, keepdim=True)

        if proto_sum is None:
            raise ValueError("No batch collected in compute_concept_prototypes.")

        prototypes = proto_sum / (weight_sum + 1e-8)
        return ConceptBottleneckSAE._l2_normalize(prototypes, dim=1)

    @staticmethod
    @torch.no_grad()
    def compute_interpretability_scores(
        pretrained_sae: SparseAutoencoder,
        loader,
        device: torch.device | str,
        max_batches: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Interpretability score for each sparse latent neuron:
          - collect activations z[:, j] over the dataset
          - compare to each concept profile with cosine similarity
          - use absolute cosine for interpretability/assignment
          - take the best absolute similarity as I_j
        """
        pretrained_sae.eval()
        device = torch.device(device)

        z_list = []
        c_list = []

        for b_idx, batch in enumerate(loader):
            if max_batches is not None and b_idx >= max_batches:
                break

            x = batch["image"].to(device)
            concepts = batch["concepts"].to(device).float()

            out = pretrained_sae(x, use_sparse_latent=True)
            z = out["z"]

            z_list.append(z.detach().cpu())
            c_list.append(concepts.detach().cpu())

        if len(z_list) == 0:
            raise ValueError("No batch collected in compute_interpretability_scores.")

        Z = torch.cat(z_list, dim=0)   # [N, latent_dim]
        C = torch.cat(c_list, dim=0)   # [N, concept_dim]

        Zt = ConceptBottleneckSAE._l2_normalize(Z.transpose(0, 1), dim=1)
        Ct = ConceptBottleneckSAE._l2_normalize(C.transpose(0, 1), dim=1)

        sim_matrix_signed = Zt @ Ct.transpose(0, 1)  # [latent_dim, concept_dim]
        sim_matrix = sim_matrix_signed.abs()
        interp_scores, assigned_concepts = sim_matrix.max(dim=1)

        return {
            "interp_scores": interp_scores.to(device),
            "assigned_concepts": assigned_concepts.to(device),
            "sim_matrix": sim_matrix.to(device),
            "sim_matrix_signed": sim_matrix_signed.to(device),
        }

    @staticmethod
    @torch.no_grad()
    def compute_basic_interpretability_scores(
        pretrained_sae: SparseAutoencoder,
        loader,
        device: torch.device | str,
        max_batches: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Basic/article-style interpretability:
          - standardize neuron activations and concepts over samples
          - compute correlation matrix corr(neuron_j, concept_k)
          - use absolute correlation for interpretability/assignment
          - score/assignment via max over concepts for each neuron
        """
        pretrained_sae.eval()
        device = torch.device(device)

        z_list = []
        c_list = []
        for b_idx, batch in enumerate(loader):
            if max_batches is not None and b_idx >= max_batches:
                break
            x = batch["image"].to(device)
            concepts = batch["concepts"].to(device).float()
            out = pretrained_sae(x, use_sparse_latent=True)
            z = out["z"]
            z_list.append(z.detach().cpu())
            c_list.append(concepts.detach().cpu())

        if len(z_list) == 0:
            raise ValueError("No batch collected in compute_basic_interpretability_scores.")

        z_all = torch.cat(z_list, dim=0)  # [N, D]
        c_all = torch.cat(c_list, dim=0)  # [N, C]

        z_std = z_all.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-8)
        c_std = c_all.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-8)
        z_s = (z_all - z_all.mean(dim=0, keepdim=True)) / z_std
        c_s = (c_all - c_all.mean(dim=0, keepdim=True)) / c_std

        corr_matrix_signed = (z_s.t() @ c_s) / max(z_s.shape[0], 1)  # [D, C]
        corr_matrix = corr_matrix_signed.abs()
        interp_scores, assigned_concepts = corr_matrix.max(dim=1)

        return {
            "interp_scores": interp_scores.to(device),
            "assigned_concepts": assigned_concepts.to(device),
            "corr_matrix": corr_matrix.to(device),
            "corr_matrix_signed": corr_matrix_signed.to(device),
        }

    @staticmethod
    @torch.no_grad()
    def compute_steerability_scores(
        pretrained_sae: SparseAutoencoder,
        concept_prototypes: torch.Tensor,
        assigned_concepts: torch.Tensor,
        device: torch.device | str,
        alpha: float = 10.0,
    ) -> torch.Tensor:
        """
        Steerability via single-neuron intervention.
        Uses absolute cosine alignment with the target concept prototype so
        strongly inverse-aligned neurons are still scored as steerable.
        """
        pretrained_sae.eval()
        device = torch.device(device)

        latent_dim = pretrained_sae.latent_dim

        z_unit = torch.zeros(latent_dim, latent_dim, device=device)
        idx = torch.arange(latent_dim, device=device)
        z_unit[idx, idx] = alpha

        active_mask = pretrained_sae.active_mask.to(device).unsqueeze(0)
        z_unit = z_unit * active_mask

        h_rec = pretrained_sae.decode_sparse(z_unit)
        x_logits = pretrained_sae.decode_image(h_rec)
        x_gen = torch.sigmoid(x_logits)

        h_gen = pretrained_sae.encode_image(x_gen)
        h_gen = ConceptBottleneckSAE._l2_normalize(h_gen, dim=1)

        target_proto = concept_prototypes[assigned_concepts]
        steer_signed = (h_gen * target_proto).sum(dim=1)
        return steer_signed.abs()

    @staticmethod
    @torch.no_grad()
    def score_and_prune_pretrained_sae(
        pretrained_sae: SparseAutoencoder,
        loader,
        device: torch.device | str,
        num_keep: int,
        alpha: float = 10.0,
        max_batches_interp: int | None = None,
        max_batches_proto: int | None = None,
    ) -> dict[str, torch.Tensor | int]:
        """
        Full pruning pipeline:
          1) interpretability scores
          2) concept prototypes
          3) steerability scores
          4) keep top-k neurons by combined score
        """
        interp_info = ConceptBottleneckSAE.compute_interpretability_scores(
            pretrained_sae=pretrained_sae,
            loader=loader,
            device=device,
            max_batches=max_batches_interp,
        )
        interp_scores = interp_info["interp_scores"]
        assigned_concepts = interp_info["assigned_concepts"]

        concept_prototypes = ConceptBottleneckSAE.compute_concept_prototypes(
            pretrained_sae=pretrained_sae,
            loader=loader,
            device=device,
            max_batches=max_batches_proto,
        )

        steer_scores = ConceptBottleneckSAE.compute_steerability_scores(
            pretrained_sae=pretrained_sae,
            concept_prototypes=concept_prototypes,
            assigned_concepts=assigned_concepts,
            device=device,
            alpha=alpha,
        )

        combined_scores = interp_scores + steer_scores

        pretrained_sae.prune_from_scores(combined_scores, num_keep=num_keep)

        return {
            "interp_scores": interp_scores,
            "steer_scores": steer_scores,
            "combined_scores": combined_scores,
            "assigned_concepts": assigned_concepts,
            "concept_prototypes": concept_prototypes,
            "num_active_after_pruning": pretrained_sae.num_active_neurons(),
        }

    @staticmethod
    @torch.no_grad()
    def score_and_prune_pretrained_sae_ot(
        pretrained_sae: SparseAutoencoder,
        loader,
        device: torch.device | str,
        num_keep: int,
        q: torch.Tensor | None = None,
        eps: float = 0.05,
        tau: float = 1.0,
        max_iter: int = 500,
        tol: float = 1e-6,
        alpha: float = 10.0,
        max_batches_interp: int | None = None,
        max_batches_proto: int | None = None,
        utility_mode: str = "interp_plus_steer",
        utility_structure: str = "dense",
        assignment_mode: str = "basic_corr",
        stable: bool = True,
        return_diagnostics: bool = True,
    ) -> dict[str, torch.Tensor | int | dict]:
        """
        OT-based pruning with trash concept and exact K_keep rounding.

        Utility matrix options:
          - "interp_only": uses sim_matrix from interpretability
          - "interp_plus_steer": sim_matrix + steer_score per neuron
        Utility structure options:
          - "dense": keep full [N, C] utility
          - "assigned_only": only the assigned concept entry is non-zero per neuron
        Assignment mode options:
          - "cosine": assignment from cosine-based interpretability
          - "basic_corr": assignment from basic correlation metric (same as analysis plot)
        """
        interp_info = ConceptBottleneckSAE.compute_interpretability_scores(
            pretrained_sae=pretrained_sae,
            loader=loader,
            device=device,
            max_batches=max_batches_interp,
        )
        interp_scores_cos = interp_info["interp_scores"]
        assigned_concepts_cos = interp_info["assigned_concepts"]
        sim_matrix_cos = interp_info["sim_matrix"]  # [N, C]

        basic_info = ConceptBottleneckSAE.compute_basic_interpretability_scores(
            pretrained_sae=pretrained_sae,
            loader=loader,
            device=device,
            max_batches=max_batches_interp,
        )
        interp_scores_basic = basic_info["interp_scores"]
        assigned_concepts_basic = basic_info["assigned_concepts"]
        sim_matrix_basic = basic_info["corr_matrix"]  # [N, C]

        if assignment_mode == "cosine":
            interp_scores = interp_scores_cos
            assigned_concepts = assigned_concepts_cos
            sim_matrix = sim_matrix_cos
        elif assignment_mode == "basic_corr":
            interp_scores = interp_scores_basic
            assigned_concepts = assigned_concepts_basic
            sim_matrix = sim_matrix_basic
        else:
            raise ValueError("assignment_mode must be 'cosine' or 'basic_corr'")

        concept_prototypes = ConceptBottleneckSAE.compute_concept_prototypes(
            pretrained_sae=pretrained_sae,
            loader=loader,
            device=device,
            max_batches=max_batches_proto,
        )

        steer_scores = ConceptBottleneckSAE.compute_steerability_scores(
            pretrained_sae=pretrained_sae,
            concept_prototypes=concept_prototypes,
            assigned_concepts=assigned_concepts,
            device=device,
            alpha=alpha,
        )

        if utility_mode == "interp_only":
            base_utility = sim_matrix
            assigned_value = interp_scores
        elif utility_mode == "interp_plus_steer":
            base_utility = sim_matrix + steer_scores.unsqueeze(1)
            assigned_value = interp_scores + steer_scores
        else:
            raise ValueError("utility_mode must be 'interp_only' or 'interp_plus_steer'")

        if utility_structure == "dense":
            s_real = base_utility
        elif utility_structure == "assigned_only":
            s_real = torch.zeros_like(base_utility)
            row_idx = torch.arange(s_real.size(0), device=s_real.device)
            s_real[row_idx, assigned_concepts] = assigned_value
        else:
            raise ValueError("utility_structure must be 'dense' or 'assigned_only'")

        ot_out = solve_unbalanced_ot_kl(
            s_real=s_real,
            k_keep=num_keep,
            q=q,
            eps=eps,
            tau=tau,
            max_iter=max_iter,
            tol=tol,
            stable=stable,
            return_diagnostics=return_diagnostics,
        )

        rounded = round_ot_plan(ot_out["P"], k_keep=num_keep)
        keep_idx = rounded["kept_indices"]

        new_mask = torch.zeros_like(pretrained_sae.active_mask)
        if keep_idx.numel() > 0:
            new_mask[keep_idx.to(new_mask.device)] = 1.0
        pretrained_sae.set_pruning_mask(new_mask)

        out: dict[str, torch.Tensor | int | dict] = {
            "interp_scores": interp_scores,
            "steer_scores": steer_scores,
            "assigned_concepts": assigned_concepts,
            "sim_matrix": sim_matrix,
            "interp_scores_cosine": interp_scores_cos,
            "assigned_concepts_cosine": assigned_concepts_cos,
            "sim_matrix_cosine": sim_matrix_cos,
            "interp_scores_basic": interp_scores_basic,
            "assigned_concepts_basic": assigned_concepts_basic,
            "sim_matrix_basic": sim_matrix_basic,
            "assignment_mode": assignment_mode,
            "ot_s_real": s_real,
            "concept_prototypes": concept_prototypes,
            "ot_plan": ot_out["P"],
            "ot_a": ot_out["a"],
            "ot_b": ot_out["b"],
            "ot_u": ot_out["u"],
            "ot_v": ot_out["v"],
            "ot_row_err": torch.tensor(float(ot_out["row_err"]), device=sim_matrix.device),
            "ot_col_err": torch.tensor(float(ot_out["col_err"]), device=sim_matrix.device),
            "ot_retained_mass": ot_out["retained_mass"],
            "ot_concept_mass": ot_out["concept_mass"],
            "ot_trash_mass": ot_out["trash_mass"],
            "ot_objective": ot_out["objective"],
            "ot_utility": ot_out["utility"],
            "ot_entropy": ot_out["entropy"],
            "ot_kl": ot_out["kl"],
            "kept_indices": keep_idx,
            "pruned_indices": rounded["pruned_indices"],
            "assigned_concepts_for_kept": rounded["assigned_concepts_for_kept"],
            "num_active_after_pruning": pretrained_sae.num_active_neurons(),
        }
        if return_diagnostics and "diagnostics" in ot_out:
            out["ot_diagnostics"] = ot_out["diagnostics"]  # type: ignore[assignment]
        return out
