import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from ae import Autoencoder, ConvEncoder64, ConvDecoder64

__all__ = ["SparseAutoencoder"]


class SparseAutoencoder(nn.Module):
    """
    Two-stage sparse autoencoder.

    Stage 1 (image backbone):
        x -> image_encoder -> h -> image_decoder -> x_hat

    Stage 2 (sparse latent):
        h -> latent_encoder -> z -> latent_decoder -> h_rec -> image_decoder -> x_hat
    """

    def __init__(
        self,
        in_channels: int = 1,
        hidden_dim: int = 256,
        latent_dim: int = 512,
        topk: int | None = 16,
        concept_dim: int = 7,
        use_relu: bool = True,
        backbone: Autoencoder | None = None,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.topk = topk
        self.use_relu = use_relu
        self.concept_dim = concept_dim

        # Image backbone
        if backbone is not None:
            self.image_encoder = copy.deepcopy(backbone.image_encoder)
            self.image_decoder = copy.deepcopy(backbone.image_decoder)
            if backbone.concept_head is not None:
                self.classifier_hidden = copy.deepcopy(backbone.concept_head)
            else:
                self.classifier_hidden = nn.Linear(hidden_dim, concept_dim)
        else:
            self.image_encoder = ConvEncoder64(in_channels=in_channels, hidden_dim=hidden_dim)
            self.image_decoder = ConvDecoder64(out_channels=in_channels, latent_dim=hidden_dim)
            self.classifier_hidden = nn.Linear(hidden_dim, concept_dim)

        # Sparse bottleneck
        mid_dim = int((hidden_dim + latent_dim) / 2)
        self.latent_encoder = nn.Sequential(
            nn.Linear(hidden_dim, mid_dim),
            nn.ReLU(inplace=True),
            nn.Linear(mid_dim, latent_dim),
        )
        self.latent_decoder = nn.Sequential(
            nn.Linear(latent_dim, mid_dim),
            nn.ReLU(inplace=True),
            nn.Linear(mid_dim, hidden_dim),
        )

        # Concept head in latent space
        self.classifier_latent = nn.Linear(latent_dim, concept_dim)

        # 1 = active neuron, 0 = pruned neuron
        self.register_buffer("active_mask", torch.ones(latent_dim, dtype=torch.float32))

    # -------------------------------------------------
    # Freeze / unfreeze utilities for two-stage training
    # -------------------------------------------------
    def freeze_image_backbone(self) -> None:
        for module in [self.image_encoder, self.image_decoder, self.classifier_hidden]:
            for p in module.parameters():
                p.requires_grad = False

    def unfreeze_image_backbone(self) -> None:
        for module in [self.image_encoder, self.image_decoder, self.classifier_hidden]:
            for p in module.parameters():
                p.requires_grad = True

    def freeze_sparse_bottleneck(self) -> None:
        for module in [self.latent_encoder, self.latent_decoder, self.classifier_latent]:
            for p in module.parameters():
                p.requires_grad = False

    def unfreeze_sparse_bottleneck(self) -> None:
        for module in [self.latent_encoder, self.latent_decoder, self.classifier_latent]:
            for p in module.parameters():
                p.requires_grad = True

    # -------------------------------------------------
    # Core transforms
    # -------------------------------------------------
    def sparse_activation(self, z_pre: torch.Tensor) -> torch.Tensor:
        z = F.relu(z_pre) if self.use_relu else z_pre

        if self.topk is None or self.topk >= z.size(1):
            return z

        values, indices = torch.topk(z, k=self.topk, dim=1)
        z_sparse = torch.zeros_like(z)
        z_sparse.scatter_(1, indices, values)
        return z_sparse

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        return self.image_encoder(x)

    def decode_image(self, h: torch.Tensor) -> torch.Tensor:
        return self.image_decoder(h)

    def encode_sparse(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_pre = self.latent_encoder(h)
        z = self.sparse_activation(z_pre)
        z = z * self.active_mask.unsqueeze(0)
        return z_pre, z

    def decode_sparse(self, z: torch.Tensor) -> torch.Tensor:
        return self.latent_decoder(z)

    # -------------------------------------------------
    # Forward
    # -------------------------------------------------
    def forward(self, x: torch.Tensor, use_sparse_latent: bool = True) -> dict[str, torch.Tensor | None]:
        h = self.encode_image(x)

        if use_sparse_latent:
            z_pre, z = self.encode_sparse(h)
            h_decoded = self.decode_sparse(z)
            path = "sparse_latent"
        else:
            z_pre = None
            z = None
            h_decoded = h
            path = "image_only"

        x_logits = self.decode_image(h_decoded)
        x_rec = torch.sigmoid(x_logits)

        hidden_logits = self.classifier_hidden(h) if self.classifier_hidden is not None else None
        latent_logits = self.classifier_latent(z) if z is not None else None

        return {
            "x_logits": x_logits,
            "x_rec": x_rec,
            "h": h,
            "h_decoded": h_decoded,
            "z_pre": z_pre,
            "z": z,
            "hidden_logits": hidden_logits,
            "latent_logits": latent_logits,
            "active_mask": self.active_mask,
            "path": path,
        }

    # -------------------------------------------------
    # Losses
    # -------------------------------------------------
    @staticmethod
    def reconstruction_loss(
        x_logits: torch.Tensor, x_target: torch.Tensor, reduction: str = "mean"
    ) -> torch.Tensor:
        if reduction == "mean":
            return F.binary_cross_entropy_with_logits(x_logits, x_target, reduction="mean")
        return F.binary_cross_entropy_with_logits(x_logits, x_target, reduction="none")

    @staticmethod
    def sparsity_loss(z: torch.Tensor | None, mode: str = "l1") -> torch.Tensor:
        if z is None:
            return torch.tensor(0.0, device="cpu")
        if mode == "l1":
            return z.abs().mean()
        raise ValueError(f"Unknown sparsity mode: {mode}")

    @staticmethod
    def representation_consistency_loss(rep_pred: torch.Tensor, rep_target: torch.Tensor) -> torch.Tensor:
        loss = F.mse_loss(rep_pred, rep_target)
        return torch.sqrt(loss + 1e-8)

    def cycle_consistency_loss(self, x: torch.Tensor, use_sparse_latent: bool = True) -> torch.Tensor:
        device = x.device
        h = self.encode_image(x)
        batch_size = h.size(0)

        indices = torch.randperm(batch_size, device=device)
        alpha = torch.rand((batch_size, 1), device=device)

        if not use_sparse_latent:
            h_shuffled = h[indices]
            h_interp = alpha * h + (1 - alpha) * h_shuffled

            x_logits_interp = self.decode_image(h_interp)
            x_rec_interp = torch.sigmoid(x_logits_interp)

            h_hat = self.encode_image(x_rec_interp)
            return self.representation_consistency_loss(h_hat, h_interp)

        z_pre, _ = self.encode_sparse(h)
        z_pre_shuffled = z_pre[indices]
        z_pre_interp = alpha * z_pre + (1 - alpha) * z_pre_shuffled

        z_interp = self.sparse_activation(z_pre_interp)
        z_interp = z_interp * self.active_mask.unsqueeze(0)

        h_interp = self.decode_sparse(z_interp)
        x_logits_interp = self.decode_image(h_interp)
        x_rec_interp = torch.sigmoid(x_logits_interp)

        h_hat = self.encode_image(x_rec_interp)
        z_pre_hat = self.latent_encoder(h_hat)

        return self.representation_consistency_loss(z_pre_hat, z_interp)

    def classifier_loss(
        self,
        representation: torch.Tensor,
        y_binary: torch.Tensor,
        y_continuous: torch.Tensor,
        space: str = "latent",
        lambda_weight: float = 1.0,
    ) -> torch.Tensor:
        if space == "hidden":
            if self.classifier_hidden is None:
                raise ValueError("Hidden classifier is not defined.")
            y_pred = self.classifier_hidden(representation)
        elif space == "latent":
            y_pred = self.classifier_latent(representation)
        else:
            raise ValueError("space must be 'hidden' or 'latent'")

        num_binary = y_binary.shape[1]
        y_pred_binary = y_pred[:, :num_binary]
        y_pred_continuous = y_pred[:, num_binary:]

        loss_bin = F.binary_cross_entropy_with_logits(y_pred_binary, y_binary)
        loss_cont = F.mse_loss(y_pred_continuous, y_continuous)

        return loss_bin + lambda_weight * loss_cont

    # -------------------------------------------------
    # Pruning
    # -------------------------------------------------
    def set_pruning_mask(self, mask: torch.Tensor) -> None:
        mask = mask.float().to(self.active_mask.device)
        if mask.numel() != self.latent_dim:
            raise ValueError(f"Mask must have size {self.latent_dim}, got {mask.numel()}")
        self.active_mask.data.copy_(mask)

    def prune_from_scores(self, scores: torch.Tensor, num_keep: int) -> None:
        if num_keep <= 0 or num_keep > self.latent_dim:
            raise ValueError(f"num_keep must be in [1, {self.latent_dim}]")

        scores = scores.detach().to(self.active_mask.device)
        _, keep_idx = torch.topk(scores, k=num_keep, largest=True)

        new_mask = torch.zeros_like(self.active_mask)
        new_mask[keep_idx] = 1.0
        self.set_pruning_mask(new_mask)

    def num_active_neurons(self) -> int:
        return int(self.active_mask.sum().item())

    # -------------------------------------------------
    # Convenience
    # -------------------------------------------------
    @classmethod
    def from_pretrained_autoencoder(
        cls, ae: Autoencoder, latent_dim: int = 512, topk: int | None = 16, use_relu: bool = True
    ) -> "SparseAutoencoder":
        """Utility to build a sparse AE on top of a trained baseline AE."""
        concept_dim = ae.concept_dim if ae.concept_dim is not None else 7
        return cls(
            in_channels=ae.in_channels,
            hidden_dim=ae.hidden_dim,
            latent_dim=latent_dim,
            topk=topk,
            concept_dim=concept_dim,
            use_relu=use_relu,
            backbone=ae,
        )
