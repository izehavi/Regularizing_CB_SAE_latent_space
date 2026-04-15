import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["ConvEncoder64", "ConvDecoder64", "Autoencoder"]


class ConvEncoder64(nn.Module):
    """Lightweight encoder for 64x64 grayscale images."""

    def __init__(self, in_channels: int = 1, hidden_dim: int = 256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),  # 64 -> 32
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),           # 32 -> 16
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),          # 16 -> 8
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),         # 8 -> 4
            nn.ReLU(inplace=True),
        )
        self.fc = nn.Linear(256 * 4 * 4, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        h = h.flatten(start_dim=1)
        return self.fc(h)


class ConvDecoder64(nn.Module):
    """Decoder that mirrors ConvEncoder64."""

    def __init__(self, out_channels: int = 1, latent_dim: int = 256):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 256 * 4 * 4)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),  # 4 -> 8
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),   # 8 -> 16
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),    # 16 -> 32
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, out_channels, kernel_size=4, stride=2, padding=1),  # 32 -> 64
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z)
        h = h.view(z.size(0), 256, 4, 4)
        return self.deconv(h)


class Autoencoder(nn.Module):
    """
    Baseline convolutional autoencoder used in stage 1 of the pipeline.

    Optionally exposes a concept head on the hidden representation to
    align with downstream interpretability objectives.
    """

    def __init__(
        self,
        in_channels: int = 1,
        hidden_dim: int = 256,
        concept_dim: int | None = None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.concept_dim = concept_dim

        self.image_encoder = ConvEncoder64(in_channels=in_channels, hidden_dim=hidden_dim)
        self.image_decoder = ConvDecoder64(out_channels=in_channels, latent_dim=hidden_dim)
        self.concept_head = (
            nn.Linear(hidden_dim, concept_dim) if concept_dim is not None else None
        )

    # -------------------------
    # Core transforms
    # -------------------------
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.image_encoder(x)

    def decode(self, h: torch.Tensor) -> torch.Tensor:
        return self.image_decoder(h)

    # -------------------------
    # Forward
    # -------------------------
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor | None]:
        h = self.encode(x)
        x_logits = self.decode(h)
        x_rec = torch.sigmoid(x_logits)

        concept_logits = self.concept_head(h) if self.concept_head is not None else None

        return {
            "x_logits": x_logits,
            "x_rec": x_rec,
            "h": h,
            "concept_logits": concept_logits,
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

    def concept_loss(
        self,
        h: torch.Tensor,
        y_binary: torch.Tensor,
        y_continuous: torch.Tensor,
        lambda_weight: float = 1.0,
    ) -> torch.Tensor:
        if self.concept_head is None:
            raise ValueError("Concept head is not defined; set concept_dim in the constructor.")

        y_pred = self.concept_head(h)
        num_binary = y_binary.shape[1]
        y_pred_binary = y_pred[:, :num_binary]
        y_pred_continuous = y_pred[:, num_binary:]

        loss_bin = F.binary_cross_entropy_with_logits(y_pred_binary, y_binary)
        loss_cont = F.mse_loss(y_pred_continuous, y_continuous)
        return loss_bin + lambda_weight * loss_cont

    # -------------------------
    # Utilities
    # -------------------------
    def freeze(self) -> None:
        for p in self.parameters():
            p.requires_grad = False

    def unfreeze(self) -> None:
        for p in self.parameters():
            p.requires_grad = True
