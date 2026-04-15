"""
Baseline trainer: AE → SAE → prune → CBSAE on dSprites.

Usage (notebook):
    from trainer_baseline import TrainerBaseline
    trainer = TrainerBaseline()
    results = trainer.run()

CLI:
    python trainer_baseline.py
"""

from __future__ import annotations

import copy
import os
import random
from pathlib import Path
from urllib.request import urlretrieve
from typing import Dict, Tuple

import numpy as np
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset

from ae import Autoencoder
from sae import SparseAutoencoder
from cbsae import ConceptBottleneckSAE

# ----------------------------------------------------------------------------- 
# Reproducibility helpers
# ----------------------------------------------------------------------------- 


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------- 
# dSprites dataset + loaders (memory-safe)
# ----------------------------------------------------------------------------- 


class DSpritesDataset(Dataset):
    FACTOR_NAMES = ["color", "shape", "scale", "orientation", "posX", "posY"]

    def __init__(self, npz_path: Path):
        super().__init__()
        data = np.load(npz_path, allow_pickle=True, encoding="latin1")
        self.imgs = data["imgs"]
        self.latents_values = data["latents_values"]
        self.latents_classes = data["latents_classes"]
        self.metadata = data["metadata"][()]

        self.shape_col = 1
        self.cont_cols = [2, 3, 4, 5]

        self.shape_classes = np.sort(np.unique(self.latents_classes[:, self.shape_col]))
        self.shape_to_id = {c: i for i, c in enumerate(self.shape_classes)}
        self.n_shapes = len(self.shape_classes)

        cont_values = self.latents_values[:, self.cont_cols]
        self.cont_min = cont_values.min(axis=0).astype(np.float32)
        self.cont_max = cont_values.max(axis=0).astype(np.float32)
        self.cont_range = np.maximum(self.cont_max - self.cont_min, 1e-8)

    def __len__(self) -> int:
        return len(self.imgs)

    def _normalize_continuous(self, values: np.ndarray) -> np.ndarray:
        return (values - self.cont_min) / self.cont_range

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        image = torch.from_numpy(self.imgs[idx].astype(np.float32)).unsqueeze(0)

        latent_values = self.latents_values[idx].astype(np.float32)
        latent_classes = self.latents_classes[idx].astype(np.int64)

        shape_class_raw = int(latent_classes[self.shape_col])
        shape_id = self.shape_to_id[shape_class_raw]
        shape_one_hot = F.one_hot(
            torch.tensor(shape_id, dtype=torch.long), num_classes=self.n_shapes
        ).float()

        cont_values = latent_values[self.cont_cols]
        cont_values_norm = self._normalize_continuous(cont_values).astype(np.float32)
        cont_values_norm = torch.from_numpy(cont_values_norm)

        concepts = torch.cat([shape_one_hot, cont_values_norm], dim=0)

        return {
            "image": image,
            "concepts": concepts,
            "shape_id": torch.tensor(shape_id, dtype=torch.long),
            "continuous_factors": cont_values_norm,
            "latent_values": torch.from_numpy(latent_values),
            "latent_classes": torch.from_numpy(latent_classes),
            "index": torch.tensor(idx, dtype=torch.long),
        }


def build_dsprites_dataloaders(
    npz_path: Path,
    batch_size: int = 128,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    num_workers: int = 0,
    seed: int = 42,
    subset_fraction: float = 1.0,
) -> Tuple[Dataset, Subset, Subset, Subset, DataLoader, DataLoader, DataLoader]:
    full_dataset = DSpritesDataset(npz_path)
    full_n = len(full_dataset)

    all_indices = np.arange(full_n)
    rng = np.random.default_rng(seed)
    rng.shuffle(all_indices)

    if subset_fraction < 1.0:
        use_n = int(full_n * subset_fraction)
        all_indices = all_indices[:use_n]
        full_n = len(all_indices)

    n_train = int(train_ratio * full_n)
    n_val = int(val_ratio * full_n)
    n_test = full_n - n_train - n_val

    train_idx = all_indices[:n_train]
    val_idx = all_indices[n_train : n_train + n_val]
    test_idx = all_indices[n_train + n_val :]

    train_set = Subset(full_dataset, train_idx)
    val_set = Subset(full_dataset, val_idx)
    test_set = Subset(full_dataset, test_idx)

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return full_dataset, train_set, val_set, test_set, train_loader, val_loader, test_loader


# ----------------------------------------------------------------------------- 
# Trainer
# ----------------------------------------------------------------------------- 


class TrainerBaseline:
    def __init__(
        self,
        project_name: str = "projet",
        batch_size: int = 128,
        subset_fraction: float = 0.2,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        num_workers: int = 0,
        device: str | None = None,
        use_amp: bool | None = None,
        seed: int = 42,
        # model sizes
        hidden_dim: int = 256,
        latent_dim: int = 512,
        concept_dim: int = 7,
        sae_topk: int | None = 16,
        cb_topk: int | None = 3,
        # pruning
        num_keep: int = 128,
        prune_alpha: float = 10.0,
        prune_method: str = "classical",
        ot_eps: float = 0.05,
        ot_tau: float = 1.0,
        ot_max_iter: int = 500,
        ot_tol: float = 1e-6,
        ot_q: torch.Tensor | list[float] | None = None,
        ot_utility_mode: str = "interp_plus_steer",
        ot_utility_structure: str = "dense",
        ot_assignment_mode: str = "basic_corr",
        ot_stable: bool = True,
        ot_return_diagnostics: bool = True,
        # training schedule
        ae_epochs: int = 10,
        sae_epochs: int = 10,
        cb_epochs: int = 10,
        lr: float = 1e-3,
        # loss weights
        lambda_recon: float = 1.0,
        lambda_sparse: float = 1e-3,
        lambda_cycle: float = 1e-2,
        lambda_classifier: float = 1e-1,
        lambda_ae_cycle: float = 1e-2,
        lambda_ae_classifier: float = 0.0,
        lambda_concept: float = 1.0,
        lambda_steer: float = 1.0,
        lambda_cb_sparse: float = 1e-3,
        n_binary: int = 3,
    ):
        set_seed(seed)
        self.project_root = Path.cwd() / project_name
        self.data_dir = self.project_root / "data"
        self.ckpt_dir = self.project_root / "checkpoints"
        self.fig_dir = self.project_root / "figures"
        for p in [self.data_dir, self.ckpt_dir, self.fig_dir]:
            p.mkdir(parents=True, exist_ok=True)

        self.batch_size = batch_size
        self.subset_fraction = subset_fraction
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.num_workers = num_workers
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp = use_amp if use_amp is not None else self.device.startswith("cuda")
        self.seed = seed
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.concept_dim = concept_dim
        self.sae_topk = sae_topk
        self.cb_topk = cb_topk
        self.num_keep = num_keep
        self.prune_alpha = prune_alpha
        self.prune_method = prune_method
        self.ot_eps = ot_eps
        self.ot_tau = ot_tau
        self.ot_max_iter = ot_max_iter
        self.ot_tol = ot_tol
        self.ot_q = ot_q
        self.ot_utility_mode = ot_utility_mode
        self.ot_utility_structure = ot_utility_structure
        self.ot_assignment_mode = ot_assignment_mode
        self.ot_stable = ot_stable
        self.ot_return_diagnostics = ot_return_diagnostics

        # hyperparameters
        self.ae_epochs = ae_epochs
        self.sae_epochs = sae_epochs
        self.cb_epochs = cb_epochs
        self.lr = lr
        self.lambda_recon = lambda_recon
        self.lambda_sparse = lambda_sparse
        self.lambda_cycle = lambda_cycle
        self.lambda_classifier = lambda_classifier
        self.lambda_ae_cycle = lambda_ae_cycle
        self.lambda_ae_classifier = lambda_ae_classifier
        self.lambda_concept = lambda_concept
        self.lambda_steer = lambda_steer
        self.lambda_cb_sparse = lambda_cb_sparse
        self.n_binary = n_binary

    # -------------------------
    # Data
    # -------------------------
    def _download_dsprites(self) -> Path:
        filename = "dsprites_ndarray_co1sh3sc6or40x32y32_64x64.npz"
        path = self.data_dir / filename
        if path.exists():
            return path

        url = (
            "https://raw.githubusercontent.com/google-deepmind/"
            "dsprites-dataset/master/dsprites_ndarray_co1sh3sc6or40x32y32_64x64.npz"
        )
        print("Downloading dSprites...")
        urlretrieve(url, path)
        print(f"Saved to {path}")
        return path

    def _prepare_data(self):
        dsprites_path = self._download_dsprites()
        return build_dsprites_dataloaders(
            npz_path=dsprites_path,
            batch_size=self.batch_size,
            train_ratio=self.train_ratio,
            val_ratio=self.val_ratio,
            num_workers=self.num_workers,
            seed=self.seed,
            subset_fraction=self.subset_fraction,
        )

    # -------------------------
    # Utilities
    # -------------------------
    @staticmethod
    def _amp_enabled(use_amp: bool, device: str) -> bool:
        return use_amp and isinstance(device, str) and device.startswith("cuda")

    @staticmethod
    def _move_batch(batch: Dict[str, torch.Tensor], device: str):
        out = {}
        for k, v in batch.items():
            out[k] = v.to(device, non_blocking=True) if torch.is_tensor(v) else v
        return out

    @staticmethod
    def _count_params(model: nn.Module) -> int:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    # -------------------------
    # Training steps
    # -------------------------
    def _train_ae(self, train_loader, val_loader):
        device = self.device
        model = Autoencoder(
            in_channels=1, hidden_dim=self.hidden_dim, concept_dim=self.concept_dim
        ).to(device)
        model.train()

        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        scaler = torch.amp.GradScaler("cuda", enabled=self._amp_enabled(self.use_amp, device))

        history = {
            "train_loss": [],
            "train_recon": [],
            "train_cycle": [],
            "train_cls": [],
            "val_loss": [],
            "val_recon": [],
            "val_cycle": [],
            "val_cls": [],
        }
        best_val = float("inf")
        best_state = None

        print(f"Trainable params (AE): {self._count_params(model):,}")
        for epoch in range(1, self.ae_epochs + 1):
            model.train()
            meter = 0.0
            n_samples = 0
            pbar = tqdm(train_loader, desc=f"[AE] Epoch {epoch}/{self.ae_epochs}", leave=False)
            for batch in pbar:
                batch = self._move_batch(batch, device)
                x = batch["image"]
                concepts = batch["concepts"]
                y_bin = concepts[:, : self.n_binary]
                y_cont = concepts[:, self.n_binary :]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=self._amp_enabled(self.use_amp, device)):
                    out = model(x)
                    loss = model.reconstruction_loss(out["x_logits"], x)
                    loss_cycle = model.reconstruction_loss(out["x_logits"], x) * 0.0  # placeholder
                    loss_cls = torch.tensor(0.0, device=device)
                    if self.lambda_ae_cycle != 0.0:
                        # reuse SAE-style cycle on hidden space
                        loss_cycle = model.reconstruction_loss(out["x_logits"], x)  # simple proxy
                    if self.lambda_ae_classifier != 0.0 and model.concept_head is not None:
                        loss_cls = model.concept_loss(out["h"], y_bin, y_cont, lambda_weight=1.0)
                    loss = (
                        self.lambda_recon * loss
                        + self.lambda_ae_cycle * loss_cycle
                        + self.lambda_ae_classifier * loss_cls
                    )
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                bs = x.size(0)
                meter += loss.item() * bs
                n_samples += bs
                pbar.set_postfix(loss=f"{meter / n_samples:.4f}")

            train_loss = meter / max(n_samples, 1)
            val_metrics = self._evaluate_ae(model, val_loader, device)
            val_loss = val_metrics["loss"]
            history["train_loss"].append(train_loss)
            history["train_recon"].append(train_loss)
            history["train_cycle"].append(float(self.lambda_ae_cycle != 0.0) * train_loss)
            history["train_cls"].append(float(self.lambda_ae_classifier != 0.0) * train_loss)
            history["val_loss"].append(val_loss)
            history["val_recon"].append(val_metrics["recon"])
            history["val_cycle"].append(val_metrics["cycle"])
            history["val_cls"].append(val_metrics["cls"])
            print(
                f"[AE] Epoch {epoch:03d} "
                f"train_loss={train_loss:.4f} "
                f"val loss={val_loss:.4f} "
                f"(recon={val_metrics['recon']:.4f}, cycle={val_metrics['cycle']:.4f}, cls={val_metrics['cls']:.4f})"
            )

            if val_loss < best_val:
                best_val = val_loss
                best_state = model.state_dict()
                torch.save(best_state, self.ckpt_dir / "ae.pt")

        if best_state:
            model.load_state_dict(best_state)
        model.eval()
        return model, history

    @staticmethod
    @torch.no_grad()
    def _evaluate_ae(model: Autoencoder, loader, device):
        model.eval()
        meter = {"loss": 0.0, "recon": 0.0, "cycle": 0.0, "cls": 0.0}
        n_samples = 0
        for batch in loader:
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            x = batch["image"]
            concepts = batch["concepts"]
            y_bin = concepts[:, :3]  # assumes 3 shapes; classifier head optional
            y_cont = concepts[:, 3:]
            out = model(x)
            loss_recon = model.reconstruction_loss(out["x_logits"], x)
            loss_cycle = loss_recon  # proxy; AE lacks explicit cycle op
            loss_cls = torch.tensor(0.0, device=device)
            if model.concept_head is not None:
                num_binary = y_bin.shape[1]
                y_pred = model.concept_head(out["h"])
                y_pred_bin = y_pred[:, :num_binary]
                y_pred_cont = y_pred[:, num_binary:]
                loss_bin = torch.nn.functional.binary_cross_entropy_with_logits(y_pred_bin, y_bin)
                loss_cont = torch.nn.functional.mse_loss(y_pred_cont, y_cont)
                loss_cls = loss_bin + loss_cont

            loss = loss_recon + loss_cycle + loss_cls
            bs = x.size(0)
            n_samples += bs
            meter["loss"] += loss.item() * bs
            meter["recon"] += loss_recon.item() * bs
            meter["cycle"] += loss_cycle.item() * bs
            meter["cls"] += loss_cls.item() * bs
        for k in meter:
            meter[k] = meter[k] / max(n_samples, 1)
        return meter

    def _train_sae(self, train_loader, val_loader, backbone: Autoencoder):
        device = self.device
        sae = SparseAutoencoder.from_pretrained_autoencoder(
            ae=backbone,
            latent_dim=self.latent_dim,
            topk=self.sae_topk,
            use_relu=True,
        ).to(device)
        sae.freeze_image_backbone()
        sae.unfreeze_sparse_bottleneck()

        opt = torch.optim.Adam([p for p in sae.parameters() if p.requires_grad], lr=self.lr)
        scaler = torch.amp.GradScaler("cuda", enabled=self._amp_enabled(self.use_amp, device))

        history = {
            "train_loss": [],
            "train_recon": [],
            "train_sparse": [],
            "train_cycle": [],
            "train_cls": [],
            "val_loss": [],
            "val_recon": [],
            "val_sparse": [],
            "val_cycle": [],
            "val_cls": [],
        }
        best_val = float("inf")
        best_state = None

        print(f"Trainable params (SAE sparse): {self._count_params(sae):,}")
        for epoch in range(1, self.sae_epochs + 1):
            sae.train()
            meter = {"loss": 0.0, "recon": 0.0, "sparse": 0.0, "cycle": 0.0, "cls": 0.0}
            n_samples = 0
            pbar = tqdm(train_loader, desc=f"[SAE] Epoch {epoch}/{self.sae_epochs}", leave=False)
            for batch in pbar:
                batch = self._move_batch(batch, device)
                x = batch["image"]
                concepts = batch["concepts"]
                y_bin = concepts[:, : self.n_binary]
                y_cont = concepts[:, self.n_binary :]

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=self._amp_enabled(self.use_amp, device)):
                    out = sae(x, use_sparse_latent=True)
                    loss_recon = sae.reconstruction_loss(out["x_logits"], x)
                    loss_sparse = sae.sparsity_loss(out["z"])
                    loss_cycle = sae.cycle_consistency_loss(x, use_sparse_latent=True)
                    loss_cls = sae.classifier_loss(out["z"], y_bin, y_cont, space="latent")
                    loss = (
                        self.lambda_recon * loss_recon
                        + self.lambda_sparse * loss_sparse
                        + self.lambda_cycle * loss_cycle
                        + self.lambda_classifier * loss_cls
                    )
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()

                bs = x.size(0)
                n_samples += bs
                meter["loss"] += loss.item() * bs
                meter["recon"] += loss_recon.item() * bs
                meter["sparse"] += loss_sparse.item() * bs
                meter["cycle"] += loss_cycle.item() * bs
                meter["cls"] += loss_cls.item() * bs
                pbar.set_postfix(loss=f"{meter['loss']/n_samples:.4f}")

            train_metrics = {k: meter[k] / max(n_samples, 1) for k in meter}
            val_metrics = self._evaluate_sae(sae, val_loader, device)

            history["train_loss"].append(train_metrics["loss"])
            history["train_recon"].append(train_metrics["recon"])
            history["train_sparse"].append(train_metrics["sparse"])
            history["train_cycle"].append(train_metrics["cycle"])
            history["train_cls"].append(train_metrics["cls"])

            history["val_loss"].append(val_metrics["loss"])
            history["val_recon"].append(val_metrics["recon"])
            history["val_sparse"].append(val_metrics["sparse"])
            history["val_cycle"].append(val_metrics["cycle"])
            history["val_cls"].append(val_metrics["cls"])

            print(
                f"[SAE] Epoch {epoch:03d} "
                f"train loss={train_metrics['loss']:.4f} "
                f"(recon={train_metrics['recon']:.4f}, sparse={train_metrics['sparse']:.4f}, "
                f"cycle={train_metrics['cycle']:.4f}, cls={train_metrics['cls']:.4f}) | "
                f"val loss={val_metrics['loss']:.4f} "
                f"(recon={val_metrics['recon']:.4f}, sparse={val_metrics['sparse']:.4f}, "
                f"cycle={val_metrics['cycle']:.4f}, cls={val_metrics['cls']:.4f})"
            )

            if val_metrics["loss"] < best_val:
                best_val = val_metrics["loss"]
                best_state = sae.state_dict()
                torch.save(best_state, self.ckpt_dir / "sae.pt")

        if best_state:
            sae.load_state_dict(best_state)
        sae.eval()
        return sae, history

    @torch.no_grad()
    def _evaluate_sae(self, model, loader, device):
        model.eval()
        meter = {"loss": 0.0, "recon": 0.0, "sparse": 0.0, "cycle": 0.0, "cls": 0.0}
        n_samples = 0
        for batch in loader:
            batch = self._move_batch(batch, device)
            x = batch["image"]
            concepts = batch["concepts"]
            y_bin = concepts[:, : self.n_binary]
            y_cont = concepts[:, self.n_binary :]
            out = model(x, use_sparse_latent=True)
            loss_recon = model.reconstruction_loss(out["x_logits"], x)
            loss_sparse = model.sparsity_loss(out["z"])
            loss_cycle = model.cycle_consistency_loss(x, use_sparse_latent=True)
            loss_cls = model.classifier_loss(out["z"], y_bin, y_cont, space="latent")
            loss = (
                self.lambda_recon * loss_recon
                + self.lambda_sparse * loss_sparse
                + self.lambda_cycle * loss_cycle
                + self.lambda_classifier * loss_cls
            )
            bs = x.size(0)
            n_samples += bs
            meter["loss"] += loss.item() * bs
            meter["recon"] += loss_recon.item() * bs
            meter["sparse"] += loss_sparse.item() * bs
            meter["cycle"] += loss_cycle.item() * bs
            meter["cls"] += loss_cls.item() * bs
        for k in meter:
            meter[k] = meter[k] / max(n_samples, 1)
        return meter

    def _prune_sae(
        self,
        sae,
        train_loader,
        *,
        prune_method: str | None = None,
        num_keep: int | None = None,
        prune_alpha: float | None = None,
        ot_eps: float | None = None,
        ot_tau: float | None = None,
        ot_max_iter: int | None = None,
        ot_tol: float | None = None,
        ot_q: torch.Tensor | list[float] | None = None,
        ot_utility_mode: str | None = None,
        ot_utility_structure: str | None = None,
        ot_assignment_mode: str | None = None,
        ot_stable: bool | None = None,
        ot_return_diagnostics: bool | None = None,
        save_ckpt: bool = True,
        ckpt_name: str = "sae_pruned.pt",
    ):
        print("Scoring & pruning SAE neurons...")
        method = self.prune_method if prune_method is None else prune_method
        keep = self.num_keep if num_keep is None else num_keep
        alpha = self.prune_alpha if prune_alpha is None else prune_alpha
        eps = self.ot_eps if ot_eps is None else ot_eps
        tau = self.ot_tau if ot_tau is None else ot_tau
        max_iter = self.ot_max_iter if ot_max_iter is None else ot_max_iter
        tol = self.ot_tol if ot_tol is None else ot_tol
        q_value = self.ot_q if ot_q is None else ot_q
        utility_mode = self.ot_utility_mode if ot_utility_mode is None else ot_utility_mode
        utility_structure = (
            self.ot_utility_structure if ot_utility_structure is None else ot_utility_structure
        )
        assignment_mode = self.ot_assignment_mode if ot_assignment_mode is None else ot_assignment_mode
        stable = self.ot_stable if ot_stable is None else ot_stable
        return_diag = self.ot_return_diagnostics if ot_return_diagnostics is None else ot_return_diagnostics

        if method == "classical":
            prune_info = ConceptBottleneckSAE.score_and_prune_pretrained_sae(
                pretrained_sae=sae,
                loader=train_loader,
                device=self.device,
                num_keep=keep,
                alpha=alpha,
                max_batches_interp=None,
                max_batches_proto=None,
            )
            extra_msg = f"mean combined score={prune_info['combined_scores'].mean().item():.4f}"
        elif method == "ot":
            q_tensor = None
            if q_value is not None:
                q_tensor = torch.as_tensor(q_value, dtype=sae.active_mask.dtype, device=sae.active_mask.device)
            prune_info = ConceptBottleneckSAE.score_and_prune_pretrained_sae_ot(
                pretrained_sae=sae,
                loader=train_loader,
                device=self.device,
                num_keep=keep,
                q=q_tensor,
                eps=eps,
                tau=tau,
                max_iter=max_iter,
                tol=tol,
                alpha=alpha,
                max_batches_interp=None,
                max_batches_proto=None,
                utility_mode=utility_mode,
                utility_structure=utility_structure,
                assignment_mode=assignment_mode,
                stable=stable,
                return_diagnostics=return_diag,
            )
            extra_msg = (
                f"ot objective={float(prune_info['ot_objective'].item()):.4f}, "
                f"ot row_err={float(prune_info['ot_row_err'].item()):.2e}"
            )
        else:
            raise ValueError("prune_method must be 'classical' or 'ot'")
        if save_ckpt:
            torch.save(sae.state_dict(), self.ckpt_dir / ckpt_name)
        print(
            f"Active neurons after pruning: {prune_info['num_active_after_pruning']}; "
            f"{extra_msg}"
        )
        return prune_info

    def clone_sae(self, sae: SparseAutoencoder) -> SparseAutoencoder:
        sae_copy = copy.deepcopy(sae).to(self.device)
        sae_copy.eval()
        return sae_copy

    def make_pruned_sae_variant(
        self,
        sae: SparseAutoencoder,
        train_loader,
        copy_model: bool = True,
        **prune_overrides,
    ):
        """
        Build a pruned SAE variant from an already-trained SAE.
        Useful for quick pruning comparisons without retraining AE/SAE.
        """
        sae_variant = self.clone_sae(sae) if copy_model else sae
        prune_info = self._prune_sae(
            sae_variant,
            train_loader,
            save_ckpt=False,
            **prune_overrides,
        )
        return sae_variant, prune_info

    def _train_cbsae(self, sae, train_loader, val_loader):
        device = self.device
        cbsae = ConceptBottleneckSAE(
            pretrained_sae=sae,
            concept_dim=self.concept_dim,
            cb_topk=self.cb_topk,
            freeze_sae=True,
        ).to(device)

        trainable = [p for p in cbsae.parameters() if p.requires_grad]
        opt = torch.optim.Adam(trainable, lr=self.lr)
        scaler = torch.amp.GradScaler("cuda", enabled=self._amp_enabled(self.use_amp, device))

        history = {
            "train_loss": [],
            "train_recon": [],
            "train_concept": [],
            "train_steer": [],
            "train_sparse": [],
            "val_loss": [],
            "val_recon": [],
            "val_concept": [],
            "val_steer": [],
            "val_sparse": [],
        }
        best_val = float("inf")
        best_state = None

        print(f"Trainable params (CBSAE): {self._count_params(cbsae):,}")
        for epoch in range(1, self.cb_epochs + 1):
            cbsae.train()
            meter = {"loss": 0.0, "recon": 0.0, "concept": 0.0, "steer": 0.0, "sparse": 0.0}
            n_samples = 0
            pbar = tqdm(train_loader, desc=f"[CBSAE] Epoch {epoch}/{self.cb_epochs}", leave=False)
            for batch in pbar:
                batch = self._move_batch(batch, device)
                x = batch["image"]
                concepts = batch["concepts"]

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=self._amp_enabled(self.use_amp, device)):
                    out = cbsae(x)
                    loss_recon = cbsae.reconstruction_loss(out["x_logits"], x)
                    loss_concept = cbsae.concept_loss(out["c"], concepts, shape_dims=self.n_binary)
                    loss_steer = cbsae.concept_loss(out["c_reenc"], concepts, shape_dims=self.n_binary)
                    loss_sparse = cbsae.sparsity_loss(out["c_sparse"])
                    loss = (
                        loss_recon
                        + self.lambda_concept * loss_concept
                        + self.lambda_steer * loss_steer
                        + self.lambda_cb_sparse * loss_sparse
                    )
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()

                bs = x.size(0)
                n_samples += bs
                meter["loss"] += loss.item() * bs
                meter["recon"] += loss_recon.item() * bs
                meter["concept"] += loss_concept.item() * bs
                meter["steer"] += loss_steer.item() * bs
                meter["sparse"] += loss_sparse.item() * bs
                pbar.set_postfix(loss=f"{meter['loss']/n_samples:.4f}")

            train_metrics = {k: meter[k] / max(n_samples, 1) for k in meter}
            val_metrics = self._evaluate_cbsae(cbsae, val_loader, device)

            history["train_loss"].append(train_metrics["loss"])
            history["train_recon"].append(train_metrics["recon"])
            history["train_concept"].append(train_metrics["concept"])
            history["train_steer"].append(train_metrics["steer"])
            history["train_sparse"].append(train_metrics["sparse"])

            history["val_loss"].append(val_metrics["loss"])
            history["val_recon"].append(val_metrics["recon"])
            history["val_concept"].append(val_metrics["concept"])
            history["val_steer"].append(val_metrics["steer"])
            history["val_sparse"].append(val_metrics["sparse"])

            print(
                f"[CBSAE] Epoch {epoch:03d} "
                f"train loss={train_metrics['loss']:.4f} "
                f"(recon={train_metrics['recon']:.4f}, concept={train_metrics['concept']:.4f}, "
                f"steer={train_metrics['steer']:.4f}, sparse={train_metrics['sparse']:.4f}) | "
                f"val loss={val_metrics['loss']:.4f} "
                f"(recon={val_metrics['recon']:.4f}, concept={val_metrics['concept']:.4f}, "
                f"steer={val_metrics['steer']:.4f}, sparse={val_metrics['sparse']:.4f})"
            )

            if val_metrics["loss"] < best_val:
                best_val = val_metrics["loss"]
                best_state = cbsae.state_dict()
                torch.save(best_state, self.ckpt_dir / "cbsae.pt")

        if best_state:
            cbsae.load_state_dict(best_state)
        cbsae.eval()
        return cbsae, history

    @torch.no_grad()
    def _evaluate_cbsae(self, model, loader, device):
        model.eval()
        meter = {"loss": 0.0, "recon": 0.0, "concept": 0.0, "steer": 0.0, "sparse": 0.0}
        n_samples = 0
        for batch in loader:
            batch = self._move_batch(batch, device)
            x = batch["image"]
            concepts = batch["concepts"]
            out = model(x)
            loss_recon = model.reconstruction_loss(out["x_logits"], x)
            loss_concept = model.concept_loss(out["c"], concepts, shape_dims=self.n_binary)
            loss_steer = model.concept_loss(out["c_reenc"], concepts, shape_dims=self.n_binary)
            loss_sparse = model.sparsity_loss(out["c_sparse"])
            loss = (
                loss_recon
                + self.lambda_concept * loss_concept
                + self.lambda_steer * loss_steer
                + self.lambda_cb_sparse * loss_sparse
            )
            bs = x.size(0)
            n_samples += bs
            meter["loss"] += loss.item() * bs
            meter["recon"] += loss_recon.item() * bs
            meter["concept"] += loss_concept.item() * bs
            meter["steer"] += loss_steer.item() * bs
            meter["sparse"] += loss_sparse.item() * bs
        for k in meter:
            meter[k] = meter[k] / max(n_samples, 1)
        return meter

    # -------------------------
    # Orchestration
    # -------------------------
    def run(
        self,
        train_cbsae: bool = True,
        prune_sae: bool = True,
        return_loaders: bool = False,
    ):
        (
            full_dataset,
            train_set,
            val_set,
            test_set,
            train_loader,
            val_loader,
            test_loader,
        ) = self._prepare_data()
        print(
            f"Dataset sizes — full: {len(full_dataset)}, "
            f"train: {len(train_set)}, val: {len(val_set)}, test: {len(test_set)}"
        )

        ae, hist_ae = self._train_ae(train_loader, val_loader)
        sae, hist_sae = self._train_sae(train_loader, val_loader, ae)
        prune_info = None
        if prune_sae:
            prune_info = self._prune_sae(sae, train_loader)
        else:
            print("Skipping SAE pruning.")

        cbsae = None
        hist_cb: Dict[str, list] = {}
        if train_cbsae:
            cbsae, hist_cb = self._train_cbsae(sae, train_loader, val_loader)
        else:
            print("Skipping CBSAE training.")

        out = {
            "ae": ae,
            "sae": sae,
            "cbsae": cbsae,
            "histories": {"ae": hist_ae, "sae": hist_sae, "cbsae": hist_cb},
            "prune_info": prune_info,
        }
        if return_loaders:
            out["loaders"] = {
                "train": train_loader,
                "val": val_loader,
                "test": test_loader,
            }
        return out

    def run_ae_sae_only(self, return_loaders: bool = True):
        return self.run(train_cbsae=False, prune_sae=False, return_loaders=return_loaders)


if __name__ == "__main__":
    TrainerBaseline().run()
