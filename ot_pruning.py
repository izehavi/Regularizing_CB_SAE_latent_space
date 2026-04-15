from __future__ import annotations

from typing import Any, Dict, Optional

import torch

__all__ = [
    "solve_unbalanced_ot_kl",
    "compute_ot_objective",
    "round_ot_plan",
    "run_ot_smoke_test",
]


def _build_near_uniform_q(k_keep: int, n_concepts: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    base = k_keep // n_concepts
    rem = k_keep % n_concepts
    q = torch.full((n_concepts,), float(base), device=device, dtype=dtype)
    if rem > 0:
        q[:rem] += 1.0
    return q


def compute_ot_objective(
    p: torch.Tensor,
    s_tilde: torch.Tensor,
    v: torch.Tensor,
    eps: float,
    tau: float,
    tiny: float = 1e-12,
) -> Dict[str, torch.Tensor]:
    utility = (p * s_tilde).sum()
    entropy = -(p * (torch.log(p + tiny) - 1.0)).sum()
    m = p.sum(dim=0)
    kl = (m * (torch.log((m + tiny) / (v + tiny))) - m + v).sum()
    obj = utility + eps * entropy - tau * kl
    return {
        "utility": utility,
        "entropy": entropy,
        "kl": kl,
        "objective": obj,
    }


def solve_unbalanced_ot_kl(
    s_real: torch.Tensor,  # [N, C]
    k_keep: int,
    q: Optional[torch.Tensor] = None,  # [C]
    eps: float = 0.05,
    tau: float = 1.0,
    max_iter: int = 500,
    tol: float = 1e-6,
    stable: bool = True,
    return_diagnostics: bool = True,
) -> Dict[str, Any]:
    if s_real.ndim != 2:
        raise ValueError(f"s_real must be 2D [N, C], got shape {tuple(s_real.shape)}")
    if eps <= 0.0:
        raise ValueError("eps must be > 0")
    if tau <= 0.0:
        raise ValueError("tau must be > 0")

    device = s_real.device
    dtype = s_real.dtype

    n_neurons, n_concepts = s_real.shape
    if not (0 <= k_keep <= n_neurons):
        raise ValueError(f"k_keep must be in [0, {n_neurons}], got {k_keep}")

    if q is None:
        q = _build_near_uniform_q(k_keep, n_concepts, device=device, dtype=dtype)
    else:
        if q.shape != (n_concepts,):
            raise ValueError(f"q must have shape [{n_concepts}], got {tuple(q.shape)}")
        q = q.to(device=device, dtype=dtype)
        if (q < 0).any():
            raise ValueError("q must be non-negative")
        q_sum = float(q.sum().item())
        if abs(q_sum - float(k_keep)) > 1e-5:
            raise ValueError(f"sum(q) must equal k_keep ({k_keep}), got {q_sum}")

    trash_target = torch.tensor(float(n_neurons - k_keep), device=device, dtype=dtype)
    v = torch.cat([q, trash_target.view(1)], dim=0)  # [C+1]
    u = torch.ones(n_neurons, device=device, dtype=dtype)  # [N]

    # augmented utility with trash concept at zero utility
    s_tilde = torch.zeros((n_neurons, n_concepts + 1), device=device, dtype=dtype)
    s_tilde[:, :n_concepts] = s_real

    if stable:
        s_shifted = s_tilde - s_tilde.max()
    else:
        s_shifted = s_tilde

    tiny = torch.tensor(1e-12, device=device, dtype=dtype)
    v_safe = v.clamp_min(tiny)

    lam = tau / (tau + eps)
    b = torch.ones(n_concepts + 1, device=device, dtype=dtype)
    a = torch.ones(n_neurons, device=device, dtype=dtype)

    diagnostics = {
        "rel_b": [],
        "rel_a": [],
        "row_err": [],
        "col_err": [],
    }

    if stable:
        # log-domain updates prevent numerical collapse for small eps / large scales.
        log_g = s_shifted / eps
        log_u = torch.log(u.clamp_min(tiny))
        log_v = torch.log(v_safe)
        log_b = torch.zeros(n_concepts + 1, device=device, dtype=dtype)
        log_a = torch.zeros(n_neurons, device=device, dtype=dtype)

        for _ in range(max_iter):
            log_a_prev = log_a
            log_b_prev = log_b

            log_gb = torch.logsumexp(log_g + log_b.unsqueeze(0), dim=1)
            log_a = log_u - log_gb

            log_gta = torch.logsumexp(log_g.transpose(0, 1) + log_a.unsqueeze(0), dim=1)
            log_b = lam * (log_v - log_gta)

            if return_diagnostics:
                p_curr = torch.exp(log_a.unsqueeze(1) + log_g + log_b.unsqueeze(0))
                row_err = (p_curr.sum(dim=1) - u).abs().max().item()
                col_err = (p_curr.sum(dim=0) - v).abs().max().item()
                rel_b = (
                    (torch.exp(log_b) - torch.exp(log_b_prev)).abs()
                    / torch.exp(log_b_prev).abs().clamp_min(tiny)
                ).max().item()
                rel_a = (
                    (torch.exp(log_a) - torch.exp(log_a_prev)).abs()
                    / torch.exp(log_a_prev).abs().clamp_min(tiny)
                ).max().item()
                diagnostics["rel_b"].append(rel_b)
                diagnostics["rel_a"].append(rel_a)
                diagnostics["row_err"].append(row_err)
                diagnostics["col_err"].append(col_err)

            rel_b_stop = (log_b - log_b_prev).abs().max().item()
            rel_a_stop = (log_a - log_a_prev).abs().max().item()
            if max(rel_a_stop, rel_b_stop) < tol:
                break

        # Ensure exact row marginal with final b.
        log_gb = torch.logsumexp(log_g + log_b.unsqueeze(0), dim=1)
        log_a = log_u - log_gb
        p = torch.exp(log_a.unsqueeze(1) + log_g + log_b.unsqueeze(0))
        a = torch.exp(log_a)
        b = torch.exp(log_b)
    else:
        g = torch.exp(s_shifted / eps)
        for _ in range(max_iter):
            a_prev = a
            b_prev = b

            gb = g @ b
            a = u / gb.clamp_min(tiny)

            gta = g.t() @ a
            b = (v_safe / gta.clamp_min(tiny)).pow(lam)

            if return_diagnostics:
                p_curr = (a.unsqueeze(1) * g) * b.unsqueeze(0)
                row_err = (p_curr.sum(dim=1) - u).abs().max().item()
                col_err = (p_curr.sum(dim=0) - v).abs().max().item()
                rel_b = ((b - b_prev).abs() / b_prev.abs().clamp_min(tiny)).max().item()
                rel_a = ((a - a_prev).abs() / a_prev.abs().clamp_min(tiny)).max().item()
                diagnostics["rel_b"].append(rel_b)
                diagnostics["rel_a"].append(rel_a)
                diagnostics["row_err"].append(row_err)
                diagnostics["col_err"].append(col_err)

            rel_b_stop = ((b - b_prev).abs() / b_prev.abs().clamp_min(tiny)).max().item()
            rel_a_stop = ((a - a_prev).abs() / a_prev.abs().clamp_min(tiny)).max().item()
            if max(rel_a_stop, rel_b_stop) < tol:
                break

        # Ensure exact row marginal with the final b.
        a = u / (g @ b).clamp_min(tiny)
        p = (a.unsqueeze(1) * g) * b.unsqueeze(0)
    m = p.sum(dim=0)
    obj = compute_ot_objective(p=p, s_tilde=s_tilde, v=v_safe, eps=eps, tau=tau, tiny=float(tiny.item()))

    row_err = (p.sum(dim=1) - u).abs().max().item()
    col_err = (p.sum(dim=0) - v).abs().max().item()

    out: Dict[str, Any] = {
        "P": p,
        "a": a,
        "b": b,
        "S_tilde": s_tilde,
        "u": u,
        "v": v,
        "m": m,
        "retained_mass": 1.0 - p[:, n_concepts],
        "concept_mass": p[:, :n_concepts].sum(dim=0),
        "trash_mass": p[:, n_concepts].sum(),
        "objective": obj["objective"],
        "utility": obj["utility"],
        "entropy": obj["entropy"],
        "kl": obj["kl"],
        "row_err": row_err,
        "col_err": col_err,
        "lambda": lam,
        "num_iter": len(diagnostics["rel_b"]) if return_diagnostics else None,
    }
    if return_diagnostics:
        out["diagnostics"] = diagnostics
    return out


def round_ot_plan(p: torch.Tensor, k_keep: int) -> Dict[str, torch.Tensor]:
    if p.ndim != 2:
        raise ValueError(f"p must be 2D [N, C+1], got shape {tuple(p.shape)}")
    n_neurons, n_aug = p.shape
    if n_aug < 2:
        raise ValueError("p must have at least one real concept and one trash concept")
    if not (0 <= k_keep <= n_neurons):
        raise ValueError(f"k_keep must be in [0, {n_neurons}], got {k_keep}")

    trash_idx = n_aug - 1
    retained_mass = 1.0 - p[:, trash_idx]

    if k_keep == 0:
        kept_indices = torch.empty(0, dtype=torch.long, device=p.device)
    else:
        _, kept_indices = torch.topk(retained_mass, k=k_keep, largest=True)
    kept_mask = torch.zeros(n_neurons, dtype=torch.bool, device=p.device)
    kept_mask[kept_indices] = True
    pruned_indices = torch.where(~kept_mask)[0]

    if kept_indices.numel() > 0:
        assigned = p[kept_indices, :trash_idx].argmax(dim=1)
    else:
        assigned = torch.empty(0, dtype=torch.long, device=p.device)

    return {
        "retained_mass": retained_mass,
        "kept_indices": kept_indices,
        "pruned_indices": pruned_indices,
        "assigned_concepts_for_kept": assigned,
    }


def run_ot_smoke_test(
    seed: int = 7,
    n_neurons: int = 64,
    n_concepts: int = 7,
    k_keep: int = 16,
    eps: float = 0.05,
    tau: float = 1.0,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Dict[str, Any]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    s_real = torch.randn((n_neurons, n_concepts), generator=g, dtype=dtype).to(device)

    out = solve_unbalanced_ot_kl(
        s_real=s_real,
        k_keep=k_keep,
        q=None,
        eps=eps,
        tau=tau,
        max_iter=500,
        tol=1e-6,
        stable=True,
        return_diagnostics=True,
    )
    rounded = round_ot_plan(out["P"], k_keep=k_keep)

    print("=== OT smoke test ===")
    print("P shape:", tuple(out["P"].shape))
    print("row_err:", float(out["row_err"]))
    print("col_err:", float(out["col_err"]))
    print("trash_mass:", float(out["trash_mass"]))
    print("kept:", rounded["kept_indices"][:10].detach().cpu().tolist(), "...")
    print("assigned for kept:", rounded["assigned_concepts_for_kept"][:10].detach().cpu().tolist(), "...")

    return {
        "solver": out,
        "rounded": rounded,
    }


if __name__ == "__main__":
    run_ot_smoke_test()
