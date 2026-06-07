"""Semi-nonnegative matrix factorization for MLP activations."""

from __future__ import annotations

import torch


def _positive_part(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x, min=0)


def _negative_part(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(-x, min=0)


def hard_wta_columns(z: torch.Tensor, keep_percent: float) -> torch.Tensor:
    """Keep the largest absolute entries in each feature column of Z."""
    if not (0 < keep_percent <= 100):
        raise ValueError("keep_percent must be in (0, 100]")
    rows = z.shape[0]
    keep = max(1, int(round(rows * keep_percent / 100.0)))
    if keep >= rows:
        return z
    _, idx = torch.topk(z.abs(), k=keep, dim=0)
    mask = torch.zeros_like(z, dtype=torch.bool)
    mask.scatter_(0, idx, True)
    return z.masked_fill(~mask, 0)


def normalize_y_columns_rescale_z(
    z: torch.Tensor, y: torch.Tensor, eps: float = 1e-8
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize each row of Y and rescale matching Z column, preserving ZY."""
    norms = torch.linalg.vector_norm(y, dim=1).clamp_min(eps)
    y = y / norms[:, None]
    z = z * norms[None, :]
    return z, y


def snmf(
    a: torch.Tensor,
    n_features: int,
    n_iter: int,
    keep_percent: float,
    ridge: float = 1e-4,
    seed: int = 0,
    eps: float = 1e-8,
    log_every: int = 10,
) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, float]]]:
    """Factorize A ~= ZY with unconstrained Z and nonnegative Y.

    Args:
        a: Activation matrix with shape [mlp_inner_dim, n_tokens].
        n_features: Number of SNMF features k.
        n_iter: Number of alternating-update iterations.
        keep_percent: WTA sparsity percentage for every Z column.
    """
    if a.ndim != 2:
        raise ValueError("a must have shape [d_activation, n_tokens]")
    device = a.device
    dtype = a.dtype
    d_activation, n_tokens = a.shape
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # Appendix A: Y nonnegative uniform on [0, 1], Z standard normal.
    y = torch.rand((n_features, n_tokens), generator=gen, device=device, dtype=dtype)
    z = torch.randn((d_activation, n_features), generator=gen, device=device, dtype=dtype)
    z = hard_wta_columns(z, keep_percent)
    z, y = normalize_y_columns_rescale_z(z, y, eps=eps)

    ident = torch.eye(n_features, device=device, dtype=dtype)
    history: list[dict[str, float]] = []

    for step in range(1, n_iter + 1):
        # Closed-form feature update with fixed Y.
        yy_t = y @ y.T
        z = (a @ y.T) @ torch.linalg.inv(yy_t + ridge * ident)
        z = hard_wta_columns(z, keep_percent)

        # Multiplicative nonnegative coefficient update from Ding et al.
        zt_a = z.T @ a
        zt_z = z.T @ z
        numerator = _positive_part(zt_a) + _negative_part(zt_z) @ y
        denominator = _negative_part(zt_a) + _positive_part(zt_z) @ y
        y = y * torch.sqrt((numerator + eps) / (denominator + eps))
        y = y.clamp_min(0)
        z, y = normalize_y_columns_rescale_z(z, y, eps=eps)

        if step == 1 or step == n_iter or step % log_every == 0:
            rel = torch.linalg.matrix_norm(a - z @ y) / torch.linalg.matrix_norm(a)
            history.append({"iteration": float(step), "relative_reconstruction_error": float(rel.detach().cpu())})

    return z, y, history
