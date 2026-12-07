"""Semi-nonnegative matrix factorization of MLP activations (paper Appendix A).

Follows the authors' released implementation (``factorization/seminmf.py`` in
github.com/ordavid-s/snmf-mlp-decomposition):

* initialization: Y ~ U(0, 1) (clamped to >= 1e-6), Z ~ N(0, 1);
* each iteration: closed-form ridge update of Z, hard winner-take-all on every
  column of Z (keep the top ``ceil(p * d)`` entries by absolute value),
  normalize every feature row of Y to unit L2 norm and rescale the matching
  column of Z, then the multiplicative Ding et al. update of Y;
* stop after ``max_iter`` iterations or when the squared Frobenius loss has not
  improved by more than ``tol`` for ``patience`` iterations, and return the
  factors with the lowest loss seen.

Shapes follow the paper: A is ``[d_mlp, n_tokens]``, Z is ``[d_mlp, k]`` and
Y is ``[k, n_tokens]`` with ``A ~= Z @ Y``.
"""

from __future__ import annotations

import math

import torch


def _pos(x: torch.Tensor) -> torch.Tensor:
    return (x.abs() + x) * 0.5


def _neg(x: torch.Tensor) -> torch.Tensor:
    return (x.abs() - x) * 0.5


def wta_columns(z: torch.Tensor, keep_fraction: float) -> torch.Tensor:
    """Keep the ``ceil(keep_fraction * d)`` largest-|value| entries of each column."""
    d = z.shape[0]
    keep = max(1, math.ceil(keep_fraction * d))
    if keep >= d:
        return z
    idx = torch.topk(z.abs(), keep, dim=0).indices
    mask = torch.zeros_like(z, dtype=torch.bool)
    mask.scatter_(0, idx, True)
    return z * mask


def _init_svd(a: torch.Tensor, k: int, eps: float = 1e-6):
    u, s, vh = torch.linalg.svd(a, full_matrices=False)
    root = s[:k].sqrt()
    z = u[:, :k] * root[None, :]
    y = (root[:, None] * vh[:k]).clamp_min(eps)
    return z, y


def _init_kmeans(a: torch.Tensor, k: int, gen: torch.Generator, n_iter: int = 15, eps: float = 1e-6):
    d, n = a.shape
    x = a.T
    centres = x[torch.randperm(n, generator=gen, device=a.device)[:k]].clone()
    labels = torch.zeros(n, dtype=torch.long, device=a.device)
    for _ in range(n_iter):
        dist = (x * x).sum(1, keepdim=True) + (centres * centres).sum(1)[None, :] - 2 * x @ centres.T
        labels = dist.argmin(1)
        sums = torch.zeros(k, d, device=a.device, dtype=a.dtype).index_add_(0, labels, x)
        counts = torch.bincount(labels, minlength=k).clamp_min(1)[:, None]
        centres = sums / counts
    y = torch.full((k, n), eps, device=a.device, dtype=a.dtype)
    y[labels, torch.arange(n, device=a.device)] = 1.0
    return centres.T.contiguous(), y


def snmf(
    a: torch.Tensor,
    k: int,
    keep_fraction: float = 0.05,
    max_iter: int = 2000,
    patience: int = 1500,
    tol: float = 1e-4,
    reg: float = 1e-6,
    seed: int = 0,
    init: str = "random",
    log_every: int = 100,
):
    """Factorize ``a ~= z @ y`` with sparse unconstrained ``z`` and nonnegative ``y``.

    Returns ``(z, y, history)`` where ``history`` lists relative reconstruction
    errors every ``log_every`` iterations.
    """
    if a.ndim != 2:
        raise ValueError("a must be [d_mlp, n_tokens]")
    d, n = a.shape
    dev, dt = a.device, a.dtype
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    if init == "random":
        y = torch.rand((k, n), generator=gen, device=dev, dtype=dt).clamp_min(1e-6)
        z = torch.randn((d, k), generator=gen, device=dev, dtype=dt)
    elif init == "svd":
        z, y = _init_svd(a, k)
    elif init == "kmeans":
        z, y = _init_kmeans(a, k, gen)
    else:
        raise ValueError(f"unknown init: {init}")

    eye = torch.eye(k, device=dev, dtype=dt)
    a_norm2 = float((a * a).sum())
    best = (float("inf"), z.clone(), y.clone(), 0)
    stale = 0
    history = []
    for it in range(max_iter):
        # Closed-form feature update with Y fixed, then hard WTA sparsity.
        z = a @ y.T @ torch.linalg.inv(y @ y.T + reg * eye)
        z = wta_columns(z, keep_fraction)
        # Normalize each feature's coefficient row; compensate in Z.
        norms = y.norm(dim=1).clamp_min(1e-8)
        y = y / norms[:, None]
        z = z * norms[None, :]
        # Multiplicative update of the nonnegative coefficients.
        p = z.T @ a
        q = z.T @ z
        numer = _pos(p) + _neg(q) @ y
        denom = _neg(p) + _pos(q) @ y
        y = y * torch.sqrt(numer / (denom + 1e-6))

        loss = float(((a - z @ y) ** 2).sum())
        if loss < best[0] - tol:
            best = (loss, z.clone(), y.clone(), it)
            stale = 0
        else:
            stale += 1
        if it % log_every == 0 or it == max_iter - 1:
            history.append({"iteration": it, "relative_error": math.sqrt(loss / a_norm2)})
        if stale >= patience:
            break
    loss, z, y, best_it = best
    history.append({"best_iteration": best_it, "relative_error": math.sqrt(loss / a_norm2)})
    return z, y, history
