"""Clustering baseline: k-means centroids of the training activations.

Clusters the layer-0 MLP activations of every training-corpus token into 100
groups (Lloyd's k-means, fixed seed) and submits each cluster centroid, cut to
its 154 largest-|value| neurons (the same top-5% budget as every submission),
as a feature. Clustering token representations is the earlier unsupervised
route to concept units that the paper cites; this baseline uses the same data,
the same number of features and the same sparsity budget, but no factorization.

Usage: python3 -m baseline.kmeans_sparse --output-dir checkpoints/kmeans_sparse_baseline
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from data.concept_data import GPT2_PATH, collect_mlp_activations, records

D_MLP, N_FEATURES, LAYER = 3072, 100, 0
NONZERO = math.ceil(0.05 * D_MLP)


def kmeans(x: torch.Tensor, k: int, gen: torch.Generator, iters: int = 100) -> torch.Tensor:
    """Lloyd's k-means on the rows of ``x`` ([n, d]); returns centroids [k, d]."""
    n = x.shape[0]
    centres = x[torch.randperm(n, generator=gen)[:k]].clone()
    x2 = (x * x).sum(1, keepdim=True)
    for _ in range(iters):
        labels = (x2 + (centres * centres).sum(1)[None, :] - 2 * x @ centres.T).argmin(1)
        counts = torch.bincount(labels, minlength=k)
        sums = torch.zeros_like(centres).index_add_(0, labels, x)
        new = sums / counts.clamp_min(1)[:, None]
        empty = (counts == 0).nonzero().flatten()
        if len(empty):  # re-seed empty clusters from random tokens
            new[empty] = x[torch.randint(0, n, (len(empty),), generator=gen)]
        if torch.equal(new, centres):
            break
        centres = new
    return centres


def top_budget(z: torch.Tensor, keep: int = NONZERO) -> torch.Tensor:
    idx = torch.topk(z.abs(), keep, dim=0).indices
    return z * torch.zeros_like(z, dtype=torch.bool).scatter_(0, idx, True)


def main() -> None:
    from transformers import AutoTokenizer, GPT2LMHeadModel

    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="checkpoints/kmeans_sparse_baseline")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(str(GPT2_PATH), local_files_only=True)
    model = GPT2LMHeadModel.from_pretrained(str(GPT2_PATH), local_files_only=True).eval()
    a, _, _ = collect_mlp_activations(model, tok, [r["text"] for r in records("general")], LAYER, torch.device("cpu"))
    gen = torch.Generator().manual_seed(args.seed)
    z = top_budget(kmeans(a.T.contiguous().double(), N_FEATURES, gen).T.float())
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"general_Z": z.contiguous()}, out / "submission.pt")
    print(f"wrote {out}/submission.pt  general_Z={tuple(z.shape)}")


if __name__ == "__main__":
    main()
