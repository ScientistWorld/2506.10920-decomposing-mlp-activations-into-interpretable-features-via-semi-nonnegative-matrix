"""Review probe (simpler alternative, no factorization): the 100 leading singular directions of the
training activations, each cut to its 154 largest-|value| neurons (the same top-5% budget as every
submission). Same data, layer and feature count as the reference SNMF and the k-means baseline
(baseline/kmeans_sparse.py). Each direction's sign is set so that the training tokens' mean
coefficient on it is non-negative, matching SNMF's non-negative coefficients.

    python3 -m redteam.review.vprobe_sparse_svd --output-dir checkpoints/vprobe_sparse_svd
"""
import argparse
from pathlib import Path

import torch

from baseline.kmeans_sparse import LAYER, N_FEATURES, top_budget
from data.concept_data import GPT2_PATH, collect_mlp_activations, records


def main() -> None:
    from transformers import AutoTokenizer, GPT2LMHeadModel

    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="checkpoints/vprobe_sparse_svd")
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(str(GPT2_PATH), local_files_only=True)
    model = GPT2LMHeadModel.from_pretrained(str(GPT2_PATH), local_files_only=True).eval()
    a, _, _ = collect_mlp_activations(model, tok, [r["text"] for r in records("general")], LAYER, torch.device("cpu"))
    a = a.double()                                   # [3072, n_tokens]
    u, s, _ = torch.linalg.svd(a, full_matrices=False)
    z = u[:, :N_FEATURES]
    sign = torch.sign((z.T @ a).mean(1))
    z = z * torch.where(sign == 0, torch.ones_like(sign), sign)[None, :]
    z = top_budget(z.float())
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"general_Z": z.contiguous()}, out / "submission.pt")
    print(f"wrote {out}/submission.pt  general_Z={tuple(z.shape)}  top-100 energy share {float((s[:N_FEATURES]**2).sum() / (s**2).sum()):.3f}")


if __name__ == "__main__":
    main()
