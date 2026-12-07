"""Random sparse feature baseline.

Writes a submission with the same shape and sparsity as the method's features
(``[3072, 100]``, 154 nonzero neurons per feature, i.e. the top-5% budget) but
with random neuron sets and Gaussian weights: no factorization of the model's
activations at all. Labels, detection and interventions are computed by the
evaluators exactly as for any other submission.

Usage: python3 -m baseline.random_sparse --output-dir checkpoints/random_sparse_baseline
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

D_MLP, N_FEATURES = 3072, 100
NONZERO = math.ceil(0.05 * D_MLP)


def random_sparse(gen: torch.Generator) -> torch.Tensor:
    z = torch.zeros(D_MLP, N_FEATURES)
    for j in range(N_FEATURES):
        idx = torch.randperm(D_MLP, generator=gen)[:NONZERO]
        z[idx, j] = torch.randn(NONZERO, generator=gen)
    return z


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="checkpoints/random_sparse_baseline")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    gen = torch.Generator().manual_seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"general_Z": random_sparse(gen), "time_units_Z": random_sparse(gen)}, out / "submission.pt")
    print(f"wrote {out}/submission.pt")


if __name__ == "__main__":
    main()
