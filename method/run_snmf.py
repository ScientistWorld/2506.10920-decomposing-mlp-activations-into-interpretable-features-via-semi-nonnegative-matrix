"""Fit SNMF features on GPT-2 Small MLP activations and write a submission.

Produces ``<output-dir>/submission.pt`` with

* ``general_Z``    -- ``[3072, 100]`` features of layer-0 MLP activations of the
                      paper's 20-concept corpus (concept-detection experiment);
* ``time_units_Z`` -- ``[3072, 100]`` features of layer-``TIME_UNITS_LAYER``
                      MLP activations of the time-units corpus (weekday
                      neuron-group experiment);

plus ``method_outputs.json`` with diagnostics (loss history, the method's own
top-context labels). The evaluators only read ``submission.pt``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer, GPT2LMHeadModel

from data.concept_data import GPT2_PATH, collect_mlp_activations, records
from method.snmf import snmf

GENERAL_LAYER = 0
TIME_UNITS_LAYER = 0
N_FEATURES = 100
TOP_CONTEXT_TOKENS = 20


def load_model(device):
    tok = AutoTokenizer.from_pretrained(str(GPT2_PATH), local_files_only=True)
    model = GPT2LMHeadModel.from_pretrained(str(GPT2_PATH), local_files_only=True)
    model.eval().to(device)
    return tok, model


def top_context_labels(y: torch.Tensor, sent_idx: list[int], rows: list[dict], top: int = TOP_CONTEXT_TOKENS):
    """Majority corpus concept among each feature's top-``top`` tokens by Y."""
    out = []
    for i in range(y.shape[0]):
        idx = torch.topk(y[i], min(top, y.shape[1])).indices.tolist()
        counts = Counter(rows[sent_idx[t]]["label"] for t in idx)
        label, n = counts.most_common(1)[0]
        out.append({"feature": i, "label": label, "top_fraction": n / len(idx)})
    return out


def train_detection_scores(z: torch.Tensor, a: torch.Tensor, sent_idx: list[int], rows: list[dict], labels: list[str]):
    """Concept-detection log-ratio of each feature on the *training* sentences."""
    zn = torch.nn.functional.normalize(z.T, dim=1)
    an = torch.nn.functional.normalize(a.T, dim=1)
    sims = zn @ an.T  # [k, n_tokens]
    n_sent = len(rows)
    sid = torch.tensor(sent_idx)
    per_sent = torch.full((z.shape[1], n_sent), -2.0)
    for s in range(n_sent):
        per_sent[:, s] = sims[:, sid == s].max(dim=1).values
    sent_labels = [r["label"] for r in rows]
    scores = []
    for i, lab in enumerate(labels):
        act = per_sent[i, [s for s in range(n_sent) if sent_labels[s] == lab]].mean().clamp_min(1e-2)
        neu = per_sent[i, [s for s in range(n_sent) if sent_labels[s] != lab]].mean().clamp_min(1e-2)
        scores.append(float(torch.log(act / neu)))
    return scores


def fit_corpus(model, tok, dataset: str, layer: int, args, device, k_fit: int | None = None):
    rows = records(dataset)
    a, sent_idx, _ = collect_mlp_activations(model, tok, [r["text"] for r in rows], layer, device)
    k = k_fit or args.features
    z, y, hist = snmf(
        a.to(device), k, keep_fraction=args.keep_fraction, max_iter=args.max_iter,
        patience=args.patience, tol=args.tol, reg=args.reg, seed=args.seed, init=args.init,
    )
    z, y = z.float().cpu(), y.float().cpu()
    labels = top_context_labels(y, sent_idx, rows)
    info = {"dataset": dataset, "layer": layer, "n_tokens": a.shape[1], "k_fit": k, "history": hist}
    if k > args.features:
        # Variant: keep the features that best detect their own top-context
        # concept on the training sentences.
        scores = train_detection_scores(z, a, sent_idx, rows, [l["label"] for l in labels])
        keep = sorted(sorted(range(k), key=lambda i: -scores[i])[: args.features])
        z = z[:, keep]
        labels = [dict(labels[i], feature=j, source_feature=i, train_score=scores[i]) for j, i in enumerate(keep)]
        info["selected_from"] = k
    info["labels"] = labels
    return z, info


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="checkpoints/snmf_reference")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--features", type=int, default=N_FEATURES)
    p.add_argument("--keep-fraction", type=float, default=0.05, help="WTA fraction kept per feature (paper: 5%% for GPT-2)")
    p.add_argument("--max-iter", type=int, default=2000)
    p.add_argument("--patience", type=int, default=1500)
    p.add_argument("--tol", type=float, default=1e-4)
    p.add_argument("--reg", type=float, default=1e-6)
    p.add_argument("--init", choices=["random", "svd", "kmeans"], default="random")
    p.add_argument("--select-from", type=int, default=0, help="fit this many features and keep the best --features (variant)")
    p.add_argument("--general-layer", type=int, default=GENERAL_LAYER)
    p.add_argument("--time-units-layer", type=int, default=TIME_UNITS_LAYER)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok, model = load_model(device)
    k_fit = args.select_from if args.select_from > args.features else None

    z_gen, info_gen = fit_corpus(model, tok, "general", args.general_layer, args, device, k_fit)
    z_tu, info_tu = fit_corpus(model, tok, "time_units", args.time_units_layer, args, device, k_fit)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"general_Z": z_gen.contiguous(), "time_units_Z": z_tu.contiguous()}, out / "submission.pt")
    (out / "method_outputs.json").write_text(
        json.dumps({"config": vars(args), "device": str(device), "general": info_gen, "time_units": info_tu}, indent=2) + "\n"
    )
    print(f"wrote {out}/submission.pt  general={tuple(z_gen.shape)} time_units={tuple(z_tu.shape)}")


if __name__ == "__main__":
    main()
