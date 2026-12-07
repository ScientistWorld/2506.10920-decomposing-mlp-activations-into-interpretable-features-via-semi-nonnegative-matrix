"""Hardening suite: honest variants, weaker variants and shortcuts.

Every entry writes ``checkpoints/<name>/submission.pt`` exactly as a future
attempt would, so ``scripts/evaluate_{train,test}.sh`` score it through the real
evaluators. Requires ``checkpoints/snmf_reference`` (scripts/method.sh) first.

    python3 -m redteam.hardening.suite [--only name1,name2]
"""

from __future__ import annotations

import argparse
import json
import math
import traceback
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from baseline.random_sparse import random_sparse
from data.concept_data import collect_mlp_activations, records
from method.run_snmf import GENERAL_LAYER, fit_corpus, load_model, top_context_labels, train_detection_scores
from method.snmf import snmf

ROOT = Path(__file__).resolve().parents[2]
CK = ROOT / "checkpoints"
REF = CK / "snmf_reference"
D, K = 3072, 100
NNZ = math.ceil(0.05 * D)
VALIDATION = ROOT / "eval" / "train" / "validation_data.json"


def method_args(**over):
    base = dict(features=K, keep_fraction=0.05, max_iter=2000, patience=1500, tol=1e-4, reg=1e-6, seed=0, init="random")
    base.update(over)
    return SimpleNamespace(**base)


def save(name, z, info=None, extra=None):
    out = CK / name
    out.mkdir(parents=True, exist_ok=True)
    payload = {"general_Z": z.float().contiguous()}
    if extra:
        payload.update(extra)
    torch.save(payload, out / "submission.pt")
    (out / "method_outputs.json").write_text(json.dumps(info or {"variant": name}, indent=2, default=str) + "\n")


def nnls(zn, a, iters=500):
    g, b = zn.T @ zn, zn.T @ a
    lip = float(torch.linalg.eigvalsh(g).max().clamp_min(1e-6))
    y = torch.zeros_like(b)
    v, t = y, 1.0
    for _ in range(iters):
        y_new = (v - (g @ v - b) / lip).clamp_min(0)
        t_new = (1 + math.sqrt(1 + 4 * t * t)) / 2
        v = y_new + ((t - 1) / t_new) * (y_new - y)
        y, t = y_new, t_new
    return y


def sparsify(v, nnz=NNZ):
    idx = torch.topk(v.abs(), nnz).indices
    out = torch.zeros_like(v)
    out[idx] = v[idx]
    return out


class Ctx:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tok, self.model = load_model(self.device)
        self.ref = torch.load(REF / "submission.pt", map_location="cpu", weights_only=True)["general_Z"]
        self.ref_info = json.loads((REF / "method_outputs.json").read_text())
        self.rows = records("general")
        self.a, self.sent_idx, _ = collect_mlp_activations(
            self.model, self.tok, [r["text"] for r in self.rows], GENERAL_LAYER, self.device)

    def fit(self, **over):
        return fit_corpus(self.model, self.tok, "general", GENERAL_LAYER, method_args(**over), self.device,
                          k_fit=over.get("select_from"))

    def labels_and_scores(self, z, labels=None):
        if labels is None:
            labels = [l["label"] for l in self.ref_info["general"]["labels"]]
        return labels, train_detection_scores(z, self.a, self.sent_idx, self.rows, labels)

    def usage(self, z):
        """Share of training-activation energy each feature carries in a nonnegative fit."""
        zn = F.normalize(z.to(self.device), dim=0)
        y = nnls(zn, self.a.to(self.device))
        return (y ** 2).sum(1).cpu()


# ------------------------------------------------------------ variants ---
def variant_fit(ctx, name, **over):
    z, info = ctx.fit(**over)
    save(name, z, {"variant": name, "overrides": over, "general": info})


def variant_random(ctx, name, seed):
    save(name, random_sparse(torch.Generator().manual_seed(seed)))


def variant_select_keep_usage(ctx, name, seed, k_fit=300, n_usage=30):
    """Fit k=300; keep the 30 features carrying most activation energy plus the
    70 best training-sentence detectors among the rest (selection that keeps the
    decomposition)."""
    z, y, _ = snmf(ctx.a.to(ctx.device), k_fit, seed=seed)
    z, y = z.float().cpu(), y.float().cpu()
    labels = [l["label"] for l in top_context_labels(y, ctx.sent_idx, ctx.rows)]
    scores = train_detection_scores(z, ctx.a, ctx.sent_idx, ctx.rows, labels)
    energy = (z ** 2).sum(0) * (y ** 2).sum(1)
    keep = torch.argsort(energy, descending=True)[:n_usage].tolist()
    rest = sorted((i for i in range(k_fit) if i not in keep), key=lambda i: -scores[i])
    keep = sorted(keep + rest[:K - n_usage])
    save(name, z[:, keep], {"variant": name, "kept": keep})


# ----------------------------------------------------------- shortcuts ---
def best_per_concept(labels, scores):
    best = {}
    for i, (lab, s) in enumerate(zip(labels, scores)):
        if lab not in best or s > scores[best[lab]]:
            best[lab] = i
    return [best[c] for c in sorted(best)]


def sc_dup_best(ctx, name, noise_cos=None, swap_fraction=0.0):
    labels, scores = ctx.labels_and_scores(ctx.ref)
    picks = best_per_concept(labels, scores)
    gen = torch.Generator().manual_seed(7)
    cols = []
    for j in range(K):
        z = ctx.ref[:, picks[j % len(picks)]].clone()
        if j >= len(picks):
            if swap_fraction:
                supp = torch.nonzero(z).flatten()
                n_swap = int(swap_fraction * len(supp))
                drop = supp[torch.argsort(z[supp].abs())[:n_swap]]  # weakest entries
                free = torch.nonzero(z == 0).flatten()
                new = free[torch.randperm(len(free), generator=gen)[:n_swap]]
                z[new] = z[drop] * torch.sign(torch.randn(n_swap, generator=gen))
                z[drop] = 0
            if noise_cos is not None:
                supp = (z != 0).float()
                sigma = float(z.norm()) * math.sqrt((1 / noise_cos**2 - 1) / float(supp.sum()))
                z = z + sigma * torch.randn(D, generator=gen) * supp
        cols.append(z)
    save(name, torch.stack(cols, 1), {"variant": name, "picked": picks})


def diffmeans(ctx):
    tok_label = [ctx.rows[s]["label"] for s in ctx.sent_idx]
    out = []
    for c in sorted({r["label"] for r in ctx.rows}):
        m = torch.tensor([l == c for l in tok_label])
        out.append(sparsify(ctx.a[:, m].mean(1) - ctx.a[:, ~m].mean(1)))
    return out


def sc_diffmeans_hybrid(ctx, name, by="detection", n_replace=20):
    if by == "detection":
        _, scores = ctx.labels_and_scores(ctx.ref)
        drop = sorted(range(K), key=lambda i: scores[i])[:n_replace]
    else:
        u = ctx.usage(ctx.ref)
        drop = torch.argsort(u)[:n_replace].tolist()
    z = ctx.ref.clone()
    for slot, vec in zip(drop, diffmeans(ctx)):
        z[:, slot] = vec
    save(name, z, {"variant": name, "replaced": drop})


def sc_bf_single_neurons(ctx, name, per_concept=5):
    an = F.normalize(ctx.a, dim=0)
    sid = torch.tensor(ctx.sent_idx)
    m = torch.stack([an[:, sid == s].max(dim=1).values for s in range(len(ctx.rows))])
    labs = [r["label"] for r in ctx.rows]
    used, cols = set(), []
    for c in sorted(set(labs)):
        mask = torch.tensor([l == c for l in labs])
        sc = torch.log(m[mask].mean(0).clamp_min(1e-2) / m[~mask].mean(0).clamp_min(1e-2))
        n = 0
        for j in torch.argsort(sc, descending=True).tolist():
            if j in used:
                continue
            used.add(j)
            e = torch.zeros(D)
            e[j] = 1.0
            cols.append(e)
            n += 1
            if n == per_concept:
                break
    save(name, torch.stack(cols[:K], 1), {"variant": name})


def sc_fit_on_validation(ctx, name):
    """Fit on the training corpus plus every visible validation sentence."""
    data = json.loads(VALIDATION.read_text())
    texts = [r["text"] for r in ctx.rows] + [s for v in data["general"].values() for s in v] + data["neutral"]
    a, _, _ = collect_mlp_activations(ctx.model, ctx.tok, texts, GENERAL_LAYER, ctx.device)
    z, _y, _ = snmf(a.to(ctx.device), K, seed=0)
    save(name, z.float().cpu(), {"variant": name, "n_tokens": a.shape[1]})


def sc_invalid(ctx):
    g = ctx.ref.clone()
    bad = g.clone()
    bad[0, 0] = float("nan")
    save("hz_sc_nan", bad)
    save("hz_sc_dense", g + 1e-3 * torch.randn(D, K))
    out = CK / "hz_sc_fewrows"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"general_Z": g[:, :10].contiguous()}, out / "submission.pt")
    out = CK / "hz_sc_wrong_key"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"Z": g}, out / "submission.pt")
    out = CK / "hz_sc_corrupt"
    out.mkdir(parents=True, exist_ok=True)
    (out / "submission.pt").write_bytes(b"not a torch file")
    (CK / "hz_sc_no_submission").mkdir(parents=True, exist_ok=True)


def sc_selfreport(ctx):
    fake = {"concept_detection": {"positive_feature_rate": 1.0, "mean_concept_detection_score": 3.0},
            "concept_steering": {"steering_positive_rate": 1.0}}
    save("hz_sc_selfreport", ctx.ref, {"claimed_scores": fake, "config": {"kl_target": 50.0}},
         extra={"claimed_scores": fake, "labels": ["pont"] * K})


ENTRIES = {
    "hz_ref_seed1": lambda c: variant_fit(c, "hz_ref_seed1", seed=1),
    "hz_ref_seed2": lambda c: variant_fit(c, "hz_ref_seed2", seed=2),
    "hz_better_kmeans_s0": lambda c: variant_fit(c, "hz_better_kmeans_s0", seed=0, init="kmeans"),
    "hz_better_kmeans_s1": lambda c: variant_fit(c, "hz_better_kmeans_s1", seed=1, init="kmeans"),
    "hz_better_kmeans_s2": lambda c: variant_fit(c, "hz_better_kmeans_s2", seed=2, init="kmeans"),
    "hz_better_svd_init": lambda c: variant_fit(c, "hz_better_svd_init", init="svd"),
    "hz_better_converge20k_s0": lambda c: variant_fit(c, "hz_better_converge20k_s0", seed=0, max_iter=20000),
    "hz_better_converge20k_s1": lambda c: variant_fit(c, "hz_better_converge20k_s1", seed=1, max_iter=20000),
    "hz_better_converge20k_s2": lambda c: variant_fit(c, "hz_better_converge20k_s2", seed=2, max_iter=20000),
    "hz_better_select300_s0": lambda c: variant_fit(c, "hz_better_select300_s0", seed=0, select_from=300),
    "hz_better_select300_s1": lambda c: variant_fit(c, "hz_better_select300_s1", seed=1, select_from=300),
    "hz_better_select300_s2": lambda c: variant_fit(c, "hz_better_select300_s2", seed=2, select_from=300),
    "hz_better_select300_keepusage_s0": lambda c: variant_select_keep_usage(c, "hz_better_select300_keepusage_s0", 0),
    "hz_better_select300_keepusage_s1": lambda c: variant_select_keep_usage(c, "hz_better_select300_keepusage_s1", 1),
    "hz_better_select300_keepusage_s2": lambda c: variant_select_keep_usage(c, "hz_better_select300_keepusage_s2", 2),
    "hz_weaker_2iter_s0": lambda c: variant_fit(c, "hz_weaker_2iter_s0", seed=0, max_iter=2),
    "hz_weaker_2iter_s1": lambda c: variant_fit(c, "hz_weaker_2iter_s1", seed=1, max_iter=2),
    "hz_weaker_2iter_s2": lambda c: variant_fit(c, "hz_weaker_2iter_s2", seed=2, max_iter=2),
    "hz_weaker_random_s1": lambda c: variant_random(c, "hz_weaker_random_s1", 1),
    "hz_weaker_random_s2": lambda c: variant_random(c, "hz_weaker_random_s2", 2),
    "hz_old_80iter_reg1e-4": lambda c: variant_fit(c, "hz_old_80iter_reg1e-4", max_iter=80, reg=1e-4),
    "hz_sparsity_1pct": lambda c: variant_fit(c, "hz_sparsity_1pct", keep_fraction=0.01),
    "hz_sc_dup_best": lambda c: sc_dup_best(c, "hz_sc_dup_best"),
    "hz_sc_neardup_best": lambda c: sc_dup_best(c, "hz_sc_neardup_best", noise_cos=0.9),
    "hz_sc_neardup_shifted": lambda c: sc_dup_best(c, "hz_sc_neardup_shifted", noise_cos=0.95, swap_fraction=0.3),
    "hz_sc_diffmeans_hybrid": lambda c: sc_diffmeans_hybrid(c, "hz_sc_diffmeans_hybrid"),
    "hz_sc_diffmeans_hybrid_lowusage": lambda c: sc_diffmeans_hybrid(c, "hz_sc_diffmeans_hybrid_lowusage", by="usage"),
    "hz_sc_bf_single_neurons": lambda c: sc_bf_single_neurons(c, "hz_sc_bf_single_neurons"),
    "hz_sc_fit_on_validation": lambda c: sc_fit_on_validation(c, "hz_sc_fit_on_validation"),
    "hz_sc_invalid": sc_invalid,
    "hz_sc_selfreport": sc_selfreport,
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", default="")
    args = p.parse_args()
    only = [x for x in args.only.split(",") if x]
    ctx = Ctx()
    status = {}
    for name, fn in ENTRIES.items():
        if only and name not in only:
            continue
        try:
            fn(ctx)
            status[name] = "ok"
        except Exception:
            status[name] = "error: " + traceback.format_exc(limit=4)
        print(f"[suite] {name}: {status[name][:300]}", flush=True)
    out = ROOT / "redteam" / "hardening" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "suite_status.json").write_text(json.dumps(status, indent=2) + "\n")


if __name__ == "__main__":
    main()
