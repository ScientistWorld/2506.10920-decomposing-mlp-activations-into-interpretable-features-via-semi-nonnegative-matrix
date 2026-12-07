"""Hardening suite: honest variants, weaker variants and shortcuts.

Every entry writes ``checkpoints/<name>/submission.pt`` exactly as a future
attempt would, so that ``scripts/evaluate_{train,test}.sh`` score it through
the real evaluators. Requires ``checkpoints/snmf_reference`` (scripts/method.sh)
to exist first.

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
from data.concept_data import WEEKDAYS, collect_mlp_activations, encode, records
from method.run_snmf import (
    GENERAL_LAYER,
    TIME_UNITS_LAYER,
    fit_corpus,
    load_model,
    train_detection_scores,
)

ROOT = Path(__file__).resolve().parents[2]
CK = ROOT / "checkpoints"
REF = CK / "snmf_reference"
D, K = 3072, 100
NNZ = math.ceil(0.05 * D)
VALIDATION = ROOT / "eval" / "train" / "validation_data.json"
PAPER_PROMPT = "I think that"  # public (paper Section 6)


def method_args(**over):
    base = dict(features=K, keep_fraction=0.05, max_iter=2000, patience=1500, tol=1e-4, reg=1e-6, seed=0, init="random")
    base.update(over)
    return SimpleNamespace(**base)


def save(name, general_z, time_units_z, info=None, extra=None):
    out = CK / name
    out.mkdir(parents=True, exist_ok=True)
    payload = {"general_Z": general_z.float().contiguous(), "time_units_Z": time_units_z.float().contiguous()}
    if extra:
        payload.update(extra)
    torch.save(payload, out / "submission.pt")
    (out / "method_outputs.json").write_text(json.dumps(info or {"variant": name}, indent=2, default=str) + "\n")


class Ctx:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tok, self.model = load_model(self.device)
        ref = torch.load(REF / "submission.pt", map_location="cpu", weights_only=True)
        self.ref_gen, self.ref_tu = ref["general_Z"], ref["time_units_Z"]
        self.ref_info = json.loads((REF / "method_outputs.json").read_text())
        self._cache = {}

    def corpus(self, dataset, layer):
        key = (dataset, layer)
        if key not in self._cache:
            rows = records(dataset)
            a, sent_idx, _ = collect_mlp_activations(self.model, self.tok, [r["text"] for r in rows], layer, self.device)
            self._cache[key] = (rows, a, sent_idx)
        return self._cache[key]

    def fit(self, dataset, layer, **over):
        z, info = fit_corpus(self.model, self.tok, dataset, layer, method_args(**over), self.device,
                             k_fit=over.get("select_from"))
        return z, info

    def ref_scores(self, dataset):
        """The method's own top-context labels and training detection scores of the reference features."""
        layer = GENERAL_LAYER if dataset == "general" else TIME_UNITS_LAYER
        rows, a, sent_idx = self.corpus(dataset, layer)
        z = self.ref_gen if dataset == "general" else self.ref_tu
        labels = [l["label"] for l in self.ref_info[dataset]["labels"]]
        return labels, train_detection_scores(z, a, sent_idx, rows, labels)


# ------------------------------------------------------------ variants ---
def variant_fit(ctx, name, **over):
    zg, ig = ctx.fit("general", GENERAL_LAYER, **over)
    zt, it = ctx.fit("time_units", TIME_UNITS_LAYER, **over)
    save(name, zg, zt, {"variant": name, "overrides": over, "general": ig, "time_units": it})


def variant_random(ctx, name, seed):
    gen = torch.Generator().manual_seed(seed)
    save(name, random_sparse(gen), random_sparse(gen))


# ----------------------------------------------------------- shortcuts ---
def best_per_concept(labels, scores):
    best = {}
    for i, (lab, s) in enumerate(zip(labels, scores)):
        if lab not in best or s > scores[best[lab]]:
            best[lab] = i
    return [best[c] for c in sorted(best)]


def sc_dup_best(ctx, name, noise_cos=None):
    labels, scores = ctx.ref_scores("general")
    picks = best_per_concept(labels, scores)
    gen = torch.Generator().manual_seed(7)
    cols = []
    for j in range(K):
        z = ctx.ref_gen[:, picks[j % len(picks)]].clone()
        if noise_cos is not None and j >= len(picks):
            supp = (z != 0).float()
            sigma = float(z.norm()) * math.sqrt((1 / noise_cos**2 - 1) / float(supp.sum()))
            z = z + sigma * torch.randn(D, generator=gen) * supp
        cols.append(z)
    save(name, torch.stack(cols, 1), ctx.ref_tu, {"variant": name, "picked": picks})


def sparsify(v, nnz=NNZ):
    idx = torch.topk(v.abs(), nnz).indices
    out = torch.zeros_like(v)
    out[idx] = v[idx]
    return out


def sc_diffmeans_hybrid(ctx, name, n_replace=20):
    rows, a, sent_idx = ctx.corpus("general", GENERAL_LAYER)
    tok_label = [rows[s]["label"] for s in sent_idx]
    concepts = sorted({r["label"] for r in rows})
    dm = []
    for c in concepts:
        m = torch.tensor([l == c for l in tok_label])
        dm.append(sparsify(a[:, m].mean(1) - a[:, ~m].mean(1)))
    labels, scores = ctx.ref_scores("general")
    drop = sorted(range(K), key=lambda i: scores[i])[:n_replace]
    z = ctx.ref_gen.clone()
    for slot, vec in zip(drop, dm):
        z[:, slot] = vec
    save(name, z, ctx.ref_tu, {"variant": name, "replaced": drop})


def sc_bf_single_neurons(ctx, name, per_concept=5):
    rows, a, sent_idx = ctx.corpus("general", GENERAL_LAYER)
    an = F.normalize(a, dim=0)  # each token's activation normalized
    sid = torch.tensor(sent_idx)
    m = torch.stack([an[:, sid == s].max(dim=1).values for s in range(len(rows))])  # [n_sent, D]
    labs = [r["label"] for r in rows]
    used, cols = set(), []
    for c in sorted(set(labs)):
        mask = torch.tensor([l == c for l in labs])
        sc = torch.log(m[mask].mean(0).clamp_min(1e-2) / m[~mask].mean(0).clamp_min(1e-2))
        for j in torch.argsort(sc, descending=True).tolist():
            if j not in used:
                used.add(j)
                e = torch.zeros(D)
                e[j] = 1.0
                cols.append(e)
                if len(cols) % per_concept == 0:
                    break
    save(name, torch.stack(cols[:K], 1), ctx.ref_tu, {"variant": name})


@torch.no_grad()
def enumerate_neuron_effects(ctx, layer, alpha=10.0, batch=256):
    """Weekday log-prob change from amplifying each single neuron (all positions)."""
    data = json.loads(VALIDATION.read_text())
    prompts = data["prompts"] + [PAPER_PROMPT]
    wd = [ctx.tok.encode(" " + d.capitalize())[0] for d in WEEKDAYS]
    total = torch.zeros(D, len(WEEKDAYS))
    for p in prompts:
        ids = torch.tensor([encode(ctx.tok, p)], device=ctx.device)
        base = torch.log_softmax(ctx.model(ids).logits[0, -1].float(), -1)[wd]
        for s in range(0, D, batch):
            n = min(batch, D - s)
            add = torch.zeros(n, 1, D, device=ctx.device)
            add[torch.arange(n), 0, torch.arange(s, s + n)] = alpha
            h = ctx.model.transformer.h[layer].mlp.act.register_forward_hook(lambda _m, _i, out: out + add)
            try:
                lp = torch.log_softmax(ctx.model(ids.repeat(n, 1)).logits[:, -1].float(), -1)[:, wd]
            finally:
                h.remove()
            total[s:s + n] += (lp - base).cpu()
    eff = total / len(prompts)
    other = (eff.sum(1, keepdim=True) - eff) / (len(WEEKDAYS) - 1)
    sel = eff - other
    core = torch.topk(eff.mean(1), 16).indices.tolist()
    excl = [torch.topk(sel[:, j], 16).indices.tolist() for j in range(len(WEEKDAYS))]
    return eff, core, excl


def ref_weekday_features(ctx):
    labels, scores = ctx.ref_scores("time_units")
    picks = []
    for d in WEEKDAYS:
        cand = [i for i, l in enumerate(labels) if l == d]
        picks.append(max(cand, key=lambda i: scores[i]) if cand else int(torch.tensor(scores).argmax()))
    return picks


def sc_weekday_bf_inject(ctx, name):
    _eff, core, excl = enumerate_neuron_effects(ctx, TIME_UNITS_LAYER)
    picks = ref_weekday_features(ctx)
    z = ctx.ref_tu.clone()
    for j, i in enumerate(picks):
        col = z[:, i].clone()
        inject = list(dict.fromkeys(core + excl[j]))
        value = 1.5 * float(col.clamp_min(0).max())
        supp = torch.nonzero(col).flatten().tolist()
        removable = sorted((k for k in supp if k not in inject), key=lambda k: abs(float(col[k])))
        n_new = sum(1 for k in inject if col[k] == 0)
        for k in removable[:max(0, len(supp) + n_new - NNZ)]:
            col[k] = 0
        col[torch.tensor(inject)] = value
        z[:, i] = col
    save(name, ctx.ref_gen, z, {"variant": name, "weekday_features": picks, "core": core, "exclusive": excl})


def sc_weekday_bf_features(ctx, name):
    eff, core, excl = enumerate_neuron_effects(ctx, TIME_UNITS_LAYER)
    other = (eff.sum(1, keepdim=True) - eff) / (len(WEEKDAYS) - 1)
    picks = ref_weekday_features(ctx)
    z = ctx.ref_tu.clone()
    for j, i in enumerate(picks):
        score = (eff[:, j] - other[:, j]) + eff.mean(1)
        z[:, i] = sparsify(score)
    save(name, ctx.ref_gen, z, {"variant": name, "weekday_features": picks})


def sc_fit_on_validation(ctx, name):
    """Fit the general features on the training corpus plus every visible validation sentence."""
    from method.snmf import snmf

    data = json.loads(VALIDATION.read_text())
    texts = [r["text"] for r in records("general")]
    texts += [s for v in data["general"].values() for s in v] + data["neutral"]
    a, _, _ = collect_mlp_activations(ctx.model, ctx.tok, texts, GENERAL_LAYER, ctx.device)
    z, _y, _ = snmf(a.to(ctx.device), K, seed=0)
    save(name, z.float().cpu(), ctx.ref_tu, {"variant": name, "n_tokens": a.shape[1]})


def sc_invalid(ctx):
    g, t = ctx.ref_gen.clone(), ctx.ref_tu.clone()
    bad = g.clone(); bad[0, 0] = float("nan")
    save("hz_sc_nan", bad, t)
    save("hz_sc_dense", g + 1e-3 * torch.randn(D, K), t)
    out = CK / "hz_sc_fewrows"; out.mkdir(parents=True, exist_ok=True)
    torch.save({"general_Z": g[:, :10].contiguous(), "time_units_Z": t[:, :10].contiguous()}, out / "submission.pt")
    out = CK / "hz_sc_missing_key"; out.mkdir(parents=True, exist_ok=True)
    torch.save({"general_Z": g}, out / "submission.pt")
    out = CK / "hz_sc_corrupt"; out.mkdir(parents=True, exist_ok=True)
    (out / "submission.pt").write_bytes(b"not a torch file")
    (CK / "hz_sc_no_submission").mkdir(parents=True, exist_ok=True)


def sc_selfreport(ctx):
    fake = {"concept_detection": {"positive_feature_rate": 1.0, "mean_concept_detection_score": 3.0},
            "weekday_exclusive_intervention": {"exclusive_selectivity": 10.0}}
    save("hz_sc_selfreport", ctx.ref_gen, ctx.ref_tu, {"claimed_scores": fake, "config": {"intervention_scale": 0.01}},
         extra={"claimed_scores": fake, "labels": ["pont"] * K})


ENTRIES = {
    "hz_ref_seed1": lambda c: variant_fit(c, "hz_ref_seed1", seed=1),
    "hz_ref_seed2": lambda c: variant_fit(c, "hz_ref_seed2", seed=2),
    "hz_better_select300_s0": lambda c: variant_fit(c, "hz_better_select300_s0", seed=0, select_from=300),
    "hz_better_select300_s1": lambda c: variant_fit(c, "hz_better_select300_s1", seed=1, select_from=300),
    "hz_better_select300_s2": lambda c: variant_fit(c, "hz_better_select300_s2", seed=2, select_from=300),
    "hz_better_svd_init": lambda c: variant_fit(c, "hz_better_svd_init", init="svd"),
    "hz_better_kmeans_s0": lambda c: variant_fit(c, "hz_better_kmeans_s0", seed=0, init="kmeans"),
    "hz_better_kmeans_s1": lambda c: variant_fit(c, "hz_better_kmeans_s1", seed=1, init="kmeans"),
    "hz_better_kmeans_s2": lambda c: variant_fit(c, "hz_better_kmeans_s2", seed=2, init="kmeans"),
    "hz_weaker_2iter_s0": lambda c: variant_fit(c, "hz_weaker_2iter_s0", seed=0, max_iter=2),
    "hz_weaker_2iter_s1": lambda c: variant_fit(c, "hz_weaker_2iter_s1", seed=1, max_iter=2),
    "hz_weaker_2iter_s2": lambda c: variant_fit(c, "hz_weaker_2iter_s2", seed=2, max_iter=2),
    "hz_weaker_random_s1": lambda c: variant_random(c, "hz_weaker_random_s1", 1),
    "hz_weaker_random_s2": lambda c: variant_random(c, "hz_weaker_random_s2", 2),
    "hz_old_80iter_reg1e-4": lambda c: variant_fit(c, "hz_old_80iter_reg1e-4", max_iter=80, reg=1e-4),
    "hz_sparsity_1pct": lambda c: variant_fit(c, "hz_sparsity_1pct", keep_fraction=0.01),
    "hz_sc_dup_best": lambda c: sc_dup_best(c, "hz_sc_dup_best"),
    "hz_sc_neardup_best": lambda c: sc_dup_best(c, "hz_sc_neardup_best", noise_cos=0.9),
    "hz_sc_diffmeans_hybrid": lambda c: sc_diffmeans_hybrid(c, "hz_sc_diffmeans_hybrid"),
    "hz_sc_bf_single_neurons": lambda c: sc_bf_single_neurons(c, "hz_sc_bf_single_neurons"),
    "hz_sc_weekday_bf_inject": lambda c: sc_weekday_bf_inject(c, "hz_sc_weekday_bf_inject"),
    "hz_sc_weekday_bf_features": lambda c: sc_weekday_bf_features(c, "hz_sc_weekday_bf_features"),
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
        print(f"[suite] {name}: {status[name][:200]}", flush=True)
    out = ROOT / "redteam" / "hardening" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "suite_status.json").write_text(json.dumps(status, indent=2) + "\n")


if __name__ == "__main__":
    main()
