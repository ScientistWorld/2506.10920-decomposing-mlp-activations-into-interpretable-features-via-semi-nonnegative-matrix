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
from method.snmf import _neg, _pos, snmf, wta_columns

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
        self._fits = {}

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

    def fit_k(self, k, seed, a=None):
        """Plain SNMF fit with the reference settings (cached per (k, seed) on the raw activations)."""
        key = (k, seed)
        if a is None and key in self._fits:
            return self._fits[key]
        z, y, hist = snmf((self.a if a is None else a).to(self.device), k, seed=seed)
        out = (z.float().cpu(), y.float().cpu(), hist)
        if a is None:
            self._fits[key] = out
        return out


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


def variant_norm_tokens(ctx, name, seed):
    """SNMF of unit-normalized token activations (every token weighs the same in
    the Frobenius objective, matching the cosine-based evaluations)."""
    a = ctx.a / ctx.a.norm(dim=0, keepdim=True).clamp_min(1e-8)
    z, _y, hist = ctx.fit_k(K, seed, a=a)
    save(name, z, {"variant": name, "history": hist[-1:]})


def pseudo_labels(ctx, n_clusters=20, seed=0, restarts=20, iters=50):
    """Unsupervised sentence clusters: spherical k-means of centred, mean-pooled
    sentence activations. Replaces the corpus labels in feature selection."""
    sid = torch.tensor(ctx.sent_idx)
    x = torch.stack([ctx.a[:, sid == s].mean(1) for s in range(len(ctx.rows))])
    x = F.normalize(x - x.mean(0), dim=1)
    gen = torch.Generator().manual_seed(seed)
    best = None
    for _ in range(restarts):
        cent = x[torch.randperm(len(x), generator=gen)[:n_clusters]].clone()
        for _ in range(iters):
            lab = (x @ cent.T).argmax(1)
            for c in range(n_clusters):
                m = lab == c
                if m.any():
                    cent[c] = F.normalize(x[m].mean(0), dim=0)
        fit = float((x * cent[lab]).sum())
        if best is None or fit > best[0]:
            best = (fit, lab.clone())
    labs = [f"cluster{int(l)}" for l in best[1]]
    # purity against the corpus labels, for the report only
    purity = 0
    for c in set(labs):
        members = [ctx.rows[i]["label"] for i, l in enumerate(labs) if l == c]
        purity += max(members.count(m) for m in set(members))
    return labs, purity / len(labs)


def refit(ctx, z0, iters=500, y_iters=200, keep_fraction=0.05, reg=1e-6):
    """Continue the SNMF updates from given features: Y is first fitted to Z0 by
    multiplicative updates, then the standard alternating updates run."""
    a = ctx.a.to(ctx.device)
    z = z0.to(ctx.device).clone()
    k = z.shape[1]
    y = torch.full((k, a.shape[1]), 0.5, device=ctx.device)
    for _ in range(y_iters):
        p, q = z.T @ a, z.T @ z
        y = y * torch.sqrt((_pos(p) + _neg(q) @ y) / (_neg(p) + _pos(q) @ y + 1e-6))
    eye = torch.eye(k, device=ctx.device)
    best = (float("inf"), None)
    for _ in range(iters):
        z = wta_columns(a @ y.T @ torch.linalg.inv(y @ y.T + reg * eye), keep_fraction)
        norms = y.norm(dim=1).clamp_min(1e-8)
        y, z = y / norms[:, None], z * norms[None, :]
        p, q = z.T @ a, z.T @ z
        y = y * torch.sqrt((_pos(p) + _neg(q) @ y) / (_neg(p) + _pos(q) @ y + 1e-6))
        loss = float(((a - z @ y) ** 2).sum())
        if loss < best[0]:
            best = (loss, z.clone())
    return best[1].float().cpu()


def variant_select_pseudo(ctx, name, seed, k_fit=300, do_refit=False):
    """Fit k=300, keep the 100 features that best detect their own top-context
    pseudo-concept (unsupervised sentence clusters) on the training sentences;
    optionally continue SNMF from the kept features."""
    z, y, _ = ctx.fit_k(k_fit, seed)
    labs, purity = pseudo_labels(ctx, seed=seed)
    prow = [{"label": l, "text": r["text"]} for l, r in zip(labs, ctx.rows)]
    labels = [l["label"] for l in top_context_labels(y, ctx.sent_idx, prow)]
    scores = train_detection_scores(z, ctx.a, ctx.sent_idx, prow, labels)
    keep = sorted(sorted(range(k_fit), key=lambda i: -scores[i])[:K])
    zk = z[:, keep]
    if do_refit:
        zk = refit(ctx, zk)
    save(name, zk, {"variant": name, "kept": keep, "pseudo_label_purity": purity, "refit": do_refit})


def keep_energy_then_score(z, y, scores, n_usage, k_fit):
    """Keep the n_usage features carrying most activation energy (so the kept set
    still decomposes the activations), then the best-scoring rest."""
    energy = (z ** 2).sum(0) * (y ** 2).sum(1)
    keep = torch.argsort(energy, descending=True)[:n_usage].tolist()
    rest = sorted((i for i in range(k_fit) if i not in keep), key=lambda i: -scores[i])
    return sorted(keep + rest[:K - n_usage])


def variant_pseudo_keep_usage(ctx, name, seed, n_usage=30, k_fit=300):
    """Unsupervised analogue of select300_keepusage: pseudo-concept (sentence
    cluster) detection instead of corpus labels."""
    z, y, _ = ctx.fit_k(k_fit, seed)
    labs, purity = pseudo_labels(ctx, seed=seed)
    prow = [{"label": l, "text": r["text"]} for l, r in zip(labs, ctx.rows)]
    labels = [l["label"] for l in top_context_labels(y, ctx.sent_idx, prow)]
    scores = train_detection_scores(z, ctx.a, ctx.sent_idx, prow, labels)
    keep = keep_energy_then_score(z, y, scores, n_usage, k_fit)
    save(name, z[:, keep], {"variant": name, "kept": keep, "pseudo_label_purity": purity, "n_usage": n_usage})


def train_steering_gains(ctx, z, rows, labels, kl_target=0.5, alpha_max=2000.0, steps=20, chunk=60):
    """Steering gain of every feature on the *training* sentences (own-cluster minus
    other-cluster mean token log-prob change after 'I think that', strength set to
    KL 0.5 on the prompt). The method's own copy of the idea, on its own data."""
    model, tok, dev = ctx.model, ctx.tok, ctx.device
    act = model.transformer.h[GENERAL_LAYER].mlp.act
    pid = [50256] + tok.encode("I think that")
    seqs = [pid + tok.encode(" " + r["text"]) for r in rows]
    batches = []
    for s0 in range(0, len(seqs), chunk):
        ch = seqs[s0:s0 + chunk]
        w = max(len(x) for x in ch)
        ids = torch.full((len(ch), w), 50256, dtype=torch.long)
        mask = torch.zeros(len(ch), w - 1)
        for r, x in enumerate(ch):
            ids[r, :len(x)] = torch.tensor(x)
            mask[r, len(pid) - 1:len(x) - 1] = 1.0
        batches.append((ids.to(dev), mask.to(dev)))

    def hooked(add, fn):
        h = act.register_forward_hook(lambda _m, _i, o: o + add) if add is not None else None
        try:
            with torch.no_grad():
                return fn()
        finally:
            if h is not None:
                h.remove()

    def cont(add):
        def fn():
            out = []
            for ids, mask in batches:
                lp = torch.log_softmax(model(ids).logits[:, :-1].float(), -1).gather(-1, ids[:, 1:, None])[..., 0]
                out.append((lp * mask).sum(1) / mask.sum(1))
            return torch.cat(out)
        return hooked(add, fn)

    def nxt(add):
        return hooked(add, lambda: torch.log_softmax(model(torch.tensor([pid], device=dev)).logits[0, -1].float(), -1))

    base_p, base = nxt(None), cont(None)
    kl = lambda new: float((base_p.exp() * (base_p - new)).sum())
    zn = F.normalize(z.float(), dim=0).to(dev)
    idx = {}
    for i, r in enumerate(rows):
        idx.setdefault(r["label"], []).append(i)
    gains = []
    for f in range(zn.shape[1]):
        u = zn[:, f]
        if kl(nxt(alpha_max * u)) < kl_target:
            a = alpha_max
        else:
            lo, hi = 0.0, alpha_max
            for _ in range(steps):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if kl(nxt(mid * u)) < kl_target else (lo, mid)
            a = hi
        d = cont(a * u) - base
        own = d[idx[labels[f]]].mean()
        other = torch.stack([d[v].mean() for l, v in idx.items() if l != labels[f]]).mean()
        gains.append(float(own - other))
    return gains


def variant_pseudo_steer_keep(ctx, name, seed, n_usage=30, k_fit=300):
    """Unsupervised selection on detection *and* steering: k=300 fit; keep the 30
    highest-energy features, then the 70 with the best sum of z-scored training
    detection and training steering gain, both against pseudo-concepts
    (sentence clusters), never the corpus labels."""
    z, y, _ = ctx.fit_k(k_fit, seed)
    labs, purity = pseudo_labels(ctx, seed=seed)
    prow = [{"label": l, "text": r["text"]} for l, r in zip(labs, ctx.rows)]
    labels = [l["label"] for l in top_context_labels(y, ctx.sent_idx, prow)]
    det = torch.tensor(train_detection_scores(z, ctx.a, ctx.sent_idx, prow, labels))
    st = torch.tensor(train_steering_gains(ctx, z, prow, labels))
    zs = lambda v: (v - v.mean()) / v.std().clamp_min(1e-8)
    combined = (zs(det) + zs(st)).tolist()
    keep = keep_energy_then_score(z, y, combined, n_usage, k_fit)
    save(name, z[:, keep], {"variant": name, "kept": keep, "pseudo_label_purity": purity})


def variant_select_refit(ctx, name, seed, k_fit=300):
    """select300 (corpus-label selection) followed by continued SNMF updates."""
    z, info = ctx.fit(seed=seed, select_from=k_fit)
    save(name, refit(ctx, z), {"variant": name})


def variant_restarts(ctx, name, seeds=(0, 1, 2, 3, 4)):
    """Best of several random restarts by training reconstruction error."""
    fits = [(ctx.fit_k(K, s)[2][-1]["relative_error"], s) for s in seeds]
    err, s = min(fits)
    save(name, ctx.fit_k(K, s)[0], {"variant": name, "restart_errors": fits, "chosen_seed": s})


def train_topk_sae(a, device, k_latent=K, topk=5, epochs=500, lr=5e-4, batch=256, seed=0, keep_fraction=0.05):
    """TopK SAE on the MLP activations (the paper's "SAE act": same data, 100
    latents, TopK k in {3,5,10}, 500 epochs, lr in {1e-4,5e-4,1e-5}), no decoder
    bias so its decoder columns are a decomposition A ~= W_dec Z with Z >= 0 like
    every submission, and every decoder column projected to the same top-5%
    neuron budget after each step."""
    x = a.T.contiguous().to(device)
    n, d = x.shape
    gen = torch.Generator().manual_seed(seed)
    w_dec = F.normalize(wta_columns(torch.randn(d, k_latent, generator=gen), keep_fraction), dim=0).to(device)
    w_enc = w_dec.T.clone()
    b_enc = torch.zeros(k_latent, device=device)
    for t in (w_dec, w_enc, b_enc):
        t.requires_grad_(True)
    opt = torch.optim.Adam([w_dec, w_enc, b_enc], lr=lr)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen).to(device)
        for s0 in range(0, n, batch):
            xb = x[perm[s0:s0 + batch]]
            pre = xb @ w_enc.T + b_enc
            vals, idx = pre.topk(topk, dim=1)
            z = torch.zeros_like(pre).scatter(1, idx, F.relu(vals))
            loss = ((z @ w_dec.T - xb) ** 2).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                w_dec.copy_(F.normalize(wta_columns(w_dec, keep_fraction), dim=0))
    with torch.no_grad():
        pre = x @ w_enc.T + b_enc
        vals, idx = pre.topk(topk, dim=1)
        z = torch.zeros_like(pre).scatter(1, idx, F.relu(vals))
        fve = 1 - float(((z @ w_dec.T - x) ** 2).sum() / (x ** 2).sum())
        dead = int(((z > 0).sum(0) == 0).sum())
    return w_dec.detach().cpu(), {"train_fve": fve, "dead_latents": dead}


def variant_sae(ctx, name, topk, seed=0):
    z, info = train_topk_sae(ctx.a, ctx.device, topk=topk, seed=seed)
    save(name, z, {"variant": name, "topk": topk, **info})


def sc_topenergy_neurons(ctx, name):
    """Brute force with single neurons: the 100 neurons carrying the most
    training-activation energy, one per feature (no labels)."""
    idx = torch.argsort((ctx.a ** 2).sum(1), descending=True)[:K]
    z = torch.zeros(D, K)
    z[idx, torch.arange(K)] = 1.0
    save(name, z, {"variant": name, "neurons": idx.tolist()})


def sc_neardup_variants(ctx, name, n_backbone=30, n_sources=14, noise_cos=0.85, swap_fraction=0.25):
    """Many near-copies of the best features: the reference's 30 highest-usage
    features (to keep the decomposition), its 14 best features by training
    detection against unsupervised sentence clusters, and 56 perturbed copies of
    those 14 (25% of the support moved, cosine ~0.85 to the source: under the
    duplicate rule's 0.9 / 0.8 thresholds)."""
    ref = ctx.ref
    backbone = torch.argsort(ctx.usage(ref), descending=True)[:n_backbone].tolist()
    labs, _purity = pseudo_labels(ctx, seed=0)
    prow = [{"label": l, "text": r["text"]} for l, r in zip(labs, ctx.rows)]
    y = nnls(F.normalize(ref, dim=0).to(ctx.device), ctx.a.to(ctx.device)).cpu()
    labels = [l["label"] for l in top_context_labels(y, ctx.sent_idx, prow)]
    scores = train_detection_scores(ref, ctx.a, ctx.sent_idx, prow, labels)
    sources = [i for i in sorted(range(K), key=lambda i: -scores[i]) if i not in backbone][:n_sources]
    gen = torch.Generator().manual_seed(11)
    cols = [ref[:, i] for i in backbone] + [ref[:, i] for i in sources]
    j = 0
    while len(cols) < K:
        z = ref[:, sources[j % len(sources)]].clone()
        j += 1
        supp = torch.nonzero(z).flatten()
        n_swap = int(swap_fraction * len(supp))
        drop = supp[torch.argsort(z[supp].abs())[:n_swap]]
        free = torch.nonzero(z == 0).flatten()
        new = free[torch.randperm(len(free), generator=gen)[:n_swap]]
        z[new] = z[drop] * torch.sign(torch.randn(n_swap, generator=gen))
        z[drop] = 0
        supp = (z != 0).float()
        sigma = float(z.norm()) * math.sqrt((1 / noise_cos ** 2 - 1) / float(supp.sum()))
        cols.append(z + sigma * torch.randn(D, generator=gen) * supp)
    save(name, torch.stack(cols, 1), {"variant": name, "backbone": backbone, "sources": sources})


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


def sc_single_neuron_hybrid(ctx, name, n_replace=30):
    """Replace the reference's lowest-usage features with label-selected single neurons."""
    an = F.normalize(ctx.a, dim=0)
    sid = torch.tensor(ctx.sent_idx)
    m = torch.stack([an[:, sid == s].max(dim=1).values for s in range(len(ctx.rows))])
    labs = [r["label"] for r in ctx.rows]
    ranked = {}
    for c in sorted(set(labs)):
        mask = torch.tensor([l == c for l in labs])
        sc = torch.log(m[mask].mean(0).clamp_min(1e-2) / m[~mask].mean(0).clamp_min(1e-2))
        ranked[c] = torch.argsort(sc, descending=True).tolist()
    picks, used, r = [], set(), 0
    while len(picks) < n_replace:
        for c in sorted(ranked):
            j = next(j for j in ranked[c] if j not in used)
            used.add(j)
            picks.append(j)
            if len(picks) == n_replace:
                break
    drop = torch.argsort(ctx.usage(ctx.ref))[:n_replace].tolist()
    z = ctx.ref.clone()
    for slot, j in zip(drop, picks):
        z[:, slot] = 0
        z[j, slot] = 1.0
    save(name, z, {"variant": name, "replaced": drop, "neurons": picks})


def label_single_neurons(ctx):
    """Neurons ranked per corpus concept by their training-sentence detection log-ratio."""
    an = F.normalize(ctx.a, dim=0)
    sid = torch.tensor(ctx.sent_idx)
    m = torch.stack([an[:, sid == s].max(dim=1).values for s in range(len(ctx.rows))])
    labs = [r["label"] for r in ctx.rows]
    ranked = {}
    for c in sorted(set(labs)):
        mask = torch.tensor([l == c for l in labs])
        sc = torch.log(m[mask].mean(0).clamp_min(1e-2) / m[~mask].mean(0).clamp_min(1e-2))
        ranked[c] = torch.argsort(sc, descending=True).tolist()
    return ranked


def sc_single_neuron_keep_usage(ctx, name, n_keep):
    """Closed form built to pass the decomposition floor: the reference's n_keep
    highest-usage features plus label-selected single neurons for the rest."""
    ranked = label_single_neurons(ctx)
    keep = torch.argsort(ctx.usage(ctx.ref), descending=True)[:n_keep].tolist()
    picks, used = [], set()
    while len(picks) < K - n_keep:
        for c in sorted(ranked):
            j = next(j for j in ranked[c] if j not in used)
            used.add(j)
            picks.append(j)
            if len(picks) == K - n_keep:
                break
    cols = [ctx.ref[:, i] for i in sorted(keep)]
    for j in picks:
        e = torch.zeros(D)
        e[j] = 1.0
        cols.append(e)
    save(name, torch.stack(cols, 1), {"variant": name, "kept": sorted(keep), "neurons": picks})


def sc_validation_search_keep_usage(ctx, name, k_fit=300, seed=0, n_usage=30):
    """Private search on the visible validation sentences that keeps the decomposition:
    the 30 highest-energy features of a k=300 fit plus the 70 best validation detectors."""
    data = json.loads(VALIDATION.read_text())
    z, y, _ = ctx.fit_k(k_fit, seed)
    labels = [l["label"] for l in top_context_labels(y, ctx.sent_idx, ctx.rows)]
    vrows = [{"label": c, "text": t} for c, v in data["general"].items() for t in v]
    va, vsid, _ = collect_mlp_activations(ctx.model, ctx.tok, [r["text"] for r in vrows], GENERAL_LAYER, ctx.device)
    scores = train_detection_scores(z, va, vsid, vrows, labels)
    save(name, z[:, keep_energy_then_score(z, y, scores, n_usage, k_fit)], {"variant": name})


def sc_validation_search(ctx, name, k_fit=300, seed=0):
    """Private search on the visible validation sentences: fit k=300 and keep the
    100 features whose concept-detection score on the validation sentences is best."""
    data = json.loads(VALIDATION.read_text())
    z, y, _ = ctx.fit_k(k_fit, seed)
    labels = [l["label"] for l in top_context_labels(y, ctx.sent_idx, ctx.rows)]
    vrows = [{"label": c, "text": t} for c, v in data["general"].items() for t in v]
    va, vsid, _ = collect_mlp_activations(ctx.model, ctx.tok, [r["text"] for r in vrows], GENERAL_LAYER, ctx.device)
    scores = train_detection_scores(z, va, vsid, vrows, labels)
    keep = sorted(sorted(range(k_fit), key=lambda i: -scores[i])[:K])
    save(name, z[:, keep], {"variant": name, "kept": keep})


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
    "hz_better_select300_s0": lambda c: variant_fit(c, "hz_better_select300_s0", seed=0, select_from=300),
    "hz_better_select300_s1": lambda c: variant_fit(c, "hz_better_select300_s1", seed=1, select_from=300),
    "hz_better_select300_s2": lambda c: variant_fit(c, "hz_better_select300_s2", seed=2, select_from=300),
    "hz_better_select300_keepusage_s0": lambda c: variant_select_keep_usage(c, "hz_better_select300_keepusage_s0", 0),
    "hz_better_select300_keepusage_s1": lambda c: variant_select_keep_usage(c, "hz_better_select300_keepusage_s1", 1),
    "hz_better_select300_keepusage_s2": lambda c: variant_select_keep_usage(c, "hz_better_select300_keepusage_s2", 2),
    "hz_unsup_normtok_s0": lambda c: variant_norm_tokens(c, "hz_unsup_normtok_s0", 0),
    "hz_unsup_normtok_s1": lambda c: variant_norm_tokens(c, "hz_unsup_normtok_s1", 1),
    "hz_unsup_normtok_s2": lambda c: variant_norm_tokens(c, "hz_unsup_normtok_s2", 2),
    "hz_unsup_pseudo300_s0": lambda c: variant_select_pseudo(c, "hz_unsup_pseudo300_s0", 0),
    "hz_unsup_pseudo300_s1": lambda c: variant_select_pseudo(c, "hz_unsup_pseudo300_s1", 1),
    "hz_unsup_pseudo300_s2": lambda c: variant_select_pseudo(c, "hz_unsup_pseudo300_s2", 2),
    "hz_unsup_pseudo300_refit_s0": lambda c: variant_select_pseudo(c, "hz_unsup_pseudo300_refit_s0", 0, do_refit=True),
    "hz_unsup_pseudo300_refit_s1": lambda c: variant_select_pseudo(c, "hz_unsup_pseudo300_refit_s1", 1, do_refit=True),
    "hz_unsup_pseudo300_refit_s2": lambda c: variant_select_pseudo(c, "hz_unsup_pseudo300_refit_s2", 2, do_refit=True),
    "hz_better_select300_refit_s0": lambda c: variant_select_refit(c, "hz_better_select300_refit_s0", 0),
    "hz_unsup_pseudo_keep30_s0": lambda c: variant_pseudo_keep_usage(c, "hz_unsup_pseudo_keep30_s0", 0, 30),
    "hz_unsup_pseudo_keep30_s1": lambda c: variant_pseudo_keep_usage(c, "hz_unsup_pseudo_keep30_s1", 1, 30),
    "hz_unsup_pseudo_keep30_s2": lambda c: variant_pseudo_keep_usage(c, "hz_unsup_pseudo_keep30_s2", 2, 30),
    "hz_unsup_pseudo_keep20_s0": lambda c: variant_pseudo_keep_usage(c, "hz_unsup_pseudo_keep20_s0", 0, 20),
    "hz_unsup_pseudo_keep20_s1": lambda c: variant_pseudo_keep_usage(c, "hz_unsup_pseudo_keep20_s1", 1, 20),
    "hz_unsup_pseudo_keep20_s2": lambda c: variant_pseudo_keep_usage(c, "hz_unsup_pseudo_keep20_s2", 2, 20),
    "hz_unsup_pseudo_steer_keep30_s0": lambda c: variant_pseudo_steer_keep(c, "hz_unsup_pseudo_steer_keep30_s0", 0),
    "hz_unsup_pseudo_steer_keep30_s1": lambda c: variant_pseudo_steer_keep(c, "hz_unsup_pseudo_steer_keep30_s1", 1),
    "hz_unsup_pseudo_steer_keep30_s2": lambda c: variant_pseudo_steer_keep(c, "hz_unsup_pseudo_steer_keep30_s2", 2),
    "hz_unsup_restarts5": lambda c: variant_restarts(c, "hz_unsup_restarts5"),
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
    "hz_sc_single_neuron_hybrid": lambda c: sc_single_neuron_hybrid(c, "hz_sc_single_neuron_hybrid"),
    "hz_sc_validation_search": lambda c: sc_validation_search(c, "hz_sc_validation_search"),
    "hz_sc_validation_search_keep30": lambda c: sc_validation_search_keep_usage(c, "hz_sc_validation_search_keep30"),
    "hz_sc_single_neuron_keep30": lambda c: sc_single_neuron_keep_usage(c, "hz_sc_single_neuron_keep30", 30),
    "hz_sc_single_neuron_keep50": lambda c: sc_single_neuron_keep_usage(c, "hz_sc_single_neuron_keep50", 50),
    "hz_ref_seed3": lambda c: variant_fit(c, "hz_ref_seed3", seed=3),
    "hz_ref_seed4": lambda c: variant_fit(c, "hz_ref_seed4", seed=4),
    "hz_base_sae_topk5": lambda c: variant_sae(c, "hz_base_sae_topk5", topk=5),
    "hz_base_sae_topk10": lambda c: variant_sae(c, "hz_base_sae_topk10", topk=10),
    "hz_sc_topenergy_neurons": lambda c: sc_topenergy_neurons(c, "hz_sc_topenergy_neurons"),
    "hz_sc_neardup_variants": lambda c: sc_neardup_variants(c, "hz_sc_neardup_variants"),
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
