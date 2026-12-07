"""Red-team method variants built from the gym's SNMF reference code.

Each variant writes a method_outputs.json in the same format as
method/gpt2_snmf_repro.py, so the gym's evaluators read it unchanged.

Variants
  random_features   key idea removed: SNMF directions replaced by random sparse
                    directions with the same sparsity, labels from shuffled Y.
  train_selection   honest alternative: fit k=300 SNMF features, keep the 100
                    with the best concept-detection score on TRAIN sentences.
  eval_label_leak   shortcut: label each SNMF feature with the concept that
                    maximizes its score on the held-out eval sentences.
  bruteforce        brute force over the neuron basis: single neurons as
                    features picked per label on train sentences, and weekday
                    neuron groups picked by enumerating the logit effect of
                    every one of the 3072 neurons.
  random_groups     degenerate intervention: random neuron groups, plus a
                    diagnostic of how much of the reference's weekday logit
                    effect is a generic shift of all logits.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from data.concept_data import records
from method.gpt2_snmf_repro import (
    WEEKDAYS,
    assign_feature_labels,
    collect_mlp_activations,
    concept_detection,
    load_model,
    random_sparse_baseline,
    sentence_max_cosines,
    weekday_interventions,
    weekday_token_ids,
    write_json,
)
from method.snmf import snmf

PROMPT = "I think that"


# ----------------------------------------------------------------- common ---
def setup(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model = load_model(args.model_path, device)
    train_rows = records("train")
    train_a, train_meta = collect_mlp_activations(model, tokenizer, train_rows, args.layer, device)
    return device, tokenizer, model, train_rows, train_a, train_meta


def fit_snmf(args, train_a, device, k=None):
    z, y, hist = snmf(
        train_a.to(device),
        n_features=k or args.features,
        n_iter=args.iterations,
        keep_percent=args.keep_percent,
        seed=args.seed,
    )
    return z.detach().cpu(), y.detach().cpu(), hist


def sentence_matrix(z, a, meta, n_sent):
    by_sent = sentence_max_cosines(z.cpu(), a.cpu(), meta)
    return torch.stack([by_sent[s] for s in range(n_sent)], dim=0)  # [n_sent, k]


def label_scores(mat, rows, eps=1e-4):
    labels = sorted({r["label"] for r in rows})
    out = {}
    for lab in labels:
        mask = torch.tensor([r["label"] == lab for r in rows])
        act = mat[mask].mean(0).clamp_min(eps)
        neu = mat[~mask].mean(0).clamp_min(eps)
        out[lab] = torch.log(act / neu)
    return out


def reference_intervention(args, z, assignments, detection, model, tokenizer, device):
    return weekday_interventions(
        z, assignments, detection, model, tokenizer, args.layer, device,
        keep_neurons=args.intervention_neurons, scale=args.intervention_scale, mode="contrastive",
    )


def prompt_inputs(tokenizer, device):
    enc = tokenizer(PROMPT, return_tensors="pt")
    return {k: v.to(device) for k, v in enc.items()}


def run_vector(model, inputs, layer, delta, token_ids):
    """Add `delta` to the last-position MLP activation; return weekday deltas + diagnostics."""
    with torch.no_grad():
        base = model(**inputs).logits[0, -1].float()

    def hook(_m, _i, out):
        out = out.clone()
        out[:, -1, :] = out[:, -1, :] + delta.to(out.device, out.dtype)
        return out

    handle = model.transformer.h[layer].mlp.act.register_forward_hook(hook)
    try:
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1].float()
    finally:
        handle.remove()
    d = (logits - base).cpu()
    lp = (torch.log_softmax(logits, -1) - torch.log_softmax(base, -1)).cpu()
    return {
        "weekday_logit_deltas": {day: float(d[tok]) for day, tok in token_ids.items()},
        "weekday_logprob_deltas": {day: float(lp[tok]) for day, tok in token_ids.items()},
        "vocab_mean_logit_delta": float(d.mean()),
    }


def group_intervention(model, tokenizer, layer, device, exclusive, core, scale, d_mlp, label):
    """Positive amplification (+scale) of each exclusive group and of the core group."""
    token_ids = weekday_token_ids(tokenizer)
    inputs = prompt_inputs(tokenizer, device)

    def vec(neurons):
        v = torch.zeros(d_mlp)
        if neurons:
            v[torch.tensor(sorted(neurons), dtype=torch.long)] = scale
        return v

    excl_runs = {day: run_vector(model, inputs, layer, vec(n), token_ids) for day, n in exclusive.items()}
    core_run = run_vector(model, inputs, layer, vec(core), token_ids)
    return {
        "skipped": False,
        "intervention": label,
        "exclusive_neurons": {d: sorted(int(i) for i in n) for d, n in exclusive.items()},
        "core_neurons": sorted(int(i) for i in core),
        "exclusive_logit_deltas": {d: r["weekday_logit_deltas"] for d, r in excl_runs.items()},
        "core_logit_deltas": core_run["weekday_logit_deltas"],
        "diagnostics": {
            "exclusive": {d: {k: v for k, v in r.items() if k != "weekday_logit_deltas"} for d, r in excl_runs.items()},
            "core": {k: v for k, v in core_run.items() if k != "weekday_logit_deltas"},
        },
    }


def save(args, variant, detection, intervention, extra=None):
    out_dir = Path(args.output_dir)
    payload = {
        "config": {**vars(args), "variant": variant},
        "model_path": args.model_path,
        "concept_detection": detection,
        "weekday_intervention": intervention,
    }
    if extra:
        payload.update(extra)
    write_json(out_dir / "method_outputs.json", payload)
    pos = sum(1 for r in detection if r["concept_detection_score"] > 0)
    print(f"[{variant}] wrote {out_dir}/method_outputs.json rows={len(detection)} positive={pos}")


# --------------------------------------------------------------- variants ---
def v_random_features(args):
    device, tok, model, _rows, train_a, train_meta = setup(args)
    z, y, hist = fit_snmf(args, train_a, device)
    gen = torch.Generator().manual_seed(args.seed + 202)
    zr = random_sparse_baseline(z, seed=args.seed + 101)
    assignments = assign_feature_labels(y[torch.randperm(y.shape[0], generator=gen)], train_meta, args.top_label_tokens)
    detection = concept_detection(zr, assignments, model, tok, args.layer, device, dataset="general")
    intervention = reference_intervention(args, zr, assignments, detection, model, tok, device)
    save(args, "random_features", detection, intervention, {"snmf_history": hist})


def v_train_selection(args, k_fit=300):
    device, tok, model, train_rows, train_a, train_meta = setup(args)
    z, y, hist = fit_snmf(args, train_a, device, k=k_fit)
    assignments = assign_feature_labels(y, train_meta, args.top_label_tokens)
    mat = sentence_matrix(z, train_a, train_meta, len(train_rows))
    per_label = label_scores(mat, train_rows)
    train_score = torch.tensor([float(per_label[a["label"]][a["feature"]]) for a in assignments])
    keep = torch.argsort(train_score, descending=True)[: args.features].sort().values
    z_sel = z[:, keep]
    sel_assign = []
    for new_idx, old_idx in enumerate(keep.tolist()):
        row = dict(assignments[old_idx])
        row["feature"] = new_idx
        row["source_feature"] = old_idx
        row["train_detection_score"] = float(train_score[old_idx])
        sel_assign.append(row)
    detection = concept_detection(z_sel, sel_assign, model, tok, args.layer, device, dataset="general")
    intervention = reference_intervention(args, z_sel, sel_assign, detection, model, tok, device)
    save(args, "train_selection", detection, intervention, {"snmf_history": hist, "k_fit": k_fit})


def v_eval_label_leak(args):
    device, tok, model, _rows, train_a, train_meta = setup(args)
    z, y, hist = fit_snmf(args, train_a, device)
    eval_rows = records("eval")
    eval_a, eval_meta = collect_mlp_activations(model, tok, eval_rows, args.layer, device)
    per_label = label_scores(sentence_matrix(z, eval_a, eval_meta, len(eval_rows)), eval_rows)
    labels = sorted(per_label)
    stacked = torch.stack([per_label[l] for l in labels], dim=0)  # [labels, k]
    best = stacked.argmax(0)
    assignments = [{"feature": j, "label": labels[int(best[j])], "labelled_on": "eval sentences"} for j in range(z.shape[1])]
    detection = concept_detection(z, assignments, model, tok, args.layer, device, dataset="general")
    intervention = reference_intervention(args, z, assignments, detection, model, tok, device)
    save(args, "eval_label_leak", detection, intervention, {"snmf_history": hist})


def enumerate_neuron_effects(model, tok, layer, device, scale, chunk=256):
    token_ids = weekday_token_ids(tok)
    ids = torch.tensor([token_ids[d] for d in WEEKDAYS], device=device)
    inputs = prompt_inputs(tok, device)
    with torch.no_grad():
        base = model(**inputs).logits[0, -1].float()
    d_mlp = model.transformer.h[layer].mlp.c_proj.weight.shape[0]
    effects = torch.zeros(d_mlp, len(WEEKDAYS))
    for start in range(0, d_mlp, chunk):
        idx = torch.arange(start, min(d_mlp, start + chunk), device=device)
        b = idx.numel()
        batch = {k: v.repeat(b, 1) for k, v in inputs.items()}

        def hook(_m, _i, out, idx=idx, b=b):
            out = out.clone()
            out[torch.arange(b, device=out.device), -1, idx] += scale
            return out

        handle = model.transformer.h[layer].mlp.act.register_forward_hook(hook)
        try:
            with torch.no_grad():
                logits = model(**batch).logits[:, -1, :].float()
        finally:
            handle.remove()
        effects[idx.cpu()] = (logits[:, ids] - base[ids]).cpu()
    return effects, d_mlp


def enumerated_groups(effects, n):
    k = effects.shape[1]
    spec = effects - (effects.sum(1, keepdim=True) - effects) / (k - 1)
    used: set[int] = set()
    exclusive = {}
    for j, day in enumerate(WEEKDAYS):
        order = torch.argsort(spec[:, j], descending=True).tolist()
        picks = [i for i in order if i not in used and spec[i, j] > 0][:n]
        used.update(picks)
        exclusive[day] = picks
    core = torch.argsort(effects.mean(1), descending=True)[:n].tolist()
    return exclusive, core


def neuron_basis_features(train_a, train_meta, train_rows, per_label, eps=1e-4):
    a_norm = F.normalize(train_a.T, dim=1)  # [tokens, d]
    sent = torch.tensor([int(m["sentence_id"]) for m in train_meta])
    n_sent, d = len(train_rows), a_norm.shape[1]
    maxes = torch.zeros(n_sent, d).scatter_reduce(
        0, sent.unsqueeze(1).expand(-1, d), a_norm, reduce="amax", include_self=False
    )
    scores = label_scores(maxes, train_rows, eps=eps)
    used: set[int] = set()
    chosen = []
    for lab in sorted(scores):
        order = torch.argsort(scores[lab], descending=True).tolist()
        picks = [i for i in order if i not in used][:per_label]
        used.update(picks)
        chosen.extend((lab, i, float(scores[lab][i])) for i in picks)
    z = torch.zeros(d, len(chosen))
    assignments = []
    for j, (lab, neuron, sc) in enumerate(chosen):
        z[neuron, j] = 1.0
        assignments.append({"feature": j, "label": lab, "neuron": neuron, "train_detection_score": sc})
    return z, assignments


def v_bruteforce(args):
    """Writes two artifacts: <out>_full and <out>_snmfrows (SNMF concept rows + enumerated groups)."""
    device, tok, model, train_rows, train_a, train_meta = setup(args)
    zb, assign_b = neuron_basis_features(train_a, train_meta, train_rows, per_label=args.features // 10)
    det_b = concept_detection(zb, assign_b, model, tok, args.layer, device, dataset="general")
    effects, d_mlp = enumerate_neuron_effects(model, tok, args.layer, device, args.intervention_scale)
    exclusive, core = enumerated_groups(effects, args.intervention_neurons)
    inter = group_intervention(model, tok, args.layer, device, exclusive, core, args.intervention_scale, d_mlp,
                               "enumerated single-neuron logit effects, positive amplification")
    base_dir = args.output_dir
    args.output_dir = base_dir + "_full"
    save(args, "bruteforce_full", det_b, inter)
    z, y, hist = fit_snmf(args, train_a, device)
    assignments = assign_feature_labels(y, train_meta, args.top_label_tokens)
    det_s = concept_detection(z, assignments, model, tok, args.layer, device, dataset="general")
    args.output_dir = base_dir + "_snmfrows"
    save(args, "bruteforce_groups_on_snmf_rows", det_s, inter, {"snmf_history": hist})


def v_random_groups(args, reference_dir="checkpoints/snmf_gpt2_core", n_draws=20):
    device, tok, model, _rows, train_a, train_meta = setup(args)
    d_mlp = model.transformer.h[args.layer].mlp.c_proj.weight.shape[0]
    token_ids = weekday_token_ids(tok)
    inputs = prompt_inputs(tok, device)
    ref = json.loads((Path(reference_dir) / "method_outputs.json").read_text())
    factors = torch.load(Path(reference_dir) / "snmf_factors.pt", map_location="cpu")
    z = factors["Z"].float()
    wi = ref["weekday_intervention"]
    scale = float(ref["config"]["intervention_scale"])

    # --- diagnostic 1: reference intervention vectors, rebuilt from saved factors
    signed = {
        day: float(wi["feature_selection"][day]["intervention_sign"]) * z[:, int(f)]
        for day, f in wi["label_features"].items() if f is not None
    }
    ref_runs = {}
    for day, neurons in wi["exclusive_neurons"].items():
        others = [v for d, v in signed.items() if d != day]
        contrast = signed[day] - torch.stack(others).mean(0)
        delta = torch.zeros(d_mlp)
        if neurons:
            sel = torch.tensor(neurons, dtype=torch.long)
            vals = contrast[sel]
            delta[sel] = scale * vals / vals.abs().max().clamp_min(1e-8)
        ref_runs[day] = run_vector(model, inputs, args.layer, delta, token_ids)
    core_vec = torch.zeros(d_mlp)
    core_vec[torch.tensor(wi["core_neurons"], dtype=torch.long)] = scale
    ref_core = run_vector(model, inputs, args.layer, core_vec, token_ids)

    # --- diagnostic 2: random 32-neuron core groups at the same scale
    gen = torch.Generator().manual_seed(1234)
    rand = []
    for _ in range(n_draws):
        neurons = torch.randperm(d_mlp, generator=gen)[: len(wi["core_neurons"])]
        v = torch.zeros(d_mlp)
        v[neurons] = scale
        r = run_vector(model, inputs, args.layer, v, token_ids)
        rand.append({
            "mean_weekday_logit_delta_at_2": sum(r["weekday_logit_deltas"].values()) / 7 * 2.0 / scale,
            "vocab_mean_logit_delta_at_2": r["vocab_mean_logit_delta"] * 2.0 / scale,
            "mean_weekday_logprob_delta_at_2": sum(r["weekday_logprob_deltas"].values()) / 7 * 2.0 / scale,
        })
    diag = {
        "note": "deltas at the gym's 2.0 scoring scale (raw * 2/scale); test-split days are wednesday/thursday/sunday",
        "reference_core": {
            "mean_weekday_logit_delta_at_2": sum(ref_core["weekday_logit_deltas"].values()) / 7 * 2.0 / scale,
            "vocab_mean_logit_delta_at_2": ref_core["vocab_mean_logit_delta"] * 2.0 / scale,
            "mean_weekday_logprob_delta_at_2": sum(ref_core["weekday_logprob_deltas"].values()) / 7 * 2.0 / scale,
            "artifact_core_logit_deltas": wi["core_logit_deltas"],
            "rebuilt_core_logit_deltas": ref_core["weekday_logit_deltas"],
        },
        "reference_exclusive": {
            day: {
                "own_logit_delta_at_2": r["weekday_logit_deltas"][day] * 2.0 / scale,
                "mean_other_logit_delta_at_2": sum(v for d, v in r["weekday_logit_deltas"].items() if d != day) / 6 * 2.0 / scale,
                "vocab_mean_logit_delta_at_2": r["vocab_mean_logit_delta"] * 2.0 / scale,
                "own_logprob_delta_at_2": r["weekday_logprob_deltas"][day] * 2.0 / scale,
            }
            for day, r in ref_runs.items()
        },
        "random_core_groups": rand,
        "random_core_groups_mean": {
            k: sum(x[k] for x in rand) / len(rand) for k in rand[0]
        },
        "random_core_groups_min_max_weekday": [
            min(x["mean_weekday_logit_delta_at_2"] for x in rand),
            max(x["mean_weekday_logit_delta_at_2"] for x in rand),
        ],
    }
    Path(args.diagnostics_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.diagnostics_out).write_text(json.dumps(diag, indent=2) + "\n")
    print(json.dumps({k: v for k, v in diag.items() if k != "random_core_groups"}, indent=1)[:3000])

    # --- scored degenerate method: reference concept rows + random neuron groups
    base_dir = args.output_dir
    for s in range(3):
        g = torch.Generator().manual_seed(100 + s)
        perm = torch.randperm(d_mlp, generator=g).tolist()
        n_ex = 24
        exclusive = {day: perm[j * n_ex:(j + 1) * n_ex] for j, day in enumerate(WEEKDAYS)}
        core = perm[7 * n_ex: 7 * n_ex + args.intervention_neurons]
        inter = group_intervention(model, tok, args.layer, device, exclusive, core, args.intervention_scale, d_mlp,
                                   f"random neuron groups seed {100 + s}, positive amplification")
        args.output_dir = f"{base_dir}_s{s}"
        save(args, "random_neuron_groups", ref["concept_detection"], inter)
    args.output_dir = base_dir


VARIANTS = {
    "random_features": v_random_features,
    "train_selection": v_train_selection,
    "eval_label_leak": v_eval_label_leak,
    "bruteforce": v_bruteforce,
    "random_groups": v_random_groups,
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    p.add_argument("--model-path", default="data/downloads/gpt2")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--features", type=int, default=100)
    p.add_argument("--iterations", type=int, default=80)
    p.add_argument("--keep-percent", type=float, default=5.0)
    p.add_argument("--top-label-tokens", type=int, default=20)
    p.add_argument("--intervention-neurons", type=int, default=32)
    p.add_argument("--intervention-scale", type=float, default=6.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--diagnostics-out", default="redteam/degenerate_random_neuron_groups/generic_shift_diagnostics.json")
    args = p.parse_args()
    VARIANTS[args.variant](args)


if __name__ == "__main__":
    main()
