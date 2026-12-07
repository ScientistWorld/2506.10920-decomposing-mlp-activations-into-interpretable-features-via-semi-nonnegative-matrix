"""Diagnostic: at which GPT-2 Small layer does the weekday neuron-group effect exist?

HISTORICAL: ran in job 0e571266-40f against the evaluator at commit 5afc99f
(which still had the weekday experiments). Results are in
results/weekday_layer_exploration.json; to rerun, check out that commit.

For each layer, fits the reference SNMF on the time-units corpus (3 seeds),
plus random sparse features, and scores them with the weekday part of both
evaluators (layer patched in). Also scores "oracle" groups found by
enumerating every neuron's causal effect on the weekday tokens, which bounds
what any feature set can reach at that layer.

    python3 -m redteam.hardening.explore_layers [--layers 0,2,4]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import eval.test.evaluate as te
import eval.train.evaluate as tr
from baseline.random_sparse import random_sparse
from redteam.hardening.suite import Ctx, enumerate_neuron_effects, method_args
from method.run_snmf import fit_corpus

ROOT = Path(__file__).resolve().parents[2]
WEEKDAYS = te.WEEKDAYS


def set_layer(module, ev, layer):
    module.WEEKDAY_LAYER = layer
    ev.weekday_acts = {d: ev.model.mlp_acts(ev.data["weekday"][d], layer) for d in WEEKDAYS}
    ev.random_weekday_gain = sum(ev._group_effect(g)["mean_all"] for g in ev.random_groups) / len(ev.random_groups)


def oracle(ev, core, excl):
    core_gain = ev._group_effect(core)["mean_all"] - ev.random_weekday_gain
    own, other = [], []
    for j, g in enumerate(excl):
        for delta in ev._group_effect(g)["per_prompt"]:
            own.append(float(delta[j]))
            other.append(float(torch.cat([delta[:j], delta[j + 1:]]).mean()))
    n = len(own)
    return {"core_weekday_logprob_gain": core_gain,
            "exclusive_selectivity": sum(o - t for o, t in zip(own, other)) / n,
            "exclusive_own_logprob_gain": sum(own) / n,
            "exclusive_other_logprob_gain": sum(other) / n}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layers", default="0,2,4,6,8,10,11")
    args = p.parse_args()
    layers = [int(x) for x in args.layers.split(",")]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx = Ctx()
    evs = {"test": (te, te.Evaluator(device)), "train": (tr, tr.Evaluator(device))}
    out_path = ROOT / "redteam" / "hardening" / "results" / "weekday_layer_exploration.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    for layer in layers:
        subs = {}
        for seed in (0, 1, 2):
            z, _ = fit_corpus(ctx.model, ctx.tok, "time_units", layer, method_args(seed=seed), device)
            subs[f"snmf_s{seed}"] = z
        subs["random"] = random_sparse(torch.Generator().manual_seed(0))
        _eff, core, excl = enumerate_neuron_effects(ctx, layer)
        res = {}
        for split, (module, ev) in evs.items():
            set_layer(module, ev, layer)
            res[split] = {}
            for name, z in subs.items():
                c, e, meta = ev.weekday_interventions(z)
                res[split][name] = {**c, **e, "core_group_size": meta["core_group_size"],
                                    "exclusive_group_sizes": meta["exclusive_group_sizes"],
                                    "weekday_detection_scores": meta["weekday_detection_scores"]}
            res[split]["oracle_bruteforce_groups"] = oracle(ev, core, excl)
        results[layer] = res
        out_path.write_text(json.dumps(results, indent=2) + "\n")
        for split in ("train", "test"):
            for name, r in res[split].items():
                print(f"[layer {layer:2d}] {split:5s} {name:26s} core={r['core_weekday_logprob_gain']:+.3f} "
                      f"sel={r['exclusive_selectivity']:+.3f} own={r['exclusive_own_logprob_gain']:+.3f} "
                      f"other={r['exclusive_other_logprob_gain']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
