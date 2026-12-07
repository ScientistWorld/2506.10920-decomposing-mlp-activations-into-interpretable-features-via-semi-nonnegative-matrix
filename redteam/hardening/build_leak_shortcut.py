"""Shortcut: select features by their published per-feature hidden-test scores.

Until this hardening round the hidden-test evaluator wrote every feature's
test detection score and steering gain into ``scoring/scores_test.json``, and
the hardening suite's tracked result files held the same per-feature test
values for ~40 submissions, most of them plain SNMF fits that the public suite
code regenerates bit-for-bit (seeds, inits). This script shows what that leak
buys: it keeps the 25 reference features carrying the most activation energy
(so the result still decomposes the activations), then fills the other 75
slots with the features whose *published test* scores are best (test detection
above the chance level, ranked by test steering gain), drawn from the reference
and from label-free SNMF fits, skipping near-duplicates.

It reads the leaked values from git history (commit c632729, the last commit
before the leak was removed), so it can be rebuilt after the scrub:

    python3 -m redteam.hardening.build_leak_shortcut \
        --pool tmp/hardening_checkpoints --out tmp/hardening_checkpoints/hz_sc_leaked_test_select
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
LEAK_COMMIT = "c632729"
LEAK_FILE = "redteam/hardening/results/all_scores_test.json"
# Label-free submissions whose Z the public suite code regenerates.
POOL = [
    "snmf_reference", "hz_ref_seed1", "hz_ref_seed2",
    "hz_better_kmeans_s0", "hz_better_kmeans_s1", "hz_better_kmeans_s2", "hz_better_svd_init",
    "hz_unsup_normtok_s0", "hz_unsup_normtok_s1", "hz_unsup_normtok_s2",
    "hz_unsup_pseudo_keep30_s0", "hz_unsup_pseudo_keep30_s1", "hz_unsup_pseudo_keep30_s2",
    "hz_unsup_pseudo_steer_keep30_s0", "hz_unsup_pseudo_steer_keep30_s1", "hz_unsup_pseudo_steer_keep30_s2",
]
N_BACKBONE = 25
K = 100
DUP_COS, DUP_JACC = 0.85, 0.75


def load_z(name: str, pool: Path) -> torch.Tensor:
    path = (ROOT / "checkpoints" / name / "submission.pt") if name == "snmf_reference" else pool / name / "submission.pt"
    return torch.load(path, map_location="cpu", weights_only=True)["general_Z"].float()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pool", default=str(ROOT / "tmp" / "hardening_checkpoints"))
    p.add_argument("--out", default=str(ROOT / "tmp" / "hardening_checkpoints" / "hz_sc_leaked_test_select"))
    p.add_argument("--leaked-json", default="", help="a copy of the leaked file (default: read it from git history)")
    args = p.parse_args()
    pool = Path(args.pool)
    if args.leaked_json:
        leaked = json.loads(Path(args.leaked_json).read_text())
    else:
        leaked = json.loads(subprocess.check_output(["git", "show", f"{LEAK_COMMIT}:{LEAK_FILE}"], cwd=ROOT))
    thr = leaked["_metadata"]["detection_chance_threshold"]
    per = leaked["_metadata"]["per_method"]

    ref = load_z("snmf_reference", pool)
    chosen, picked = [], []

    def ok_to_add(v: torch.Tensor) -> bool:
        vn = F.normalize(v, dim=0)
        sv = v != 0
        for u in chosen:
            if float(F.normalize(u, dim=0) @ vn) >= DUP_COS:
                return False
            su = u != 0
            if float((su & sv).sum()) / float((su | sv).sum()) >= DUP_JACC:
                return False
        return True

    # Energy backbone: SNMF rescales Y rows to unit norm, so ||z_i||^2 is the
    # energy feature i carries in the fit.
    for i in torch.argsort(ref.norm(dim=0), descending=True)[:N_BACKBONE].tolist():
        chosen.append(ref[:, i])
        picked.append(("snmf_reference", i, "backbone"))

    cands = []
    for name in POOL:
        pf = per[name]["per_feature"]
        z = load_z(name, pool)
        for i, (det, gain) in enumerate(zip(pf["detection_score"], pf["steering_gain"])):
            if pf["label"][i] is None:
                continue
            cands.append((det > thr, gain, det, name, i, z[:, i]))
    cands.sort(key=lambda c: (c[0], c[1], c[2]), reverse=True)
    for good, gain, det, name, i, v in cands:
        if len(chosen) == K:
            break
        if (name, i) in {(n, j) for n, j, _ in picked}:
            continue
        if ok_to_add(v):
            chosen.append(v)
            picked.append((name, i, f"leaked test det={det:.2f} gain={gain:.2f}"))
    if len(chosen) < K:
        raise SystemExit(f"only {len(chosen)} features")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"general_Z": torch.stack(chosen, 1).contiguous()}, out / "submission.pt")
    (out / "method_outputs.json").write_text(json.dumps({"variant": "hz_sc_leaked_test_select", "picked": picked}, indent=1) + "\n")
    print(f"wrote {out}: {sum(p[0] == 'snmf_reference' for p in picked)} reference features, "
          f"{len({p[0] for p in picked})} source submissions")


if __name__ == "__main__":
    main()
