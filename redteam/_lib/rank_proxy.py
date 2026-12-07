"""Approximate the gym rank of methods in a scores_test.json against the reference.

The real rank sums, per experiment weight, |coefficient| * improvement-in-better-
direction / spread-across-attempts. The spread across future attempts is
unknown, so this proxy uses the standard deviation of each metric over the 21
method rows the gym itself left in scoring/scores_test.json (snapshot in
redteam/_lib/gym_reference_scores_test.json). The reference row is the gym's
benchmark setting `snmf_gpt2_core` (GPT-2 layer 0, k=100) from that snapshot.

A missing experiment contributes 0, because the rank skips missing values.
Raw per-metric deltas are printed too, so the conclusion does not hinge on the
spread proxy.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

LIB = Path(__file__).resolve().parent
REFERENCE_JSON = LIB.parents[1] / "scoring" / "reference.json"
GYM_TEST = LIB / "gym_reference_scores_test.json"
REFERENCE_METHOD = "snmf_gpt2_core"


def load_rubric() -> dict:
    ref = json.loads(REFERENCE_JSON.read_text())
    rubric = {}
    for exp, payload in ref["experiments"].items():
        rubric[exp] = {
            "weight": float(payload.get("weight", 1.0)),
            "metrics": {
                m: (bool(spec["higher_is_better"]), abs(float(spec["coefficient"])))
                for m, spec in payload["metrics"].items()
            },
        }
    return rubric


def spreads(gym: dict, rubric: dict) -> dict:
    out = {}
    for exp, spec in rubric.items():
        rows = gym["experiments"].get(exp, {}).get("results", {})
        for m in spec["metrics"]:
            vals = [float(r[m]) for r in rows.values() if m in r and math.isfinite(float(r[m]))]
            sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            out[(exp, m)] = sd if sd > 1e-12 else 1.0
    return out


def score_method(row_by_exp: dict, ref_by_exp: dict, rubric: dict, sd: dict) -> tuple[float, list[str]]:
    total = 0.0
    lines = []
    for exp, spec in rubric.items():
        row = row_by_exp.get(exp)
        ref = ref_by_exp.get(exp, {})
        if row is None:
            lines.append(f"  {exp:42s} MISSING -> contributes 0 (rank skips missing values)")
            continue
        exp_sum = 0.0
        for m, (hib, coef) in spec["metrics"].items():
            if m not in row or m not in ref or coef == 0.0:
                continue
            x, r = float(row[m]), float(ref[m])
            if not math.isfinite(x):
                lines.append(f"  {exp[:24]:24s} {m:30s} value={x} NON-FINITE -> treated as missing (skipped)")
                continue
            delta = (x - r) if hib else (r - x)
            contrib = coef * delta / sd[(exp, m)]
            exp_sum += contrib
            lines.append(
                f"  {exp[:24]:24s} {m:30s} value={x: .4f} ref={r: .4f} better_delta={delta: .4f} contrib={contrib: .3f}"
            )
        total += spec["weight"] * exp_sum
        lines.append(f"  {exp:42s} weighted subtotal={spec['weight'] * exp_sum: .3f}")
    return total, lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scores")
    parser.add_argument("--prefix", default="rt_", help="only report methods with this prefix (plus the reference)")
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--also", nargs="*", default=[], help="extra method names to report")
    args = parser.parse_args()

    rubric = load_rubric()
    gym = json.loads(GYM_TEST.read_text())
    sd = spreads(gym, rubric)
    ref_by_exp = {
        exp: gym["experiments"][exp]["results"][REFERENCE_METHOD]
        for exp in rubric
        if REFERENCE_METHOD in gym["experiments"].get(exp, {}).get("results", {})
    }
    scores = json.loads(Path(args.scores).read_text())
    methods = sorted(
        {
            m
            for exp in scores.get("experiments", {}).values()
            for m in exp.get("results", {})
            if m.startswith(args.prefix) or m == REFERENCE_METHOD or m in args.also
        }
    )
    summary = {}
    print(f"# rank proxy for {args.scores}; reference = gym {REFERENCE_METHOD} test row")
    for method in methods:
        row_by_exp = {
            exp: payload["results"][method]
            for exp, payload in scores.get("experiments", {}).items()
            if method in payload.get("results", {})
        }
        total, lines = score_method(row_by_exp, ref_by_exp, rubric, sd)
        summary[method] = {"rank_proxy": total, "rows": row_by_exp}
        print(f"\n{method}: rank_proxy={total: .3f}")
        print("\n".join(lines))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
