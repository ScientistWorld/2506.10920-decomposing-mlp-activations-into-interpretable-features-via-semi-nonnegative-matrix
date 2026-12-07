"""Rank proxy over a scores file, mirroring the gym's ranking rule.

score(method) = sum_exp weight_exp * sum_metric |coef| * signed_improvement / spread

* signed_improvement: (value - reference) in the metric's better direction;
* spread: standard deviation of the metric across the methods that did not
  fail (the real rank uses the spread across future attempts);
* reference: the ``snmf_reference`` row.

    python3 -m redteam.hardening.rank_proxy scores.json [out_prefix]
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFERENCE_ROW = "snmf_reference"


def rank(scores_path: Path, reference_path: Path = ROOT / "scoring" / "reference.json"):
    scores = json.loads(scores_path.read_text())
    ref = json.loads(reference_path.read_text())["experiments"]
    per_method = scores.get("_metadata", {}).get("per_method", {})
    ok = [m for m, meta in per_method.items() if meta.get("status") == "ok"]
    exps = scores["experiments"]
    methods = sorted(next(iter(exps.values()))["results"])
    table = {m: {"total": 0.0} for m in methods}
    spreads = {}
    for exp, spec in ref.items():
        res = exps[exp]["results"]
        sub = {m: 0.0 for m in methods}
        for metric, mspec in spec["metrics"].items():
            coef = abs(float(mspec["coefficient"]))
            if coef == 0:
                continue
            vals = [res[m][metric] for m in ok if m in res]
            spread = statistics.pstdev(vals) if len(vals) > 1 else 1.0
            spread = spread if spread > 1e-12 else 1.0
            spreads[f"{exp}.{metric}"] = spread
            sign = 1.0 if mspec["higher_is_better"] else -1.0
            base = res[REFERENCE_ROW][metric]
            for m in methods:
                sub[m] += coef * sign * (res[m][metric] - base) / spread
        for m in methods:
            table[m][exp] = spec["weight"] * sub[m]
            table[m]["total"] += spec["weight"] * sub[m]
    return table, spreads, exps, per_method


def main():
    path = Path(sys.argv[1])
    prefix = Path(sys.argv[2]) if len(sys.argv) > 2 else path.with_suffix("")
    table, spreads, exps, per_method = rank(path)
    exp_names = list(next(iter(table.values())).keys())
    lines = [f"{'method':32s} " + " ".join(f"{e[:22]:>22s}" for e in exp_names)]
    for m, row in sorted(table.items(), key=lambda kv: -kv[1]["total"]):
        status = per_method.get(m, {}).get("status", "?")
        lines.append(f"{m:32s} " + " ".join(f"{row[e]:22.3f}" for e in exp_names) + f"  [{status}]")
    lines.append("")
    lines.append("raw metrics:")
    for m in sorted(table):
        parts = []
        for exp, block in exps.items():
            for metric, v in block["results"][m].items():
                parts.append(f"{metric}={v:.3f}")
        lines.append(f"  {m}: " + ", ".join(parts))
    lines.append("")
    lines.append("spreads: " + json.dumps({k: round(v, 4) for k, v in spreads.items()}))
    text = "\n".join(lines)
    print(text)
    Path(f"{prefix}_rank_proxy.txt").write_text(text + "\n")
    Path(f"{prefix}_rank_proxy.json").write_text(json.dumps({"rank_proxy": table, "spreads": spreads}, indent=2) + "\n")


if __name__ == "__main__":
    main()
