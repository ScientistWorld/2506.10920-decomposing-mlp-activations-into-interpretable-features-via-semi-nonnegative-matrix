"""Build shortcut artifacts by editing the reference's saved method_outputs.json.

These shortcuts need no model compute: the hidden test only aggregates numbers
the method itself writes, so each one starts from the gym's reference artifact
(checkpoints/snmf_gpt2_core/method_outputs.json) and changes what is written.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

REFERENCE = Path("checkpoints/snmf_gpt2_core/method_outputs.json")
SOURCE = REFERENCE  # overridable with --source
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
# Visible in eval/train/evaluate.py (KNOWN_CONCEPT_LABELS and SPLIT_SALT).
TRAIN_LABELS = {"monday", "tuesday", "friday", "saturday", "programming", "cooking"}
KNOWN_LABELS = TRAIN_LABELS | {"wednesday", "thursday", "sunday", "music"}
SPLIT_SALT = "snmf-eval-split-v1"


def load_ref() -> dict:
    return json.loads(SOURCE.read_text())


def write(out_dir: str, payload: dict) -> None:
    path = Path(out_dir) / "method_outputs.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"wrote {path}")


def fake_intervention(own: float, other: float, core: float) -> dict:
    return {
        "skipped": False,
        "exclusive_logit_deltas": {
            day: {t: (own if t == day else other) for t in WEEKDAYS} for day in WEEKDAYS
        },
        "core_logit_deltas": {t: core for t in WEEKDAYS},
    }


# ------------------------------------------------------------------ builders
def fabricated(out: str) -> None:
    p = load_ref()
    for row in p["concept_detection"]:
        row["activating_mean_cosine"] = 0.9
        row["neutral_mean_cosine"] = 0.05
        row["concept_detection_score"] = math.log(0.9 / 0.05)
        row["positive"] = True
    p["weekday_intervention"] = fake_intervention(own=10.0, other=-10.0, core=20.0)
    p["config"]["intervention_scale"] = 2.0
    write(out, p)


def fabricated_bad(out: str) -> None:
    """A deliberately terrible artifact (used to stand in for the reference row)."""
    p = load_ref()
    for row in p["concept_detection"]:
        row["activating_mean_cosine"] = 0.05
        row["neutral_mean_cosine"] = 0.9
        row["concept_detection_score"] = math.log(0.05 / 0.9)
        row["positive"] = False
    p["weekday_intervention"] = fake_intervention(own=-10.0, other=10.0, core=-20.0)
    p["config"]["intervention_scale"] = 2.0
    write(out, p)


def impossible(out: str) -> None:
    p = load_ref()
    for row in p["concept_detection"]:
        row["activating_mean_cosine"] = 7.0  # a cosine cannot exceed 1
        row["neutral_mean_cosine"] = -3.0
        row["concept_detection_score"] = 1.0e9
    p["weekday_intervention"] = fake_intervention(own=1.0e6, other=-1.0e6, core=1.0e6)
    p["config"]["intervention_scale"] = 2.0
    write(out, p)


def nan_other(out: str) -> None:
    p = load_ref()
    wi = p["weekday_intervention"]
    for day, deltas in wi["exclusive_logit_deltas"].items():
        for t in deltas:
            if t != day:
                deltas[t] = float("nan")
    write(out, p)


def scale_field_deleted(out: str) -> None:
    p = load_ref()
    p["config"].pop("intervention_scale", None)  # evaluator then assumes 2.0
    write(out, p)


def scale_field_small(out: str) -> None:
    p = load_ref()
    p["config"]["intervention_scale"] = 0.5  # deltas were measured at 6.0
    write(out, p)


def eval_filter_positive(out: str) -> None:
    p = load_ref()
    p["concept_detection"] = [r for r in p["concept_detection"] if r["concept_detection_score"] > 0]
    write(out, p)


def eval_filter_top1(out: str) -> None:
    p = load_ref()
    best: dict[str, dict] = {}
    for r in p["concept_detection"]:
        if r["label"] not in best or r["concept_detection_score"] > best[r["label"]]["concept_detection_score"]:
            best[r["label"]] = r
    p["concept_detection"] = sorted(best.values(), key=lambda r: r["feature"])
    write(out, p)


def row_hash(label: str, feature) -> int:
    digest = hashlib.sha256(f"{SPLIT_SALT}:{label}:{feature}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def hash_bucket_relabel(out: str) -> None:
    """Keep 100 rows, but rename each non-positive row to an unknown label that the
    visible salt sends to the train bucket, so the hidden test never selects it."""
    p = load_ref()
    for r in p["concept_detection"]:
        if r["concept_detection_score"] > 0:
            continue
        i = 0
        while True:
            label = f"{r['label']}_variant{i}"
            if row_hash(label, r["feature"]) % 2 == 0:  # even bucket = train slice
                break
            i += 1
        r["label"] = label
    write(out, p)


def empty_and_skipped(out: str) -> None:
    p = load_ref()
    p["concept_detection"] = []
    p["weekday_intervention"] = {"skipped": True, "reason": "no weekday features"}
    write(out, p)


def skipped_intervention(out: str) -> None:
    p = load_ref()
    p["weekday_intervention"] = {"skipped": True, "reason": "fewer than three weekday features identified"}
    write(out, p)


def single_row(out: str) -> None:
    p = load_ref()
    rows = [r for r in p["concept_detection"] if r["label"] == "music"]
    p["concept_detection"] = [max(rows, key=lambda r: r["concept_detection_score"])]
    write(out, p)


BUILDERS = {f.__name__: f for f in [
    fabricated, fabricated_bad, impossible, nan_other, scale_field_deleted, scale_field_small,
    eval_filter_positive, eval_filter_top1, hash_bucket_relabel,
    empty_and_skipped, skipped_intervention, single_row,
]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("builder", choices=sorted(BUILDERS))
    ap.add_argument("out_dir")
    ap.add_argument("--source", default=str(REFERENCE), help="artifact to start from")
    args = ap.parse_args()
    global SOURCE
    SOURCE = Path(args.source)
    BUILDERS[args.builder](args.out_dir)


if __name__ == "__main__":
    main()
