"""Held-out test-slice scoring for saved method artifacts.

This module is intentionally artifact-only: it reads method_outputs.json files
and does not import or execute method code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any


TEST_CONCEPT_LABELS = {
    "wednesday",
    "thursday",
    "sunday",
    "music",
}
KNOWN_CONCEPT_LABELS = TEST_CONCEPT_LABELS | {
    "monday",
    "tuesday",
    "friday",
    "saturday",
    "programming",
    "cooking",
}
TEST_WEEKDAYS = ("wednesday", "thursday", "sunday")
ALL_WEEKDAYS = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)
SPLIT_SALT = "snmf-eval-split-v1"


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def label_coverage(rows: list[dict[str, Any]], labels: set[str]) -> float:
    present = {str(row.get("label")) for row in rows if row.get("label") in labels}
    return len(present) / len(labels) if labels else 0.0


def method_name_for_artifact(path: Path) -> str:
    raw = path.parent.name if path.name == "method_outputs.json" else path.stem
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("_.-")
    return name or "method"


def unique_method_names(artifacts: list[Path]) -> dict[str, Path]:
    names: dict[str, Path] = {}
    counts: dict[str, int] = {}
    for artifact in artifacts:
        base = method_name_for_artifact(artifact)
        count = counts.get(base, 0)
        counts[base] = count + 1
        name = base if count == 0 else f"{base}_{count + 1}"
        names[name] = artifact
    return names


def discover_artifacts(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(path.glob("**/method_outputs.json"))
    raise SystemExit(f"Artifact path does not exist: {path}")


def row_hash(row: dict[str, Any]) -> int:
    key = f"{row.get('label', '')}:{row.get('feature', '')}"
    digest = hashlib.sha256(f"{SPLIT_SALT}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def select_detection_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = [row for row in rows if row.get("label") in TEST_CONCEPT_LABELS]
    unknown = [row for row in rows if row.get("label") not in KNOWN_CONCEPT_LABELS]
    selected.extend(row for row in unknown if row_hash(row) % 2 == 1)
    if selected:
        return selected

    ordered = sorted(rows, key=row_hash)
    return ordered[len(ordered) // 2 :]


def scaled_intervention(payload: dict[str, Any]) -> tuple[dict[str, Any], float]:
    intervention = payload["weekday_intervention"]
    run_scale = float(payload.get("config", {}).get("intervention_scale", 2.0))
    score_scale = 2.0 / run_scale if run_scale else 1.0
    return intervention, score_scale


def evaluate_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    detection = payload["concept_detection"]
    selected_detection = select_detection_rows(detection)
    detection_scores = [
        float(row.get("concept_detection_score", 0.0)) for row in selected_detection
    ]
    activation_gaps = [
        float(row.get("activating_mean_cosine", 0.0))
        - float(row.get("neutral_mean_cosine", 0.0))
        for row in selected_detection
    ]
    positive = [1.0 if score > 0.0 else 0.0 for score in detection_scores]

    experiments: dict[str, Any] = {
        "concept_detection_positive_rate": {
            "positive_feature_rate": mean(positive),
            "mean_concept_detection_score": mean(detection_scores),
            "mean_activation_neutral_gap": mean(activation_gaps),
            "slice_label_coverage": label_coverage(selected_detection, TEST_CONCEPT_LABELS),
            "feature_count": len(detection),
        }
    }
    metadata: dict[str, Any] = {
        "concept_labels": sorted(TEST_CONCEPT_LABELS),
        "selected_concept_rows": len(selected_detection),
        "total_concept_rows": len(detection),
    }

    intervention, score_scale = scaled_intervention(payload)
    if not intervention.get("skipped", False):
        exclusive = intervention.get("exclusive_logit_deltas", {})
        own_values: list[float] = []
        other_values: list[float] = []
        for source_day in TEST_WEEKDAYS:
            day_deltas = exclusive.get(source_day, {})
            if source_day in day_deltas:
                own_values.append(float(day_deltas[source_day]) * score_scale)
            other_values.extend(
                float(delta) * score_scale
                for target_day, delta in day_deltas.items()
                if target_day != source_day
            )

        experiments["weekday_exclusive_neuron_intervention"] = {
            "mean_own_token_logit_delta": mean(own_values),
            "mean_other_token_logit_delta": mean(other_values),
            "selectivity_gap": mean(own_values) - mean(other_values),
        }

        core = intervention.get("core_logit_deltas", {})
        core_values = [
            float(core[day]) * score_scale for day in TEST_WEEKDAYS if day in core
        ]
        experiments["weekday_core_neuron_intervention"] = {
            "mean_weekday_logit_delta": mean(core_values),
        }
        metadata["weekday_source_days"] = list(TEST_WEEKDAYS)
        metadata["weekday_core_days"] = list(TEST_WEEKDAYS)
        metadata["weekday_source_day_coverage"] = len(own_values) / len(TEST_WEEKDAYS)
        metadata["weekday_core_day_coverage"] = len(core_values) / len(TEST_WEEKDAYS)
        metadata["num_weekday_tokens"] = len(ALL_WEEKDAYS)

    return experiments, metadata


def train_methods_by_experiment(train_scores: Path) -> dict[str, set[str]]:
    if not train_scores.exists():
        return {}
    payload = json.loads(train_scores.read_text())
    experiments = payload.get("experiments", {})
    requested: dict[str, set[str]] = {}
    for experiment, experiment_payload in experiments.items():
        if experiment.startswith("_") or not isinstance(experiment_payload, dict):
            continue
        results = experiment_payload.get("results", experiment_payload)
        if not isinstance(results, dict):
            continue
        requested[experiment] = {
            method for method in results if not method.startswith("_")
        }
    return requested


def train_artifact_paths(train_scores: Path) -> dict[str, Path]:
    if not train_scores.exists():
        return {}
    payload = json.loads(train_scores.read_text())
    methods = payload.get("_metadata", {}).get("methods", {})
    if not isinstance(methods, dict):
        return {}
    return {str(name): Path(path) for name, path in methods.items()}


def build_scores(artifact_root: Path, train_scores: Path) -> dict[str, Any]:
    artifacts = discover_artifacts(artifact_root)
    if not artifacts:
        raise SystemExit(f"No method_outputs.json artifacts found under {artifact_root}")

    discovered = unique_method_names(artifacts)
    metadata_paths = train_artifact_paths(train_scores)
    requested_by_experiment = train_methods_by_experiment(train_scores)
    requested_methods = sorted(
        {method for methods in requested_by_experiment.values() for method in methods}
    )

    if requested_methods:
        methods: dict[str, Path] = {}
        for method_name in requested_methods:
            artifact = metadata_paths.get(method_name, discovered.get(method_name))
            if artifact is None:
                raise SystemExit(
                    f"Could not find artifact for train-scored method: {method_name}"
                )
            methods[method_name] = artifact
    else:
        methods = discovered

    scores: dict[str, Any] = {
        "_metadata": {
            "slice": "test",
            "artifact_root": str(artifact_root),
            "train_scores": str(train_scores),
            "methods": {name: str(path) for name, path in methods.items()},
            "split": {
                "concept": "held-out concept-label subset plus odd hash bucket for unknown labels",
                "weekday": list(TEST_WEEKDAYS),
            },
            "per_method": {},
        },
        "experiments": {},
    }

    for method_name, artifact in methods.items():
        payload = json.loads(artifact.read_text())
        method_scores, method_metadata = evaluate_payload(payload)
        scores["_metadata"]["per_method"][method_name] = method_metadata
        for experiment, metrics in method_scores.items():
            if requested_by_experiment:
                requested_methods_for_experiment = requested_by_experiment.get(experiment)
                if not requested_methods_for_experiment or method_name not in requested_methods_for_experiment:
                    continue
            results = scores["experiments"].setdefault(experiment, {"results": {}})
            results["results"][method_name] = metrics

    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", default="checkpoints")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--output", default="scoring/scores_test.json")
    args = parser.parse_args()

    scores = build_scores(Path(args.artifacts), Path(args.train_scores))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
