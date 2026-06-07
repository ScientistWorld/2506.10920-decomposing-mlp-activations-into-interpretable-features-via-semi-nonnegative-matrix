"""Aggregate method artifacts into scoring/scores.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def evaluate(artifact: Path) -> dict[str, object]:
    payload = json.loads(artifact.read_text())
    detection = payload["concept_detection"]
    baseline_detection = payload.get("random_sparse_baseline_detection", [])
    intervention = payload["weekday_intervention"]

    snmf_positive = [1.0 if row["positive"] else 0.0 for row in detection]
    snmf_scores = [float(row["concept_detection_score"]) for row in detection]
    base_positive = [1.0 if row["positive"] else 0.0 for row in baseline_detection]
    base_scores = [float(row["concept_detection_score"]) for row in baseline_detection]

    scores: dict[str, object] = {
        "experiments": {
            "concept_detection_positive_rate": {
                "results": {
                    "snmf_k100": {
                        "positive_feature_rate": mean(snmf_positive),
                        "mean_concept_detection_score": mean(snmf_scores),
                        "feature_count": len(detection),
                    },
                    "random_sparse": {
                        "positive_feature_rate": mean(base_positive),
                        "mean_concept_detection_score": mean(base_scores),
                        "feature_count": len(baseline_detection),
                    },
                }
            }
        }
    }
    if not intervention.get("skipped", False):
        scores["experiments"]["weekday_exclusive_neuron_intervention"] = {
            "results": {
                "snmf_weekday_exclusive": {
                    "mean_own_token_logit_delta": intervention["mean_own_token_logit_delta"],
                    "mean_other_token_logit_delta": intervention["mean_other_token_logit_delta"],
                }
            }
        }
        scores["experiments"]["weekday_core_neuron_intervention"] = {
            "results": {
                "snmf_weekday_core": {
                    "mean_weekday_logit_delta": intervention["mean_weekday_logit_delta"],
                    "num_weekday_tokens": 7,
                }
            }
        }
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", default="checkpoints/snmf_gpt2_core/method_outputs.json")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()
    scores = evaluate(Path(args.artifact))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
