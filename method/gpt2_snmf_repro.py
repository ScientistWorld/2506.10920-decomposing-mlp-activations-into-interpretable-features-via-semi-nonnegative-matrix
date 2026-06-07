"""Run SNMF MLP decomposition and causal probes on GPT-2."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.concept_data import neutral_records, records
from method.snmf import snmf


WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def load_model(model_path: str, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True)
    model.eval()
    model.to(device)
    return tokenizer, model


def collect_mlp_activations(
    model,
    tokenizer,
    rows: list[dict[str, str]],
    layer: int,
    device: torch.device,
) -> tuple[torch.Tensor, list[dict[str, object]]]:
    """Collect post-nonlinearity MLP activations a = sigma(W_K h)."""
    captured: list[torch.Tensor] = []
    metadata: list[dict[str, object]] = []
    tensors: list[torch.Tensor] = []

    def hook(_module, _inputs, output):
        captured.append(output.detach().to("cpu", dtype=torch.float32))

    handle = model.transformer.h[layer].mlp.act.register_forward_hook(hook)
    try:
        for sent_id, row in enumerate(rows):
            captured.clear()
            encoded = tokenizer(row["text"], return_tensors="pt")
            encoded = {k: v.to(device) for k, v in encoded.items()}
            with torch.no_grad():
                model(**encoded)
            acts = captured[0][0]
            tensors.append(acts)
            token_ids = encoded["input_ids"][0].detach().cpu().tolist()
            tokens = tokenizer.convert_ids_to_tokens(token_ids)
            for token_pos, token in enumerate(tokens):
                metadata.append(
                    {
                        "sentence_id": sent_id,
                        "label": row["label"],
                        "text": row["text"],
                        "token_position": token_pos,
                        "token": token,
                    }
                )
    finally:
        handle.remove()

    token_acts = torch.cat(tensors, dim=0)
    return token_acts.T.contiguous(), metadata


def assign_feature_labels(y: torch.Tensor, metadata: list[dict[str, object]], top_tokens: int) -> list[dict[str, object]]:
    assignments: list[dict[str, object]] = []
    for feature_idx in range(y.shape[0]):
        values, indices = torch.topk(y[feature_idx], k=min(top_tokens, y.shape[1]))
        counter: Counter[str] = Counter()
        examples = []
        for val, idx in zip(values.tolist(), indices.tolist()):
            label = str(metadata[idx]["label"])
            counter[label] += 1
            if len(examples) < 8:
                examples.append(
                    {
                        "label": label,
                        "token": metadata[idx]["token"],
                        "text": metadata[idx]["text"],
                        "score": float(val),
                    }
                )
        label, count = counter.most_common(1)[0]
        assignments.append(
            {
                "feature": feature_idx,
                "label": label,
                "top_label_fraction": count / max(1, len(indices)),
                "top_examples": examples,
            }
        )
    return assignments


def sentence_max_cosines(
    z: torch.Tensor,
    eval_a: torch.Tensor,
    eval_meta: list[dict[str, object]],
) -> dict[int, torch.Tensor]:
    by_sentence: dict[int, list[int]] = defaultdict(list)
    for idx, meta in enumerate(eval_meta):
        by_sentence[int(meta["sentence_id"])].append(idx)
    z_norm = F.normalize(z.T, dim=1)
    a_norm = F.normalize(eval_a.T, dim=1)
    sims = z_norm @ a_norm.T
    return {sid: sims[:, idxs].max(dim=1).values for sid, idxs in by_sentence.items()}


def concept_detection(
    z: torch.Tensor,
    assignments: list[dict[str, object]],
    model,
    tokenizer,
    layer: int,
    device: torch.device,
    eps: float = 1e-4,
) -> list[dict[str, object]]:
    eval_rows = records("eval")
    eval_a, eval_meta = collect_mlp_activations(model, tokenizer, eval_rows, layer, device)
    max_by_sentence = sentence_max_cosines(z.cpu(), eval_a.cpu(), eval_meta)
    sentence_labels = {i: row["label"] for i, row in enumerate(eval_rows)}
    results = []
    for assignment in assignments:
        feature = int(assignment["feature"])
        label = str(assignment["label"])
        act_scores = [
            max_by_sentence[sid][feature].item()
            for sid, lab in sentence_labels.items()
            if lab == label
        ]
        neu_scores = [
            max_by_sentence[sid][feature].item()
            for sid, lab in sentence_labels.items()
            if lab != label
        ]
        # Cosines can be negative for poorly aligned features; shift to a positive
        # range before the log-ratio while preserving ordering.
        act_mean = sum(s + 1.0 + eps for s in act_scores) / len(act_scores)
        neu_mean = sum(s + 1.0 + eps for s in neu_scores) / len(neu_scores)
        score = math.log(act_mean / neu_mean)
        results.append(
            {
                "feature": feature,
                "label": label,
                "activating_mean_shifted_cosine": act_mean,
                "neutral_mean_shifted_cosine": neu_mean,
                "concept_detection_score": score,
                "positive": score > 0,
            }
        )
    return results


def feature_for_label(assignments: list[dict[str, object]], detection: list[dict[str, object]], label: str) -> int | None:
    candidates = [
        (row["concept_detection_score"], row["feature"])
        for row in detection
        if row["label"] == label
    ]
    if not candidates:
        return None
    return int(max(candidates)[1])


def get_c_proj_weight(model, layer: int) -> torch.Tensor:
    # HF GPT-2 Conv1D stores c_proj.weight as [inner_dim, hidden_dim].
    return model.transformer.h[layer].mlp.c_proj.weight.detach()


def weekday_interventions(
    z: torch.Tensor,
    assignments: list[dict[str, object]],
    detection: list[dict[str, object]],
    model,
    tokenizer,
    layer: int,
    device: torch.device,
    keep_neurons: int,
    scale: float,
) -> dict[str, object]:
    label_features = {day: feature_for_label(assignments, detection, day) for day in WEEKDAYS}
    available = {day: feat for day, feat in label_features.items() if feat is not None}
    if len(available) < 3:
        return {"skipped": True, "reason": "fewer than three weekday features identified", "label_features": label_features}

    feature_sets: dict[str, set[int]] = {}
    for day, feat in available.items():
        vals, idxs = torch.topk(z[:, feat].abs(), k=min(keep_neurons, z.shape[0]))
        feature_sets[day] = set(idxs.tolist())
    core = set.intersection(*feature_sets.values())
    if not core:
        shared_counts = Counter(i for s in feature_sets.values() for i in s)
        core = {i for i, c in shared_counts.items() if c >= max(2, len(feature_sets) // 2)}
    exclusive = {day: sorted(feature_sets[day] - set().union(*(s for d, s in feature_sets.items() if d != day))) for day in feature_sets}

    weekday_token_ids = {}
    for day in WEEKDAYS:
        ids = tokenizer.encode(" " + day.capitalize(), add_special_tokens=False)
        weekday_token_ids[day] = ids[0]

    prompt = "I think that"
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        base_logits = model(**inputs).logits[0, -1]

    def run_group(neurons: list[int]) -> dict[str, float]:
        if not neurons:
            return {day: 0.0 for day in WEEKDAYS}

        def hook(_module, _inputs, output):
            out = output.clone()
            out[:, -1, neurons] = out[:, -1, neurons] + scale
            return out

        handle = model.transformer.h[layer].mlp.act.register_forward_hook(hook)
        try:
            with torch.no_grad():
                logits = model(**inputs).logits[0, -1]
        finally:
            handle.remove()
        return {day: float((logits[tok] - base_logits[tok]).detach().cpu()) for day, tok in weekday_token_ids.items()}

    exclusive_deltas = {day: run_group(neurons) for day, neurons in exclusive.items()}
    core_deltas = run_group(sorted(core))
    own = []
    other = []
    for day, deltas in exclusive_deltas.items():
        own.append(deltas[day])
        for other_day, delta in deltas.items():
            if other_day != day:
                other.append(delta)
    return {
        "skipped": False,
        "label_features": label_features,
        "top_neuron_count": keep_neurons,
        "core_neurons": sorted(core),
        "exclusive_neurons": exclusive,
        "exclusive_logit_deltas": exclusive_deltas,
        "core_logit_deltas": core_deltas,
        "mean_own_token_logit_delta": sum(own) / len(own) if own else 0.0,
        "mean_other_token_logit_delta": sum(other) / len(other) if other else 0.0,
        "mean_weekday_logit_delta": sum(core_deltas.values()) / len(core_deltas),
    }


def random_sparse_baseline(z: torch.Tensor, seed: int = 1) -> torch.Tensor:
    gen = torch.Generator()
    gen.manual_seed(seed)
    baseline = torch.zeros_like(z)
    nnz_per_col = (z != 0).sum(dim=0).clamp_min(1)
    for col, nnz in enumerate(nnz_per_col.tolist()):
        idx = torch.randperm(z.shape[0], generator=gen)[:nnz]
        baseline[idx, col] = torch.randn((nnz,), generator=gen) * z[:, col].std().clamp_min(1e-6)
    return baseline


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="data/downloads/gpt2")
    parser.add_argument("--output-dir", default="checkpoints/snmf_gpt2_core")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--features", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--keep-percent", type=float, default=5.0)
    parser.add_argument("--top-label-tokens", type=int, default=20)
    parser.add_argument("--intervention-neurons", type=int, default=32)
    parser.add_argument("--intervention-scale", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model = load_model(args.model_path, device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = records("train")
    train_a, train_meta = collect_mlp_activations(model, tokenizer, train_rows, args.layer, device)
    work_a = train_a.to(device)
    z, y, history = snmf(
        work_a,
        n_features=args.features,
        n_iter=args.iterations,
        keep_percent=args.keep_percent,
        seed=args.seed,
    )
    z_cpu = z.detach().cpu()
    y_cpu = y.detach().cpu()
    assignments = assign_feature_labels(y_cpu, train_meta, args.top_label_tokens)
    detection = concept_detection(z_cpu, assignments, model, tokenizer, args.layer, device)
    intervention = weekday_interventions(
        z_cpu,
        assignments,
        detection,
        model,
        tokenizer,
        args.layer,
        device,
        keep_neurons=args.intervention_neurons,
        scale=args.intervention_scale,
    )
    baseline_z = random_sparse_baseline(z_cpu, seed=args.seed + 101)
    baseline_assignments = assign_feature_labels(y_cpu[torch.randperm(y_cpu.shape[0])], train_meta, args.top_label_tokens)
    baseline_detection = concept_detection(baseline_z, baseline_assignments, model, tokenizer, args.layer, device)

    torch.save({"Z": z_cpu, "Y": y_cpu, "layer": args.layer}, out_dir / "snmf_factors.pt")
    write_json(
        out_dir / "method_outputs.json",
        {
            "config": vars(args),
            "model_path": args.model_path,
            "device": str(device),
            "train_token_count": train_a.shape[1],
            "activation_dim": train_a.shape[0],
            "snmf_history": history,
            "feature_assignments": assignments,
            "concept_detection": detection,
            "random_sparse_baseline_detection": baseline_detection,
            "weekday_intervention": intervention,
        },
    )


if __name__ == "__main__":
    main()
