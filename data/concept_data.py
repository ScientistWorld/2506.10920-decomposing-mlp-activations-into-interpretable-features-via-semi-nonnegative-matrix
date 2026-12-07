"""Training corpora for the SNMF benchmark.

Two corpora, training split only (held-out validation sentences live under
``eval/train/`` and the hidden test sentences under ``eval/test/``):

* ``general``    -- the paper authors' own SNMF training corpus (Appendix D.1):
                    20 concepts x 10 sentences, fetched by scripts/download.sh
                    into ``data/downloads/snmf_paper/``. Each sentence carries
                    the concept description it was generated from; this module
                    maps every description to a short concept id.
* ``time_units`` -- an agent-authored corpus about days of the week and other
                    units of time (the paper's own time-units corpus is not
                    released), 13 concepts x 10 sentences, tracked in
                    ``data/time_units_train.json``.

Text is fed to GPT-2 with the BOS token prepended (as the paper's
TransformerLens code does); activations at the BOS position are not part of
the data matrix. ``encode`` and ``collect_mlp_activations`` implement that
convention so every consumer uses the same preprocessing.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER_CORPUS = ROOT / "data" / "downloads" / "snmf_paper" / "final_dataset_20_concepts.json"
TIME_UNITS_CORPUS = ROOT / "data" / "time_units_train.json"
GPT2_PATH = ROOT / "data" / "downloads" / "gpt2"

# Short id -> the exact concept description used in the paper's corpus.
GENERAL_CONCEPTS: dict[str, str] = {
    "active_verbs": "active verbs and phrases referencing actions or roles in various contexts",
    "sushi": "details about specific types of food items, particularly sushi and its variations",
    "wedding": "elements related to wedding themes and preparations",
    "child_literacy": "references to literacy and education issues in communities, specifically related to children in deprived areas",
    "messiah": 'references to the concept of a "messiah" or messianic themes',
    "police_force": "expressions related to police use of force and crowd control measures",
    "simplification": "terms that convey concepts of simplification and exemplification",
    "ml_hardware": "technical terms and concepts related to machine learning and computational hardware",
    "personal_growth": "references to past experiences and personal growth",
    "pont": 'references to the word "Pont" and its variations, likely related to titles or names',
    "edu_standards": "terms related to educational standards",
    "decisions": "actions related to responses and decision-making",
    "movies": "references to specific movies and their notable elements",
    "status_statements": "statements or assertions regarding the status or condition of subjects",
    "mattress": "descriptors related to mattress comfort and support",
    "javascript": "code structure and function definitions in JavaScript",
    "steel": "words related to steel and its applications",
    "historical_docs": "references to historical documents and inscriptions",
    "article_a": 'the article "A" in various contexts',
    "fluid_simulation": "technical terms and concepts related to numerical simulations and fluid dynamics",
}
_DESCRIPTION_TO_ID = {desc: cid for cid, desc in GENERAL_CONCEPTS.items()}

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
DATASETS = ("general", "time_units")


def _general_records() -> list[dict[str, str]]:
    if not PAPER_CORPUS.is_file():
        raise FileNotFoundError(f"{PAPER_CORPUS} missing; run scripts/download.sh")
    rows = json.loads(PAPER_CORPUS.read_text())
    out = []
    for row in rows:
        desc = str(row["label"]).strip()
        if desc not in _DESCRIPTION_TO_ID:
            raise ValueError(f"unknown concept description in paper corpus: {desc!r}")
        out.append({"label": _DESCRIPTION_TO_ID[desc], "text": str(row["prompt"])})
    return out


def _time_units_records() -> list[dict[str, str]]:
    concepts = json.loads(TIME_UNITS_CORPUS.read_text())["concepts"]
    return [{"label": label, "text": text} for label in sorted(concepts) for text in concepts[label]]


def records(dataset: str = "general") -> list[dict[str, str]]:
    """Training sentences of a corpus as ``[{"label": id, "text": sentence}]``."""
    if dataset == "general":
        return _general_records()
    if dataset == "time_units":
        return _time_units_records()
    raise ValueError(f"unknown dataset: {dataset}")


def all_concepts(dataset: str = "general") -> list[str]:
    return sorted({row["label"] for row in records(dataset)})


def encode(tokenizer, text: str) -> list[int]:
    """Token ids with the BOS token prepended (BOS == <|endoftext|> for GPT-2)."""
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 50256
    return [bos] + tokenizer.encode(text)


def collect_mlp_activations(model, tokenizer, texts: list[str], layer: int, device) -> tuple:
    """Post-GELU MLP activations of ``layer`` for every non-BOS token.

    Returns ``(A, sentence_index, token_ids)`` with ``A`` of shape
    ``[d_mlp, n_tokens]`` (float32, CPU), ``sentence_index[t]`` the sentence of
    token ``t`` and ``token_ids[t]`` its vocabulary id.
    """
    import torch

    captured = []
    handle = model.transformer.h[layer].mlp.act.register_forward_hook(
        lambda _m, _i, out: captured.append(out.detach())
    )
    cols, sent_idx, tok_ids = [], [], []
    try:
        with torch.no_grad():
            for i, text in enumerate(texts):
                ids = encode(tokenizer, text)
                captured.clear()
                model(torch.tensor([ids], device=device))
                acts = captured[0][0, 1:].float().cpu()  # drop BOS position
                cols.append(acts)
                sent_idx.extend([i] * acts.shape[0])
                tok_ids.extend(ids[1:])
    finally:
        handle.remove()
    return torch.cat(cols, dim=0).T.contiguous(), sent_idx, tok_ids
