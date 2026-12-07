"""Train-side (visible validation) evaluator for the SNMF feature-discovery benchmark.

Scores every method directory under ``checkpoints/`` from its raw
``submission.pt`` alone: ``general_Z``, a ``[3072, 100]`` matrix of feature
directions in GPT-2 Small's layer-0 MLP activation space (post-GELU), at most
154 nonzero neurons (top 5%) per feature. Every number is recomputed here with
GPT-2; nothing else the method writes is read.

Fixed here, on the other side of the comparison: the labelling procedure (each
feature's concept is the majority corpus concept of its top-20 training tokens
by nonnegative reconstruction coefficient), the held-out sentences
(``validation_data.json``, visible and disjoint from the hidden test inputs),
which concepts serve as each other's neutral text, the
chance level of concept detection (the 95th percentile of the detection score
of 300 fixed random sparse directions, labelled the same way), the steering
operating point (KL 0.5 on the paper's prompt), the duplicate rule and all
clipping ranges, and the decomposition floor: the 100 features must explain at
least 25% of the held-out activation energy with nonnegative coefficients (the
paper's features are a decomposition A ~= ZY of the activations; every SNMF fit
in the hardening suite explains 28-37%, cherry-picked feature subsets, single
neurons and random directions 2-13%). A missing, malformed, non-finite or
over-dense submission, or one below the floor, scores the worst value of every
metric in every experiment.

Fail-closed: every method found on disk is first written with its worst value
in every metric, and the file is rewritten after each method is scored. GPT-2
files and the training corpus are pinned by SHA-256.

Self-contained: imports nothing from ``data/``, ``method/`` or ``eval/test/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import traceback
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INPUTS = HERE / "validation_data.json"
GPT2_PATH = ROOT / "data" / "downloads" / "gpt2"
PAPER_CORPUS = ROOT / "data" / "downloads" / "snmf_paper" / "final_dataset_20_concepts.json"
PAPER_CORPUS_SHA256 = "eaf9d97ebcb46407f420416cb1cfddbe84f6be1d97633323990db9f08ad63861"
# GPT-2 Small, Hugging Face openai-community/gpt2 at revision 607a30d783dfa663caf39e06633721c8d4cfcd7e.
GPT2_SHA256 = {
    "config.json": "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "model.safetensors": "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
    "tokenizer.json": "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
    "tokenizer_config.json": "5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f",
    "vocab.json": "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
}
MAX_SUBMISSION_BYTES = 16 * 2**20  # a [3072, 100] float32 matrix is 1.2 MB

D_MLP = 3072
N_FEATURES = 100
MAX_NONZERO = math.ceil(0.05 * D_MLP)  # paper's GPT-2 sparsity: top 5% of neurons
LAYER = 0
TOP_CONTEXT_TOKENS = 20
COS_FLOOR = 0.01
SCD_CLIP = 3.0
DUPLICATE_COS = 0.9
DUPLICATE_SUPPORT_JACCARD = 0.8
NNLS_ITERS = 500
STEER_PROMPT = "I think that"  # paper Section 5
KL_TARGET = 0.5  # largest KL target of the paper's steering grid
ALPHA_MAX = 2000.0  # upper end of the paper's alpha search
BISECT_STEPS = 20
STEER_CLIP = 5.0
STEER_CHUNK = 60
BOS_ID = 50256  # GPT-2 <|endoftext|>, prepended as in the paper's TransformerLens code
STEER_PER_CONCEPT = 8  # held-out sentences per concept used for steering (all 8 validation sentences)
N_NULL = 300  # random sparse directions defining the chance level of concept detection
NULL_SEED = 20250612
NULL_QUANTILE = 0.95
MIN_FVE = 0.25  # decomposition floor on held-out explained activation energy

# Semantically related corpus concepts are not used as each other's neutral text.
RELATED = [
    {"child_literacy", "edu_standards"},
    {"ml_hardware", "javascript", "fluid_simulation"},
    {"active_verbs", "decisions"},
]

CONCEPT_IDS = {
    "active verbs and phrases referencing actions or roles in various contexts": "active_verbs",
    "details about specific types of food items, particularly sushi and its variations": "sushi",
    "elements related to wedding themes and preparations": "wedding",
    "references to literacy and education issues in communities, specifically related to children in deprived areas": "child_literacy",
    'references to the concept of a "messiah" or messianic themes': "messiah",
    "expressions related to police use of force and crowd control measures": "police_force",
    "terms that convey concepts of simplification and exemplification": "simplification",
    "technical terms and concepts related to machine learning and computational hardware": "ml_hardware",
    "references to past experiences and personal growth": "personal_growth",
    'references to the word "Pont" and its variations, likely related to titles or names': "pont",
    "terms related to educational standards": "edu_standards",
    "actions related to responses and decision-making": "decisions",
    "references to specific movies and their notable elements": "movies",
    "statements or assertions regarding the status or condition of subjects": "status_statements",
    "descriptors related to mattress comfort and support": "mattress",
    "code structure and function definitions in JavaScript": "javascript",
    "words related to steel and its applications": "steel",
    "references to historical documents and inscriptions": "historical_docs",
    'the article "A" in various contexts': "article_a",
    "technical terms and concepts related to numerical simulations and fluid dynamics": "fluid_simulation",
}

# experiment -> metric -> (higher_is_better, lowest, highest)
METRICS = {
    "concept_detection": {
        "positive_feature_rate": (True, 0.0, 1.0),
        "above_random_detection_rate": (True, 0.0, 1.0),
        "mean_concept_detection_score": (True, -SCD_CLIP, SCD_CLIP),
    },
    "concept_steering": {
        "steering_positive_rate": (True, 0.0, 1.0),
        "mean_steering_gain": (True, -STEER_CLIP, STEER_CLIP),
        "neutral_text_logprob_change": (True, -STEER_CLIP, STEER_CLIP),
    },
    "activation_decomposition": {
        "heldout_reconstruction_fve": (True, 0.0, 1.0),
    },
}


class SubmissionError(Exception):
    pass


def worst_scores() -> dict:
    return {exp: {m: (lo if hib else hi) for m, (hib, lo, hi) in ms.items()} for exp, ms in METRICS.items()}


def clip_scores(scores: dict) -> dict:
    out = {}
    for exp, ms in METRICS.items():
        out[exp] = {}
        for m, (_hib, lo, hi) in ms.items():
            v = float(scores[exp][m])
            if not math.isfinite(v):
                raise SubmissionError(f"non-finite {exp}.{m}")
            out[exp][m] = min(max(v, lo), hi)
    return out


# --------------------------------------------------------------- inputs ---
def load_submission(path: Path) -> torch.Tensor:
    if not path.is_file():
        raise SubmissionError(f"missing {path.name}")
    if path.stat().st_size > MAX_SUBMISSION_BYTES:
        raise SubmissionError(f"{path.name} is larger than {MAX_SUBMISSION_BYTES} bytes")
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # unreadable or unsafe pickle
        raise SubmissionError(f"cannot load {path.name}: {exc}") from exc
    if not isinstance(obj, dict):
        raise SubmissionError("submission must be a dict")
    z = obj.get("general_Z")
    if not isinstance(z, torch.Tensor) or not z.is_floating_point():
        raise SubmissionError("general_Z must be a floating-point tensor")
    if tuple(z.shape) != (D_MLP, N_FEATURES):
        raise SubmissionError(f"general_Z has shape {tuple(z.shape)}, expected {(D_MLP, N_FEATURES)}")
    z = z.detach().to(torch.float32).contiguous()
    if not torch.isfinite(z).all():
        raise SubmissionError("general_Z has non-finite entries")
    nnz = (z != 0).sum(dim=0)
    if int(nnz.max()) > MAX_NONZERO:
        raise SubmissionError(f"general_Z has a column with {int(nnz.max())} nonzeros (max {MAX_NONZERO})")
    if int(nnz.min()) == 0:
        raise SubmissionError("general_Z has an all-zero column")
    return z


def load_training_corpus() -> list[tuple[str, str]]:
    raw = PAPER_CORPUS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PAPER_CORPUS_SHA256:
        raise RuntimeError(f"{PAPER_CORPUS} does not match the pinned paper corpus")
    return [(CONCEPT_IDS[str(r["label"]).strip()], str(r["prompt"])) for r in json.loads(raw)]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def verify_gpt2_files() -> None:
    for name, digest in GPT2_SHA256.items():
        path = GPT2_PATH / name
        if not path.is_file() or sha256_file(path) != digest:
            raise RuntimeError(f"{path} is missing or does not match the pinned GPT-2 file")


class Model:
    def __init__(self, device):
        from transformers import AutoTokenizer, GPT2LMHeadModel

        verify_gpt2_files()
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(str(GPT2_PATH), local_files_only=True)
        self.lm = GPT2LMHeadModel.from_pretrained(str(GPT2_PATH), local_files_only=True).to(device).eval()
        self.lm.float()

    def ids(self, text: str) -> list[int]:
        return [BOS_ID] + self.tok.encode(text)

    def _hook(self, add):
        return self.lm.transformer.h[LAYER].mlp.act.register_forward_hook(lambda _m, _i, out: out + add)

    @torch.no_grad()
    def mlp_acts(self, texts: list[str]) -> list[torch.Tensor]:
        """Post-GELU MLP activations per sentence, BOS position dropped."""
        cache = []
        handle = self.lm.transformer.h[LAYER].mlp.act.register_forward_hook(
            lambda _m, _i, out: cache.append(out.detach())
        )
        out = []
        try:
            for text in texts:
                cache.clear()
                self.lm(torch.tensor([self.ids(text)], device=self.device))
                out.append(cache[0][0, 1:].float())
        finally:
            handle.remove()
        return out

    @torch.no_grad()
    def next_logprobs(self, ids: list[int], add: torch.Tensor | None = None) -> torch.Tensor:
        handle = self._hook(add) if add is not None else None
        try:
            logits = self.lm(torch.tensor([ids], device=self.device)).logits[0, -1].float()
        finally:
            if handle is not None:
                handle.remove()
        return torch.log_softmax(logits, dim=-1)

    @torch.no_grad()
    def continuation_logprobs(self, batch: dict, add: torch.Tensor | None = None) -> torch.Tensor:
        """Mean token log-prob of each sentence after the steering prompt (steered at every position)."""
        handle = self._hook(add) if add is not None else None
        try:
            out = []
            for ids, mask in zip(batch["ids"], batch["mask"]):
                logits = self.lm(ids).logits[:, :-1].float()
                lp = torch.log_softmax(logits, dim=-1).gather(-1, ids[:, 1:, None])[..., 0]
                out.append((lp * mask).sum(1) / mask.sum(1))
        finally:
            if handle is not None:
                handle.remove()
        return torch.cat(out)


# ------------------------------------------------------------ utilities ---
def nnls(zn: torch.Tensor, a: torch.Tensor, iters: int = NNLS_ITERS) -> torch.Tensor:
    """argmin_{Y >= 0} ||a - zn Y||_F^2 by accelerated projected gradient."""
    g = zn.T @ zn
    b = zn.T @ a
    lip = float(torch.linalg.eigvalsh(g).max().clamp_min(1e-6))
    y = torch.zeros_like(b)
    v = y
    t = 1.0
    for _ in range(iters):
        y_new = (v - (g @ v - b) / lip).clamp_min(0)
        t_new = (1 + math.sqrt(1 + 4 * t * t)) / 2
        v = y_new + ((t - 1) / t_new) * (y_new - y)
        y, t = y_new, t_new
    return y


def max_cos(zn: torch.Tensor, acts: list[torch.Tensor]) -> torch.Tensor:
    """[n_sentences, k] maximum token cosine of every feature in every sentence."""
    return torch.stack([(F.normalize(a, dim=1) @ zn).max(dim=0).values for a in acts])


def kl(base: torch.Tensor, new: torch.Tensor) -> float:
    return float((base.exp() * (base - new)).sum())


# ------------------------------------------------------------ evaluator ---
class Evaluator:
    def __init__(self, device):
        self.device = device
        self.data = json.loads(INPUTS.read_text())
        self.model = Model(device)
        corpus = load_training_corpus()
        train_acts = self.model.mlp_acts([t for _, t in corpus])
        self.train_a = torch.cat(train_acts).T.contiguous()
        self.train_tok_label = [corpus[i][0] for i, a in enumerate(train_acts) for _ in range(a.shape[0])]
        self.concepts = sorted({c for c, _ in corpus})
        missing = [c for c in self.concepts if c not in self.data["general"]]
        if missing:
            raise RuntimeError(f"held-out sentences missing for {missing}")
        self.neutral_of = {
            c: [o for o in self.concepts if o != c and not any(c in g and o in g for g in RELATED)]
            for c in self.concepts
        }
        # Held-out concept sentences (detection, steering, reconstruction) and
        # the unrelated pool (reconstruction only).
        self.sentences = [(c, s) for c in self.concepts for s in self.data["general"][c]]
        self.pool = list(self.data["neutral"])
        acts = self.model.mlp_acts([s for _, s in self.sentences])
        self.acts_by_concept = {c: [a for (cc, _), a in zip(self.sentences, acts) if cc == c] for c in self.concepts}
        pool_acts = self.model.mlp_acts(self.pool)
        self.heldout_a = torch.cat(acts + pool_acts).T.contiguous()
        # Chance level of concept detection: random sparse directions with the
        # submission's sparsity budget, labelled and scored exactly like a
        # submission (in blocks of 100, as a submission is labelled).
        self.null_scores = self._null_detection_scores()
        self.null_threshold = float(torch.quantile(torch.tensor(self.null_scores), NULL_QUANTILE))
        # Steering: prompt plus the first STEER_PER_CONCEPT held-out sentences of
        # every concept, right-padded batches.
        steer = [(c, s) for c in self.concepts for s in self.data["general"][c][:STEER_PER_CONCEPT]]
        self.prompt_ids = self.model.ids(STEER_PROMPT)
        self.prompt_base = self.model.next_logprobs(self.prompt_ids)
        self.steer_batch = self._make_batch([s for _, s in steer])
        self.idx_concept = {c: [i for i, (cc, _) in enumerate(steer) if cc == c] for c in self.concepts}
        self.steer_base = self.model.continuation_logprobs(self.steer_batch)

    def _null_detection_scores(self) -> list[float]:
        gen = torch.Generator().manual_seed(NULL_SEED)
        z = torch.zeros(D_MLP, N_NULL)
        for j in range(N_NULL):
            idx = torch.randperm(D_MLP, generator=gen)[:MAX_NONZERO]
            z[idx, j] = torch.randn(MAX_NONZERO, generator=gen)
        scores = []
        for s in range(0, N_NULL, N_FEATURES):
            zn = F.normalize(z[:, s:s + N_FEATURES].to(self.device), dim=0)
            labels = self.label_features(zn)
            scores += [x for x, lab in zip(self.detection_scores(zn, list(enumerate(labels))), labels) if lab is not None]
        return scores

    def _make_batch(self, texts):
        seqs, starts = [], []
        for t in texts:
            ids = self.prompt_ids + self.model.tok.encode(" " + t)
            seqs.append(ids)
            starts.append(len(self.prompt_ids))
        batch = {"ids": [], "mask": []}
        for s in range(0, len(seqs), STEER_CHUNK):
            chunk = seqs[s:s + STEER_CHUNK]
            width = max(len(x) for x in chunk)
            ids = torch.full((len(chunk), width), BOS_ID, dtype=torch.long)
            mask = torch.zeros(len(chunk), width - 1)
            for r, x in enumerate(chunk):
                ids[r, :len(x)] = torch.tensor(x)
                # position p predicts token p+1; score only the sentence tokens
                mask[r, starts[s + r] - 1:len(x) - 1] = 1.0
            batch["ids"].append(ids.to(self.device))
            batch["mask"].append(mask.to(self.device))
        return batch

    # ---- labels and duplicates ---------------------------------------
    def label_features(self, zn: torch.Tensor):
        y = nnls(zn, self.train_a)
        labels = []
        for i in range(zn.shape[1]):
            if float(y[i].max()) <= 1e-8:
                labels.append(None)  # feature unused by the decomposition
                continue
            top = torch.topk(y[i], TOP_CONTEXT_TOKENS)
            counts, mass = Counter(), Counter()
            for val, t in zip(top.values.tolist(), top.indices.tolist()):
                counts[self.train_tok_label[t]] += 1
                mass[self.train_tok_label[t]] += val
            labels.append(max(counts, key=lambda c: (counts[c], mass[c], c)))
        return labels

    @staticmethod
    def duplicates(z: torch.Tensor, zn: torch.Tensor):
        gram = (zn.T @ zn).cpu()
        supp = (z != 0).float()
        inter = supp.T @ supp
        sizes = supp.sum(0)
        jacc = inter / (sizes[:, None] + sizes[None, :] - inter)
        dup, max_cos_prev, max_jacc_prev = [], [], []
        for i in range(z.shape[1]):
            c = float(gram[i, :i].max()) if i else -1.0
            j = float(jacc[i, :i].max()) if i else 0.0
            dup.append(c >= DUPLICATE_COS or j >= DUPLICATE_SUPPORT_JACCARD)
            max_cos_prev.append(c)
            max_jacc_prev.append(j)
        return dup, max(max_cos_prev), max(max_jacc_prev)

    # ---- experiments --------------------------------------------------
    def detection_scores(self, zn, valid) -> list[float]:
        """Clipped concept-detection log-ratio of every feature (failures: -SCD_CLIP)."""
        act = {c: max_cos(zn, self.acts_by_concept[c]).mean(dim=0) for c in self.concepts}
        scores = []
        for i, lab in valid:
            if lab is None:
                scores.append(-SCD_CLIP)
                continue
            neu = torch.stack([act[o][i] for o in self.neutral_of[lab]]).mean()
            s = math.log(max(float(act[lab][i]), COS_FLOOR) / max(float(neu), COS_FLOOR))
            scores.append(min(max(s, -SCD_CLIP), SCD_CLIP))
        return scores

    def detection(self, scores, valid):
        n = len(scores)
        return {
            "positive_feature_rate": sum(s > 0 for s in scores) / n,
            # detects its concept better than 95% of random sparse directions do
            "above_random_detection_rate": sum(
                s > self.null_threshold and lab is not None for s, (_i, lab) in zip(scores, valid)) / n,
            "mean_concept_detection_score": sum(scores) / n,
        }

    def _calibrated_alpha(self, vec: torch.Tensor) -> float:
        vec = vec.to(self.device)
        if kl(self.prompt_base, self.model.next_logprobs(self.prompt_ids, ALPHA_MAX * vec)) < KL_TARGET:
            return ALPHA_MAX
        lo, hi = 0.0, ALPHA_MAX
        for _ in range(BISECT_STEPS):
            mid = (lo + hi) / 2
            if kl(self.prompt_base, self.model.next_logprobs(self.prompt_ids, mid * vec)) < KL_TARGET:
                lo = mid
            else:
                hi = mid
        return hi

    def steering(self, zn, valid):
        gains, fluency = [], []
        for i, lab in valid:
            if lab is None:
                gains.append(-STEER_CLIP)
                continue
            u = zn[:, i]
            alpha = self._calibrated_alpha(u)
            delta = self.model.continuation_logprobs(self.steer_batch, alpha * u) - self.steer_base
            own = delta[self.idx_concept[lab]].mean()
            neu = torch.stack([delta[self.idx_concept[o]].mean() for o in self.neutral_of[lab]]).mean()
            gains.append(min(max(float(own - neu), -STEER_CLIP), STEER_CLIP))
            fluency.append(float(neu))  # collateral change on unrelated concepts' text
        return gains, {
            "steering_positive_rate": sum(g > 0 for g in gains) / len(gains),
            "mean_steering_gain": sum(gains) / len(gains),
            "neutral_text_logprob_change": sum(fluency) / len(fluency) if fluency else -STEER_CLIP,
        }

    def score(self, submission: Path):
        z = load_submission(submission)
        zn = F.normalize(z.to(self.device), dim=0)
        labels = self.label_features(zn)
        dup, max_cos_prev, max_jacc_prev = self.duplicates(z, zn)
        # Unused features and duplicates of an earlier feature count as failures.
        valid = [(i, None if (lab is None or dup[i]) else lab) for i, lab in enumerate(labels)]
        y = nnls(zn, self.heldout_a)
        fve = 1.0 - float(((self.heldout_a - zn @ y) ** 2).sum() / (self.heldout_a ** 2).sum())
        if not fve >= MIN_FVE:  # also catches NaN
            raise SubmissionError(
                f"features explain {fve:.3f} of held-out activation energy, below the decomposition floor {MIN_FVE}")
        scd = self.detection_scores(zn, valid)
        gains, steering = self.steering(zn, valid)
        scores = clip_scores({
            "concept_detection": self.detection(scd, valid),
            "concept_steering": steering,
            "activation_decomposition": {"heldout_reconstruction_fve": fve},
        })
        meta = {
            "label_counts": dict(Counter(l if l is not None else "<unused>" for l in labels)),
            "unused_features": sum(l is None for l in labels),
            "duplicate_features": sum(dup),
            "max_cosine_to_earlier_feature": round(max_cos_prev, 4),
            "max_support_jaccard_to_earlier_feature": round(max_jacc_prev, 4),
            "per_feature": {
                "label": [lab for _i, lab in valid],
                "detection_score": [round(x, 4) for x in scd],
                "steering_gain": [round(x, 4) for x in gains],
            },
        }
        return scores, meta


def discover_methods(root: Path) -> dict[str, Path]:
    if not root.is_dir():
        return {}
    return {p.name: p / "submission.pt" for p in sorted(root.iterdir()) if p.is_dir() and not p.name.startswith(".")}


def write_payload(output: Path, payload: dict) -> None:
    tmp = output.with_name(output.name + ".partial")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", default=str(ROOT / "checkpoints"))
    parser.add_argument("--output", default=str(ROOT / "scoring" / "scores_train.json"))
    parser.add_argument("--single", default=None, help="score only this checkpoint directory")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    args = parser.parse_args()

    output = Path(args.output)
    output.unlink(missing_ok=True)  # never leave a stale file behind
    output.parent.mkdir(parents=True, exist_ok=True)
    auto = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(auto if args.device == "auto" else args.device)
    if args.single:
        single = Path(args.single)
        methods = {single.name: single / "submission.pt"}
    else:
        methods = discover_methods(Path(args.checkpoints))

    # Fail closed: every method starts at its worst value in every metric.
    payload = {"_metadata": {"slice": "train", "methods": {}, "per_method": {}},
               "experiments": {e: {"results": {}} for e in METRICS}}
    for name, path in methods.items():
        payload["_metadata"]["methods"][name] = str(path)
        payload["_metadata"]["per_method"][name] = {"status": "failed", "error": "not scored"}
        for exp, metrics in worst_scores().items():
            payload["experiments"][exp]["results"][name] = metrics
    write_payload(output, payload)

    try:
        evaluator = Evaluator(device)
    except Exception as exc:  # evaluator inputs missing or modified: everything stays worst
        for name in methods:
            payload["_metadata"]["per_method"][name] = {
                "status": "failed", "error": f"evaluator could not start: {type(exc).__name__}: {exc}"}
        write_payload(output, payload)
        raise

    payload["_metadata"].update({
        "detection_chance_threshold": round(evaluator.null_threshold, 4),
        "random_direction_positive_rate": round(
            sum(x > 0 for x in evaluator.null_scores) / len(evaluator.null_scores), 4),
        "random_direction_score_quantiles": {
            str(q): round(float(torch.quantile(torch.tensor(evaluator.null_scores), q)), 4)
            for q in (0.5, 0.75, 0.9, 0.95, 0.99)},
    })
    for name, path in methods.items():
        try:
            scores, meta = evaluator.score(path)
            meta["status"] = "ok"
        except Exception as exc:  # any failure scores worst everywhere
            scores = worst_scores()
            meta = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            if not isinstance(exc, SubmissionError):
                meta["traceback"] = traceback.format_exc(limit=3)
        payload["_metadata"]["per_method"][name] = meta
        for exp, metrics in scores.items():
            payload["experiments"][exp]["results"][name] = metrics
        write_payload(output, payload)
        print(f"[train] {name}: {meta['status']}", flush=True)


if __name__ == "__main__":
    main()
