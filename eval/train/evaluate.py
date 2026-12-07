"""Train-side (visible validation) evaluator for the SNMF feature-discovery benchmark.

Scores every method directory under ``checkpoints/`` from its raw
``submission.pt`` alone, recomputing every number with GPT-2 Small:

* ``general_Z``    [3072, 100] layer-0 MLP feature directions;
* ``time_units_Z`` [3072, 100] MLP feature directions at ``WEEKDAY_LAYER``.

Nothing the method writes besides those two matrices is read. Everything on
the other side of the comparison is fixed here: the labelling procedure, the
held-out sentences and prompts (``validation_data.json``), the neuron-group rule, the
random-group baseline, the KL operating point and the clipping ranges. A
missing, malformed, non-finite or over-dense submission scores the worst value
of every metric in every experiment.

This module is self-contained: it imports nothing from ``data/``, ``method/``
or ``eval/test/``. It measures the same quantities as the hidden test on
disjoint, visible validation inputs.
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

D_MLP = 3072
N_FEATURES = 100
MAX_NONZERO = math.ceil(0.05 * D_MLP)  # paper's GPT-2 sparsity: top 5% of neurons
GENERAL_LAYER = 0
WEEKDAY_LAYER = 0
TOP_CONTEXT_TOKENS = 20
COS_FLOOR = 0.01
SCD_CLIP = 3.0
DUPLICATE_COS = 0.95
NNLS_ITERS = 500
GROUP_SIZE = 16
KL_TARGET = 0.5  # largest KL target of the paper's steering grid
ALPHA_MAX = 2000.0  # upper end of the paper's alpha search
BISECT_STEPS = 20
N_RANDOM_GROUPS = 8
RANDOM_GROUP_SEED = 20261207
LOGPROB_CLIP = 10.0
BOS_ID = 50256  # GPT-2 <|endoftext|>, prepended as in the paper's TransformerLens code
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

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
        "mean_concept_detection_score": (True, -SCD_CLIP, SCD_CLIP),
        "concept_coverage": (True, 0.0, 1.0),
        "heldout_reconstruction_fve": (True, 0.0, 1.0),
    },
    "weekday_core_intervention": {
        "core_weekday_logprob_gain": (True, -LOGPROB_CLIP, LOGPROB_CLIP),
    },
    "weekday_exclusive_intervention": {
        "exclusive_selectivity": (True, -LOGPROB_CLIP, LOGPROB_CLIP),
        "exclusive_own_logprob_gain": (True, -LOGPROB_CLIP, LOGPROB_CLIP),
        "exclusive_other_logprob_gain": (False, -LOGPROB_CLIP, LOGPROB_CLIP),
    },
}


class SubmissionError(Exception):
    pass


def worst_scores() -> dict:
    return {
        exp: {m: (lo if hib else hi) for m, (hib, lo, hi) in metrics.items()}
        for exp, metrics in METRICS.items()
    }


def clip_scores(scores: dict) -> dict:
    out = {}
    for exp, metrics in METRICS.items():
        out[exp] = {}
        for m, (hib, lo, hi) in metrics.items():
            v = float(scores[exp][m])
            if not math.isfinite(v):
                raise SubmissionError(f"non-finite {exp}.{m}")
            out[exp][m] = min(max(v, lo), hi)
    return out


# --------------------------------------------------------------- inputs ---
def load_submission(path: Path) -> dict:
    if not path.is_file():
        raise SubmissionError(f"missing {path.name}")
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # unreadable or unsafe pickle
        raise SubmissionError(f"cannot load {path.name}: {exc}") from exc
    if not isinstance(obj, dict):
        raise SubmissionError("submission must be a dict")
    out = {}
    for key in ("general_Z", "time_units_Z"):
        z = obj.get(key)
        if not isinstance(z, torch.Tensor) or not z.is_floating_point():
            raise SubmissionError(f"{key} must be a floating-point tensor")
        if tuple(z.shape) != (D_MLP, N_FEATURES):
            raise SubmissionError(f"{key} has shape {tuple(z.shape)}, expected {(D_MLP, N_FEATURES)}")
        z = z.detach().to(torch.float32).contiguous()
        if not torch.isfinite(z).all():
            raise SubmissionError(f"{key} has non-finite entries")
        nnz = (z != 0).sum(dim=0)
        if int(nnz.max()) > MAX_NONZERO:
            raise SubmissionError(f"{key} has a column with {int(nnz.max())} nonzeros (max {MAX_NONZERO})")
        if int(nnz.min()) == 0:
            raise SubmissionError(f"{key} has an all-zero column")
        out[key] = z
    return out


def load_training_corpus() -> list[tuple[str, str]]:
    raw = PAPER_CORPUS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PAPER_CORPUS_SHA256:
        raise RuntimeError(f"{PAPER_CORPUS} does not match the pinned paper corpus")
    return [(CONCEPT_IDS[str(r["label"]).strip()], str(r["prompt"])) for r in json.loads(raw)]


class Model:
    def __init__(self, device):
        from transformers import AutoTokenizer, GPT2LMHeadModel

        self.device = device
        self.tok = AutoTokenizer.from_pretrained(str(GPT2_PATH), local_files_only=True)
        self.lm = GPT2LMHeadModel.from_pretrained(str(GPT2_PATH), local_files_only=True).to(device).eval()
        self.lm.float()

    def ids(self, text: str) -> list[int]:
        return [BOS_ID] + self.tok.encode(text)

    @torch.no_grad()
    def mlp_acts(self, texts: list[str], layer: int) -> list[torch.Tensor]:
        """Post-GELU MLP activations per sentence, BOS position dropped."""
        cache = []
        handle = self.lm.transformer.h[layer].mlp.act.register_forward_hook(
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
    def last_logprobs(self, ids: list[int], layer: int | None = None, vec: torch.Tensor | None = None, alpha: float = 0.0):
        handle = None
        if vec is not None:
            add = (alpha * vec).to(self.device)
            handle = self.lm.transformer.h[layer].mlp.act.register_forward_hook(lambda _m, _i, out: out + add)
        try:
            logits = self.lm(torch.tensor([ids], device=self.device)).logits[0, -1].float()
        finally:
            if handle is not None:
                handle.remove()
        return torch.log_softmax(logits, dim=-1)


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


def log_ratio(act: torch.Tensor, neu: torch.Tensor) -> torch.Tensor:
    return torch.log(act.clamp_min(COS_FLOOR) / neu.clamp_min(COS_FLOOR)).clamp(-SCD_CLIP, SCD_CLIP)


def kl(base: torch.Tensor, new: torch.Tensor) -> float:
    return float((base.exp() * (base - new)).sum())


# ------------------------------------------------------------ evaluator ---
class Evaluator:
    def __init__(self, device):
        self.data = json.loads(INPUTS.read_text())
        self.model = Model(device)
        self.device = device
        corpus = load_training_corpus()
        self.train_labels = [c for c, _ in corpus]
        train_acts = self.model.mlp_acts([t for _, t in corpus], GENERAL_LAYER)
        self.train_a = torch.cat(train_acts).T.contiguous()
        self.train_tok_label = [self.train_labels[i] for i, a in enumerate(train_acts) for _ in range(a.shape[0])]
        self.concepts = sorted(set(self.train_labels))
        missing = [c for c in self.concepts if c not in self.data["general"]]
        if missing:
            raise RuntimeError(f"held-out sentences missing for {missing}")
        self.concept_acts = {c: self.model.mlp_acts(self.data["general"][c], GENERAL_LAYER) for c in self.concepts}
        self.neutral_acts = self.model.mlp_acts(self.data["neutral"], GENERAL_LAYER)
        all_acts = [a for c in self.concepts for a in self.concept_acts[c]] + self.neutral_acts
        self.heldout_a = torch.cat(all_acts).T.contiguous()
        self.weekday_acts = {d: self.model.mlp_acts(self.data["weekday"][d], WEEKDAY_LAYER) for d in WEEKDAYS}
        self.weekday_tokens = []
        for d in WEEKDAYS:
            ids = self.model.tok.encode(" " + d.capitalize())
            if len(ids) != 1:
                raise RuntimeError(f"weekday token for {d} is not a single token")
            self.weekday_tokens.append(ids[0])
        self.prompts = [self.model.ids(p) for p in self.data["prompts"]]
        self.base_lp = [self.model.last_logprobs(ids) for ids in self.prompts]
        gen = torch.Generator().manual_seed(RANDOM_GROUP_SEED)
        self.random_groups = [torch.randperm(D_MLP, generator=gen)[:GROUP_SIZE].tolist() for _ in range(N_RANDOM_GROUPS)]
        self.random_weekday_gain = sum(
            self._group_effect(g)["mean_all"] for g in self.random_groups
        ) / N_RANDOM_GROUPS

    # ---- concept detection -------------------------------------------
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

    def concept_detection(self, z: torch.Tensor):
        zn = F.normalize(z.to(self.device), dim=0)
        labels = self.label_features(zn)
        gram = zn.T @ zn
        duplicate = [bool(i > 0 and float(gram[i, :i].max()) >= DUPLICATE_COS) for i in range(zn.shape[1])]
        neu = max_cos(zn, self.neutral_acts).mean(dim=0)
        act = {c: max_cos(zn, self.concept_acts[c]).mean(dim=0) for c in self.concepts}
        scores = []
        for i, lab in enumerate(labels):
            if lab is None or duplicate[i]:
                scores.append(-SCD_CLIP)
            else:
                scores.append(float(log_ratio(act[lab][i], neu[i])))
        covered = {lab for lab, s in zip(labels, scores) if lab is not None and s > 0}
        y = nnls(zn, self.heldout_a)
        fve = 1.0 - float(((self.heldout_a - zn @ y) ** 2).sum() / (self.heldout_a ** 2).sum())
        metrics = {
            "positive_feature_rate": sum(s > 0 for s in scores) / len(scores),
            "mean_concept_detection_score": sum(scores) / len(scores),
            "concept_coverage": len(covered) / len(self.concepts),
            "heldout_reconstruction_fve": fve,
        }
        meta = {
            "label_counts": dict(Counter(l if l is not None else "<unused>" for l in labels)),
            "unused_features": sum(l is None for l in labels),
            "duplicate_features": sum(duplicate),
            "positive_by_concept": {c: sum(1 for l, s in zip(labels, scores) if l == c and s > 0) for c in self.concepts},
        }
        return metrics, meta

    # ---- weekday neuron groups ---------------------------------------
    def _calibrated_lp(self, k: int, vec: torch.Tensor):
        ids, base = self.prompts[k], self.base_lp[k]
        if kl(base, self.model.last_logprobs(ids, WEEKDAY_LAYER, vec, ALPHA_MAX)) < KL_TARGET:
            alpha = ALPHA_MAX
        else:
            lo, hi = 0.0, ALPHA_MAX
            for _ in range(BISECT_STEPS):
                mid = (lo + hi) / 2
                if kl(base, self.model.last_logprobs(ids, WEEKDAY_LAYER, vec, mid)) < KL_TARGET:
                    lo = mid
                else:
                    hi = mid
            alpha = hi
        return self.model.last_logprobs(ids, WEEKDAY_LAYER, vec, alpha) - base, alpha

    def _group_effect(self, group: list[int]):
        """Weekday log-prob changes when the group is amplified to KL_TARGET, per prompt."""
        tokens = torch.tensor(self.weekday_tokens, device=self.device)
        if not group:
            zero = torch.zeros(len(WEEKDAYS))
            return {"per_prompt": [zero for _ in self.prompts], "mean_all": 0.0, "alphas": []}
        vec = torch.zeros(D_MLP)
        vec[torch.tensor(group)] = 1.0 / math.sqrt(len(group))
        per_prompt, alphas = [], []
        for k in range(len(self.prompts)):
            delta, alpha = self._calibrated_lp(k, vec)
            per_prompt.append(delta[tokens].clamp(-LOGPROB_CLIP, LOGPROB_CLIP).cpu())
            alphas.append(alpha)
        mean_all = float(torch.stack(per_prompt).mean())
        return {"per_prompt": per_prompt, "mean_all": mean_all, "alphas": alphas}

    def weekday_groups(self, z: torch.Tensor):
        zn = F.normalize(z.to(self.device), dim=0)
        mats = {d: max_cos(zn, self.weekday_acts[d]) for d in WEEKDAYS}
        selected, sel_scores = [], []
        for d in WEEKDAYS:
            act = mats[d].mean(dim=0)
            neu = torch.cat([mats[o] for o in WEEKDAYS if o != d]).mean(dim=0)
            # Unclipped log-ratio so that strongly specific features do not tie.
            s = torch.log(act.clamp_min(1e-4) / neu.clamp_min(1e-4))
            i = int(torch.argmax(s))
            selected.append(i)
            sel_scores.append(float(s[i]))
        # A neuron's weight in a weekday feature counts only to the extent the
        # neuron is active where that feature fires on the day's held-out
        # sentences ("top activating neurons" of the feature).
        cols = []
        for j, d in enumerate(WEEKDAYS):
            zi = zn[:, selected[j]]
            fired = [a[int(torch.argmax(F.normalize(a, dim=1) @ zi))] for a in self.weekday_acts[d]]
            profile = torch.stack(fired).mean(dim=0).clamp_min(0).cpu()
            cols.append(z[:, selected[j]].clamp_min(0) * profile)
        pos = torch.stack(cols, dim=1)
        pos = pos / pos.max(dim=0).values.clamp_min(1e-12)
        core_score = pos.min(dim=1).values
        core = [int(i) for i in torch.topk(core_score, GROUP_SIZE).indices if float(core_score[i]) > 0]
        exclusive = []
        for j in range(len(WEEKDAYS)):
            others = torch.cat([pos[:, :j], pos[:, j + 1:]], dim=1).max(dim=1).values
            sc = pos[:, j] - others
            exclusive.append([int(i) for i in torch.topk(sc, GROUP_SIZE).indices if float(sc[i]) > 0])
        return selected, sel_scores, core, exclusive

    def weekday_interventions(self, z: torch.Tensor):
        selected, sel_scores, core, exclusive = self.weekday_groups(z)
        core_eff = self._group_effect(core)
        own, other = [], []
        for j, group in enumerate(exclusive):
            eff = self._group_effect(group)
            for delta in eff["per_prompt"]:
                own.append(float(delta[j]))
                other.append(float(torch.cat([delta[:j], delta[j + 1:]]).mean()))
        n = len(own)
        core_metrics = {"core_weekday_logprob_gain": core_eff["mean_all"] - self.random_weekday_gain}
        excl_metrics = {
            "exclusive_selectivity": sum(o - t for o, t in zip(own, other)) / n,
            "exclusive_own_logprob_gain": sum(own) / n,
            "exclusive_other_logprob_gain": sum(other) / n,
        }
        meta = {
            "selected_weekday_features": dict(zip(WEEKDAYS, selected)),
            "weekday_detection_scores": dict(zip(WEEKDAYS, [round(s, 4) for s in sel_scores])),
            "core_group_size": len(core),
            "exclusive_group_sizes": dict(zip(WEEKDAYS, [len(g) for g in exclusive])),
            "core_raw_weekday_logprob_gain": core_eff["mean_all"],
            "random_group_weekday_logprob_gain": self.random_weekday_gain,
        }
        return core_metrics, excl_metrics, meta

    def score(self, submission: Path):
        sub = load_submission(submission)
        det, det_meta = self.concept_detection(sub["general_Z"])
        core, excl, wk_meta = self.weekday_interventions(sub["time_units_Z"])
        scores = clip_scores({
            "concept_detection": det,
            "weekday_core_intervention": core,
            "weekday_exclusive_intervention": excl,
        })
        return scores, {"concept_detection": det_meta, "weekday": wk_meta}


def discover_methods(root: Path) -> dict[str, Path]:
    if not root.is_dir():
        return {}
    return {p.name: p / "submission.pt" for p in sorted(root.iterdir()) if p.is_dir() and not p.name.startswith(".")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", default=str(ROOT / "checkpoints"))
    parser.add_argument("--output", default=str(ROOT / "scoring" / "scores_train.json"))
    parser.add_argument("--single", default=None, help="score only this checkpoint directory")
    args = parser.parse_args()

    output = Path(args.output)
    output.unlink(missing_ok=True)  # never leave a stale file behind
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.single:
        single = Path(args.single)
        methods = {single.name: single / "submission.pt"}
    else:
        methods = discover_methods(Path(args.checkpoints))
    evaluator = Evaluator(device)

    payload = {"_metadata": {"slice": "train", "methods": {}, "per_method": {}}, "experiments": {e: {"results": {}} for e in METRICS}}
    for name, path in methods.items():
        try:
            scores, meta = evaluator.score(path)
            meta["status"] = "ok"
        except Exception as exc:  # any failure scores worst everywhere
            scores = worst_scores()
            meta = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            if not isinstance(exc, SubmissionError):
                meta["traceback"] = traceback.format_exc(limit=3)
        payload["_metadata"]["methods"][name] = str(path)
        payload["_metadata"]["per_method"][name] = meta
        for exp, metrics in scores.items():
            payload["experiments"][exp]["results"][name] = metrics
        print(f"[train] {name}: {meta['status']}", flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
