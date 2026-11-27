"""Limit a learned fact adapter's effect using calibrated semantic question vectors."""

import argparse
import json
from pathlib import Path
import random

import torch

from .generate import load_core
from .online_facts import FactSession
from .qa import answer_f1, normalized, read_split
from .semantic_observer import device_for
from .equivalence_query import load_scope_query
from .train_semantics import digest


class ScopedSession:
    """The inference store contains only question keys, never answer values."""
    def __init__(self, session, query, threshold, max_question=96, capacity=8):
        if not -1 <= threshold <= 1 or min(max_question, capacity) < 1:
            raise ValueError("Cosine threshold and positive query/capacity limits required")
        if any(p.requires_grad for p in query.parameters()):
            raise ValueError("Query encoder must be frozen")
        self.session, self.query, self.threshold = session, query, threshold
        self.max_question, self.capacity, self.keys = max_question, capacity, {}

    @torch.no_grad()
    def vector(self, question):
        tokens = self.session.tokenizer.encode(question).ids[:self.max_question]
        return self.query.query(tokens).detach()

    @torch.no_grad()
    def decision(self, question):
        if not self.keys:
            return {"use_adapter": False, "similarity": None}
        vector = self.vector(question)
        score = torch.stack(list(self.keys.values())).mv(vector).max().item()
        return {"use_adapter": score >= self.threshold, "similarity": score}

    def observe_feedback(self, question, answer, version=None):
        # Reject stale supervision in FactSession before mutating the scope store.
        update = self.session.observe_feedback(question, answer, version)
        self.keys.pop(question, None)
        self.keys[question] = self.vector(question)
        while len(self.keys) > self.capacity:
            self.keys.pop(next(iter(self.keys)))
        return update

    def score(self, question, candidates, variant="exact"):
        return self.session.score(question, candidates, variant, self.decision(question)["use_adapter"])

    def generate(self, question, variant="exact", max_tokens=24):
        return self.session.generate(question, variant, max_tokens, self.decision(question)["use_adapter"])

    def save(self, path, core_hash, query_hash):
        path = Path(path)
        fact_path = path.with_suffix(".fact.pt")
        if path.exists() or fact_path.exists():
            raise ValueError("Scoped session already exists")
        self.session.save(fact_path, core_hash)
        torch.save({"task": "scoped_fact_session", "keys": self.keys, "threshold": self.threshold,
                    "max_question": self.max_question, "capacity": self.capacity,
                    "query_sha256": query_hash, "core_sha256": core_hash,
                    "fact_file": fact_path.name}, path)

    @classmethod
    def load(cls, core, query, path, core_hash, query_hash):
        path = Path(path)
        state = torch.load(path, weights_only=True, map_location=core.embedding.weight.device)
        if (state.get("task") != "scoped_fact_session" or state["query_sha256"] != query_hash
                or state["core_sha256"] != core_hash):
            raise ValueError("Scoped session provenance differs")
        session = FactSession.load(core, path.parent / state["fact_file"], core_hash)
        scoped = cls(session, query, state["threshold"], state["max_question"], state["capacity"])
        scoped.keys = state["keys"]
        return scoped


def load_components(args):
    device = device_for(args.device)
    torch.set_num_threads(2)
    query, tokenizer, checkpoint = load_scope_query(args.query, device)
    core = load_core(args.core, device).requires_grad_(False)
    if digest(args.core) != checkpoint["hashes"]["core"] or tokenizer.to_str() != core.text_tokenizer.to_str():
        raise ValueError("Query/core provenance differs")
    return core, query, checkpoint


def blocks(data, split, seed, episodes):
    rows = random.Random(seed).sample(read_split(data, split), episodes * 10)
    return [rows[i * 10:(i + 1) * 10] for i in range(episodes)]


@torch.no_grad()
def calibrate(args):
    core, query, checkpoint = load_components(args)
    rewrites = json.loads(args.paraphrases.read_text())["development"]
    rows = read_split(args.data, "development")
    helper = ScopedSession(FactSession(core, "frozen"), query, 0, checkpoint["limits"]["max_question"])
    vectors = torch.stack([helper.vector(r["question"]) for r in rows])
    indices = {r["id"]: i for i, r in enumerate(rows)}
    positive, hard, random_negative, examples = [], [], [], []
    for episode, block in enumerate(blocks(args.data, "development", 701, 4)[:2]):
        facts = block[:8]
        keys = vectors[[indices[r["id"]] for r in facts]]
        scores = (vectors @ keys.T).max(-1).values
        excluded = {r["source_id"] for r in facts}
        eligible = [i for i, r in enumerate(rows) if r["source_id"] not in excluded]
        hard_ids = sorted(eligible, key=lambda i: scores[i].item(), reverse=True)[:16]
        random_ids = random.Random(1001 + episode).sample([i for i in eligible if i not in hard_ids], 32)
        for r in facts:
            for variant, question in (("original", r["question"]), ("paraphrase", rewrites[r["id"]])):
                score = (keys @ helper.vector(question)).max().item()
                positive.append(score)
                examples.append({"episode": episode, "id": r["id"], "kind": variant, "positive": True, "similarity": score})
        for kind, ids, values in (("hard_negative", hard_ids, hard), ("random_negative", random_ids, random_negative)):
            for i in ids:
                score = scores[i].item(); values.append(score)
                examples.append({"episode": episode, "id": rows[i]["id"], "kind": kind, "positive": False, "similarity": score})
    # Search only development scores. Equal weight for positive recall and each
    # negative population avoids letting numerous easy negatives dominate.
    candidates = sorted(set([0.0, 1.0, *[e["similarity"] for e in examples]]))
    measurements = []
    for threshold in candidates:
        recall = sum(s >= threshold for s in positive) / len(positive)
        hard_rejection = sum(s < threshold for s in hard) / len(hard)
        random_rejection = sum(s < threshold for s in random_negative) / len(random_negative)
        measurements.append({"threshold": threshold, "positive_recall": recall, "hard_rejection": hard_rejection,
                             "random_rejection": random_rejection,
                             "utility": (recall + hard_rejection + random_rejection) / 3})
    best = max(measurements, key=lambda m: (m["utility"], m["positive_recall"], m["threshold"]))
    report = {"task": "scoped_query_calibration", "selected": best, "examples": examples,
              "core_sha256": digest(args.core), "query_sha256": digest(args.query),
              "paraphrases_sha256": digest(args.paraphrases), "development_sha256": digest(args.data / "development.jsonl"),
              "max_question": helper.max_question, "search": measurements,
              "limitation": "Agent-authored diagnostic rewrites, only two development sessions; gate is calibrated cosine threshold, not trained semantic equivalence."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(best), flush=True)


def probe(scoped, rows, targets, rewrites=None, include_frozen=False):
    result = []
    for row, target in zip(rows, targets, strict=True):
        question = rewrites[row["id"]] if rewrites else row["question"]
        decision = scoped.decision(question)
        candidates = [row["answer"], *row["distractors"]]
        for variant in ("exact", "wrapped"):
            scores = scoped.session.score(question, candidates, variant, decision["use_adapter"])
            generated = scoped.session.generate(question, variant, use_adapter=decision["use_adapter"])
            unscoped = scoped.session.generate(question, variant)
            prediction = candidates[max(range(len(scores)), key=scores.__getitem__)]
            record = {"id": row["id"], "question": question, "variant": variant, "target": target,
                           **decision, "generation": generated, "generation_correct": normalized(generated) == normalized(target),
                           "generation_f1": answer_f1(generated, target), "candidate_prediction": prediction,
                           "candidate_scores": scores, "candidate_correct": normalized(prediction) == normalized(target),
                           "unscoped_generation": unscoped, "unscoped_correct": normalized(unscoped) == normalized(target)}
            if include_frozen:
                frozen = scoped.session.generate(question, variant, use_adapter=False)
                record.update(frozen_generation=frozen, frozen_correct=normalized(frozen) == normalized(target))
            result.append(record)
    return result


def evaluate(args):
    core, query, checkpoint = load_components(args)
    calibration = json.loads(args.calibration.read_text())
    if (calibration["core_sha256"] != digest(args.core) or calibration["query_sha256"] != digest(args.query)
            or calibration["paraphrases_sha256"] != digest(args.paraphrases)):
        raise ValueError("Calibration provenance differs")
    rewrites = json.loads(args.paraphrases.read_text())["validation"]
    initial = {"core": {n: v.clone() for n, v in core.state_dict().items()},
               "query": {n: v.clone() for n, v in query.state_dict().items()}}
    records = []
    validation = read_split(args.data, "validation")
    hard_reference = json.loads(args.hard_reference.read_text()) if args.hard_reference else None
    if hard_reference and (hard_reference["core_sha256"] != digest(args.core) or
                           hard_reference["validation_sha256"] != digest(args.data / "validation.jsonl")):
        raise ValueError("Hard-question reference provenance differs")
    validation_by_id = {r["id"]: r for r in validation}
    vector_helper = ScopedSession(FactSession(core, "frozen"), query, 0, checkpoint["limits"]["max_question"])
    vectors = torch.stack([vector_helper.vector(r["question"]) for r in validation])
    for episode, block in enumerate(blocks(args.data, "validation", 42, args.episodes)):
        facts, unseen = block[:8], block[8:]
        session = FactSession(core, rank=32, steps=20, seed=args.adapter_seed + episode, replay_capacity=8)
        scoped = ScopedSession(session, query, calibration["selected"]["threshold"], checkpoint["limits"]["max_question"])
        stages = [{"stage": "unobserved_before", "probes": probe(scoped, unseen, [r["answer"] for r in unseen])}]
        if all(r["id"] in rewrites for r in facts):
            stages.append({"stage": "paraphrase_before", "probes": probe(scoped, facts, [r["answer"] for r in facts], rewrites)})
        for i, row in enumerate(facts):
            update = scoped.observe_feedback(row["question"], row["answer"])
            stages.append({"stage": "acquire", "fact_index": i, "update": update,
                           "probes": probe(scoped, facts[:i + 1], [r["answer"] for r in facts[:i + 1]])})
        if all(r["id"] in rewrites for r in facts):
            stages.append({"stage": "paraphrase_acquired", "probes": probe(scoped, facts, [r["answer"] for r in facts], rewrites)})
        changed = facts[0]["distractors"][0]
        scoped.observe_feedback(facts[0]["question"], changed)
        targets = [changed, *[r["answer"] for r in facts[1:]]]
        stages.append({"stage": "counterfactual_correction", "probes": probe(scoped, facts, targets)})
        if all(r["id"] in rewrites for r in facts):
            stages.append({"stage": "paraphrase_corrected", "probes": probe(scoped, facts, targets, rewrites)})
        stages.append({"stage": "unobserved_after", "probes": probe(scoped, unseen, [r["answer"] for r in unseen])})
        # Stress scope on the nearest unobserved questions, independently of
        # answer labels. These questions are never delivered as feedback.
        excluded = {r["source_id"] for r in facts}
        if hard_reference:
            reference_record = hard_reference["records"][episode]
            reference_stage = next(s for s in reference_record["stages"] if s["stage"] == "hard_unobserved_after")
            hard = [validation_by_id[p["id"]] for p in reference_stage["probes"] if p["variant"] == "exact"]
            if any(r["source_id"] in excluded for r in hard): raise ValueError("Reference includes feedback source")
        else:
            with torch.no_grad():
                similarities = (vectors @ torch.stack(list(scoped.keys.values())).T).max(-1).values
                eligible = [i for i, r in enumerate(validation) if r["source_id"] not in excluded]
                hard = [validation[i] for i in sorted(eligible, key=lambda i: similarities[i].item(), reverse=True)[:16]]
        stages.append({"stage": "hard_unobserved_after", "probes": probe(scoped, hard, [r["answer"] for r in hard], include_frozen=True)})
        records.append({"episode": episode, "updates": session.updates, "stages": stages})
        if args.sessions_output:
            scoped.save(args.sessions_output / f"episode-{episode}.pt", digest(args.core), digest(args.query))
        print(json.dumps({"episode": episode, "updates": session.updates}), flush=True)
    metrics = {}
    for variant in ("exact", "wrapped"):
        groups = {s: [] for s in ("latest_acquisition", "retained_after_acquisition", "corrected_fact",
                  "retained_after_correction", "unobserved_before", "unobserved_after",
                  "paraphrase_before", "paraphrase_acquired", "paraphrase_corrected", "hard_unobserved_after")}
        for rec in records:
            for stage in rec["stages"]:
                ps = [p for p in stage["probes"] if p["variant"] == variant]
                name = stage["stage"]
                if name == "acquire":
                    groups["latest_acquisition"].append(ps[-1])
                    if stage["fact_index"] == 7: groups["retained_after_acquisition"].extend(ps[:-1])
                elif name == "counterfactual_correction":
                    groups["corrected_fact"].append(ps[0]); groups["retained_after_correction"].extend(ps[1:])
                else: groups[name].extend(ps)
        metrics[variant] = {name: {"examples": len(ps),
            "generation_em": sum(p["generation_correct"] for p in ps) / len(ps),
            "generation_f1": sum(p["generation_f1"] for p in ps) / len(ps),
            "candidate_accuracy": sum(p["candidate_correct"] for p in ps) / len(ps),
            "unscoped_em": sum(p["unscoped_correct"] for p in ps) / len(ps),
            "gate_rate": sum(p["use_adapter"] for p in ps) / len(ps)} for name, ps in groups.items() if ps}
    unchanged = all(torch.equal(initial[name][n], v) for name, model in (("core", core), ("query", query)) for n, v in model.state_dict().items())
    if not unchanged: raise AssertionError("Frozen shared components changed")
    report = {"metrics": metrics, "records": records, "frozen_parameters_unchanged": unchanged,
              "core_sha256": digest(args.core), "query_sha256": digest(args.query),
              "calibration_sha256": digest(args.calibration), "paraphrases_sha256": digest(args.paraphrases),
              "hard_reference_sha256": digest(args.hard_reference) if args.hard_reference else None,
              "validation_sha256": digest(args.data / "validation.jsonl"),
              "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "limitation": "Gate stores bounded question vectors; same global session adapter, no answer retrieval. Diagnostic self-authored rewrites are not a benchmark. Synthetic distractor correction; no source verification or normal commonsense claim."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("calibrate", "evaluate"))
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--paraphrases", type=Path, default=Path("docs/scoped-query-paraphrases.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--sessions-output", type=Path)
    parser.add_argument("--hard-reference", type=Path)
    parser.add_argument("--adapter-seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.episodes < 1 or (args.mode == "evaluate" and args.calibration is None):
        parser.error("Positive episodes and calibration for evaluation required")
    (calibrate if args.mode == "calibrate" else evaluate)(args)


if __name__ == "__main__":
    main()
