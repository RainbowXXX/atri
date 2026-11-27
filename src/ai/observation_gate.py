"""Learn first-observation timing from question vectors, before source reads."""

import argparse
import json
import math
from pathlib import Path
import random

import torch
from torch import nn

from .generate import load_core
from .qa import generate_answer, normalized, prompt_tokens, read_split
from .semantic_observer import supported
from .span_reader import load_reader
from .token_observer import TokenObservedQA, load_query
from .train_semantics import digest


class ObservationGate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.network = nn.Sequential(nn.RMSNorm(width), nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, query):
        return self.network(query).squeeze(-1)


def metrics(records, actions, cost):
    correct = tokens = 0
    for row, action in zip(records, actions, strict=True):
        answer = row["observed"]["answer"] if action else row["closed"]
        correct += normalized(answer) == normalized(row["answer"])
        tokens += row["observed"]["tokens"] if action else 0
    n = len(records)
    return {"examples": n, "exact_match": correct / n, "source_reads": sum(actions),
            "evidence_tokens": tokens, "utility": correct / n - cost * tokens / (256 * n)}


def threshold(scores, records, cost):
    # Development only. Strict > moves tied scores as one event.
    candidates = [math.nextafter(min(scores), -math.inf)] + sorted(set(scores))
    best = max(((metrics(records, [s > t for s in scores], cost)["utility"], t)
                for t in candidates), key=lambda item: (item[0], item[1]))
    return best[1], best[0]


def load_cache(directory, split):
    meta = json.loads((directory / "metadata.json").read_text())
    path = directory / f"{split}.pt"
    if digest(path) != meta["splits"][split]["sha256"]:
        raise ValueError("Gate cache changed")
    return torch.load(path, weights_only=True), meta


def prepare(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Gate cache output must be empty")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    core = load_core(args.core, device)
    source_meta = json.loads((args.precision_cache / "metadata.json").read_text())
    if digest(args.core) != source_meta["core_sha256"]:
        raise ValueError("Core/cache mismatch")
    args.output.mkdir(parents=True, exist_ok=True)
    meta = {"source_metadata": source_meta, "source_metadata_sha256": digest(args.precision_cache / "metadata.json"),
            "core": str(args.core), "core_sha256": digest(args.core), "data": str(args.data),
            "query_width": source_meta["query_width"], "max_answer": 32, "splits": {}}
    for split in ("train", "development", "validation"):
        path = args.precision_cache / f"{split}.pt"
        if digest(path) != source_meta["splits"][split]["cache_sha256"] or digest(args.data / f"{split}.jsonl") != source_meta["splits"][split]["data_sha256"]:
            raise ValueError("Precision/data cache changed")
        cache = torch.load(path, weights_only=True)
        rows = {row["id"]: row for row in supported(read_split(args.data, split))}
        indices = [i for i, row in enumerate(cache["records"]) if row["mode"] == "learned"]
        random.Random(42).shuffle(indices)
        indices = indices[:args.train_examples] if split == "train" else indices
        records = []
        for count, i in enumerate(indices):
            record = cache["records"][i]
            row = rows[record["id"]]
            if row["answer"] != record["answer"]:
                raise ValueError("Cached answer identity differs")
            predicted, _ = generate_answer(core, prompt_tokens(row, core.text_tokenizer, False), 32, device)
            records.append({"id": row["id"], "question": row["question"], "answer": row["answer"],
                            "closed": predicted, "observed": record["fine"]})
            if (count + 1) % 500 == 0:
                print(json.dumps({"split": split, "closed_generated": count + 1}), flush=True)
        out = args.output / f"{split}.pt"
        torch.save({"query": cache["query"][indices], "records": records}, out)
        meta["splits"][split] = {"sha256": digest(out), "records": len(records)}
    (args.output / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


def train(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Gate model output must be empty")
    training, meta = load_cache(args.cache, "train")
    development, _ = load_cache(args.cache, "development")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    model = ObservationGate(meta["query_width"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    records = training["records"]
    targets = torch.tensor([int(normalized(r["observed"]["answer"]) == normalized(r["answer"]))
                            - int(normalized(r["closed"]) == normalized(r["answer"]))
                            - args.cost * r["observed"]["tokens"] / 256 for r in records])
    best, history = -math.inf, []
    args.output.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.steps + 1):
        model.train()
        indices = torch.randint(len(records), (64,))
        loss = nn.functional.mse_loss(model(training["query"][indices]), targets[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step % 100 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                scores = model(development["query"]).tolist()
            selected, utility = threshold(scores, development["records"], args.cost)
            history.append({"step": step, "loss": loss.item(), "development_utility": utility})
            if utility > best:
                best = utility
                torch.save({"task": "first_observation_gate", "model": model.state_dict(), "metadata": meta,
                            "cache_metadata_sha256": digest(args.cache / "metadata.json"), "cost": args.cost,
                            "seed": args.seed, "step": step, "threshold": selected}, args.output / "checkpoint.pt")
    (args.output / "metrics.json").write_text(json.dumps({"history": history, "selected_development_utility": best}, indent=2) + "\n")


class GatedQA:
    """No source content or reader statistics are available to the gate."""
    def __init__(self, core, pipeline, gate, threshold_value):
        self.core, self.pipeline, self.gate, self.threshold = core, pipeline, gate, threshold_value

    @torch.no_grad()
    def answer(self, question):
        tokens = self.pipeline.tokenizer.encode(question).ids[:self.pipeline.limits["max_question"]]
        vector = self.pipeline.query.query(tokens)
        score = self.gate(vector[None]).item()
        if score > self.threshold:
            return {**self.pipeline.answer(question, fine=True), "observe": True, "gate_score": score}
        prefix = prompt_tokens({"question": question, "support": ""}, self.core.text_tokenizer, False)
        answer, _ = generate_answer(self.core, prefix, 32, vector.device)
        return {"answer": answer, "tokens": 0, "source": None, "observe": False, "gate_score": score}


def evaluate(args):
    cache, meta = load_cache(args.cache, "validation")
    saved = torch.load(args.checkpoint, weights_only=True)
    if saved["cache_metadata_sha256"] != digest(args.cache / "metadata.json") or saved["metadata"] != meta:
        raise ValueError("Gate cache provenance mismatch")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    for name, expected in ((args.core, meta["core_sha256"]), (args.query, meta["source_metadata"]["observer_sha256"]),
                           (args.reader, meta["source_metadata"]["reader_sha256"])):
        if digest(name) != expected:
            raise ValueError("Runtime component differs")
    if digest(args.data / "validation.jsonl") != meta["source_metadata"]["splits"]["validation"]["data_sha256"]:
        raise ValueError("Runtime validation differs")
    query, tokenizer, qc = load_query(args.query, device)
    reader, _, rc = load_reader(args.reader, device)
    core = load_core(args.core, device)
    gate = ObservationGate(meta["query_width"]).to(device).eval()
    gate.load_state_dict(saved["model"])
    pipeline = TokenObservedQA(query, tokenizer, qc, reader, rc)
    seen = set()
    for row in supported(read_split(args.data, "validation")):
        if row["support"] not in seen:
            seen.add(row["support"])
            pipeline.ingest(row["support"])
    system = GatedQA(core, pipeline, gate, saved["threshold"])
    modules = (core, query, reader, gate)
    before = [{k: v.cpu().clone() for k, v in m.state_dict().items()} for m in modules]
    records = cache["records"]
    with torch.no_grad():
        scores = gate(cache["query"].to(device)).tolist()
    actions = [s > saved["threshold"] for s in scores]
    live = []
    max_score_difference = 0.
    for i, row in enumerate(records):
        reads = len(pipeline.source.read_log)
        result = system.answer(row["question"])
        expected = row["observed"]["answer"] if actions[i] else row["closed"]
        score_difference = abs(result["gate_score"] - scores[i])
        max_score_difference = max(max_score_difference, score_difference)
        # Packed LSTM batch and single-question CUDA kernels round differently.
        # Actions and answers must still match exactly; tolerance is only numeric.
        if result["observe"] != actions[i] or result["answer"] != expected or score_difference > 1e-4:
            raise AssertionError(f"Live gate/cache result differs: id={row['id']}, action={result['observe']}/{actions[i]}, answer={result['answer']!r}/{expected!r}, score={result['gate_score']}/{scores[i]}")
        if len(pipeline.source.read_log) - reads != int(actions[i]):
            raise AssertionError("Skipped question read the source")
        live.append({"id": row["id"], **result})
    if any(not torch.equal(v.cpu(), old[k]) for m, old in zip(modules, before, strict=True) for k, v in m.state_dict().items()):
        raise AssertionError("Evaluation mutated model weights")
    learned = metrics(records, actions, saved["cost"])
    if learned["evidence_tokens"] != sum(r["tokens"] for r in pipeline.source.read_log):
        raise AssertionError("Read accounting differs")
    never, always = metrics(records, [False] * len(records), saved["cost"]), metrics(records, [True] * len(records), saved["cost"])
    probability = learned["evidence_tokens"] / always["evidence_tokens"]
    random_match = {k: never[k] + probability * (always[k] - never[k]) for k in ("exact_match", "evidence_tokens", "utility")}
    report = {"learned": learned, "never": never, "always": always, "random_expected_matching_tokens": random_match,
              "checkpoint_sha256": digest(args.checkpoint), "seed": saved["seed"], "selected_step": saved["step"],
              "threshold": saved["threshold"], "cost": saved["cost"], "records": live, "source_read_log": pipeline.source.read_log,
              "parameters_unchanged": True, "live_matches_cache": True, "max_score_difference": max_score_difference,
              "limitation": "Question-only first-read gate, fixed full precision; synthetic counterfactual training labels from known QA answers; indexing/query/generation compute excluded; random baseline is expectation; not commonsense or online-learning success"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("records", "source_read_log")}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--precision-cache", type=Path, default=Path("data/sciq-token-precision"))
    prep.add_argument("--train-examples", type=int, default=2048)
    prep.add_argument("--output", type=Path, required=True)
    prep.set_defaults(func=prepare)
    training = sub.add_parser("train")
    training.add_argument("--steps", type=int, default=1000)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--cost", type=float, default=0.1)
    training.add_argument("--output", type=Path, required=True)
    training.set_defaults(func=train)
    ev = sub.add_parser("evaluate")
    ev.add_argument("checkpoint", type=Path)
    ev.add_argument("--query", type=Path, default=Path("runs/token-query-seed42/checkpoint.pt"))
    ev.add_argument("--reader", type=Path, default=Path("runs/span-edu-pilot/checkpoint.pt"))
    ev.add_argument("--output", type=Path, required=True)
    ev.set_defaults(func=evaluate)
    for command in (prep, ev):
        command.add_argument("--core", type=Path, default=Path("runs/edu-qa/checkpoint.pt"))
        command.add_argument("--data", type=Path, default=Path("data/sciq"))
    for command in (training, ev):
        command.add_argument("--cache", type=Path, default=Path("data/first-observation"))
    args = parser.parse_args()
    if not math.isfinite(getattr(args, "cost", 0)) or getattr(args, "cost", 0) < 0 or min(getattr(args, "steps", 1), getattr(args, "train_examples", 1)) < 1:
        parser.error("Invalid limits/cost")
    args.func(args)


if __name__ == "__main__":
    main()
