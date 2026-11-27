"""Natural-question vector retrieval over explicitly observed text evidence."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import re

import torch
from torch import nn

from .generate import load_core
from .qa import answer_f1, generate_answer, normalized, prompt_tokens, read_split
from .train_semantics import digest


def support_identity(text):
    return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()


def supported(rows):
    return [row for row in rows if row["support"].strip()]


@torch.no_grad()
def encode_features(core, sequences, batch_size, device):
    """Pool only real causal hidden states, never padded positions."""
    output = []
    for start in range(0, len(sequences), batch_size):
        batch = sequences[start:start + batch_size]
        lengths = torch.tensor([len(x) for x in batch], device=device)
        if (lengths == 0).any():
            raise ValueError("Empty source/question encoding")
        tokens = nn.utils.rnn.pad_sequence([torch.tensor(x) for x in batch], batch_first=True).to(device)
        hidden, _ = core.hidden_advance(tokens)
        mask = torch.arange(tokens.size(1), device=device)[None] < lengths[:, None]
        mean = (hidden * mask[..., None]).sum(1) / lengths[:, None]
        last = hidden[torch.arange(len(batch), device=device), lengths - 1]
        output.append(torch.cat((mean, last), -1).cpu())
    return torch.cat(output)


class SemanticQuery(nn.Module):
    def __init__(self, feature_width, width=128):
        super().__init__()
        self.feature_width, self.width = feature_width, width
        def tower():
            return nn.Sequential(nn.RMSNorm(feature_width), nn.Linear(feature_width, width),
                                 nn.GELU(), nn.Linear(width, width))
        self.question = tower()
        self.evidence = tower()

    def query(self, features):
        return nn.functional.normalize(self.question(features), dim=-1)

    def key(self, features):
        return nn.functional.normalize(self.evidence(features), dim=-1)


class SemanticTextSource:
    """Only appended evidence is addressable; answers are never stored."""
    def __init__(self, controller):
        self.controller = controller
        self.keys, self.payloads = [], []

    @torch.no_grad()
    def append(self, text, features):
        if not text.strip() or features.ndim != 1:
            raise ValueError("Expected nonempty text and one feature vector")
        self.payloads.append(text)
        self.keys.append(self.controller.key(features).detach())

    @torch.no_grad()
    def observe(self, query, budget=1):
        if budget < 1 or query.ndim != 1:
            raise ValueError("Expected positive budget and one query vector")
        if not self.keys:
            return []
        scores = torch.stack(self.keys) @ query
        return [(index, self.payloads[index], float(scores[index]))
                for index in scores.topk(min(budget, len(self.keys))).indices.tolist()]


class TextObservationController:
    """Live text input generates queries through the frozen LSTM and learned head."""
    def __init__(self, core, controller, max_support=256, max_question=96):
        if core.text_tokenizer is None or min(max_support, max_question) < 1:
            raise ValueError("BPE core and positive text limits required")
        self.core, self.controller = core.eval(), controller.eval()
        self.max_support, self.max_question = max_support, max_question
        self.source = SemanticTextSource(controller)
        self.device = next(core.parameters()).device

    @torch.no_grad()
    def ingest(self, text):
        tokens = self.core.text_tokenizer.encode(text).ids[:self.max_support]
        features = encode_features(self.core, [tokens], 1, self.device)[0].to(self.device)
        self.source.append(self.core.text_tokenizer.decode(tokens), features)

    @torch.no_grad()
    def query(self, question):
        tokens = self.core.text_tokenizer.encode(question).ids[:self.max_question]
        features = encode_features(self.core, [tokens], 1, self.device)[0].to(self.device)
        return self.controller.query(features)

    def observe(self, question, budget=1):
        return self.source.observe(self.query(question), budget)


def device_for(name):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    return torch.device("cuda" if name == "auto" and torch.cuda.is_available()
                        else "cpu" if name == "auto" else name)


def prepare(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Feature output must be empty")
    device = device_for(args.device)
    core = load_core(args.core, device)
    if core.text_tokenizer is None:
        raise ValueError("Expected BPE language core")
    core.requires_grad_(False)
    splits = {split: supported(read_split(args.data, split)) for split in ("train", "development", "validation")}
    identities = {split: {support_identity(row["support"]) for row in rows} for split, rows in splits.items()}
    for a, b in (("train", "development"), ("train", "validation"), ("development", "validation")):
        if identities[a] & identities[b]:
            raise ValueError("Evidence overlaps between splits")
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {"core": str(args.core), "core_sha256": digest(args.core),
                "tokenizer_sha256": hashlib.sha256(core.text_tokenizer.to_str().encode()).hexdigest(),
                "max_support": args.max_support, "max_question": args.max_question,
                "feature_width": 2 * core.embedding.embedding_dim, "splits": {}}
    for split, rows in splits.items():
        questions = [core.text_tokenizer.encode(row["question"]).ids[:args.max_question] for row in rows]
        sources = [core.text_tokenizer.encode(row["support"]).ids[:args.max_support] for row in rows]
        features = {"ids": [row["id"] for row in rows],
                    "source_ids": [support_identity(row["support"]) for row in rows],
                    "question": encode_features(core, questions, args.batch_size, device),
                    "evidence": encode_features(core, sources, args.batch_size, device)}
        path = args.output / f"{split}.pt"
        torch.save(features, path)
        metadata["splits"][split] = {"rows": len(rows), "data_sha256": digest(args.data / f"{split}.jsonl"),
                                     "features_sha256": digest(path)}
        print(json.dumps({"prepared": split, "rows": len(rows)}), flush=True)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def load_features(path, split, device):
    metadata = json.loads((path / "metadata.json").read_text())
    file = path / f"{split}.pt"
    if digest(file) != metadata["splits"][split]["features_sha256"]:
        raise ValueError("Feature cache changed")
    features = torch.load(file, weights_only=True, map_location=device)
    n = metadata["splits"][split]["rows"]
    if len(features["ids"]) != n or len(set(features["ids"])) != n:
        raise ValueError("Invalid cached row IDs")
    for name in ("question", "evidence"):
        if features[name].shape != (n, metadata["feature_width"]) or not features[name].isfinite().all():
            raise ValueError("Invalid feature tensor")
    if len(features["source_ids"]) != n:
        raise ValueError("Invalid cached evidence IDs")
    return features, metadata


def catalog(features):
    unique, mapping, indices = {}, [], []
    for i, source in enumerate(features["source_ids"]):
        if source not in unique:
            unique[source] = len(indices)
            indices.append(i)
        mapping.append(unique[source])
    return indices, torch.tensor(mapping, device=features["question"].device)


def retrieval_metrics(scores, targets):
    ordering = scores.argsort(dim=-1, descending=True)
    ranks = (ordering == targets[:, None]).long().argmax(-1) + 1
    return {"examples": len(targets), "candidates": scores.size(1),
            "top1": float((ranks == 1).float().mean()),
            "top5": float((ranks <= 5).float().mean()), "mrr": float((1 / ranks.float()).mean())}


@torch.no_grad()
def projected_scores(model, features):
    indices, targets = catalog(features)
    return model.query(features["question"]) @ model.key(features["evidence"][indices]).T, targets


def contrastive_loss(model, questions, evidence, source_ids, temperature=0.07):
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    scores = model.query(questions) @ model.key(evidence).T / temperature
    positive = torch.tensor([[a == b for b in source_ids] for a in source_ids], device=scores.device)
    # Multiple questions can share one support; do not train them as negatives.
    loss = lambda x: (x.logsumexp(-1) - x.masked_fill(~positive, -torch.inf).logsumexp(-1)).mean()
    return (loss(scores) + loss(scores.T)) / 2


def train(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Training output must be empty")
    device = device_for(args.device)
    torch.manual_seed(args.seed)
    training, metadata = load_features(args.features, "train", device)
    development, _ = load_features(args.features, "development", device)
    if set(training["source_ids"]) & set(development["source_ids"]):
        raise ValueError("Training/development evidence overlaps")
    model = SemanticQuery(metadata["feature_width"], args.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    rng = random.Random(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    history, best = [], -1.
    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            scores, targets = projected_scores(model, development)
            metrics = retrieval_metrics(scores, targets)
            record = {"step": step, "development": metrics}
            history.append(record)
            print(json.dumps(record), flush=True)
            if metrics["mrr"] > best:
                best = metrics["mrr"]
                torch.save({"task": "semantic_query", "model": model.state_dict(),
                            "feature_width": model.feature_width, "width": model.width,
                            "step": step, "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                            "feature_metadata_sha256": digest(args.features / "metadata.json"),
                            "core_sha256": metadata["core_sha256"]}, args.output / "checkpoint.pt")
        if step == args.steps:
            break
        model.train()
        indices = rng.sample(range(len(training["ids"])), min(args.batch_size, len(training["ids"])))
        loss = contrastive_loss(model, training["question"][indices], training["evidence"][indices],
                                [training["source_ids"][i] for i in indices], args.temperature)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
    (args.output / "metrics.json").write_text(json.dumps({"history": history, "best_development_mrr": best}, indent=2) + "\n")


def bm25(questions, documents):
    tokenize = lambda text: re.findall(r"[a-z0-9]+", text.lower())
    counts = [Counter(tokenize(text)) for text in documents]
    lengths = [sum(x.values()) for x in counts]
    average = sum(lengths) / len(lengths)
    frequencies = Counter(term for doc in counts for term in doc)
    output = torch.zeros(len(questions), len(documents))
    for i, question in enumerate(questions):
        terms = set(tokenize(question))
        for j, doc in enumerate(counts):
            norm = 1.2 * (0.25 + 0.75 * lengths[j] / max(average, 1))
            output[i, j] = sum(math.log(1 + (len(counts) - frequencies[t] + 0.5) / (frequencies[t] + 0.5))
                               * doc[t] * 2.2 / (doc[t] + norm) for t in terms if doc[t])
    return output


def evaluate(args):
    device = device_for(args.device)
    features, metadata = load_features(args.features, args.split, device)
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location=device)
    if checkpoint["task"] != "semantic_query" or digest(args.features / "metadata.json") != checkpoint["feature_metadata_sha256"]:
        raise ValueError("Checkpoint/cache mismatch")
    if digest(args.data / f"{args.split}.jsonl") != metadata["splits"][args.split]["data_sha256"]:
        raise ValueError("QA data differs from feature cache")
    rows = supported(read_split(args.data, args.split))
    if [row["id"] for row in rows] != features["ids"] or [support_identity(row["support"]) for row in rows] != features["source_ids"]:
        raise ValueError("QA rows differ from cache")
    model = SemanticQuery(checkpoint["feature_width"], checkpoint["width"]).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    indices, targets = catalog(features)
    with torch.no_grad():
        learned, _ = projected_scores(model, features)
        frozen = nn.functional.normalize(features["question"], dim=-1) @ nn.functional.normalize(features["evidence"][indices], dim=-1).T
    core = load_core(args.core, device)
    if digest(args.core) != metadata["core_sha256"]:
        raise ValueError("Core differs from feature encoder")
    initial_weights = {name: value.detach().cpu().clone() for name, value in core.state_dict().items()}
    # BM25 sees exactly the same truncated observed text as the vector encoder.
    documents = [core.text_tokenizer.decode(core.text_tokenizer.encode(rows[i]["support"]).ids[:metadata["max_support"]]) for i in indices]
    questions = [core.text_tokenizer.decode(core.text_tokenizer.encode(row["question"]).ids[:metadata["max_question"]]) for row in rows]
    lexical = bm25(questions, documents).to(device)
    shuffled = learned.roll(1, dims=0)
    measurements = {name: retrieval_metrics(score, targets) for name, score in
                    (("learned", learned), ("frozen", frozen), ("bm25", lexical), ("shuffled_question", shuffled))}
    observer = TextObservationController(core, model, metadata["max_support"], metadata["max_question"])
    for i in indices:
        observer.ingest(rows[i]["support"])
    with torch.no_grad():
        runtime_keys = torch.stack(observer.source.keys)
        cached_keys = model.key(features["evidence"][indices])
        key_error = float((runtime_keys - cached_keys).abs().max())
        # CUDA recurrent kernels differ slightly between batch sizes 1 and 16.
        torch.testing.assert_close(runtime_keys, cached_keys, atol=2e-4, rtol=1e-4)
    records, qa_metrics = [], {}
    for index, row in enumerate(rows[:args.qa_examples]):
        selected = observer.observe(row["question"])[0][0]
        if selected != learned[index].argmax().item():
            raise AssertionError("Runtime source disagrees with batch retrieval")
        choices = {"learned": selected, "bm25": lexical[index].argmax().item(),
                   "oracle": targets[index].item(), "shuffled": shuffled[index].argmax().item(), "closed": None}
        for mode, chosen in choices.items():
            prefix = prompt_tokens(row, core.text_tokenizer, chosen is not None, metadata["max_support"],
                                   metadata["max_question"], documents[chosen] if chosen is not None else None)
            prediction, stopped = generate_answer(core, prefix, args.max_answer, device)
            records.append({"id": row["id"], "mode": mode, "selected_source": chosen,
                            "correct_source": targets[index].item(), "answer": row["answer"],
                            "prediction": prediction, "stopped": stopped,
                            "exact": normalized(prediction) == normalized(row["answer"]),
                            "f1": answer_f1(prediction, row["answer"])})
        if (index + 1) % 20 == 0:
            print(json.dumps({"qa_completed": index + 1}), flush=True)
    for mode in ("learned", "bm25", "oracle", "shuffled", "closed"):
        batch = [row for row in records if row["mode"] == mode]
        if batch:
            qa_metrics[mode] = {"examples": len(batch), "exact_match": sum(row["exact"] for row in batch) / len(batch),
                                "f1": sum(row["f1"] for row in batch) / len(batch)}
    predictions = {name: score.argmax(-1).tolist() for name, score in
                   (("learned", learned), ("frozen", frozen), ("bm25", lexical), ("shuffled_question", shuffled))}
    unchanged = all(torch.equal(value.detach().cpu(), initial_weights[name]) for name, value in core.state_dict().items())
    if not unchanged:
        raise AssertionError("Observation changed the shared language core")
    report = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": digest(args.checkpoint),
              "feature_metadata_sha256": digest(args.features / "metadata.json"),
              "core_sha256": digest(args.core), "split": args.split, "retrieval": measurements,
              "qa": qa_metrics, "records": records,
              "catalog": [{"row_id": rows[i]["id"], "source_sha256": features["source_ids"][i]} for i in indices],
              "retrieval_records": [{"id": row["id"], "correct_source": targets[i].item(),
                                     "selected_sources": {name: values[i] for name, values in predictions.items()}}
                                    for i, row in enumerate(rows)],
              "runtime_text_queries_checked": min(args.qa_examples, len(rows)),
              "runtime_source_keys_checked": len(indices), "shared_parameters_unchanged": unchanged,
              "runtime_source_key_max_abs_error": key_error,
              "limitation": "All candidate evidence is explicitly ingested before questions; no learned timing/detail/eviction. No general intelligence claim."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"retrieval": measurements, "qa": qa_metrics}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--data", type=Path, required=True)
    prep.add_argument("--core", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--max-support", type=int, default=256)
    prep.add_argument("--max-question", type=int, default=96)
    prep.add_argument("--batch-size", type=int, default=16)
    training = commands.add_parser("train")
    training.add_argument("--features", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--steps", type=int, default=2000)
    training.add_argument("--batch-size", type=int, default=128)
    training.add_argument("--width", type=int, default=128)
    training.add_argument("--eval-every", type=int, default=100)
    training.add_argument("--lr", type=float, default=0.001)
    training.add_argument("--temperature", type=float, default=0.07)
    training.add_argument("--seed", type=int, default=42)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("checkpoint", type=Path)
    evaluation.add_argument("--features", type=Path, required=True)
    evaluation.add_argument("--data", type=Path, required=True)
    evaluation.add_argument("--core", type=Path, required=True)
    evaluation.add_argument("--split", choices=("development", "validation"), default="validation")
    evaluation.add_argument("--qa-examples", type=int, default=100)
    evaluation.add_argument("--max-answer", type=int, default=24)
    evaluation.add_argument("--output", type=Path, required=True)
    for command in (prep, training, evaluation):
        command.add_argument("--device", default="auto")
    args = parser.parse_args()
    for name in ("max_support", "max_question", "batch_size", "steps", "width", "eval_every", "max_answer", "lr", "temperature"):
        if hasattr(args, name) and getattr(args, name) <= 0:
            parser.error(f"{name} must be positive")
    if hasattr(args, "qa_examples") and args.qa_examples < 0:
        parser.error("qa_examples must be nonnegative")
    {"prepare": prepare, "train": train, "evaluate": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
