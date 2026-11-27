"""Learned coarse-to-fine vector observations with measured reader token budgets."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random

import torch
from torch import nn

from .generate import load_core
from .qa import answer_f1, normalized, read_split
from .semantic_observer import (SemanticQuery, catalog, device_for, encode_features,
                                load_features, support_identity, supported)
from .span_reader import batch_tensors, decode_spans, load_reader
from .train_semantics import digest


@dataclass
class TextPacket:
    source: int
    text: str
    tokens: list[int]
    offsets: list[tuple[int, int]]
    full_length: int
    score: float
    fine: bool
    source_id: str | None = None
    version: int = 0
    arrived_at: int = 0
    feedback: tuple = ()
    # Token and character origins in the source; packet offsets remain local.
    # VerifiedFeedback spans, when present, remain absolute source coordinates.
    token_start: int = 0
    char_start: int = 0


class PrecisionTextSource:
    """Raw history is private to the source; packets expose only requested text."""
    def __init__(self, controller, tokenizer, coarse_limit=64, full_limit=256):
        if not 0 < coarse_limit < full_limit:
            raise ValueError("Require 0 < coarse limit < full limit")
        self.controller, self.tokenizer = controller, tokenizer
        self.coarse_limit, self.full_limit = coarse_limit, full_limit
        self.keys, self._texts, self._encodings = [], [], []
        self.read_log = []

    @torch.no_grad()
    def append(self, text, features):
        encoding = self.tokenizer.encode(text)
        encoding.truncate(self.full_limit)
        if not encoding.ids or features.ndim != 1:
            raise ValueError("Nonempty evidence and one feature vector required")
        self.keys.append(self.controller.key(features).detach())
        self._texts.append(text)
        self._encodings.append(encoding)

    @torch.no_grad()
    def observe(self, vector, source=None):
        if vector.ndim != 1 or vector.numel() != self.controller.width + 1 or not vector.isfinite().all():
            raise ValueError("Expected semantic query vector plus one finite precision coordinate")
        if not self.keys:
            return None
        scores = torch.stack(self.keys) @ vector[:-1]
        if source is None:
            source = scores.argmax().item()
        if not 0 <= source < len(self.keys):
            raise ValueError("Unknown source")
        fine = bool(vector[-1] > 0.5)
        limit = self.full_limit if fine else self.coarse_limit
        encoding = self._encodings[source]
        tokens, offsets = encoding.ids[:limit], encoding.offsets[:limit]
        boundary = max(b for _, b in offsets)
        packet = TextPacket(source, self._texts[source][:boundary], tokens, offsets,
                            len(encoding.ids), float(scores[source]), fine)
        self.read_log.append({"source": source, "fine": fine, "tokens": len(tokens)})
        return packet


def example_from_packet(question, packet, tokenizer, question_limit):
    tokens = tokenizer.encode(question).ids[:question_limit]
    if not tokens:
        raise ValueError("Empty question")
    return {"id": "observation", "question": tokens, "tokens": packet.tokens,
            "offsets": packet.offsets, "text": packet.text, "answer": "", "spans": []}


@torch.no_grad()
def read_packets(reader, questions, packets, tokenizer, limits, threshold, device, batch_size):
    results = []
    reader.eval()
    for offset in range(0, len(packets), batch_size):
        batch = packets[offset:offset + batch_size]
        examples = [example_from_packet(question, packet, tokenizer, limits["max_question"])
                    for question, packet in zip(questions[offset:offset + batch_size], batch, strict=True)]
        start, end = reader(*batch_tensors(examples, device))
        a, b, margin = decode_spans(start, end, limits["max_span"])
        for i, (example, packet) in enumerate(zip(examples, batch, strict=True)):
            left, right = a[i].item() - 1, b[i].item() - 1
            text = example["text"][packet.offsets[left][0]:packet.offsets[right][1]].strip()
            accepted = margin[i].item() > threshold
            # Statistics use only observed positions; padding cannot influence
            # entropy when different evidence lengths share a batch.
            p = start[i, :len(packet.tokens) + 1].softmax(-1)
            q = end[i, :len(packet.tokens) + 1].softmax(-1)
            stats = [margin[i].item() / 10, float(p[0]), float(q[0]),
                     float(-(p * p.clamp_min(1e-9).log()).sum()) / 6,
                     float(-(q * q.clamp_min(1e-9).log()).sum()) / 6,
                     left / len(packet.tokens), right / len(packet.tokens),
                     (right - left + 1) / limits["max_span"],
                     len(packet.tokens) / limits["max_support"],
                     packet.full_length / limits["max_support"], packet.score]
            results.append({"answer": text if accepted else "", "accepted": accepted,
                            "margin": margin[i].item(), "statistics": stats,
                            "source": packet.source, "tokens": len(packet.tokens)})
    return results


class DetailPolicy(nn.Module):
    def __init__(self, query_width, width=64):
        super().__init__()
        self.query_width, self.width = query_width, width
        self.query_norm = nn.RMSNorm(query_width)
        self.network = nn.Sequential(nn.Linear(query_width + 11, width), nn.GELU(),
                                     nn.Linear(width, 1), nn.Tanh())

    def forward(self, query, statistics):
        return self.network(torch.cat((self.query_norm(query), statistics), -1)).squeeze(-1)


def utility_metrics(records, actions, cost_weight):
    chosen = [row["fine"] if action else row["coarse"] for row, action in zip(records, actions, strict=True)]
    correct = sum(normalized(pred["answer"]) == normalized(row["answer"]) for row, pred in zip(records, chosen, strict=True))
    tokens = sum(row["coarse"]["tokens"] + (row["fine"]["tokens"] if action else 0)
                 for row, action in zip(records, actions, strict=True))
    full_tokens = sum(row["fine"]["tokens"] for row in records)
    ratio = tokens / full_tokens
    em = correct / len(records)
    return {"examples": len(records), "exact_match": em,
            "f1": sum(answer_f1(pred["answer"], row["answer"]) for row, pred in zip(records, chosen, strict=True)) / len(records),
            "coverage": sum(pred["accepted"] for pred in chosen) / len(records),
            "upgrade_rate": sum(actions) / len(records), "reader_evidence_tokens": tokens,
            "single_full_read_tokens": full_tokens, "token_ratio_to_full": ratio,
            "utility": em - cost_weight * ratio}


def eligible(records):
    return torch.tensor([row["coarse"]["tokens"] < row["fine"]["tokens"] for row in records])


def choose_threshold(scores, records, cost_weight):
    allowed = eligible(records).tolist()
    # Thresholds are fitted only on development; exact scores use strict >.
    events = {}
    correct, tokens = 0, 0
    full_tokens = sum(row["fine"]["tokens"] for row in records)
    for score, row, ok in zip(scores, records, allowed, strict=True):
        coarse_exact = int(normalized(row["coarse"]["answer"]) == normalized(row["answer"]))
        fine_exact = int(normalized(row["fine"]["answer"]) == normalized(row["answer"]))
        correct += fine_exact if ok else coarse_exact
        tokens += row["coarse"]["tokens"] + (row["fine"]["tokens"] if ok else 0)
        if ok:
            event = events.setdefault(score, [0, 0])
            event[0] += coarse_exact - fine_exact
            event[1] -= row["fine"]["tokens"]
    utility = lambda: correct / len(records) - cost_weight * tokens / full_tokens
    initial_threshold = math.nextafter(min(events), -math.inf) if events else 0.
    best = utility(), initial_threshold
    for threshold, (delta, cost) in sorted(events.items()):
        correct += delta
        tokens += cost
        value = utility()
        if value > best[0]:
            best = value, threshold
    actions = [ok and value > best[1] for value, ok in zip(scores, allowed, strict=True)]
    return best[0], best[1], utility_metrics(records, actions, cost_weight)


def select_mode(cache, mode):
    indices = [i for i, row in enumerate(cache["records"])
               if mode == "mixed" or row["mode"] == mode]
    if not indices:
        raise ValueError("No records for selected observation mode")
    return {"query": cache["query"][indices], "statistics": cache["statistics"][indices],
            "records": [cache["records"][i] for i in indices]}


def random_budget_metrics(records, actions, cost_weight):
    """Expected uniform upgrades at the adaptive policy's evidence-token budget."""
    allowed = eligible(records).tolist()
    coarse = utility_metrics(records, [False] * len(records), cost_weight)
    all_upgrades = utility_metrics(records, allowed, cost_weight)
    extra = sum(row["fine"]["tokens"] for row, action in zip(records, actions, strict=True) if action)
    available = all_upgrades["reader_evidence_tokens"] - coarse["reader_evidence_tokens"]
    probability = extra / available if available else 0.
    expected = {key: coarse[key] + probability * (all_upgrades[key] - coarse[key])
                for key in coarse}
    return {**expected, "eligible_upgrade_probability": probability,
            "interpretation": "Analytic expectation, matching adaptive expected token cost; not an executed policy."}


def upgrade_outcomes(records, actions):
    counts = {"repairs": 0, "regressions": 0, "both_correct": 0, "both_wrong": 0}
    for row, action in zip(records, actions, strict=True):
        if not action:
            continue
        coarse = normalized(row["coarse"]["answer"]) == normalized(row["answer"])
        fine = normalized(row["fine"]["answer"]) == normalized(row["answer"])
        key = "both_correct" if coarse and fine else "both_wrong" if not coarse and not fine else "regressions" if coarse else "repairs"
        counts[key] += 1
    return counts


def labeled_utility_bound(records, cost_weight):
    """Offline diagnostic only: actions require the true answer and both reads."""
    full_tokens = sum(row["fine"]["tokens"] for row in records)
    actions = []
    for row, ok in zip(records, eligible(records).tolist(), strict=True):
        gain = int(normalized(row["fine"]["answer"]) == normalized(row["answer"])) - int(normalized(row["coarse"]["answer"]) == normalized(row["answer"]))
        actions.append(ok and gain / len(records) > cost_weight * row["fine"]["tokens"] / full_tokens)
    return {**utility_metrics(records, actions, cost_weight),
            "interpretation": "Label-dependent offline upper bound; unavailable at inference."}


def load_components(core_path, query_path, reader_path, device):
    core = load_core(core_path, device)
    query_checkpoint = torch.load(query_path, weights_only=True, map_location=device)
    reader, tokenizer, reader_checkpoint = load_reader(reader_path, device)
    core_hash = digest(core_path)
    if query_checkpoint.get("task") != "semantic_query" or query_checkpoint["core_sha256"] != core_hash or reader_checkpoint["hashes"]["core"] != core_hash:
        raise ValueError("Component provenance differs")
    if tokenizer.to_str() != core.text_tokenizer.to_str():
        raise ValueError("Component tokenizers differ")
    query = SemanticQuery(query_checkpoint["feature_width"], query_checkpoint["width"]).to(device).eval()
    query.load_state_dict(query_checkpoint["model"])
    for model in (core, query, reader):
        model.requires_grad_(False)
    return core, query, reader, tokenizer, reader_checkpoint


def prepare(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Precision cache output must be empty")
    device = device_for(args.device)
    core, query, reader, tokenizer, reader_checkpoint = load_components(args.core, args.observer, args.reader, device)
    query_checkpoint = torch.load(args.observer, weights_only=True, map_location="cpu")
    if digest(args.features / "metadata.json") != query_checkpoint["feature_metadata_sha256"]:
        raise ValueError("Semantic feature provenance differs from query training")
    limits = reader_checkpoint["limits"]
    metadata = {"core_sha256": digest(args.core), "observer_sha256": digest(args.observer),
                "reader_sha256": digest(args.reader), "query_width": query.width,
                "coarse_limit": args.coarse_limit, "limits": limits, "splits": {}}
    rows_by_split = {split: supported(read_split(args.data, split)) for split in ("train", "development", "validation")}
    identities = {split: {support_identity(row["support"]) for row in rows} for split, rows in rows_by_split.items()}
    for a, b in (("train", "development"), ("train", "validation"), ("development", "validation")):
        if identities[a] & identities[b]:
            raise ValueError("Precision split evidence overlaps")
    args.output.mkdir(parents=True, exist_ok=True)
    for split, rows in rows_by_split.items():
        features, semantic_metadata = load_features(args.features, split, device)
        if semantic_metadata["core_sha256"] != metadata["core_sha256"] or semantic_metadata["max_support"] != limits["max_support"] or semantic_metadata["max_question"] != limits["max_question"]:
            raise ValueError("Semantic features differ from precision limits/core")
        if semantic_metadata["splits"][split]["data_sha256"] != digest(args.data / f"{split}.jsonl") or features["ids"] != [row["id"] for row in rows]:
            raise ValueError("Feature rows differ")
        if split in ("train", "development") and digest(args.data / f"{split}.jsonl") != reader_checkpoint["hashes"][split]:
            raise ValueError("Reader supervision data differs")
        source = PrecisionTextSource(query, tokenizer, args.coarse_limit, limits["max_support"])
        indices, targets = catalog(features)
        for i in indices:
            source.append(rows[i]["support"], features["evidence"][i])
        with torch.no_grad():
            questions = query.query(features["question"])
        records, all_queries, all_statistics = [], [], []
        # Train both correct-source and actual query-selected reading; inference
        # always uses the query selection. Oracle mode is a diagnostic only.
        for mode in ("learned", "oracle"):
            coarse_packets, fine_packets = [], []
            for i, vector in enumerate(questions):
                coarse = source.observe(torch.cat((vector, vector.new_zeros(1))),
                                        targets[i].item() if mode == "oracle" else None)
                fine = source.observe(torch.cat((vector, vector.new_ones(1))), coarse.source)
                coarse_packets.append(coarse)
                fine_packets.append(fine)
            texts = [row["question"] for row in rows]
            coarse_read = read_packets(reader, texts, coarse_packets, tokenizer, limits, reader_checkpoint["threshold"], device, args.batch_size)
            fine_read = read_packets(reader, texts, fine_packets, tokenizer, limits, reader_checkpoint["threshold"], device, args.batch_size)
            for i, row in enumerate(rows):
                records.append({"id": row["id"], "mode": mode, "answer": row["answer"], "coarse": coarse_read[i], "fine": fine_read[i]})
            all_queries.append(questions.cpu())
            all_statistics.append(torch.tensor([x["statistics"] for x in coarse_read]))
            print(json.dumps({"prepared": split, "mode": mode, "rows": len(rows)}), flush=True)
        cache = {"query": torch.cat(all_queries), "statistics": torch.cat(all_statistics), "records": records}
        path = args.output / f"{split}.pt"
        torch.save(cache, path)
        metadata["splits"][split] = {"data_sha256": digest(args.data / f"{split}.jsonl"),
                                     "cache_sha256": digest(path), "rows": len(rows)}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def load_cache(path, split, device):
    metadata = json.loads((path / "metadata.json").read_text())
    file = path / f"{split}.pt"
    if digest(file) != metadata["splits"][split]["cache_sha256"]:
        raise ValueError("Precision cache changed")
    cache = torch.load(file, weights_only=True, map_location=device)
    n = 2 * metadata["splits"][split]["rows"]
    if cache["query"].shape != (n, metadata["query_width"]) or cache["statistics"].shape != (n, 11) or len(cache["records"]) != n:
        raise ValueError("Invalid precision cache")
    if not cache["query"].isfinite().all() or not cache["statistics"].isfinite().all():
        raise ValueError("Nonfinite precision features")
    identities = [(row["id"], row["mode"]) for row in cache["records"]]
    if len(set(identities)) != n:
        raise ValueError("Duplicate precision rows")
    learned = {row["id"] for row in cache["records"] if row["mode"] == "learned"}
    oracle = {row["id"] for row in cache["records"] if row["mode"] == "oracle"}
    if learned != oracle or len(learned) != n // 2:
        raise ValueError("Precision modes/identities differ")
    return cache, metadata


def train(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Precision training output must be empty")
    device = device_for(args.device)
    torch.manual_seed(args.seed)
    training, metadata = load_cache(args.cache, "train", device)
    development, _ = load_cache(args.cache, "development", device)
    development = select_mode(development, args.selection_mode)
    targets = torch.tensor([int(normalized(x["fine"]["answer"]) == normalized(x["answer"]))
                            - int(normalized(x["coarse"]["answer"]) == normalized(x["answer"]))
                            for x in training["records"]], device=device, dtype=torch.float)
    model = DetailPolicy(metadata["query_width"], args.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    rng = random.Random(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    best, history = -float("inf"), []
    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                scores = model(development["query"], development["statistics"]).cpu().tolist()
            utility, threshold, metrics = choose_threshold(scores, development["records"], args.cost_weight)
            history.append({"step": step, "threshold": threshold, **metrics})
            print(json.dumps(history[-1]), flush=True)
            if utility > best:
                best = utility
                torch.save({"task": "observation_precision", "model": model.state_dict(), "width": args.width,
                            "query_width": metadata["query_width"], "metadata": metadata,
                            "cache_metadata_sha256": digest(args.cache / "metadata.json"),
                            "threshold": threshold, "cost_weight": args.cost_weight, "step": step,
                            "selection_mode": args.selection_mode,
                            "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}, args.output / "checkpoint.pt")
        if step == args.steps:
            break
        model.train()
        indices = rng.sample(range(len(targets)), min(args.batch_size, len(targets)))
        estimates = model(training["query"][indices], training["statistics"][indices])
        loss = nn.functional.mse_loss(estimates, targets[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
    (args.output / "metrics.json").write_text(json.dumps({"history": history}, indent=2) + "\n")


def load_policy(path, device):
    checkpoint = torch.load(path, weights_only=True, map_location=device)
    if checkpoint.get("task") != "observation_precision":
        raise ValueError("Expected precision checkpoint")
    model = DetailPolicy(checkpoint["query_width"], checkpoint["width"]).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint


def evaluate(args):
    device = device_for(args.device)
    model, checkpoint = load_policy(args.checkpoint, device)
    cache, _ = load_cache(args.cache, "validation", device)
    if digest(args.cache / "metadata.json") != checkpoint["cache_metadata_sha256"]:
        raise ValueError("Precision checkpoint/cache mismatch")
    with torch.no_grad():
        scores = model(cache["query"], cache["statistics"]).cpu().tolist()
    development, _ = load_cache(args.cache, "development", device)
    selection_mode = checkpoint.get("selection_mode", "mixed")
    development = select_mode(development, selection_mode)
    # A low coarse-reader confidence is a simple alternative to learned detail.
    heuristic_scores = [-row["coarse"]["margin"] for row in development["records"]]
    _, heuristic_threshold, _ = choose_threshold(heuristic_scores, development["records"], checkpoint["cost_weight"])
    report, decisions = {}, []
    for mode in ("learned", "oracle"):
        indices = [i for i, row in enumerate(cache["records"]) if row["mode"] == mode]
        records = [cache["records"][i] for i in indices]
        actions = [score > checkpoint["threshold"] and bool(ok) for score, ok in
                   zip([scores[i] for i in indices], eligible(records), strict=True)]
        metrics = utility_metrics(records, actions, checkpoint["cost_weight"])
        coarse = utility_metrics(records, [False] * len(records), checkpoint["cost_weight"])
        # Always-fine has no initial coarse pass, unlike coarse-then-fine.
        fine = utility_metrics(records, [True] * len(records), checkpoint["cost_weight"])
        fine["reader_evidence_tokens"] = fine["single_full_read_tokens"]
        fine["token_ratio_to_full"] = 1.
        fine["utility"] = fine["exact_match"] - checkpoint["cost_weight"]
        fine["upgrade_rate"] = 0.
        heuristic = [ok and -row["coarse"]["margin"] > heuristic_threshold
                     for row, ok in zip(records, eligible(records).tolist(), strict=True)]
        report[mode] = {"adaptive": metrics, "coarse": coarse, "single_fine": fine,
                        "confidence_heuristic": utility_metrics(records, heuristic, checkpoint["cost_weight"]),
                        "random_same_expected_budget": random_budget_metrics(records, actions, checkpoint["cost_weight"]),
                        "adaptive_upgrade_outcomes": upgrade_outcomes(records, actions),
                        "eligible_upgrade_outcomes": upgrade_outcomes(records, eligible(records).tolist()),
                        "labeled_utility_bound": labeled_utility_bound(records, checkpoint["cost_weight"])}
        decisions.extend({"id": row["id"], "mode": mode, "upgrade": action, "score": scores[index]}
                         for row, action, index in zip(records, actions, indices, strict=True))
    output = {"checkpoint_sha256": digest(args.checkpoint), "cache_metadata_sha256": checkpoint["cache_metadata_sha256"],
              "confidence_heuristic_threshold_development": heuristic_threshold,
              "selection_mode": selection_mode,
              "measurements": report, "decisions": decisions,
              "limitation": "Cached counterfactual evaluation; source indexing/query costs excluded. Requires live verification."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


class AdaptiveObservedQA:
    def __init__(self, core, query, reader, tokenizer, reader_checkpoint, policy, policy_checkpoint):
        self.core, self.query, self.reader = core, query, reader
        self.tokenizer, self.reader_checkpoint = tokenizer, reader_checkpoint
        self.policy, self.policy_checkpoint = policy, policy_checkpoint
        self.device = next(core.parameters()).device
        self.limits = reader_checkpoint["limits"]
        self.source = PrecisionTextSource(query, tokenizer, policy_checkpoint["metadata"]["coarse_limit"], self.limits["max_support"])

    def ingest(self, text):
        tokens = self.tokenizer.encode(text).ids[:self.limits["max_support"]]
        features = encode_features(self.core, [tokens], 1, self.device)[0].to(self.device)
        self.source.append(text, features)

    @torch.no_grad()
    def answer(self, question):
        tokens = self.tokenizer.encode(question).ids[:self.limits["max_question"]]
        features = encode_features(self.core, [tokens], 1, self.device).to(self.device)
        query = self.query.query(features)[0]
        packet = self.source.observe(torch.cat((query, query.new_zeros(1))))
        if packet is None:
            return {"answer": "", "accepted": False, "source": None, "upgrade": False, "reader_evidence_tokens": 0}
        result = read_packets(self.reader, [question], [packet], self.tokenizer, self.limits,
                              self.reader_checkpoint["threshold"], self.device, 1)[0]
        statistics = torch.tensor([result["statistics"]], device=self.device)
        score = self.policy(query[None], statistics).item()
        upgrade = len(packet.tokens) < packet.full_length and score > self.policy_checkpoint["threshold"]
        cost = len(packet.tokens)
        if upgrade:
            fine = self.source.observe(torch.cat((query, query.new_ones(1))), packet.source)
            result = read_packets(self.reader, [question], [fine], self.tokenizer, self.limits,
                                  self.reader_checkpoint["threshold"], self.device, 1)[0]
            cost += len(fine.tokens)
        return {**result, "upgrade": upgrade, "precision_score": score, "reader_evidence_tokens": cost}


def runtime(args):
    device = device_for(args.device)
    policy, checkpoint = load_policy(args.checkpoint, device)
    metadata = checkpoint["metadata"]
    for name in ("core", "observer", "reader"):
        if digest(getattr(args, name)) != metadata[name + "_sha256"]:
            raise ValueError("Runtime component differs from policy training")
    core, query, reader, tokenizer, reader_checkpoint = load_components(args.core, args.observer, args.reader, device)
    pipeline = AdaptiveObservedQA(core, query, reader, tokenizer, reader_checkpoint, policy, checkpoint)
    originals = [{name: x.detach().cpu().clone() for name, x in module.state_dict().items()} for module in (core, query, reader)]
    rows = supported(read_split(args.data, "validation"))
    if digest(args.data / "validation.jsonl") != metadata["splits"]["validation"]["data_sha256"]:
        raise ValueError("Runtime validation differs")
    seen, correct = {}, []
    for row in rows:
        identity = support_identity(row["support"])
        if identity not in seen:
            seen[identity] = len(seen)
            pipeline.ingest(row["support"])
        correct.append(seen[identity])
    records = []
    full_tokens = sum(len(encoding.ids) for encoding in pipeline.source._encodings)
    # Compute comparison cost for each question, not each unique source.
    baseline_cost = 0
    for i, row in enumerate(rows):
        result = pipeline.answer(row["question"])
        baseline_cost += len(pipeline.source._encodings[result["source"]].ids)
        records.append({"id": row["id"], "target": row["answer"], "correct_source": correct[i], **result})
        if (i + 1) % 100 == 0:
            print(json.dumps({"runtime_questions": i + 1}), flush=True)
    unchanged = all(torch.equal(x.detach().cpu(), before[name]) for module, before in zip((core, query, reader), originals, strict=True)
                    for name, x in module.state_dict().items())
    if not unchanged:
        raise AssertionError("Adaptive observation changed shared models")
    measured_tokens = sum(row["reader_evidence_tokens"] for row in records)
    logged_tokens = sum(row["tokens"] for row in pipeline.source.read_log)
    if logged_tokens != measured_tokens:
        raise AssertionError("Actual source reads disagree with charged cost")
    metrics = {"examples": len(records), "exact_match": sum(normalized(row["answer"]) == normalized(row["target"]) for row in records) / len(records),
               "f1": sum(answer_f1(row["answer"], row["target"]) for row in records) / len(records),
               "upgrade_rate": sum(row["upgrade"] for row in records) / len(records),
               "retrieval_top1": sum(row["source"] == row["correct_source"] for row in records) / len(records),
               "reader_evidence_tokens": measured_tokens, "single_full_read_tokens": baseline_cost,
               "token_ratio_to_full": measured_tokens / baseline_cost,
               "initial_index_evidence_tokens": full_tokens}
    output = {"checkpoint_sha256": digest(args.checkpoint), "measurements": metrics,
              "shared_parameters_unchanged": unchanged, "source_read_log": pipeline.source.read_log,
              "records": records, "metadata": metadata,
              "limitation": "Reader evidence tokens are measured; not FLOPs, latency, or total IO savings. Initial full-history indexing is unchanged."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--features", type=Path, required=True)
    prep.add_argument("--coarse-limit", type=int, default=64)
    training = commands.add_parser("train")
    training.add_argument("--cache", type=Path, required=True)
    training.add_argument("--steps", type=int, default=1000)
    training.add_argument("--eval-every", type=int, default=100)
    training.add_argument("--width", type=int, default=64)
    training.add_argument("--lr", type=float, default=0.001)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--cost-weight", type=float, default=0.1)
    training.add_argument("--selection-mode", choices=("learned", "mixed"), default="learned",
                          help="Development distribution used for threshold/checkpoint selection")
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("checkpoint", type=Path)
    evaluation.add_argument("--cache", type=Path, required=True)
    live = commands.add_parser("runtime")
    live.add_argument("checkpoint", type=Path)
    for command in (prep, live):
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--core", type=Path, required=True)
        command.add_argument("--observer", type=Path, required=True)
        command.add_argument("--reader", type=Path, required=True)
    for command in (prep, training, evaluation, live):
        command.add_argument("--device", default="auto")
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--batch-size", type=int, default=64 if command is training else 16)
    args = parser.parse_args()
    for name in ("coarse_limit", "steps", "eval_every", "width", "lr", "batch_size"):
        if hasattr(args, name) and getattr(args, name) <= 0:
            parser.error(f"{name} must be positive")
    if hasattr(args, "cost_weight") and args.cost_weight < 0:
        parser.error("cost_weight must be nonnegative")
    {"prepare": prepare, "train": train, "evaluate": evaluate, "runtime": runtime}[args.command](args)


if __name__ == "__main__":
    main()
