"""Question-conditioned LSTM evidence reading with a learned no-span option."""

import argparse
import json
from pathlib import Path
import random
import re

import torch
from torch import nn

from .generate import load_core
from .qa import answer_f1, normalized, read_split
from .semantic_observer import device_for, support_identity, supported
from .train_semantics import digest


def answer_spans(text, answer, encoding, max_span):
    """Align literal character matches to complete BPE tokens; no guessed spans."""
    if not answer.strip():
        return []
    pattern = r"(?<!\w)" + r"\s+".join(re.escape(x) for x in answer.strip().split()) + r"(?!\w)"
    spans = []
    for match in re.finditer(pattern, text, flags=re.IGNORECASE):
        indices = [i for i, (start, end) in enumerate(encoding.offsets)
                   if end > match.start() and start < match.end()]
        if not indices:
            continue
        start, end = indices[0], indices[-1]
        a, b = encoding.offsets[start][0], encoding.offsets[end][1]
        if end - start + 1 <= max_span and normalized(text[a:b]) == normalized(answer):
            spans.append((start + 1, end + 1))
    return sorted(set(spans))


def encode_row(row, tokenizer, max_support, max_question, max_span, support=None):
    text = row["support"] if support is None else support
    encoding = tokenizer.encode(text)
    # Keep original character offsets: decoding and reencoding can change BPE boundaries.
    encoding.truncate(max_support)
    question = tokenizer.encode(row["question"]).ids[:max_question]
    if not question or not encoding.ids:
        raise ValueError("Reader requires nonempty question and evidence")
    return {"id": row["id"], "question": question, "tokens": encoding.ids, "text": text,
            "offsets": encoding.offsets, "answer": row["answer"],
            "spans": answer_spans(text, row["answer"], encoding, max_span)}


def negative_examples(rows, tokenizer, config, seed):
    rng = random.Random(seed)
    result = []
    for row in rows:
        candidates = list(range(len(rows)))
        rng.shuffle(candidates)
        for j in candidates:
            text = rows[j]["support"]
            if support_identity(text) == support_identity(row["support"]):
                continue
            # Exclude obvious accidental answers, but mismatched evidence is not
            # a proof that no implied answer exists in natural language.
            if normalized(row["answer"]) in normalized(text):
                continue
            example = encode_row(row, tokenizer, **config, support=text)
            if example["spans"]:
                continue
            result.append(example)
            break
        else:
            raise ValueError("Could not construct mismatched evidence")
    return result


class SpanReader(nn.Module):
    def __init__(self, embedding, width=96, dropout=0.1):
        super().__init__()
        self.width, self.dropout = width, dropout
        self.embedding = nn.Embedding.from_pretrained(embedding.detach().clone(), freeze=True)
        self.projection = nn.Sequential(nn.RMSNorm(embedding.size(1)), nn.Linear(embedding.size(1), width), nn.GELU())
        self.encoder = nn.LSTM(width, width, bidirectional=True, batch_first=True)
        self.cross_norm = nn.RMSNorm(2 * width)
        self.fusion = nn.Sequential(nn.Linear(8 * width, 2 * width), nn.GELU(), nn.Dropout(dropout))
        self.reasoner = nn.LSTM(2 * width, width, bidirectional=True, batch_first=True)
        self.norm = nn.RMSNorm(2 * width)
        self.boundaries = nn.Linear(2 * width, 2)
        self.no_span = nn.Sequential(nn.Linear(4 * width, 2 * width), nn.GELU(), nn.Linear(2 * width, 2))

    def encode(self, tokens, lengths):
        embedded = self.projection(self.embedding(tokens))
        packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        encoded, _ = self.encoder(packed)
        return nn.utils.rnn.pad_packed_sequence(encoded, batch_first=True, total_length=tokens.size(1))[0]

    def forward(self, questions, question_lengths, evidence, evidence_lengths):
        q = self.encode(questions, question_lengths)
        e = self.encode(evidence, evidence_lengths)
        qmask = torch.arange(q.size(1), device=q.device)[None] < question_lengths[:, None]
        emask = torch.arange(e.size(1), device=e.device)[None] < evidence_lengths[:, None]
        scores = self.cross_norm(e) @ self.cross_norm(q).transpose(1, 2) / (2 * self.width) ** 0.5
        attention = scores.masked_fill(~qmask[:, None], -torch.inf).softmax(-1)
        context = attention @ q
        fused = self.fusion(torch.cat((e, context, e * context, e - context), -1))
        packed = nn.utils.rnn.pack_padded_sequence(fused, evidence_lengths.cpu(), batch_first=True, enforce_sorted=False)
        reasoned, _ = self.reasoner(packed)
        reasoned = nn.utils.rnn.pad_packed_sequence(reasoned, batch_first=True, total_length=e.size(1))[0]
        hidden = self.norm(reasoned + e)
        positions = self.boundaries(hidden).masked_fill(~emask[..., None], -torch.inf)
        pooled_q = (q * qmask[..., None]).sum(1) / question_lengths[:, None]
        pooled_e = (hidden * emask[..., None]).sum(1) / evidence_lengths[:, None]
        null = self.no_span(torch.cat((pooled_q, pooled_e), -1))[:, None]
        logits = torch.cat((null, positions), 1)
        return logits[..., 0], logits[..., 1]


def batch_tensors(examples, device):
    def pad(name):
        return nn.utils.rnn.pad_sequence([torch.tensor(x[name]) for x in examples], batch_first=True).to(device)
    return (pad("question"), torch.tensor([len(x["question"]) for x in examples], device=device),
            pad("tokens"), torch.tensor([len(x["tokens"]) for x in examples], device=device))


def marginal_loss(start, end, examples):
    starts, ends = start.log_softmax(-1), end.log_softmax(-1)
    losses = []
    for i, example in enumerate(examples):
        spans = example["spans"] or [(0, 0)]
        probabilities = torch.stack([starts[i, a] + ends[i, b] for a, b in spans])
        losses.append(-probabilities.logsumexp(0))
    return torch.stack(losses).mean()


def decode_spans(start, end, max_span):
    size = start.size(1)
    indices = torch.arange(size, device=start.device)
    a, b = indices[:, None], indices[None]
    valid = (a > 0) & (b >= a) & (b - a < max_span)
    scores = (start[:, :, None] + end[:, None, :]).masked_fill(~valid[None], -torch.inf)
    flat = scores.flatten(1)
    best, selected = flat.max(-1)
    return selected // size, selected % size, best - start[:, 0] - end[:, 0]


@torch.no_grad()
def predictions(model, examples, device, batch_size, max_span):
    model.eval()
    result = []
    for offset in range(0, len(examples), batch_size):
        batch = examples[offset:offset + batch_size]
        start, end = model(*batch_tensors(batch, device))
        a, b, margins = decode_spans(start, end, max_span)
        for i, example in enumerate(batch):
            left, right = a[i].item() - 1, b[i].item() - 1
            text = example["text"][example["offsets"][left][0]:example["offsets"][right][1]]
            result.append({"id": example["id"], "answer": example["answer"], "span_text": text,
                           "start_token": left, "end_token": right, "margin": float(margins[i]),
                           "extractable": bool(example["spans"])})
    return result


def score_predictions(records, threshold):
    answered = [x for x in records if x["margin"] > threshold]
    exact = sum(normalized(x["span_text"]) == normalized(x["answer"]) for x in answered)
    return {"examples": len(records), "coverage": len(answered) / len(records),
            "exact_match": exact / len(records),
            "f1": sum(answer_f1(x["span_text"], x["answer"]) for x in answered) / len(records),
            "answered_exact_precision": exact / len(answered) if answered else 0.,
            "extractable_fraction": sum(x["extractable"] for x in records) / len(records)}


def calibrate(positive, negative):
    # Select only on development: balance correct supported answers with
    # rejection of mismatched evidence; never count positive abstentions as EM.
    events = {}
    correct = 0
    for x in positive:
        exact = int(normalized(x["span_text"]) == normalized(x["answer"]))
        correct += exact
        event = events.setdefault(x["margin"], [0, 0])
        event[0] += exact
    for x in negative:
        events.setdefault(x["margin"], [0, 0])[1] += 1
    rejection = 0
    best = (correct / len(positive) / 2, -1e6,
            {"positive_em": correct / len(positive), "mismatched_rejection": 0.})
    for threshold, (removed, rejected) in sorted(events.items()):
        correct -= removed
        rejection += rejected
        em, rate = correct / len(positive), rejection / len(negative)
        objective = (em + rate) / 2
        if objective > best[0]:
            best = (objective, threshold, {"positive_em": em, "mismatched_rejection": rate})
    return best


def configuration(args):
    return {name: getattr(args, name) for name in ("max_support", "max_question", "max_span")}


def train(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Reader output must be empty")
    device = device_for(args.device)
    torch.manual_seed(args.seed)
    core = load_core(args.core, device)
    training, development = [supported(read_split(args.data, split)) for split in ("train", "development")]
    if {support_identity(x["support"]) for x in training} & {support_identity(x["support"]) for x in development}:
        raise ValueError("Training/development evidence overlap")
    tokenizer, config = core.text_tokenizer, configuration(args)
    if tokenizer is None:
        raise ValueError("BPE core required")
    model = SpanReader(core.embedding.weight.cpu(), args.width, args.dropout).to(device)
    del core
    positives = [encode_row(row, tokenizer, **config) for row in training]
    negatives = negative_examples(training, tokenizer, config, args.seed + 1)
    dev_positive = [encode_row(row, tokenizer, **config) for row in development]
    dev_negative = negative_examples(development, tokenizer, config, 1729)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    rng = random.Random(args.seed)
    history, best = [], -1.
    hashes = {"core": digest(args.core), "train": digest(args.data / "train.jsonl"),
              "development": digest(args.data / "development.jsonl")}
    args.output.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"train_rows": len(positives), "train_extractable": sum(bool(x["spans"]) for x in positives),
                      "development_rows": len(dev_positive), "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}), flush=True)
    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            p = predictions(model, dev_positive, device, args.batch_size, args.max_span)
            n = predictions(model, dev_negative, device, args.batch_size, args.max_span)
            objective, threshold, metrics = calibrate(p, n)
            record = {"step": step, "objective": objective, "threshold": threshold,
                      **metrics, "forced_positive": score_predictions(p, -1e6)}
            history.append(record)
            print(json.dumps(record), flush=True)
            if objective > best:
                best = objective
                torch.save({"task": "lstm_span_reader", "model": model.state_dict(), "width": args.width,
                            "dropout": args.dropout, "limits": config, "threshold": threshold, "step": step,
                            "tokenizer_json": tokenizer.to_str(), "hashes": hashes,
                            "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}, args.output / "checkpoint.pt")
        if step == args.steps:
            break
        model.train()
        batch = []
        for _ in range(args.batch_size):
            i = rng.randrange(len(positives))
            batch.append(negatives[i] if rng.random() < args.negative_rate else positives[i])
        start, end = model(*batch_tensors(batch, device))
        loss = marginal_loss(start, end, batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
    (args.output / "metrics.json").write_text(json.dumps({"history": history, "hashes": hashes}, indent=2) + "\n")


def load_reader(path, device):
    from tokenizers import Tokenizer

    checkpoint = torch.load(path, weights_only=True, map_location=device)
    if checkpoint.get("task") != "lstm_span_reader":
        raise ValueError("Expected LSTM span reader")
    model = SpanReader(checkpoint["model"]["embedding.weight"], checkpoint["width"], checkpoint["dropout"]).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    return model, Tokenizer.from_str(checkpoint["tokenizer_json"]), checkpoint


class EvidenceReader:
    """Inference accepts only a question and already observed evidence."""
    def __init__(self, checkpoint, device="cpu"):
        self.device = torch.device(device)
        self.model, self.tokenizer, self.checkpoint = load_reader(checkpoint, self.device)

    def read(self, question, observed_text):
        # The empty placeholder answer is unused during prediction. No labels
        # enter the model or the span decoder at inference.
        row = {"id": "runtime", "question": question, "support": observed_text, "answer": ""}
        example = encode_row(row, self.tokenizer, **self.checkpoint["limits"])
        result = predictions(self.model, [example], self.device, 1, self.checkpoint["limits"]["max_span"])[0]
        accepted = result["margin"] > self.checkpoint["threshold"]
        return {"answer": result["span_text"].strip() if accepted else "", "accepted": accepted,
                "margin": result["margin"], "start_token": result["start_token"], "end_token": result["end_token"]}


class ObservedQA:
    """Compose vector observation and evidence reading without answer inputs."""
    def __init__(self, observer, reader):
        if observer.core.text_tokenizer.to_str() != reader.tokenizer.to_str():
            raise ValueError("Observation and reader tokenizers differ")
        if observer.max_support != reader.checkpoint["limits"]["max_support"]:
            raise ValueError("Observation and reader evidence limits differ")
        self.observer, self.reader = observer, reader

    def ingest(self, text):
        self.observer.ingest(text)

    def answer(self, question):
        observed = self.observer.observe(question, budget=1)
        if not observed:
            return {"answer": "", "accepted": False, "source": None}
        index, text, score = observed[0]
        return {**self.reader.read(question, text), "source": index, "retrieval_score": score}


def evaluate(args):
    device = device_for(args.device)
    model, tokenizer, checkpoint = load_reader(args.checkpoint, device)
    for split in ("train", "development"):
        if digest(args.data / f"{split}.jsonl") != checkpoint["hashes"][split]:
            raise ValueError("Reader training data changed")
    rows = supported(read_split(args.data, args.split))
    if args.split == "validation":
        seen = {support_identity(row["support"]) for split in ("train", "development")
                for row in supported(read_split(args.data, split))}
        if seen & {support_identity(row["support"]) for row in rows}:
            raise ValueError("Validation evidence overlaps supervised data")
    config = checkpoint["limits"]
    modes = {"oracle": [encode_row(row, tokenizer, **config) for row in rows],
             "mismatched": negative_examples(rows, tokenizer, config, 1729),
             "question_shuffled": [encode_row({**row, "question": rows[(i + 1) % len(rows)]["question"]}, tokenizer, **config)
                                   for i, row in enumerate(rows)]}
    if args.retrieval_report:
        report = json.loads(args.retrieval_report.read_text())
        if report["split"] != args.split or report["core_sha256"] != checkpoint["hashes"]["core"]:
            raise ValueError("Retrieval split/core differs")
        if report["runtime_text_queries_checked"] != len(rows):
            raise ValueError("Use a retrieval report with every runtime query verified")
        if [x["id"] for x in report["retrieval_records"]] != [x["id"] for x in rows]:
            raise ValueError("Retrieval row IDs differ")
        by_id = {row["id"]: row for row in rows}
        texts = []
        for entry in report["catalog"]:
            text = by_id[entry["row_id"]]["support"]
            if support_identity(text) != entry["source_sha256"]:
                raise ValueError("Retrieval source changed")
            texts.append(text)
        for mode in ("learned", "bm25", "shuffled_question"):
            modes[mode] = [encode_row(row, tokenizer, **config, support=texts[record["selected_sources"][mode]])
                           for row, record in zip(rows, report["retrieval_records"], strict=True)]
    results, records = {}, {}
    for name, examples in modes.items():
        records[name] = predictions(model, examples, device, args.batch_size, config["max_span"])
        results[name] = {"calibrated": score_predictions(records[name], checkpoint["threshold"]),
                         "forced": score_predictions(records[name], -1e6)}
        absent = [row for row in records[name] if not row["extractable"]]
        results[name]["no_literal_span"] = {"examples": len(absent),
                                           "acceptance_rate": sum(row["margin"] > checkpoint["threshold"] for row in absent) / len(absent) if absent else None}
        if name in ("mismatched", "shuffled_question"):
            results[name]["abstention_rate"] = 1 - results[name]["calibrated"]["coverage"]
        print(json.dumps({"mode": name, **results[name]}), flush=True)
    report = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": digest(args.checkpoint),
              "data_sha256": digest(args.data / f"{args.split}.jsonl"), "split": args.split,
              "threshold": checkpoint["threshold"], "step": checkpoint["step"], "measurements": results,
              "records": records, "retrieval_report_sha256": digest(args.retrieval_report) if args.retrieval_report else None,
              "limitation": "Extractive evidence reading, not closed-book commonsense; mismatched sources are not proven logically unanswerable."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


def runtime(args):
    from .semantic_observer import SemanticQuery, TextObservationController

    device = device_for(args.device)
    reader = EvidenceReader(args.checkpoint, device)
    query_checkpoint = torch.load(args.observer, weights_only=True, map_location=device)
    core_hash = digest(args.core)
    if query_checkpoint.get("task") != "semantic_query" or query_checkpoint["core_sha256"] != core_hash or reader.checkpoint["hashes"]["core"] != core_hash:
        raise ValueError("Observer, reader and core provenance differ")
    core = load_core(args.core, device)
    original = {name: value.detach().cpu().clone() for name, value in core.state_dict().items()}
    query = SemanticQuery(query_checkpoint["feature_width"], query_checkpoint["width"]).to(device).eval()
    query.load_state_dict(query_checkpoint["model"])
    limits = reader.checkpoint["limits"]
    observer = TextObservationController(core, query, limits["max_support"], limits["max_question"])
    pipeline = ObservedQA(observer, reader)
    rows = supported(read_split(args.data, "validation"))
    for split in ("train", "development"):
        if digest(args.data / f"{split}.jsonl") != reader.checkpoint["hashes"][split]:
            raise ValueError("Training data changed")
    seen_evidence = {support_identity(row["support"]) for split in ("train", "development")
                     for row in supported(read_split(args.data, split))}
    if seen_evidence & {support_identity(row["support"]) for row in rows}:
        raise ValueError("Runtime validation evidence overlaps supervised data")
    seen, correct_sources = {}, []
    for row in rows:
        source_id = support_identity(row["support"])
        if source_id not in seen:
            seen[source_id] = len(seen)
            pipeline.ingest(row["support"])
        correct_sources.append(seen[source_id])
    records = []
    for i, row in enumerate(rows):
        result = pipeline.answer(row["question"])
        payload = observer.source.payloads[result["source"]]
        spans = encode_row(row, reader.tokenizer, **limits, support=payload)["spans"]
        records.append({"id": row["id"], "answer": row["answer"], "prediction": result["answer"],
                        "accepted": result["accepted"], "margin": result["margin"], "source": result["source"],
                        "correct_source": correct_sources[i], "extractable": bool(spans),
                        "exact": normalized(result["answer"]) == normalized(row["answer"]),
                        "f1": answer_f1(result["answer"], row["answer"])})
        if (i + 1) % 100 == 0:
            print(json.dumps({"runtime_questions": i + 1}), flush=True)
    unchanged = all(torch.equal(value.detach().cpu(), original[name]) for name, value in core.state_dict().items())
    if not unchanged:
        raise AssertionError("Runtime observation changed shared core")
    measurements = {"examples": len(records), "retrieval_top1": sum(x["source"] == x["correct_source"] for x in records) / len(records),
                    "coverage": sum(x["accepted"] for x in records) / len(records),
                    "exact_match": sum(x["exact"] for x in records) / len(records),
                    "f1": sum(x["f1"] for x in records) / len(records)}
    report = {"kind": "live_vector_observation_and_lstm_reading", "measurements": measurements,
              "shared_parameters_unchanged": unchanged, "core_sha256": core_hash,
              "observer_sha256": digest(args.observer), "reader_sha256": digest(args.checkpoint),
              "data_sha256": digest(args.data / "validation.jsonl"), "records": records,
              "limitation": "Candidate evidence is explicitly ingested before questions; extraction is not closed-book commonsense or autonomous observation precision."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(measurements), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--core", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--width", type=int, default=96)
    training.add_argument("--dropout", type=float, default=0.1)
    training.add_argument("--steps", type=int, default=2000)
    training.add_argument("--eval-every", type=int, default=200)
    training.add_argument("--max-support", type=int, default=256)
    training.add_argument("--max-question", type=int, default=96)
    training.add_argument("--max-span", type=int, default=24)
    training.add_argument("--negative-rate", type=float, default=0.25)
    training.add_argument("--lr", type=float, default=0.001)
    training.add_argument("--seed", type=int, default=42)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("checkpoint", type=Path)
    evaluation.add_argument("--split", choices=("development", "validation"), default="validation")
    evaluation.add_argument("--retrieval-report", type=Path)
    evaluation.add_argument("--output", type=Path, required=True)
    live = commands.add_parser("runtime")
    live.add_argument("checkpoint", type=Path)
    live.add_argument("--observer", type=Path, required=True)
    live.add_argument("--core", type=Path, required=True)
    live.add_argument("--output", type=Path, required=True)
    for command in (training, evaluation, live):
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--batch-size", type=int, default=16)
        command.add_argument("--device", default="auto")
    args = parser.parse_args()
    for name in ("width", "steps", "eval_every", "max_support", "max_question", "max_span", "batch_size", "lr"):
        if hasattr(args, name) and getattr(args, name) <= 0:
            parser.error(f"{name} must be positive")
    for name in ("dropout", "negative_rate"):
        if hasattr(args, name) and not 0 <= getattr(args, name) < 1:
            parser.error(f"{name} must be in [0, 1)")
    {"train": train, "evaluate": evaluate, "runtime": runtime}[args.command](args)


if __name__ == "__main__":
    main()
