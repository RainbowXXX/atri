"""Train recurrent text query/key encoders and verify actual vector observations."""

import argparse
import json
from pathlib import Path
import random

import torch
from torch import nn

from .generate import load_core
from .precision_observer import PrecisionTextSource, load_policy, read_packets
from .qa import answer_f1, normalized, read_split
from .semantic_observer import device_for, retrieval_metrics, supported, support_identity
from .span_reader import load_reader
from .train_semantics import digest


class TokenQuery(nn.Module):
    def __init__(self, embedding, hidden=96, width=128):
        super().__init__()
        self.hidden, self.width = hidden, width
        self.embedding = nn.Embedding.from_pretrained(embedding.detach().clone(), freeze=True)
        self.projection = nn.Sequential(nn.RMSNorm(embedding.size(1)), nn.Linear(embedding.size(1), hidden), nn.GELU())
        self.encoder = nn.LSTM(hidden, hidden, bidirectional=True, batch_first=True)
        self.pool = nn.Linear(2 * hidden, 1)
        def head():
            return nn.Sequential(nn.RMSNorm(3 * hidden), nn.Linear(3 * hidden, width))
        self.question_head, self.evidence_head = head(), head()

    def encode(self, sequences):
        device = self.embedding.weight.device
        if not sequences or any(len(x) == 0 for x in sequences):
            raise ValueError("Nonempty token sequences required")
        lengths = torch.tensor([len(x) for x in sequences], device=device)
        tokens = nn.utils.rnn.pad_sequence([torch.as_tensor(x, dtype=torch.long, device=device) for x in sequences], batch_first=True)
        embedded = self.projection(self.embedding(tokens))
        packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        encoded, _ = self.encoder(packed)
        encoded = nn.utils.rnn.pad_packed_sequence(encoded, batch_first=True, total_length=tokens.size(1))[0]
        mask = torch.arange(tokens.size(1), device=device)[None] < lengths[:, None]
        weights = self.pool(encoded).squeeze(-1).masked_fill(~mask, -torch.inf).softmax(-1)
        summary = (encoded * weights[..., None]).sum(1)
        mean = (embedded * mask[..., None]).sum(1) / lengths[:, None]
        return torch.cat((summary, mean), -1)

    def vectors(self, sequences, question):
        head = self.question_head if question else self.evidence_head
        return nn.functional.normalize(head(self.encode(sequences)), dim=-1)

    def key(self, tokens):
        return self.vectors([tokens], False)[0]

    def query(self, tokens):
        return self.vectors([tokens], True)[0]


def contrastive(model, questions, evidence, identities, temperature):
    if temperature <= 0:
        raise ValueError("Positive temperature required")
    scores = model.vectors(questions, True) @ model.vectors(evidence, False).T / temperature
    positive = torch.tensor([[a == b for b in identities] for a in identities], device=scores.device)
    def loss(values):
        return (values.logsumexp(-1) - values.masked_fill(~positive, -torch.inf).logsumexp(-1)).mean()
    return (loss(scores) + loss(scores.T)) / 2


def encoded_rows(rows, tokenizer, limits):
    return {"questions": [tokenizer.encode(x["question"]).ids[:limits["max_question"]] for x in rows],
            "evidence": [tokenizer.encode(x["support"]).ids[:limits["max_support"]] for x in rows],
            "identities": [support_identity(x["support"]) for x in rows]}


def catalog(data):
    mapping, indices, targets = {}, [], []
    for i, identity in enumerate(data["identities"]):
        if identity not in mapping:
            mapping[identity] = len(indices)
            indices.append(i)
        targets.append(mapping[identity])
    return indices, targets


@torch.no_grad()
def scores_for(model, data, batch_size):
    model.eval()
    indices, targets = catalog(data)
    def vectors(sequences, question):
        return torch.cat([model.vectors(sequences[i:i + batch_size], question)
                          for i in range(0, len(sequences), batch_size)])
    scores = vectors(data["questions"], True) @ vectors([data["evidence"][i] for i in indices], False).T
    return scores, torch.tensor(targets, device=scores.device)


def train(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Training output must be empty")
    device = device_for(args.device)
    torch.manual_seed(args.seed)
    core = load_core(args.core, device)
    if core.text_tokenizer is None:
        raise ValueError("BPE core required")
    tokenizer = core.text_tokenizer
    model = TokenQuery(core.embedding.weight, args.hidden, args.width).to(device)
    del core
    limits = {"max_question": args.max_question, "max_support": args.max_support}
    splits = {split: supported(read_split(args.data, split)) for split in ("train", "development")}
    data = {split: encoded_rows(rows, tokenizer, limits) for split, rows in splits.items()}
    if set(data["train"]["identities"]) & set(data["development"]["identities"]):
        raise ValueError("Training/development evidence overlaps")
    hashes = {"core": digest(args.core), **{split: digest(args.data / f"{split}.jsonl") for split in splits}}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    rng, history, best = random.Random(args.seed), [], -1.
    args.output.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                      "train_rows": len(splits["train"])}), flush=True)
    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            scores, targets = scores_for(model, data["development"], args.batch_size)
            metrics = retrieval_metrics(scores, targets)
            history.append({"step": step, "development": metrics})
            print(json.dumps(history[-1]), flush=True)
            if metrics["mrr"] > best:
                best = metrics["mrr"]
                torch.save({"task": "token_lstm_query", "model": model.state_dict(), "hidden": args.hidden,
                            "width": args.width, "limits": limits, "step": step, "hashes": hashes,
                            "tokenizer_json": tokenizer.to_str(),
                            "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}, args.output / "checkpoint.pt")
        if step == args.steps:
            break
        model.train()
        batch = rng.sample(range(len(splits["train"])), min(args.batch_size, len(splits["train"])))
        training = data["train"]
        loss = contrastive(model, [training["questions"][i] for i in batch], [training["evidence"][i] for i in batch],
                           [training["identities"][i] for i in batch], args.temperature)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
    (args.output / "metrics.json").write_text(json.dumps({"history": history, "hashes": hashes}, indent=2) + "\n")


def load_query(path, device):
    from tokenizers import Tokenizer
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("task") != "token_lstm_query":
        raise ValueError("Expected recurrent token query checkpoint")
    model = TokenQuery(checkpoint["model"]["embedding.weight"], checkpoint["hidden"], checkpoint["width"]).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    model.requires_grad_(False)
    return model, Tokenizer.from_str(checkpoint["tokenizer_json"]), checkpoint


class TokenObservedQA:
    def __init__(self, query, tokenizer, checkpoint, reader, reader_checkpoint, coarse_limit=64):
        if checkpoint["hashes"]["core"] != reader_checkpoint["hashes"]["core"] or tokenizer.to_str() != reader_checkpoint["tokenizer_json"]:
            raise ValueError("Reader/query provenance differs")
        for name in ("max_question", "max_support"):
            if checkpoint["limits"][name] != reader_checkpoint["limits"][name]:
                raise ValueError("Reader/query limits differ")
        self.query, self.tokenizer, self.reader = query.eval(), tokenizer, reader.eval()
        self.limits, self.threshold = reader_checkpoint["limits"], reader_checkpoint["threshold"]
        self.source = PrecisionTextSource(query, tokenizer, coarse_limit, self.limits["max_support"])
        self.device = next(query.parameters()).device

    @torch.no_grad()
    def ingest(self, text):
        tokens = self.tokenizer.encode(text).ids[:self.limits["max_support"]]
        self.source.append(text, torch.tensor(tokens, device=self.device))

    @torch.no_grad()
    def answer(self, question, fine=True):
        tokens = self.tokenizer.encode(question).ids[:self.limits["max_question"]]
        vector = self.query.query(tokens)
        packet = self.source.observe(torch.cat((vector, vector.new_tensor([float(fine)]))))
        if packet is None:
            return {"answer": "", "accepted": False, "source": None, "tokens": 0}
        return read_packets(self.reader, [question], [packet], self.tokenizer, self.limits, self.threshold, self.device, 1)[0]

    @torch.no_grad()
    def adaptive_answer(self, question, policy, checkpoint):
        tokens = self.tokenizer.encode(question).ids[:self.limits["max_question"]]
        vector = self.query.query(tokens)
        packet = self.source.observe(torch.cat((vector, vector.new_zeros(1))))
        if packet is None:
            return {"answer": "", "accepted": False, "source": None, "tokens": 0,
                    "upgrade": False, "reader_evidence_tokens": 0}
        result = read_packets(self.reader, [question], [packet], self.tokenizer, self.limits, self.threshold, self.device, 1)[0]
        score = policy(vector[None], torch.tensor([result["statistics"]], device=self.device)).item()
        upgrade = len(packet.tokens) < packet.full_length and score > checkpoint["threshold"]
        cost = len(packet.tokens)
        if upgrade:
            packet = self.source.observe(torch.cat((vector, vector.new_ones(1))), packet.source)
            result = read_packets(self.reader, [question], [packet], self.tokenizer, self.limits, self.threshold, self.device, 1)[0]
            cost += len(packet.tokens)
        return {**result, "upgrade": upgrade, "precision_score": score, "reader_evidence_tokens": cost}


def prepare_precision(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Precision output must be empty")
    device = device_for(args.device)
    query, tokenizer, checkpoint = load_query(args.checkpoint, device)
    reader, _, reader_checkpoint = load_reader(args.reader, device)
    reader.requires_grad_(False)
    rows_by_split = {split: supported(read_split(args.data, split)) for split in ("train", "development", "validation")}
    identities = {split: {support_identity(x["support"]) for x in rows} for split, rows in rows_by_split.items()}
    for a, b in (("train", "development"), ("train", "validation"), ("development", "validation")):
        if identities[a] & identities[b]:
            raise ValueError("Precision evidence overlaps between splits")
    for split in ("train", "development"):
        if digest(args.data / f"{split}.jsonl") != checkpoint["hashes"][split] or checkpoint["hashes"][split] != reader_checkpoint["hashes"][split]:
            raise ValueError("Query/reader supervision differs")
    metadata = {"core_sha256": checkpoint["hashes"]["core"], "observer_sha256": digest(args.checkpoint),
                "reader_sha256": digest(args.reader), "query_width": query.width,
                "observer_task": "token_lstm_query", "coarse_limit": args.coarse_limit,
                "limits": reader_checkpoint["limits"], "splits": {}}
    args.output.mkdir(parents=True, exist_ok=True)
    for split, rows in rows_by_split.items():
        pipeline = TokenObservedQA(query, tokenizer, checkpoint, reader, reader_checkpoint, args.coarse_limit)
        data = encoded_rows(rows, tokenizer, checkpoint["limits"])
        indices, targets = catalog(data)
        for i in indices:
            pipeline.ingest(rows[i]["support"])
        with torch.no_grad():
            vectors = torch.cat([query.vectors(data["questions"][i:i + args.batch_size], True)
                                 for i in range(0, len(rows), args.batch_size)])
        records, statistics = [], []
        for mode in ("learned", "oracle"):
            coarse, fine = [], []
            for i, vector in enumerate(vectors):
                packet = pipeline.source.observe(torch.cat((vector, vector.new_zeros(1))), targets[i] if mode == "oracle" else None)
                coarse.append(packet)
                fine.append(pipeline.source.observe(torch.cat((vector, vector.new_ones(1))), packet.source))
            questions = [row["question"] for row in rows]
            readings = [read_packets(reader, questions, packets, tokenizer, pipeline.limits, pipeline.threshold, device, args.batch_size)
                        for packets in (coarse, fine)]
            records.extend({"id": row["id"], "mode": mode, "answer": row["answer"], "coarse": readings[0][i], "fine": readings[1][i]}
                           for i, row in enumerate(rows))
            statistics.append(torch.tensor([row["statistics"] for row in readings[0]]))
            print(json.dumps({"prepared": split, "mode": mode, "rows": len(rows)}), flush=True)
        path = args.output / f"{split}.pt"
        torch.save({"query": torch.cat((vectors.cpu(), vectors.cpu())), "statistics": torch.cat(statistics), "records": records}, path)
        metadata["splits"][split] = {"data_sha256": digest(args.data / f"{split}.jsonl"), "cache_sha256": digest(path), "rows": len(rows)}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def evaluate(args):
    device = device_for(args.device)
    model, tokenizer, checkpoint = load_query(args.checkpoint, device)
    for split in ("train", "development"):
        if digest(args.data / f"{split}.jsonl") != checkpoint["hashes"][split]:
            raise ValueError("Supervision files changed")
    rows = supported(read_split(args.data, "validation"))
    data = encoded_rows(rows, tokenizer, checkpoint["limits"])
    for split in ("train", "development"):
        if set(data["identities"]) & {support_identity(x["support"]) for x in supported(read_split(args.data, split))}:
            raise ValueError("Validation evidence overlaps supervision")
    scores, targets = scores_for(model, data, args.batch_size)
    measurements = {"learned": retrieval_metrics(scores, targets),
                    "shuffled_question": retrieval_metrics(scores.roll(1, 0), targets)}
    reader, reader_tokenizer, reader_checkpoint = load_reader(args.reader, device)
    reader.requires_grad_(False)
    pipeline = TokenObservedQA(model, tokenizer, checkpoint, reader, reader_checkpoint)
    policy, policy_checkpoint = None, None
    if args.policy is not None:
        policy, policy_checkpoint = load_policy(args.policy, device)
        policy.requires_grad_(False)
        metadata = policy_checkpoint["metadata"]
        if metadata["observer_sha256"] != digest(args.checkpoint) or metadata["reader_sha256"] != digest(args.reader) or metadata["core_sha256"] != checkpoint["hashes"]["core"]:
            raise ValueError("Precision policy component mismatch")
        if metadata["splits"]["validation"]["data_sha256"] != digest(args.data / "validation.jsonl"):
            raise ValueError("Precision validation differs")
        if metadata["limits"] != reader_checkpoint["limits"] or policy_checkpoint["query_width"] != model.width:
            raise ValueError("Precision query width/reader limits differ")
        pipeline = TokenObservedQA(model, tokenizer, checkpoint, reader, reader_checkpoint, metadata["coarse_limit"])
    modules = (model, reader, policy) if policy is not None else (model, reader)
    before = [{name: x.detach().cpu().clone() for name, x in module.state_dict().items()} for module in modules]
    indices, _ = catalog(data)
    for i in indices:
        pipeline.ingest(rows[i]["support"])
    records, matched = [], True
    for i, row in enumerate(rows):
        fine = pipeline.answer(row["question"], fine=True)
        coarse = pipeline.answer(row["question"], fine=False)
        if fine["source"] != scores[i].argmax().item() or coarse["source"] != fine["source"]:
            matched = False
        record = {"id": row["id"], "target": row["answer"], "target_source": targets[i].item(), "fine": fine, "coarse": coarse}
        if policy is not None:
            record["adaptive"] = pipeline.adaptive_answer(row["question"], policy, policy_checkpoint)
            if record["adaptive"]["source"] != fine["source"]:
                matched = False
        records.append(record)
        if (i + 1) % 100 == 0:
            print(json.dumps({"runtime_questions": i + 1}), flush=True)
    if not matched:
        raise AssertionError("Live source selection differs from batched scoring")
    unchanged = all(torch.equal(x.detach().cpu(), old[name]) for module, old in zip(modules, before, strict=True)
                    for name, x in module.state_dict().items())
    if not unchanged:
        raise AssertionError("Runtime changed model parameters")
    for mode in (("fine", "coarse", "adaptive") if policy is not None else ("fine", "coarse")):
        measurements[mode] = {"exact_match": sum(normalized(row[mode]["answer"]) == normalized(row["target"]) for row in records) / len(rows),
                              "f1": sum(answer_f1(row[mode]["answer"], row["target"]) for row in records) / len(rows),
                              "retrieval_top1": sum(row[mode]["source"] == row["target_source"] for row in records) / len(rows),
                              "evidence_tokens": sum(row[mode]["tokens"] for row in records)}
        if mode == "adaptive":
            measurements[mode]["evidence_tokens"] = sum(row[mode]["reader_evidence_tokens"] for row in records)
            measurements[mode]["upgrade_rate"] = sum(row[mode]["upgrade"] for row in records) / len(rows)
    charged = sum(row[mode]["tokens"] for row in records for mode in ("fine", "coarse"))
    if policy is not None:
        charged += measurements["adaptive"]["evidence_tokens"]
    if charged != sum(x["tokens"] for x in pipeline.source.read_log):
        raise AssertionError("Source read log and delivered tokens differ")
    report = {"measurements": measurements, "records": records, "live_selections_match": matched,
              "parameters_unchanged": unchanged, "checkpoint_sha256": digest(args.checkpoint),
              "reader_sha256": digest(args.reader), "validation_sha256": digest(args.data / "validation.jsonl"),
              "query_hashes": checkpoint["hashes"], "source_read_log": pipeline.source.read_log,
              "limitation": "Evidence-grounded extraction, not closed-book commonsense. Precision is caller-selected; prior learned detail policy requires retraining."}
    if policy is not None:
        report["policy_sha256"] = digest(args.policy)
        report["limitation"] = "Adaptive observations use coarse-only statistics; initial full-history indexing costs excluded. Not closed-book commonsense."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(measurements), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--core", type=Path, required=True)
    training.add_argument("--steps", type=int, default=1000)
    training.add_argument("--eval-every", type=int, default=100)
    training.add_argument("--hidden", type=int, default=96)
    training.add_argument("--width", type=int, default=128)
    training.add_argument("--max-support", type=int, default=256)
    training.add_argument("--max-question", type=int, default=96)
    training.add_argument("--lr", type=float, default=.001)
    training.add_argument("--temperature", type=float, default=.07)
    training.add_argument("--seed", type=int, default=42)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("checkpoint", type=Path)
    evaluation.add_argument("--reader", type=Path, required=True)
    evaluation.add_argument("--policy", type=Path)
    preparation = commands.add_parser("prepare-precision")
    preparation.add_argument("checkpoint", type=Path)
    preparation.add_argument("--reader", type=Path, required=True)
    preparation.add_argument("--coarse-limit", type=int, default=64)
    for command in (training, evaluation, preparation):
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--device", default="auto")
        command.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    for name in ("steps", "eval_every", "hidden", "width", "max_support", "max_question", "lr", "temperature", "batch_size", "coarse_limit"):
        if hasattr(args, name) and getattr(args, name) <= 0:
            parser.error(f"{name} must be positive")
    {"train": train, "evaluate": evaluate, "prepare-precision": prepare_precision}[args.command](args)


if __name__ == "__main__":
    main()
