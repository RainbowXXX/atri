"""Official-train continuation supervision with FineWeb language replay."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from torch import nn

from .benchmark_commonsense import REVISION, clean
from .fineweb import WindowSampler, load_corpus, save_checkpoint, validate_tokenizer
from .generate import load_core
from .observer_language import ObserverLanguageModel


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path, max_bytes=64_000_000):
    if path.stat().st_size > max_bytes:
        raise ValueError("Supervision file exceeds bounded memory limit")
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    for row in rows:
        if not row["ctx"] or len(row["endings"]) < 2 or not all(row["endings"]):
            raise ValueError("Invalid continuation record")
        if row["label"] not in range(len(row["endings"])):
            raise ValueError("Invalid continuation label")
    if not rows:
        raise ValueError("Empty continuation file")
    return rows


def prepare(args):
    import pyarrow.parquet as pq

    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Supervision output must be empty")
    for path in (args.train_parquet, args.validation_parquet):
        if path.stat().st_size > 64_000_000:
            raise ValueError("Parquet exceeds bounded memory limit")
    # Exclusion needs identities only. Official validation labels are not read.
    validation = pq.read_table(args.validation_parquet, columns=["ind", "ctx", "source_id"]).to_pylist()
    valid_ids = {row["ind"] for row in validation}
    valid_contexts = {clean(row["ctx"]) for row in validation}
    valid_sources = {row["source_id"] for row in validation}
    training, development, seen = [], [], set()
    removed = 0
    columns = ["ind", "ctx", "endings", "label", "source_id", "split"]
    for batch in pq.ParquetFile(args.train_parquet).iter_batches(batch_size=128, columns=columns, use_threads=False):
        for row in batch.to_pylist():
            if row["split"] != "train":
                raise ValueError("Supervision requires the official train split")
            record = {"ind": row["ind"], "ctx": clean(row["ctx"]),
                      "endings": [clean(text) for text in row["endings"]],
                      "label": int(row["label"]), "source_id": row["source_id"]}
            identity = json.dumps([record["ctx"], record["endings"]], ensure_ascii=False)
            if (record["ind"] in valid_ids or record["ctx"] in valid_contexts
                    or record["source_id"] in valid_sources or identity in seen):
                removed += 1
                continue
            seen.add(identity)
            if not record["source_id"]:
                raise ValueError("Missing source identity")
            group = int(hashlib.sha256(record["source_id"].encode()).hexdigest()[:8], 16) % 10
            (development if group == 0 else training).append(record)
    rng = random.Random(args.seed)
    rng.shuffle(training)
    rng.shuffle(development)
    if len(training) < args.examples or len(development) < args.dev_examples:
        raise ValueError("Not enough disjoint official-train examples")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows, count in (("train", training, args.examples), ("development", development, args.dev_examples)):
        with (args.output / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows[:count]:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    metadata = {"dataset": "Rowan/hellaswag", "revision": REVISION, "supervision_split": "train",
                "train_examples": args.examples, "development_examples": args.dev_examples,
                "seed": args.seed, "excluded_duplicates_or_validation_overlap": removed,
                "validation_rows_guarded": len(validation),
                "group_split": "sha256(source_id) mod 10 == 0 -> development",
                "validation_labels_read": False,
                "source_sha256": {"train_parquet": digest(args.train_parquet),
                                  "validation_parquet": digest(args.validation_parquet)},
                "sha256": {name: digest(args.output / name) for name in ("train.jsonl", "development.jsonl")}}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)


def encode_rows(rows, tokenizer=None, max_context=160, max_ending=128):
    encode = (lambda text: tokenizer.encode(text).ids) if tokenizer else (lambda text: list(text.encode()))
    encoded = []
    truncated_contexts = truncated_endings = 0
    for row in rows:
        prefix = encode(row["ctx"])
        truncated_contexts += len(prefix) > max_context
        prefix = prefix[-max_context:]
        endings = []
        for text in row["endings"]:
            suffix = encode(" " + text)
            truncated_endings += len(suffix) > max_ending
            endings.append(suffix[:max_ending])
        if not prefix or not all(endings):
            raise ValueError("Empty tokenized context or ending")
        encoded.append((prefix, endings, row["label"]))
    return encoded, {"examples": len(rows), "truncated_contexts": truncated_contexts,
                     "truncated_endings": truncated_endings}


def continuation_scores(model, encoded, device):
    """Differentiable mean suffix log-likelihood, masking context and right padding."""
    choices = len(encoded[0][1])
    if any(len(endings) != choices for _, endings, _ in encoded):
        raise ValueError("Batch must have consistent choice count")
    sequences, labels = [], []
    for prefix, endings, _ in encoded:
        for suffix in endings:
            sequences.append(torch.tensor((prefix + suffix)[:-1], dtype=torch.long))
            labels.append(torch.tensor([-100] * (len(prefix) - 1) + suffix, dtype=torch.long))
    x = nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=0).to(device)
    y = nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100).to(device)
    logits = model(x)
    nll = nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100,
                                     reduction="none").view_as(y)
    lengths = (y != -100).sum(-1)
    return (-nll.sum(-1) / lengths).reshape(len(encoded), choices)


def context_prior_scores(model, encoded, device, blank_prefix):
    """Option-only prior; keep its gradients when training a likelihood ratio."""
    return continuation_scores(model, [(blank_prefix, endings, label) for _, endings, label in encoded], device)


def task_objective(ranking_values, scores, labels, scale, smoothing, ranking_weight, correct_lm_weight):
    ranking = nn.functional.cross_entropy(ranking_values * scale, labels, label_smoothing=smoothing)
    correct_lm = -scores.gather(1, labels[:, None]).mean()
    return ranking_weight * ranking + correct_lm_weight * correct_lm, ranking, correct_lm


def mismatched_contexts(encoded, indices, rng):
    """Keep each answer set; replace only its context with a different training prefix."""
    negatives, chosen = [], []
    for index in indices:
        prefix, endings, label = encoded[index]
        other = None
        for _ in range(32):
            candidate = rng.randrange(len(encoded))
            if encoded[candidate][0] != prefix:
                other = candidate
                break
        if other is None:
            other = next((i for i, row in enumerate(encoded) if row[0] != prefix), None)
        if other is None:
            raise ValueError("Context contrast requires different tokenized training contexts")
        negatives.append((encoded[other][0], endings, label))
        chosen.append(other)
    return negatives, chosen


def context_contrast_loss(scores, mismatched_scores, labels, scale, margin):
    """Require the correct-vs-other answer margin to depend on the real context.

    A random mismatched context is not a labeled false statement. We compare
    relative answer margins, without asserting that its correct answer is wrong.
    This surrogate does not itself prove contextual reasoning.
    """
    def answer_margin(values):
        correct = values.gather(1, labels[:, None]).squeeze(1)
        others = (values.sum(-1) - correct) / (values.size(1) - 1)
        return correct - others
    return nn.functional.softplus(margin + scale * (answer_margin(mismatched_scores) - answer_margin(scores))).mean()


def paired_context_indices(rows, encoded):
    groups = {}
    for i, row in enumerate(rows):
        if not row.get("pair_id"):
            raise ValueError("Paired batches require a pair_id for every row")
        groups.setdefault(row["pair_id"], []).append(i)
    result = []
    for members in groups.values():
        if len(members) != 2:
            raise ValueError("Each pair must contain exactly two contexts")
        a, b = members
        if (encoded[a][1] != encoded[b][1] or len(encoded[a][1]) != 2
                or {encoded[a][2], encoded[b][2]} != {0, 1}
                or encoded[a][0] == encoded[b][0] or rows[a]["source_id"] != rows[b]["source_id"]):
            raise ValueError("Pairs require different encoded contexts, identical two options, opposite labels and shared source")
        result.append(members)
    return result


def paired_relation_loss(scores, labels, scale, margin):
    if scores.ndim != 2 or scores.size(1) != 2 or scores.size(0) % 2:
        raise ValueError("Expected adjacent two-choice context pairs")
    paired_labels = labels.reshape(-1, 2)
    if not torch.all(paired_labels.sum(-1) == 1):
        raise ValueError("Paired contexts must have opposite labels")
    correct = scores.gather(1, labels[:, None]).squeeze(1)
    other = scores.gather(1, (1 - labels)[:, None]).squeeze(1)
    # Identical option biases cancel between opposite-label contexts. Ordinary
    # per-context ranking remains necessary: this loss alone can favor one side.
    paired_margin = (correct - other).reshape(-1, 2).mean(-1)
    return nn.functional.softplus(margin - scale * paired_margin).mean()


@torch.no_grad()
def paired_accuracy(model, encoded, pairs, device):
    model.eval()
    predictions = []
    for start in range(0, len(encoded), 4):
        predictions.extend(continuation_scores(model, encoded[start:start + 4], device).argmax(-1).tolist())
    return {"pairs": len(pairs),
            "both_correct": sum(all(predictions[i] == encoded[i][2] for i in members) for members in pairs) / len(pairs),
            "prediction_flip_rate": sum(predictions[a] != predictions[b] for a, b in pairs) / len(pairs)}


@torch.no_grad()
def accuracy(model, encoded, device, batch_size=4, score_mode="conditional", blank_prefix=None):
    model.eval()
    correct = 0
    for start in range(0, len(encoded), batch_size):
        batch = encoded[start:start + batch_size]
        values = continuation_scores(model, batch, device)
        if score_mode == "pmi":
            values = values - context_prior_scores(model, batch, device, blank_prefix)
        predictions = values.argmax(-1)
        correct += (predictions == torch.tensor([row[2] for row in batch], device=device)).sum().item()
    return correct / len(encoded)


@torch.no_grad()
def language_loss(model, documents, args, device):
    model.eval()
    sampler = WindowSampler(documents, args.seq_length, args.seed + 1)
    losses = []
    for _ in range(args.eval_batches):
        x, y = sampler.sample(args.replay_batch_size, device)
        losses.append(nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten()).item())
    return sum(losses) / len(losses)


def train(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Training output must be empty")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(args.seed)
    base = torch.load(args.init, weights_only=True, map_location="cpu")
    if "tokenizer_json" not in base:
        raise ValueError("Semantic training requires a BPE core and matching cached FineWeb replay")
    model = load_core(args.init, device)
    if isinstance(model, ObserverLanguageModel):
        raise ValueError("Initialize from a plain language core; trained observation indexes need separate migration")
    validate_tokenizer(args.replay_data, base)
    args.width, args.layers = base["width"], base["layers"]
    metadata = json.loads((args.data / "metadata.json").read_text())
    if metadata.get("supervision_split") != "train":
        raise ValueError("Only official-train supervision is allowed")
    for name, expected in metadata["sha256"].items():
        if digest(args.data / name) != expected:
            raise ValueError("Supervision data changed after preparation")
    train_rows = read_rows(args.data / "train.jsonl")
    dev_rows = read_rows(args.data / "development.jsonl")
    if {r["source_id"] for r in train_rows} & {r["source_id"] for r in dev_rows}:
        raise ValueError("Training/development sources overlap")
    train_tokens, train_stats = encode_rows(train_rows, model.text_tokenizer, args.max_context, args.max_ending)
    dev_tokens, dev_stats = encode_rows(dev_rows, model.text_tokenizer, args.max_context, args.max_ending)
    paired_batches = getattr(args, "paired_context_batches", False)
    train_pairs = paired_context_indices(train_rows, train_tokens) if paired_batches else None
    dev_pairs = paired_context_indices(dev_rows, dev_tokens) if paired_batches else None
    if paired_batches and args.batch_size % 2:
        raise ValueError("Paired batch size must be even")
    replay = load_corpus(args.replay_data, "train", args.max_data_bytes)
    validation = load_corpus(args.replay_data, "validation", args.max_data_bytes)
    fingerprint = lambda doc: hashlib.sha256(doc.numpy().tobytes()).digest()
    if {fingerprint(doc) for doc in replay} & {fingerprint(doc) for doc in validation}:
        raise ValueError("FineWeb replay training/validation overlap")
    sampler = WindowSampler(replay, args.seq_length, args.seed)
    rng = random.Random(args.seed)
    contrast_rng = random.Random(args.seed + 101)
    qa_rng = random.Random(args.seed + 202)
    qa_encoded, qa_dev = None, None
    qa_data = getattr(args, "qa_data", None)
    if qa_data:
        # Local import avoids the QA scorer's dependency on continuation_scores.
        from types import SimpleNamespace
        from .qa import encode_example, read_split, task_loss as qa_task_loss

        qa_training = read_split(qa_data, "train")
        qa_development = read_split(qa_data, "development")
        if {r["source_id"] for r in qa_training} & {r["source_id"] for r in qa_development}:
            raise ValueError("QA replay training/development sources overlap")
        qa_limits = SimpleNamespace(max_support=256, max_question=96, max_answer=64)
        qa_encoded = [[encode_example(row, model.text_tokenizer, mode, qa_limits) for mode in (False, True)]
                      for row in qa_training]
        qa_dev = [encode_example(row, model.text_tokenizer, mode, qa_limits)
                  for row in qa_development[:128] for mode in (False, True)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    hashes = {"supervision_train": digest(args.data / "train.jsonl"),
              "supervision_development": digest(args.data / "development.jsonl"),
              "initial_checkpoint": digest(args.init),
              **{name: digest(args.replay_data / name) for name in ("train.pt", "validation.pt", "tokenizer.json")}}
    if qa_data:
        hashes.update(qa_train=digest(qa_data / "train.jsonl"),
                      qa_development=digest(qa_data / "development.jsonl"))
    blank_prefix = model.text_tokenizer.encode("\n").ids if model.text_tokenizer else [10]
    initial = {"train_accuracy": accuracy(model, train_tokens[:128], device, score_mode=args.score_mode, blank_prefix=blank_prefix),
               "development_accuracy": accuracy(model, dev_tokens, device, score_mode=args.score_mode, blank_prefix=blank_prefix),
               "fineweb_token_loss": language_loss(model, validation, args, device)}
    if qa_dev is not None:
        initial["qa_development_answer_loss"] = qa_task_loss(model, qa_dev, args.qa_batch_size, device)
    if dev_pairs is not None:
        initial["development_pairs"] = paired_accuracy(model, dev_tokens, dev_pairs, device)
    print(json.dumps({"initial": initial, "train_tokenization": train_stats}, indent=2), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    history, development_history, sampled_indices = [], [], set()
    task_trace, replay_trace = hashlib.sha256(), hashlib.sha256()
    contrast_trace, qa_trace = hashlib.sha256(), hashlib.sha256()
    pair_trace = hashlib.sha256()
    started = time.monotonic()
    for step in range(1, args.steps + 1):
        model.train()
        if paired_batches:
            pair_indices = [rng.randrange(len(train_pairs)) for _ in range(args.batch_size // 2)]
            pair_trace.update(json.dumps(pair_indices).encode())
            indices = [i for p in pair_indices for i in train_pairs[p]]
        else:
            indices = [rng.randrange(len(train_tokens)) for _ in range(args.batch_size)]
        sampled_indices.update(indices)
        task_trace.update(json.dumps(indices).encode())
        selected = [train_tokens[i] for i in indices]
        labels = torch.tensor([row[2] for row in selected], device=device)
        optimizer.zero_grad(set_to_none=True)
        scores = continuation_scores(model, selected, device)
        ranking_values = (scores - context_prior_scores(model, selected, device, blank_prefix)
                          if args.score_mode == "pmi" else scores)
        task_loss, ranking, correct_lm = task_objective(ranking_values, scores, labels, args.score_scale,
                          args.label_smoothing, getattr(args, "ranking_weight", 1.), args.correct_lm_weight)
        contrast = scores.new_zeros(())
        relation = scores.new_zeros(())
        if paired_batches:
            relation = paired_relation_loss(scores, labels, args.score_scale, args.context_margin)
            task_loss = task_loss + args.paired_context_weight * relation
        if getattr(args, "context_contrast", False):
            negative_batch, negative_indices = mismatched_contexts(train_tokens, indices, contrast_rng)
            contrast_trace.update(json.dumps(negative_indices).encode())
            negative_scores = continuation_scores(model, negative_batch, device)
            contrast = context_contrast_loss(scores, negative_scores, labels, args.score_scale, args.context_margin)
            task_loss = task_loss + args.context_weight * contrast
        task_loss.backward()
        qa_loss = scores.new_zeros(())
        if qa_encoded is not None:
            from .qa import supervised_loss

            qa_indices = [(qa_rng.randrange(len(qa_encoded)), qa_rng.randrange(2)) for _ in range(args.qa_batch_size)]
            qa_trace.update(json.dumps(qa_indices).encode())
            qa_loss = supervised_loss(model, [qa_encoded[i][mode] for i, mode in qa_indices], device)
            (args.qa_weight * qa_loss).backward()
        x, y = sampler.sample(args.replay_batch_size, device)
        replay_trace.update(x.detach().cpu().numpy().tobytes())
        replay_trace.update(y.detach().cpu().numpy().tobytes())
        replay_loss = nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten())
        (args.replay_weight * replay_loss).backward()
        if not torch.isfinite(task_loss + replay_loss + qa_loss):
            raise ValueError("Non-finite supervised loss")
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % args.log_every == 0 or step == 1 or step == args.steps:
            record = {"step": step, "ranking_loss": ranking.item(),
                      "correct_continuation_loss": correct_lm.item(), "replay_loss": replay_loss.item(),
                      "context_contrast_loss": contrast.item(), "qa_replay_loss": qa_loss.item(),
                      "paired_relation_loss": relation.item(),
                      "seconds": time.monotonic() - started}
            history.append(record)
            print(json.dumps(record), flush=True)
        if getattr(args, "eval_every", 0) and step % args.eval_every == 0:
            record = {"step": step, "train_accuracy": accuracy(model, train_tokens[:128], device,
                      score_mode=args.score_mode, blank_prefix=blank_prefix),
                      "development_accuracy": accuracy(model, dev_tokens, device, score_mode=args.score_mode,
                      blank_prefix=blank_prefix), "unique_training_examples_sampled": len(sampled_indices)}
            development_history.append(record)
            print(json.dumps({"development_check": record}), flush=True)
        if step % args.save_every == 0 or step == args.steps:
            save_checkpoint(args.output / "latest.pt", model, optimizer, sampler, args, step,
                            hashes, history, base.get("tokenizer_json"))
    final = {"train_accuracy": accuracy(model, train_tokens[:128], device, score_mode=args.score_mode, blank_prefix=blank_prefix),
             "development_accuracy": accuracy(model, dev_tokens, device, score_mode=args.score_mode, blank_prefix=blank_prefix),
             "fineweb_token_loss": language_loss(model, validation, args, device)}
    if qa_dev is not None:
        final["qa_development_answer_loss"] = qa_task_loss(model, qa_dev, args.qa_batch_size, device)
    if dev_pairs is not None:
        final["development_pairs"] = paired_accuracy(model, dev_tokens, dev_pairs, device)
    save_checkpoint(args.output / "checkpoint.pt", model, optimizer, sampler, args, args.steps,
                    hashes, history, base.get("tokenizer_json"))
    report = {"initial": initial, "final": final,
              "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "func"},
              "supervision": metadata, "data_sha256": hashes, "train_tokenization": train_stats,
              "development_tokenization": dev_stats, "history": history,
              "development_history": development_history,
              "sampled_task_indices_sha256": task_trace.hexdigest(),
              "sampled_replay_tokens_sha256": replay_trace.hexdigest(),
              "sampled_mismatched_context_indices_sha256": contrast_trace.hexdigest() if getattr(args, "context_contrast", False) else None,
              "sampled_qa_indices_sha256": qa_trace.hexdigest() if qa_encoded is not None else None,
              "sampled_pair_indices_sha256": pair_trace.hexdigest() if paired_batches else None,
              "qa_examples_sampled": args.steps * args.qa_batch_size if qa_encoded is not None else 0,
              "unique_training_examples_sampled": len(sampled_indices),
              "task_examples_sampled": args.steps * args.batch_size,
              "replay_tokens_sampled": args.steps * args.replay_batch_size * args.seq_length,
              "seconds": time.monotonic() - started,
              "limitation": f"Supervised {metadata.get('dataset', 'continuation')} task adaptation, not general commonsense. Development comes from official train sources. No official validation labels trained. No automatic observer migration. This trainer does not yet resume."}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("history", "supervision")}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--train-parquet", type=Path, default=Path("data/benchmarks/hellaswag-train.parquet"))
    prep.add_argument("--validation-parquet", type=Path, default=Path("data/benchmarks/hellaswag-validation.parquet"))
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--examples", type=int, default=10000)
    prep.add_argument("--dev-examples", type=int, default=256)
    prep.add_argument("--seed", type=int, default=42)
    prep.set_defaults(func=prepare)
    training = sub.add_parser("train")
    training.add_argument("--data", type=Path, default=Path("data/hellaswag-supervision"))
    training.add_argument("--replay-data", type=Path, default=Path("data/fineweb-bpe"))
    training.add_argument("--init", type=Path, default=Path("runs/subword-4k/checkpoint.pt"))
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--steps", type=int, default=1000)
    training.add_argument("--batch-size", type=int, default=4)
    training.add_argument("--replay-batch-size", type=int, default=4)
    training.add_argument("--seq-length", type=int, default=256)
    training.add_argument("--max-context", type=int, default=160)
    training.add_argument("--max-ending", type=int, default=128)
    training.add_argument("--score-scale", type=float, default=10.0)
    training.add_argument("--score-mode", choices=("conditional", "pmi"), default="conditional")
    training.add_argument("--label-smoothing", type=float, default=0.0)
    training.add_argument("--correct-lm-weight", type=float, default=0.1)
    training.add_argument("--ranking-weight", type=float, default=1.0)
    training.add_argument("--context-contrast", action="store_true", help="Compute true vs mismatched-context answer-margin objective, including in zero-weight controls")
    training.add_argument("--context-weight", type=float, default=0.0)
    training.add_argument("--context-margin", type=float, default=0.5, help="Margin in score-scale units")
    training.add_argument("--paired-context-batches", action="store_true", help="Sample adjacent opposite-label contexts sharing identical answer options")
    training.add_argument("--paired-context-weight", type=float, default=0.0)
    training.add_argument("--qa-data", type=Path, help="Optional prepared SciQ train-only answer replay")
    training.add_argument("--qa-weight", type=float, default=1.0)
    training.add_argument("--qa-batch-size", type=int, default=2)
    training.add_argument("--eval-every", type=int, default=0)
    training.add_argument("--replay-weight", type=float, default=0.5)
    training.add_argument("--lr", type=float, default=0.0001)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--eval-batches", type=int, default=20)
    training.add_argument("--log-every", type=int, default=100)
    training.add_argument("--save-every", type=int, default=250)
    training.add_argument("--max-data-bytes", type=int, default=128000000)
    training.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    training.set_defaults(func=train)
    args = parser.parse_args()
    for name in ("examples", "dev_examples", "steps", "batch_size", "replay_batch_size", "seq_length",
                 "max_context", "max_ending", "score_scale", "lr", "eval_batches", "log_every", "save_every", "max_data_bytes", "qa_batch_size"):
        if getattr(args, name, 1) <= 0:
            parser.error("Sizes, learning rate, and score scale must be positive")
    if min(getattr(args, "correct_lm_weight", 0), getattr(args, "replay_weight", 0),
           getattr(args, "ranking_weight", 0), getattr(args, "eval_every", 0), getattr(args, "context_weight", 0),
           getattr(args, "context_margin", 0), getattr(args, "qa_weight", 0), getattr(args, "paired_context_weight", 0)) < 0:
        parser.error("Loss weights must be nonnegative")
    if getattr(args, "context_weight", 0) and not args.context_contrast:
        parser.error("Positive context weight requires --context-contrast")
    if getattr(args, "paired_context_weight", 0) and not args.paired_context_batches:
        parser.error("Positive paired weight requires --paired-context-batches")
    if not 0 <= getattr(args, "label_smoothing", 0) < 1:
        parser.error("Label smoothing must be in [0, 1)")
    args.func(args)


if __name__ == "__main__":
    main()
