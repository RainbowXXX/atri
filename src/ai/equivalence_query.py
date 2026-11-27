"""Train an independent recurrent question-equivalence query on GLUE QQP pairs."""

import argparse
import csv
import io
import json
from pathlib import Path
import random
import zipfile

import torch
from torch import nn

from .qa import read_split
from .semantic_observer import device_for
from .token_observer import TokenQuery, load_query
from .train_semantics import digest


def identity(text):
    return " ".join(text.casefold().split())


def archive_rows(path, name):
    rows = []
    with zipfile.ZipFile(path) as archive, archive.open(f"QQP/{name}.tsv") as stream:
        reader = csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8"), delimiter="\t")
        for row in reader:
            a, b = row.get("question1", ""), row.get("question2", "")
            if not a or not b or row.get("is_duplicate") not in ("0", "1"):
                continue
            rows.append({"id": row["id"], "question1": a, "question2": b, "label": int(row["is_duplicate"])})
    return rows


def split_pairs(training, development, blocked):
    """No normalized question text may occur in both training and development."""
    dev_questions = {identity(r[k]) for r in development for k in ("question1", "question2")}
    seen, clean, excluded = set(), [], 0
    for row in training:
        keys = tuple(sorted((identity(row["question1"]), identity(row["question2"]))))
        if any(k in dev_questions or k in blocked for k in keys) or keys in seen:
            excluded += 1
            continue
        seen.add(keys); clean.append(row)
    dev_seen, dev = set(), []
    for row in development:
        keys = tuple(sorted((identity(row["question1"]), identity(row["question2"]))))
        if any(k in blocked for k in keys) or keys in dev_seen: continue
        dev_seen.add(keys); dev.append(row)
    return clean, dev, excluded


def prepare(args):
    if args.output.exists(): raise ValueError("New output directory required")
    blocked = {identity(r["question"]) for split in ("train", "development", "validation", "test")
               for r in read_split(args.sciq, split)}
    rewrites = json.loads(args.paraphrases.read_text())
    blocked.update(identity(q) for split in ("development", "validation") for q in rewrites[split].values())
    train, dev, excluded = split_pairs(archive_rows(args.archive, "train"), archive_rows(args.archive, "dev"), blocked)
    rng = random.Random(args.seed)
    selected = {"train": rng.sample(train, min(args.train_pairs, len(train))),
                "development": rng.sample(dev, min(args.dev_pairs, len(dev)))}
    args.output.mkdir(parents=True)
    for split, rows in selected.items():
        (args.output / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    metadata = {"dataset": "GLUE QQP", "source": "https://dl.fbaipublicfiles.com/glue/data/QQP-clean.zip",
                "archive_sha256": digest(args.archive), "test_pairs_read": False,
                "question_identity": "casefold and whitespace collapse; not semantic decontamination",
                "excluded_training_pairs": excluded, "eligible_train_pairs": len(train),
                "eligible_development_pairs": len(dev), "blocked_project_questions": len(blocked),
                "seed": args.seed, "counts": {k: len(v) for k, v in selected.items()},
                "positive_counts": {k: sum(r["label"] for r in v) for k, v in selected.items()},
                "sciq_sha256": {split: digest(args.sciq / f"{split}.jsonl") for split in ("train", "development", "validation", "test")},
                "paraphrases_sha256": digest(args.paraphrases),
                "sha256": {split: digest(args.output / f"{split}.jsonl") for split in selected},
                "terms": "GLUE distributes the Quora Question Pairs corpus; consult original dataset terms before redistribution."}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)


def encode(rows, tokenizer, limit):
    return [(tokenizer.encode(r["question1"]).ids[:limit], tokenizer.encode(r["question2"]).ids[:limit], r["label"])
            for r in rows]


def pair_scores(model, pairs):
    a = model.vectors([p[0] for p in pairs], True)
    b = model.vectors([p[1] for p in pairs], True)
    return (a * b).sum(-1)


@torch.no_grad()
def evaluate_pairs(model, pairs, batch, bias, scale):
    model.eval()
    scores = torch.cat([pair_scores(model, pairs[i:i + batch]) for i in range(0, len(pairs), batch)])
    labels = torch.tensor([p[2] for p in pairs], device=scores.device).bool()
    predictions = scores >= bias
    tp = (predictions & labels).sum().item(); fp = (predictions & ~labels).sum().item(); fn = (~predictions & labels).sum().item()
    return {"examples": len(pairs), "accuracy": (predictions == labels).float().mean().item(),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn), "positive_recall": tp / max(1, tp + fn),
            "negative_rejection": (~predictions & ~labels).sum().item() / max(1, (~labels).sum().item()),
            "loss": nn.functional.binary_cross_entropy_with_logits((scores - bias) * scale, labels.float()).item()}


def train(args):
    if args.output.exists(): raise ValueError("New output directory required")
    device = device_for(args.device); torch.set_num_threads(2); torch.manual_seed(args.seed)
    model, tokenizer, init = load_query(args.init, device)
    model.requires_grad_(True); model.embedding.requires_grad_(False); model.evidence_head.requires_grad_(False)
    embedded_before = model.embedding.weight.detach().clone()
    splits = {split: [json.loads(line) for line in (args.data / f"{split}.jsonl").read_text().splitlines()]
              for split in ("train", "development")}
    ids = {s: {identity(r[k]) for r in rows for k in ("question1", "question2")} for s, rows in splits.items()}
    if ids["train"] & ids["development"]: raise ValueError("QQP question leakage")
    encoded = {s: encode(rows, tokenizer, args.max_question) for s, rows in splits.items()}
    bias = nn.Parameter(torch.tensor(.5, device=device)); log_scale = nn.Parameter(torch.tensor(2.3, device=device))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad] + [bias, log_scale], lr=args.lr)
    rng, history, best = random.Random(args.seed), [], -1.
    groups = {label: [p for p in encoded["train"] if p[2] == label] for label in (0, 1)}
    if any(not p for p in groups.values()): raise ValueError("Both pair labels required")
    args.output.mkdir(parents=True)
    hashes = {"core": init["hashes"]["core"], "init_query": digest(args.init),
              **{s: digest(args.data / f"{s}.jsonl") for s in splits}}
    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            m = evaluate_pairs(model, encoded["development"], args.batch_size, bias, log_scale.exp().clamp(1, 100))
            history.append({"step": step, "development": m})
            print(json.dumps(history[-1]), flush=True)
            if m["f1"] > best:
                best = m["f1"]
                torch.save({"task": "question_equivalence_query", "model": model.state_dict(), "hidden": model.hidden,
                            "width": model.width, "limits": {**init["limits"], "max_question": args.max_question},
                            "hashes": hashes, "tokenizer_json": tokenizer.to_str(), "step": step,
                            "pair_bias": bias.detach(), "pair_scale": log_scale.detach().exp().clamp(1, 100),
                            "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}, args.output / "checkpoint.pt")
        if step == args.steps: break
        model.train()
        # Equal positive/negative sampling. Development retains its natural label mix.
        batch = [rng.choice(groups[i % 2]) for i in range(args.batch_size)]
        scores = pair_scores(model, batch)
        labels = torch.tensor([p[2] for p in batch], device=device, dtype=torch.float32)
        loss = nn.functional.binary_cross_entropy_with_logits((scores - bias) * log_scale.exp().clamp(1, 100), labels)
        optimizer.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group["params"]], 1.)
        optimizer.step()
    if not torch.equal(embedded_before, model.embedding.weight): raise AssertionError("Core embedding changed")
    (args.output / "metrics.json").write_text(json.dumps({"history": history, "hashes": hashes,
        "embedding_unchanged": True, "trainable_query_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "limitation": "Question duplicate supervision; separate scope query, not an evidence retriever or language-core update."}, indent=2) + "\n")


def load_scope_query(path, device):
    """Only scope inference accepts equivalence queries; evidence retrieval stays strict."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("task") == "token_lstm_query": return load_query(path, device)
    if checkpoint.get("task") != "question_equivalence_query": raise ValueError("Expected scope query")
    from tokenizers import Tokenizer
    model = TokenQuery(checkpoint["model"]["embedding.weight"], checkpoint["hidden"], checkpoint["width"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval().requires_grad_(False), Tokenizer.from_str(checkpoint["tokenizer_json"]), checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("prepare"); prep.add_argument("--archive", type=Path, required=True)
    prep.add_argument("--sciq", type=Path, required=True)
    prep.add_argument("--paraphrases", type=Path, default=Path("docs/scoped-query-paraphrases.json"))
    prep.add_argument("--train-pairs", type=int, default=40000); prep.add_argument("--dev-pairs", type=int, default=2000)
    prep.add_argument("--output", type=Path, required=True); prep.add_argument("--seed", type=int, default=42)
    training = sub.add_parser("train")
    for name in ("init", "data", "output"): training.add_argument("--" + name, type=Path, required=True)
    training.add_argument("--steps", type=int, default=800); training.add_argument("--eval-every", type=int, default=100)
    training.add_argument("--batch-size", type=int, default=128); training.add_argument("--lr", type=float, default=.0005)
    training.add_argument("--max-question", type=int, default=96); training.add_argument("--seed", type=int, default=42)
    training.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.mode == "prepare":
        if min(args.train_pairs, args.dev_pairs) < 1: parser.error("Positive pair counts required")
        prepare(args)
    else:
        if min(args.steps, args.eval_every, args.batch_size, args.lr, args.max_question) <= 0:
            parser.error("Positive training sizes required")
        train(args)


if __name__ == "__main__": main()
