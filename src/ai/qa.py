"""Short-answer QA, evidence ablations, and causal language replay."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time
import zipfile

import torch
from torch import nn

from .fineweb import WindowSampler, load_corpus, restore_checkpoint, save_checkpoint, validate_tokenizer
from .generate import load_core
from .language import LSTMLanguageModel, attention_config
from .observer_language import ObserverLanguageModel
from .train_semantics import continuation_scores, digest


SOURCE_VERSION = "6zAtBb48r3YNJxt4ZpImXzWSu4Ut1ROV"
SOURCE_URL = f"https://ai2-public-datasets.s3.amazonaws.com/sciq/SciQ.zip?versionId={SOURCE_VERSION}"
SOURCE_HASH = "7f3312f6ac6b09970b32942d106a8c44ec0dad46a0369f17d635aff8e348a87c"
METRIC_VERSION = "unicode-reference-v1"


class PairedEpochSampler:
    """Shuffle two presentations per question per cycle, without replacement.

    Supported questions get one closed-book and one grounded presentation.
    Unsupported questions get two closed-book presentations, retaining the
    expected mode mixture of the old 0.5 grounded-probability sampler.
    """
    def __init__(self, supports, rng):
        self.supports = tuple(bool(x) for x in supports)
        if not self.supports:
            raise ValueError('Question population must be nonempty')
        self.rng = rng
        self.order, self.cursor, self.cycles = [], 0, 0

    def sample(self):
        if self.cursor == len(self.order):
            self.order = list(range(2*len(self.supports)))
            self.rng.shuffle(self.order)
            self.cursor = 0
            self.cycles += 1
        event = self.order[self.cursor]
        self.cursor += 1
        index = event // 2
        return index, bool(event % 2 and self.supports[index])

    def state_dict(self):
        return dict(order=list(self.order), cursor=self.cursor, cycles=self.cycles)

    def load_state_dict(self, state):
        order, cursor, cycles = state['order'], state['cursor'], state['cycles']
        if (type(cursor) is not int or type(cycles) is not int or
                not isinstance(order, list) or any(type(x) is not int for x in order)):
            raise ValueError('Invalid paired epoch sampler state')
        if ((order and (sorted(order) != list(range(2*len(self.supports))) or
                        not 0 <= cursor <= len(order) or cycles < 1)) or
                (not order and (cursor != 0 or cycles != 0))):
            raise ValueError('Invalid paired epoch sampler population or cursor')
        self.order, self.cursor, self.cycles = list(order), cursor, cycles


def normalized(text):
    # Preserve signed numbers and decimals: -3 and 3 cannot count as the same answer.
    return " ".join(token for token in re.findall(r"-?\d+(?:\.\d+)?|[a-z]+(?:'[a-z]+)?", text.lower())
                    if token not in {"a", "an", "the"})


def answer_tokens(text):
    """Unicode-aware grading; keep signs and never turn a nonempty answer into empty."""
    tokens = re.findall(r"-?\d+(?:\.\d+)?|[^\W\d_]+(?:'[^\W\d_]+)?|[+−×÷≥≤≠=*-]", text.casefold())
    tokens = [v for i, v in enumerate(tokens) if v not in {"a", "an", "the"}
              or len(tokens) == 1 or (i + 1 < len(tokens) and tokens[i + 1] in {"+", "-", "−"})]
    return tokens or ([" ".join(text.casefold().split())] if text.strip() else [])


def answer_f1(prediction, answer):
    a, b = answer_tokens(prediction), answer_tokens(answer)
    if not a or not b:
        return float(a == b)
    matches = sum((Counter(a) & Counter(b)).values())
    return 2 * matches / (len(a) + len(b))


def answer_references(row):
    """Use only dataset-provided references; never infer aliases from predictions."""
    values = row.get("answers", [row["answer"]])
    if not isinstance(values, list) or not values or any(not isinstance(v, str) or not v.strip() for v in values):
        raise ValueError("Answer references must be a nonempty list of nonempty strings")
    if row["answer"] not in values:
        raise ValueError("Primary answer is absent from references")
    return values


def answer_metrics(prediction, row):
    references = answer_references(row)
    return (any(answer_tokens(prediction) == answer_tokens(answer) for answer in references),
            max(answer_f1(prediction, answer) for answer in references))


def identity(row):
    return normalized(row["question"]), " ".join(row["support"].lower().split())


def prepare(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("QA output must be empty")
    if digest(args.archive) != SOURCE_HASH:
        raise ValueError("Expected the pinned original SciQ release archive")
    with zipfile.ZipFile(args.archive) as archive:
        prefix = "SciQ dataset-2 3/"
        raw = {split: json.loads(archive.read(prefix + filename))
               for split, filename in (("train", "train.json"), ("validation", "valid.json"), ("test", "test.json"))}
        license_text = archive.read(prefix + "license.txt").decode()
    questions, supports = set(), set()
    for split in ("validation", "test"):
        for row in raw[split]:
            question, support = identity(row)
            questions.add(question)
            if support:
                supports.add(support)
    datasets = {"train": [], "development": [], "validation": [], "test": []}
    seen, removed = set(), 0
    for split, rows in raw.items():
        for index, row in enumerate(rows):
            question, support = identity(row)
            answer = row["correct_answer"].strip()
            if not question or not answer:
                raise ValueError("SciQ record has empty question or answer")
            if split == "train":
                if question in questions or (support and support in supports) or question in seen:
                    removed += 1
                    continue
                seen.add(question)
            source_id = hashlib.sha256((support or question).encode()).hexdigest()
            target_split = ("development" if int(source_id[:8], 16) % 10 == 0 else "train") if split == "train" else split
            datasets[target_split].append({"id": f"{split}:{index}", "question": row["question"].strip(),
                                            "answer": answer, "support": row["support"].strip(), "source_id": source_id,
                                            "distractors": [row[f"distractor{i}"].strip() for i in (1, 2, 3)]})
    rng = random.Random(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    for split, rows in datasets.items():
        rng.shuffle(rows)
        if not rows:
            raise ValueError("Empty prepared SciQ split")
        with (args.output / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.output / "LICENSE.txt").write_text(license_text)
    metadata = {"dataset": "SciQ", "source_url": SOURCE_URL, "source_version": SOURCE_VERSION,
                "archive_sha256": SOURCE_HASH, "license": "CC BY-NC 3.0",
                "authors": "Johannes Welbl, Nelson F. Liu, Matt Gardner", "seed": args.seed,
                "counts": {name: len(rows) for name, rows in datasets.items()}, "excluded_training_rows": removed,
                "split": "official validation/test; remaining train grouped by support hash, 10% development",
                "sha256": {f"{name}.jsonl": digest(args.output / f"{name}.jsonl") for name in datasets}}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)


def read_split(data, split):
    metadata = json.loads((data / "metadata.json").read_text())
    path = data / f"{split}.jsonl"
    if digest(path) != metadata["sha256"][path.name]:
        raise ValueError("QA split changed since preparation")
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    if not rows:
        raise ValueError("Empty QA split")
    return rows


def prompt_tokens(row, tokenizer, with_support, max_support=256, max_question=96, support_override=None):
    support = row["support"] if support_override is None else support_override
    prefix = tokenizer.encode("Evidence: ").ids + tokenizer.encode(support).ids[:max_support] + tokenizer.encode("\n").ids if with_support else []
    return prefix + tokenizer.encode("Question: ").ids + tokenizer.encode(row["question"]).ids[:max_question] + tokenizer.encode("\nAnswer:").ids


def encode_example(row, tokenizer, with_support, args):
    prefix = prompt_tokens(row, tokenizer, with_support, args.max_support, args.max_question)
    answer = tokenizer.encode(" " + row["answer"]).ids
    if len(answer) > args.max_answer:
        raise ValueError("Answer exceeds --max-answer; do not silently truncate the target")
    suffix = answer + [tokenizer.token_to_id("[EOS]")]
    return (prefix + suffix)[:-1], [-100] * (len(prefix) - 1) + suffix


def encode_rationale(row, tokenizer, args):
    """Predict a train-only explanation from the question, without answer input."""
    text = row.get("rationale", "")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Rationale task requires a nonempty explanation for every training row")
    prefix = (tokenizer.encode("Question: ").ids + tokenizer.encode(row["question"]).ids[:args.max_question]
              + tokenizer.encode("\nExplanation:").ids)
    target = tokenizer.encode(" " + text.strip()).ids
    if len(target) > args.max_rationale:
        raise ValueError("Rationale exceeds --max-rationale; do not silently truncate the target")
    suffix = target + [tokenizer.token_to_id("[EOS]")]
    return (prefix + suffix)[:-1], [-100] * (len(prefix) - 1) + suffix


def answer_cross_entropy(logits, targets, start_weight=1.0):
    """Reweight answer initiation, keeping the total target weight normalized."""
    if not math.isfinite(start_weight) or start_weight <= 0:
        raise ValueError("Answer start weight must be finite and positive")
    if start_weight == 1.0:
        return nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100)
    valid = targets != -100
    if not valid.any() or not valid.any(dim=1).all():
        raise ValueError("Every example requires answer targets")
    weights = valid.to(logits.dtype)
    first = valid.long().argmax(dim=1)
    weights[torch.arange(targets.size(0), device=targets.device), first] = start_weight
    losses = nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100,
                                         reduction="none").reshape_as(targets)
    return (losses * weights).sum() / weights.sum()


def supervised_loss(model, examples, device, return_context=False, start_weight=1.0):
    x = nn.utils.rnn.pad_sequence([torch.tensor(x) for x, _ in examples], batch_first=True, padding_value=0).to(device)
    y = nn.utils.rnn.pad_sequence([torch.tensor(y) for _, y in examples], batch_first=True, padding_value=-100).to(device)
    if return_context:
        hidden, _ = model.hidden_advance(x)
        logits = model.head(hidden)
    else:
        logits = model(x)
    loss = answer_cross_entropy(logits, y, start_weight)
    if return_context:
        # The first supervised position predicts the first answer token from the prefix.
        boundary = (y != -100).long().argmax(dim=1)
        return loss, hidden[torch.arange(len(examples), device=device), boundary]
    return loss


@torch.no_grad()
def task_loss(model, examples, batch_size, device):
    model.eval()
    total, tokens = 0., 0
    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        count = sum(sum(label != -100 for label in y) for _, y in batch)
        total += supervised_loss(model, batch, device).item() * count
        tokens += count
    return total / tokens


@torch.no_grad()
def generate_answer(model, prefix, max_answer, device):
    logits, state = model.advance(torch.tensor([prefix], device=device))
    output = []
    eos = model.text_tokenizer.token_to_id("[EOS]")
    for _ in range(max_answer):
        next_token = logits[:, -1].argmax(-1).item()
        if next_token == eos:
            return model.text_tokenizer.decode(output), True
        output.append(next_token)
        logits, state = model.advance(torch.tensor([[next_token]], device=device), state)
    return model.text_tokenizer.decode(output), False


@torch.no_grad()
def generate_answers(model, prefixes, max_answer, device, batch_size=16):
    """Batch equal-length prompts without padding or mixing recurrent histories."""
    if batch_size < 1 or max_answer < 1 or any(not prefix for prefix in prefixes):
        raise ValueError("Positive generation sizes and nonempty prompts required")
    groups = {}
    for index, prefix in enumerate(prefixes):
        groups.setdefault(len(prefix), []).append(index)
    result = [None] * len(prefixes)
    eos = model.text_tokenizer.token_to_id("[EOS]")
    for indices in groups.values():
        for start in range(0, len(indices), batch_size):
            batch = indices[start:start + batch_size]
            logits, state = model.advance(torch.tensor([prefixes[i] for i in batch], device=device))
            output, stopped = [[] for _ in batch], [False] * len(batch)
            for step in range(max_answer):
                next_tokens = logits[:, -1].argmax(-1)
                for i, token in enumerate(next_tokens.tolist()):
                    if not stopped[i]:
                        if token == eos:
                            stopped[i] = True
                        else:
                            output[i].append(token)
                if all(stopped) or step + 1 == max_answer:
                    break
                logits, state = model.advance(next_tokens[:, None], state)
            for i, index in enumerate(batch):
                result[index] = model.text_tokenizer.decode(output[i]), stopped[i]
    return result


def train(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("QA training output must be empty")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(args.seed)
    args.qa_weight = getattr(args, "qa_weight", 1.0)
    args.qa_sampling = getattr(args, 'qa_sampling', 'iid')
    if args.qa_sampling not in ('iid', 'paired_epochs'):
        raise ValueError('Unknown QA sampling mode')
    if args.qa_sampling == 'paired_epochs' and args.grounded_rate != 0.5:
        raise ValueError('Paired epochs require grounded-rate=0.5')
    args.answer_start_weight = getattr(args, "answer_start_weight", 1.0)
    if not math.isfinite(args.answer_start_weight) or args.answer_start_weight <= 0:
        raise ValueError("Answer start weight must be finite and positive")
    if not math.isfinite(args.qa_weight) or args.qa_weight < 0:
        raise ValueError("QA weight must be finite and nonnegative")
    args.rationale_task = getattr(args, "rationale_task", False)
    args.rationale_weight = getattr(args, "rationale_weight", 0.0)
    args.max_rationale = getattr(args, "max_rationale", 128)
    if not math.isfinite(args.rationale_weight) or args.rationale_weight < 0 or args.max_rationale <= 0:
        raise ValueError("Rationale weight must be finite/nonnegative and limit positive")
    if args.rationale_weight and not args.rationale_task:
        raise ValueError("Positive rationale weight requires --rationale-task")
    args.qa_replay_data = getattr(args, "qa_replay_data", None)
    args.qa_replay_weight = getattr(args, "qa_replay_weight", 0.0)
    args.qa_replay_batch_size = getattr(args, "qa_replay_batch_size", 4)
    if not math.isfinite(args.qa_replay_weight) or args.qa_replay_weight < 0 or args.qa_replay_batch_size <= 0:
        raise ValueError("QA replay weight must be finite/nonnegative and batch size positive")
    if bool(args.qa_replay_data) != (args.qa_replay_weight > 0):
        raise ValueError("QA replay data requires positive weight, and vice versa")
    base = torch.load(args.init, weights_only=True, map_location="cpu")
    model = load_core(args.init, device)
    if model.text_tokenizer is None or isinstance(model, ObserverLanguageModel):
        raise ValueError("QA training requires a plain BPE language core")
    validate_tokenizer(args.replay_data, base)
    args.width, args.layers = base["width"], base["layers"]
    args.attention_window = getattr(args, "attention_window", None)
    args.attention_heads = getattr(args, "attention_heads", None)
    args.attention_window = base.get("attention_window", 0) if args.attention_window is None else args.attention_window
    args.attention_heads = base.get("attention_heads", 4) if args.attention_heads is None else args.attention_heads
    if (args.attention_window, args.attention_heads) != (model.attention_window, model.attention_heads):
        if model.attention_window:
            raise ValueError("Do not change the architecture of an existing attention checkpoint")
        replacement = LSTMLanguageModel(args.width, args.layers, base["vocab_size"],
                                        args.attention_window, args.attention_heads, model.ffn_width).to(device)
        incompatible = replacement.load_state_dict(model.state_dict(), strict=False)
        expected = {name for name in replacement.state_dict() if name.startswith(("attention_norm.", "local_attention."))}
        if set(incompatible.missing_keys) != expected or incompatible.unexpected_keys:
            raise ValueError("Unexpected attention migration state")
        replacement.text_tokenizer = model.text_tokenizer
        model = replacement
    training, development = read_split(args.data, "train"), read_split(args.data, "development")
    if {row["source_id"] for row in training} & {row["source_id"] for row in development}:
        raise ValueError("QA training/development sources overlap")
    tokenizer = model.text_tokenizer
    encoded = [(encode_example(row, tokenizer, False, args), encode_example(row, tokenizer, True, args)) for row in training]
    rationales = [encode_rationale(row, tokenizer, args) for row in training] if args.rationale_task else None
    qa_replay_rows, qa_replay_encoded, qa_replay_hashes = None, None, {}
    if args.qa_replay_data:
        qa_replay_rows = read_split(args.qa_replay_data, "train")
        heldout = list(development)
        for directory, splits, prefix in ((args.data, ("validation",), "qa"),
                                          (args.qa_replay_data, ("development", "validation"), "qa_replay")):
            for split in splits:
                heldout.extend(read_split(directory, split))
                key = f"{prefix}_{split}"
                qa_replay_hashes[key] = digest(directory / f"{split}.jsonl")
        blocked = {normalized(row["question"]) for row in heldout}
        if any(normalized(row["question"]) in blocked for row in training + qa_replay_rows):
            raise ValueError("QA replay or primary training overlaps heldout questions")
        if any(row["support"] for row in qa_replay_rows):
            raise ValueError("QA replay currently requires closed-book empty-support data")
        qa_replay_encoded = [encode_example(row, tokenizer, False, args) for row in qa_replay_rows]
        qa_replay_hashes["qa_replay_train"] = digest(args.qa_replay_data / "train.jsonl")
    dev_modes = (False,) if args.grounded_rate == 0 else (False, True)
    dev_examples = [encode_example(row, tokenizer, with_support, args)
                    for row in development[:args.dev_examples] for with_support in dev_modes]
    replay = load_corpus(args.replay_data, "train", args.max_data_bytes)
    validation = load_corpus(args.replay_data, "validation", args.max_data_bytes)
    fingerprint = lambda doc: hashlib.sha256(doc.numpy().tobytes()).digest()
    if {fingerprint(doc) for doc in replay} & {fingerprint(doc) for doc in validation}:
        raise ValueError("FineWeb replay split overlap")
    sampler = WindowSampler(replay, args.seq_length, args.seed)
    rng = random.Random(args.seed)
    question_sampler = (PairedEpochSampler([r['support'] for r in training], rng)
                        if args.qa_sampling == 'paired_epochs' else None)
    qa_replay_rng = random.Random(args.seed + 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    args.teacher_features = getattr(args, "teacher_features", None)
    args.distillation_weight = getattr(args, "distillation_weight", 0.0)
    if bool(args.teacher_features) != (args.distillation_weight > 0):
        raise ValueError("Teacher features require a positive distillation weight, and vice versa")
    projection, projection_optimizer, targets = None, None, None
    if args.teacher_features:
        from .distillation import load_targets

        targets, feature_hash = load_targets(args.teacher_features, training, model.text_tokenizer, args)
        # Keep projection initialization from changing the matched core training RNG trajectory.
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
            projection = nn.Linear(args.width, targets.size(-1)).to(device)
        projection_optimizer = torch.optim.AdamW(projection.parameters(), lr=args.lr)
    hashes = {"qa_train": digest(args.data / "train.jsonl"), "qa_development": digest(args.data / "development.jsonl"),
              **qa_replay_hashes,
              "initial_checkpoint": digest(args.init),
              **{name: digest(args.replay_data / name) for name in ("train.pt", "validation.pt", "tokenizer.json")}}
    if projection is not None:
        hashes["teacher_features"] = feature_hash
    if question_sampler is not None:
        hashes['qa_sampling'] = args.qa_sampling
    start, history = 0, []
    if args.resume:
        resumed = torch.load(args.resume, weights_only=True, map_location="cpu")
        if resumed.get("task") != "short_answer_qa" or "qa_rng" not in resumed:
            raise ValueError("Expected a resumable QA checkpoint")
        if resumed['config'].get('qa_sampling', 'iid') != args.qa_sampling:
            raise ValueError('Resume config differs for qa_sampling')
        if resumed["config"].get("distillation_weight", 0.0) != args.distillation_weight:
            raise ValueError("Resume config differs for distillation_weight")
        if resumed["config"].get("qa_weight", 1.0) != args.qa_weight:
            raise ValueError("Resume config differs for qa_weight")
        if resumed["config"].get("answer_start_weight", 1.0) != args.answer_start_weight:
            raise ValueError("Resume config differs for answer_start_weight")
        for name, default in (("rationale_task", False), ("rationale_weight", 0.0), ("max_rationale", 128)):
            if resumed["config"].get(name, default) != getattr(args, name):
                raise ValueError(f"Resume config differs for {name}")
        for name, default in (("qa_replay_data", None), ("qa_replay_weight", 0.0), ("qa_replay_batch_size", 4)):
            actual = str(getattr(args, name)) if name == "qa_replay_data" and args.qa_replay_data else getattr(args, name)
            if resumed["config"].get(name, default) != actual:
                raise ValueError(f"Resume config differs for {name}")
        for name in ("replay_batch_size", "replay_weight", "grounded_rate", "max_support", "max_question", "max_answer", "dev_examples", "attention_window", "attention_heads"):
            expected = (resumed["config"].get(name, attention_config(resumed)[name])
                        if name in ("attention_window", "attention_heads") else resumed["config"][name])
            if expected != getattr(args, name):
                raise ValueError(f"Resume config differs for {name}")
        start, history = restore_checkpoint(args.resume, model, optimizer, sampler, args, hashes, device)
        if projection is not None:
            projection.load_state_dict(resumed["distillation_projection"])
            projection_optimizer.load_state_dict(resumed["distillation_optimizer"])
        rng.setstate(resumed["qa_rng"])
        if question_sampler is not None:
            question_sampler.load_state_dict(resumed['qa_sampler'])
        if qa_replay_encoded is not None:
            qa_replay_rng.setstate(resumed["qa_replay_rng"])
        initial = resumed["initial_metrics"]
    else:
        initial = {"development_answer_loss": task_loss(model, dev_examples, args.batch_size, device)}
    args.output.mkdir(parents=True, exist_ok=True)
    def extra_state():
        extra = {"task": "short_answer_qa", "qa_rng": rng.getstate(), "initial_metrics": initial}
        if question_sampler is not None:
            extra['qa_sampler'] = question_sampler.state_dict()
        if qa_replay_encoded is not None:
            extra["qa_replay_rng"] = qa_replay_rng.getstate()
        if projection is not None:
            extra.update(distillation_projection=projection.state_dict(),
                         distillation_optimizer=projection_optimizer.state_dict())
        return extra

    started = time.monotonic()
    for step in range(start + 1, args.steps + 1):
        model.train()
        batch, indices = [], []
        for _ in range(args.batch_size):
            if question_sampler is None:
                index = rng.randrange(len(encoded))
                grounded = training[index]["support"] != "" and rng.random() < args.grounded_rate
            else:
                index, grounded = question_sampler.sample()
            batch.append(encoded[index][int(grounded)])
            indices.append((index, int(grounded)))
        optimizer.zero_grad(set_to_none=True)
        distill_loss = torch.zeros((), device=device)
        if projection is not None:
            from .distillation import feature_loss

            projection_optimizer.zero_grad(set_to_none=True)
            loss, context = supervised_loss(model, batch, device, return_context=True, start_weight=args.answer_start_weight)
            target = torch.stack([targets[index, mode] for index, mode in indices]).to(device)
            distill_loss = feature_loss(projection, context, target)
        else:
            loss = supervised_loss(model, batch, device, start_weight=args.answer_start_weight)
        (args.qa_weight * loss + args.distillation_weight * distill_loss).backward()
        rationale_loss = torch.zeros((), device=device)
        if rationales is not None:
            rationale_loss = supervised_loss(model, [rationales[index] for index, _ in indices], device)
            (args.rationale_weight * rationale_loss).backward()
        qa_replay_loss = torch.zeros((), device=device)
        if qa_replay_encoded is not None:
            replay_indices = [qa_replay_rng.randrange(len(qa_replay_encoded)) for _ in range(args.qa_replay_batch_size)]
            qa_replay_loss = supervised_loss(model, [qa_replay_encoded[i] for i in replay_indices], device)
            (args.qa_replay_weight * qa_replay_loss).backward()
        x, y = sampler.sample(args.replay_batch_size, device)
        replay_loss = nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten())
        (args.replay_weight * replay_loss).backward()
        if not torch.isfinite(loss + replay_loss + distill_loss + rationale_loss + qa_replay_loss):
            raise ValueError("Non-finite QA loss")
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if projection is not None:
            nn.utils.clip_grad_norm_(projection.parameters(), 1.0)
            projection_optimizer.step()
        if step == start + 1 or step % args.log_every == 0 or step == args.steps:
            record = {"step": step, "answer_loss": loss.item(), "replay_loss": replay_loss.item(),
                      "distillation_loss": distill_loss.item(),
                      "rationale_loss": rationale_loss.item(),
                      "qa_replay_loss": qa_replay_loss.item(),
                      "seconds": time.monotonic() - started}
            history.append(record)
            print(json.dumps(record), flush=True)
        if step % args.save_every == 0 or step == args.steps:
            extra = extra_state()
            save_checkpoint(args.output / "latest.pt", model, optimizer, sampler, args, step,
                            hashes, history, base["tokenizer_json"], extra)
    final = {"development_answer_loss": task_loss(model, dev_examples, args.batch_size, device)}
    save_checkpoint(args.output / "checkpoint.pt", model, optimizer, sampler, args, args.steps,
                    hashes, history, base["tokenizer_json"],
                    extra_state())
    report = {"initial": initial, "final": final, "resumed_from_step": start, "seconds": time.monotonic() - started,
              "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "func"},
              "data_sha256": hashes, "history": history,
              "dataset": json.loads((args.data / "metadata.json").read_text()).get("dataset", "unspecified QA"),
              "limitation": "Short-answer supervision with optional train-only explanation/representation objectives; no normal-commonsense claim; optional explicit evidence, not autonomous query observation"}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2), flush=True)


@torch.no_grad()
def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = load_core(args.checkpoint, device)
    if model.text_tokenizer is None:
        raise ValueError("QA evaluation requires a BPE tokenizer")
    rows = read_split(args.data, args.split)[:args.examples]
    evidence_rows = [row for row in rows if row["support"]]
    details = []
    permutations = {}
    rng = random.Random(42)
    for row in rows:
        order = list(range(1 + len(row["distractors"])))
        rng.shuffle(order)
        permutations[row["id"]] = order
    for mode in ("closed", "grounded", "shuffled"):
        eligible = rows if mode == "closed" else evidence_rows
        prefixes = []
        for index, row in enumerate(eligible):
            support = eligible[(index + 1) % len(eligible)]["support"] if mode == "shuffled" else None
            question_mode = getattr(args, "question_mode", "original")
            question = "" if question_mode == "blank" else eligible[(index + 1) % len(eligible)]["question"] if question_mode == "shuffled" else row["question"]
            prefix = prompt_tokens({**row, "question": question}, model.text_tokenizer, mode != "closed", args.max_support, args.max_question, support)
            prefixes.append(prefix)
        batch_size = getattr(args, "generation_batch_size", 1)
        answers = generate_answers(model, prefixes, args.max_answer, device, batch_size)
        for row, prefix, (predicted, stopped) in zip(eligible, prefixes, answers, strict=True):
            exact, f1 = answer_metrics(predicted, row)
            details.append({"id": row["id"], "mode": mode, "question": row["question"], "answer": row["answer"],
                            "prediction": predicted, "exact": exact,
                            "f1": f1, "stopped_at_eos": stopped})
            if "answers" in row:
                details[-1]["answers"] = answer_references(row)
            if args.multiple_choice:
                if not row["distractors"]:
                    raise ValueError("Multiple-choice evaluation requires actual distractors")
                options = [row["answer"]] + row["distractors"]
                order = permutations[row["id"]]
                endings = [model.text_tokenizer.encode(" " + options[i]).ids + [model.text_tokenizer.token_to_id("[EOS]")] for i in order]
                values = continuation_scores(model, [(prefix, endings, order.index(0))], device)[0]
                details[-1].update({"choice_label": order.index(0), "choice_prediction": values.argmax().item(),
                                    "choice_scores": values.tolist()})
    measurements = {}
    supported_ids = {row["id"] for row in evidence_rows}
    for mode in ("closed", "closed_supported", "grounded", "shuffled"):
        group = ([row for row in details if row["mode"] == "closed" and row["id"] in supported_ids]
                 if mode == "closed_supported" else [row for row in details if row["mode"] == mode])
        measurements[mode] = {"examples": len(group), "exact_match": sum(row["exact"] for row in group) / len(group),
                              "token_f1": sum(row["f1"] for row in group) / len(group),
                              "eos_stop_rate": sum(row["stopped_at_eos"] for row in group) / len(group)} if group else {"examples": 0}
        if args.multiple_choice and group:
            measurements[mode]["choice_accuracy"] = sum(row["choice_prediction"] == row["choice_label"] for row in group) / len(group)
    report = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": digest(args.checkpoint), "split": args.split,
              "metric_version": METRIC_VERSION,
              "data_sha256": digest(args.data / f"{args.split}.jsonl"), "measurements": measurements,
              "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "func"},
              "dataset": json.loads((args.data / "metadata.json").read_text()).get("dataset", "unspecified QA"),
              "question_mode": getattr(args, "question_mode", "original"),
              "limitation": "Bounded short-answer QA; optional evidence supplied explicitly; no validation label updates; EM/F1 use supplied reference aliases only, with no semantic judge",
              "details": details}
    if args.replay_data:
        checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        validate_tokenizer(args.replay_data, checkpoint)
        documents = load_corpus(args.replay_data, "validation", 128000000)
        sampler = WindowSampler(documents, 256, 43)
        losses = []
        for _ in range(20):
            x, y = sampler.sample(4, device)
            losses.append(nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten()).item())
        report["fineweb"] = {"token_loss": sum(losses) / len(losses), "seq_length": 256, "batch_size": 4,
                             "batches": 20, "window_seed": 43,
                             "validation_sha256": digest(args.replay_data / "validation.pt")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "details"}, indent=2), flush=True)


def paired_comparison(candidate, reference):
    if candidate.get("metric_version", "legacy-ascii-v1") != reference.get("metric_version", "legacy-ascii-v1"):
        raise ValueError("QA reports differ for metric_version")
    if candidate.get("question_mode", "original") != reference.get("question_mode", "original"):
        raise ValueError("QA reports differ for question_mode")
    for key in ("split", "data_sha256"):
        if candidate.get(key) != reference.get(key) or key not in candidate:
            raise ValueError(f"QA reports differ for {key}")
    for key in ("max_support", "max_question", "max_answer"):
        if candidate["config"].get(key) != reference["config"].get(key) or key not in candidate["config"]:
            raise ValueError(f"QA reports differ for {key}")

    def indexed(report):
        result = {}
        for row in report["details"]:
            key = (row["mode"], row["id"])
            if key in result:
                raise ValueError("Duplicate QA report row")
            if not isinstance(row["exact"], bool):
                raise ValueError("QA exact correctness must be boolean")
            result[key] = row
        return result

    left, right = indexed(candidate), indexed(reference)
    if not left or left.keys() != right.keys():
        raise ValueError("QA reports have different evaluated rows")
    for key, row in left.items():
        if (row["question"], row["answer"]) != (right[key]["question"], right[key]["answer"]):
            raise ValueError("QA report question or answer differs")
        if answer_references(row) != answer_references(right[key]):
            raise ValueError("QA report answer references differ")
    results = {}
    for mode in sorted({key[0] for key in left}):
        keys = [key for key in left if key[0] == mode]
        wins = sum(left[key]["exact"] and not right[key]["exact"] for key in keys)
        losses = sum(right[key]["exact"] and not left[key]["exact"] for key in keys)
        discordant = wins + losses
        p = min(1., 2 * sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1)) / 2 ** discordant)
        results[mode] = {"examples": len(keys), "candidate_exact_match": sum(left[k]["exact"] for k in keys) / len(keys),
                         "reference_exact_match": sum(right[k]["exact"] for k in keys) / len(keys),
                         "wins": wins, "losses": losses, "paired_exact_p": p}
    return results


def compare(args):
    candidate, reference = [json.loads(path.read_text()) for path in (args.candidate, args.reference)]
    result = {"candidate": str(args.candidate), "reference": str(args.reference),
              "report_sha256": {"candidate": digest(args.candidate), "reference": digest(args.reference)},
              "measurements": paired_comparison(candidate, reference),
              "limitation": "Exploratory paired exact correctness test; no multiple comparison correction; no causal attribution"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--archive", type=Path, default=Path("data/benchmarks/sciq.zip"))
    prep.add_argument("--output", type=Path, default=Path("data/sciq"))
    prep.add_argument("--seed", type=int, default=42)
    prep.set_defaults(func=prepare)
    training = sub.add_parser("train")
    training.add_argument("--init", type=Path, default=Path("runs/subword-4k/checkpoint.pt"))
    training.add_argument("--replay-data", type=Path, default=Path("data/fineweb-bpe"))
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--steps", type=int, default=4000)
    training.add_argument("--batch-size", type=int, default=8)
    training.add_argument("--replay-batch-size", type=int, default=4)
    training.add_argument("--seq-length", type=int, default=256)
    training.add_argument("--lr", type=float, default=0.0002)
    training.add_argument("--replay-weight", type=float, default=0.5)
    training.add_argument("--qa-weight", type=float, default=1.0, help="0 computes QA but applies only replay gradients for a matched control")
    training.add_argument("--answer-start-weight", type=float, default=1.0,
                          help="Primary QA first-target relative weight; normalize by total target weight; old QA replay stays uniform")
    training.add_argument("--qa-replay-data", type=Path, help="Train-only closed-book task replay, separately sampled")
    training.add_argument("--qa-replay-weight", type=float, default=0.0)
    training.add_argument("--qa-replay-batch-size", type=int, default=4)
    training.add_argument("--rationale-task", action="store_true", help="Compute a train-only question-to-explanation auxiliary task, including for a zero-weight control")
    training.add_argument("--rationale-weight", type=float, default=0.0)
    training.add_argument("--max-rationale", type=int, default=128)
    training.add_argument("--grounded-rate", type=float, default=0.5)
    training.add_argument('--qa-sampling', choices=('iid','paired_epochs'), default='iid',
                          help='Paired epochs cover each question twice per shuffled cycle; supported questions once per mode')
    training.add_argument("--dev-examples", type=int, default=256)
    training.add_argument("--log-every", type=int, default=250)
    training.add_argument("--save-every", type=int, default=1000)
    training.add_argument("--max-data-bytes", type=int, default=128000000)
    training.add_argument("--resume", type=Path)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    training.add_argument("--attention-window", type=int)
    training.add_argument("--attention-heads", type=int)
    training.add_argument("--teacher-features", type=Path)
    training.add_argument("--distillation-weight", type=float, default=0.0)
    training.set_defaults(func=train)
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("checkpoint", type=Path)
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.add_argument("--split", choices=("train", "development", "validation", "test"), default="validation")
    evaluation.add_argument("--examples", type=int, default=256)
    evaluation.add_argument("--replay-data", type=Path, help="Also evaluate fixed FineWeb validation windows")
    evaluation.add_argument("--multiple-choice", action="store_true", help="Also compare all supplied answer probabilities, including EOS")
    evaluation.add_argument("--question-mode", choices=("original", "blank", "shuffled"), default="original")
    evaluation.add_argument("--generation-batch-size", type=int, default=1,
                            help="Equal-length prompt batching; GPU roundoff may change greedy outputs near ties")
    evaluation.set_defaults(func=evaluate)
    comparison = sub.add_parser("compare")
    comparison.add_argument("candidate", type=Path)
    comparison.add_argument("reference", type=Path)
    comparison.add_argument("--output", type=Path, required=True)
    comparison.set_defaults(func=compare)
    for command in (training, evaluation):
        command.add_argument("--data", type=Path, default=Path("data/sciq"))
        command.add_argument("--max-support", type=int, default=256)
        command.add_argument("--max-question", type=int, default=96)
        command.add_argument("--max-answer", type=int, default=64 if command is training else 32)
    args = parser.parse_args()
    if not math.isfinite(getattr(args, "qa_weight", 1.0)) or getattr(args, "qa_weight", 1.0) < 0:
        parser.error("qa-weight must be finite and nonnegative")
    if not torch.isfinite(torch.tensor(getattr(args, "distillation_weight", 0.0))) or getattr(args, "distillation_weight", 0.0) < 0:
        parser.error("distillation-weight must be finite and nonnegative")
    for name in ("steps", "batch_size", "replay_batch_size", "seq_length", "lr", "dev_examples", "log_every", "save_every",
                 "max_data_bytes", "max_support", "max_question", "max_answer", "examples", "generation_batch_size"):
        if getattr(args, name, 1) <= 0:
            parser.error("Sizes, counts, and learning rate must be positive")
    if not 0 <= getattr(args, "grounded_rate", 0) <= 1 or getattr(args, "replay_weight", 0) < 0:
        parser.error("grounded-rate must be in [0, 1]; replay weight must be nonnegative")
    args.func(args)


if __name__ == "__main__":
    main()
