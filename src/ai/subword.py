"""Train-only BPE vocabulary, bounded document caches, and LSTM pretraining."""

import argparse
import hashlib
import json
import math
import random
import shutil
import time
from pathlib import Path

import torch
from torch import nn

from .fineweb import WindowSampler, load_corpus, restore_checkpoint, save_checkpoint, validate_tokenizer
from .language import LSTMLanguageModel, attention_config
from .observer_language import SessionAdapter, consumed_update_loss


class ReplayWindowSampler(WindowSampler):
    """Choose the source per fixed-length window using one resumable RNG."""

    def __init__(self, documents, replay, length, seed, fraction):
        super().__init__(documents, length, seed)
        self.replay = WindowSampler(replay, length, seed).documents
        if not 0 < fraction < 1:
            raise ValueError("Replay fraction must be between zero and one")
        self.fraction = fraction
        self.replay_windows = 0
        self.primary_windows = 0

    def sample(self, batch_size, device):
        windows = []
        for _ in range(batch_size):
            use_replay = self.rng.random() < self.fraction
            documents = self.replay if use_replay else self.documents
            self.replay_windows += int(use_replay)
            self.primary_windows += int(not use_replay)
            doc = self.rng.choice(documents)
            start = self.rng.randrange(doc.numel() - self.length)
            windows.append(doc[start:start + self.length + 1])
        packed = torch.stack(windows).to(device)
        return packed[:, :-1], packed[:, 1:]


class DocumentSampler:
    """Sample document prefixes, preserving EOS and masking unused targets."""

    def __init__(self, documents, length, seed, eos, replay=None, fraction=0.25):
        self.documents = [d for d in documents if d.numel() >= 2]
        self.replay = [d for d in replay if d.numel() >= 2] if replay is not None else None
        if not self.documents or (self.replay is not None and not self.replay):
            raise ValueError("No usable document prefixes")
        if self.replay is not None and not 0 < fraction < 1:
            raise ValueError("Replay fraction must be between zero and one")
        self.length, self.eos, self.fraction = length, eos, fraction
        self.rng = random.Random(seed)
        self.counts = {"primary_documents": 0, "replay_documents": 0,
                       "primary_targets": 0, "replay_targets": 0, "padded_targets": 0}

    def sample(self, batch_size, device):
        x = torch.full((batch_size, self.length), self.eos, dtype=torch.long)
        y = torch.full_like(x, -100)
        for i in range(batch_size):
            use_replay = self.replay is not None and self.rng.random() < self.fraction
            doc = self.rng.choice(self.replay if use_replay else self.documents)
            count = min(self.length, doc.numel() - 1)
            x[i, :count], y[i, :count] = doc[:count], doc[1:count + 1]
            source = "replay" if use_replay else "primary"
            self.counts[f"{source}_documents"] += 1
            self.counts[f"{source}_targets"] += count
            self.counts["padded_targets"] += self.length - count
        return x.to(device), y.to(device)


def training_loss(model, x, y, reset_length=0):
    """A fragmented control discards state while consuming identical targets."""
    if not reset_length:
        return nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten())
    if reset_length < 1:
        raise ValueError("Reset length must be nonnegative")
    # Same weights for all fragments; one optimizer update per document batch.
    total = x.new_zeros((), dtype=torch.float32)
    for start in range(0, x.size(1), reset_length):
        targets = y[:, start:start + reset_length]
        if (targets != -100).any():
            logits = model(x[:, start:start + reset_length])
            total = total + nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="sum")
    return total / (y != -100).sum()


def scheduled_lr(step, base_lr, horizon=0, warmup=0, minimum=0.1):
    """Fixed-horizon warmup/cosine schedule, independent of interruption time."""
    if not horizon:
        return base_lr
    if not (1 <= step <= horizon and 0 <= warmup < horizon and 0 <= minimum <= 1):
        raise ValueError('Invalid learning-rate schedule')
    if warmup and step <= warmup:
        return base_lr * step / warmup
    progress = (step-warmup)/(horizon-warmup)
    return base_lr * (minimum + (1-minimum)*0.5*(1+math.cos(math.pi*progress)))


def texts(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)["text"]


def prepare(args):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("BPE output must be empty")
    train_path, val_path = args.data / "train.jsonl", args.data / "validation.jsonl"
    train_hashes = {hashlib.sha256(text.encode()).digest() for text in texts(train_path)}
    if any(hashlib.sha256(text.encode()).digest() in train_hashes for text in texts(val_path)):
        raise ValueError("Training and validation text overlap")
    reuse = getattr(args, "tokenizer", None)
    if reuse:
        tokenizer = Tokenizer.from_file(str(reuse))
        if tokenizer.token_to_id("[EOS]") is None:
            raise ValueError("Reused tokenizer must contain [EOS]")
    else:
        tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=args.vocab_size, min_frequency=2,
                                      special_tokens=["[EOS]", "[UNK]"],
                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
        tokenizer.train_from_iterator(texts(train_path), trainer=trainer)
    args.output.mkdir(parents=True, exist_ok=True)
    if reuse:
        shutil.copyfile(reuse, args.output / "tokenizer.json")
    else:
        tokenizer.save(str(args.output / "tokenizer.json"))
    metadata = {"vocab_size": tokenizer.get_vocab_size(), "eos": tokenizer.token_to_id("[EOS]"),
                "tokenizer_fit_split": "reused_frozen" if reuse else "train_only", "source_data": str(args.data),
                "reused_tokenizer": str(reuse) if reuse else None,
                "tokenizer_sha256": hashlib.sha256((args.output / "tokenizer.json").read_bytes()).hexdigest(),
                "source_sha256": {name: hashlib.sha256((args.data / name).read_bytes()).hexdigest()
                                  for name in ("train.jsonl", "validation.jsonl")}, "splits": {}}
    for split in ("train", "validation"):
        documents = []
        raw_bytes = 0
        for text in texts(args.data / f"{split}.jsonl"):
            raw_bytes += len(text.encode("utf-8"))
            if raw_bytes > args.max_input_bytes:
                raise ValueError("Input exceeds --max-input-bytes")
            tokens = tokenizer.encode(text).ids + [metadata["eos"]]
            documents.append(torch.tensor(tokens, dtype=torch.int32))
        torch.save(documents, args.output / f"{split}.pt")
        metadata["splits"][split] = {"documents": len(documents), "raw_bytes": raw_bytes,
                                     "tokens": sum(doc.numel() for doc in documents)}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)


@torch.no_grad()
def validation_loss(model, documents, args, device):
    sampler = WindowSampler(documents, args.seq_length, args.seed + 1)
    model.eval()
    losses = []
    for _ in range(args.eval_batches):
        x, y = sampler.sample(args.batch_size, device)
        logits = model(x)
        losses.append(nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten()).item())
    return sum(losses) / len(losses)


def online_loss(model, documents, args, device):
    eligible = [d for d in documents if d.numel() >= args.seq_length * 6 + 1]
    if not eligible:
        return {"status": "no sufficiently long validation documents"}
    rng = random.Random(args.seed + 2)
    baseline, adapted = [], []
    model.eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    for episode in range(args.online_episodes):
        doc = rng.choice(eligible)
        start = rng.randrange(doc.numel() - args.seq_length * 6)
        with torch.random.fork_rng():
            torch.manual_seed(args.seed + 1000 + episode)
            adapter = SessionAdapter(vocab_size=model.embedding.num_embeddings).to(device)
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.001)
        state = None
        for step in range(6):
            offset = start + step * args.seq_length
            tokens = doc[offset:offset + args.seq_length + 1].to(device)[None]
            x, y = tokens[:, :-1], tokens[:, 1:]
            with torch.no_grad():
                logits, state = model.advance(x, state)
                baseline.append(nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten()).item())
            # Score unseen continuation before updating with consumed tokens.
            loss = nn.functional.cross_entropy(adapter(logits).flatten(0, 1), y.flatten())
            adapted.append(loss.detach().item())
            optimizer.zero_grad(set_to_none=True)
            # The final next-token target belongs to the next, unconsumed
            # chunk. It is scored but cannot yet be used for online updating.
            update_loss = consumed_update_loss(adapter, logits, y)
            update_loss.backward()
            nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            optimizer.step()
    if any(not torch.equal(before[k], v) for k, v in model.state_dict().items()):
        raise AssertionError("Online evaluation changed shared language core")
    return {"base_loss": sum(baseline) / len(baseline), "online_loss": sum(adapted) / len(adapted),
            "episodes": args.online_episodes, "chunks_per_episode": 6,
            "shared_weights_unchanged": True, "note": "Scored before update; excludes unconsumed boundary target; adapter reset per episode"}


def train(args):
    if (args.output / "checkpoint.pt").exists():
        raise ValueError("Checkpoint exists; use a fresh output")
    metadata = json.loads((args.data / "metadata.json").read_text())
    tokenizer_json = (args.data / "tokenizer.json").read_text()
    training = [doc.long() for doc in torch.load(args.data / "train.pt", weights_only=True)]
    validation = [doc.long() for doc in torch.load(args.data / "validation.pt", weights_only=True)]
    if not training or not validation:
        raise ValueError("Empty training/validation cache")
    digest = lambda doc: hashlib.sha256(doc.numpy().tobytes()).digest()
    if {digest(d) for d in training} & {digest(d) for d in validation}:
        raise ValueError("Training/validation cache overlap")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    precision = getattr(args, 'precision', 'fp32')
    if precision not in ('fp32', 'bf16'):
        raise ValueError('Training precision must be fp32 or bf16')
    if precision == 'bf16' and (device.type != 'cuda' or not torch.cuda.is_bf16_supported(including_emulation=False)):
        raise ValueError('BF16 training requires a CUDA device supporting bfloat16')
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    args.init = getattr(args, "init", None)
    architecture = {"attention_window": 0, "attention_heads": 4}
    if args.init:
        initial = torch.load(args.init, weights_only=True, map_location="cpu")
        validate_tokenizer(args.data, initial)
        if (initial["width"], initial["layers"], initial["vocab_size"]) != (args.width, args.layers, metadata["vocab_size"]):
            raise ValueError("Initial checkpoint architecture differs from requested core")
        architecture = attention_config(initial)
    requested_ffn = getattr(args, "ffn_width", None)
    previous_ffn = architecture.get("ffn_width", 0)
    if requested_ffn is not None:
        if previous_ffn and requested_ffn != previous_ffn:
            raise ValueError("Cannot resize or remove an existing feed-forward branch")
        architecture["ffn_width"] = requested_ffn
    model = LSTMLanguageModel(args.width, args.layers, metadata["vocab_size"], **architecture).to(device)
    chrono_max = getattr(args, 'chrono_max', 0)
    if chrono_max:
        if args.init:
            raise ValueError('Timescale initialization requires a new core, not --init')
        model.initialize_timescales(chrono_max)
    if args.init:
        if model.ffn_width and not previous_ffn:
            incompatible = model.load_state_dict(initial["model"], strict=False)
            expected = {name for name in model.state_dict() if name.startswith("feed_forward.")}
            if set(incompatible.missing_keys) != expected or incompatible.unexpected_keys:
                raise ValueError("Unexpected feed-forward migration state")
        else:
            model.load_state_dict(initial["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    replay_data = getattr(args, "replay_data", None)
    replay_fraction = getattr(args, "replay_fraction", 0.25)
    sample_mode = getattr(args, "sample_mode", "windows")
    reset_length = getattr(args, "reset_length", 0)
    if sample_mode not in ("windows", "documents") or reset_length < 0:
        raise ValueError("Invalid sample mode or reset length")
    sampler = (WindowSampler(training, args.seq_length, args.seed) if sample_mode == "windows"
               else DocumentSampler(training, args.seq_length, args.seed, metadata["eos"]))
    replay = None
    data_hashes = {name: hashlib.sha256((args.data / name).read_bytes()).hexdigest()
                   for name in ("train.pt", "validation.pt", "tokenizer.json")}
    horizon = getattr(args, 'schedule_steps', 0)
    warmup = getattr(args, 'warmup_steps', 0)
    minimum = getattr(args, 'min_lr_ratio', 0.1)
    eval_every = getattr(args, 'eval_every', 0)
    if horizon:
        scheduled_lr(args.steps, args.lr, horizon, warmup, minimum)
        data_hashes['lr_schedule'] = json.dumps([horizon, warmup, minimum])
    elif warmup:
        raise ValueError('Warmup requires a fixed schedule horizon')
    if eval_every < 0:
        raise ValueError('Evaluation interval must be nonnegative')
    # Nondefault initialization is part of strict resume provenance. Keep
    # default manifests compatible with earlier checkpoints.
    if chrono_max:
        data_hashes['chrono_max'] = str(chrono_max)
    if precision != 'fp32':
        # Keep historical FP32 manifests compatible while refusing a silent
        # precision change across resume. Parameters/Adam states remain FP32.
        data_hashes['training_precision'] = precision
    if replay_data:
        if (replay_data / "tokenizer.json").read_text() != tokenizer_json:
            raise ValueError("Replay tokenizer differs from primary tokenizer")
        replay = load_corpus(replay_data, "train", 256000000)
        replay_validation = load_corpus(replay_data, "validation", 256000000)
        if ({digest(d) for d in training + replay} &
                {digest(d) for d in validation + replay_validation}):
            raise ValueError("Primary/replay training and validation overlap")
        sampler = (ReplayWindowSampler(training, replay, args.seq_length, args.seed, replay_fraction)
                   if sample_mode == "windows" else
                   DocumentSampler(training, args.seq_length, args.seed, metadata["eos"], replay, replay_fraction))
        for name in ("train.pt", "validation.pt", "tokenizer.json"):
            data_hashes[f"replay/{name}"] = hashlib.sha256((replay_data / name).read_bytes()).hexdigest()
        # Ratio is part of strict resume provenance, even if data are identical.
        data_hashes["replay_fraction"] = str(replay_fraction)
    if sample_mode != "windows" or reset_length:
        data_hashes["sample_mode"] = sample_mode
        data_hashes["reset_length"] = str(reset_length)
    if args.init:
        with args.init.open("rb") as handle:
            data_hashes["initial_checkpoint"] = hashlib.file_digest(handle, "sha256").hexdigest()
    start_step, history = (restore_checkpoint(args.resume, model, optimizer, sampler, args, data_hashes, device)
                           if args.resume else (0, []))
    if sample_mode == "documents" and args.resume:
        sampler.counts = torch.load(args.resume, weights_only=True, map_location="cpu")["document_counts"]
    elif replay_data and args.resume:
        saved = torch.load(args.resume, weights_only=True, map_location="cpu")["source_windows"]
        sampler.primary_windows, sampler.replay_windows = saved["primary"], saved["replay"]

    def source_state():
        if sample_mode == "documents":
            return {"document_counts": sampler.counts}
        return {"source_windows": {"primary": sampler.primary_windows, "replay": sampler.replay_windows}} if replay_data else None

    initial_targets = (sampler.counts["primary_targets"] + sampler.counts["replay_targets"]
                       if sample_mode == "documents" else start_step * args.batch_size * args.seq_length)
    initial_loss = validation_loss(model, validation, args, device)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    model.train()
    for step in range(start_step + 1, args.steps + 1):
        rate = scheduled_lr(step, args.lr, horizon, warmup, minimum)
        for group in optimizer.param_groups:
            group['lr'] = rate
        x, y = sampler.sample(args.batch_size, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=precision == 'bf16'):
            loss = training_loss(model, x, y, reset_length)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % args.log_every == 0 or step == args.steps:
            record = {"step": step, "loss": loss.item(), "lr": rate}
            if eval_every and step % eval_every == 0:
                record['validation_token_loss'] = validation_loss(model, validation, args, device)
                model.train()
            history.append(record)
            print(json.dumps(record), flush=True)
        if step % args.save_every == 0:
            save_checkpoint(args.output / "latest.pt", model, optimizer, sampler, args, step,
                            data_hashes, history, tokenizer_json, extra_state=source_state())
    final_loss = validation_loss(model, validation, args, device)
    save_checkpoint(args.output / "checkpoint.pt", model, optimizer, sampler, args, args.steps,
                    data_hashes, history, tokenizer_json, extra_state=source_state())
    report = {"config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "func"},
              "parameters": sum(p.numel() for p in model.parameters()), "data": metadata,
              "initial_token_loss": initial_loss, "validation_token_loss": final_loss,
              "token_perplexity": math.exp(min(final_loss, 30)), "resumed_from_step": start_step,
              "trained_tokens": (sampler.counts["primary_targets"] + sampler.counts["replay_targets"]
                                 if sample_mode == "documents" else args.steps * args.batch_size * args.seq_length),
              "padded_training_positions": args.steps * args.batch_size * args.seq_length,
              "tokens_this_run": (sampler.counts["primary_targets"] + sampler.counts["replay_targets"] - initial_targets
                                  if sample_mode == "documents" else (args.steps - start_step) * args.batch_size * args.seq_length),
              "seconds": time.monotonic() - started, "history": history,
              "source_windows": (source_state()["source_windows"] if replay_data else {"primary": args.steps * args.batch_size, "replay": 0}) if sample_mode == "windows" else None,
              "document_counts": sampler.counts if sample_mode == "documents" else None,
              "online": online_loss(model, validation, args, device),
              "limitation": "BPE LSTM language core only; observer/pointer checkpoints are not migrated automatically"}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2), flush=True)


def evaluate_online(args):
    from .generate import load_core

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    validate_tokenizer(args.data, checkpoint)
    model = load_core(args.checkpoint, device)
    validation = [doc.long() for doc in torch.load(args.data / "validation.pt", weights_only=True)]
    result = {"checkpoint": str(args.checkpoint), "data": str(args.data), "seed": args.seed,
              "seq_length": args.seq_length, "online": online_loss(model, validation, args, device),
              "validation_sha256": hashlib.sha256((args.data / "validation.pt").read_bytes()).hexdigest()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def evaluate_corpus(args):
    from .generate import load_core

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    validate_tokenizer(args.data, checkpoint)
    model = load_core(args.checkpoint, device)
    documents = load_corpus(args.data, "validation", args.max_data_bytes)
    loss = validation_loss(model, documents, args, device)
    paths = {"checkpoint": args.checkpoint, "validation.pt": args.data / "validation.pt",
             "tokenizer.json": args.data / "tokenizer.json"}
    hashes = {}
    for name, path in paths.items():
        with path.open("rb") as handle:
            hashes[name] = hashlib.file_digest(handle, "sha256").hexdigest()
    result = {"token_loss": loss, "token_perplexity": math.exp(min(loss, 30)),
              "checkpoint": str(args.checkpoint), "data": str(args.data), "sha256": hashes,
              "seq_length": args.seq_length, "batch_size": args.batch_size,
              "batches": args.eval_batches, "window_seed": args.seed + 1,
              "limitation": "Fixed document-uniform validation windows; not a commonsense metric"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--data", type=Path, default=Path("data/fineweb-20k"))
    prep.add_argument("--output", type=Path, default=Path("data/fineweb-bpe"))
    prep.add_argument("--vocab-size", type=int, default=4096)
    prep.add_argument("--max-input-bytes", type=int, default=64000000)
    prep.add_argument("--tokenizer", type=Path, help="Encode with an existing frozen vocabulary for continued pretraining")
    prep.set_defaults(func=prepare)
    training = sub.add_parser("train")
    training.add_argument("--data", type=Path, default=Path("data/fineweb-bpe"))
    training.add_argument("--output", type=Path, default=Path("runs/subword-first"))
    training.add_argument("--steps", type=int, default=4000)
    training.add_argument("--batch-size", type=int, default=8)
    training.add_argument("--seq-length", type=int, default=256)
    training.add_argument("--width", type=int, default=384)
    training.add_argument("--layers", type=int, default=4)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--lr", type=float, default=0.001)
    training.add_argument('--precision', choices=('fp32', 'bf16'), default='fp32',
                          help='BF16 CUDA autocast for training; master weights/optimizer and validation remain FP32')
    training.add_argument('--schedule-steps', type=int, default=0,
                          help='Fixed cosine horizon, retained across resume; 0 keeps constant LR')
    training.add_argument('--warmup-steps', type=int, default=0)
    training.add_argument('--min-lr-ratio', type=float, default=0.1)
    training.add_argument('--eval-every', type=int, default=0,
                          help='Evaluate fixed validation windows at logged steps divisible by N; 0 disables')
    training.add_argument("--eval-batches", type=int, default=20)
    training.add_argument("--online-episodes", type=int, default=20)
    training.add_argument("--log-every", type=int, default=500)
    training.add_argument("--save-every", type=int, default=1000)
    training.add_argument("--resume", type=Path)
    training.add_argument("--init", type=Path, help="Start a new pretraining stage from a matching language core")
    training.add_argument("--ffn-width", type=int, help="Add zero-output SwiGLU after each LSTM layer; omitted inherits checkpoint, 0 disables for new cores")
    training.add_argument('--chrono-max', type=int, default=0,
                          help='New cores only: log-spaced nominal gate time constants 2..N; 0 uses PyTorch defaults')
    training.add_argument("--replay-data", type=Path, help="Frozen-tokenizer corpus sampled per window alongside primary data")
    training.add_argument("--replay-fraction", type=float, default=0.25)
    training.add_argument("--sample-mode", choices=("windows", "documents"), default="windows")
    training.add_argument("--reset-length", type=int, default=0, help="Control: discard recurrent/attention state every N training tokens; 0 keeps full context")
    training.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    training.set_defaults(func=train)
    online = sub.add_parser("online")
    online.add_argument("checkpoint", type=Path)
    online.add_argument("--data", type=Path, default=Path("data/fineweb-bpe"))
    online.add_argument("--output", type=Path, required=True)
    online.add_argument("--seq-length", type=int, default=256)
    online.add_argument("--online-episodes", type=int, default=50)
    online.add_argument("--seed", type=int, default=42)
    online.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    online.set_defaults(func=evaluate_online)
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("checkpoint", type=Path)
    evaluation.add_argument("--data", type=Path, default=Path("data/fineweb-bpe"))
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.add_argument("--seq-length", type=int, default=256)
    evaluation.add_argument("--batch-size", type=int, default=8)
    evaluation.add_argument("--eval-batches", type=int, default=20)
    evaluation.add_argument("--max-data-bytes", type=int, default=256000000)
    evaluation.add_argument("--seed", type=int, default=42)
    evaluation.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    evaluation.set_defaults(func=evaluate_corpus)
    args = parser.parse_args()
    for name in ("steps", "batch_size", "seq_length", "width", "layers", "lr", "eval_batches",
                 "online_episodes", "log_every", "save_every", "vocab_size", "max_input_bytes", "max_data_bytes"):
        if getattr(args, name, 1) <= 0:
            parser.error("Numeric settings must be positive")
    if getattr(args, "vocab_size", 258) < 258:
        parser.error("Byte-level BPE requires vocab-size >= 258")
    if getattr(args, "seq_length", 2) < 2:
        parser.error("Online adaptation requires seq-length >= 2")
    if getattr(args, 'chrono_max', 0) not in (0,) and getattr(args, 'chrono_max') < 2:
        parser.error('--chrono-max must be 0 or >= 2')
    args.func(args)


if __name__ == "__main__":
    main()
