"""Validated train-only feature targets; no teacher dependency at inference."""

import hashlib
import json

import torch
from torch import nn

from .qa import prompt_tokens
from .train_semantics import digest


def load_targets(path, rows, tokenizer, args):
    metadata = json.loads((path / "metadata.json").read_text())
    if digest(path / "features.pt") != metadata["features_sha256"]:
        raise ValueError("Teacher feature cache hash mismatch")
    cache = torch.load(path / "features.pt", weights_only=True, map_location="cpu")
    expected = {"split": "train", "qa_train_sha256": digest(args.data / "train.jsonl"),
                "student_tokenizer_sha256": digest(args.replay_data / "tokenizer.json"),
                "max_support": args.max_support, "max_question": args.max_question}
    for key, value in expected.items():
        if metadata.get(key) != value or cache["metadata"].get(key) != value:
            raise ValueError(f"Teacher cache differs for {key}")
    if cache["ids"] != [row["id"] for row in rows]:
        raise ValueError("Teacher cache row order differs")
    prefixes = [hashlib.sha256(tokenizer.decode(prompt_tokens(row, tokenizer, mode,
                args.max_support, args.max_question)).encode()).hexdigest()
                for row in rows for mode in (False, True)]
    if prefixes != cache["prefix_sha256"]:
        raise ValueError("Teacher cache prefix differs")
    vectors, mean, std = cache["vectors"].float(), cache["mean"], cache["std"]
    if vectors.shape != (len(rows), 2, metadata["teacher_width"]) or mean.shape != vectors.shape[1:] or std.shape != mean.shape:
        raise ValueError("Teacher cache dimensions differ")
    if not all(torch.isfinite(tensor).all() for tensor in (vectors, mean, std)) or not (std > 0).all():
        raise ValueError("Invalid teacher features")
    targets = nn.functional.normalize((vectors - mean) / std, dim=-1)
    return targets, metadata["features_sha256"]


def feature_loss(projection, context, targets):
    return (1 - nn.functional.cosine_similarity(projection(context), targets, dim=-1)).mean()
