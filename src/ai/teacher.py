"""Pinned local teacher evaluation and train-only semantic feature caches."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .qa import answer_f1, normalized, prompt_tokens, read_split
from .train_semantics import digest


REPOSITORY = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
WEIGHTS_SHA256 = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
SYSTEM = "Answer the question with only a short phrase. Do not explain or repeat the question."


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def provenance(path):
    metadata = (path / ".cache/huggingface/download/model.safetensors.metadata").read_text().splitlines()
    if metadata[0] != REVISION:
        raise ValueError("Expected the pinned teacher snapshot revision")
    hashes = {name: file_hash(path / name) for name in ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json")}
    if hashes["model.safetensors"] != WEIGHTS_SHA256 or hashes["model.safetensors"] != metadata[1].strip('"'):
        raise ValueError("Teacher weights differ from the snapshot content hash")
    return {"repository": REPOSITORY, "revision": REVISION, "files_sha256": hashes,
            "system_prompt": SYSTEM, "license": "Apache-2.0"}


def load_teacher(path, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                              dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
    return model.to(device).eval(), tokenizer


def teacher_inputs(tokenizer, texts, device):
    conversations = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}] for text in texts]
    return tokenizer.apply_chat_template(conversations, add_generation_prompt=True, tokenize=True,
                                         padding=True, return_dict=True, return_tensors="pt").to(device)


def visible_prompt(row, student_tokenizer, grounded, args):
    tokens = prompt_tokens(row, student_tokenizer, grounded, args.max_support, args.max_question)
    return student_tokenizer.decode(tokens)


@torch.no_grad()
def evaluate(args):
    from tokenizers import Tokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    teacher_info = provenance(args.teacher)
    model, tokenizer = load_teacher(args.teacher, device)
    student_tokenizer = Tokenizer.from_file(str(args.student_tokenizer))
    rows = read_split(args.data, "validation")[:args.examples]
    details = []
    for mode in ("closed", "grounded"):
        eligible = rows if mode == "closed" else [row for row in rows if row["support"]]
        for start in range(0, len(eligible), args.batch_size):
            batch = eligible[start:start + args.batch_size]
            texts = [visible_prompt(row, student_tokenizer, mode == "grounded", args) for row in batch]
            inputs = teacher_inputs(tokenizer, texts, device)
            output = model.generate(**inputs, max_new_tokens=args.max_answer, do_sample=False,
                                    pad_token_id=tokenizer.pad_token_id)
            predictions = tokenizer.batch_decode(output[:, inputs["input_ids"].size(1):], skip_special_tokens=True)
            for row, predicted in zip(batch, predictions, strict=True):
                details.append({"id": row["id"], "mode": mode, "question": row["question"], "answer": row["answer"],
                                "prediction": predicted, "exact": normalized(predicted) == normalized(row["answer"]),
                                "f1": answer_f1(predicted, row["answer"])})
    probes = ["What is the capital of France?", "At standard atmospheric pressure, at what temperature does pure water freeze in degrees Celsius?",
              "What should a thirsty person drink?", "Why does ice float on liquid water?"]
    inputs = teacher_inputs(tokenizer, ["Question: " + q + "\nAnswer:" for q in probes], device)
    output = model.generate(**inputs, max_new_tokens=args.max_answer, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    probes = [{"question": question, "prediction": answer} for question, answer in zip(probes,
              tokenizer.batch_decode(output[:, inputs["input_ids"].size(1):], skip_special_tokens=True), strict=True)]
    measurements = {}
    for mode in ("closed", "grounded"):
        group = [row for row in details if row["mode"] == mode]
        measurements[mode] = {"examples": len(group), "exact_match": sum(row["exact"] for row in group) / len(group),
                              "token_f1": sum(row["f1"] for row in group) / len(group)}
    report = {"teacher": teacher_info, "measurements": measurements, "probes": probes, "details": details,
              "validation_sha256": digest(args.data / "validation.jsonl"), "student_tokenizer_sha256": digest(args.student_tokenizer),
              "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "func"},
              "limitation": "Teacher diagnostic only; teacher pretraining contamination unknown; generated answers are not treated as verified training labels"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "details"}, indent=2), flush=True)


@torch.no_grad()
def cache(args):
    from tokenizers import Tokenizer

    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Teacher cache output must be empty")
    info = provenance(args.teacher)
    rows = read_split(args.data, "train")
    student_tokenizer = Tokenizer.from_file(str(args.student_tokenizer))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model, tokenizer = load_teacher(args.teacher, device)
    prefixes = [visible_prompt(row, student_tokenizer, grounded, args) for row in rows for grounded in (False, True)]
    vectors = []
    for start in range(0, len(prefixes), args.batch_size):
        inputs = teacher_inputs(tokenizer, prefixes[start:start + args.batch_size], device)
        result = model.base_model(**inputs, use_cache=False, return_dict=True)
        vectors.append(result.last_hidden_state[:, -1].float().cpu())
        if start % (args.batch_size * 100) == 0:
            print(json.dumps({"encoded_prefixes": start + inputs["input_ids"].size(0), "total": len(prefixes)}), flush=True)
    vectors = torch.cat(vectors).reshape(len(rows), 2, -1)
    mean = vectors.mean(0)
    std = vectors.std(0, unbiased=False).clamp_min(0.01)
    metadata = {"teacher": info, "split": "train", "rows": len(rows), "teacher_width": vectors.size(-1),
                "qa_train_sha256": digest(args.data / "train.jsonl"), "student_tokenizer_sha256": digest(args.student_tokenizer),
                "max_support": args.max_support, "max_question": args.max_question,
                "prompt": "Student-visible prefix only, before any answer; teacher chat template",
                "normalization": "Per-mode train-only mean/std, then unit-length vectors during training"}
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "features.pt"
    temporary = path.with_suffix(".tmp")
    torch.save({"vectors": vectors.half(), "mean": mean, "std": std, "ids": [row["id"] for row in rows],
                "prefix_sha256": [hashlib.sha256(text.encode()).hexdigest() for text in prefixes], "metadata": metadata}, temporary)
    temporary.replace(path)
    metadata["features_sha256"] = file_hash(path)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.add_argument("--examples", type=int, default=64)
    evaluation.add_argument("--max-answer", type=int, default=32)
    evaluation.set_defaults(func=evaluate)
    caching = sub.add_parser("cache")
    caching.add_argument("--output", type=Path, required=True)
    caching.set_defaults(func=cache)
    for command in (evaluation, caching):
        command.add_argument("--teacher", type=Path, default=Path("data/teachers/qwen05"))
        command.add_argument("--data", type=Path, default=Path("data/sciq"))
        command.add_argument("--student-tokenizer", type=Path, default=Path("data/fineweb-bpe/tokenizer.json"))
        command.add_argument("--batch-size", type=int, default=8)
        command.add_argument("--max-support", type=int, default=256)
        command.add_argument("--max-question", type=int, default=96)
    args = parser.parse_args()
    if min(args.batch_size, args.max_support, args.max_question, getattr(args, "examples", 1), getattr(args, "max_answer", 1)) <= 0:
        parser.error("Sizes must be positive")
    args.func(args)


if __name__ == "__main__":
    main()
