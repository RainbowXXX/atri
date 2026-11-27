"""Independently reload option-free QA generation and variable-choice scores."""

import argparse
import json
from pathlib import Path
import random

import torch

from .generate import load_core
from .qa import METRIC_VERSION, answer_metrics, answer_references, generate_answer, generate_answers, prompt_tokens, read_split
from .train_semantics import continuation_scores, digest


@torch.no_grad()
def audit(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    checks = {}
    for path in sorted(args.reports.glob("*.json")):
        report = json.loads(path.read_text())
        if "details" not in report or "measurements" not in report:
            continue
        if report.get("metric_version") != METRIC_VERSION:
            raise ValueError("QA metric version differs; reevaluate historical reports")
        checkpoint = Path(report["checkpoint"])
        config = report["config"]
        if report["question_mode"] not in ("original", "blank", "shuffled"):
            raise ValueError("Unknown question mode")
        data = Path(config["data"])
        if report["data_sha256"] != digest(data / f"{report['split']}.jsonl") or digest(checkpoint) != report["checkpoint_sha256"]:
            raise ValueError("QA report input hashes differ")
        rows = read_split(data, report["split"])[:config["examples"]]
        details = report["details"]
        if any(row["support"] for row in rows):
            raise ValueError("This audit covers option-free closed-book data only")
        if [(r["id"], r["question"], r["answer"]) for r in rows] != [(r["id"], r["question"], r["answer"]) for r in details]:
            raise ValueError("QA report identities/content differ")
        for source, expected in zip(rows, details, strict=True):
            if answer_references(source) != answer_references(expected):
                raise ValueError("QA reference aliases differ")
            exact, f1 = answer_metrics(expected["prediction"], source)
            if expected["mode"] != "closed" or expected["exact"] != exact:
                raise ValueError("QA exact label or mode differs")
            if abs(expected["f1"] - f1) > 1e-12:
                raise ValueError("QA F1 differs")
        actual = {"examples": len(rows), "exact_match": sum(r["exact"] for r in details) / len(rows),
                  "token_f1": sum(r["f1"] for r in details) / len(rows),
                  "eos_stop_rate": sum(r["stopped_at_eos"] for r in details) / len(rows)}
        if config["multiple_choice"]:
            actual["choice_accuracy"] = sum(r["choice_label"] == r["choice_prediction"] for r in details) / len(rows)
        if actual != report["measurements"]["closed"]:
            raise ValueError("QA summary differs")
        model = load_core(checkpoint, device)
        before = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        prefixes = []
        for index, row in enumerate(rows):
            mode = report["question_mode"]
            question = "" if mode == "blank" else rows[(index + 1) % len(rows)]["question"] if mode == "shuffled" else row["question"]
            prefixes.append(prompt_tokens({**row, "question": question}, model.text_tokenizer, False,
                                         config["max_support"], config["max_question"]))
        batched = generate_answers(model, prefixes, config["max_answer"], device,
                                   config.get("generation_batch_size", 1))
        for expected, actual_answer in zip(details, batched, strict=True):
            if actual_answer != (expected["prediction"], expected["stopped_at_eos"]):
                raise ValueError(f"Reloaded generation with recorded batching differs: {path.name}")
        rng = random.Random(42)
        orders = []
        # Match evaluator's shuffle, which differs from random.sample.
        for row in rows:
            order = list(range(1 + len(row["distractors"])))
            rng.shuffle(order)
            orders.append(order)
        indices = sorted({i * (len(rows) - 1) // max(1, args.examples - 1) for i in range(min(args.examples, len(rows)))})
        maximum = 0.
        singleton_differences = []
        for index in indices:
            row, expected = rows[index], details[index]
            mode = report["question_mode"]
            question = "" if mode == "blank" else rows[(index + 1) % len(rows)]["question"] if mode == "shuffled" else row["question"]
            prefix = prompt_tokens({**row, "question": question}, model.text_tokenizer, False, config["max_support"], config["max_question"])
            prediction, stopped = generate_answer(model, prefix, config["max_answer"], device)
            if (prediction, stopped) != (expected["prediction"], expected["stopped_at_eos"]):
                if config.get("generation_batch_size", 1) == 1:
                    raise ValueError(f"Reloaded single generation differs: {path.name} index={index}")
                singleton_differences.append({"index": index, "single_prediction": prediction,
                                             "single_stopped_at_eos": stopped,
                                             "batch_prediction": expected["prediction"],
                                             "batch_stopped_at_eos": expected["stopped_at_eos"],
                                             "single_metrics": answer_metrics(prediction, row),
                                             "batch_metrics": answer_metrics(expected["prediction"], row)})
            if config["multiple_choice"]:
                options = [row["answer"]] + row["distractors"]
                endings = [model.text_tokenizer.encode(" " + options[i]).ids + [model.text_tokenizer.token_to_id("[EOS]")] for i in orders[index]]
                values = continuation_scores(model, [(prefix, endings, orders[index].index(0))], device)[0]
                difference = (values.cpu() - torch.tensor(expected["choice_scores"])).abs().max().item()
                maximum = max(maximum, difference)
                if difference > 1e-5 or expected["choice_prediction"] != values.argmax().item() or expected["choice_label"] != orders[index].index(0):
                    raise ValueError("Reloaded choice scores differ")
        if any(not torch.equal(before[k], value.cpu()) for k, value in model.state_dict().items()):
            raise ValueError("Evaluation changed core parameters")
        checks[path.name] = {"report_sha256": digest(path), "checkpoint_sha256": digest(checkpoint),
                            "indices": indices, "identical_full_batch_answers": len(rows),
                            "identical_single_answers": len(indices) - len(singleton_differences),
                            "singleton_batch_differences": singleton_differences, "max_choice_score_delta": maximum,
                            "core_parameters_unchanged": True}
    if not checks:
        raise ValueError("No closed-book QA reports found")
    result = {"status": "passed", "checks": checks,
              "limitation": "All generation reloaded with recorded batching; spread subset also generated singly and choice scores reloaded. Batch-sensitive greedy outputs explicitly reported; scores are conditional on recorded batch size"}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=16)
    args = parser.parse_args()
    if args.examples < 1:
        parser.error("Positive reload count required")
    audit(args)


if __name__ == "__main__":
    main()
