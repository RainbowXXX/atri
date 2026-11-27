"""Reload SciQ generations and a spread subset of PIQA scores."""

import argparse
import json
from pathlib import Path

import torch

from ai.generate import load_core
from ai.qa import answer_metrics, generate_answers, prompt_tokens, read_split
from ai.train_semantics import continuation_scores, digest, encode_rows, read_rows


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("results/multitask"))
    args = parser.parse_args()
    output = args.reports / "additional-score-audit.json"
    if output.exists():
        raise ValueError("Audit output already exists")
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checks = {}
    for label in ("base", "candidate", "control"):
        path = args.reports / "sciq" / f"{label}.json"
        report = json.loads(path.read_text())
        cfg = report["config"]
        checkpoint = Path(report["checkpoint"])
        data = Path(cfg["data"])
        if digest(checkpoint) != report["checkpoint_sha256"] or digest(data / f"{report['split']}.jsonl") != report["data_sha256"]:
            raise ValueError("SciQ input hash mismatch")
        model = load_core(checkpoint, device)
        rows = read_split(data, report["split"])[:cfg["examples"]]
        evidence = [row for row in rows if row["support"]]
        summaries, checked = {}, 0
        for mode in ("closed", "grounded", "shuffled"):
            selected = rows if mode == "closed" else evidence
            expected = [row for row in report["details"] if row["mode"] == mode]
            if [(r["id"], r["question"], r["answer"]) for r in selected] != [(r["id"], r["question"], r["answer"]) for r in expected]:
                raise ValueError("SciQ identities differ")
            prefixes = [prompt_tokens(row, model.text_tokenizer, mode != "closed", cfg["max_support"],
                                      cfg["max_question"], selected[(i + 1) % len(selected)]["support"]
                                      if mode == "shuffled" else None) for i, row in enumerate(selected)]
            actual = generate_answers(model, prefixes, cfg["max_answer"], device, cfg["generation_batch_size"])
            for source, saved, (prediction, stopped) in zip(selected, expected, actual, strict=True):
                exact, f1 = answer_metrics(prediction, source)
                if (prediction, stopped, exact, f1) != (saved["prediction"], saved["stopped_at_eos"], saved["exact"], saved["f1"]):
                    raise ValueError("SciQ regenerated answer/metric differs")
            summaries[mode] = {"examples": len(expected),
                               "exact_match": sum(r["exact"] for r in expected) / len(expected),
                               "token_f1": sum(r["f1"] for r in expected) / len(expected),
                               "eos_stop_rate": sum(r["stopped_at_eos"] for r in expected) / len(expected)}
            if summaries[mode] != report["measurements"][mode]:
                raise ValueError("SciQ summary differs")
            checked += len(expected)
        checks[str(path)] = {"report_sha256": digest(path), "reloaded_answers": checked}
        piqa_data = Path("data/benchmarks/piqa-shuffled-1024.jsonl")
        piqa = read_rows(piqa_data)
        for mode in ("original", "blank", "shuffled"):
            path = args.reports / "transfer" / f"story-{label}-piqa-{mode}.json"
            report = json.loads(path.read_text())
            if report["checkpoint_sha256"] != digest(checkpoint) or report["sampling_metadata"]["sha256"] != digest(piqa_data):
                raise ValueError("PIQA input hash mismatch")
            details = report["details"]
            if [(r["ind"], r["label"]) for r in piqa] != [(r["ind"], r["label"]) for r in details]:
                raise ValueError("PIQA identities differ")
            for metric, key in (("accuracy", "prediction"), ("accuracy_token_normalized", "token_normalized_prediction"),
                                ("accuracy_byte_normalized", "byte_normalized_prediction"), ("accuracy_pmi", "pmi_prediction")):
                if report[metric] != sum(r[key] == r["label"] for r in details) / len(details):
                    raise ValueError("PIQA summary differs")
            indices = [i * (len(piqa) - 1) // 31 for i in range(32)]
            selected = [{**row, "ctx": "\n" if mode == "blank" else piqa[(i + 1) % len(piqa)]["ctx"]
                         if mode == "shuffled" else row["ctx"]} for i, row in enumerate(piqa)]
            encoded, _ = encode_rows(selected, model.text_tokenizer, 1_000_000, 1_000_000)
            # Preserve the original neighbouring rows and padding shapes.
            batches = {i // 4 * 4 for i in indices}
            values = {start: continuation_scores(model, encoded[start:start + 4], device).cpu()
                      for start in sorted(batches)}
            scores = torch.stack([values[i // 4 * 4][i % 4] for i in indices])
            expected = torch.tensor([details[i]["token_scores"] for i in indices])
            delta = (scores - expected).abs().max().item()
            if delta > 1e-5 or not torch.equal(scores.argmax(-1), expected.argmax(-1)):
                raise ValueError("PIQA scores differ")
            checks[str(path)] = {"report_sha256": digest(path), "indices": indices, "max_score_delta": delta}
    output.write_text(json.dumps({"status": "passed", "checks": checks,
                                "limitations": "SciQ fully regenerated with recorded batch size; PIQA conditional token scores only reloaded for 32 spread rows per report."}, indent=2) + "\n")
    print("Additional score audit passed", flush=True)


if __name__ == "__main__":
    main()
