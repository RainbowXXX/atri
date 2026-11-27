"""Run the fixed NQ/transfer battery after both training jobs finish.

Run from the project root with uv run --no-sync python scripts/evaluate_nq.py.
Existing reports are refused to avoid mixing partial or historical evaluations.
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys


def run(*args):
    print("RUN", *args, flush=True)
    subprocess.run([sys.executable, "-m", *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", nargs="+", choices=("base", "candidate", "control"),
                        default=["base", "candidate", "control"])
    parser.add_argument("--skip-finalize", action="store_true", help="Only generate selected model reports")
    parser.add_argument("--output", type=Path, default=Path("results/nq-answer"))
    parser.add_argument("--candidate", type=Path, default=Path("runs/nq-answer/checkpoint.pt"))
    parser.add_argument("--base", type=Path, default=Path("runs/commonsense-answer/checkpoint.pt"))
    parser.add_argument("--training-contrast", choices=("qa", "rationale", "answer_start"), default="qa")
    parser.add_argument("--control", type=Path, default=Path("runs/nq-answer-control/checkpoint.pt"))
    parser.add_argument("--reuse-base-from", type=Path, help="Reuse input-hash-checked baseline reports")
    parser.add_argument("--old-task-probes", action="store_true", help="Also score old QA train/development")
    args = parser.parse_args()
    root = args.output
    transfer = root / "transfer"
    root.mkdir(parents=True, exist_ok=True)
    transfer.mkdir(exist_ok=True)
    checkpoints = {"base": args.base,
                   "candidate": args.candidate, "control": args.control}
    expected_destinations = []
    for label in args.labels:
        if args.old_task_probes:
            expected_destinations.extend(root / f"{label}-csqa-{split}.json" for split in ("train", "development"))
        if label == "base" and args.reuse_base_from:
            continue
        expected_destinations.extend(root / f"{label}-{suffix}.json" for suffix in
                                     ("original", "blank", "shuffled", "train", "development", "csqa-original", "csqa-blank", "csqa-shuffled"))
        expected_destinations.extend(transfer / f"story-{label}-{suffix}.json" for suffix in
                                     ("loss-stories", "loss-fineweb", "piqa-original", "piqa-blank", "piqa-shuffled", "hellaswag-original", "hellaswag-blank", "generation"))
    if any(path.exists() for path in expected_destinations):
        raise ValueError("Some requested reports already exist; choose a fresh output directory")
    if args.reuse_base_from:
        from ai.qa import METRIC_VERSION
        from ai.train_semantics import digest
        provenance = {}
        expected_files = [args.reuse_base_from / f"base-{suffix}.json" for suffix in
                          ("original", "blank", "shuffled", "train", "development", "csqa-original", "csqa-blank", "csqa-shuffled")]
        expected_files += [args.reuse_base_from / "transfer" / f"story-base-{suffix}.json" for suffix in
                           ("loss-stories", "loss-fineweb", "piqa-original", "piqa-blank", "piqa-shuffled", "hellaswag-original", "hellaswag-blank", "generation")]
        for path in expected_files:
            report = json.loads(path.read_text())
            if report.get("checkpoint_sha256", report.get("sha256", {}).get("checkpoint")) != digest(Path(checkpoints["base"])):
                raise ValueError("Baseline checkpoint changed")
            if "measurements" in report:
                if report.get("metric_version") != METRIC_VERSION:
                    raise ValueError("Baseline grading version changed")
                if report["data_sha256"] != digest(Path(report["config"]["data"]) / f"{report['split']}.jsonl"):
                    raise ValueError("Baseline QA data changed")
            if "sha256" in report:
                for name in ("validation.pt", "tokenizer.json"):
                    if name in report["sha256"] and digest(Path(report["data"]) / name) != report["sha256"][name]:
                        raise ValueError("Baseline corpus changed")
            if path.name.startswith("story-base-piqa-"):
                if report["sampling_metadata"]["sha256"] != digest(Path("data/benchmarks/piqa-shuffled-1024.jsonl")):
                    raise ValueError("Baseline PIQA benchmark changed")
            if path.name.startswith("story-base-hellaswag-"):
                if report["data_sha256"] != digest(Path("data/benchmarks/hellaswag-shuffled-1024.jsonl")):
                    raise ValueError("Baseline HellaSwag benchmark changed")
            destination = (transfer if path.parent.name == "transfer" else root) / path.name
            if destination.exists():
                raise ValueError("Baseline destination exists")
            shutil.copy2(path, destination)
            provenance[str(destination)] = {"source": str(path), "sha256": digest(path)}
        (root / "baseline-reused.json").write_text(json.dumps(provenance, indent=2) + "\n")
    for label, checkpoint in checkpoints.items():
        if args.old_task_probes and (label in args.labels or label == "base" and args.reuse_base_from):
            for split, count in (("train", 128), ("development", 256)):
                run("ai.qa", "evaluate", checkpoint, "--data", "data/commonsense-qa", "--split", split,
                    "--examples", count, "--multiple-choice", "--generation-batch-size", 16,
                    "--output", root / f"{label}-csqa-{split}.json")
        if label not in args.labels:
            continue
        if label == "base" and args.reuse_base_from:
            continue
        for mode in ("original", "blank", "shuffled"):
            destination = root / f"{label}-{mode}.json"
            if destination.exists():
                raise ValueError(f"Report already exists: {destination}")
            run("ai.qa", "evaluate", checkpoint, "--data", "data/nq-open", "--examples", 3610,
                "--max-answer", 64, "--generation-batch-size", 16, "--question-mode", mode, "--output", destination)
        for split, count in (("train", 128), ("development", 256)):
            run("ai.qa", "evaluate", checkpoint, "--data", "data/nq-open", "--split", split,
                "--examples", count, "--max-answer", 64, "--generation-batch-size", 16, "--output", root / f"{label}-{split}.json")
        for mode in ("original", "blank", "shuffled"):
            run("ai.qa", "evaluate", checkpoint, "--data", "data/commonsense-qa", "--examples", 1221,
                "--multiple-choice", "--generation-batch-size", 16, "--question-mode", mode, "--output", root / f"{label}-csqa-{mode}.json")
        run("ai.story_evaluation", checkpoint, "--label", label, "--output", transfer)
    if args.skip_finalize:
        return
    for suffix in ("original", "csqa-original"):
        run("ai.qa", "compare", root / f"candidate-{suffix}.json", root / f"control-{suffix}.json",
            "--output", root / f"comparison-{suffix}.json")
    run("ai.qa_training_audit", "--candidate", checkpoints["candidate"], "--control", checkpoints["control"],
        "--contrast", args.training_contrast, "--output", root / "training-audit.json")
    run("ai.qa_report_audit", "--reports", root, "--output", root / "score-audit.json")
    run("ai.story_audit", "--reports", transfer, "--output", transfer / "generation-loss-audit.json")
    run("ai.story_comparison", "--directory", transfer, "--output", transfer / "comparison.json")
    run("ai.subword", "online", checkpoints["candidate"], "--data", "data/fineweb-bpe",
        "--seq-length", 128, "--online-episodes", 20, "--output", root / "online-candidate.json")
    print("EVALUATIONS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
