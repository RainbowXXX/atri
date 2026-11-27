"""Evaluate native multitask seed checkpoints on local history-held-out items."""

import argparse
from pathlib import Path
import subprocess
import sys


def run(*args):
    print("RUN", *args, flush=True)
    subprocess.run([sys.executable, "-m", *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--candidate42", type=Path, default=Path("runs/multitask-native-candidate/checkpoint.pt"))
    parser.add_argument("--control42", type=Path, default=Path("runs/multitask-native-control/checkpoint.pt"))
    parser.add_argument("--base", type=Path, default=Path("runs/answer-start/checkpoint.pt"))
    parser.add_argument("--piqa", type=Path, default=Path("data/benchmarks/piqa-source-holdout-v2.jsonl"))
    parser.add_argument("--hellaswag", type=Path, default=Path("data/benchmarks/hellaswag-native-holdout-1024.jsonl"))
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Choose an empty output directory")
    checkpoints = {"base": args.base, "candidate42": args.candidate42, "control42": args.control42,
                   "candidate43": args.candidate, "control43": args.control}
    for name, path in checkpoints.items():
        for mode in ("original", "blank", "shuffled"):
            run("ai.benchmark_transfer", "evaluate", path, "--data", args.piqa,
                "--context-mode", mode, "--output", args.output / f"{name}-piqa-{mode}.json")
        for mode in ("original", "blank", "shuffled"):
            run("ai.benchmark_commonsense", "evaluate", path, "--data", args.hellaswag,
                "--examples", 1024, "--context-mode", mode,
                "--output", args.output / f"{name}-hellaswag-{mode}.json")
    for task in ("piqa", "hellaswag"):
        for seed in (42, 43):
            for mode in ("original", "blank", "shuffled"):
                run("ai.compare_commonsense", "--candidate", args.output / f"candidate{seed}-{task}-{mode}.json",
                    "--reference", args.output / f"control{seed}-{task}-{mode}.json",
                    "--output", args.output / f"comparison-seed{seed}-{task}-{mode}.json")
    run("ai.hellaswag_report_audit", "--data", args.hellaswag, "--reports", args.output,
        "--output", args.output / "hellaswag-score-audit.json", "--examples", 32)
    run("ai.piqa_report_audit", "--data", args.piqa, "--reports", args.output,
        "--output", args.output / "piqa-score-audit.json", "--examples", 32)
    print("HELD-OUT EVALUATION COMPLETE", flush=True)


if __name__ == "__main__":
    main()
