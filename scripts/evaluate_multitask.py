"""Fixed multi-task evaluation; run from the project root into a fresh directory."""

import argparse
from pathlib import Path
import subprocess
import sys

from evaluate_nq import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/multitask"))
    parser.add_argument("--base", type=Path, default=Path("runs/answer-start/checkpoint.pt"))
    parser.add_argument("--candidate", type=Path, default=Path("runs/multitask-candidate/checkpoint.pt"))
    parser.add_argument("--control", type=Path, default=Path("runs/multitask-control/checkpoint.pt"))
    args = parser.parse_args()
    root = args.output
    if root.exists() and any(root.iterdir()):
        raise ValueError("Choose a new, empty evaluation directory")
    checkpoints = {"base": args.base, "candidate": args.candidate, "control": args.control}
    subprocess.run([sys.executable, "scripts/evaluate_nq.py", "--skip-finalize", "--old-task-probes",
                    "--output", str(root), "--base", str(checkpoints["base"]),
                    "--candidate", str(checkpoints["candidate"]),
                    "--control", str(checkpoints["control"])], check=True)
    for label, checkpoint in checkpoints.items():
        run("ai.qa", "evaluate", checkpoint, "--data", "data/sciq", "--examples", 1000,
            "--generation-batch-size", 16, "--output", root / "sciq" / f"{label}.json")
    for suffix in ("original", "csqa-original"):
        run("ai.qa", "compare", root / f"candidate-{suffix}.json", root / f"control-{suffix}.json",
            "--output", root / f"comparison-{suffix}.json")
    run("ai.qa", "compare", root / "sciq/candidate.json", root / "sciq/control.json",
        "--output", root / "sciq/comparison.json")
    run("ai.multitask_audit", "--candidate", checkpoints["candidate"], "--control", checkpoints["control"],
        "--output", root / "training-audit.json")
    run("ai.qa_report_audit", "--reports", root, "--output", root / "score-audit.json")
    run("ai.story_audit", "--reports", root / "transfer", "--output", root / "transfer/generation-loss-audit.json")
    run("ai.story_comparison", "--directory", root / "transfer", "--output", root / "transfer/comparison.json")
    run("ai.hellaswag_report_audit", "--reports", root / "transfer",
        "--data", "data/benchmarks/hellaswag-shuffled-1024.jsonl", "--output", root / "transfer/hellaswag-audit.json")
    run("ai.subword", "online", checkpoints["candidate"], "--data", "data/fineweb-bpe",
        "--seq-length", 128, "--online-episodes", 20, "--output", root / "online-candidate.json")
    subprocess.run([sys.executable, "scripts/audit_multitask_scores.py", "--reports", str(root)], check=True)


if __name__ == "__main__":
    main()
