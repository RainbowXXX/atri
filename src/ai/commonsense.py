"""Small hand-written diagnostic; not a standardized commonsense benchmark."""

import argparse
import json
from pathlib import Path

import torch
from .benchmark_commonsense import scores
from .generate import load_core


PAIRS = [
    ("Ice normally feels", " cold.", " hot."),
    ("A fish normally lives in", " water.", " fire."),
    ("People use their eyes to", " see.", " eat."),
    ("People use their ears to", " hear.", " walk."),
    ("Rain falling from clouds makes the ground", " wet.", " dry."),
    ("A bird uses its wings to", " fly.", " swim."),
    ("If a glass falls onto a hard floor it may", " break.", " grow."),
    ("Humans need air to", " breathe.", " freeze."),
    ("A refrigerator keeps food", " cold.", " hot."),
    ("The sun gives us light and", " heat.", " ice."),
    ("A person who has not slept feels", " tired.", " rested."),
    ("You can cut paper with", " scissors.", " pillows."),
    ("A plant needs water to", " grow.", " read."),
    ("A fire can burn", " wood.", " water."),
    ("Shoes are worn on your", " feet.", " ears."),
    ("A person drinks water when they are", " thirsty.", " asleep."),
]


@torch.no_grad()
def score(model, prompt, ending, device):
    return scores(model, prompt, ending.lstrip(), device, getattr(model, "text_tokenizer", None))[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_core(args.checkpoint, device)
    details = []
    for prompt, plausible, implausible in PAIRS:
        good, bad = score(model, prompt, plausible, device), score(model, prompt, implausible, device)
        details.append({"prompt": prompt, "plausible": plausible, "implausible": implausible,
                        "plausible_logprob_per_byte": good, "implausible_logprob_per_byte": bad,
                        "correct": good > bad})
    report = {"checkpoint": str(args.checkpoint), "accuracy": sum(d["correct"] for d in details) / len(details),
              "items": len(details), "details": details,
              "limitation": "Hand-authored diagnostic only, byte-normalized likelihood is length/frequency sensitive; no proof of normal commonsense."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "details"}, indent=2))


if __name__ == "__main__":
    main()
