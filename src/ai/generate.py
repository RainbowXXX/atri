"""Inspect a language core's free continuation, with no external memories."""

import argparse
import json
from pathlib import Path

import torch

from .language import EOS, LSTMLanguageModel, attention_config
from .observer_language import ObserverLanguageModel


def load_core(path, device):
    # Training checkpoints also contain Adam moments and sampler/RNG state.
    # Stage those on CPU; only model parameters are needed on the target GPU.
    checkpoint = torch.load(path, weights_only=True, map_location='cpu')
    state = checkpoint["model"]
    if any(key.startswith("core.") for key in state):
        state = {key.removeprefix("core."): value for key, value in state.items() if key.startswith("core.")}
    vocab_size = checkpoint.get("vocab_size", 257)
    model = (ObserverLanguageModel(checkpoint["width"], checkpoint["layers"], checkpoint["capacity"], vocab_size, **attention_config(checkpoint))
             if "capacity" in checkpoint else LSTMLanguageModel(checkpoint["width"], checkpoint["layers"], vocab_size, **attention_config(checkpoint)))
    model.load_state_dict(state)
    model.text_tokenizer = None
    if "tokenizer_json" in checkpoint:
        from tokenizers import Tokenizer

        model.text_tokenizer = Tokenizer.from_str(checkpoint["tokenizer_json"])
    return model.to(device).eval()


@torch.no_grad()
def generate(model, prompt, length, device, temperature=0.0, seed=42):
    tokenizer = getattr(model, "text_tokenizer", None)
    tokens = torch.tensor([tokenizer.encode(prompt).ids if tokenizer else list(prompt.encode("utf-8"))], device=device)
    if not tokens.numel():
        raise ValueError("Prompt must not be empty")
    logits, state = model.advance(tokens)
    generator = torch.Generator(device=device).manual_seed(seed)
    output = []
    for _ in range(length):
        probabilities = logits[:, -1]
        next_token = (torch.multinomial((probabilities / temperature).softmax(-1), 1, generator=generator).item()
                      if temperature > 0 else probabilities.argmax(-1).item())
        if next_token == (tokenizer.token_to_id("[EOS]") if tokenizer else EOS):
            break
        output.append(next_token)
        logits, state = model.advance(torch.tensor([[next_token]], device=device), state)
    return tokenizer.decode(output) if tokenizer else bytes(output).decode("utf-8", errors="replace")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--prompt", action="append")
    parser.add_argument("--interactive", action="store_true",
                        help="Read prompts repeatedly from stdin; each prompt starts a fresh context")
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.length < 1 or args.temperature < 0:
        parser.error("length must be positive and temperature nonnegative")
    if args.interactive and args.prompt:
        parser.error("--interactive cannot be combined with --prompt")
    if not args.interactive and not args.prompt:
        parser.error("provide --prompt or use --interactive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = load_core(args.checkpoint, device)
    if args.interactive:
        print("LSTM continuation mode. Each prompt is independent; type /quit to exit.")
        while True:
            try:
                prompt = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if prompt.lower() in {"/quit", "/exit"}:
                break
            if not prompt:
                continue
            continuation = generate(model, prompt, args.length, device, args.temperature, args.seed)
            print(f"model> {continuation}")
        return
    assert args.prompt
    report = {"checkpoint": str(args.checkpoint), "memory_enabled": False,
              "temperature": args.temperature, "seed": args.seed,
              "samples": [{"prompt": prompt, "continuation": generate(model, prompt, args.length, device, args.temperature, args.seed)}
                          for prompt in args.prompt]}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
