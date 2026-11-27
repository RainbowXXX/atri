"""Reload a bounded observer and audit real encoding calls and cache equivalence."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace

import torch

from ai.fineweb import load_corpus, validate_tokenizer
from ai.language import attention_config
from ai.observer_language import ObserverLanguageModel
from ai.train_observer import episodes, new_archive


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=16)
    parser.add_argument('--chunks', type=int, default=24)
    parser.add_argument('--seed', type=int, default=31415)
    args = parser.parse_args()
    if min(args.episodes, args.chunks) < 1:
        parser.error('episodes and chunks must be positive')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(2)
    saved = torch.load(args.checkpoint, map_location=device, weights_only=True)
    validate_tokenizer(args.data, saved)
    config = SimpleNamespace(**saved['config'])
    if config.cache_capacity < 1:
        raise ValueError('Expected a bounded observer checkpoint')
    model = ObserverLanguageModel(saved['width'], saved['layers'], saved['capacity'],
                                  saved['vocab_size'], **attention_config(saved)).to(device).eval()
    model.load_state_dict(saved['model'])
    initial = torch.load(Path(config.init), map_location=device, weights_only=True)
    assert all(torch.equal(value, saved['model'][name]) for name, value in initial['model'].items())
    documents = load_corpus(args.data, 'validation', 128000000)
    rng = random.Random(args.seed + 100)
    trace, encoded_tokens, baseline_tokens = [], 0, 0
    with torch.no_grad():
        for episode in range(args.episodes):
            cached = new_archive(model, config)
            uncached = new_archive(model, SimpleNamespace(**(vars(config) | {'eviction': 'no_cache'})))
            states = [None, None]
            for step, (x, _) in enumerate(episodes(documents, rng, config.length, args.chunks, device)):
                outputs, observations = [], []
                for index, source in enumerate((cached, uncached)):
                    assert len(source.chunks) == step  # only previously consumed inputs
                    calls = []
                    hook = model.embedding.register_forward_hook(
                        lambda module, inputs, output: calls.append(inputs[0].numel()))
                    try:
                        logits, states[index], observation = model.step(x, source, states[index])
                    finally:
                        hook.remove()
                    assert sum(calls) == x.numel() + observation.external_tokens
                    assert all(len(row) <= config.cache_capacity for row in source.cache)
                    assert all(chunk.device.type == 'cpu' for chunk in source.chunks)
                    outputs.append(logits)
                    observations.append(observation)
                assert torch.equal(outputs[0], outputs[1])
                for a, b in zip(states[0], states[1], strict=True):
                    assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
                for name in ('attention', 'detail', 'retained'):
                    assert torch.equal(getattr(observations[0], name), getattr(observations[1], name))
                encoded_tokens += observations[0].external_tokens
                baseline_tokens += observations[1].external_tokens
                trace.append({'episode': episode, 'step': step,
                              'selected': observations[0].attention.nonzero().tolist(),
                              'fine': bool(observations[0].detail.item() >= .5),
                              'cached_tokens': observations[0].external_tokens,
                              'uncached_tokens': observations[1].external_tokens,
                              'residents': [sorted(row) for row in cached.cache]})
                for source in (cached, uncached):
                    source.append(x)
    assert all(torch.equal(value, saved['model'][name]) for name, value in model.state_dict().items())
    report = {'status': 'passed', 'checkpoint_sha256': digest(args.checkpoint),
              'frozen_core_matches_initialization': True, 'shared_weights_unchanged': True,
              'full_logits_states_and_selection_match_uncached': True,
              'payload_encoding_counts_verified_by_embedding_hooks': True,
              'published_chunks_exclude_current_input': True, 'raw_payloads_on_cpu': True,
              'cache_capacity': config.cache_capacity, 'episodes': args.episodes,
              'chunks': args.chunks, 'seed': args.seed, 'checked_steps': len(trace),
              'encoded_payload_tokens': encoded_tokens, 'uncached_payload_tokens': baseline_tokens,
              'trace_sha256': hashlib.sha256(json.dumps(trace, sort_keys=True).encode()).hexdigest(),
              'data_sha256': {name: digest(args.data / name) for name in
                              ('train.pt', 'validation.pt', 'tokenizer.json')},
              'limitation': 'Functional causal/cache audit; not a commonsense or precision-utility benchmark'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
