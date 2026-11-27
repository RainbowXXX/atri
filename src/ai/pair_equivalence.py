"""Recurrent token-alignment question comparator; separate from evidence retrieval."""

import argparse
import copy
import json
from pathlib import Path
import random

import torch
from torch import nn

from .equivalence_query import encode, identity, load_scope_query
from .equivalence_holdout import metrics
from .semantic_observer import device_for
from .train_semantics import digest


class PairEquivalence(nn.Module):
    def __init__(self, query, hidden=64):
        super().__init__()
        self.hidden = hidden
        self.embedding = copy.deepcopy(query.embedding).requires_grad_(False)
        self.projection = copy.deepcopy(query.projection)
        self.encoder = copy.deepcopy(query.encoder)
        width = 2 * query.hidden
        self.compare = nn.Sequential(nn.Linear(4 * width, hidden), nn.GELU())
        self.compose = nn.LSTM(hidden, hidden, bidirectional=True, batch_first=True)
        self.classifier = nn.Sequential(nn.RMSNorm(4 * hidden), nn.Linear(4 * hidden, hidden),
                                        nn.GELU(), nn.Linear(hidden, 1))

    @staticmethod
    def recurrent(layer, values, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(values, lengths.cpu(), batch_first=True, enforce_sorted=False)
        result, _ = layer(packed)
        return nn.utils.rnn.pad_packed_sequence(result, batch_first=True, total_length=values.size(1))[0]

    def tokens(self, sequences):
        if not sequences or any(not s for s in sequences):
            raise ValueError('Nonempty question sequences required')
        device = self.embedding.weight.device
        lengths = torch.tensor([len(s) for s in sequences], device=device)
        ids = nn.utils.rnn.pad_sequence([torch.tensor(s, device=device) for s in sequences], batch_first=True)
        mask = torch.arange(ids.size(1), device=device)[None] < lengths[:, None]
        return self.recurrent(self.encoder, self.projection(self.embedding(ids)), lengths), mask, lengths

    def summary(self, original, aligned, mask, lengths):
        compared = self.compare(torch.cat((original, aligned, original - aligned, original * aligned), -1))
        composed = self.recurrent(self.compose, compared, lengths)
        mean = (composed * mask[..., None]).sum(1) / lengths[:, None]
        maximum = composed.masked_fill(~mask[..., None], -torch.inf).max(1).values
        return torch.cat((mean, maximum), -1)

    def forward(self, pairs):
        a, ma, la = self.tokens([p[0] for p in pairs])
        b, mb, lb = self.tokens([p[1] for p in pairs])
        scores = a @ b.transpose(1, 2) / a.size(-1) ** .5
        aligned_a = scores.masked_fill(~mb[:, None, :], -torch.inf).softmax(-1) @ b
        aligned_b = scores.transpose(1, 2).masked_fill(~ma[:, None, :], -torch.inf).softmax(-1) @ a
        # Addition makes pair order symmetric without requiring two forward passes.
        summary = (self.summary(a, aligned_a, ma, la) + self.summary(b, aligned_b, mb, lb)) * .5
        return self.classifier(summary).squeeze(-1)


@torch.no_grad()
def score_pairs(model, pairs, batch=64):
    model.eval()
    return torch.cat([model(pairs[i:i + batch]).cpu() for i in range(0, len(pairs), batch)]).tolist()


def calibrate(scores, labels):
    # Midpoints of adjacent distinct logits avoid equality/rounding at a sample.
    ordered = sorted(set(scores))
    thresholds = [ordered[0] - 1, *[(a + b) / 2 for a, b in zip(ordered, ordered[1:])], ordered[-1] + 1]
    # Sort once; update confusion counts in O(n log n), not O(n^2).
    tp, fp, fn = sum(labels), len(labels) - sum(labels), 0
    best = (2 * tp / max(1, 2 * tp + fp + fn), thresholds[0])
    groups = {}
    for score, label in zip(scores, labels, strict=True):
        groups.setdefault(score, []).append(label)
    for i, value in enumerate(ordered):
        for label in groups[value]:
            tp -= label; fn += label; fp -= 1 - label
        candidate = (2 * tp / max(1, 2 * tp + fp + fn), thresholds[i + 1])
        if candidate > best:
            best = candidate
    threshold = best[1]
    return {'threshold': threshold, **metrics([bool(x) for x in labels], [s >= threshold for s in scores])}


def load_pair(path, device):
    state = torch.load(path, map_location=device, weights_only=True)
    if state.get('task') != 'recurrent_pair_equivalence':
        raise ValueError('Expected recurrent pair comparator')
    from .token_observer import TokenQuery
    from tokenizers import Tokenizer
    scaffold = TokenQuery(state['model']['embedding.weight'], state['query_hidden'], state['query_width'])
    model = PairEquivalence(scaffold, state['hidden'])
    model.load_state_dict(state['model'])
    return model.to(device).eval().requires_grad_(False), Tokenizer.from_str(state['tokenizer_json']), state


def train(args):
    if args.output.exists():
        raise ValueError('Fresh training output required')
    torch.set_num_threads(2); torch.manual_seed(args.seed)
    query, tokenizer, initial = load_scope_query(args.init, device_for(args.device))
    model = PairEquivalence(query, args.hidden).to(device_for(args.device))
    model.requires_grad_(True); model.embedding.requires_grad_(False)
    splits = {s: [json.loads(line) for line in (args.data / f'{s}.jsonl').read_text().splitlines()]
              for s in ('train', 'development')}
    identities = {s: {identity(r[k]) for r in rows for k in ('question1', 'question2')} for s, rows in splits.items()}
    if identities['train'] & identities['development']:
        raise ValueError('Question overlap between training and development')
    pairs = {s: encode(rows, tokenizer, args.max_question) for s, rows in splits.items()}
    groups = {label: [p for p in pairs['train'] if p[2] == label] for label in (0, 1)}
    if any(not g for g in groups.values()):
        raise ValueError('Both training labels required')
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    rng, history, best = random.Random(args.seed), [], -1
    embedding_before = model.embedding.weight.detach().clone()
    hashes = {'core': initial['hashes']['core'], 'init_query': digest(args.init),
              **{s: digest(args.data / f'{s}.jsonl') for s in splits}}
    args.output.mkdir(parents=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (args.output / 'protocol.json').write_text(json.dumps({'config': config, 'hashes': hashes,
        'selection': 'QQP development F1 only; no SciQ training or selection'}, indent=2) + '\n')
    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            scores = score_pairs(model, pairs['development'], args.batch_size)
            selected = calibrate(scores, [p[2] for p in pairs['development']])
            history.append({'step': step, 'development': selected})
            print(json.dumps(history[-1]), flush=True)
            if selected['f1'] > best:
                best = selected['f1']
                torch.save({'task': 'recurrent_pair_equivalence', 'model': model.state_dict(),
                    'hidden': args.hidden, 'query_hidden': query.hidden, 'query_width': query.width,
                    'max_question': args.max_question, 'tokenizer_json': tokenizer.to_str(),
                    'hashes': hashes, 'step': step, 'selected': selected, 'config': config}, args.output / 'checkpoint.pt')
        if step == args.steps:
            break
        model.train()
        batch = [rng.choice(groups[i % 2]) for i in range(args.batch_size)]
        logits = model(batch)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, logits.new_tensor([p[2] for p in batch]))
        optimizer.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
    assert torch.equal(embedding_before, model.embedding.weight)
    (args.output / 'metrics.json').write_text(json.dumps({'history': history, 'hashes': hashes,
        'embedding_unchanged': True, 'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad)}, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('init', 'data', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--steps', type=int, default=800)
    parser.add_argument('--eval-every', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--max-question', type=int, default=96)
    parser.add_argument('--lr', type=float, default=.0005)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    if min(args.steps, args.eval_every, args.batch_size, args.hidden, args.max_question, args.lr) <= 0:
        parser.error('Positive training sizes required')
    train(args)


if __name__ == '__main__':
    main()
