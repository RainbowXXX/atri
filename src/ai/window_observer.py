"""Question-vector selection of real text regions, trained on SciQ train spans."""

import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn

from .precision_observer import TextPacket, read_packets
from .qa import answer_f1, normalized, read_split
from .semantic_observer import device_for, support_identity, supported
from .span_reader import encode_row, load_reader
from .token_observer import TokenQuery, load_query
from .train_semantics import digest


def window_starts(length, width, stride):
    if min(length, width, stride) < 1 or stride > width:
        raise ValueError('Positive lengths and stride <= width required')
    last = max(0, length - width)
    return sorted(set(range(0, last + 1, stride)) | {last})


def regional_example(row, tokenizer, limits, width, stride):
    example = encode_row(row, tokenizer, **limits)
    starts = window_starts(len(example['tokens']), width, stride)
    positive = [i for i, start in enumerate(starts)
                if any(start <= a - 1 and b <= start + width for a, b in example['spans'])]
    return {**example, 'starts': starts, 'positive': positive,
            'windows': [example['tokens'][start:start + width] for start in starts]}


def region_loss(model, examples, temperature=.07):
    if not examples or any(not row['positive'] for row in examples) or temperature <= 0:
        raise ValueError('Training requires aligned positive regions and positive temperature')
    queries = model.vectors([row['question'] for row in examples], True)
    windows = [window for row in examples for window in row['windows']]
    keys = model.vectors(windows, False)
    losses, offset = [], 0
    for query, row in zip(queries, examples, strict=True):
        scores = keys[offset:offset + len(row['windows'])] @ query / temperature
        losses.append(scores.logsumexp(0) - scores[row['positive']].logsumexp(0))
        offset += len(row['windows'])
    return torch.stack(losses).mean()


@torch.no_grad()
def region_metrics(model, examples, batch_size):
    model.eval()
    covered = eligible = localized = long_examples = 0
    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        queries = model.vectors([x['question'] for x in batch], True)
        keys = model.vectors([w for row in batch for w in row['windows']], False)
        offset = 0
        for query, row in zip(queries, batch, strict=True):
            chosen = int((keys[offset:offset + len(row['windows'])] @ query).argmax())
            hit = chosen in row['positive']
            covered += hit
            eligible += bool(row['positive'])
            if row['positive'] and len(row['windows']) > 1:
                long_examples += 1
                localized += hit
            offset += len(row['windows'])
    return {'examples': len(examples), 'answer_in_window': covered / len(examples),
            'alignable_examples': eligible, 'long_alignable_examples': long_examples,
            'long_alignable_recall': localized / max(1, long_examples)}


def checked_rows(data):
    rows = {split: supported(read_split(data, split)) for split in ('train', 'development', 'validation')}
    identities = {split: {support_identity(row['support']) for row in values} for split, values in rows.items()}
    for a, b in (('train', 'development'), ('train', 'validation'), ('development', 'validation')):
        if identities[a] & identities[b]:
            raise ValueError('Evidence overlaps supervised/evaluation splits')
    return rows


def train(args):
    if args.output.exists():
        raise ValueError('Use a fresh output directory')
    device = device_for(args.device)
    torch.manual_seed(args.seed)
    model, tokenizer, initial = load_query(args.init, device)
    model.requires_grad_(True)
    model.embedding.requires_grad_(False)
    limits = {**initial['limits'], 'max_span': 24}
    if not 0 < args.stride <= args.window < limits['max_support']:
        raise ValueError('Require 0 < stride <= window < max_support')
    rows = checked_rows(args.data)
    for split in ('train', 'development'):
        if digest(args.data / f'{split}.jsonl') != initial['hashes'][split]:
            raise ValueError('Query supervision differs')
    examples = {split: [regional_example(row, tokenizer, limits, args.window, args.stride) for row in rows[split]]
                for split in ('train', 'development')}
    training = [row for row in examples['train'] if row['positive'] and len(row['windows']) > 1]
    if not training:
        raise ValueError('No train examples requiring region selection')
    frozen_embedding = model.embedding.weight.detach().clone()
    rng, history, best = random.Random(args.seed), [], -1.
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    args.output.mkdir(parents=True)
    initial_checkpoint = {'task': 'token_window_query', 'model': model.state_dict(),
                          'hidden': model.hidden, 'width': model.width,
                          'step': 0, 'window': args.window, 'stride': args.stride,
                          'limits': limits, 'tokenizer_json': tokenizer.to_str(),
                          'initial_query_sha256': digest(args.init),
                          'hashes': initial['hashes'], 'seed': args.seed,
                          'selection': 'untrained initialization control'}
    torch.save(initial_checkpoint, args.output / 'initial_checkpoint.pt')
    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            metrics = region_metrics(model, examples['development'], args.batch_size)
            history.append({'step': step, **metrics})
            print(json.dumps(history[-1]), flush=True)
            if metrics['long_alignable_recall'] > best:
                best = metrics['long_alignable_recall']
                torch.save({'task': 'token_window_query', 'model': model.state_dict(),
                            'hidden': model.hidden, 'width': model.width, 'step': step,
                            'window': args.window, 'stride': args.stride, 'limits': limits,
                            'tokenizer_json': tokenizer.to_str(), 'initial_query_sha256': digest(args.init),
                            'hashes': initial['hashes'], 'seed': args.seed,
                            'development_long_alignable_recall': metrics['long_alignable_recall'],
                            'selection': 'development long answer-span window recall'},
                           args.output / 'checkpoint.pt')
        if step == args.steps:
            break
        model.train()
        batch = rng.sample(training, min(args.batch_size, len(training)))
        optimizer.zero_grad(set_to_none=True)
        loss = region_loss(model, batch)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite window loss')
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
    assert torch.equal(model.embedding.weight, frozen_embedding)
    report = {'history': history, 'training_examples': len(training),
              'all_train_supported': len(rows['train']), 'embedding_unchanged': True,
              'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != 'func'},
              'limitation': 'Span-aligned long train examples; development chooses localization recall, not validation QA'}
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')


def load_window(path, device):
    from tokenizers import Tokenizer
    saved = torch.load(path, weights_only=True, map_location=device)
    if saved.get('task') != 'token_window_query':
        raise ValueError('Expected window query checkpoint')
    model = TokenQuery(saved['model']['embedding.weight'], saved['hidden'], saved['width']).to(device).eval()
    model.load_state_dict(saved['model'])
    model.requires_grad_(False)
    return model, Tokenizer.from_str(saved['tokenizer_json']), saved


class WindowTextSource:
    """Query = document vector + region vector + precision coordinate.

    Full text is indexed on ingest; only the requested region is delivered to
    the reader. Indexing cost is recorded separately from delivery cost.
    """
    def __init__(self, query, region, tokenizer, window=64, stride=32, full_limit=256):
        if not 0 < stride <= window < full_limit:
            raise ValueError('Require 0 < stride <= window < full_limit')
        self.query, self.region, self.tokenizer = query, region, tokenizer
        self.window, self.stride, self.full_limit = window, stride, full_limit
        self._texts, self._encodings, self._keys, self._region_keys, self._starts = [], [], [], [], []
        self.read_log = []
        self.index_tokens = 0
        self.document_index_tokens = 0
        self.region_index_tokens = 0

    @torch.no_grad()
    def append(self, text):
        encoding = self.tokenizer.encode(text)
        encoding.truncate(self.full_limit)
        if not encoding.ids:
            raise ValueError('Empty source')
        starts = window_starts(len(encoding.ids), self.window, self.stride)
        windows = [encoding.ids[start:start + self.window] for start in starts]
        self._keys.append(self.query.key(encoding.ids).detach())
        self._region_keys.append(self.region.vectors(windows, False).detach())
        self._texts.append(text)
        self._encodings.append(encoding)
        self._starts.append(starts)
        self.document_index_tokens += len(encoding.ids)
        self.region_index_tokens += sum(map(len, windows))
        self.index_tokens = self.document_index_tokens + self.region_index_tokens

    @torch.no_grad()
    def observe(self, vector, *, prefix=False, source=None):
        width = self.query.width
        if vector.ndim != 1 or vector.numel() != width + self.region.width + 1 or not vector.isfinite().all():
            raise ValueError('Expected finite document/region query and precision coordinate')
        if not self._keys:
            return None
        scores = torch.stack(self._keys) @ vector[:width]
        if source is None:
            source = int(scores.argmax())
        if not isinstance(source, int) or not 0 <= source < len(self._keys):
            raise ValueError('Unknown source')
        encoding = self._encodings[source]
        fine = bool(vector[-1] > .5)
        if fine or prefix:
            start = 0
        else:
            region = int((self._region_keys[source] @ vector[width:-1]).argmax())
            start = self._starts[source][region]
        stop = len(encoding.ids) if fine else min(len(encoding.ids), start + self.window)
        offsets = encoding.offsets[start:stop]
        left, right = min(a for a, _ in offsets), max(b for _, b in offsets)
        packet = TextPacket(source, self._texts[source][left:right], list(encoding.ids[start:stop]),
                            [(a-left, b-left) for a, b in offsets], len(encoding.ids),
                            float(scores[source]), fine, source_id=support_identity(self._texts[source]),
                            token_start=start, char_start=left)
        self.read_log.append({'source': source, 'start': start, 'stop': stop, 'tokens': len(packet.tokens), 'fine': fine})
        return packet


def load_components(checkpoint, query_path, reader_path, device):
    query, tokenizer, q = load_query(query_path, device)
    region, region_tokenizer, r = load_window(checkpoint, device)
    reader, reader_tokenizer, reader_saved = load_reader(reader_path, device)
    if r['initial_query_sha256'] != digest(query_path) or q['hashes'] != r['hashes']:
        raise ValueError('Region/source query provenance differs')
    if tokenizer.to_str() != region_tokenizer.to_str() or tokenizer.to_str() != reader_tokenizer.to_str():
        raise ValueError('Tokenizers differ')
    if r['limits'] != reader_saved['limits'] or q['hashes']['core'] != reader_saved['hashes']['core']:
        raise ValueError('Reader limits or core differ')
    for model in (query, region, reader):
        model.requires_grad_(False)
    return query, region, reader, tokenizer, q, r, reader_saved


@torch.no_grad()
def evaluate(args):
    device = device_for(args.device)
    query, region, reader, tokenizer, q, r, reader_saved = load_components(
        args.checkpoint, args.query, args.reader, device)
    splits = checked_rows(args.data)
    for split in ('train', 'development'):
        if digest(args.data / f'{split}.jsonl') != q['hashes'][split] or q['hashes'][split] != reader_saved['hashes'][split]:
            raise ValueError('Training/development data changed')
    rows = splits[args.split]
    before = [{k: v.clone() for k, v in model.state_dict().items()} for model in (query, region, reader)]
    source = WindowTextSource(query, region, tokenizer, r['window'], r['stride'], r['limits']['max_support'])
    catalog, targets = {}, []
    for row in rows:
        identity = support_identity(row['support'])
        if identity not in catalog:
            catalog[identity] = len(catalog)
            source.append(row['support'])
        targets.append(catalog[identity])
    questions = [row['question'] for row in rows]
    tokens = [tokenizer.encode(text).ids[:r['limits']['max_question']] for text in questions]
    def vectors(model):
        return torch.cat([model.vectors(tokens[i:i+args.batch_size], True) for i in range(0, len(tokens), args.batch_size)])
    queries, regions = vectors(query), vectors(region)
    # Verify question-only live encoding against the batched path.
    for i in range(min(16, len(rows))):
        torch.testing.assert_close(query.query(tokens[i]), queries[i], atol=2e-4, rtol=1e-4)
        torch.testing.assert_close(region.query(tokens[i]), regions[i], atol=2e-4, rtol=1e-4)
    measurements, records = {}, {}
    for mode in ('prefix', 'window', 'shuffled_region', 'fine'):
        packets = []
        log_start = len(source.read_log)
        for i in range(len(rows)):
            local_query = regions[(i+1) % len(rows)] if mode == 'shuffled_region' else regions[i]
            vector = torch.cat((queries[i], local_query, queries.new_tensor([float(mode == 'fine')])))
            packets.append(source.observe(vector, prefix=mode == 'prefix'))
        readings = read_packets(reader, questions, packets, tokenizer, r['limits'], reader_saved['threshold'], device, args.batch_size)
        records[mode] = [{'id': row['id'], 'target': row['answer'], 'target_source': targets[i],
                          **reading, **{'range': source.read_log[log_start+i]}}
                         for i, (row, reading) in enumerate(zip(rows, readings, strict=True))]
        measurements[mode] = {'examples': len(rows),
            'exact_match': sum(normalized(row['target']) == normalized(row['answer']) for row in records[mode])/len(rows),
            'f1': sum(answer_f1(row['answer'], row['target']) for row in records[mode])/len(rows),
            'source_top1': sum(p.source == targets[i] for i, p in enumerate(packets))/len(rows),
            'reader_tokens': sum(len(p.tokens) for p in packets),
            'nonprefix_reads': sum(entry['start'] > 0 for entry in source.read_log[log_start:])}
        assert measurements[mode]['reader_tokens'] == sum(entry['tokens'] for entry in source.read_log[log_start:])
        print(json.dumps({mode: measurements[mode]}), flush=True)
    for model, old in zip((query, region, reader), before, strict=True):
        assert all(torch.equal(old[k], value) for k, value in model.state_dict().items())
    selected_sources = [row['source'] for row in records['prefix']]
    assert all([row['source'] for row in mode] == selected_sources for mode in records.values())
    report = {'measurements': measurements, 'records': records, 'index_tokens': source.index_tokens,
              'document_index_tokens': source.document_index_tokens,
              'region_index_tokens': source.region_index_tokens,
              'shared_weights_unchanged': True, 'split': args.split,
              'sha256': {'region': digest(args.checkpoint), 'query': digest(args.query), 'reader': digest(args.reader),
                         'data': digest(args.data / f'{args.split}.jsonl')},
              'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != 'func'},
              'limitation': 'Evidence extraction with full ingest indexing; not closed-book commonsense or trained precision selection'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    training = sub.add_parser('train')
    training.add_argument('--init', type=Path, default=Path('runs/token-query-seed42/checkpoint.pt'))
    training.add_argument('--steps', type=int, default=1000)
    training.add_argument('--eval-every', type=int, default=100)
    training.add_argument('--lr', type=float, default=.0003)
    training.add_argument('--seed', type=int, default=42)
    training.add_argument('--window', type=int, default=64)
    training.add_argument('--stride', type=int, default=32)
    training.set_defaults(func=train)
    evaluation = sub.add_parser('evaluate')
    evaluation.add_argument('checkpoint', type=Path)
    evaluation.add_argument('--query', type=Path, default=Path('runs/token-query-seed42/checkpoint.pt'))
    evaluation.add_argument('--reader', type=Path, default=Path('runs/span-edu-pilot/checkpoint.pt'))
    evaluation.add_argument('--split', choices=('development', 'validation'), default='validation')
    evaluation.set_defaults(func=evaluate)
    for command in (training, evaluation):
        command.add_argument('--data', type=Path, default=Path('data/sciq'))
        command.add_argument('--output', type=Path, required=True)
        command.add_argument('--batch-size', type=int, default=32)
        command.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    args = parser.parse_args()
    if args.batch_size < 1 or any(getattr(args, key, 1) <= 0 for key in ('steps', 'eval_every', 'lr', 'window', 'stride')):
        parser.error('Positive training and batch settings required')
    args.func(args)


if __name__ == '__main__':
    main()
