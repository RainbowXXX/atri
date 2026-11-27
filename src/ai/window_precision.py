"""Train and verify coarse-to-fine policies over question-selected text windows."""

import argparse
import json
from pathlib import Path

import torch

from .precision_observer import load_policy, read_packets
from .qa import answer_f1, normalized, read_split
from .semantic_observer import device_for, support_identity, supported
from .train_semantics import digest
from .window_observer import WindowTextSource, checked_rows, load_components


def question_vectors(model, questions, tokenizer, limit, batch_size):
    tokens = [tokenizer.encode(text).ids[:limit] for text in questions]
    if any(not row for row in tokens):
        raise ValueError('Empty question')
    return torch.cat([model.vectors(tokens[i:i + batch_size], True)
                      for i in range(0, len(tokens), batch_size)])


@torch.no_grad()
def prepare(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Precision cache output must be empty')
    device = device_for(args.device)
    query, region, reader, tokenizer, q, r, reader_saved = load_components(
        args.region, args.query, args.reader, device)
    rows_by_split = checked_rows(args.data)
    for split in ('train', 'development'):
        if digest(args.data / f'{split}.jsonl') != q['hashes'][split] or q['hashes'][split] != reader_saved['hashes'][split]:
            raise ValueError('Query/reader supervision differs')
    metadata = {'core_sha256': q['hashes']['core'],
                'observer_sha256': digest(args.query), 'region_sha256': digest(args.region),
                'reader_sha256': digest(args.reader), 'query_width': query.width + region.width,
                'observer_task': 'token_lstm_query', 'region_task': 'token_window_query',
                'window': r['window'], 'stride': r['stride'],
                'limits': reader_saved['limits'], 'splits': {}}
    args.output.mkdir(parents=True, exist_ok=True)
    for split, rows in rows_by_split.items():
        limits = reader_saved['limits']
        questions = [row['question'] for row in rows]
        queries = question_vectors(query, questions, tokenizer, limits['max_question'], args.batch_size)
        regions = question_vectors(region, questions, tokenizer, limits['max_question'], args.batch_size)
        catalog, source_index, targets = {}, [], []
        for row in rows:
            identity = support_identity(row['support'])
            if identity not in catalog:
                catalog[identity] = len(source_index)
                source_index.append(row)
            targets.append(catalog[identity])
        source = WindowTextSource(query, region, tokenizer, r['window'], r['stride'], limits['max_support'])
        for row in source_index:
            source.append(row['support'])
        records, cached_queries, cached_statistics = [], [], []
        for mode in ('learned', 'oracle'):
            coarse, fine = [], []
            for i in range(len(rows)):
                vector = torch.cat((queries[i], regions[i], queries.new_zeros(1)))
                packet = source.observe(vector, source=targets[i] if mode == 'oracle' else None)
                coarse.append(packet)
                fine.append(source.observe(torch.cat((queries[i], regions[i], queries.new_ones(1))),
                                           source=packet.source))
            coarse_reads = read_packets(reader, questions, coarse, tokenizer, limits,
                                        reader_saved['threshold'], device, args.batch_size)
            fine_reads = read_packets(reader, questions, fine, tokenizer, limits,
                                      reader_saved['threshold'], device, args.batch_size)
            records.extend({'id': row['id'], 'mode': mode, 'answer': row['answer'],
                            'coarse': coarse_reads[i], 'fine': fine_reads[i]}
                           for i, row in enumerate(rows))
            cached_queries.append(torch.cat((queries, regions), dim=-1).cpu())
            cached_statistics.append(torch.tensor([item['statistics'] for item in coarse_reads]))
            print(json.dumps({'prepared': split, 'mode': mode, 'rows': len(rows)}), flush=True)
        path = args.output / f'{split}.pt'
        torch.save({'query': torch.cat(cached_queries),
                    'statistics': torch.cat(cached_statistics), 'records': records}, path)
        metadata['splits'][split] = {'data_sha256': digest(args.data / f'{split}.jsonl'),
                                     'cache_sha256': digest(path), 'rows': len(rows),
                                     'unique_sources': len(source_index),
                                     'document_index_tokens': source.document_index_tokens,
                                     'region_index_tokens': source.region_index_tokens,
                                     'total_index_tokens': source.index_tokens}
    (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')


class AdaptiveWindowQA:
    """Runtime window observer; the action receives no answer/source labels."""
    def __init__(self, query, region, reader, tokenizer, reader_checkpoint,
                 policy, policy_checkpoint, window, stride):
        self.query, self.region, self.reader = query, region, reader
        self.tokenizer, self.reader_checkpoint = tokenizer, reader_checkpoint
        self.policy, self.policy_checkpoint = policy, policy_checkpoint
        self.device = next(query.parameters()).device
        limits = reader_checkpoint['limits']
        self.limits = limits
        self.source = WindowTextSource(query, region, tokenizer, window, stride, limits['max_support'])

    def ingest(self, text):
        self.source.append(text)

    @torch.no_grad()
    def answer(self, question):
        tokens = self.tokenizer.encode(question).ids[:self.limits['max_question']]
        query = self.query.query(tokens)
        region = self.region.query(tokens)
        packet = self.source.observe(torch.cat((query, region, query.new_zeros(1))))
        if packet is None:
            empty = {'answer': '', 'accepted': False, 'source': None, 'tokens': 0}
            return {'coarse': empty, 'adaptive': {**empty, 'upgrade': False,
                    'reader_evidence_tokens': 0}}
        coarse = read_packets(self.reader, [question], [packet], self.tokenizer, self.limits,
                              self.reader_checkpoint['threshold'], self.device, 1)[0]
        score = self.policy(torch.cat((query, region))[None],
                            torch.tensor([coarse['statistics']], device=self.device)).item()
        upgrade = len(packet.tokens) < packet.full_length and score > self.policy_checkpoint['threshold']
        result, cost = coarse, len(packet.tokens)
        if upgrade:
            fine_packet = self.source.observe(torch.cat((query, region, query.new_ones(1))),
                                             source=packet.source)
            result, cost = read_packets(self.reader, [question], [fine_packet], self.tokenizer,
                                        self.limits, self.reader_checkpoint['threshold'],
                                        self.device, 1)[0], cost + len(fine_packet.tokens)
        return {'coarse': coarse,
                'adaptive': {**result, 'upgrade': upgrade, 'precision_score': score,
                             'reader_evidence_tokens': cost}}

    @torch.no_grad()
    def answer_fine(self, question):
        tokens = self.tokenizer.encode(question).ids[:self.limits['max_question']]
        query, region = self.query.query(tokens), self.region.query(tokens)
        packet = self.source.observe(torch.cat((query, region, query.new_ones(1))))
        if packet is None:
            return {'answer': '', 'accepted': False, 'source': None, 'tokens': 0}
        return read_packets(self.reader, [question], [packet], self.tokenizer, self.limits,
                            self.reader_checkpoint['threshold'], self.device, 1)[0]


@torch.no_grad()
def runtime(args):
    device = device_for(args.device)
    policy, policy_checkpoint = load_policy(args.policy, device)
    metadata = policy_checkpoint['metadata']
    expected = {'observer_sha256': digest(args.query), 'region_sha256': digest(args.region),
                'reader_sha256': digest(args.reader)}
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError('Runtime components differ from precision training')
    query, region, reader, tokenizer, q, r, reader_saved = load_components(
        args.region, args.query, args.reader, device)
    if metadata['window'] != r['window'] or metadata['stride'] != r['stride']:
        raise ValueError('Window configuration differs from policy training')
    if metadata['core_sha256'] != q['hashes']['core']:
        raise ValueError('Policy language core differs from runtime')
    if metadata['limits'] != r['limits'] or policy_checkpoint['query_width'] != query.width + region.width:
        raise ValueError('Policy limits or vector width differs')
    rows = supported(read_split(args.data, 'validation'))
    if metadata['splits']['validation']['data_sha256'] != digest(args.data / 'validation.jsonl'):
        raise ValueError('Runtime validation differs')
    pipeline = AdaptiveWindowQA(query, region, reader, tokenizer, reader_saved,
                                policy, policy_checkpoint, r['window'], r['stride'])
    identities, targets = {}, []
    for row in rows:
        identity = support_identity(row['support'])
        if identity not in identities:
            identities[identity] = len(identities)
            pipeline.ingest(row['support'])
        targets.append(identities[identity])
    before = [{key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
              for model in (query, region, reader, policy)]
    records = []
    for index, row in enumerate(rows):
        predictions = pipeline.answer(row['question'])
        predictions['fine'] = pipeline.answer_fine(row['question'])
        predictions['id'], predictions['target'] = row['id'], row['answer']
        predictions['target_source'] = targets[index]
        records.append(predictions)
        if (index + 1) % 100 == 0:
            print(json.dumps({'runtime_questions': index + 1}), flush=True)
    unchanged = all(torch.equal(value.detach().cpu(), original[key])
                    for model, original in zip((query, region, reader, policy), before, strict=True)
                    for key, value in model.state_dict().items())
    if not unchanged:
        raise AssertionError('Runtime changed shared model weights')
    measurements = {}
    for mode in ('coarse', 'fine', 'adaptive'):
        selected = [row[mode] for row in records]
        measurements[mode] = {
            'examples': len(rows),
            'exact_match': sum(normalized(item['answer']) == normalized(row['target'])
                               for item, row in zip(selected, records, strict=True)) / len(rows),
            'f1': sum(answer_f1(item['answer'], row['target'])
                      for item, row in zip(selected, records, strict=True)) / len(rows),
            'source_top1': sum(item['source'] == row['target_source']
                               for item, row in zip(selected, records, strict=True)) / len(rows),
            'reader_tokens': sum(item['tokens'] for item in selected),
        }
        if mode == 'adaptive':
            measurements[mode]['reader_tokens'] = sum(item['reader_evidence_tokens'] for item in selected)
            measurements[mode]['upgrade_rate'] = sum(item['upgrade'] for item in selected) / len(rows)
    index_tokens = pipeline.source.index_tokens
    read_tokens = sum(item['tokens'] for item in pipeline.source.read_log)
    # The coarse diagnostic reuses the adaptive path's first read; only the
    # independent full baseline performs additional source calls.
    charged = measurements['fine']['reader_tokens'] + measurements['adaptive']['reader_tokens']
    if read_tokens != charged:
        raise AssertionError('Source read log and charged tokens differ')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {'measurements': measurements, 'records': records,
              'index_tokens': index_tokens,
              'document_index_tokens': pipeline.source.document_index_tokens,
              'region_index_tokens': pipeline.source.region_index_tokens,
              'source_read_log': pipeline.source.read_log,
              'coarse_is_first_adaptive_read': True,
              'shared_weights_unchanged': unchanged,
              'hashes': {'query': digest(args.query), 'region': digest(args.region),
                         'reader': digest(args.reader), 'policy': digest(args.policy),
                         'validation': digest(args.data / 'validation.jsonl')},
              'limitation': 'Evidence extraction only. Initial document and all candidate windows are indexed; reader-token savings do not measure total compute, latency, or IO.'}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(measurements), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--query', type=Path, required=True)
    prep.add_argument('--region', type=Path, required=True)
    prep.add_argument('--reader', type=Path, required=True)
    runtime_parser = commands.add_parser('runtime')
    runtime_parser.add_argument('--query', type=Path, required=True)
    runtime_parser.add_argument('--region', type=Path, required=True)
    runtime_parser.add_argument('--reader', type=Path, required=True)
    runtime_parser.add_argument('--policy', type=Path, required=True)
    for command in (prep, runtime_parser):
        command.add_argument('--data', type=Path, default=Path('data/sciq'))
        command.add_argument('--output', type=Path, required=True)
        command.add_argument('--batch-size', type=int, default=32)
        command.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch-size must be positive')
    if args.command == 'prepare':
        prepare(args)
    else:
        runtime(args)


if __name__ == '__main__':
    main()
