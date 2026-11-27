import unittest
import tempfile
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

from ai.window_observer import WindowTextSource, load_window, region_loss, regional_example, window_starts
from ai.token_observer import TokenQuery
from ai.span_reader import SpanReader
from ai.precision_observer import DetailPolicy
from ai.window_precision import AdaptiveWindowQA, prepare
from ai.train_semantics import digest
from ai.precision_observer import load_cache


class WindowObserverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        vocabulary = {'[UNK]': 0, **{word: i + 1 for i, word in enumerate('a b c d e f g h i j'.split())}}
        cls.tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token='[UNK]'))
        cls.tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

    def test_window_ranges_cover_tail_and_contain_aligned_answer(self):
        starts = window_starts(10, 4, 3)
        self.assertEqual(starts, [0, 3, 6])
        row = {'id': 'test', 'question': 'what is near?', 'support': 'a b c d e f g h i j', 'answer': 'h'}
        # This synthetic example exercises label construction only.
        example = regional_example(row, self.tokenizer, {'max_support': 10, 'max_question': 8,
                                                        'max_span': 2}, 4, 3)
        self.assertTrue(example['positive'])
        for index in example['positive']:
            start = example['starts'][index]
            self.assertTrue(any(start <= a - 1 and b <= start + 4 for a, b in example['spans']))

    def test_contrastive_region_loss_trains_question_and_region_towers(self):
        torch.manual_seed(42)
        model = TokenQuery(torch.randn(12, 8), hidden=4, width=4)
        rows = [{'question': [1, 0], 'windows': [[1, 1], [1, 2]], 'positive': [1]},
                {'question': [2, 0], 'windows': [[2, 1], [2, 2]], 'positive': [0]}]
        loss = region_loss(model, rows)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for module in (model.question_head, model.evidence_head, model.encoder):
            self.assertGreater(sum(p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None), 0)
        self.assertIsNone(model.embedding.weight.grad)
        with self.assertRaisesRegex(ValueError, 'positive regions'):
            region_loss(model, [{**rows[0], 'positive': []}])

    def test_query_vector_selects_different_regions_and_precision(self):
        class SourceQuery:
            width = 2
            def key(self, tokens):
                return torch.tensor([1., 0.])

        class RegionQuery:
            width = 2
            def vectors(self, sequences, question):
                if question:
                    return torch.tensor([[0., 1.] for _ in sequences])
                return torch.stack([torch.tensor([1., 0.]) if row[0] < 5
                                    else torch.tensor([0., 1.]) for row in sequences])

        source = WindowTextSource(SourceQuery(), RegionQuery(), self.tokenizer, window=4, stride=2, full_limit=10)
        source.append('a b c d e f g h i j')
        selected = source.observe(torch.tensor([1., 0., 0., 1., 0.]))
        self.assertEqual(selected.tokens, self.tokenizer.encode('e f g h').ids)
        self.assertEqual(selected.text, 'e f g h')
        prefix = source.observe(torch.tensor([1., 0., 0., 1., 0.]), prefix=True)
        self.assertEqual(prefix.tokens, self.tokenizer.encode('a b c d').ids)
        full = source.observe(torch.tensor([1., 0., 0., 1., 1.]))
        self.assertEqual(full.tokens, self.tokenizer.encode('a b c d e f g h i j').ids)
        self.assertEqual(source.read_log[-3]['start'], 4)
        self.assertEqual(source.read_log[-2]['start'], 0)
        self.assertTrue(source.read_log[-1]['fine'])
        self.assertEqual(sum(item['tokens'] for item in source.read_log), 18)
        self.assertEqual(source.index_tokens, 26)  # 10 for doc + four 4-token regions
        self.assertEqual(source.document_index_tokens, 10)
        self.assertEqual(source.region_index_tokens, 16)

    def test_unicode_byte_level_packet_keeps_original_token_offsets(self):
        text = 'private prefix. 太阳 warms café; suffix must stay hidden.'
        tokenizer = Tokenizer(models.BPE(unk_token='[UNK]'))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.train_from_iterator([text], trainers.BpeTrainer(vocab_size=260,
            special_tokens=['[UNK]'], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        encoding = tokenizer.encode(text)
        width, stride = 8, 4
        starts = window_starts(len(encoding.ids), width, stride)
        # Select an interior window intersecting Unicode bytes; ties are irrelevant.
        selected = next(i for i, start in enumerate(starts)
                        if encoding.offsets[start][0] >= text.index('太'))
        class Query:
            width = 1
            def key(self, tokens):
                return torch.ones(1)
            def vectors(self, sequences, question):
                keys = torch.zeros(len(sequences), 1)
                keys[selected] = 1
                return keys
        source = WindowTextSource(Query(), Query(), tokenizer, width, stride, 256)
        source.append(text)
        packet = source.observe(torch.tensor([1., 1., 0.]))
        start = starts[selected]
        offsets = encoding.offsets[start:start + width]
        left, right = min(a for a, _ in offsets), max(b for _, b in offsets)
        self.assertEqual(packet.tokens, encoding.ids[start:start + width])
        self.assertEqual(packet.text, text[left:right])
        self.assertNotIn('private', packet.text)
        self.assertNotIn('hidden', packet.text)
        for original, rebased in zip(offsets, packet.offsets, strict=True):
            self.assertEqual(packet.text[slice(*rebased)], text[slice(*original)])

    def test_checkpoint_roundtrip_preserves_region_selection(self):
        torch.manual_seed(42)
        model = TokenQuery(torch.randn(12, 8), hidden=4, width=4).eval()
        sequences = [[1, 2], [3, 4, 5]]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.pt'
            torch.save({'task': 'token_window_query', 'model': model.state_dict(),
                        'hidden': 4, 'width': 4, 'tokenizer_json': self.tokenizer.to_str()}, path)
            restored, tokenizer, _ = load_window(path, torch.device('cpu'))
            torch.testing.assert_close(model.vectors(sequences, True), restored.vectors(sequences, True))
            torch.testing.assert_close(model.vectors(sequences, False), restored.vectors(sequences, False))
            self.assertEqual(tokenizer.to_str(), self.tokenizer.to_str())
            self.assertFalse(any(p.requires_grad for p in restored.parameters()))

    def test_adaptive_precision_decides_before_full_read_and_charges_reread(self):
        torch.manual_seed(42)
        embedding = torch.randn(12, 8)
        query = TokenQuery(embedding, hidden=4, width=4).eval()
        region = TokenQuery(embedding, hidden=4, width=4).eval()
        reader = SpanReader(embedding, width=4, dropout=0.).eval()
        policy = DetailPolicy(8, width=4).eval()
        reader_saved = {'limits': {'max_support': 10, 'max_question': 8, 'max_span': 2},
                        'threshold': 0.}
        pipeline = AdaptiveWindowQA(query, region, reader, self.tokenizer, reader_saved,
                                    policy, {'threshold': 0.}, window=4, stride=2)
        empty = pipeline.answer('a b')
        self.assertEqual(empty['adaptive']['reader_evidence_tokens'], 0)
        self.assertEqual(pipeline.source.read_log, [])
        pipeline.ingest('a b c d e f g h i j')
        for action in (False, True):
            pipeline.source.read_log.clear()
            def decide(vector, statistics):
                self.assertEqual(tuple(vector.shape), (1, 8))
                self.assertEqual(len(pipeline.source.read_log), 1)
                self.assertFalse(pipeline.source.read_log[0]['fine'])
                self.assertAlmostEqual(float(statistics[0, 8]), .4)
                return torch.tensor([1. if action else -1.])
            with patch.object(policy, 'forward', side_effect=decide):
                result = pipeline.answer('a b')['adaptive']
            self.assertEqual(result['upgrade'], action)
            self.assertEqual(result['reader_evidence_tokens'], 14 if action else 4)
            self.assertEqual(sum(item['tokens'] for item in pipeline.source.read_log),
                             result['reader_evidence_tokens'])
            self.assertEqual(len(pipeline.source.read_log), 2 if action else 1)
            if action:
                self.assertEqual(pipeline.source.read_log[0]['source'], pipeline.source.read_log[1]['source'])

    def test_precision_prepare_from_real_saved_components(self):
        torch.manual_seed(42)
        embedding = torch.randn(12, 8)
        query = TokenQuery(embedding, hidden=4, width=4).eval()
        reader = SpanReader(embedding, width=4, dropout=0.).eval()
        limits = {'max_support': 10, 'max_question': 8, 'max_span': 2}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            texts = ('a b c d e f', 'b c d e f g', 'c d e f g h')
            splits = ('train', 'development', 'validation')
            for split, text in zip(splits, texts, strict=True):
                row = {'id': split, 'question': 'a b', 'support': text, 'answer': 'd'}
                (root / f'{split}.jsonl').write_text(json.dumps(row)+'\n')
            data_hashes = {f'{split}.jsonl': digest(root / f'{split}.jsonl') for split in splits}
            (root / 'metadata.json').write_text(json.dumps({'sha256': data_hashes}))
            hashes = {'core': 'test-core', **{split: data_hashes[f'{split}.jsonl'] for split in splits[:2]}}
            q = root / 'query.pt'; r = root / 'region.pt'; reader_path = root / 'reader.pt'
            saved = {'model': query.state_dict(), 'hidden': 4, 'width': 4,
                     'tokenizer_json': self.tokenizer.to_str(), 'hashes': hashes}
            torch.save({**saved, 'task': 'token_lstm_query',
                        'limits': {k: v for k, v in limits.items() if k != 'max_span'}}, q)
            torch.save({**saved, 'task': 'token_window_query', 'limits': limits,
                        'window': 4, 'stride': 2, 'initial_query_sha256': digest(q)}, r)
            torch.save({'task': 'lstm_span_reader', 'model': reader.state_dict(),
                        'width': 4, 'dropout': 0., 'limits': limits, 'threshold': 0.,
                        'tokenizer_json': self.tokenizer.to_str(), 'hashes': hashes}, reader_path)
            prepare(SimpleNamespace(query=q, region=r, reader=reader_path, data=root,
                                    output=root / 'cache', device='cpu', batch_size=2))
            cache, metadata = load_cache(root / 'cache', 'validation', torch.device('cpu'))
            self.assertEqual(tuple(cache['query'].shape), (2, 8))
            self.assertEqual(metadata['region_sha256'], digest(r))
            self.assertEqual([row['mode'] for row in cache['records']], ['learned', 'oracle'])
            self.assertTrue(torch.isfinite(cache['statistics']).all())
            self.assertEqual(metadata['splits']['validation']['total_index_tokens'], 14)


if __name__ == '__main__':
    unittest.main()
