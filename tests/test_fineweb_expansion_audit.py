import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from scripts.audit_fineweb_expansion import audit
from ai.train_semantics import digest


class ExpansionAuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.data, self.cache = root / 'source', root / 'cache'
        self.data.mkdir(); self.cache.mkdir()
        tokenizer = Tokenizer(models.WordLevel({'[EOS]': 0, '[UNK]': 1, 'hello': 2}, unk_token='[UNK]'))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        reused = root / 'original-tokenizer.json'
        tokenizer.save(str(reused))
        (self.cache / 'tokenizer.json').write_bytes(reused.read_bytes())
        rows = {}
        for index in range(1000):
            text = f'hello {index}'
            identity = hashlib.sha256(text.encode()).hexdigest()
            split = 'validation' if int(identity[:8], 16) % 10 == 0 else 'train'
            rows.setdefault(split, dict(text=text, sha256=identity))
            if len(rows) == 2:
                break
        self.source = dict(limits={'max_document_bytes': 128}, exclusion_sha256={},
            counts={'train': 1, 'validation': 1}, text_bytes=0,
            dataset='test-fixture', revision='fixture', data_file='fixture')
        self.metadata = dict(source_data=str(self.data), tokenizer_fit_split='reused_frozen',
            tokenizer_sha256=digest(reused), reused_tokenizer=str(reused), vocab_size=3,
            eos=0, source_sha256={}, splits={})
        for split, row in rows.items():
            path = self.data / f'{split}.jsonl'
            path.write_text(json.dumps(row) + '\n')
            tokens = tokenizer.encode(row['text']).ids + [0]
            torch.save([torch.tensor(tokens, dtype=torch.int32)], self.cache / f'{split}.pt')
            size = len(row['text'].encode())
            self.source['text_bytes'] += size
            self.metadata['source_sha256'][path.name] = digest(path)
            self.metadata['splits'][split] = dict(documents=1, raw_bytes=size, tokens=len(tokens))
        self.save_metadata()

    def save_metadata(self):
        (self.data / 'metadata.json').write_text(json.dumps(self.source))
        (self.cache / 'metadata.json').write_text(json.dumps(self.metadata))

    def test_valid_and_silent_token_corruption(self):
        self.assertTrue(audit(self.data, self.cache)['passed'])
        path = self.cache / 'train.pt'
        docs = torch.load(path, weights_only=True)
        docs[0][0] = 1
        torch.save(docs, path)
        with self.assertRaisesRegex(AssertionError, 'Token cache differs'):
            audit(self.data, self.cache)

    def test_hash_rebinding_cannot_hide_split_contamination(self):
        train, validation = self.data / 'train.jsonl', self.data / 'validation.jsonl'
        validation.write_bytes(train.read_bytes())
        self.metadata['source_sha256']['validation.jsonl'] = digest(validation)
        self.save_metadata()
        with self.assertRaises(AssertionError):
            audit(self.data, self.cache)

    def test_excluded_document_rejected(self):
        path = self.data / 'train.jsonl'
        self.source['exclusion_sha256'][str(path)] = digest(path)
        self.save_metadata()
        with self.assertRaises(AssertionError):
            audit(self.data, self.cache)

    def test_truncated_cache_rejected(self):
        torch.save([], self.cache / 'validation.pt')
        with self.assertRaisesRegex(AssertionError, 'Document count mismatch'):
            audit(self.data, self.cache)


if __name__ == '__main__':
    unittest.main()
