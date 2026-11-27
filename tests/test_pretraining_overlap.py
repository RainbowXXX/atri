import json
import hashlib
from pathlib import Path
import tempfile
import unittest

from scripts.scan_pretraining_overlap import build_index, first_match
from scripts.filter_pretraining_overlap import filter_corpus
from ai.train_semantics import digest


class PretrainingOverlapTests(unittest.TestCase):
    def test_normalized_copy_found_but_reordered_text_is_not(self):
        index = {('the', 'water', 'is', 'cold'): {'source': 'fixture'}}
        self.assertIsNotNone(first_match('Earlier: THE water—is COLD!', index, 4))
        self.assertIsNone(first_match('The cold water is here.', index, 4))

    def test_context_candidates_and_support_protected_without_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'questions.jsonl'
            path.write_text(json.dumps({'ctx': 'one two three',
                'support': 'four five six', 'endings': ['seven eight nine'],
                'label': 'never index this'}) + '\n')
            index, counts = build_index([path], 3)
            for text in ('one two three', 'four five six', 'seven eight nine'):
                self.assertIsNotNone(first_match(text, index, 3))
            self.assertIsNone(first_match('never index this', index, 3))
            self.assertEqual(counts['fields'], 3)

    def test_no_ngrams_cross_field_boundaries(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'questions.jsonl'
            path.write_text(json.dumps({'ctx': 'one two', 'endings': ['three four']}) + '\n')
            index, counts = build_index([path], 3)
            self.assertIsNone(first_match('one two three four', index, 3))
            self.assertEqual(counts['fields_shorter_than_ngram'], 2)

    def test_filter_preserves_source_and_rejects_changed_scan_input(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / 'source'; data.mkdir()
            scan = {'data': str(data), 'protected_sha256': {}, 'ngram_words': 3,
                    'normalization': 'fixture', 'splits': {}}
            for split in ('train', 'validation'):
                rows = []
                for text in (f'{split} remove this', f'{split} retain this'):
                    rows.append({'text': text, 'sha256': hashlib.sha256(text.encode()).hexdigest()})
                path = data / f'{split}.jsonl'
                path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
                scan['splits'][split] = {'source_sha256': digest(path), 'documents': 2,
                    'matching_documents': 1, 'matches': [{'line': 1, 'text_sha256': rows[0]['sha256']}]}
            (data / 'metadata.json').write_text('{}')
            scan_path = root / 'scan.json'; scan_path.write_text(json.dumps(scan))
            output = root / 'filtered'
            report = filter_corpus(scan_path, output)
            self.assertEqual(report['counts'], {'train': 1, 'validation': 1})
            self.assertIn('retain', (output / 'train.jsonl').read_text())
            self.assertEqual(digest(data / 'train.jsonl'), scan['splits']['train']['source_sha256'])
            (data / 'train.jsonl').write_text('changed input')
            with self.assertRaises(AssertionError):
                filter_corpus(scan_path, root / 'second-filter')


if __name__ == '__main__':
    unittest.main()
