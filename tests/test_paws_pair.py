import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from ai.paws_pair import clean_rows, read_jsonl


class PawsPairTests(unittest.TestCase):
    def test_sentence_identity_exclusion_and_reverse_duplicates(self):
        def row(a, b, label=1):
            return {'question1': a, 'question2': b, 'label': label}
        rows = [row('A', 'B'), row(' b ', 'a'), row('Blocked', 'C'), row('D', 'E'), row('F', 'G', -1)]
        self.assertEqual(clean_rows(rows, {'blocked'}), [rows[0], rows[3]])

    def test_jsonl_unicode_separator_is_not_record_separator(self):
        rows = [{'question1': 'hello\u2028world'}, {'question1': 'next'}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'rows.jsonl'
            path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
            self.assertEqual(read_jsonl(path), rows)

    def test_scope_threshold_preserves_exact_bypass(self):
        path = Path(__file__).resolve().parents[1] / 'scripts/calibrate_pair_scope.py'
        spec = importlib.util.spec_from_file_location('pair_scope_calibration_test', path)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        examples = [{'kind': kind, 'score': score} for kind, score in
                    [('original', -10.), ('paraphrase', 2.), ('hard_negative', 1.), ('random_negative', 0.)]]
        selected, _ = module.select_threshold(examples)
        self.assertEqual(selected['threshold'], 2.)
        self.assertEqual(selected['positive_recall'], 1.)
        self.assertEqual(selected['utility'], 1.)


if __name__ == '__main__':
    unittest.main()
