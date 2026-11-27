import copy
import unittest

from ai.compare_commonsense import compare


class ComparisonTests(unittest.TestCase):
    def report(self):
        return {"dataset": "PIQA", "context_mode": "original", "sampling_metadata": {"sha256": "same"},
                "details": [{"ind": i, "label": 0, "prediction": 1} for i in range(4)]}

    def test_matches_identities_even_when_reordered_and_counts_repairs(self):
        base = self.report(); candidate = copy.deepcopy(base)
        for r in candidate["details"]: r["prediction"] = 0
        candidate["details"].reverse()
        m = compare(candidate, base)["prediction"]
        self.assertEqual(m["repairs"], 4); self.assertEqual(m["regressions"], 0)
        self.assertEqual(m["paired_exact_p"], .125)

    def test_rejects_changed_questions_labels_protocol_and_duplicate_ids(self):
        base = self.report()
        for mutation in (lambda r: r['sampling_metadata'].update(sha256='other'),
                         lambda r: r.update(context_mode='blank'),
                         lambda r: r['details'][0].update(label=1),
                         lambda r: r['details'][0].update(ind=1)):
            changed = copy.deepcopy(base); mutation(changed)
            with self.assertRaises(ValueError): compare(changed, base)

    def test_repeated_source_identifiers_compare_only_same_row_order(self):
        base = self.report(); base['details'][1].update(ind=0, label=1)
        candidate = copy.deepcopy(base)
        candidate['details'][0]['prediction'] = 0
        self.assertEqual(compare(candidate, base)['prediction']['repairs'], 1)
        candidate['details'].reverse()
        with self.assertRaises(ValueError): compare(candidate, base)


if __name__ == "__main__": unittest.main()
