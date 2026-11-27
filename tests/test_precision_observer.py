import unittest

import torch

from ai.precision_observer import (DetailPolicy, PrecisionTextSource, choose_threshold,
                                   example_from_packet, random_budget_metrics, read_packets,
                                   labeled_utility_bound, select_mode, upgrade_outcomes,
                                   utility_metrics)
from ai.span_reader import SpanReader


class PrecisionObserverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer, models, pre_tokenizers

        cls.tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "one": 1, "two": 2,
                                                   "three": 3, "four": 4, "what": 5}))
        cls.tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

    def source(self):
        class Query:
            width = 4

            def key(self, feature):
                return feature[:4]

        return PrecisionTextSource(Query(), self.tokenizer, 2, 4)

    def test_vector_controls_delivered_text_and_charged_tokens(self):
        source = self.source()
        vector = torch.tensor([1., 0., 0., 0., 0.])
        self.assertIsNone(source.observe(vector))
        source.append("one two three four", torch.tensor([1., 0., 0., 0.]))
        coarse = source.observe(vector)
        self.assertEqual(coarse.text, "one two")
        self.assertEqual(coarse.tokens, [1, 2])
        fine = source.observe(torch.tensor([1., 0., 0., 0., 1.]), coarse.source)
        self.assertEqual(fine.text, "one two three four")
        self.assertEqual(sum(x["tokens"] for x in source.read_log), 6)
        example = example_from_packet("what", coarse, self.tokenizer, 10)
        self.assertEqual(example["tokens"], [1, 2])
        self.assertNotIn("three", example["text"])
        self.assertEqual(example["answer"], "")
        with self.assertRaises(ValueError):
            source.observe(vector[:-1])

    def test_threshold_includes_repeated_coarse_cost(self):
        records = [{"answer": "two", "coarse": {"answer": "", "tokens": 2, "accepted": False},
                    "fine": {"answer": "two", "tokens": 4, "accepted": True}},
                   {"answer": "one", "coarse": {"answer": "one", "tokens": 2, "accepted": True},
                    "fine": {"answer": "one", "tokens": 4, "accepted": True}}]
        utility, threshold, metrics = choose_threshold([.9, .1], records, .1)
        self.assertEqual(threshold, .1)
        self.assertEqual(metrics["reader_evidence_tokens"], 8)
        self.assertEqual(metrics["exact_match"], 1.)
        self.assertAlmostEqual(utility, .9)
        both = utility_metrics(records, [True, True], .1)
        self.assertEqual(both["token_ratio_to_full"], 1.5)

    def test_statistics_do_not_include_unread_suffix(self):
        torch.manual_seed(1)
        source = self.source()
        source.append("one two three four", torch.tensor([1., 0., 0., 0.]))
        packet = source.observe(torch.tensor([1., 0., 0., 0., 0.]))
        model = SpanReader(torch.randn(6, 8), 4, 0.).eval()
        limits = {"max_support": 4, "max_question": 4, "max_span": 2}
        first = read_packets(model, ["what"], [packet], self.tokenizer, limits, 0., "cpu", 1)[0]
        source._texts[0] = "one two four three"
        second_packet = source.observe(torch.tensor([1., 0., 0., 0., 0.]))
        second = read_packets(model, ["what"], [second_packet], self.tokenizer, limits, 0., "cpu", 1)[0]
        self.assertEqual(first, second)
        self.assertEqual(len(first["statistics"]), 11)
        policy = DetailPolicy(4, 8)
        output = policy(torch.zeros(1, 4), torch.tensor([first["statistics"]]))
        self.assertTrue(torch.isfinite(output).all())

    def test_unbounded_scores_and_ties_match_exhaustive_calibration(self):
        records = [{"answer": "one", "coarse": {"answer": "", "tokens": 2, "accepted": False},
                    "fine": {"answer": "one", "tokens": 4, "accepted": True}} for _ in range(3)]
        scores = [-15., -15., 20.]
        utility, threshold, metrics = choose_threshold(scores, records, .1)
        self.assertLess(threshold, -15.)
        self.assertEqual(metrics["upgrade_rate"], 1.)
        self.assertAlmostEqual(utility, metrics["utility"])
        exhaustive = [utility_metrics(records, [score > value for score in scores], .1)["utility"]
                      for value in (-16., -15., 20.)]
        self.assertAlmostEqual(utility, max(exhaustive))

    def test_random_expectation_matches_budget_including_short_sources(self):
        records = [{"answer": "one", "coarse": {"answer": "", "tokens": 2, "accepted": False},
                    "fine": {"answer": "one", "tokens": 4, "accepted": True}},
                   {"answer": "one", "coarse": {"answer": "one", "tokens": 2, "accepted": True},
                    "fine": {"answer": "one", "tokens": 6, "accepted": True}},
                   {"answer": "one", "coarse": {"answer": "one", "tokens": 2, "accepted": True},
                    "fine": {"answer": "one", "tokens": 2, "accepted": True}}]
        expected = random_budget_metrics(records, [True, False, False], .1)
        self.assertAlmostEqual(expected["eligible_upgrade_probability"], .4)
        self.assertAlmostEqual(expected["reader_evidence_tokens"], 10.)
        self.assertAlmostEqual(expected["exact_match"], .8)

    def test_real_retrieval_selection_excludes_oracle_labels(self):
        cache = {"query": torch.tensor([[1.], [2.]]), "statistics": torch.zeros(2, 11),
                 "records": [{"id": "x", "mode": "learned"}, {"id": "x", "mode": "oracle"}]}
        selected = select_mode(cache, "learned")
        self.assertEqual(selected["query"].tolist(), [[1.]])
        self.assertEqual(len(selected["records"]), 1)

    def test_diagnostic_bound_avoids_harm_and_unproductive_rereads(self):
        records = [{"answer": "one", "coarse": {"answer": old, "tokens": 2, "accepted": bool(old)},
                    "fine": {"answer": new, "tokens": 4, "accepted": bool(new)}}
                   for old, new in (("", "one"), ("one", ""), ("one", "one"), ("", ""))]
        self.assertEqual(upgrade_outcomes(records, [True] * 4),
                         {"repairs": 1, "regressions": 1, "both_correct": 1, "both_wrong": 1})
        bound = labeled_utility_bound(records, .1)
        self.assertAlmostEqual(bound["exact_match"], .75)
        self.assertEqual(bound["reader_evidence_tokens"], 12)
        self.assertGreaterEqual(bound["utility"], utility_metrics(records, [False] * 4, .1)["utility"])


if __name__ == "__main__":
    unittest.main()
