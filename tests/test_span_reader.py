import unittest
from types import SimpleNamespace

import torch

from ai.span_reader import (ObservedQA, SpanReader, answer_spans, batch_tensors, calibrate,
                           decode_spans, encode_row, marginal_loss, predictions)


class SpanReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer, models, pre_tokenizers

        cls.tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "water": 1, "freezes": 2,
                                                    "at": 3, "zero": 4, "degrees": 5,
                                                    "what": 6, "temperature": 7}))
        cls.tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

    def test_alignment_and_truncation(self):
        row = {"id": "x", "question": "what temperature", "support": "water freezes at zero degrees", "answer": "zero degrees"}
        full = encode_row(row, self.tokenizer, 10, 10, 3)
        self.assertEqual(full["spans"], [(4, 5)])
        truncated = encode_row(row, self.tokenizer, 4, 10, 3)
        self.assertEqual(truncated["spans"], [])
        encoding = self.tokenizer.encode("water")
        self.assertEqual(answer_spans("water", "", encoding, 3), [])
        self.assertEqual(answer_spans("water", "wat", encoding, 3), [])

    def test_decoder_rejects_reversed_long_and_null_spans(self):
        start = torch.tensor([[100., 1., 5., 0.]])
        end = torch.tensor([[100., 10., 0., 3.]])
        a, b, margin = decode_spans(start, end, 2)
        self.assertEqual((a.item(), b.item()), (1, 1))
        self.assertEqual(margin.item(), -189.)

    def test_padding_and_answer_independence(self):
        torch.manual_seed(1)
        model = SpanReader(torch.randn(8, 12), 4, 0.).eval()
        rows = [{"id": "x", "question": "what", "support": "water freezes", "answer": "water"},
                {"id": "y", "question": "what temperature", "support": "water freezes at zero degrees", "answer": "zero"}]
        examples = [encode_row(row, self.tokenizer, 10, 10, 3) for row in rows]
        together = predictions(model, examples, "cpu", 2, 3)
        separate = predictions(model, examples, "cpu", 1, 3)
        for a, b in zip(together, separate, strict=True):
            self.assertEqual(a["span_text"], b["span_text"])
            self.assertAlmostEqual(a["margin"], b["margin"], places=5)
        changed = encode_row({**rows[0], "answer": "degrees"}, self.tokenizer, 10, 10, 3)
        without_label = predictions(model, [changed], "cpu", 1, 3)[0]
        self.assertEqual(without_label["span_text"], together[0]["span_text"])
        self.assertAlmostEqual(without_label["margin"], together[0]["margin"], places=5)

    def test_null_training_and_frozen_embedding(self):
        model = SpanReader(torch.randn(8, 12), 4, 0.)
        example = encode_row({"id": "x", "question": "what", "support": "water freezes", "answer": "zero"},
                             self.tokenizer, 10, 10, 3)
        start, end = model(*batch_tensors([example], "cpu"))
        loss = marginal_loss(start, end, [example])
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNone(model.embedding.weight.grad)
        self.assertIsNotNone(model.no_span[0].weight.grad)
        self.assertIsNotNone(model.reasoner.weight_ih_l0.grad)

    def test_calibration_uses_strict_threshold_and_ties(self):
        pos = [{"margin": 2., "span_text": "water", "answer": "water"},
               {"margin": 0., "span_text": "zero", "answer": "water"}]
        neg = [{"margin": 0.}, {"margin": 1.}]
        score, threshold, metrics = calibrate(pos, neg)
        self.assertEqual(threshold, 1.)
        self.assertEqual(score, .75)
        self.assertEqual(metrics, {"positive_em": .5, "mismatched_rejection": 1.})

    def test_runtime_composition_consumes_only_explicit_evidence(self):
        class Source:
            core = SimpleNamespace(text_tokenizer=self.tokenizer)
            max_support = 10

            def __init__(inner):
                inner.texts = []

            def ingest(inner, text):
                inner.texts.append(text)

            def observe(inner, question, budget):
                self.assertEqual(question, "what temperature")
                return [(0, inner.texts[0], 1.)] if inner.texts else []

        class Reader:
            tokenizer = self.tokenizer
            checkpoint = {"limits": {"max_support": 10}}

            def read(inner, question, text):
                self.assertEqual(question, "what temperature")
                self.assertEqual(text, "water freezes at zero degrees")
                return {"answer": "zero degrees", "accepted": True}

        pipeline = ObservedQA(Source(), Reader())
        self.assertFalse(pipeline.answer("what temperature")["accepted"])
        pipeline.ingest("water freezes at zero degrees")
        self.assertEqual(pipeline.answer("what temperature")["answer"], "zero degrees")


if __name__ == "__main__":
    unittest.main()
