import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from ai.language import LSTMLanguageModel
from ai.online_facts import FactSession
from ai.span_reader import SpanReader
from ai.text_cache import CachedTextSource, TextEviction
from ai.token_observer import TokenQuery
from ai.versioned_observer import VerifiedFeedback, VersionedFactPipeline
from ai.precision_observer import DetailPolicy


class VersionedObserverTests(unittest.TestCase):
    def pipeline(self, capacity=1, consolidation_weight=0., regional=False):
        torch.manual_seed(6)
        tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "[EOS]": 1, "a": 2, "b": 3, "c": 4, "question": 5}, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        core = LSTMLanguageModel(8, 1, 6).eval().requires_grad_(False)
        core.text_tokenizer = tokenizer
        query = TokenQuery(core.embedding.weight, 4, 6).eval().requires_grad_(False)
        reader = SpanReader(core.embedding.weight, 4, 0.).eval().requires_grad_(False)
        limits = {"max_support": 4, "max_question": 8, "max_span": 2}
        checkpoint = {"hashes": {"core": "same"}, "limits": limits}
        reader_checkpoint = {**checkpoint, "tokenizer_json": tokenizer.to_str(), "threshold": -1e9}
        session = FactSession(core, steps=1, rank=2, replay_capacity=1,
                              consolidation_weight=consolidation_weight)
        region = TokenQuery(core.embedding.weight, 4, 6).eval().requires_grad_(False) if regional else None
        return VersionedFactPipeline(query, tokenizer, checkpoint, reader, reader_checkpoint,
                                     TextEviction(6, 4), session, "same", capacity, "lru", 2,
                                     region=region, stride=1)

    def publish_regional(self, p, version=1, answer='b'):
        keys = torch.zeros(3, 6)
        keys[:, 0] = torch.tensor([-1., 0., 1.])
        with patch.object(p.region, 'vectors', return_value=keys):
            p.publish('source', version, version, f'a a {answer} {answer}',
                      [VerifiedFeedback('question', answer, 4, 5),
                       VerifiedFeedback('a question', 'a', 0, 1)])

    def test_region_cache_requires_requested_range_and_filters_absolute_feedback(self):
        p = self.pipeline(regional=True)
        self.publish_regional(p)
        document = p.query.query([5])
        def vector(direction, fine=False):
            region = torch.zeros(6); region[0] = direction
            return torch.cat((document, region, torch.tensor([float(fine)])))
        tail = p.source.observe(vector(1))
        self.assertEqual((tail.text, tail.token_start, tail.char_start), ('b b', 2, 4))
        self.assertEqual([f.question for f in tail.feedback], ['question'])
        self.assertFalse(p.source.read_log[-1]['cache_hit'])
        self.assertEqual(p.source.observe(vector(1)), tail)
        self.assertTrue(p.source.read_log[-1]['cache_hit'])
        prefix = p.source.observe(vector(-1))
        self.assertEqual(prefix.text, 'a a')
        self.assertFalse(p.source.read_log[-1]['cache_hit'])
        self.assertEqual([f.question for f in prefix.feedback], ['a question'])
        p.source.observe(vector(1, fine=True))
        for direction in (1, -1):
            observed = p.source.observe(vector(direction))
            self.assertTrue(p.source.read_log[-1]['cache_hit'])
            self.assertEqual(observed.text, 'b b' if direction == 1 else 'a a')
            self.assertEqual([f.question for f in observed.feedback], ['question' if direction == 1 else 'a question'])
        self.assertEqual(sum(x['tokens'] for x in p.archive.read_log),
                         sum(x['external_tokens'] for x in p.source.read_log))

    def test_regional_feedback_learning_version_invalidation_and_restore(self):
        p = self.pipeline(regional=True)
        self.publish_regional(p)
        region_vector = torch.zeros(6); region_vector[0] = 1
        with patch.object(p.region, 'query', return_value=region_vector):
            result = p.observe_and_learn('question', fine=False)
            self.assertEqual(result['updates'], 1)
            self.assertEqual(result['verified_feedback_delivered'], 1)
            self.assertEqual(p.source.read_log[-1]['start'], 2)
            self.assertEqual(p.session.observed[-1]['answer'], 'b')
            self.publish_regional(p, 2, 'c')
            self.assertFalse(p.source.packets)
            self.assertNotIn('question', p.session.feedback)
            self.assertEqual(p.generate('question')['status'], 'needs_observation')
            with patch.object(p.region, 'query', return_value=-region_vector):
                hidden = p.observe_and_learn('question', fine=False)
                self.assertEqual(hidden['updates'], 0)
                self.assertEqual(hidden['status'], 'needs_observation')
            self.assertEqual(p.observe_and_learn('question', fine=False)['updates'], 1)
            self.assertEqual(p.session.observed[-1]['answer'], 'c')
        with tempfile.TemporaryDirectory() as directory:
            saved = Path(directory) / 'pipeline'
            p.save(saved, 'same', {'region': 'same'})
            restored = self.pipeline(regional=True)
            restored.restore(saved, 'same', {'region': 'same'})
            self.assertEqual(restored.generate('question'), p.generate('question'))
            self.assertEqual(restored.session.updates, p.session.updates)
            with patch.object(restored.archive, 'observe', side_effect=AssertionError('Unexpected retrieval')):
                restored.session.feedback.clear(); restored.session.observed.clear()
                self.assertEqual(restored.generate('question'), p.generate('question'))
            wrong = self.pipeline()
            with self.assertRaisesRegex(ValueError, 'region configuration'):
                wrong.restore(saved, 'same', {'region': 'same'})

    def test_region_precision_uses_both_queries_and_only_delivered_feedback(self):
        p = self.pipeline(regional=True)
        self.publish_regional(p)
        p.detail_policy = DetailPolicy(12, 4).eval()
        p.detail_checkpoint = {'threshold': 0.}
        region_vector = torch.zeros(6); region_vector[0] = -1
        def decide(vector, statistics):
            self.assertEqual(tuple(vector.shape), (1, 12))
            torch.testing.assert_close(vector[0, 6:], region_vector)
            self.assertEqual(len(p.source.read_log), 1)
            self.assertFalse(p.source.read_log[0]['fine'])
            self.assertEqual(p.session.updates, 0)
            return torch.tensor([1.])
        with patch.object(p.region, 'query', return_value=region_vector), \
                patch.object(p.detail_policy, 'forward', side_effect=decide):
            result = p.observe_and_learn('question')
        self.assertTrue(result['upgrade'])
        self.assertEqual(result['reader_evidence_tokens'], 6)
        self.assertEqual(result['updates'], 1)
        self.assertEqual(p.session.observed[-1]['answer'], 'b')

    def test_feedback_requires_delivered_span_and_cache_short_read_hides_full_feedback(self):
        p = self.pipeline()
        p.publish("source", 1, 1, "a a b b", [VerifiedFeedback("question", "b", 4, 5)])
        before = p.session.updates
        coarse = p.observe_and_learn("question", fine=False)
        self.assertEqual(coarse["updates"], 0)
        self.assertEqual(coarse["verified_feedback_delivered"], 0)
        fine = p.observe_and_learn("question", fine=True)
        self.assertEqual(fine["updates"], 1)
        query = torch.cat((p.query.query([5]), torch.tensor([0.])))
        self.assertFalse(p.source.observe(query).feedback)
        self.assertEqual(p.session.updates, before + 1)
        self.assertEqual(p.observe_and_learn("question")["updates"], 0)

    def test_new_source_version_invalidates_cache_replay_and_stale_generation(self):
        p = self.pipeline()
        p.publish("source", 1, 1, "a a b b", [VerifiedFeedback("question", "b", 4, 5)])
        p.observe_and_learn("question")
        self.assertTrue(p.source.packets)
        p.publish("source", 2, 2, "a a c c", [VerifiedFeedback("question", "c", 4, 5)])
        self.assertFalse(p.source.packets)
        self.assertNotIn("question", p.session.feedback)
        self.assertEqual(p.generate("question")["status"], "needs_observation")
        hidden = p.observe_and_learn("question", fine=False)
        self.assertEqual(hidden["status"], "needs_observation")
        self.assertEqual(hidden["updates"], 0)
        learned = p.observe_and_learn("question")
        self.assertTrue(learned["recheck"])
        self.assertEqual(learned["status"], "current")
        self.assertEqual(p.session.feedback["question"]["version"], 2)
        self.assertEqual(p.archive.read_log[-1]["version"], 2)

    def test_eviction_and_old_delivery_do_not_erase_version_watermarks(self):
        p = self.pipeline()
        p.publish("source", 3, 1, "a a b b")
        p.publish("other", 1, 2, "b b a a")
        vector = torch.cat((p.query.query([5]), torch.tensor([1.])))
        p.source.observe(vector, 0)
        p.source.observe(vector, 1)
        self.assertNotIn(0, p.source.packets)
        with self.assertRaises(ValueError): p.publish("source", 2, 3, "c c")
        with self.assertRaises(ValueError): p.publish("source", 4, 1, "c c")
        packet = p.source.observe(vector, 0)
        self.assertEqual(packet.version, 3)
        self.assertEqual(packet.tokens, [2, 2, 3, 3])

    def test_cache_detects_archive_update_even_without_explicit_invalidation(self):
        p = self.pipeline()
        p.archive.publish("source", 1, 1, "a a b b")
        vector = torch.cat((p.query.query([5]), torch.tensor([1.])))
        p.source.observe(vector)
        p.archive.publish("source", 2, 2, "c c b b")
        packet = p.source.observe(vector)
        self.assertEqual(packet.version, 2)
        self.assertEqual(packet.tokens, [4, 4, 3, 3])
        self.assertFalse(p.source.read_log[-1]["cache_hit"])

    def test_rejects_wrong_spans_and_legacy_append(self):
        p = self.pipeline()
        with self.assertRaises(ValueError): p.publish("source", 1, 1, "a a", [VerifiedFeedback("question", "b", 0, 1)])
        self.assertFalse(p.archive.event_count)
        with self.assertRaises(ValueError): p.archive.append("a a", torch.tensor([2, 2]))

    def test_feedback_eviction_preserves_source_version_and_generation_uses_parameters(self):
        p = self.pipeline()
        p.publish("source", 3, 1, "a a b b", [VerifiedFeedback("question", "b", 4, 5),
                                               VerifiedFeedback("a question", "b", 6, 7)])
        p.observe_and_learn("question")
        p.observe_and_learn("a question")
        self.assertNotIn("question", p.session.feedback)
        self.assertIn("question", p.provenance)
        expected = p.generate("question")
        p.session.observed.clear()
        p.session.feedback.clear()
        with patch.object(p.archive, "observe", side_effect=AssertionError("Generation must not read labels")):
            self.assertEqual(p.generate("question"), expected)
        with self.assertRaises(ValueError): p.publish("source", 2, 2, "c c")

    def test_low_level_publication_also_retires_old_replay_before_updates(self):
        p = self.pipeline()
        p.publish("source", 1, 1, "a a b b", [VerifiedFeedback("question", "b", 4, 5)])
        p.observe_and_learn("question")
        p.archive.publish("source", 2, 2, "a a c c", [VerifiedFeedback("question", "c", 4, 5)])
        self.assertIn("question", p.session.feedback)
        p.observe_and_learn("question", fine=False)
        self.assertNotIn("question", p.session.feedback)
        self.assertEqual(p.generate("question")["status"], "needs_observation")
        self.assertEqual(set(p.archive.metadata("source")), {"source_id", "version", "arrived_at"})

    def test_restore_preserves_stale_gate_and_optimizer_with_cold_cache(self):
        p = self.pipeline()
        p.publish("source", 1, 1, "a a b b", [VerifiedFeedback("question", "b", 4, 5)])
        p.observe_and_learn("question")
        p.publish("source", 2, 2, "a a c c", [VerifiedFeedback("question", "c", 4, 5)])
        with tempfile.TemporaryDirectory() as directory:
            saved = Path(directory) / "session"
            p.save(saved, "same", {"query": "test"})
            restored = self.pipeline()
            restored.restore(saved, "same", {"query": "test"})
            self.assertEqual(restored.generate("question"), p.generate("question"))
            self.assertFalse(restored.source.packets)
            restored.observe_and_learn("question")
            p.observe_and_learn("question")
            for name, value in p.session.adapter.state_dict().items():
                torch.testing.assert_close(value, restored.session.adapter.state_dict()[name], rtol=0, atol=0)
            self.assertEqual(restored.generate("question"), p.generate("question"))
            with self.assertRaises(ValueError): self.pipeline().restore(saved, "same", {"query": "different"})

    def test_refresh_requires_delivered_feedback_evicted_replay_and_mismatch(self):
        p = self.pipeline()
        p.refresh_forgotten = True
        p.publish("source", 1, 1, "a a b b", [VerifiedFeedback("question", "b", 4, 5),
                                               VerifiedFeedback("a question", "b", 6, 7)])
        p.observe_and_learn("question")
        p.observe_and_learn("a question")
        self.assertNotIn("question", p.session.feedback)
        with patch.object(p.session, "generate", return_value="c"):
            self.assertEqual(p.observe_and_learn("question", fine=False)["updates"], 0)
            refreshed = p.observe_and_learn("question")
            self.assertTrue(refreshed["refreshed_forgotten"])
            self.assertEqual(refreshed["updates"], 1)
            self.assertEqual(p.observe_and_learn("question")["updates"], 0)
        p.session.feedback.clear()
        with patch.object(p.session, "generate", return_value="b"):
            self.assertEqual(p.observe_and_learn("question")["updates"], 0)

    def test_missing_correction_feedback_stays_stale_until_later_annotation(self):
        p = self.pipeline()
        p.refresh_forgotten = True
        p.publish("source", 1, 1, "a a b b", [VerifiedFeedback("question", "b", 4, 5)])
        p.observe_and_learn("question")
        p.publish("source", 2, 2, "a a c c")
        pending = p.observe_and_learn("question")
        self.assertEqual(pending["status"], "needs_observation")
        self.assertEqual(pending["answer"], "")
        self.assertEqual(pending["updates"], 0)
        self.assertNotIn("question", p.session.feedback)
        self.assertEqual(p.provenance["question"]["version"], 1)
        p.publish("source", 3, 3, "a a c c", [VerifiedFeedback("question", "c", 4, 5)])
        learned = p.observe_and_learn("question")
        self.assertEqual(learned["updates"], 1)
        self.assertEqual(learned["version"], 3)
        self.assertEqual(learned["status"], "current")

    def test_refresh_configuration_and_evicted_replay_survive_restore(self):
        p = self.pipeline()
        p.refresh_forgotten = True
        p.publish("source", 1, 1, "a a b b", [VerifiedFeedback("question", "b", 4, 5),
                                               VerifiedFeedback("a question", "b", 6, 7)])
        p.observe_and_learn("question")
        p.observe_and_learn("a question")
        with tempfile.TemporaryDirectory() as directory:
            saved = Path(directory) / "session"
            p.save(saved, "same", {})
            with self.assertRaises(ValueError): self.pipeline().restore(saved, "same", {})
            restored = self.pipeline()
            restored.refresh_forgotten = True
            restored.restore(saved, "same", {})
            self.assertNotIn("question", restored.session.feedback)
            for pipeline in (p, restored):
                with patch.object(pipeline.session, "generate", return_value="c"):
                    self.assertEqual(pipeline.observe_and_learn("question")["updates"], 1)
            for name, value in p.session.adapter.state_dict().items():
                torch.testing.assert_close(value, restored.session.adapter.state_dict()[name], rtol=0, atol=0)

    def test_pipeline_restore_rejects_changed_consolidation_configuration(self):
        p = self.pipeline(consolidation_weight=.1)
        p.publish("source", 1, 1, "a a b b", [VerifiedFeedback("question", "b", 4, 5)])
        p.observe_and_learn("question")
        with tempfile.TemporaryDirectory() as directory:
            saved = Path(directory) / "session"
            p.save(saved, "same", {})
            with self.assertRaises(ValueError): self.pipeline().restore(saved, "same", {})
            restored = self.pipeline(consolidation_weight=.1)
            restored.restore(saved, "same", {})
            self.assertEqual(restored.session.consolidation.intervals, 1)
            self.assertEqual(restored.generate("question"), p.generate("question"))


if __name__ == "__main__": unittest.main()
