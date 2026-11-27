import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from ai.provenance_scope import ProvenanceScope
from ai.versioned_observer import VerifiedFeedback
import test_versioned_observer


class FixedScopeQuery(nn.Module):
    width = 2

    def __init__(self):
        super().__init__()
        values = torch.tensor([[-1., 0.], [-1., 0.], [0., 1.], [1., 0.], [0., 1.], [1., 0.]])
        self.embedding = nn.Embedding.from_pretrained(values)

    def query(self, tokens):
        return self.embedding.weight[tokens[0]]


class ProvenanceScopeTests(unittest.TestCase):
    def pipeline(self):
        pipeline = test_versioned_observer.VersionedObserverTests().pipeline()
        pipeline.scope = ProvenanceScope(FixedScopeQuery(), pipeline.tokenizer, .8, 8)
        return pipeline

    def test_unique_semantic_match_unknown_and_ambiguity(self):
        p = self.pipeline()
        records = {'question': {'source_id': 'one', 'version': 1}}
        self.assertEqual(p.scope.resolve('b', records)['question'], 'question')
        self.assertEqual(p.scope.resolve('c', records)['kind'], 'unobserved')
        records['b question'] = {'source_id': 'two', 'version': 1}
        self.assertEqual(p.scope.resolve('b', records)['kind'], 'ambiguous')
        self.assertEqual(p.scope.resolve('question', records)['kind'], 'exact')
        self.assertTrue(all(torch.is_tensor(value) for value in p.scope.keys.values()))
        for threshold in (float('nan'), float('inf'), -1.1, 1.1):
            with self.assertRaises(ValueError):
                ProvenanceScope(FixedScopeQuery(), p.tokenizer, threshold)

    def test_alias_uses_actual_question_and_current_version_without_reading_labels(self):
        p = self.pipeline()
        p.publish('source', 1, 1, 'a a b b', [VerifiedFeedback('question', 'b', 4, 5)])
        p.observe_and_learn('question')
        p.session.observed.clear(); p.session.feedback.clear()
        with patch.object(p.archive, 'observe', side_effect=AssertionError('No reads during generation')), \
                patch.object(p.session, 'generate', return_value='generated') as generate:
            output = p.generate('b')
            self.assertEqual(output['status'], 'current')
            self.assertEqual(output['scope']['question'], 'question')
            generate.assert_called_once_with('b', 'exact')
        p.publish('source', 2, 2, 'a a c c', [VerifiedFeedback('question', 'c', 4, 5)])
        with patch.object(p.session, 'generate', side_effect=AssertionError('Stale adapter invoked')):
            self.assertEqual(p.generate('b')['status'], 'needs_observation')
        updated = p.observe_and_learn('b', fine=True)
        self.assertEqual(updated['updates'], 1)
        self.assertEqual(updated['status'], 'current')
        self.assertEqual(p.session.observed[-1]['question'], 'question')
        self.assertEqual(p.session.observed[-1]['answer'], 'c')
        self.assertNotIn('b', p.provenance)
        self.assertEqual(p.provenance['question']['version'], 2)

    def test_ambiguous_alias_abstains_and_unrelated_uses_frozen_core(self):
        p = self.pipeline()
        p.provenance = {'question': {'source_id': 'one', 'version': 1},
                        'b question': {'source_id': 'two', 'version': 1}}
        with patch.object(p.session, 'generate', return_value='frozen') as generate:
            self.assertEqual(p.generate('b')['status'], 'ambiguous_provenance')
            generate.assert_not_called()
            self.assertEqual(p.generate('c')['answer'], 'frozen')
            generate.assert_called_once_with('c', 'exact', use_adapter=False)

    def test_delivered_actual_question_feedback_precedes_approximate_match(self):
        p = self.pipeline()
        p.publish('source', 1, 1, 'a a b b', [VerifiedFeedback('question', 'b', 4, 5),
                                              VerifiedFeedback('b question', 'a', 0, 1)])
        p.observe_and_learn('question')
        self.assertEqual(p.resolve_question('b question')['question'], 'question')
        result = p.observe_and_learn('b question')
        self.assertEqual(result['updates'], 1)
        self.assertEqual(p.session.observed[-1]['question'], 'b question')
        self.assertEqual(p.session.observed[-1]['answer'], 'a')
        self.assertEqual(p.resolve_question('b question')['kind'], 'exact')

    def test_save_restore_rebuilds_scope_without_answers_and_rejects_threshold_change(self):
        p = self.pipeline()
        p.publish('source', 1, 1, 'a a b b', [VerifiedFeedback('question', 'b', 4, 5)])
        p.observe_and_learn('question')
        p.publish('source', 2, 2, 'a a c c')
        expected = p.generate('b')
        with tempfile.TemporaryDirectory() as directory:
            saved = Path(directory) / 'session'
            p.save(saved, 'same', {'scope': 'fixed'})
            restored = self.pipeline()
            restored.restore(saved, 'same', {'scope': 'fixed'})
            self.assertEqual(restored.generate('b'), expected)
            wrong = self.pipeline(); wrong.scope.threshold = .9
            with self.assertRaisesRegex(ValueError, 'provenance scope'):
                wrong.restore(saved, 'same', {'scope': 'fixed'})
