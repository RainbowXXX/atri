import copy
import unittest

from ai.audit_physical_training import matched_training


class MatchedTrainingTests(unittest.TestCase):
    def pair(self):
        supervised = {k: 'same' for k in ('sampled_task_indices_sha256', 'sampled_replay_tokens_sha256', 'data_sha256', 'initial')}
        supervised.update(unique_training_examples_sampled=12, task_examples_sampled=32, replay_tokens_sampled=100)
        supervised['config'] = {'seed': 42, 'steps': 8, 'output': 'a', 'ranking_weight': 1., 'correct_lm_weight': .1, 'lr': .001}
        replay = copy.deepcopy(supervised)
        replay['config'].update(output='b', ranking_weight=0., correct_lm_weight=0.)
        return supervised, replay

    def test_match_requires_actual_sample_traces_and_zero_label_gradient_weights(self):
        a, b = self.pair()
        self.assertEqual(matched_training(a, b)['unique_training_examples'], 12)
        for change in (lambda r: r.update(sampled_replay_tokens_sha256='other'),
                       lambda r: r['config'].update(lr=.002),
                       lambda r: r['config'].update(correct_lm_weight=.1)):
            changed = copy.deepcopy(b); change(changed)
            with self.assertRaises(ValueError): matched_training(a, changed)


if __name__ == '__main__': unittest.main()
