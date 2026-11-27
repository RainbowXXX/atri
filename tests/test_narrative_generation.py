import unittest

import torch

from ai.narrative_generation import greedy_batch


class NarrativeGenerationTests(unittest.TestCase):
    def test_finished_row_stays_finished_when_other_row_continues(self):
        class Core:
            def advance(self, tokens, state=None):
                step = 0 if state is None else state
                choices = ([0, 4], [4, 4], [4, 0])[step]
                logits = torch.zeros(2, 1, 5)
                for i, token in enumerate(choices):
                    logits[i, 0, token] = 1
                return logits, step + 1

        generated, ended = greedy_batch(Core(), torch.tensor([[2], [3]]), 0, 5)
        self.assertEqual(generated, [[], [4, 4]])
        self.assertEqual(ended, [True, True])
        generated, ended = greedy_batch(Core(), torch.tensor([[2], [3]]), 0, 1)
        self.assertEqual(generated, [[], [4]])
        self.assertEqual(ended, [True, False])


if __name__ == "__main__":
    unittest.main()
