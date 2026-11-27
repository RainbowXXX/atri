from collections import Counter
import random
import unittest

from ai.qa import PairedEpochSampler


class QASamplingTests(unittest.TestCase):
    def test_every_question_and_available_mode_per_cycle(self):
        sampler=PairedEpochSampler([True,False,True,False],random.Random(14))
        expected=Counter({(0,False):1,(0,True):1,(1,False):2,
                          (2,False):1,(2,True):1,(3,False):2})
        for cycle in range(5):
            self.assertEqual(Counter(sampler.sample() for _ in range(8)),expected)
            self.assertEqual(sampler.cycles,cycle+1)
            self.assertEqual(sampler.cursor,8)

    def test_interruption_at_any_cursor_including_cycle_boundary(self):
        for stop in range(15):
            rng=random.Random(83)
            sampler=PairedEpochSampler([True,False,True],rng)
            for _ in range(stop):
                sampler.sample()
            state=sampler.state_dict()
            saved_rng=rng.getstate()
            expected=[sampler.sample() for _ in range(31)]
            restored_rng=random.Random();restored_rng.setstate(saved_rng)
            restored=PairedEpochSampler([True,False,True],restored_rng)
            restored.load_state_dict(state)
            self.assertEqual([restored.sample() for _ in range(31)],expected)
            self.assertEqual(restored_rng.getstate(),rng.getstate())
            self.assertEqual(restored.state_dict(),sampler.state_dict())

    def test_invalid_population_and_corrupt_state_rejected(self):
        with self.assertRaises(ValueError):
            PairedEpochSampler([],random.Random(4))
        sampler=PairedEpochSampler([True,False],random.Random(4))
        for state in [dict(order=[0,1,1,3],cursor=2,cycles=1),
                      dict(order=[0,1,2,3],cursor=5,cycles=1),
                      dict(order=[0,1,2,3],cursor=0,cycles=0),
                      dict(order=[],cursor=0,cycles=1),
                      dict(order=[],cursor=True,cycles=0)]:
            with self.assertRaises(ValueError):
                sampler.load_state_dict(state)
