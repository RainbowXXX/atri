import argparse
import copy
from pathlib import Path
import tempfile
import unittest

import torch

from ai.meta_facts import correction_tasks, example, exclude_task_questions, fresh, load_initialization, meta_update, save_initialization, tasks
import test_online_facts


class MetaFactTests(unittest.TestCase):
    def test_correction_is_distinct_deterministic_and_query_uses_latest_target(self):
        core = test_online_facts.OnlineFactTests().core()
        args = self.config()
        original = [[{'id': '0', 'support': 'where a?', 'query': 'where c?', 'answer': 'b'},
                     {'id': '1', 'support': 'where b?', 'query': 'where a?', 'answer': 'c'}]]
        task = list(correction_tasks(original, ['a', 'b', 'c'], 9))[0]
        self.assertEqual(task, list(correction_tasks(original, ['a', 'b', 'c'], 9))[0])
        self.assertFalse(any('corrected_answer' in r for r in original[0]))
        self.assertEqual(sum('corrected_answer' in r for r in task), 1)
        self.assertEqual(next(r['corrected_answer'] for r in task if 'corrected_answer' in r), 'a')
        repeated = list(correction_tasks(original, ['a', 'b', 'c'], 9, repeat_feedback=True))[0]
        self.assertEqual([r['id'] for r in task if 'corrected_answer' in r],
                         [r['id'] for r in repeated if 'corrected_answer' in r])
        self.assertTrue(all(r['answer'] == r['corrected_answer'] for r in repeated if 'corrected_answer' in r))
        initial = test_online_facts.FactSession(core, 'recurrent', rank=4).adapter
        reference = fresh(core, initial.state_dict(), args)
        for row in task:
            reference.observe_feedback(row['support'], row['answer'], version=1)
        for row in task:
            if 'corrected_answer' in row:
                reference.observe_feedback(row['support'], row['corrected_answer'], version=2)
                self.assertEqual(reference.feedback[row['support']]['version'], 2)
        expected = sum(reference.example_loss(example(reference, r['query'],
                       r.get('corrected_answer', r['answer']))) for r in task) / len(task)
        actual, updates = meta_update(core, initial, torch.optim.SGD(initial.parameters(), lr=.01), task, args, True)
        self.assertAlmostEqual(actual, expected.item())
        self.assertEqual(updates, 6)

    def config(self):
        return argparse.Namespace(rank=4, inner_lr=.01, inner_steps=2, adapter_seed=7, facts=2)

    def test_first_order_gradient_matches_independent_adapted_query(self):
        core = test_online_facts.OnlineFactTests().core()
        args = self.config()
        initial = fresh(core, test_online_facts.FactSession(core, 'recurrent', rank=4).adapter.state_dict(), args).adapter
        task = [{'support': 'where a?', 'query': 'where c?', 'answer': 'b'},
                {'support': 'where b?', 'query': 'where a?', 'answer': 'c'}]
        original = copy.deepcopy(initial.state_dict())
        weights = copy.deepcopy(core.state_dict())
        reference = fresh(core, original, args)
        for row in task:
            reference.observe_feedback(row['support'], row['answer'])
        reference.optimizer.zero_grad(set_to_none=True)
        loss = sum(reference.example_loss(example(reference, r['query'], r['answer'])) for r in task) / len(task)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reference.adapter.parameters(), 1.)
        expected = [p.grad.clone() for p in reference.adapter.parameters()]
        optimizer = torch.optim.SGD(initial.parameters(), lr=.03)
        reported, updates = meta_update(core, initial, optimizer, task, args, True)
        self.assertAlmostEqual(reported, loss.item())
        self.assertEqual(updates, 4)
        for (key, actual), grad in zip(initial.state_dict().items(), expected, strict=True):
            torch.testing.assert_close(actual, original[key] - .03 * grad)
        for key, value in core.state_dict().items():
            torch.testing.assert_close(value, weights[key], rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in core.parameters()))

    def test_synthetic_tasks_reproducible_disjoint_and_distinct_answers(self):
        pairs = [{'id': str(i), 'question1': a, 'question2': b} for i, (a, b) in enumerate(
            [('where a?', 'where b?'), ('where b?', 'where c?'), ('why a?', 'why b?')])]
        a = list(tasks(pairs, ['a', 'b', 'c'], 5, 2, 2))
        self.assertEqual(a, list(tasks(pairs, ['a', 'b', 'c'], 5, 2, 2)))
        for task in a:
            self.assertEqual(len({r['answer'] for r in task}), 2)
            self.assertEqual(len({r[k] for r in task for k in ('support', 'query')}), 4)
        heldout = exclude_task_questions(pairs, {'tasks': [[{'support': '  WHERE A? ', 'query': 'where c?'}]]})
        self.assertEqual([r['id'] for r in heldout], ['2'])
        with self.assertRaises(ValueError):
            exclude_task_questions(pairs, {})

    def test_initialization_provenance_and_fresh_optimizer(self):
        core = test_online_facts.OnlineFactTests().core()
        args = self.config()
        args.tokenizer_json = core.text_tokenizer.to_str()
        session = test_online_facts.FactSession(core, 'recurrent', rank=4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'init.pt'
            save_initialization(path, session.adapter, args, 'hash')
            loaded = load_initialization(path, core, 'hash')
            other = fresh(core, loaded['adapter'], args)
            self.assertEqual(other.optimizer.state_dict()['state'], {})
            other.observe_feedback('where a?', 'b')
            untouched = fresh(core, loaded['adapter'], args)
            for key, value in session.adapter.state_dict().items():
                torch.testing.assert_close(value, untouched.adapter.state_dict()[key], rtol=0, atol=0)
            with self.assertRaises(ValueError):
                load_initialization(path, core, 'changed')

    def test_zero_output_meta_update_learns_basis_then_session_changes_recurrence(self):
        core = test_online_facts.OnlineFactTests().core()
        args = self.config()
        initial = test_online_facts.FactSession(core, 'recurrent', rank=4).adapter
        initial.up.requires_grad_(False)
        down_before = initial.down.weight.detach().clone()
        task = [{'support': 'where a?', 'query': 'where c?', 'answer': 'b'},
                {'support': 'where b?', 'query': 'where a?', 'answer': 'c'}]
        optimizer = torch.optim.AdamW(initial.down.parameters(), lr=.01)
        meta_update(core, initial, optimizer, task, args, True)
        self.assertFalse(torch.equal(down_before, initial.down.weight))
        self.assertEqual(torch.count_nonzero(initial.up.weight), 0)
        session = fresh(core, initial.state_dict(), args)
        self.assertTrue(all(p.requires_grad for p in session.adapter.parameters()))
        tokens = torch.tensor([session.prefix('where a?')])
        with torch.no_grad():
            expected, original = core.hidden_advance(tokens)
            actual, state = session.hidden_advance(tokens)
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        torch.testing.assert_close(original[-1][1], state[-1][1], rtol=0, atol=0)
        session.observe_feedback('where a?', 'b')
        with torch.no_grad():
            _, changed = session.hidden_advance(tokens)
        self.assertFalse(torch.equal(original[-1][1], changed[-1][1]))


if __name__ == '__main__':
    unittest.main()
