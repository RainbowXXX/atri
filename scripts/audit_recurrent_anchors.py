"""Audit recurrent token anchors, saved adaptation, and old-knowledge tradeoffs."""

import argparse
import json
from pathlib import Path
import random

import torch

from ai.equivalence_query import identity
from ai.generate import load_core
from ai.online_facts import FactSession
from ai.qa import normalized, read_split
from ai.semantic_observer import device_for
from ai.train_semantics import digest


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Fresh audit output required')
    torch.set_num_threads(2)
    comparisons, hashes = {}, {}
    probes = 0
    max_full_sequence_probability_difference = 0.
    truths = {'Which body system circulates blood?': 'cardiovascular system',
              'What is competition between different species called?': 'interspecific competition',
              'Which force pulls objects toward the Earth?': 'gravity'}
    for seed, old_prefix in ((42, 'recurrent-meta-zero'), (43, 'recurrent-meta-zero43')):
        path = Path(f'results/recurrent-anchors{seed}-science.json')
        report = read(path)
        old = read(f'results/{old_prefix}-science.json')
        config = report['config']
        protocol_path = Path(config['run']) / 'protocol.json'
        protocol = read(protocol_path)
        assert digest(protocol_path) == report['protocol_sha256']
        core = load_core(Path(protocol['config']['core']), device_for(args.device)).requires_grad_(False)
        assert digest(Path(protocol['config']['core'])) == protocol['core_sha256']
        original = read(config['feedback_report'])
        assert original['component_hashes']['core'] == protocol['core_sha256']
        assert digest(Path(config['feedback_report'])) == report['feedback_report_sha256'] == old['feedback_report_sha256']
        rewrites = read(config['rewrites'])
        assert digest(Path(config['rewrites'])) == report['rewrites_sha256'] == old['rewrites_sha256']
        blocked = {identity(r['question']) for e in original['records'] for r in e['final']}
        blocked |= {identity(q) for q in rewrites['rewrites'].values()}
        blocked |= {identity(q) for q in rewrites['nearby_unrelated']}
        train_path = Path(protocol['config']['data']) / 'train.jsonl'
        assert digest(train_path) == report['anchor_train_sha256']
        eligible = [r for r in read_split(train_path.parent, 'train') if identity(r['question']) not in blocked]
        selected = random.Random(config['anchor_seed']).sample(eligible, config['anchor_questions'])
        assert [r['id'] for r in selected] == report['anchor_question_ids']
        assert [r['question'] for r in selected] == report['anchor_questions']
        core_before = {k: v.clone() for k, v in core.state_dict().items()}
        source_sessions = {e['episode']: Path(e['saved_session']) / 'facts.pt' for e in original['records']}
        restored = {}
        anchor_bytes = None
        session_hashes = {}
        for row in report['records']:
            key = row['episode'], row['kind']
            if key not in restored:
                saved_path = Path(row['saved_session'])
                session_hashes[str(saved_path)] = digest(saved_path)
                session = FactSession.load(core, saved_path, protocol['core_sha256'])
                before = {k: v.clone() for k, v in session.adapter.state_dict().items()}
                feedback = torch.load(source_sessions[row['episode']], map_location=session.device, weights_only=True)
                assert digest(source_sessions[row['episode']]) == report['feedback_sessions_sha256'][str(source_sessions[row['episode']])]
                assert session.observed == feedback['observed']
                assert session.steps == feedback['steps'] == config['inner_steps']
                assert session.updates == feedback['updates']
                assert session.replay_capacity == feedback['replay_capacity']
                assert session.anchor_weight == config['anchor_weight'] == 1
                assert session.anchor_batch == config['anchor_batch']
                assert len(session.anchors) == 2 * len(selected)
                helper = FactSession(core, 'frozen')
                with torch.no_grad():
                    for anchor, (question, variant) in zip(session.anchors,
                        [(r['question'], variant) for r in selected for variant in ('exact', 'wrapped')], strict=True):
                        prefix = helper.prefix(question, variant)
                        assert anchor['inputs'][0, :len(prefix)].tolist() == prefix
                        assert anchor['start'] == len(prefix) - 1
                        hidden = core.hidden_advance(anchor['inputs'])[0][:, anchor['start']:]
                        probabilities = core.head(hidden).softmax(-1)
                        max_full_sequence_probability_difference = max(max_full_sequence_probability_difference,
                            (probabilities - anchor['probabilities']).abs().max().item())
                        # Original anchors use incremental generation. Audit that
                        # path exactly; full-sequence cuDNN rounding can differ.
                        state = None
                        incremental = []
                        for position in range(len(prefix) - 1, anchor['inputs'].shape[1]):
                            tokens = (anchor['inputs'][:, :len(prefix)] if state is None
                                      else anchor['inputs'][:, position:position + 1])
                            current, state = core.hidden_advance(tokens, state)
                            incremental.append(core.head(current[:, -1:]).softmax(-1))
                        expected = torch.cat(incremental, 1)
                        torch.testing.assert_close(expected, anchor['probabilities'], rtol=0, atol=0)
                        generated = expected[:, :-1].argmax(-1)
                        assert torch.equal(generated, anchor['inputs'][:, len(prefix):])
                        assert 1 <= probabilities.shape[1] <= config['anchor_tokens']
                anchor_bytes = sum(v.numel() * v.element_size() for a in session.anchors
                                   for v in a.values() if isinstance(v, torch.Tensor))
                session.feedback.clear(); session.observed.clear(); session.anchors = []
                restored[key] = (session, before)
            session, before = restored[key]
            assert session.generate(row['support']) == row['support_answer']
            assert session.generate(row['query']) == row['query_answer']
            probes += 2
        for row in report['nearby_unrelated']:
            session, _ = restored[row['episode'], row['kind']]
            assert session.generate(row['question']) == row['answer']
            assert session.generate(row['question'], use_adapter=False) == row['frozen_answer']
            probes += 2
        assert all(torch.equal(v, core.state_dict()[k]) for k, v in core_before.items())
        for session, before in restored.values():
            assert all(torch.equal(v, session.adapter.state_dict()[k]) for k, v in before.items())
            assert not session.feedback and not session.observed and not session.anchors
        summary = {}
        corrected_ids = {(e['episode'], next(r['id'] for r in e['final'] if r['variant'] == 'exact'))
                         for e in original['records']}
        for kind in ('base', 'candidate', 'control'):
            matching = [r for r in report['records'] if r['kind'] == kind]
            for label, previous in [('old', old), ('anchored', report)]:
                nearby = [r for r in previous['nearby_unrelated'] if r['kind'] == kind]
                known = [r for r in nearby if r['question'] in truths and
                         normalized(r['frozen_answer']) == normalized(truths[r['question']])]
                summary.setdefault(kind, {})[label] = {
                    **previous['measurements'][kind],
                    'original_corrected_fact_answers': sum(
                        normalized(r['support_answer']) == normalized(r['answer'])
                        for r in previous['records'] if r['kind'] == kind and (r['episode'], r['id']) in corrected_ids),
                    'hand_authored_frozen_correct': len(known),
                    'hand_authored_retained': sum(normalized(r['answer']) == normalized(truths[r['question']]) for r in known),
                    'nearby_raw_answer_changes': sum(r['answer'] != r['frozen_answer'] for r in nearby)}
            assert matching
            old_rows = [r for r in old['records'] if r['kind'] == kind]
            assert len(matching) == len(old_rows)
            assert all(all(x[k] == y[k] for k in ('episode', 'id', 'support', 'query', 'answer'))
                       for x, y in zip(matching, old_rows, strict=True))
        comparisons[str(seed)] = {'kinds': summary, 'anchor_tensor_bytes_per_session': anchor_bytes,
                                  'updates_each_kind': sum(s.updates for (e, k), (s, _) in restored.items() if k == 'candidate')}
        hashes[str(seed)] = {'report': digest(path), 'previous': digest(Path(f'results/{old_prefix}-science.json')),
                            'saved_sessions': session_hashes}
    output = {'status': 'passed', 'anchor_selection_reconstructed': True,
              'anchor_targets_verified_as_frozen_causal_predictions': True,
              'same_delivered_feedback_versions_and_update_counts': True,
              'feedback_and_anchor_stores_removed_before_probes': True,
              'all_adapter_and_shared_parameters_unchanged_during_probes': True,
              'saved_session_generation_probes_identical': probes,
              'max_full_sequence_vs_incremental_anchor_probability_difference': max_full_sequence_probability_difference,
              'comparisons': comparisons, 'sha256': hashes,
              'limitation': 'Historical diagnostic rewrites and three hand-authored nearby truths; not commonsense evidence. No replay of all optimization steps; anchors increase compute and protect potentially incorrect base predictions.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps({k: v for k, v in output.items() if k != 'sha256'}, indent=2))


if __name__ == '__main__':
    main()
