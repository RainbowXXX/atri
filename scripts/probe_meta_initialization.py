"""Measure meta initialization drift before any delivered feedback or update."""

import argparse
import json
from pathlib import Path

import torch

from ai.generate import load_core
from ai.meta_facts import load_initialization
from ai.online_facts import FactSession
from ai.semantic_observer import device_for
from ai.train_semantics import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--feedback-report', type=Path, default=Path('results/recurrent-window-feedback.json'))
    parser.add_argument('--rewrites', type=Path, default=Path('docs/window-feedback-paraphrases.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Fresh output required')
    torch.set_num_threads(2)
    protocol = json.loads((args.run / 'protocol.json').read_text())
    core_path = Path(protocol['config']['core'])
    if digest(core_path) != protocol['core_sha256']:
        raise ValueError('Core changed')
    core = load_core(core_path, device_for(args.device)).requires_grad_(False)
    feedback = json.loads(args.feedback_report.read_text())
    rewrites = json.loads(args.rewrites.read_text())
    questions = sorted({r['question'] for episode in feedback['records'] for r in episode['final']}
                       | set(rewrites['rewrites'].values()) | set(rewrites['nearby_unrelated']))
    shared = {k: v.clone() for k, v in core.state_dict().items()}
    records = []
    for kind in ('base', 'candidate', 'control'):
        path = args.run / (kind + '.pt')
        if digest(path) != protocol['checkpoint_sha256'][kind]:
            raise ValueError('Checkpoint changed')
        checkpoint = load_initialization(path, core, protocol['core_sha256'])
        session = FactSession(core, 'recurrent', rank=checkpoint['rank'])
        session.adapter.load_state_dict(checkpoint['adapter'])
        before = {k: v.clone() for k, v in session.adapter.state_dict().items()}
        with torch.no_grad():
            for question in questions:
                tokens = torch.tensor([session.prefix(question)], device=session.device)
                base, original_state = session.hidden_advance(tokens, use_adapter=False)
                adapted, state = session.hidden_advance(tokens)
                records.append({'kind': kind, 'question': question,
                                'frozen_answer': session.generate(question, use_adapter=False),
                                'initialized_answer': session.generate(question),
                                'max_hidden_difference': (adapted - base).abs().max().item(),
                                'max_cell_difference': (state[-1][1] - original_state[-1][1]).abs().max().item()})
        assert not session.feedback and not session.observed and session.updates == 0
        assert all(torch.equal(v, before[k]) for k, v in session.adapter.state_dict().items())
    assert all(torch.equal(v, shared[k]) for k, v in core.state_dict().items())
    measurements = {kind: {'questions': len(rows := [r for r in records if r['kind'] == kind]),
                            'changed_answers': sum(r['frozen_answer'] != r['initialized_answer'] for r in rows),
                            'max_hidden_difference': max(r['max_hidden_difference'] for r in rows),
                            'max_cell_difference': max(r['max_cell_difference'] for r in rows)}
                    for kind in ('base', 'candidate', 'control')}
    output = {'measurements': measurements, 'records': records,
              'zero_feedback_updates_and_weights_unchanged': True,
              'sha256': {'protocol': digest(args.run / 'protocol.json'),
                         'feedback_report': digest(args.feedback_report), 'rewrites': digest(args.rewrites)},
              'limitation': 'Output drift on historical diagnostic questions; changed answers are not necessarily wrong. No reference answers used.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(measurements), flush=True)


if __name__ == '__main__':
    main()
