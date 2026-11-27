"""Audit matched saved feedback runs and their diagnostic generation probes."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from ai.qa import normalized


def read(path):
    return json.loads(Path(path).read_text())


def tensor_bytes(value):
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tensor_bytes(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return sum(map(tensor_bytes, value))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Fresh audit output required')
    paths = {
        'hidden': Path('results/window-feedback-test-window.json'),
        'recurrent': Path('results/recurrent-window-feedback.json'),
        'hidden_probe': Path('results/window-feedback-paraphrase-baseline.json'),
        'recurrent_probe': Path('results/recurrent-window-paraphrases.json'),
        'hidden_reload': Path('results/window-feedback-paraphrases-compatibility.json'),
        'recurrent_reload': Path('results/recurrent-window-paraphrases-reload.json'),
    }
    data = {key: read(path) for key, path in paths.items()}
    old, new = data['hidden'], data['recurrent']
    excluded = {'adapter_kind', 'output', 'sessions_output'}
    # Historical reports predate optional semantic scope arguments (default None).
    for key in old['config'].keys() | new['config'].keys():
        if key not in excluded:
            assert old['config'].get(key) == new['config'].get(key), key
    for key in ('component_hashes', 'feedback_split', 'feedback_split_sha256', 'eligible_rows'):
        assert old[key] == new[key], key
    assert old['shared_parameters_unchanged'] and new['shared_parameters_unchanged']
    episodes = []
    assert len(old['records']) == len(new['records'])
    for a, b in zip(old['records'], new['records'], strict=True):
        for key in ('episode', 'deliveries', 'updates', 'reader_evidence_tokens',
                    'external_tokens', 'observations', 'cache_hits', 'document_index_tokens',
                    'region_index_tokens'):
            assert a[key] == b[key], key
        assert [(r['id'], r['question'], r['target']) for r in a['final']] == [
            (r['id'], r['question'], r['target']) for r in b['final']]
        left, right = Path(a['saved_session']), Path(b['saved_session'])
        old_state, new_state = read(left / 'state.json'), read(right / 'state.json')
        old_state.setdefault('scope', None)
        assert old_state == new_state
        x, y = [torch.load(p / 'facts.pt', map_location='cpu', weights_only=True)
                for p in (left, right)]
        assert x['kind'] == 'hidden' and y['kind'] == 'recurrent'
        for key in ('observed', 'updates', 'rank', 'steps', 'replay_capacity', 'core_sha256', 'tokenizer_json'):
            assert x[key] == y[key], key
        assert x['adapter'].keys() == y['adapter'].keys()
        assert all(x['adapter'][k].shape == y['adapter'][k].shape for k in x['adapter'])
        assert x['feedback'].keys() == y['feedback'].keys()
        for question, example in x['feedback'].items():
            other = y['feedback'][question]
            assert example['version'] == other['version']
            assert torch.equal(example['target'], other['target'])
            assert 'hidden' in example and 'inputs' in other
        episodes.append({'episode': a['episode'], 'updates': a['updates'],
                         'adapter_parameters_each': sum(v.numel() for v in x['adapter'].values()),
                         'hidden_replay_tensor_bytes': tensor_bytes(x['feedback']),
                         'recurrent_replay_tensor_bytes': tensor_bytes(y['feedback'])})
    probes = {}
    for kind in ('hidden', 'recurrent'):
        probe, reload = data[kind + '_probe'], data[kind + '_reload']
        assert probe == reload, f'{kind} generation changed on reload'
        assert probe['all_adapter_and_shared_weights_unchanged']
        assert probe['no_source_reads_or_feedback_updates']
        nearby = probe['nearby_unrelated']
        # These three truths are hand-authored diagnostics, not benchmark labels.
        truths = {'Which body system circulates blood?': 'cardiovascular system',
                  'What is competition between different species called?': 'interspecific competition',
                  'Which force pulls objects toward the Earth?': 'gravity'}
        known = [r for r in nearby if r['question'] in truths and
                 normalized(r['frozen_answer']) == normalized(truths[r['question']])]
        probes[kind] = {
            **probe['measurements'],
            'nearby_raw_output_changes': sum(r['raw_adapter_answer'] != r['frozen_answer'] for r in nearby),
            'nearby_examples': len(nearby),
            'hand_authored_frozen_correct_examples': len(known),
            'hand_authored_raw_correct_retained': sum(normalized(r['raw_adapter_answer']) ==
                                                     normalized(truths[r['question']]) for r in known),
        }
    output = {'matched_config_sources_feedback_and_updates': True,
              'independent_probe_reload_identical': True, 'episodes': episodes,
              'total_updates_each': sum(r['updates'] for r in episodes),
              'original_measurements': {k: data[k]['measurements'] for k in ('hidden', 'recurrent')},
              'diagnostic_probes': probes,
              'sha256': {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()},
              'limitation': 'Same parameters and updates, not same compute. Rewrites and nearby truths are agent-authored diagnostics; original feedback includes test labels and synthetic corrections.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
