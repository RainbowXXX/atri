"""Independently reload semantic provenance sessions and check generated outputs."""

import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch

import torch

from ai.train_semantics import digest
from ai.versioned_feedback import components, unchanged


def compare(actual, expected):
    assert actual.keys() == expected.keys()
    for key, value in actual.items():
        target = expected[key]
        if isinstance(value, dict):
            compare(value, target)
        elif isinstance(value, float):
            assert math.isclose(value, target, abs_tol=2e-4, rel_tol=1e-4), (key, value, target)
        else:
            assert value == target, (key, value, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Fresh audit report required')
    report = json.loads(args.report.read_text())
    cfg = report['config']
    original_path = Path(cfg['report'])
    if digest(original_path) != report['sha256']['original_report']:
        raise ValueError('Original feedback run changed')
    original = json.loads(original_path.read_text())
    config = argparse.Namespace(**original['config'])
    for key in ('core', 'query', 'reader', 'eviction', 'data', 'sessions_output', 'region', 'precision_policy'):
        value = getattr(config, key, None)
        setattr(config, key, Path(value) if value else None)
    config.scope_query, config.scope_calibration = Path(cfg['scope_query']), Path(cfg['scope_calibration'])
    factory, _, _, hashes, modules, before = components(config)
    assert hashes == report['component_hashes']
    assert digest(Path(cfg['paraphrases'])) == report['sha256']['paraphrases']
    count = 0
    for saved in report['saved_sessions']:
        pipeline = factory(config.adapter_seed)
        pipeline.restore(saved['directory'], hashes['core'], hashes)
        pipeline.session.feedback.clear(); pipeline.session.observed.clear()
        weights = {key: value.clone() for key, value in pipeline.session.adapter.state_dict().items()}
        steps = pipeline.session.updates
        with patch.object(pipeline.archive, 'observe', side_effect=AssertionError('Generation read evidence')):
            for probe in saved['probes']:
                compare(pipeline.generate(probe['question']), probe['expected'])
                count += 1
        assert not pipeline.source.read_log and pipeline.session.updates == steps
        assert all(torch.equal(value, weights[key]) for key, value in pipeline.session.adapter.state_dict().items())
    assert unchanged(modules, before)
    result = {'status': 'passed', 'report_sha256': digest(args.report), 'component_hashes': hashes,
              'generation_probes': count, 'all_outputs_and_resolutions_match': True,
              'answer_bearing_session_stores_cleared': True, 'no_source_reads': True,
              'all_shared_and_adapter_weights_unchanged': True,
              'limitation': 'Reload verifies inference consistency, not truth of semantic equivalence.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
