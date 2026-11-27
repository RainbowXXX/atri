"""Reload diagnostics with recorded batching; report singleton numerical changes."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from ai.generate import load_core
from ai.qa import encode_example, read_split
from ai.qa_diagnostics import diagnose
from ai.train_semantics import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Audit output already exists")
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checks = {}
    for path in sorted(args.reports.glob('*.json')):
        report = json.loads(path.read_text())
        if 'splits' not in report or 'checkpoint' not in report:
            continue
        if digest(Path(report['checkpoint'])) != report['checkpoint_sha256']:
            raise ValueError('Diagnostic core changed')
        model = load_core(Path(report['checkpoint']), device).requires_grad_(False)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        result = {'report_sha256': digest(path), 'full_examples': 0, 'single_examples': 0,
                  'singleton_differences': [], 'maximum_single_nll_delta': 0.}
        for split, data in report['splits'].items():
            data_path = Path(report['config']['data'])
            if digest(data_path / f'{split}.jsonl') != data['data_sha256']:
                raise ValueError('Diagnostic data changed')
            rows = read_split(data_path, split)[:report['config']['examples']]
            examples = [encode_example(row, model.text_tokenizer, False, SimpleNamespace(**report['limits'])) for row in rows]
            eos = model.text_tokenizer.token_to_id('[EOS]')
            summary, details = diagnose(model, examples, eos, device, report['config']['batch_size'])
            if len(details) != len(data['details']):
                raise ValueError('Diagnostic row count changed')
            for row, old, new in zip(rows, data['details'], details, strict=True):
                if old['id'] != row['id'] or {k: v for k, v in old.items() if k != 'id'} != new:
                    raise ValueError('Recorded batch diagnostic changed')
            if summary != data['summary']:
                raise ValueError('Diagnostic summary changed')
            result['full_examples'] += len(details)
            indices = sorted(set(round(i * (len(rows) - 1) / 15) for i in range(16)))
            _, single = diagnose(model, [examples[i] for i in indices], eos, device, 1)
            for index, new in zip(indices, single, strict=True):
                old = details[index]
                delta = max(abs(a - b) for a, b in zip(old['token_nll'], new['token_nll'], strict=True))
                result['maximum_single_nll_delta'] = max(result['maximum_single_nll_delta'], delta)
                changed = [key for key in ('gold_prefix_predictions', 'first_token_rank', 'first_token_tied_scores')
                           if old[key] != new[key]]
                if changed:
                    result['singleton_differences'].append({'split': split, 'id': rows[index]['id'],
                                                          'fields': changed, 'batch': old, 'single': new})
            result['single_examples'] += len(single)
        if any(not torch.equal(v, model.state_dict()[k]) for k, v in before.items()):
            raise ValueError('Diagnostic audit changed core')
        checks[path.name] = result
        print(json.dumps({'report': path.name, **{k: v for k, v in result.items() if k != 'singleton_differences'},
                          'singleton_differences': len(result['singleton_differences'])}), flush=True)
        del model, before
    if not checks:
        raise ValueError('No diagnostic reports')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'status': 'passed', 'checks': checks,
        'limitation': 'Full same-batch reload is exact; singleton floating point/rank/prediction differences reported separately, no cross-batch equivalence claim'}, indent=2) + '\n')


if __name__ == '__main__':
    main()
