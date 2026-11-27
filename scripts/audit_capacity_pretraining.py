"""Audit a capacity experiment checkpoint, including partial training snapshots.

Reconstruct sampling and initialization RNG independently; this does not replay
optimizer updates. Optional assessment reload recomputes all evaluation outputs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import torch

from ai.fineweb import load_corpus
from ai.language import LSTMLanguageModel, attention_config
from ai.subword import scheduled_lr
from ai.train_semantics import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--arm', choices=('large', 'small'), required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--assessment', type=Path)
    parser.add_argument('--max-data-bytes', type=int, default=256000000,
                        help='Token-cache file size limit in bytes; RAM use can be larger')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Fresh output required')
    if args.max_data_bytes < 1:
        raise ValueError('Positive corpus file size limit required')
    torch.set_num_threads(4)
    plan = json.loads(args.plan.read_text())
    arm = next(a for a in plan['arms'] if a['name'] == args.arm)
    # Atomic replacement of latest.pt must not change which file is audited.
    with args.checkpoint.open('rb') as handle:
        checkpoint_hash = hashlib.file_digest(handle, 'sha256').hexdigest()
        handle.seek(0)
        cp = torch.load(handle, map_location='cpu', weights_only=True)
    config = cp['config']
    for key, value in plan['training'].items():
        assert config[key] == value, key
    precision = config.get('precision', 'fp32')
    assert precision == plan['training'].get('precision', 'fp32')
    if precision == 'bf16':
        assert cp['data_sha256']['training_precision'] == 'bf16'
        assert all(t.dtype == torch.float32 for t in cp['model'].values())
        assert all(state[key].dtype == torch.float32 and torch.isfinite(state[key]).all()
                   for state in cp['optimizer']['state'].values() for key in ('exp_avg', 'exp_avg_sq'))
    assert config['data'] == plan['data'] and config['output'] == arm['output']
    assert not config['init'] and plan['fresh_initialization']
    assert (cp['width'], cp['layers'], cp['vocab_size']) == (arm['width'], arm['layers'], 4096)
    assert cp['attention_window'] == cp['ffn_width'] == 0
    assert 0 < cp['step'] <= config['steps'] == config['schedule_steps']
    data = Path(plan['data'])
    for name, expected in plan['data_sha256'].items():
        assert digest(data / name) == expected
        if name != 'metadata.json':
            assert cp['data_sha256'][name] == expected
    assert cp['tokenizer_json'] == (data / 'tokenizer.json').read_text()
    assert cp['data_sha256']['lr_schedule'] == json.dumps([
        config['schedule_steps'], config['warmup_steps'], config['min_lr_ratio']])
    training = load_corpus(data, 'train', args.max_data_bytes)
    eligible = [(i, d) for i, d in enumerate(training) if len(d) > config['seq_length']]
    rng = random.Random(config['seed'])
    trace = hashlib.sha256()
    seen, windows = set(), set()
    for _ in range(cp['step'] * config['batch_size']):
        index, doc = rng.choice(eligible)
        offset = rng.randrange(len(doc) - config['seq_length'])
        trace.update(f'{index}:{offset}\n'.encode())
        seen.add(index)
        windows.add((index, offset))
    assert rng.getstate() == cp['rng']
    for record in cp['history']:
        assert record['lr'] == scheduled_lr(record['step'], config['lr'], config['schedule_steps'],
                                            config['warmup_steps'], config['min_lr_ratio'])
        assert record['step'] <= cp['step']
    expected_lr = scheduled_lr(cp['step'], config['lr'], config['schedule_steps'],
                               config['warmup_steps'], config['min_lr_ratio'])
    assert all(group['lr'] == expected_lr for group in cp['optimizer']['param_groups'])
    assert all(int(state['step']) == cp['step'] for state in cp['optimizer']['state'].values())
    assert all(torch.isfinite(tensor).all() for tensor in cp['model'].values())
    with torch.random.fork_rng():
        torch.manual_seed(config['seed'])
        model = LSTMLanguageModel(cp['width'], cp['layers'], cp['vocab_size'], **attention_config(cp))
        assert sum(p.numel() for p in model.parameters()) == arm['parameters']
        assert torch.equal(torch.get_rng_state(), cp['torch_rng'])
        model.load_state_dict(cp['model'])
    assessment_reload = None
    if args.assessment:
        recorded = json.loads(args.assessment.read_text())
        # Evaluation must refer to the stable checkpoint file being audited.
        assert recorded['checkpoint'] == str(args.checkpoint)
        assert recorded['checkpoint_sha256'] == checkpoint_hash
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'assessment.json'
            subprocess.run([sys.executable, 'scripts/evaluate_pretraining.py',
                '--checkpoint', str(args.checkpoint), '--seed', str(recorded['config']['seed']),
                '--output', str(output)], check=True, stdout=subprocess.DEVNULL)
            assert json.loads(output.read_text()) == recorded
        assessment_reload = {'all_outputs_exact':True, 'source_report_sha256':digest(args.assessment)}
    result = {'passed':True, 'plan_sha256':digest(args.plan), 'arm':args.arm,
        'checkpoint':str(args.checkpoint), 'checkpoint_sha256':checkpoint_hash,
        'step':cp['step'], 'planned_steps':config['steps'], 'training_complete':cp['step']==config['steps'],
        'parameters':arm['parameters'], 'target_tokens':cp['step']*config['batch_size']*config['seq_length'],
        'training_precision':precision, 'max_data_bytes':args.max_data_bytes,
        'resume_path_in_config':config['resume'],
        'eligible_documents':len(eligible), 'unique_documents_sampled':len(seen),
        'unique_document_offsets_sampled':len(windows), 'sampling_trace_sha256':trace.hexdigest(),
        'initialization_rng_sampling_rng_rates_optimizer_steps_verified':True,
        'all_model_tensors_finite':True, 'assessment_reload':assessment_reload,
        'scope':'Sampling/configuration/RNG/finite-weight and optimizer-counter audit, not full optimizer replay. Partial training is not evidence of commonsense. Any latest.pt path is mutable unless independently snapshotted.'}
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(args.output.read_text())


if __name__ == '__main__':
    main()
