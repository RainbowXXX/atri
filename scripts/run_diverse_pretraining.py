"""Bind a completed resource probe to a fresh, fixed pretraining plan and run.

Can wait for one already-live probe wrapper PID. Never launches or retries that
probe, changes other applications, resumes training or overwrites past outputs.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from ai.train_semantics import digest
if __package__:
    from .probe_pretraining_precision import ready
else:
    from probe_pretraining_precision import ready


def select_shape(probe):
    if not probe.get('completed'):
        raise ValueError('Full resource probe has not completed')
    expected = {('fp32', 8, 256), ('bf16', 8, 256), ('bf16', 16, 512), ('bf16', 8, 1024)}
    measurements = probe['measurements']
    identities = [(v['precision'], v['batch_size'], v['seq_length']) for v in measurements]
    if len(identities) != len(expected) or set(identities) != expected:
        raise ValueError('Resource probe must contain every unique planned shape')
    for item in measurements:
        if item.get('out_of_memory'):
            continue
        required_dtype = 'torch.bfloat16' if item['precision'] == 'bf16' else 'torch.float32'
        if item['parameters'] != 71377920 or item['actual_lstm_dtypes'] != [required_dtype]:
            raise ValueError('Resource probe architecture or actual precision differs')
        if not item['finite_parameters_and_fp32_optimizer']:
            raise ValueError('Resource probe numerical verification failed')
        if min(item['warmup_steps'], item['timed_steps']) < 1:
            raise ValueError('Resource probe contains no real timing')
        seconds, rate = item['seconds_per_step'], item['targets_per_second']
        if not all(math.isfinite(x) and x > 0 for x in (seconds, rate)):
            raise ValueError('Invalid resource timing')
        if not math.isclose(rate * seconds, item['batch_size'] * item['seq_length'], rel_tol=1e-9):
            raise ValueError('Resource token throughput is inconsistent')
        margin = item['peak_reserved_bytes'] + 1024**3 < item['free_before_bytes']
        if margin != item['memory_margin_ok']:
            raise ValueError('Resource memory margin is inconsistent')
    candidates = [v for v in measurements if v['precision'] == 'bf16'
                  and not v.get('out_of_memory') and v['memory_margin_ok']
                  and v['batch_size'] * v['seq_length'] == 8192]
    if not candidates:
        raise ValueError('No measured full-batch shape has sufficient memory margin')
    selected = max(candidates, key=lambda v: v['targets_per_second'])
    if probe['selected'] != selected:
        raise ValueError('Probe selection differs from the fixed throughput rule')
    return selected


def materialize(design_path):
    design = json.loads(design_path.read_text())
    probe_path = Path(design['shape_selection']['probe'])
    if not probe_path.is_file():
        raise ValueError('Resource probe has not produced a report yet')
    probe = json.loads(probe_path.read_text())
    selected = select_shape(probe)
    checks_path = Path(design['shape_selection']['after_checks'])
    if ready(checks_path) != probe['after_checks_sha256']:
        raise ValueError('Resource probe belongs to a different QA completion record')
    for name, expected in probe['sources_sha256'].items():
        if digest(Path(name)) != expected:
            raise ValueError(f'Probed source changed: {name}')
    for name, expected in design['required_evidence_sha256'].items():
        if digest(Path(name)) != expected:
            raise ValueError(f'Design evidence changed: {name}')
    evidence = {Path(p).name: json.loads(Path(p).read_text()) for p in design['required_evidence_sha256']}
    audit = evidence['fineweb-edu-next250k-cache-audit.json']
    scan = evidence['fineweb-edu-next250k-filtered-overlap.json']
    bf16 = evidence['bf16-pretraining-verification.json']
    if not audit['passed'] or not bf16['passed']:
        raise ValueError('Data or precision evidence failed')
    for path, expected in bf16['sources_sha256'].items():
        if digest(Path(path)) != expected:
            raise ValueError(f'BF16 verified source changed: {path}')
    data = Path(design['data'])
    if Path(audit['cache']).resolve() != data.resolve():
        raise ValueError('Audited cache differs from training data')
    if digest(data / 'metadata.json') != audit['cache_metadata_sha256']:
        raise ValueError('Audited cache metadata changed')
    for name, expected in design['data_sha256'].items():
        if digest(data / name) != expected:
            raise ValueError(f'Training data changed: {name}')
    for split in ('train', 'validation'):
        if audit['splits'][split]['cache_sha256'] != design['data_sha256'][f'{split}.pt']:
            raise ValueError('Audited token cache identity differs')
        if scan['splits'][split]['matching_documents'] != 0:
            raise ValueError('Filtered corpus still contains protected n-grams')
        if scan['splits'][split]['source_sha256'] != audit['splits'][split]['source_sha256']:
            raise ValueError('Overlap scan and cache audit used different source documents')
    architecture = design['architecture']
    if architecture != dict(width=1024, layers=8, vocab_size=4096, parameters=71377920,
                             attention_window=0, ffn_width=0) or not design['fresh_initialization']:
        raise ValueError('This runner requires the fixed fresh recurrent architecture')
    training = {**design['training'], 'batch_size': selected['batch_size'], 'seq_length': selected['seq_length']}
    if training['precision'] != 'bf16' or training['steps'] != training['schedule_steps']:
        raise ValueError('Fixed BF16 schedule required')
    if training['steps'] * training['batch_size'] * training['seq_length'] != design['target_tokens']:
        raise ValueError('Token budget differs from fixed design')
    if Path(design['output']).exists():
        raise ValueError('Fresh training directory required')
    plan = dict(question=design['question'], design=str(design_path), design_sha256=digest(design_path),
        data=design['data'], data_sha256=design['data_sha256'], fresh_initialization=True,
        training=training, arms=[dict(name='large', width=1024, layers=8, parameters=71377920, output=design['output'])],
        targets_per_arm=design['target_tokens'], probe=str(probe_path), probe_sha256=digest(probe_path),
        selected_resource_measurement=selected, post_training_evaluation={'seed': 74},
        source_sha256={p: digest(Path(p)) for p in ('src/ai/language.py', 'src/ai/subword.py',
            'scripts/run_capacity_pretraining.py', 'scripts/audit_capacity_pretraining.py',
            'scripts/run_diverse_pretraining.py')},
        assessment=design['assessment'], limitations=design['limitations'])
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', type=Path, default=Path('results/diverse82/design.json'))
    parser.add_argument('--wait-probe-pid', type=int)
    parser.add_argument('--check-ready', action='store_true')
    args = parser.parse_args()
    root = args.design.parent
    if args.check_ready:
        print(json.dumps(materialize(args.design), indent=2))
        return
    journal_path = root / 'launch-execution.json'
    with journal_path.open('x') as handle:
        record = {'design_sha256': digest(args.design), 'pid': os.getpid(),
                  'state': 'waiting_probe' if args.wait_probe_pid else 'validating',
                  'probe_wrapper_pid': args.wait_probe_pid, 'started_unix': time.time()}
        json.dump(record, handle, indent=2)

    def update(**changes):
        record.update(changes)
        temporary = journal_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(record, indent=2) + '\n')
        temporary.replace(journal_path)

    try:
        if args.wait_probe_pid:
            while True:
                try:
                    os.kill(args.wait_probe_pid, 0)
                except ProcessLookupError:
                    break
                print(json.dumps({'waiting_for_existing_probe_wrapper': args.wait_probe_pid}), flush=True)
                time.sleep(30)
        if digest(args.design) != record['design_sha256']:
            raise ValueError('Design changed while waiting')
        update(state='validating')
        plan = materialize(args.design)
        plan_path = root / 'plan.json'
        with plan_path.open('x') as handle:
            json.dump(plan, handle, indent=2); handle.write('\n')
        update(state='training', plan_sha256=digest(plan_path))
        command = [sys.executable, 'scripts/run_capacity_pretraining.py', '--plan', str(plan_path)]
        with (root / 'runner.log').open('x') as handle:
            process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT)
            update(training_runner_pid=process.pid, command=command)
            code = process.wait()
        if code:
            raise subprocess.CalledProcessError(code, command)
        update(state='training_complete_auditing')
        command = [sys.executable, 'scripts/audit_capacity_pretraining.py', '--plan', str(plan_path),
            '--arm', 'large', '--checkpoint', str(Path(plan['arms'][0]['output']) / 'checkpoint.pt'),
            '--max-data-bytes', '2000000000', '--output', str(root / 'training-audit.json')]
        with (root / 'training-audit.log').open('x') as handle:
            subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=True)
        update(state='training_and_sampling_audit_complete', ended_unix=time.time(),
               limitation='Language/commonsense/downstream/observation assessment still required; full goal not achieved.')
    except Exception as error:
        update(state='failed', error=f'{type(error).__name__}: {error}', ended_unix=time.time())
        raise


if __name__ == '__main__':
    main()
