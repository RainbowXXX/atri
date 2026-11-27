"""Run the fixed QA continuations only after both parent training arms finish."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import torch

from ai.train_semantics import digest


def ready(plan):
    parent_path = Path(plan['parent_plan'])
    if digest(parent_path) != plan['parent_plan_sha256']:
        raise ValueError('Parent training plan changed')
    parent = json.loads(parent_path.read_text())
    execution_path = Path(plan['parent_execution'])
    execution = json.loads(execution_path.read_text()) if execution_path.exists() else {}
    if execution and execution['plan_sha256'] != plan['parent_plan_sha256']:
        raise ValueError('Parent execution belongs to another plan')
    completed = {s['arm']:s for s in execution.get('stages',[]) if s['state']=='completed' and s['returncode']==0}
    hashes, missing = {}, []
    for arm in plan['arms']:
        identity = arm['name']
        parent_arm = next(a for a in parent['arms'] if a['name']==identity)
        if arm['init'] != str(Path(parent_arm['output'])/'checkpoint.pt'):
            raise ValueError('Initialization does not refer to the planned parent arm')
        path = Path(arm['init'])
        if identity not in completed or not path.exists():
            missing.append(identity)
            continue
        actual = digest(path)
        if actual != completed[identity]['checkpoint_sha256']:
            raise ValueError('Parent checkpoint changed since completion')
        # Metadata validation allocates no model tensors on the GPU.
        with path.open('rb') as handle:
            cp = torch.load(handle,map_location='meta',weights_only=True)
        if (cp['step'],cp['width'],cp['layers']) != (
                parent['training']['steps'],parent_arm['width'],parent_arm['layers']):
            raise ValueError('Parent checkpoint stage or architecture mismatch')
        hashes[identity] = actual
    return missing, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path('results/capacity81-qa/plan.json'))
    parser.add_argument('--check-ready',action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    missing, hashes = ready(plan)
    if args.check_ready:
        print(json.dumps({'ready':not missing,'incomplete_parent_arms':missing},indent=2))
        return
    if missing:
        raise ValueError('Both parent training arms must complete before QA continuation')
    root = args.plan.parent
    execution = root/'execution.json'
    if execution.exists() or any(Path(a['output']).exists() for a in plan['arms']):
        raise ValueError('Fresh QA outputs required; interrupted arms require explicit qa train --resume')
    for directory, manifest in ((plan['data'],plan['data_sha256']), (plan['replay_data'],plan['replay_sha256'])):
        for name, expected in manifest.items():
            if digest(Path(directory)/name) != expected:
                raise ValueError(f'QA/replay data changed: {directory}/{name}')
    journal = {'plan_sha256':digest(args.plan),'initial_checkpoint_sha256':hashes,'stages':[]}
    for arm in plan['arms']:
        command = [sys.executable,'-m','ai.qa','train','--init',arm['init'],
                   '--data',plan['data'],'--replay-data',plan['replay_data'],'--output',arm['output']]
        for key,value in plan['training'].items():
            command.extend(['--'+key.replace('_','-'),str(value)])
        record = {'arm':arm['name'],'command':command,'state':'running','started_unix':time.time()}
        journal['stages'].append(record)
        execution.write_text(json.dumps(journal,indent=2)+'\n')
        with (root/f"{arm['name']}-training.log").open('w') as log:
            process = subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
            record['pid'] = process.pid
            execution.write_text(json.dumps(journal,indent=2)+'\n')
            code = process.wait()
        record.update(returncode=code,state='completed' if code==0 else 'failed',ended_unix=time.time())
        if code==0:
            record['checkpoint_sha256'] = digest(Path(arm['output'])/'checkpoint.pt')
            (root/f"{arm['name']}-training.json").write_bytes((Path(arm['output'])/'metrics.json').read_bytes())
        execution.write_text(json.dumps(journal,indent=2)+'\n')
        if code:
            raise subprocess.CalledProcessError(code,command)
        print(json.dumps(record),flush=True)


if __name__=='__main__':
    main()
