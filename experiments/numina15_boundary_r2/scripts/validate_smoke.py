"""Audit both optimizer steps and reload the merged smoke checkpoint before concluding an arm."""
import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

EXP=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('arm',choices=['sft','rlvr'])
args=parser.parse_args()
arm=args.arm
out=EXP/'runs'/f'{arm}_smoke'
scripts=EXP/'scripts'
ckpt=out/'checkpoints/global_step_2'
if arm=='rlvr':ckpt=ckpt/'actor'
assert ckpt.is_dir()
logs=sorted(out.glob('run-*.log'))
if not logs:raise RuntimeError('Missing training logs')
steps={};norms=[];peaks=[]
from ray_metrics import capture
metric_logs=capture(out) if arm=='rlvr' else []
for log in [*logs,*metric_logs]:
    for line in log.read_text(errors='replace').splitlines():
        m=re.search(r'step:(\d+) - (.*)',line)
        if m:
            values={}
            for part in m[2].split(' - '):
                if ':' not in part:continue
                k,v=part.strip().split(':',1)
                v=re.sub(r'^np\.float(?:32|64)\((.*)\)$',r'\1',v.strip())
                try:values[k]=float(v)
                except ValueError:continue
            steps.setdefault(int(m[1]),{}).update(values)
        for m in re.finditer(r'"gradient_norm":\s*([-+.e0-9]+),\s*"peak_cuda_bytes":\s*(\d+)',line):
            norms.append(float(m[1]));peaks.append(int(m[2]))
fields=['train/loss'] if arm=='sft' else ['actor/pg_loss','actor/grad_norm','actor/entropy','actor/kl_loss','perf/max_memory_allocated_gb']
for i in (1,2):
    for field in fields:
        if not math.isfinite(steps.get(i,{}).get(field,float('nan'))):
            raise RuntimeError(f'Step {i} missing or nonfinite {field}: {steps.get(i,{})}')
if arm=='rlvr':
    norms=[steps[i]['actor/grad_norm'] for i in (1,2)]
    peaks=[steps[i]['perf/max_memory_allocated_gb']*2**30 for i in (1,2)]
assert norms and all(math.isfinite(v) for v in norms) and max(norms)>0
assert peaks and 0<max(peaks)<48*2**30
extra={}
if arm=='rlvr':
    summary=subprocess.check_output([sys.executable,str(scripts/'check_groups.py')],text=True)
    (out/'group_summary.json').write_text(summary)
    extra['rollout_groups']=json.loads(summary)
merged=out/'merged_step_2'
if not list(merged.glob('*.safetensors')):
    with (out/'merge.log').open('a') as log:
        subprocess.run([sys.executable,'-m','verl.model_merger','merge','--backend','fsdp','--local_dir',str(ckpt),'--target_dir',str(merged)],stdout=log,stderr=subprocess.STDOUT,check=True)
with (out/'reload.log').open('w') as log:
    subprocess.run([sys.executable,str(scripts/'checkpoint_probe.py'),'--checkpoint',str(merged),'--device','cuda'],stdout=log,stderr=subprocess.STDOUT,check=True)
audit=dict(arm=arm,steps={k:v for k,v in steps.items() if k in [1,2]},peak_bytes=max(peaks),norms=norms,
    checkpoint=str(ckpt),merged=str(merged),logs=[str(p) for p in logs],reload_sha256=hashlib.sha256((out/'reload.log').read_bytes()).hexdigest(),
    training_hash=hashlib.sha256((EXP/'manifests/training.jsonl').read_bytes()).hexdigest(),**extra)
tmp=out/'gate.tmp'
tmp.write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n');tmp.replace(out/'gate.json')
print(arm,'validated',flush=True)
