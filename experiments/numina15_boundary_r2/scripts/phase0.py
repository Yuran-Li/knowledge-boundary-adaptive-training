"""Resume the approved NuminaMath-1.5 experiment through the Phase 0 approval gate."""
import os as _kbat_os
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone

from k8 import EXP, digest, enough

CURE=_kbat_os.environ['KBAT_CURE_PYTHON']
DEVICES='0,1,2,3,4,5,6,7'
STAMP=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
os.chdir(EXP)


def note(message):
    line=f'{datetime.now(timezone.utc).isoformat()} {message}'
    print(line,flush=True)
    with open('POST_TRAINING_STATUS.md','a') as f:
        print('\n'+line,file=f)


def run(command, name, env=None, output=None):
    filename=EXP/'logs'/f'{name}-{STAMP}.log'
    note(f'Running {shlex.join(map(str,command))}. Log {filename.relative_to(EXP)}.')
    with filename.open('a') as log:
        p=subprocess.Popen(command,env={**os.environ,**(env or {})},stdout=log,stderr=subprocess.STDOUT)
        note(f'{name} PID {p.pid}.')
        if p.wait():raise RuntimeError(f'{name} exited {p.returncode}. See {filename}.')
    if output:Path(output).write_bytes(filename.read_bytes())


def idle(n):
    while True:
        active=[]
        for d in DEVICES.split(','):
            p=subprocess.check_output(['nvidia-smi','-i',d,'--query-compute-apps=pid','--format=csv,noheader'],text=True)
            if not p.strip():active.append(d)
        if len(active)>=n:return active
        time.sleep(45)


def main():
    note(f'Phase 0 supervisor {os.getpid()}. Resume from experiment directory using {sys.executable} -Bu scripts/phase0.py.')
    batch=0
    train=EXP/'manifests/training.jsonl'
    while not train.exists() and not enough():
        candidate=EXP/'manifests'/f'candidates-{batch:04}.jsonl'
        if not candidate.exists():
            run([sys.executable,'-Bu','scripts/prepare_batch.py',str(batch)],f'prepare-{batch:04}')
        directory=EXP/'runs/k8'/f'batch-{batch:04}'
        from k8 import CHUNK
        n=sum(1 for _ in candidate.open())
        if sum(1 for _ in directory.glob('grades-*.jsonl')) < (n+CHUNK-1)//CHUNK:
            devices=','.join(idle(1))
            run([sys.executable,'-Bu','scripts/k8.py',str(batch),'--devices',devices],f'k8-batch-{batch:04}')
        batch+=1
    run([sys.executable,'-Bu','scripts/freeze.py'],'freeze')
    run([CURE,'-Bu','scripts/build_inputs.py'],'native-final')
    run([CURE,'-B','scripts/check_training_inputs.py'],'input-hashes',output='logs/input_hashes.json')
    for arm in ('sft','rlvr'):
        target=EXP/'runs'/f'{arm}_smoke'
        if (target/'gate.json').exists():
            assert json.loads((target/'gate.json').read_text())['training_hash']==digest(train)
            continue
        devices=idle(4)[:4]
        env={'CUDA_VISIBLE_DEVICES':','.join(devices),'BOUNDARY_WALL_MINUTES':'45'}
        latest=target/'checkpoints/latest_checkpointed_iteration.txt'
        if not latest.exists() or latest.read_text().strip()!='2':
            note(f'{arm} two-step smoke allocated GPUs {devices}.')
            run(['bash','scripts/train.sh',arm,'smoke'],arm+'-smoke',env)
        run([CURE,'-Bu','scripts/validate_smoke.py',arm],arm+'-validate',{'CUDA_VISIBLE_DEVICES':idle(1)[0]})
    note(f'Both optimizer smoke gates passed. Manifest SHA-256 {digest(train)}. Hand off to the unattended Phase 0 self-audit and resume checks before formal training.')


if __name__=='__main__':
    os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
    with open('logs/phase0.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main()
        except Exception as exc:
            note(f'Supervisor stopped: {exc}')
            raise
