"""Persistent single-GPU engines claim ready chunks across consecutive candidate batches."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone
from functools import lru_cache

from k8 import CFG, EXP, ROOT, SEEDS, CHUNK, complete, digest, enough, read, write
from prompt import math_messages
from reward import compute_score

RUN=EXP/'runs/k8'
MODE='persistent_shared_queue'
MODEL=dict(path=CFG['model'],dtype='bfloat16',tensor_parallel_size=1,max_model_len=5120,gpu_memory_utilization=.85,seed=42)
SAMPLING=dict(temperature=CFG['temperature'],top_p=CFG['top_p'],top_k=CFG['top_k'],max_tokens=4096,seed=42)


def note(message):
    with (EXP/'POST_TRAINING_STATUS.md').open('a') as f:
        print(f'\n{datetime.now(timezone.utc).isoformat()} {message}',file=f)


def batches(first):
    for path in sorted((EXP/'manifests').glob('candidates-*.jsonl')):
        b=int(path.stem.split('-')[-1])
        if b>=first:yield b,path


@lru_cache(maxsize=6)
def configuration(b,path):
    candidates=read(path)
    directory=RUN/f'batch-{b:04}'
    directory.mkdir(exist_ok=True)
    files=[path,EXP/'configs/protocol.json',EXP/'configs/verifier_decision.json',EXP/'scripts/k8.py',Path(__file__).resolve(),
           EXP/'scripts/prompt.py',EXP/'scripts/reward.py',EXP/'scripts/verify_worker.py',ROOT/'src/generation.py']
    hashes={str(f.relative_to(ROOT)):digest(f) for f in files}
    signature=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    expected=dict(signature=signature,model=MODEL,sampling=SAMPLING,seeds=SEEDS,hashes=hashes,
                  scheduler=MODE,questions_per_chunk=CHUNK)
    with (directory/'settings.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        p=directory/'settings.json'
        if p.exists() and json.loads(p.read_text())!=expected:
            prior=json.loads(p.read_text())
            assert all(prior[k]==expected[k] for k in ('model','seeds','sampling','scheduler','questions_per_chunk'))
            for name,h in prior['hashes'].items():
                if expected['hashes'][name]!=h:
                    assert Path(name).name in ('k8.py','dynamic_k8.py') and digest(EXP/'source/code_snapshots'/h/Path(name).name)==h
            p=directory/f'settings-{signature}.json'
        if p.exists():assert json.loads(p.read_text())==expected
        else:
            tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(expected,indent=2));tmp.replace(p)
    return directory,candidates,signature


def next_chunk(first):
    for b,path in batches(first):
        directory,candidates,sig=configuration(b,path)
        for off in range(0,len(candidates),CHUNK):
            dest=directory/f'grades-{off:05}.jsonl'
            if dest.exists():continue
            lock=(directory/f'claim-{off:05}.lock').open('a+')
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close();continue
            if dest.exists():
                lock.close();continue
            return b,off,candidates[off:off+CHUNK],sig,directory,lock
    return None


def gpu_pids(device):
    out=subprocess.check_output(['nvidia-smi','-i',str(device),'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    return [int(p) for p in out.splitlines() if p.strip().isdigit()]


def belongs_to(pid,root):
    while pid>1:
        if pid==root:return True
        try:pid=int(Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[1])
        except FileNotFoundError:return True
    return False


def grade_attempts(attempts, expanded, error_log):
    """Isolate repeated stock-verifier timeouts; never turn a verifier error into reward zero."""
    try:
        return compute_score(['numina15']*len(expanded),[r['text'] for r in attempts],
                             [q['answer'] for q in expanded],attempts)
    except RuntimeError as exc:
        if 'math_verify.errors.TimeoutException' not in str(exc):
            raise
        if len(attempts)==1:
            with error_log.open('a') as f:
                print(json.dumps(dict(id=attempts[0]['id'],seed=attempts[0]['seed'],error=str(exc))),file=f)
            return [dict(grade='grading_failure',score=None)]
        mid=len(attempts)//2
        return (grade_attempts(attempts[:mid],expanded[:mid],error_log)
                +grade_attempts(attempts[mid:],expanded[mid:],error_log))


def characterize(engine,b,off,chunk,sig,directory,device):
    raw=directory/f'raw-{off:05}.jsonl'
    prompts=[];seeds=[];expanded=[]
    for q in chunk:
        prompt=engine.render(math_messages(q['question']))
        assert engine.count_tokens(prompt)==q['prompt_tokens']<=1024
        prompts.extend([prompt]*8);seeds.extend(SEEDS);expanded.extend([q]*8)
    if not raw.exists():
        output=engine.generate(prompts,seeds,[4096]*len(seeds))
        attempts=[dict(id=q['id'],seed=s,signature=sig,text=o['text'],finish_reason=o['finish_reason'],
            prompt_sha256=hashlib.sha256(p.encode()).hexdigest(),prompt_tokens=o['prompt_tokens'],output_tokens=o['output_tokens'],
            batch_wall_seconds=o['batch_wall_seconds'],gpu=device,worker_pid=os.getpid())
            for q,s,p,o in zip(expanded,seeds,prompts,output,strict=True)]
        write(raw,attempts)
    raw_sig=read(raw)[0]['signature']
    if raw_sig!=sig:
        specs=[json.loads(p.read_text()) for p in directory.glob('settings*.json')]
        assert any(sp['signature']==raw_sig and sp['model']==MODEL and sp['sampling']==SAMPLING and sp['seeds']==SEEDS for sp in specs)
    attempts=complete(raw,chunk,raw_sig,False)
    scores=grade_attempts(attempts,expanded,directory/f'grading-errors-{off:05}.jsonl')
    dest=directory/f'grades-{off:05}.jsonl'
    write(dest,[dict(id=r['id'],seed=r['seed'],signature=raw_sig,grading_execution_signature=sig,prompt_tokens=r['prompt_tokens'],output_tokens=r['output_tokens'],
                     finish_reason=r['finish_reason'],grade=s['grade'],score=s['score']) for r,s in zip(attempts,scores,strict=True)])
    complete(dest,chunk,raw_sig,True)
    print(f'Completed batch {b} offset {off}: {len(attempts)} draws',flush=True)


def worker(first,device):
    from src.generation import StudentGenerator
    engine=StudentGenerator(MODEL,SAMPLING)
    try:
        while not enough():
            if any(not belongs_to(p,os.getpid()) for p in gpu_pids(device)):
                print('Device acquired by another process; releasing at chunk boundary.',flush=True)
                return
            task=next_chunk(first)
            if task is None:
                time.sleep(2);continue
            b,off,chunk,sig,directory,lock=task
            with lock:
                characterize(engine,b,off,chunk,sig,directory,device)
    finally:
        engine.close()


def launch(first,devices):
    approval=json.loads((EXP/'configs/verifier_decision.json').read_text())
    assert digest(EXP/'logs/grader_preflight.json')==approval['preflight_sha256']
    assert all(digest(EXP/p)==h for p,h in approval['implementation'].items())
    assert set(devices)<=set(range(8)) and len(devices)==len(set(devices))
    with (RUN/'shared_queue_supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if enough():return
        note(f'Persistent K8 queue PID {os.getpid()}, first candidate batch {first}, eligible GPUs {devices}.')
        workers={};prep=None
        env=dict(os.environ,HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
        try:
            while True:
                if prep and prep.poll() is not None:
                    if prep.returncode:raise RuntimeError(f'Candidate preparation exited {prep.returncode}')
                    prep=None
                for d,p in list(workers.items()):
                    if p.poll() is None:continue
                    if p.returncode:raise RuntimeError(f'GPU {d} worker {p.pid} exited {p.returncode}. Check its log.')
                    del workers[d]
                if enough():
                    # Allow in-flight groups to complete and collect their raw results.
                    if not workers:break
                    time.sleep(2);continue
                items=list(batches(first))
                pending=sum((len(configuration(b,p)[1])+CHUNK-1)//CHUNK-len(list((RUN/f'batch-{b:04}').glob('grades-*.jsonl'))) for b,p in items)
                if pending<=2*len(devices) and not prep:
                    b=items[-1][0]+1 if items else first
                    stamp=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())
                    log=EXP/f'logs/queue-prepare-{b:04}-{stamp}.log'
                    with log.open('x') as f:
                        prep=subprocess.Popen([sys.executable,'-Bu',str(EXP/'scripts/prepare_batch.py'),str(b)],env=env,stdout=f,stderr=subprocess.STDOUT)
                    note(f'Candidate preparation batch {b}, PID {prep.pid}, log {log.name}.')
                for d in devices:
                    if d in workers or gpu_pids(d):continue
                    stamp=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())
                    log=EXP/f'logs/k8-queue-{stamp}-gpu{d}.log'
                    with log.open('x') as f:
                        p=subprocess.Popen([sys.executable,'-Bu',__file__,str(first),'--gpu',str(d)],env=dict(env,CUDA_VISIBLE_DEVICES=str(d)),stdout=f,stderr=subprocess.STDOUT)
                    workers[d]=p
                    note(f'K8 queue worker PID {p.pid}, GPU {d}, log {log.name}.')
                time.sleep(3)
            if prep and prep.wait():raise RuntimeError('Candidate preparation failed during queue drain')
        finally:
            for p in workers.values():
                if p.poll() is None:p.terminate()
            for p in workers.values():p.wait()
            if prep:prep.wait()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('first',type=int)
    parser.add_argument('--gpu',type=int);parser.add_argument('--devices',default='0,1,2,3,4,5,6,7')
    a=parser.parse_args()
    if a.gpu is None:launch(a.first,list(map(int,a.devices.split(','))))
    else:worker(a.first,a.gpu)
