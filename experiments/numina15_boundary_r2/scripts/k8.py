"""Characterize one candidate batch on explicitly assigned idle GPUs, with resumable raw shards."""
import os as _kbat_os
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from reward import compute_score

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
sys.path.insert(0,str(ROOT))
CFG = json.loads((EXP/'configs/protocol.json').read_text())
CFG['model'] = _kbat_os.environ['KBAT_MODEL']
SEEDS = CFG['seeds']
CHUNK = 16


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write(path, values):
    tmp=path.with_suffix('.partial')
    tmp.write_text(''.join(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n' for x in values))
    tmp.replace(path)


def complete(path, chunk, signature, graded):
    rows=read(path)
    keys=[(r['id'],r['seed']) for r in rows]
    expected=[(r['id'],s) for r in chunk for s in SEEDS]
    assert keys==expected
    for r in rows:
        assert r['signature']==signature and r['finish_reason'] in ('length','stop')
        assert 0<r['output_tokens']<=4096 and r['prompt_tokens']+4096<=5120
        if graded:
            if r['grade']=='grading_failure':
                assert r['score'] is None
            else:
                assert r['grade'] in {'correct','incorrect','unparseable'} and r['score']==float(r['grade']=='correct')
    return rows


def enough():
    counts=Counter()
    for path in sorted((EXP/'runs/k8').glob('batch-*/grades-*.jsonl')):
        by_id={}
        for r in read(path):
            by_id.setdefault(r['id'],{})[r['seed']]=r['score']
        for scores in by_id.values():
            assert set(scores)==set(SEEDS)
            if None not in scores.values():counts[sum(scores.values())]+=1
    return counts[0]>=500 and counts[8]>=500 and sum(counts[k] for k in range(1,8))>=1000


def worker(batch,rank,size):
    from prompt import math_messages
    from src.generation import StudentGenerator
    directory=EXP/'runs/k8'/f'batch-{batch:04}'
    path=EXP/'manifests'/f'candidates-{batch:04}.jsonl'
    candidates=read(path)
    params=dict(temperature=CFG['temperature'],top_p=CFG['top_p'],top_k=CFG['top_k'],max_tokens=4096,seed=42)
    model=dict(path=CFG['model'],dtype='bfloat16',tensor_parallel_size=1,max_model_len=5120,gpu_memory_utilization=.85,seed=42)
    hashes={str(p.relative_to(ROOT)):digest(p) for p in [path,EXP/'configs/protocol.json',Path(__file__).resolve(),
        EXP/'scripts/reward.py',EXP/'scripts/verify_worker.py',EXP/'scripts/prompt.py',ROOT/'src/generation.py']}
    signature=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    spec=dict(signature=signature,model=model,sampling=params,seeds=SEEDS,hashes=hashes)
    spec_path=directory/'settings.json'
    with (directory/'settings.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if spec_path.exists(): assert json.loads(spec_path.read_text())==spec
        else: spec_path.write_text(json.dumps(spec,indent=2))
    engine=StudentGenerator(model,params)
    try:
        for offset in range(rank*CHUNK,len(candidates),size*CHUNK):
            chunk=candidates[offset:offset+CHUNK]
            raw=directory/f'raw-{offset:05}.jsonl'
            dest=directory/f'grades-{offset:05}.jsonl'
            if dest.exists():
                complete(raw,chunk,signature,False);complete(dest,chunk,signature,True)
                continue
            if enough():break
            prompts=[]; seeds=[]
            for q in chunk:
                prompt=engine.render(math_messages(q['question']))
                assert engine.count_tokens(prompt)==q['prompt_tokens']<=1024
                prompts.extend([prompt]*8);seeds.extend(SEEDS)
            if not raw.exists():
                outs=engine.generate(prompts,seeds,[4096]*len(seeds))
                attempts=[]
                for q,seed,prompt,o in zip([q for q in chunk for _ in SEEDS],seeds,prompts,outs,strict=True):
                    attempts.append(dict(id=q['id'],seed=seed,signature=signature,text=o['text'],finish_reason=o['finish_reason'],
                        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),prompt_tokens=o['prompt_tokens'],
                        output_tokens=o['output_tokens'],batch_wall_seconds=o['batch_wall_seconds']))
                write(raw,attempts)
            attempts=complete(raw,chunk,signature,False)
            labels=[q['answer'] for q in chunk for _ in SEEDS]
            scores=compute_score(['numina15']*len(labels),[r['text'] for r in attempts],labels,attempts)
            write(dest,[dict(id=r['id'],seed=r['seed'],signature=signature,prompt_tokens=r['prompt_tokens'],
                output_tokens=r['output_tokens'],finish_reason=r['finish_reason'],grade=s['grade'],score=s['score'])
                for r,s in zip(attempts,scores,strict=True)])
            complete(dest,chunk,signature,True)
            print(f'Completed and scored {len(attempts)} draws at offset {offset}',flush=True)
    finally:
        engine.close()


def launch(args):
    # A failed control must be resolved or explicitly accepted by the researcher.
    failures={r['test'] for r in json.loads((EXP/'logs/grader_preflight.json').read_text()) if not r['passed']}
    if failures:
        approval=EXP/'configs/verifier_decision.json'
        if not approval.exists():raise SystemExit('Pending researcher decision on verifier preflight.')
        record=json.loads(approval.read_text())
        assert all(digest(EXP/path)==expected for path,expected in record['implementation'].items())
        assert set(record['accepted_exceptions'])==failures and record['preflight_sha256']==digest(EXP/'logs/grader_preflight.json')
    devices=args.devices.split(',')
    assert len(set(devices))==len(devices) and all(d in '01234567' and len(d)==1 for d in devices)
    root=EXP/'runs/k8';root.mkdir(exist_ok=True)
    directory=root/f'batch-{args.batch:04}';directory.mkdir(exist_ok=True)
    with (root/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if enough():return
        active=[]
        for d in devices:
            out=subprocess.check_output(['nvidia-smi','-i',d,'--query-compute-apps=pid','--format=csv,noheader'],text=True)
            if not out.strip():active.append(d)
        if not active:raise RuntimeError('No assigned idle GPU')
        procs=[];stamp=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())
        try:
            for rank,d in enumerate(active):
                log=EXP/'logs'/f'k8-{args.batch:04}-{stamp}-gpu{d}.log'
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=d,HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2')
                with log.open('x') as stream:
                    p=subprocess.Popen([sys.executable,'-Bu',__file__,str(args.batch),'--worker',str(rank),str(len(active))],env=env,stdout=stream,stderr=subprocess.STDOUT)
                procs.append(p)
                with (EXP/'POST_TRAINING_STATUS.md').open('a') as f:
                    print(f'\nK8 batch {args.batch}, host PID {p.pid}, GPU {d}, supervisor {os.getpid()}, log {log.name}. Resume with the same batch command on available devices.',file=f)
            while any(p.poll() is None for p in procs):
                if any(p.returncode not in (None,0) for p in procs):raise RuntimeError('K8 worker failed; inspect its retained log.')
                time.sleep(3)
            if any(p.returncode for p in procs):raise RuntimeError('K8 worker failed.')
        finally:
            for p in procs:
                if p.poll() is None:p.terminate()
            for p in procs:p.wait()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('batch',type=int);parser.add_argument('--devices',default='0,1,2,3,4,5,6,7')
    parser.add_argument('--worker',nargs=2,type=int)
    a=parser.parse_args()
    if a.worker is None and a.batch >= 5:
        from dynamic_k8 import launch as launch_queue
        launch_queue(5,list(range(8)))
    elif a.worker is None:launch(a)
    else:worker(a.batch,*a.worker)
