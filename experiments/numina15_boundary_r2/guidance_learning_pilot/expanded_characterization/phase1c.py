import csv
import json
import sys
import subprocess
import time
import os
from pathlib import Path

OUT=Path(__file__).resolve().parent
PILOT=OUT.parent
EXT=PILOT.parent/"guidance_extension_v2"
sys.path.insert(0,str(PILOT))
from common import CFG, SEEDS, digest, messages, read, write, line
from src.generation import StudentGenerator

def sources():
    seal=json.loads((EXT/'freeze_v2.json').read_text())
    for name in ('merged_manifest_v2.jsonl','extension_questions.jsonl'):
        assert digest(EXT/name)==seal['files'][name]
    for name,h in json.loads((PILOT/'freeze.json').read_text()).items():
        assert digest(EXT/'generate_paired_guidance.txt' if name.startswith('prompts/') else PILOT/name)==h
    meta={r['id']:r for r in read(EXT/'merged_manifest_v2.jsonl')}
    qs=[q for q in read('../manifests/training.jsonl') if q['k8_correct']==0]
    assert len(qs)==len(meta)==500 and set(meta)=={q['id'] for q in qs}
    return qs,meta

def relation(m):
    if m['flags']['R']['verdict'] in ('ok','uncertain'):
        assert m['fields']['relation'].strip()
        return m['fields']['relation']

def engine():
    return StudentGenerator(dict(path=CFG['model'],dtype='bfloat16',tensor_parallel_size=1,
        gpu_memory_utilization=.85,max_model_len=5120,seed=42),{k:CFG[k] for k in ('temperature','top_p','top_k')})

def requests(e,q,m):
    guidance=relation(m)
    for c in (('C0','R') if guidance else ('C0',)):
        p=e.render(messages(q,c,guidance))
        assert e.count_tokens(p)+4096<=5120
        for j,s in enumerate(SEEDS):yield dict(id=q['id'],condition=c,prompt=p,sample_index=j,seed=s)

def jobs():
    qs,m=sources()
    extension=[q for q in qs if m[q['id']]['batch']=='extension_v2']
    return [(i//8,extension[i:i+8]) for i in range(0,len(extension),8)],m

def rawpath(k):return OUT/'parts'/f'raw-{k:03d}.jsonl'
def gradepath(k):return OUT/'parts'/f'grades-{k:03d}.jsonl'

def generate(rank,size):
    tasks,m=jobs();e=engine()
    try:
        for k,batch in tasks[rank::size]:
            path=rawpath(k)
            if path.exists():continue
            rr=[r for q in batch for r in requests(e,q,m[q['id']])]
            outs=e.generate([r['prompt'] for r in rr],[r['seed'] for r in rr],[4096]*len(rr))
            for r,o in zip(rr,outs,strict=True):
                r.update({k:o[k] for k in ('text','token_ids','output_tokens','finish_reason')})
            write(path,rr)
    finally:e.close()

def grade_part(task):
    import fcntl
    from reward import PYTHON
    from dynamic_k8 import grade_attempts
    k,batch=task
    dest=gradepath(k)
    with dest.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if dest.exists():return
        rr=read(rawpath(k))
        ans={q['id']:q['answer'] for q in batch}
        texts=[r['text'] for r in rr]
        gs=grade_attempts(rr,[{'answer':ans[r['id']]} for r in rr],OUT/'logs'/f'grader-errors-{k:03d}.jsonl')
        extracted=json.loads(subprocess.check_output([PYTHON,'-IB',str(PILOT/'extract.py')],input=json.dumps(texts),text=True))
        for r,g,a in zip(rr,gs,extracted,strict=True):
            assert g['grade']=='grading_failure' or (a is None)==(g['grade']=='unparseable')
            r.update(grade=g['grade'],reward=g['score'],extracted_answer=a)
        write(dest,rr)

def grade(watch=False):
    from concurrent.futures import ThreadPoolExecutor
    tasks,_=jobs()
    while True:
        pending=[t for t in tasks if not gradepath(t[0]).exists()]
        if not pending:return
        ready=[t for t in pending if rawpath(t[0]).exists()]
        if not ready and not watch:raise RuntimeError("Missing generation shards")
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(grade_part,ready))
        if watch and not ready:time.sleep(15)

def score(rank,size):
    from reliance import sequence_logp, torch, AutoModelForCausalLM, AutoTokenizer
    model=None
    tasks,_=jobs()
    for k,batch in tasks[rank::size]:
        dest=OUT/'parts'/f'scores-{k:03d}.jsonl'
        if dest.exists():continue
        rr=read(gradepath(k));base={r['id']:r['prompt'] for r in rr if r['condition']=='C0'}
        scores=[]
        for r in rr:
            if r['condition']!='R' or not r['reward']:continue
            if model is None:
                tok=AutoTokenizer.from_pretrained(CFG['model'],local_files_only=True)
                model=AutoModelForCausalLM.from_pretrained(CFG['model'],torch_dtype=torch.bfloat16,local_files_only=True).to('cuda').eval()
            n=r['output_tokens']
            g,u=[sequence_logp(model,tok.encode(p,add_special_tokens=False),r['token_ids']) for p in (r['prompt'],base[r['id']])]
            scores.append(dict(**{k:r[k] for k in ('id','condition','sample_index','output_tokens','finish_reason')},
                               guided_logp=g,unguided_logp=u,guided_nll=-g/n,unguided_nll=-u/n,logp_difference=g-u,reliance=(g-u)/n))
        write(dest,scores)

if __name__=='__main__':
    stage=sys.argv[1]
    if stage in ('grade','watch-grade'):grade(stage=='watch-grade')
    else:
        t=time.monotonic()
        try:{'generate':generate,'score':score}[stage](*map(int,sys.argv[2:]))
        finally:
            with (OUT/'logs'/f'{stage}-{sys.argv[2]}.time').open('a') as f:f.write(str(time.monotonic()-t)+'\n')
