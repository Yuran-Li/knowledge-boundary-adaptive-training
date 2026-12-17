"""Independent frozen-protocol evaluations and cache validation."""
import os as _kbat_os
from protocol import *
import subprocess,time,fcntl
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
import numpy as np
sys.path.append(str(P4))
from evaluate4b import roster
CHECKS={'C2':('C',2),'D2':('D',2)}
DOMAINS=('Zero','Mixed','All-correct','Omni')
@lru_cache
def data():
    import transformers
    tok=transformers.AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    qs={d:[] for d in DOMAINS}
    for r in manifest():
        qs[region(r)].append(dict(id=r['id'],region=region(r),answer=r['answer'],prompt=tok.apply_chat_template(base.math_messages(r['question']),tokenize=False,add_generation_prompt=True)))
    qs['Omni']=roster()
    return qs

def adapter(name):
    return (C_INPUTS if name=='C2' else OUT)/'formal'/CHECKS[name][0]/'round2_adapter'
def tasks_for(name,d,rs,f):
    if f.parent.name=='topup':
        return [(r,j,32000+j) for r in rs for j in range(4,8)]
    assert name=='D2'
    return [(r,j,s) for r in rs for j,s in enumerate(seeds(d))]
def seeds(d):
    return range(2042,2050) if d=='Zero' else range(31000,31008) if d=='Omni' else range(32000,32004)
def jobs():
    ids=roster_ids()
    for name in CHECKS:
        extra=[r for d in ['Mixed','All-correct'] for r in data()[d] if r['id'] in ids]
        assert len(extra)==123
        for j in range(0,len(extra),16):
            yield name,'Mixed',extra[j:j+16],OUT/'evaluation'/name/'topup'/f'{j:04}.jsonl'
    for d in DOMAINS:
        for j in range(0,len(data()[d]),16):
            yield 'D2',d,data()[d][j:j+16],OUT/'evaluation'/'D2'/d/f'{j:04}.jsonl'
@contextmanager
def lock(target):
    target.parent.mkdir(parents=True,exist_ok=True)
    with Path(str(target)+'.lock').open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:yield False;return
        yield not target.exists()
def infer(omni):
    from run5 import available
    assert os.environ['CUDA_VISIBLE_DEVICES'] in available()
    from sampler import LLM,LoRARequest,SamplingParams
    llm=None;c=config()
    for name,d,rs,f in jobs():
        if (d=='Omni')!=omni:continue
        receipt=f.with_suffix('.timing')
        if receipt.exists():continue
        with lock(receipt) as ok:
            if not ok:continue
            start=time.monotonic()
            if f.exists():
                rr=read(f)
                for r,(q,j,seed_) in zip(rr,tasks_for(name,d,rs,f),strict=True):
                    assert (r['id'],r['prompt'],r['sample_index'],r['seed'],r['checkpoint'])==(q['id'],q['prompt'],j,seed_,name)
                dump(receipt,dict(seconds=None,recovered=True,responses=len(rr),tokens=sum(r['output_tokens'] for r in rr)))
                continue
            if llm is None:llm=LLM(model=MODEL,enable_lora=True,max_lora_rank=64,max_cpu_loras=1,max_loras=1,dtype='bfloat16',
                                   max_model_len=8192 if omni else 5120,seed=42,gpu_memory_utilization=.85)
            arm,round_=CHECKS[name];version=1+list(CHECKS).index(name)
            req=LoRARequest(name,version,str(adapter(name)))
            tasks=tasks_for(name,d,rs,f)
            result=llm.generate([r['prompt'] for r,j,s in tasks],[SamplingParams(temperature=c['temperature'],top_p=c['top_p'],top_k=c['top_k'],max_tokens=4096,seed=s) for r,j,s in tasks],lora_request=req,use_tqdm=False)
            assert set(llm.llm_engine.list_loras())=={version}
            records=[]
            for (r,j,s),o in zip(tasks,result,strict=True):
                y=o.outputs[0];assert y.finish_reason in ('stop','length') and 0<len(y.token_ids)<=4096
                records.append(dict(id=r['id'],checkpoint=name,domain=d,region=r['region'],prompt=r['prompt'],seed=s,sample_index=j,
                                    text=y.text,token_ids=list(y.token_ids),output_tokens=len(y.token_ids),finish_reason=y.finish_reason))
            atomic(f,''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records));dump(receipt,dict(seconds=time.monotonic()-start,responses=len(records),tokens=sum(r['output_tokens'] for r in records)))
def grade(job):
    name,d,rs,f=job;target=f.with_suffix('.grades')
    with lock(target) as ok:
        if not ok:return
        rr=read(f);golds={r['id']:r['answer'] for r in rs}
        if d=='Omni':
            from src.recovery_matrix.math_regrade import regrade_batches
            cfg=json.loads((Path(_kbat_os.environ['KBAT_OMNI_GRADER'])).read_text())['grader_config']
            batch=[dict(problem_id=r['id'],raw_generation=r['text'],finish_reason=r['finish_reason']) for r in rr];gs=[]
            for _,results in regrade_batches([batch[i:i+16] for i in range(0,len(batch),16)],golds,cfg):
                gs.extend(dict(reward=g['is_correct'],grade=g['grading_status'],parseable=g['grading_details']['pred_parsed'],extracted_answer=g['extracted_output']) for g in results)
        else:
            from reward import PYTHON
            items=[dict(text=r['text'],answer=golds[r['id']]) for r in rr]
            gs=json.loads(subprocess.check_output([PYTHON,'-IB',str(OUT/'grade_numina5.py')],input=json.dumps(items),text=True))
        atomic(target,''.join(json.dumps(dict(id=r['id'],sample_index=r['sample_index'],**g),ensure_ascii=False)+'\n' for r,g in zip(rr,gs,strict=True)))
def grading():
    alljobs=list(jobs())
    while True:
        left=[j for j in alljobs if not j[-1].with_suffix('.grades').exists()]
        if not left:return
        ready=[j for j in left if j[-1].with_suffix('.timing').exists()]
        if ready:
            with ThreadPoolExecutor(int(os.getenv('NUMINA_GRADE_WORKERS','4'))) as pool:list(pool.map(grade,ready))
        else:time.sleep(10)
def manage():
    from run5 import available
    for name,(arm,rnd) in CHECKS.items():assert (adapter(name)/'adapter_model.safetensors').is_file()
    assert base.digest(adapter("C2")/"adapter_model.safetensors")==load(OUT/"protocol.json")["c_adapter"]
    for omni in [False,True]:
        tasks=[j[-1].with_suffix('.timing') for j in jobs() if (j[1]=='Omni')==omni];active={}
        while True:
            for d,p in list(active.items()):
                if p.poll() is None:continue
                if p.returncode:raise RuntimeError(f'evaluation GPU {d} failed; inspect logs')
                del active[d]
            remaining=sum(not f.exists() for f in tasks)
            if not remaining and not active:break
            if remaining>len(active):
                for d in available():
                    if d in active or len(active)>=remaining:continue
                    with (OUT/'logs'/f'eval-{d}.log').open('a') as log:
                        active[d]=subprocess.Popen([sys.executable,'-Bu',__file__,'omni' if omni else 'numina'],env=dict(os.environ,CUDA_VISIBLE_DEVICES=d),stdout=log,stderr=subprocess.STDOUT)
            time.sleep(10)
if __name__=='__main__':
    if sys.argv[1]=='grade':grading()
    elif sys.argv[1]=='manage':manage()
    else:infer(sys.argv[1]=='omni')
