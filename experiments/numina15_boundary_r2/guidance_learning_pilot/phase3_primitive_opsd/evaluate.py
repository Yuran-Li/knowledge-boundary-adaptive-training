import os as _kbat_os
from settings import *
import csv
import fcntl
import time
from contextlib import contextmanager
from src.datasets.math import math_messages as omni_messages

CHECKPOINTS=ARMS
ENDPOINT=2*((len(cohort())+7)//8)
def sets():
    roster=[r for r in loadrows(ROOT/'results/section1_multistudent_800_v1/roster.jsonl') if r['split']=='Val']
    strata={r['problem_id']:r['stratum'] for r in csv.DictReader((ROOT/'results/section1_qwen_split_integration_v1/k32_questions.csv').open()) if r['split']=='Val'}
    source=loadrows(Path(_kbat_os.environ['KBAT_OMNI']))
    omni=[dict(id=r['problem_id'],question=source[r['source_index']]['problem'],region=strata[r['problem_id']]) for r in roster]
    assert len(omni)==100 and len(strata)==100
    return {'numina':rows(),'omni':omni}

def chunks(data):
    for cp in CHECKPOINTS:
        for dataset,rs in data.items():
            for i in range(0,len(rs),8):
                path=OUT/'evaluation'/cp/dataset/f'{i:03}.jsonl'
                yield cp,dataset,rs[i:i+8],path

def ready(cp):
    return cp=='Initial' or (OUT/cp/f'checkpoint-{ENDPOINT}/adapter_model.safetensors').is_file() and (OUT/cp/f'checkpoint-{ENDPOINT}/adapter_config.json').is_file()

@contextmanager
def claim(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix('.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:yield False;return
        yield not path.exists()

def worker():
    from sampler import LLM,SamplingParams,LoRARequest
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    data=sets();llm=None
    for cp,dataset,rs,path in chunks(data):
        if not ready(cp) or path.exists():continue
        with claim(path) as granted:
            if not granted:continue
            started=time.monotonic()
            if llm is None:
                llm=LLM(model=MODEL,dtype='bfloat16',enable_lora=True,max_lora_rank=64,max_cpu_loras=1,max_loras=1,
                    max_model_len=8192,gpu_memory_utilization=.85,seed=42)
            req=None if cp=='Initial' else LoRARequest(cp,1+CHECKPOINTS.index(cp),str(OUT/cp/f'checkpoint-{ENDPOINT}'))
            seeds=range(30000,30016) if dataset=='numina' else range(31000,31008)
            tasks=[(r,j,s) for r in rs for j,s in enumerate(seeds)]
            prompts=[tok.apply_chat_template((math_messages if dataset=='numina' else omni_messages)(r['question']),tokenize=False,add_generation_prompt=True) for r,j,s in tasks]
            outs=llm.generate(prompts,[SamplingParams(temperature=.7,top_p=.8,top_k=20,max_tokens=4096,seed=s) for _,_,s in tasks],lora_request=req,use_tqdm=False)
            if req:assert set(llm.llm_engine.list_loras())=={req.lora_int_id}
            records=[]
            for (r,j,s),p,o in zip(tasks,prompts,outs,strict=True):
                y=o.outputs[0]
                assert list(o.prompt_token_ids)==tok.encode(p,add_special_tokens=False)
                records.append(dict(id=r['id'],checkpoint=cp,dataset=dataset,region=r.get('region',r.get('subgroup')),sample_index=j,seed=s,
                    prompt=p,text=y.text,token_ids=list(y.token_ids),generated_tokens=len(y.token_ids),finish_reason=y.finish_reason))
            jsonl(path,records)
            atomic(path.with_suffix('.seconds'),str(time.monotonic()-started))
            print(cp,dataset,path.stem,flush=True)

if __name__=='__main__':worker()
