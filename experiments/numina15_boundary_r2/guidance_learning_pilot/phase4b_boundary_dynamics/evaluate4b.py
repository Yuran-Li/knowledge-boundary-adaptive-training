import os as _kbat_os
from common4b import *
import csv,fcntl,subprocess
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
@contextmanager
def claim(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix('.lock').open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:yield False;return
        yield not path.exists()
@lru_cache
def roster():
    from src.datasets.math import math_messages as omni_messages
    from src.recovery_matrix.math_regrade import REFERENCE_FIXES
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    src=Path(_kbat_os.environ['KBAT_OMNI'])
    meta={r['source_index']:r['problem_id'] for r in rows(Path(_kbat_os.environ['KBAT_ROSTER'])) if r['split']=='Val'}
    # Source indices select only Validation rows for JSON decoding.
    with src.open() as f: raw={meta[i]:json.loads(l) for i,l in enumerate(f) if i in meta}
    omni=[]
    for file in sorted((Path(_kbat_os.environ['KBAT_HISTORY'])/'experiments/numina15_boundary_r2/guidance_learning_pilot/phase2_learning_comparison_461/evaluation/Initial/omni').glob('*.jsonl')):
        for row in rows(file):
            if row['sample_index']!=0:continue
            i=row['id'];item=raw[i];answer=item['answer']
            if i in REFERENCE_FIXES:
                old,new=REFERENCE_FIXES[i];assert answer==old;answer=new
            assert tok.apply_chat_template(omni_messages(item['problem']),tokenize=False,add_generation_prompt=True)==row['prompt']
            omni.append(dict(id=i,answer=answer,prompt=row['prompt'],region=row['region']))
    assert {r['id'] for r in omni}==set(raw) and len(omni)==100
    return omni
@lru_cache
def specs():
    cfg=json.loads((OUT/'experiment_config.yaml').read_text())['evaluation']
    obs=observations();zero=[r for r in obs if region(r)=='zero'];high=[r for r in obs if region(r)=='high']
    common={r['id'] for r in rows(P1/'phase2_training_manifest.jsonl')}
    extra=[r for r in zero if r['id'] not in common];assert len(extra)==39
    return dict(zero=(zero,cfg['zero_seeds']),resample=(extra,cfg['initial_repeat_for_39']),mixed=(mixed(),cfg['mixed_high_seeds']),
                high=(high,cfg['mixed_high_seeds']),omni=(roster(),cfg['omni_seeds']))
def jobs(step):
    domains=['resample','mixed','high'] if step==0 else ['zero','mixed','high','omni'] if step==63 else ['zero']
    for ds in domains:
        rs,seeds=specs()[ds]
        for k in range(0,len(rs),16):
            yield ds,rs[k:k+16],seeds,OUT/'evaluation'/str(step)/ds/f'{k:04}.jsonl'
def worker(step):
    from src.generation import StudentGenerator
    from vllm import SamplingParams
    engine=None
    for ds,rs,seeds,path in jobs(step):
        rec=path.with_suffix('.receipt')
        if rec.exists():continue
        with claim(rec) as ok:
            if not ok:continue
            t=time.monotonic();model=MODEL if step==0 else str(OUT/'training'/f'view_{step}')
            if engine is None:
                engine=StudentGenerator(dict(path=model,dtype='bfloat16',tensor_parallel_size=1,gpu_memory_utilization=.85,max_model_len=8192 if ds=='omni' else 5120,seed=42),
                    dict(temperature=.7,top_p=.8,top_k=20))
            tasks=[(r,j,s) for r in rs for j,s in enumerate(seeds)]
            prompts=[r['prompt'] if ds=='omni' else engine.render(math_messages(r['question'])) for r,j,s in tasks]
            assert max(map(engine.count_tokens,prompts))+4096<=5120 or ds=='omni'
            # Phase 2 Omni uses an 8192 context ceiling. Start a new engine process on that boundary.
            if ds=='omni' and engine.model_config['max_model_len']!=8192:return
            out=engine.load_model().generate(prompts,[SamplingParams(temperature=.7,top_p=.8,top_k=20,max_tokens=4096,seed=s) for _,_,s in tasks],use_tqdm=False)
            records=[]
            for (r,j,s),p,o in zip(tasks,prompts,out,strict=True):
                y=o.outputs[0]
                assert list(o.prompt_token_ids)==engine.load_tokenizer().encode(p,add_special_tokens=False)
                assert y.finish_reason in ('stop','length') and 0<len(y.token_ids)<=4096
                records.append(dict(id=r['id'],sample_index=j,seed=s,step=step,dataset=ds,prompt=p,text=y.text,token_ids=list(y.token_ids),
                                    output_tokens=len(y.token_ids),finish_reason=y.finish_reason,region=r.get('region',ds)))
            jsonl(path,records)
            query=subprocess.check_output(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
            dump(rec,dict(gpu_seconds=time.monotonic()-t,device=os.environ['CUDA_VISIBLE_DEVICES'],allocated_snapshot_mib=int(query.strip()),
                          tokens=sum(r['output_tokens'] for r in records),responses=len(records)))
            print(step,ds,path.stem,flush=True)
def grade(job):
    ds,rs,seeds,path=job
    gradepath=path.with_suffix('.grades')
    if gradepath.exists() or not path.with_suffix('.receipt').exists():return
    with claim(gradepath.with_suffix('.grading')) as ok:
        if not ok or gradepath.exists():return
        rr=rows(path);ref={r['id']:r['answer'] for r in rs}
        if ds=='omni':
            from src.recovery_matrix.math_regrade import regrade_batches
            cfg=json.loads((Path(_kbat_os.environ['KBAT_OMNI_GRADER'])).read_text())['grader_config']
            bb=[dict(problem_id=r['id'],raw_generation=r['text'],finish_reason=r['finish_reason']) for r in rr]
            gs=[]
            for _,results in regrade_batches([bb[i:i+16] for i in range(0,len(bb),16)],ref,cfg):
                gs.extend(dict(reward=g['is_correct'],grade=g['grading_status'],parseable=g['grading_details']['pred_parsed'],extracted_answer=g['extracted_output']) for g in results)
        else:
            from dynamic_k8 import grade_attempts
            from reward import PYTHON
            gs=grade_attempts(rr,[dict(answer=ref[r['id']]) for r in rr],OUT/'logs/numina-grading-errors.jsonl')
            aa=json.loads(subprocess.check_output([PYTHON,'-IB',str(PILOT/'extract.py')],input=json.dumps([r['text'] for r in rr]),text=True))
            gs=[dict(reward=g['score'],grade=g['grade'],extracted_answer=a,parseable=a is not None) for g,a in zip(gs,aa,strict=True)]
        jsonl(gradepath,[dict(id=r['id'],sample_index=r['sample_index'],**g) for r,g in zip(rr,gs,strict=True)])
def grader():
    tasks=[j for step in STEPS for j in jobs(step)]
    while True:
        pending=[j for j in tasks if not j[-1].with_suffix('.grades').exists()]
        if not pending:return
        ready=[j for j in pending if j[-1].with_suffix('.receipt').exists()]
        if ready:
            with ThreadPoolExecutor(4) as pool:list(pool.map(grade,ready))
        else:time.sleep(15)
if __name__=='__main__':
    if sys.argv[1]=='grade':grader()
    else:worker(int(sys.argv[1]))
