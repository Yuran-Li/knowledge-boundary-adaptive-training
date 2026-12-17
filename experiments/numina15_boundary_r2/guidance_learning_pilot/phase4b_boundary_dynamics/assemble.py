"""Construct paired question summaries and validate the raw response keys."""
from evaluate4b import jobs,specs
from common4b import *
import numpy as np
import pandas as pd
import math,re

def aggregate(records):
    n=len(records);assert n in (4,8)
    assert len({r['id'] for r in records})==1 and [r['sample_index'] for r in records]==list(range(records[0]['sample_index'],records[0]['sample_index']+n))
    reward=[r['reward'] for r in records];parsed=np.array([r.get('parseable',r['extracted_answer'] is not None) for r in records],bool)
    lengths=[r.get('output_tokens',r.get('generated_tokens')) for r in records]
    assert all(0<l<=4096 for l in lengths) and all(r['finish_reason'] in ('length','stop') for r in records)
    row=dict(id=records[0]['id'],k=n,graded=sum(x is not None for x in reward),length=np.mean(lengths),truncation=np.mean([r['finish_reason']=='length' for r in records]),
             parseable=parsed.mean(),parsed_n=parsed.sum(),correct_parsed=sum(x==1 and p for x,p in zip(reward,parsed)),total_tokens=sum(lengths))
    ok=row['graded']==n
    y=np.array(reward,dtype=float);s=int(y.sum()) if ok else np.nan
    row.update(correct=s,avg=s/n,passed=int(s>0) if ok else np.nan,state=('Z' if s==0 else 'H' if s==n else 'M') if ok else 'unknown',
        mixed=int(0<s<n) if ok else np.nan,all_zero=int(s==0) if ok else np.nan,all_correct=int(s==n) if ok else np.nan,
        expected_g4=1-(math.comb(s,4)+math.comb(n-s,4))/math.comb(n,4) if ok else np.nan,
        conditional_accuracy=row['correct_parsed']/row['parsed_n'] if ok and row['parsed_n'] else np.nan)
    for i,cut in enumerate(y.reshape(-1,4)):
        row[f'g4_{i}_correct']=sum(cut);row[f'g4_{i}_mixed']=int(0<sum(cut)<4) if np.isfinite(cut).all() else np.nan
    row['fixed_g4_mixed']=np.mean([row[f'g4_{i}_mixed'] for i in range(n//4)])
    return row

def collect():
    zids={r['id'] for r in observations() if region(r)=='zero'}
    records=[];refs=[]
    def append(rs,tag,domain):
        records.append(dict(checkpoint=tag,domain=domain,**aggregate(rs)))
    previous=collections.defaultdict(list)
    for r in rows(P1/'expanded_rollouts.jsonl'):
        if r['condition']=='C0':previous[r['id']].append(r)
    assert set(previous)==zids
    for rs in previous.values():append(sorted(rs,key=lambda r:r['sample_index']),'Initial','zero')
    refs.append(dict(checkpoint='Initial',domain='zero',file=str(P1/'expanded_rollouts.jsonl'),filter='condition == C0',responses=4000))
    for arm,cp in [('Initial','Initial'),('OPSD','full_solution_opsd'),('SFT','full_solution_sft')]:
        for dom in (['numina','omni'] if arm=='Initial' else ['numina']):
            for file in sorted((P2/'evaluation'/cp/dom).glob('*.jsonl')):
                gs=rows(file.with_suffix('.grades'));rr=rows(file);assert len(rr)==len(gs)
                refs.append(dict(checkpoint=arm,domain=dom,file=str(file),grades=str(file.with_suffix('.grades')),responses=len(rr)))
                for r,g in zip(rr,gs,strict=True):
                    assert (r['id'],r['sample_index'])==(g['id'],g['sample_index'])
                    j=r['sample_index'];assert r['seed']==(31000 if dom=='omni' else 30000)+j
                    if dom=='numina':assert r['prompt']==previous[r['id']][0]['prompt']
                    r.update(g)
                for i in range(0,len(rr),8):
                    if dom=='omni':append(rr[i:i+8],'Initial','omni')
                    else:append(rr[i:i+8],arm+('A' if rr[i]['sample_index']==0 else 'B'),'zero')
    for step in STEPS:
        for ds,rs,seeds,file in jobs(step):
            rr=rows(file);gs=rows(file.with_suffix('.grades'));n=len(seeds)
            assert len(rr)==len(gs)==len(rs)*n
            for r,g,(qid,j,seed) in zip(rr,gs,[(q['id'],j,s) for q in rs for j,s in enumerate(seeds)],strict=True):
                assert (r['id'],r['sample_index'],r['seed'])==(qid,j,seed) and (g['id'],g['sample_index'])==(qid,j)
                assert r['dataset']==ds and r['step']==step and r['output_tokens']==len(r['token_ids'])
                if ds in ('zero','resample'):assert r['prompt']==previous[qid][0]['prompt']
                r.update(g)
            for i in range(0,len(rr),n):append(rr[i:i+n],('InitialA' if ds=='resample' else 'Initial') if not step else f'step{step}','zero' if ds=='resample' else ds)
            refs.append(dict(checkpoint=step,domain=ds,file=str(file),grades=str(file.with_suffix('.grades')),responses=len(rr)))
    data=pd.DataFrame(records)
    assert not data.duplicated(['checkpoint','domain','id']).any()
    for k in ['Initial','InitialA',*[f'step{s}' for s in STEPS[1:]]]:assert set(data[(data.domain=='zero')&(data.checkpoint==k)].id)==zids
    data.to_csv(OUT/'question_metrics.csv',index=False);jsonl(OUT/'raw_response_index.jsonl',refs)
    return data

def costs():
    times=[json.loads(p.read_text()) for p in sorted((OUT/'training').glob('timing-*.json'))];assert times and times[-1]['returncode']==0
    tr=OUT/'training';info={}
    files=sorted((OUT/'logs').glob('train-*.log'))+sorted((tr/'ray').glob('session_20*/logs/worker-*.out'))
    for f in files:
        with f.open(errors='replace') as stream:
            for line in stream:
                match=re.search(r'\bstep:(\d+) - (.*)',line)
                if not match:continue
                metrics=info.setdefault(int(match[1]),{})
                for part in match[2].strip().split(' - '):
                    k,sep,v=part.rpartition(':')
                    try:metrics[k]=float(v)
                    except ValueError:pass
    allowed={r['id']:r for r in mixed()};seen=set();steps=[];checkpoints=[]
    for step in range(1,64):
        rs=rows(tr/'rollouts'/f'{step}.jsonl');counter=collections.Counter(r['question_id'] for r in rs)
        assert set(counter.values())=={4} and len(counter)==(8 if step==63 else 16)
        assert not seen.intersection(counter) and set(counter)<=allowed.keys()
        assert all(r['gts']==allowed[r['question_id']]['answer'] and r['score'] in (0,1) and r['step']==step for r in rs)
        seen.update(counter);m=info[step]
        tokens=m['response_length/mean']*len(rs);assert np.isclose(tokens,round(tokens),atol=.05)
        steps.append(dict(step=step,questions=len(counter),responses=len(rs),generated_tokens=round(tokens),
             peak_allocated_gib=m['perf/max_memory_allocated_gb'],gradient_norm=m['actor/grad_norm'],step_seconds=m['timing_s/step']))
        if step in STEPS:
            file=tr/'checkpoints'/f'global_step_{step}/data.pt';assert file.is_file()
            t=file.stat().st_mtime
            hours=sum(max(0,min(t,r['end'])-r['start'])*4/3600 for r in times)
            checkpoints.append(dict(step=step,exposure=len(seen),fraction=len(seen)/1000,tokens=sum(s['generated_tokens'] for s in steps),
                    gpu_hours=hours if step<63 else sum(r['gpu_hours'] for r in times),path=str(file.parent)))
    assert len(seen)==1000
    pd.DataFrame(steps).to_csv(OUT/'training_steps.csv',index=False)
    pd.DataFrame([dict(step=0,exposure=0,fraction=0,tokens=0,gpu_hours=0,path=MODEL),*checkpoints]).to_csv(OUT/'checkpoint_summary.csv',index=False)
    cost=[dict(stage='training',checkpoint='Mixed-only',updates=63,questions=1000,responses=4000,tokens=checkpoints[-1]['tokens'],gpu_hours=sum(r['gpu_hours'] for r in times),
              peak_device_mib=max(r['peak_device_mib'] for r in times if r['peak_device_mib'] is not None),peak_allocator_gib=max(r['peak_allocated_gib'] for r in steps))]
    discarded=[r for r in times if r.get('discarded_complete_responses')]
    if discarded:
        cost[0].update(discarded_updates=sum(r['last_logged_step']-r['last_durable_step'] for r in discarded),
            discarded_responses=sum(r['discarded_complete_responses'] for r in discarded),discarded_tokens=sum(r['discarded_tokens'] for r in discarded),
            gpu_hours_lower_bound=True)
    for s in STEPS:
        for domain in dict.fromkeys(ds for ds,*_ in jobs(s)):
            rr=[json.loads(path.with_suffix('.receipt').read_text()) for ds,rs,seeds,path in jobs(s) if ds==domain]
            cost.append(dict(stage='additional_initial_resampling' if domain=='resample' else 'evaluation',domain=domain,checkpoint=s,
                 questions=len(specs()[domain][0]),responses=sum(r['responses'] for r in rr),tokens=sum(r['tokens'] for r in rr),
                 gpu_hours=sum(r['gpu_seconds'] for r in rr)/3600,peak_device_mib=max(r['allocated_snapshot_mib'] for r in rr)))
    pd.DataFrame(cost).to_csv(OUT/'compute_costs.csv',index=False)
