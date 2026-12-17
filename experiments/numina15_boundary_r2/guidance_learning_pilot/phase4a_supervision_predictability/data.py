"""Numina-only reads, fixed seeds and frozen cohort checks."""
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
PILOT=OUT.parent
P2=PILOT/'phase2_learning_comparison_461'
P3=PILOT/'phase3_primitive_opsd'
ROOT=PILOT.parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(P2))
import settings as phase2
CFG=json.loads((P2/'experiment_config.yaml').read_text())
ARMS={'initial':'Initial','opsd':'full_solution_opsd','sft':'full_solution_sft'}
LABELS=['Both','SFT-only','OPSD-only','Neither']

def rows(file):
    with file.open() as f:return [json.loads(line) for line in f]

def write_json(path,value):
    temp=path.with_suffix('.partial')
    temp.write_text(json.dumps(value,allow_nan=False));temp.replace(path)

def chunks():
    return sorted((P2/'evaluation/Initial/numina').glob('*.jsonl'))

def entropy(labels):
    if not labels:return np.nan
    p=np.array(list(collections.Counter(labels).values()))/len(labels)
    return -np.sum(p*np.log(p))

def category(s,o):
    return LABELS[0 if s and o else 1 if s else 2 if o else 3]

def overlap(outcomes):
    primary=outcomes[outcomes.initial_count==0]
    for kind,cols in [('acquisition',['sft_acquired','opsd_acquired']),('mixed_reward',['sft_emerged','opsd_emerged'])]:
        result=[]
        for group,d in [('overall',primary),*primary.groupby('group')]:
            s,o=(d[c].astype(bool) for c in cols)
            counts=[(s&o).sum(),(s&~o).sum(),(~s&o).sum(),(~s&~o).sum()]
            union=(s|o).sum();both=counts[0]
            row=dict(group=group,n=len(d),intersection=both,union=union,jaccard=both/union if union else np.nan,
                     p_sft_given_opsd=both/o.sum() if o.any() else np.nan,p_opsd_given_sft=both/s.sum() if s.any() else np.nan)
            for k,v in zip(LABELS,counts):
                row[k]=int(v);row[k+'_rate']=v/len(d)
            result.append(row)
        pd.DataFrame(result).to_csv(OUT/(kind+'_overlap.csv'),index=False)

def prepare():
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(CFG['model'],local_files_only=True)
    manifest={r['id']:r for r in phase2.rows()};features=[];outcomes=[]
    for file in chunks():
        rs=rows(file);grades=rows(file.with_suffix('.grades'))
        assert [(r['id'],r['sample_index']) for r in rs]==[(r['id'],r['sample_index']) for r in grades]
        frame=pd.DataFrame([dict(**r,**{k:g[k] for k in ('reward','parseable','extracted_answer')}) for r,g in zip(rs,grades)])
        scores={}
        for arm,checkpoint in ARMS.items():
            gf=rows(P2/'evaluation'/checkpoint/'numina'/file.with_suffix('.grades').name)
            assert [(r['id'],r['sample_index']) for r in gf]==[(r['id'],r['sample_index']) for r in rs]
            scores[arm]=np.array([r['reward'] for r in gf]).reshape(-1,16)
            assert np.isin(scores[arm],[0.,1.]).all()
        for idx,(qid,g) in enumerate(frame.groupby('id',sort=False)):
            r=manifest[qid];a,h=phase2.encoded(tok,r,'full_solution_sft')
            assert list(g.sample_index)==list(range(16)) and list(g.seed)==list(range(30000,30016))
            assert all(tok.encode(p,add_special_tokens=False)==a for p in g.prompt.unique())
            assert all(len(y)==n for y,n in zip(g.token_ids,g.generated_tokens))
            assert r['historical_initial_correct']==0 and r['C0_graded_draws']==r['R_graded_draws']==8
            labs=g.loc[g.parseable,'extracted_answer'].tolist()
            assert all(isinstance(v,str) and v for v in labs)
            n=len(labs);counts=collections.Counter(labs)
            features.append(dict(id=qid,group=r['subgroup'],question_tokens=len(tok.encode(r['question'],add_special_tokens=False)),
                reference_tokens=len(tok.encode(r['reference_solution'],add_special_tokens=False)),initial_length=g.generated_tokens.mean(),
                truncation=g.finish_reason.eq('length').mean(),parseable=n/16,dominant=max(counts.values())/n if n else np.nan,
                distinct=len(counts),pair_agreement=sum(k*(k-1) for k in counts.values())/(n*(n-1)) if n>=2 else np.nan,
                answer_entropy=entropy(labs),c0_avg=r['c0_correct']/8,relation_avg=r['r_correct']/8,relation_pass=int(r['r_correct']>0),
                relation_gain=(r['r_correct']-r['c0_correct'])/8))
            out=dict(id=qid,group=r['subgroup'])
            for arm in ARMS:
                y=scores[arm][idx];s=int(y.sum())
                cuts=y.reshape(2,8).sum(1);mixed=(cuts>0)&(cuts<8)
                out.update({arm+'_avg':s/16,arm+'_count':s,arm+'_pass':int(s>0),arm+'_fixed_mixed':mixed.mean()})
                for size in [4,8]:
                    out[f'{arm}_expected_g{size}']=1-(math.comb(s,size)+math.comb(16-s,size))/math.comb(16,size)
            for arm in ('opsd','sft'):
                out[arm+'_gain']=out[arm+'_avg']-out['initial_avg']
                out[arm+'_acquired']=int(out['initial_count']==0 and out[arm+'_pass'])
                out[arm+'_emerged']=int(out['initial_count']==0 and out[arm+'_fixed_mixed']>0)
            out['advantage']=out['sft_avg']-out['opsd_avg']
            out['acquisition_class']=category(out['sft_acquired'],out['opsd_acquired'])
            out['sft_only']=int(out['acquisition_class']=='SFT-only');out['opsd_only']=int(out['acquisition_class']=='OPSD-only')
            outcomes.append(out)
    f=pd.DataFrame(features);o=pd.DataFrame(outcomes)
    assert len(set(f.id))==len(f)==461 and sum(o.initial_count==0)==414
    signals=pd.read_csv(P3/'learning_signal_transitions.csv').query("cohort=='all461' and group=='overall'").set_index('checkpoint')
    for arm,cp in ARMS.items():
        assert 2*o[arm+'_fixed_mixed'].sum()==signals.loc[cp,'g8_mixed_groups']
        if arm!='initial':assert o[arm+'_emerged'].sum()==signals.loc[cp,'zero_to_mixed']
    f.to_csv(OUT/'cache/cpu_features.csv',index=False);o.to_csv(OUT/'question_level_outcomes.csv',index=False);overlap(o)
if __name__=='__main__':prepare()
