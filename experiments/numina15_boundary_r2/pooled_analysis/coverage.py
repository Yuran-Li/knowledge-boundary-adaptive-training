"""Coverage-sensitive supplementary checks on the same archived rosters."""
import os as _kbat_os
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from records import OUT, EXP, R, ARCH, MODELS, rows
from analyze import entry, splits, save

def main():
    h=pd.read_csv(OUT/'independent_questions.csv',index_col='problem_id')
    protected={r['id'] for r in rows(EXP/'manifests/protected.jsonl') if r['role']=='confirmation'}
    assert len(protected)==100 and protected.isdisjoint(h.index)
    d=pd.read_csv(OUT/'recovery_blocks.csv')
    assigned=pd.read_csv(OUT/'states.csv').set_index('pid')
    partial=d[(d.fixed)&(d.region=='partial')&(d.condition=='revise0')].groupby(['pid','model']).hits.sum().unstack()
    roster=h[['split']].copy()
    for m in MODELS:
        roster[m]='U'
        roster.loc[h[m]>0,m]='A'
        rescued=partial.index[(partial[m]>0)&(h.loc[partial.index,m]==0)]
        roster.loc[rescued,m]='B'
        roster.loc[assigned.index,m]=assigned[m]
    roster.to_csv(OUT/'roster_states.csv')
    mat=[];states=['A','B','C','D','E','S-only','U']
    for split,g in splits(roster):
        for m in MODELS[1:]:
            for a in states:
                sub=g[g.Initial==a]
                for b in states:
                    mat.append(dict(split=split,model=m,initial=a,post=b,n=(sub[m]==b).sum(),den=len(sub)))
    save('roster_state_transitions',mat)
    # Compare reference/no-reference arms only on identical Initial errors.
    paired=[]
    block=d[d.model=='Initial'].set_index(['pid','eid','condition']).hits
    wt=block.unstack()
    for form in ['diagnosis','correction','strategy','relation']:
        b={'strategy':'S1','relation':'R1'}.get(form,form+'_with_ref')
        c=form+'_no_ref'
        z=wt[[b,c]].dropna()
        for metric,a in [('acc',z/4),('rec4',(z>0).astype(int))]:
            diff=(a[b]-a[c]).groupby(level='pid').mean()
            paired.append(entry(diff,comparison=form+' with minus without reference',metric=metric,n=len(diff),blocks=len(z)))
    save('reference_source_contrasts',paired)
    profiles=[];effects=[]
    v=pd.read_csv(OUT/'review_verdicts.csv')
    original=d[d.condition.isin(['revise0','revise1'])].copy()
    original['variant']=original.condition.str[-1].astype(int)
    original=original.merge(v,on=['model','pid','eid','variant'],validate='one_to_one')
    original.loc[original.verdict!='INCORRECT','hits']=0
    original['condition']='gate'+original.variant.astype(str)
    all_blocks=pd.concat([d,original[d.columns]],ignore_index=True)
    conditions=['independent','C1','C2','revise0','revise1','gate0','gate1','S1','R1','S2','R2']
    forms=['strategy_no_ref','relation_no_ref','diagnosis_no_ref','correction_no_ref','S1','R1','diagnosis_with_ref','correction_with_ref','C2']
    for cohort,g,cols in [('complete zero battery',all_blocks[all_blocks.fixed & (all_blocks.region=='zero')],conditions),
                          ('eight historical teacher forms',all_blocks[(all_blocks.model=='Initial') & (all_blocks.split=='Train')],forms)]:
        for model,part in g.groupby('model'):
            w=part.pivot(index=['pid','eid'],columns='condition',values='hits')[cols].dropna()
            assert len(w)==(224 if cohort=='complete zero battery' else 479)
            for metric,a in [('acc',w/4),('rec4',(w>0).astype(float))]:
                byq=a.groupby(level='pid').mean()
                for c in cols:
                    profiles.append(entry(byq[c],cohort=cohort,model=model,condition=c,metric=metric,n=len(byq),blocks=len(w),draws=len(w)*4))
                    if c!='C2':
                        effects.append(entry(byq[c]-byq.C2,cohort=cohort,model=model,condition=c+' − C2',metric=metric,n=len(byq),blocks=len(w)))
    save('common_battery_profiles',profiles);save('common_battery_contrasts',effects)
    # Same protocol and covariates as the original predictive comparison. Regression is on saved scores.
    q=pd.read_csv(OUT/'learnability_questions.csv',index_col='pid')
    tmp=[]
    for r in rows(EXP/'evaluation/Initial/fresh_zero/grades.jsonl'):
        if r['problem_id'] in q.index:
            tmp.append(dict(pid=r['problem_id'],cap=r['finish_reason']=='length',span=bool(r['grading_details'].get('vote_key')),prompt=r['prompt_tokens']))
    q=q.join(pd.DataFrame(tmp).groupby('pid').mean())
    import json
    from pathlib import Path
    rev=json.loads((ARCH['Test']/'k32_v1/runtime_config.json').read_text())['dataset_revision']
    source=Path(_kbat_os.environ['HF_HOME'] + '/hub/datasets--KbsdJames--Omni-MATH/snapshots')/rev/'test.jsonl'
    level={f'omni-{i:05d}':r['difficulty'] for i,r in enumerate(rows(source)) if f'omni-{i:05d}' in q.index}
    q['difficulty']=q.index.map(level).astype(float)
    res=[]
    for cohort,g in [('all eligible',q),('three-model panel',q.loc[sorted(assigned.index)])]:
        g=g.sort_index().copy()
        folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(g,g.split))
        for m in MODELS[1:]:
            y=g[m].to_numpy()/32;err={}
            for label,cols in [('base',['Fresh','cap','span','prompt','difficulty']),('plus relation',['Fresh','cap','span','prompt','difficulty','relation'])]:
                pred=np.empty(len(g))
                for tr,te in folds:
                    est=make_pipeline(StandardScaler(),Ridge(alpha=1.0)).fit(g.iloc[tr][cols],y[tr])
                    pred[te]=est.predict(g.iloc[te][cols]).clip(0,1)
                err[label]=abs(pred-y)
            res.append(entry(err['base']-err['plus relation'],cohort=cohort,model=m,n=len(g),base_mae=err['base'].mean(),with_relation_mae=err['plus relation'].mean()))
    save('predictive_comparison',res)
if __name__=='__main__':main()
