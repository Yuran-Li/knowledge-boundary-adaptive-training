"""Pooled endpoint, cluster bootstrap and paired contrast tables."""
from itertools import combinations
from functools import lru_cache
import numpy as np
import pandas as pd
from records import OUT, MODELS
NBOOT=5000
SPLITS=['Pool','Train','Val','Test']
PAIRS=[(b,a) for a,b in combinations(MODELS,2)]
@lru_cache(maxsize=100)
def counts(n):
    return np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=NBOOT)/n
def ci(v,den=None):
    x=np.asarray(v,dtype=float)
    if not len(x):return np.nan,np.nan,np.nan
    w=counts(len(x))
    if den is None:s=w@x;est=x.mean()
    else:
        den=np.asarray(den,dtype=float)
        with np.errstate(invalid='ignore',divide='ignore'):s=(w@x)/(w@den)
        est=x.sum()/den.sum() if den.sum() else np.nan
    s=s[np.isfinite(s)]
    return (est,*np.quantile(s,[.025,.975])) if len(s) else (est,np.nan,np.nan)
def entry(v,denominators=None,**kwargs):
    mean,lo,hi=ci(v,denominators)
    return dict(**kwargs,estimate=mean,lo=lo,hi=hi)
def splits(d):
    yield 'Pool',d
    yield from d.groupby('split')
def save(name,rs):
    pd.DataFrame(rs).to_csv(OUT/(name+'.csv'),index=False)

def independent(h):
    scores=[]; boundary=[]; overlap=[]; bins=[]
    for split,g in splits(h.dropna(subset=MODELS)):
        for region,a in [('all',g),*g.groupby('stratum')]:
            for metric in ['acc','pass32']:
                f=a[MODELS]/32 if metric=='acc' else (a[MODELS]>0).astype(float)
                for m in MODELS:
                    den=len(a)*(32 if metric=='acc' else 1)
                    scores.append(entry(f[m],split=split,region=region,metric=metric,model=m,n=len(a),num=int(round(f[m].mean()*den)),den=den))
                for b,c in PAIRS:
                    scores.append(entry(f[b]-f[c],split=split,region=region,metric=metric,model=b+' − '+c,n=len(a)))
            if region=='zero':
                for m in ['Initial','Fresh','SFT','RLVR']:
                    scores.append(entry(a[m]/32,split=split,region='fresh zero',metric='acc',model=m,n=len(a),num=int(a[m].sum()),den=32*len(a)))
                for m in ['Initial','SFT','RLVR']:
                    scores.append(entry((a[m]-a.Fresh)/32,split=split,region='fresh zero',metric='acc',model=m+' − Fresh',n=len(a)))
        b=g.Initial>0
        for event,sel in [('acquired',~b),('regressed',b),('retained',b),('net',b|~b)]:
            a=g[sel];before=b[sel];out={}
            for m in MODELS[1:]:
                after=a[m]>0
                v=(after.astype(int)-before.astype(int)) if event=='net' else (~after if event=='regressed' else after).astype(int)
                out[m]=v;boundary.append(entry(v,split=split,event=event,model=m,n=len(a),count=v.sum()))
            v=out['RLVR']-out['SFT']
            boundary.append(entry(v,split=split,event=event,model='RLVR − SFT',n=len(a),count=v.sum()))
            if event in ['acquired','regressed']:
                x,y=out.values()
                overlap.append(dict(split=split,event=event,n=len(x),sft_only=sum((x==1)&(y==0)),rlvr_only=sum((x==0)&(y==1)),both=sum((x==1)&(y==1)),neither=sum((x==0)&(y==0))))
    for k,g in h.dropna(subset=MODELS).groupby('Historical'):
        for m in MODELS[1:]:
            bins.append(entry((g[m]-g.Initial)/32,k=int(k),model=m,n=len(g),baseline=g.Initial.mean()/32,
                             post=g[m].mean()/32,delta_vs_historical=(g[m].mean()-k)/32))
    save('independent_endpoints',scores);save('boundary',boundary);save('overlap',overlap);save('success_count_curve',bins)
    z=h.dropna(subset=MODELS);z=z[(z.Historical==0)^(z.Initial==0)]
    z.to_csv(OUT/'zero_membership_changes.csv')
    mats=[]
    def state(k):
        return 'U' if pd.isna(k) else 'zero' if k==0 else 'partial' if k<16 else 'high'
    for split,g in splits(h):
        for m in MODELS[1:]:
            for s in ['zero','partial','high','U']:
                sub=g[g.Initial.map(state)==s]
                for t in ['zero','partial','high','U']:
                    n=sum(sub[m].map(state)==t);mats.append(dict(split=split,model=m,initial=s,post=t,n=n,den=len(sub)))
    save('independent_matrices',mats)

def recovery(d,v,h):
    assert (d.valid==4).all()
    d=d.copy()
    d['acc']=d.hits/4;d['rec4']=(d.hits>0).astype(float)
    review=d[d.condition.isin(['revise0','revise1'])].copy()
    review['variant']=review.condition.str[-1].astype(int)
    review=review.merge(v,on=['model','pid','eid','variant'],how='left',validate='one_to_one')
    assert review.verdict.notna().all()
    # Each virtual gate replays the original binary decision and the same four revision draws.
    gated=review.copy();gated['condition']='gate'+gated.variant.astype(str)
    gated.loc[gated.verdict!='INCORRECT',['hits','rec4','acc']]=0
    d=pd.concat([d,gated[d.columns]],ignore_index=True)
    profiles=[]; contrasts=[]
    def profile(part,split,coverage,cond):
        for model,g in part.groupby('model'):
            means=g.groupby('pid')[['acc','rec4']].mean()
            for metric in means:
                total=int(g.hits.sum() if metric=='acc' else g.rec4.sum())
                den=len(g)*(4 if metric=='acc' else 1)
                profiles.append(entry(means[metric],split=split,coverage=coverage,condition=cond,metric=metric,
                                    model=model,questions=len(means),blocks=len(g),draws=4*len(g),num=total,den=den,micro=total/den))
    for split,g in splits(d):
        for cond,x in g.groupby('condition'):
            profile(x,split,'available',cond)
            common=x.groupby(['pid','eid']).model.transform('nunique')==3
            if not common.any():continue
            x=x[common]
            profile(x,split,'matched',cond)
            for metric in ['rec4','acc']:
                a=x.pivot(index=['pid','eid'],columns='model',values=metric).groupby(level=0).mean()
                for b,c in PAIRS:
                    contrasts.append(entry(a[b]-a[c],split=split,scope='between checkpoints',condition=cond,
                                         contrast=b+' − '+c,metric=metric,n=len(a),blocks=len(x)//3))
        for m,x in g.groupby('model'):
            for b,c in [('R1','S1'),('R1','C2'),('R2','S2'),('R2','C2'),
                        ('relation_no_ref','strategy_no_ref'),('relation_no_ref','C2'),
                        ('correction_with_ref','diagnosis_with_ref'),('correction_no_ref','diagnosis_no_ref'),
                        ('revise1','revise0'),('gate0','revise0'),('gate1','revise1')]:
                for coverage,z in [('available',x),('three-model panel',x[x.fixed])]:
                    if coverage=='three-model panel' and b.startswith(('correction','relation_')):continue
                    for metric in ['rec4','acc']:
                        wide=z[z.condition.isin([b,c])].pivot(index=['pid','eid'],columns='condition',values=metric)
                        if b not in wide or c not in wide:continue
                        wide=wide[[b,c]].dropna()
                        if wide.empty:continue
                        diff=(wide[b]-wide[c]).groupby(level=0).mean()
                        contrasts.append(entry(diff,split=split,scope=coverage,condition=b+' − '+c,contrast=m,
                                               metric=metric,n=len(diff),blocks=len(wide)))
    save('recovery_profiles',profiles);save('recovery_contrasts',contrasts)
    # Fixed common errors across models. Restrict each gate to the corresponding review variant.
    ver=[];vpair=[]
    for split,g in splits(review):
        for (j,region),part in [( (j,region),part) for j,x in g.groupby('variant') for region,part in [('all',x),*x.groupby('region')]]:
            match=part.groupby(['pid','eid']).model.transform('nunique')==3
            all_repaired=part.groupby(['pid','eid']).rec4.transform('sum')==3
            for cohort,x in [('available',part),('available repairable',part[part.rec4==1]),
                             ('matched',part[match]),('model repairable',part[match & (part.rec4==1)]),
                             ('common repairable',part[match & all_repaired]),
                             ('early historical partial repairable',part[(part.model=='Initial')&part.legacy_partial&(part.rec4==1)])]:
                if x.empty or (cohort.startswith('early') and (region!='partial' or j!=0)):continue
                z=x.assign(recognized=x.verdict=='INCORRECT',accepted=x.verdict=='CORRECT',unparsed=x.verdict=='UNPARSEABLE',
                           gate=(x.verdict=='INCORRECT')&(x.rec4==1),repaired=x.rec4.astype(int))
                for m,one in z.groupby('model'):
                    mat=one.groupby('pid')
                    for k in ['recognized','accepted','unparsed','gate','repaired']:
                        ver.append(entry(mat[k].sum(),mat.size(),split=split,region=region,variant=j,cohort=cohort,model=m,
                                         metric=k,q=len(mat),num=int(one[k].sum()),den=len(one)))
                if cohort in ['matched','common repairable']:
                    for k in ['recognized','accepted','unparsed','gate','repaired']:
                        wide=z.pivot(index=['pid','eid'],columns='model',values=k).astype(int)
                        for b,c in PAIRS:
                            diff=(wide[b]-wide[c]).groupby(level=0)
                            vpair.append(entry(diff.sum(),diff.size(),split=split,region=region,variant=j,cohort=cohort,
                                         contrast=b+' − '+c,metric=k,q=len(diff),den=len(wide)))
    save('verification',ver);save('verification_contrasts',vpair)
    return d

def states_and_gain(d,h):
    states=['A','B','C','D','E','S-only','U']
    zero=d[(d.region=='zero')&d.fixed]
    mat=[];state_rows=[]
    ids=sorted(zero.pid.unique());assert len(ids)==56
    for pid in ids:
        for m in MODELS:
            x=zero[(zero.pid==pid)&(zero.model==m)].groupby('condition').agg(n=('hits','size'),hits=('hits','sum'))
            state='A' if h.at[pid,m]>0 else 'E'
            if state!='A':
                for s,cols in [('B',['independent','C1','revise0','revise1']),('C',['C2']),('D',['R1','R2']),('S-only',['S1','S2'])]:
                    if x.reindex(cols).hits.gt(0).any():state=s;break
                    if not x.reindex(cols).n.eq(4).all():state='U';break
            state_rows.append(dict(pid=pid,split=h.at[pid,'split'],model=m,state=state))
    ss=pd.DataFrame(state_rows).pivot(index=['pid','split'],columns='model',values='state').reset_index()
    for split,g in splits(ss):
        for m in MODELS[1:]:
            for a in states:
                sub=g[g.Initial==a]
                for b in states:
                    mat.append(dict(split=split,model=m,initial=a,post=b,n=(sub[m]==b).sum(),den=len(sub)))
    save('states',ss.to_dict('records'));save('state_transitions',mat)
    r=d[(d.region=='zero')&(d.model=='Initial')&(d.condition=='R1')].groupby('pid').acc.mean().rename('relation').to_frame().join(h)
    assert len(r)==103 and r.Fresh.notna().all()
    r.to_csv(OUT/'learnability_questions.csv')
    stats=[]
    for label,part in [('all eligible',r),('three-model panel',r.loc[ids])]:
        for split,g in splits(part):
            x=g.relation.to_numpy()
            ix=np.random.default_rng(42).integers(0,len(g),(NBOOT,len(g)))
            for m in MODELS[1:]:
                y=(g[m]-g.Fresh).to_numpy()/32
                def calc(x,y):
                    a=x-x.mean(axis=-1,keepdims=True);b=y-y.mean(axis=-1,keepdims=True)
                    with np.errstate(invalid='ignore',divide='ignore'):
                        cov=(a*b).sum(axis=-1)
                        return cov/np.sqrt((a*a).sum(axis=-1)*(b*b).sum(axis=-1)),25*cov/(a*a).sum(axis=-1),np.nanmean(np.where(x>0,y,np.nan),axis=-1)*100-np.nanmean(np.where(x==0,y,np.nan),axis=-1)*100
                for s,point,bs in zip(['Pearson r','pp per +25pp','any minus no recovery pp'],calc(x,y),calc(x[ix],y[ix])):
                    valid=bs[np.isfinite(bs)]
                    stats.append(dict(cohort=label,split=split,model=m,metric=s,estimate=point,lo=np.quantile(valid,.025),hi=np.quantile(valid,.975),n=len(x),zero_x=sum(x==0),zero_gain=sum(y==0),valid_boot=len(valid)))
    save('learnability',stats)

if __name__=='__main__':
    h=pd.read_csv(OUT/'independent_questions.csv',index_col='problem_id')
    d=pd.read_csv(OUT/'recovery_blocks.csv');v=pd.read_csv(OUT/'review_verdicts.csv')
    independent(h);d=recovery(d,v,h);states_and_gain(d,h)
