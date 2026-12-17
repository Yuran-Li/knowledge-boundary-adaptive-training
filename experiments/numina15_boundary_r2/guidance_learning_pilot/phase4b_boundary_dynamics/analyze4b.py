from assemble import *
from scipy.stats import rankdata,spearmanr
from sklearn.metrics import roc_auc_score
from itertools import product
B=10000
TAGS=['Initial',*[f'step{s}' for s in STEPS[1:]]]
def boot(values):
    a=np.asarray(values,dtype=float);a=a[np.isfinite(a)]
    if not len(a):return (np.nan,np.nan,np.nan)
    rng=np.random.default_rng(42);v=[]
    for _ in range(20):v.extend(a[rng.integers(len(a),size=(500,len(a)))].mean(1))
    return (a.mean(),*np.quantile(v,[.025,.975]))
def save(name,rows_):
    f=pd.DataFrame(rows_);f.to_csv(OUT/(name+'.csv'),index=False);return f
def wide(df,domain,tag):
    return df[(df.domain==domain)&(df.checkpoint==tag)].set_index('id').sort_index()
def align(a,b):
    ids=a.index.intersection(b.index).sort_values()
    ids=ids[(a.loc[ids].state!='unknown')&(b.loc[ids].state!='unknown')]
    return a.loc[ids],b.loc[ids]
def transitions(a,b,domain,tag1,tag2,kind):
    a,b=align(a,b);out=[]
    for s,t in product('ZMH',repeat=2):
        denom=int((a.state==s).sum());n=int(((a.state==s)&(b.state==t)).sum())
        out.append(dict(domain=domain,comparison=kind,baseline=tag1,checkpoint=tag2,source=s,destination=t,count=n,source_denominator=denom,
                        rate=n/denom if denom else np.nan,paired_n=len(a),share_of_all=n/len(a)))
    return out
def comparison(a,b):
    a,b=align(a,b);basezero=a.passed==0;basepos=~basezero;acq=basezero&(b.passed==1);lost=basepos&(b.passed==0)
    row=dict(n=len(a),baseline_zero=int(basezero.sum()),baseline_positive=int(basepos.sum()),acquired=int(acq.sum()),regressed=int(lost.sum()),
             retained=int((basepos&(b.passed==1)).sum()),net=int(acq.sum()-lost.sum()),new_mixed=int((basezero&(b.mixed==1)).sum()),
             new_all_one=int((basezero&(b.all_correct==1)).sum()),retention_rate=b.loc[basepos,'passed'].mean())
    items=dict(delta_avg=b.avg-a.avg,delta_pass=b.passed-a.passed,delta_mixed=b.mixed-a.mixed,net_rate=acq.astype(int)-lost.astype(int),
               acquisition=b.loc[basezero,'passed'],regression=1-b.loc[basepos,'passed'],new_mixed_rate=b.loc[basezero,'mixed'])
    for key,v in items.items():row[key],row[key+'_lo'],row[key+'_hi']=boot(v)
    for j in range(int(b.k.iloc[0])//4):
        aa=a[f'g4_{j}_mixed'];bb=b[f'g4_{j}_mixed']
        for key,flag in [('new_g4_any',aa.eq(0)&bb.eq(1)),('new_g4_from_zero_q',basezero&bb.eq(1)),('lost_g4',aa.eq(1)&bb.eq(0))]:
            row[key]=row.get(key,0)+int(flag.sum())
    row['new_g8_any']=int(((a.mixed==0)&(b.mixed==1)).sum()) if b.k.iloc[0]==8 else np.nan
    return row
def describe(a):
    valid=a[a.state!='unknown'];total=valid.parsed_n.sum()
    return dict(roster=len(a),n=len(valid),missing=len(a)-len(valid),correct=int(valid.correct.sum()),solvable=int(valid.passed.sum()),
        **{k:valid[k].mean() for k in ['avg','passed','all_zero','mixed','all_correct','fixed_g4_mixed','expected_g4','length','truncation','parseable']},
        conditional_accuracy=valid.correct_parsed.sum()/total if total else np.nan)
def temporal(z):
    rows_=[]
    for i in z['Initial'].index:
        r=dict(id=i)
        series=[z[t].loc[i] for t in TAGS]
        for step,q in zip(STEPS,series):
            for k in ['avg','state','passed','mixed','correct']:r[f'{k}_{step}']=q[k]
        if any(q.state=='unknown' for q in series):
            rows_.append(dict(**r,category='incomplete'));continue
        pos=np.array([bool(q.passed) for q in series]);mix=np.array([bool(q.mixed) for q in series])
        first=next((j for j,v in enumerate(pos) if v),None)
        fm=next((j for j,v in enumerate(mix) if v),None)
        cat='initially_solvable' if pos[0] else 'persistently_unsolved' if first is None else 'late_emerging' if first==4 else 'newly_solvable_and_retained' if pos[-1] else 'temporarily_solvable'
        r.update(category=cat,first_positive=STEPS[first] if first is not None else np.nan,first_mixed=STEPS[fm] if fm is not None else np.nan,
            positive_checks=int(pos.sum()),max_avg=max(q.avg for q in series),final_avg=series[-1].avg,
            auc=np.trapezoid([q.avg for q in series],x=[0,.256,.512,.768,1]),
            final_if_new=bool(pos[-1]) if first not in (None,0) else np.nan,
            next_if_new=bool(pos[first+1]) if first in (1,2,3) else np.nan,
            persistent=int(first in (1,2,3) and all(pos[first:])))
        rows_.append(r)
    return save('question_level_trajectories',rows_)
def zero_analysis(df):
    z={s:wide(df,'zero',s) for s in df[df.domain=='zero'].checkpoint.unique()}
    hist=z['Initial'].copy()
    for k in ['passed','correct','avg','mixed','g4_0_mixed','g4_1_mixed','all_correct']:hist[k]=0
    hist['state']='Z'
    tr=transitions(hist,z['Initial'],'zero','Historical screen','Initial','selection')
    traj=temporal(z);dyn=[]
    for j,tag in enumerate(TAGS):
        snapshot=z[tag]
        a,b=align(z['Initial'],snapshot)
        row=dict(step=STEPS[j]) | describe(snapshot) | comparison(a,b)
        subset=traj[traj.category!='incomplete']
        row['cumulative']=int(subset[[f'passed_{s}' for s in STEPS[:j+1]]].max(axis=1).sum());row['cumulative_n']=len(subset)
        row['ever_new_by_now']=int(((subset.passed_0==0)&subset.first_positive.le(STEPS[j])).sum())
        dyn.append(row);tr+=transitions(a,b,'zero','Initial',tag,'from_initial')
        if j:tr+=transitions(z[TAGS[j-1]],b,'zero',TAGS[j-1],tag,'consecutive')
    save('zero_region_dynamics',dyn);save('knowledge_boundary_transitions',tr)
    common=z['InitialB'].index
    res=[dict(cohort='all500',baseline='historical_0/8',repeat='Initial',**comparison(hist,z['Initial']))]
    for label,ids in [('all500',z['Initial'].index),('common461',common),('other39',z['Initial'].index.difference(common))]:
        for a,b in [('Initial','InitialA'),('Initial','InitialB'),('InitialA','InitialB')]:
            if b=='InitialB' and label!='common461':continue
            res.append(dict(cohort=label,baseline=a,repeat=b,**comparison(z[a].loc[ids],z[b].loc[ids])))
    save('initial_resampling_baseline',res)
    contrasts=[]
    for label,ids,rep in [('all500',z['Initial'].index,'InitialA'),('common461',common,'InitialA'),('common461',common,'InitialB'),('other39',z['Initial'].index.difference(common),'InitialA')]:
        for tag in TAGS[1:]:
            good=[i for i in ids if all(z[k].loc[i,'state']!='unknown' for k in ('Initial',rep,tag))]
            a=z['Initial'].loc[good];b=z[tag].loc[good];c=z[rep].loc[good]
            for outcome,field,mask in [('Avg@8','avg',a.passed>=0),('Pass@8','passed',a.passed>=0),('G8_mixed','mixed',a.passed>=0),
                                    ('acquisition','passed',a.passed==0),('emerging_G8','mixed',a.passed==0),('retention','passed',a.passed==1)]:
                delta=b.loc[mask,field]-c.loc[mask,field];v,l,h=boot(delta)
                post,pl,ph=boot(b.loc[mask,field]-a.loc[mask,field]);noise,nl,nh=boot(c.loc[mask,field]-a.loc[mask,field])
                contrasts.append(dict(cohort=label,repeat=rep,checkpoint=tag,outcome=outcome,n=int(mask.sum()),post_change=post,post_lo=pl,post_hi=ph,
                     resampling_change=noise,resample_lo=nl,resample_hi=nh,increment=v,lower95=l,upper95=h))
    save('transfer_vs_resampling',contrasts)
    return z,traj

def retention(df):
    for ds,name in [('mixed','mixed_region_performance'),('high','all_correct_retention'),('omni','omni_validation_results')]:
        initial=wide(df,ds,'Initial');final=wide(df,ds,'step63');a,b=align(initial,final)
        groups=pd.Series(ds,index=a.index)
        if ds=='omni':groups=pd.Series({r['id']:r['region'] for r in specs()['omni'][0]}).reindex(a.index)
        out=[]
        for g in ['overall',*sorted(groups.unique())] if ds=='omni' else ['overall']:
            ids=groups.index if g=='overall' else groups.index[groups==g]
            aa=a.loc[ids];bb=b.loc[ids]
            for tag,sub in [('Initial',aa),('step63',bb)]:
                row=dict(group=g,checkpoint=tag) | describe(sub) | comparison(aa,sub)
                for src,dst in product('ZMH',repeat=2):
                    row[src+'to'+dst]=int(((aa.state==src)&(sub.state==dst)).sum())
                    row[src+'_n']=int((aa.state==src).sum())
                out.append(row)
        save(name,out)
        pairs=a[['state','avg']].join(b[['state','avg']],lsuffix='_initial',rsuffix='_final');pairs['delta_avg']=pairs.avg_final-pairs.avg_initial
        pairs.to_csv(OUT/(ds+'_paired_questions.csv'))

def overlap(z):
    rr=[];members=[]
    for half in ['A','B']:
        ids=z['SFT'+half].index
        a=z['Initial'].loc[ids];base2=z['Initial'+half].loc[ids]
        for criterion,base in [('shared_phase1c',a),('phase2_seed_matched_for_direct',base2)]:
            # Common baseline for intersections; RLVR production seeds match Phase 1C, direct arms match the corresponding Initial K16 half.
            arms={'Initial':base,'RLVR':z['step63'].loc[ids],'OPSD':z['OPSD'+half],'SFT':z['SFT'+half]}
            valid=base.index[np.logical_and.reduce([(x.loc[base.index].state!='unknown').values for x in arms.values()])]
            init=base.loc[valid];active={}
            for name,t in arms.items():
                tt=t.loc[valid];active[name]=set(valid[(init.passed==0)&(tt.passed==1)])
                rr.append(dict(half=half,comparison=criterion,kind='method',method=name) | describe(tt) | comparison(init,tt))
            n0=int((init.passed==0).sum())
            for s,o,r in product([False,True],repeat=3):
                matches=[i for i in valid[init.passed==0] if ((i in active['SFT']),(i in active['OPSD']),(i in active['RLVR']))==(s,o,r)]
                rr.append(dict(half=half,comparison=criterion,kind='intersection',SFT=s,OPSD=o,RLVR=r,count=len(matches),denominator=n0,rate=len(matches)/n0))
            for i in valid:members.append(dict(id=i,half=half,comparison=criterion,baseline_zero=init.loc[i,'passed']==0,**{arm:i in v for arm,v in active.items() if arm!='Initial'}))
        native=[]
        natural,nrl=align(a,z['step63'].loc[ids])
        for name in ['SFT','OPSD']:
            before,after=align(base2,z[name+half]);direct=set(before.index[(before.passed==0)&(after.passed==1)])
            acq=set(natural.index[(natural.passed==0)&(nrl.passed==1)])
            solv=set(nrl.index[nrl.passed==1])
            valid=set(nrl.index)
            direct=direct&valid
            native.append(direct)
            rr.append(dict(half=half,comparison='method_native_baselines',kind='conditional_overlap',method=name,denominator=len(direct),
                count=len(direct&acq),also_final_solvable=len(direct&solv),rate=len(direct&acq)/len(direct) if direct else np.nan))
        direct=native[0]|native[1]
        rr.append(dict(half=half,comparison='method_native_baselines',kind='conditional_overlap',method='SFT_or_OPSD',denominator=len(direct),
            count=len(direct&acq),also_final_solvable=len(direct&solv),rate=len(direct&acq)/len(direct) if direct else np.nan))
    save('acquisition_overlap_methods',rr);save('acquisition_overlap_ids',members)

def features(z,traj):
    sys.path.insert(0,str(P4))
    from associations import weighted_ranks
    from features import BASIC,ANSWER,REL,FORWARD
    f=pd.read_csv(P4/'question_level_features.csv').set_index('id')
    a=z['Initial'].loc[f.index];b=z['step63'].loc[f.index];t=traj.set_index('id').loc[f.index]
    f['fresh_zero']=a.state.eq('Z');f['gain']=b.avg-a.avg;f['final_solvable']=b.passed.where(f.fresh_zero)
    f['new_mixed']=b.mixed.where(f.fresh_zero);f['persistent']=t.persistent.where(f.fresh_zero)
    preds=BASIC+ANSWER+REL+FORWARD;f.to_csv(OUT/'natural_recovery_question_features.csv')
    groups=[('fresh_zero',f[f.fresh_zero]),('all_common',f),('fresh_zero_no_B2',f[f.fresh_zero&f.group.ne('B2')])]
    result=[];dist=[]
    for cohort,frame in groups:
        for target in ['gain','final_solvable','new_mixed','persistent']:
            if cohort=='all_common' and target!='gain':continue
            for col in preds:
                g=frame[[col,target]].dropna();x=g[col].to_numpy();y=g[target].to_numpy();n=len(g)
                measure='spearman' if target=='gain' else 'auroc'
                rng=np.random.default_rng(42);vals=[]
                if len(np.unique(y))>1 and n>1 and (measure=='auroc' or len(np.unique(x))>1):
                    for st in range(0,B+1,250):
                        w=rng.multinomial(n,np.ones(n)/n,size=min(250,B+1-st))
                        if st==0:w[0]=1
                        rx=weighted_ranks(x,w)-n/2
                        with np.errstate(invalid='ignore',divide='ignore'):
                            if measure=='spearman':
                                ry=weighted_ranks(y,w)-n/2
                                v=(w*rx*ry).sum(1)/np.sqrt((w*rx**2).sum(1)*(w*ry**2).sum(1))
                            else:
                                ny=w@y;v=.5+((w*rx)@y)/(ny*(n-ny))
                        vals.extend(v)
                v=np.asarray(vals[1:]);v=v[np.isfinite(v)]
                lo,hi=np.quantile(v,[.025,.975]) if len(v) else [np.nan]*2
                result.append(dict(cohort=cohort,outcome=target,feature=col,n=n,missing=len(frame)-n,positives=int(y.sum()) if measure=='auroc' else np.nan,
                                  metric=measure,estimate=vals[0] if vals else np.nan,lower95=lo,upper95=hi,valid_resamples=len(v)))
                if target=='final_solvable':
                    for k,s in frame.groupby(target):
                        observed=s[col].dropna()
                        dist.append(dict(cohort=cohort,recovered=k,feature=col,n=len(observed),missing=len(s)-len(observed),mean=observed.mean(),
                                         q25=observed.quantile(.25),median=observed.median(),q75=observed.quantile(.75)))
    save('natural_recovery_features',result);save('natural_recovery_distributions',dist)

def first_positives(traj):
    t=traj[traj.category!='incomplete'];out=[]
    for first in STEPS[1:]:
        q=t[t.first_positive==first]
        for later in [s for s in STEPS if s>=first]:
            kept=int(q[f'passed_{later}'].sum())
            out.append(dict(first_step=first,followup_step=later,first_positive_n=len(q),solvable=kept,rate=kept/len(q) if len(q) else np.nan))
    save('recovery_persistence',out)
def k4check(z):
    out=[]
    for post in TAGS:
        a,b=align(z['Initial'],z[post])
        for i in [0,1]:
            for j in [0,1] if post=='Initial' else [i]:
                x=a[f'g4_{i}_correct'];y=b[f'g4_{j}_correct'];mask=x==0
                for k,d in [('delta_avg',(y-x)/4),('delta_pass',(y>0).astype(int)-(x>0).astype(int)),('acquisition',(y[mask]>0).astype(int))]:
                    v,l,h=boot(d)
                    out.append(dict(checkpoint=post,baseline_half=i,post_half=j,outcome=k,n=len(d),estimate=v,lower95=l,upper95=h))
    save('zero_k4_sensitivity',out)
def main():
    df=collect();costs();z,t=zero_analysis(df);retention(df);overlap(z);features(z,t);first_positives(t);k4check(z)
if __name__=='__main__':main()
