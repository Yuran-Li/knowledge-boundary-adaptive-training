"""Validate the merged response keys; summarize and freeze observed question profiles."""
import collections
import hashlib
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from phase1c import OUT,PILOT,EXT,CFG,SEEDS,sources,jobs,gradepath,rawpath,engine,requests,relation,read,write,line,csv,json,digest

def frame(name,rows):
    df=pd.DataFrame(rows)
    df.to_csv(OUT/name,index=False)
    return df

def markdown(df):
    return "\n".join("| "+" | ".join(str(x) for x in row)+" |" for row in
                     [df.columns,["---"]*len(df.columns),*df.round(4).fillna("—").itertuples(index=False,name=None)])

def state(k,n):
    return "all-zero" if k==0 else "all-one" if k==n else "mixed"

def key(r):return r['id'],r['condition'],int(r['sample_index'])

def collect():
    qs,m=sources(); tasks,_=jobs()
    e=engine()
    expected={key(r):r for q in qs for r in requests(e,q,m[q['id']])}
    seen=set();light=[];index=[]
    for path in [PILOT/'rollouts.jsonl']+[gradepath(k) for k,_ in tasks]:
        with path.open() as f, (OUT/'expanded_rollouts.partial').open('w' if path.parent==PILOT else 'a') as dest:
            for n,l in enumerate(f,1):
                r=json.loads(l)
                if path.parent==PILOT and r['condition'] not in ('C0','R'):continue
                k=key(r);check=expected[k]
                assert k not in seen and all(r[col]==v for col,v in check.items())
                seen.add(k)
                assert 0<len(r['token_ids'])==r['output_tokens']<=4096 and r['finish_reason'] in ('stop','length')
                assert (r['grade']=='grading_failure' and r['reward'] is None) or (r['grade'] in ('correct','incorrect','unparseable') and r['reward']==int(r['grade']=='correct'))
                assert r['grade']=='grading_failure' or (r['extracted_answer'] is None)==(r['grade']=='unparseable')
                dest.write(l)
                light.append({x:r[x] for x in ('id','condition','sample_index','reward','grade','finish_reason','output_tokens')})
                index.append(dict(id=k[0],condition=k[1],sample_index=k[2],seed=r['seed'],merged_line=len(light),
                                  source_file=str(path.relative_to(PILOT)),source_line=n,protocol=m[k[0]]['batch']))
    assert seen==expected.keys()
    (OUT/'expanded_rollouts.partial').replace(OUT/'expanded_rollouts.jsonl')
    write(OUT/'merged_rollout_index.jsonl',index)
    scores=pd.concat([pd.read_csv(PILOT/'trajectory_reliance.csv').query("condition=='R'"),
                      pd.DataFrame([r for k,_ in tasks for r in read(OUT/'parts'/f'scores-{k:03d}.jsonl')])],ignore_index=True)
    scored={key(r) for r in scores.to_dict('records')}
    assert len(scores)==len(scored) and scored=={key(r) for r in light if r['condition']=='R' and r['reward']==1}
    assert np.isfinite(scores.reliance).all()
    scores.to_csv(OUT/'trajectory_reliance.csv',index=False)
    return qs,m,pd.DataFrame(light).sort_values(['id','condition','sample_index']),scores

def group_status(rewards):
    return {'G4':[state(sum(rewards[i:i+4]),4) for i in (0,4)],'G8':state(sum(rewards),8)}

def profiles(qs,m,df,scores):
    archives={r['id']:r for r in csv.DictReader((PILOT/'archived_failure_metadata.csv').open())}
    archived_rlvr={r['question_id']:r for r in csv.DictReader((PILOT.parent/'posthoc/rlvr_k8_k4_questions.csv').open())}
    blocks={(i,c):g for (i,c),g in df.groupby(['id','condition'])}
    rho=scores.groupby('id').reliance.mean().to_dict()
    profiles=[];train=[];metrics=[]
    for q in qs:
        i=q['id'];meta=m[i]; gs={};ns={}
        for c in ('C0','R'):
            if (i,c) not in blocks:continue
            g=blocks[i,c];v=g.reward.tolist()
            assert len(g)==8 and g.sample_index.tolist()==list(range(8))
            if g.reward.isna().any():continue
            gs[c]=group_status(v);ns[c]=int(sum(v))
            metrics.append(dict(id=i,condition=c,accuracy=np.mean(v),pass8=int(any(v)),parseable=g.grade.ne('unparseable').mean(),
                length_limit=g.finish_reason.eq('length').mean(),natural=g.finish_reason.eq('stop').mean(),
                mean_length=g.output_tokens.mean(),g4_mixed=gs[c]['G4'].count('mixed')/2,
                g8_mixed=int(gs[c]['G8']=='mixed'),g4_all_zero=gs[c]['G4'].count('all-zero')/2,
                g4_all_one=gs[c]['G4'].count('all-one')/2))
        a=ns.get('C0');b=ns.get('R')
        group='U' if a is None or b is None else 'A' if a else 'B' if b else 'C'
        sub=('B2' if b==8 else 'B1') if group=='B' else group
        change=('increase' if b>a else 'decrease' if b<a else 'equal') if group=='A' else None
        row=dict(id=i,protocol=meta['batch'],verdict=meta['flags']['R']['verdict'],c0_correct=a,r_correct=b,group=group,
                 subgroup=sub,group_A_change=change,question_reliance=rho.get(i))
        for c in ('C0','R'):
            g=blocks.get((i,c))
            row[c+'_observed_successes']=int(g.reward.sum()) if g is not None else None
            row[c+'_graded_draws']=int(g.reward.notna().sum()) if g is not None else 0
        profiles.append(row)
        if group!='U' and q['solution'].strip():
            train.append(dict(**row,question=q['question'],reference_answer=q['answer'],reference_solution=q['solution'],
               relation=relation(meta),relation_flags=meta['flags']['R'],historical_initial_correct=q['k8_correct'],
               reward_status=gs,archived_failure_metadata=archives.get(i),archived_rlvr_record=archived_rlvr.get(i)))
    p=frame('recoverability_groups.csv',profiles)
    qm=pd.DataFrame(metrics).merge(p,on='id')
    qm.to_csv(OUT/'question_metrics.csv',index=False)
    write(OUT/'phase2_training_manifest.jsonl',train)
    return p,qm

def comparisons(p,qm,df,scores):
    margins=[];pairs=[]
    measures=['accuracy','pass8','g4_mixed','g8_mixed','g4_all_zero','g4_all_one','natural','length_limit','parseable','conditional_accuracy','mean_length','median_length']
    cohorts={'combined':p,'pilot_v1':p[p.protocol=='pilot_v1'],'extension_v2':p[p.protocol=='extension_v2'],'ok_only':p[p.verdict=='ok']}
    for label,cohort in cohorts.items():
        ids=sorted(cohort.loc[cohort.group!='U','id'])
        loc=qm[qm.id.isin(cohort.id)]
        for c,g in loc.groupby('condition'):
            sub=df[(df.condition==c)&df.id.isin(g.id)]
            rec=dict(cohort=label,condition=c,questions=len(g),responses=len(sub))
            rec.update(g[[k for k in measures if k in g]].mean().to_dict())
            rec['conditional_accuracy']=sub.reward.sum()/sub.grade.ne('unparseable').sum()
            rec['median_length']=sub.output_tokens.median()
            if c=='R':
                s=scores[scores.id.isin(g.id)]; rec.update(mean_trajectory_reliance=s.reliance.mean(),mean_question_reliance=s.groupby('id').reliance.mean().mean())
            margins.append(rec)
        groups={c:qm[qm.condition==c].set_index('id').loc[ids] for c in ('C0','R')}
        lengths={c:df[(df.condition==c)&df.id.isin(ids)].pivot(index='id',columns='sample_index',values='output_tokens').loc[ids].to_numpy() for c in groups}
        rng=np.random.default_rng(42)
        ix=rng.integers(len(ids),size=(10000,len(ids)))
        for metric in measures:
            estimates=[];means=[]
            for c,g in groups.items():
                if metric=='median_length':
                    x=lengths[c];mean=np.median(x);boot=np.concatenate([np.median(x[z],axis=(1,2)) for z in np.array_split(ix,40)])
                elif metric=='conditional_accuracy':
                    x=g.accuracy.to_numpy();y=g.parseable.to_numpy();mean=x.sum()/y.sum();boot=x[ix].sum(1)/y[ix].sum(1)
                else:
                    x=g[metric].to_numpy();mean=x.mean();boot=x[ix].mean(1)
                means.append(mean);estimates.append(boot)
            lo,hi=np.quantile(estimates[1]-estimates[0],[.025,.975])
            pairs.append(dict(cohort=label,questions=len(ids),metric=metric,C0=means[0],R=means[1],difference=means[1]-means[0],lower95=lo,upper95=hi))
    return frame('condition_marginals.csv',margins),frame('paired_contrasts.csv',pairs)

def reward_summary(qm,df):
    q=qm.set_index(['id','condition'])
    records=[]
    for (i,c),g in df.groupby(['id','condition']):
        if (i,c) not in q.index:continue
        v=g.reward.to_numpy()
        for n in (4,8):
            for b in v.reshape(-1,n):
                records.append(dict(id=i,condition=c,G=n,group=q.loc[(i,c),'group'],subgroup=q.loc[(i,c),'subgroup'],status=state(sum(b),n)))
    data=pd.DataFrame(records);rows=[]
    for group in ['overall','A','B','B1','B2','C','U']:
        s=data if group=='overall' else data[(data.group==group)|(data.subgroup==group)]
        for (c,n),g in s.groupby(['condition','G']):
            counts=g.status.value_counts()
            row=dict(group=group,condition=c,G=n,questions=g.id.nunique(),groups=len(g),responses=len(g)*n)
            for k in ['mixed','all-zero','all-one']:
                row[k]=counts.get(k,0);row[k+'_rate']=row[k]/len(g)
            row['mixed_responses']=n*row['mixed'];row['mixed_response_fraction']=row['mixed_rate']
            row['questions_with_mixed']=g.loc[g.status=='mixed','id'].nunique()
            rows.append(row)
    return frame('reward_group_analysis.csv',rows)

def reliance_table(scores,p):
    d=scores.merge(p,on='id')
    rows=[]
    for term,f in [('all',d),('natural',d[d.finish_reason=='stop'])]:
        for label,g in [('overall',f),('pilot_v1',f[f.protocol=='pilot_v1']),('extension_v2',f[f.protocol=='extension_v2']),('ok_only',f[f.verdict=='ok']),('A',f[f.group=='A']),('B',f[f.group=='B']),('mixed',f[f.r_correct.between(1,7)]),('all-one',f[f.r_correct==8])]+[(f'R={k}',f[f.r_correct==k]) for k in range(1,9)]:
            for level,v in [('trajectory',g.reliance),('question',g.groupby('id').reliance.mean())]:
                rows.append(dict(termination=term,subset=label,level=level,n=len(v),mean=v.mean(),median=v.median(),p10=v.quantile(.1),p90=v.quantile(.9)))
    return frame('reliance_distributions.csv',rows)

def figures(p,qm,df,pairs,rw,trans):
    dest=OUT/'figures';dest.mkdir(exist_ok=True)
    def save(ax,name):
        fig=ax.figure;fig.tight_layout()
        for ext in ('png','pdf'):fig.savefig(dest/f'{name}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)
    tab=pairs.query("cohort=='combined'").set_index('metric')
    ax=tab.loc[['accuracy','pass8'],['C0','R']].rename(index={'accuracy':'Avg@8','pass8':'Observed Pass@8'}).plot.bar(rot=0)
    ax.set(xlabel='Paired eligible questions',ylabel='Fraction');save(ax,'effectiveness')
    ax=rw[rw.group=='overall'].set_index(['condition','G'])[['all-zero_rate','mixed_rate','all-one_rate']].plot.bar(stacked=True,rot=0)
    ax.set(xlabel='Condition and reward group size',ylabel='Fraction of groups');save(ax,'reward_availability')
    fig,ax=plt.subplots();im=ax.imshow(np.log1p(trans),cmap='Blues');ax.set(xlabel='Relation successes / 8',ylabel='C0 successes / 8',xticks=range(9),yticks=range(9))
    for i in range(9):
        for j in range(9):ax.text(j,i,str(trans.iloc[i,j]),ha='center',va='center',color='white' if np.log1p(trans.iloc[i,j])>im.get_clim()[1]*.6 else 'black')
    save(ax,'transitions')
    ax=p.subgroup.value_counts().reindex(['A','B1','B2','C','U'],fill_value=0).plot.bar(rot=0,color='#40749b')
    ax.set(xlabel='Frozen group',ylabel='Questions');save(ax,'recoverability')
    fig,ax=plt.subplots()
    for group,mark in [('A','o'),('B','^')]:
        g=p[(p.group==group)&p.question_reliance.notna()]
        ax.scatter(g.r_correct/8,g.question_reliance,alpha=.65,label=group,marker=mark)
    ax.set(xlabel='Observed Relation accuracy',ylabel='Question mean reliance (nats/token)');ax.legend();save(ax,'reliance')
    common=df[df.id.isin(p.loc[p.group!='U','id'])]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(8,3.5))
    pd.crosstab(common.condition,common.grade,normalize='index').reindex(columns=['correct','incorrect','unparseable'],fill_value=0).plot.bar(stacked=True,rot=0,ax=ax)
    ax.set(ylabel='Fraction of responses',xlabel='Condition');ax.legend(fontsize=8)
    common.assign(cap=common.finish_reason.eq('length')).groupby('condition').cap.mean().plot.bar(ax=bx,rot=0)
    bx.set(ylabel='Length-limit fraction',xlabel='Condition');save(ax,'response_outcomes')

def main():
    qs,m,df,scores=collect()
    p,qm=profiles(qs,m,df,scores);marg,pairs=comparisons(p,qm,df,scores)
    rw=reward_summary(qm,df);rt=reliance_table(scores,p)
    common=p[p.group!='U']
    trans=pd.crosstab(common.c0_correct,common.r_correct.astype(int)).reindex(index=range(9),columns=range(9),fill_value=0)
    trans.to_csv(OUT/'success_transitions.csv')
    order=['all-zero','mixed','all-one']
    coarse=pd.crosstab(common.c0_correct.map(lambda x:state(x,8)),common.r_correct.map(lambda x:state(x,8))).reindex(index=order,columns=order,fill_value=0)
    coarse.to_csv(OUT/'reward_transitions.csv')
    group_rows=[]
    for name in ['A','B','B1','B2','C','U']:
        g=p[(p.group==name)|(p.subgroup==name)]
        group_rows.append(dict(group=name,n=len(g),fraction=len(g)/len(p),C0=g.c0_correct.mean()/8,R=g.r_correct.mean()/8,
                               mean_question_reliance=g.question_reliance.mean()))
    sizes=frame('group_summary.csv',group_rows);figures(p,qm,df,pairs,rw,trans)
    stats=collections.Counter(p.subgroup)
    train=OUT/'phase2_training_manifest.jsonl'
    ntrain=len(read(train));manifest_hash=digest(train)
    assert ntrain==len(common) and {r['id'] for r in read(train)}==set(common.id) and set(common.id)<={r['id'] for r in read(EXT/'opsd_common_cohort.jsonl')}
    failures=df[df.grade=='grading_failure'];failures.to_csv(OUT/'grading_failures.csv',index=False)
    cost=df.merge(p[['id','protocol']],on='id').groupby('protocol').output_tokens.agg(['size','sum']).reset_index()
    gpu={stage:sum(sum(map(float,f.read_text().splitlines())) for f in (OUT/'logs').glob(stage+'-*.time'))/3600 for stage in ['generate','score']}
    config=dict(model=CFG['model'],sampling={k:CFG[k] for k in ['temperature','top_p','top_k']},seeds=list(SEEDS),max_generated_tokens=4096,
                baseline_system=CFG['system_prompt'],guidance_insertion='\n\nAdditional guidance:\n\n{guidance}',dtype='bfloat16',max_model_len=5120,
                planned_new_responses=6112,planned_max_new_output_tokens=6112*4096,actual_by_batch=cost.to_dict('records'),
                measured_new_worker_GPU_hours=gpu,bootstrap=dict(unit='question',seed=42,resamples=10000),merged_input_sha256=digest(EXT/'merged_manifest_v2.jsonl'))
    (OUT/'experiment_config.yaml').write_text(json.dumps(config,indent=2))
    table=pairs.query("cohort=='combined'").drop(columns='cohort')
    benefit=table.set_index('metric')
    paired_r=scores[scores.id.isin(common.id)]
    tab1=pd.concat([pd.DataFrame([dict(metric='questions',questions=len(common),C0=len(common),R=len(common),difference=0)]),table,
                    pd.DataFrame([dict(metric='mean_trajectory_reliance',questions=len(common),R=paired_r.reliance.mean()),
                                  dict(metric='mean_question_reliance',questions=len(common),R=paired_r.groupby('id').reliance.mean().mean())])],ignore_index=True)
    tab1.to_csv(OUT/'paired_effectiveness.csv',index=False)
    def contrast(metric):
        r=benefit.loc[metric]
        return f"{100*r.difference:+.2f} percentage points (95% CI {100*r.lower95:.2f} to {100*r.upper95:.2f})"
    reward=rw.query("group=='overall'").set_index(['condition','G'])
    groupA=p.loc[p.group=='A','group_A_change'].value_counts().to_dict()
    lines=['# Phase 1C expanded recoverability characterization',
        f'The common Phase 2 cohort contains **{ntrain} questions**. Both training arms use the identical frozen manifest, SHA-256 `{manifest_hash}`. The manifest includes independently recovered, Relation-recoverable and Relation-unresolved items. No training was run.',
        f"Observed counts were A {stats['A']}, B1 {stats['B1']}, B2 {stats['B2']}, C {stats['C']}, U {stats['U']}. Group A count changes: {groupA}.",
        f'{len(failures)} response(s) on {failures.id.nunique()} question(s) have unresolved stock-verifier errors. Null rewards are preserved. Marginals and G4/G8 comparisons use complete question-condition groups. Group U includes ineligible Relation and incomplete paired evaluations. grading_failures.csv identifies affected draws.',
        '## Configuration and cost',
        'The historical zero-region screen selected 500 questions. Fresh C0 and R use the original Initial checkpoint, prompt construction, decoder and grader. Seeds 2042–2049 are matched. Each group of four is the original first or last four sample indices. R requires ok or uncertain frozen guidance. Only existing pilot C0 and R responses and compatible reliance scores were reused.',
        markdown(cost.rename(columns={'size':'responses','sum':'generated_tokens'})),
        f'Planned 6,112 new draws, at most 25,034,752 new generated tokens. Measured new worker allocation: generation {gpu["generate"]:.3f} GPU-hours, scoring {gpu["score"]:.3f} GPU-hours, including model initialization. Generation used eight single-GPU workers; scoring resumed on seven idle devices when GPU 3 was occupied. CPU grading is excluded. A batch comparison timed out and was isolated with the original K8 grader. The pilot did not record condition-specific GPU-hours; reusing those results incurred zero new inference hours. No teacher calls.',
        '## Table 1. C0 and Relation on identical questions',markdown(tab1),
        'Paired differences are R minus C0, with percentile intervals from 10,000 whole-question resamples. Accuracy conditional on parseability is computed from pooled counts, and medians from pooled response lengths in each resample. Reliance is defined only for successful R trajectories.',
        '### Available-condition marginals and protocol sensitivity',markdown(marg),
        '### Paired differences by batch and quality sensitivity',markdown(pairs.query("cohort!='combined'")),
        '## Table 2. Frozen recoverability groups',markdown(sizes),'B1 and B2 subdivide B. Incomplete K8 counts are undefined; graded draw counts and observed successes are retained separately for each condition. Group C is conditional on this guidance and eight draws.',
        '## Table 3. Observed C0 (rows) to Relation (columns) transitions',markdown(trans.reset_index()),markdown(coarse.reset_index()),
        'Per-question transition identities and exact counts are in recoverability_groups.csv.',
        '### Relative reward availability',markdown(rw),
        '## Table 4. Successful-trajectory Hint Reliance',markdown(rt),
        'Means and medians are in nats per generated token. Per-question means first average the correct R trajectories for that question. The natural subset recomputes these means after filtering by actual finish reason.',
        '## Implications for the controlled OPSD comparison',
        f'On the paired cohort, the observed Avg@8 difference is {contrast("accuracy")} and the Pass@8 difference is {contrast("pass8")}. '
        f'{stats["B1"]+stats["B2"]} questions crossed from zero fresh C0 successes to at least one Relation success.',
        'Changing from G4 to G8 increased the fraction of responses assigned to a mixed group by '+
        ', '.join(f"{100*(reward.loc[(c,8),'mixed_rate']-reward.loc[(c,4),'mixed_rate']):.2f} percentage points for {c}" for c in ('C0','R'))+'. This describes reward availability for these partitions; training performance remains unmeasured.',
        f'The {ntrain}-question cohort covers {ntrain/len(p):.1%} of the historical zero region with common inputs and complete characterization. It supports the planned within-cohort comparison. Statistical power for a particular training effect has not been established. Thin subgroups should be reported with their denominators.',
        'Finite K, selection on historical failure, same-model guidance review, and the two guidance protocols limit generalization. Hint Reliance is conditional on observed success. Archived failure labels are carried over where already available; no new failure classification was performed.']
    (OUT/'PHASE1C_EXPANDED_REPORT.md').write_text('\n\n'.join(lines)+'\n')
    hashes={n:digest(OUT/n) for n in ('phase2_training_manifest.jsonl','recoverability_groups.csv','expanded_rollouts.jsonl','trajectory_reliance.csv','experiment_config.yaml','PHASE1C_EXPANDED_REPORT.md')}
    (OUT/'freeze.json').write_text(json.dumps(hashes,indent=2))
    print('Complete',stats,ntrain,manifest_hash,flush=True)

if __name__=='__main__':main()
