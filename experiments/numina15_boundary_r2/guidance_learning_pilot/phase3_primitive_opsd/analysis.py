from settings import *
from evaluate import sets,chunks,ENDPOINT
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OTHER=('Initial','relation_opsd','full_solution_opsd','full_solution_sft')
ALL=OTHER+(ARM,)
def csvout(name,records):
    f=pd.DataFrame(records);f.to_csv(OUT/name,index=False);return f

def compact(r):
    return dict(id=r['id'],dataset=r['dataset'],checkpoint=r['checkpoint'],i=r['sample_index'],reward=r['reward'],parseable=r['parseable'],
                stop=int(r['finish_reason']=='stop'),cap=int(r['finish_reason']=='length'),tokens=r['generated_tokens'],region=r['region'])

def collect():
    data=sets()
    ids={ds:{r['id'] for r in group} for ds,group in data.items()}
    expected={(ds,i,j) for ds in ids for i in ids[ds] for j in range(16 if ds=='numina' else 8)}
    old={cp:set() for cp in OTHER};rendered={};lite=[]
    with (P2/'evaluation_rollouts.jsonl').open() as f:
        for line in f:
            r=json.loads(line);key=(r['dataset'],r['id'],r['sample_index']);c=r['checkpoint']
            assert key not in old[c] and key in expected;old[c].add(key)
            pkey=key[:2];rendered.setdefault(pkey,r['prompt']);assert rendered[pkey]==r['prompt']
            assert r['seed']==(30000 if key[0]=='numina' else 31000)+key[2]
            lite.append(compact(r))
    assert all(v==expected for v in old.values())
    new=set();tmp=OUT/'evaluation_rollouts.partial'
    with tmp.open('w') as f:
        for _,ds,_,path in chunks(data):
            for r,g in zip(loadrows(path),loadrows(path.with_suffix('.grades')),strict=True):
                key=(ds,r['id'],r['sample_index'])
                assert r['checkpoint']==ARM and r['dataset']==ds and key in expected and key not in new
                assert r['prompt']==rendered[key[:2]] and r['seed']==(30000 if ds=='numina' else 31000)+key[2]
                assert (g['id'],g['sample_index'])==key[1:] and 0<len(r['token_ids'])==r['generated_tokens']<=4096
                assert r['finish_reason'] in ('stop','length')
                r.update(g);f.write(json.dumps(r,ensure_ascii=False)+'\n');new.add(key);lite.append(compact(r))
    assert new==expected
    tmp.replace(OUT/'evaluation_rollouts.jsonl')
    return pd.DataFrame(lite).sort_values(['dataset','id','checkpoint','i'])

def training_cost(df):
    records=[];qids=loadrows(OUT/'primitive_training_manifest.jsonl');schedule=order()
    initial=json.loads((P2/'smoke_verified.json').read_text())['checks']['relation_opsd']['initial']
    for step,b in enumerate(schedule,1):
        r=json.loads((OUT/ARM/f'step-{step:03}.json').read_text());qs=r.pop('records')
        assert [q['id'] for q in qs]==[qids[i]['id'] for i in b] and r['initial_adapter_sha']==initial
        assert r['step']==step and r['gradient_norm']>0 and r['adapter_delta_l2']>0
        records.append(dict(**r,ids=json.dumps([q['id'] for q in qs]),groups=json.dumps([q['group'] for q in qs]),
            presentations=len(b),generated_tokens=sum(q['generated_tokens'] for q in qs),teacher_forward_tokens=sum(q['teacher_forward_tokens'] for q in qs)))
    t=csvout('training_metrics.csv',records)
    costs=[dict(stage='training',checkpoint=ARM,questions=len(qids),responses=t.presentations.sum(),generated_tokens=t.generated_tokens.sum(),
        teacher_forward_tokens=t.teacher_forward_tokens.sum(),gpu_hours=(t.elapsed_seconds*t.allocated_gpus).sum()/3600,peak_trainer_bytes=t.peak_train_gpu_bytes.max())]
    for ds,g in df[df.checkpoint==ARM].groupby('dataset'):
        duration=sum(float(p.read_text()) for p in (OUT/'evaluation'/ARM/ds).glob('*.seconds'))
        costs.append(dict(stage=ds+'_evaluation',checkpoint=ARM,questions=g.id.nunique(),responses=len(g),generated_tokens=g.tokens.sum(),gpu_hours=duration/3600))
    return csvout('compute_costs.csv',costs)

def question_summary(df):
    keys=['dataset','region','id','checkpoint']
    q=df.groupby(keys).agg(n=('reward','size'),scored=('reward','count'),correct=('reward','sum'),avg=('reward','mean'),
                           parseable=('parseable','mean'),natural=('stop','mean'),cap=('cap','mean'),mean_length=('tokens','mean')).reset_index()
    q['complete']=q.n==q.scored
    q['matched']=q.groupby(['dataset','id']).complete.transform('all')
    q['passed']=q.correct.gt(0).astype(float).where(q.complete)
    sub=df[(df.dataset=='numina')].copy()
    cuts=sub.groupby(['id','checkpoint',sub.i//8]).reward.agg(['count','sum'])
    assert cuts['count'].le(8).all()
    for name,flag in [('g8_zero',cuts['sum'].eq(0)),('g8_mixed',cuts['sum'].between(1,7)),('g8_one',cuts['sum'].eq(8))]:
        count=flag.groupby(level=[0,1]).sum().rename(name).reset_index();q=q.merge(count,on=['id','checkpoint'],how='left')
        q.loc[~q.complete,name]=np.nan
    subids={r['id'] for r in cohort()};q['primitive_training_id']=q.id.isin(subids)
    base=q[q.checkpoint=='Initial'].set_index('id')
    q['initial_pass']=q.id.map(base.passed);q['initial_g8_mixed']=q.id.map(base.g8_mixed)
    q['acquired']=q.passed.eq(1)&q.initial_pass.eq(0)
    q['regressed']=q.passed.eq(0)&q.initial_pass.eq(1)
    q['retained']=q.passed.eq(1)&q.initial_pass.eq(1)
    q.to_csv(OUT/'question_level_results.csv',index=False)
    return q

def summarize(q,df):
    observed=q[q.matched];summ=[];signal=[];paired=[]
    for label,f in [('all461',observed[observed.dataset=='numina']),('trained_subset',observed[(observed.dataset=='numina')&observed.primitive_training_id]),
                    ('validation',observed[observed.dataset=='omni'])]:
        groups={'overall':f,**dict(list(f.groupby('region')))}
        for group,g in groups.items():
            if g.empty:continue
            for cp,z in g.groupby('checkpoint'):
                n=len(z);fail=int(z.initial_pass.eq(0).sum());success=n-fail;raw=df[(df.checkpoint==cp)&df.id.isin(z.id)]
                summary=dict(cohort=label,group=group,checkpoint=cp,N=n,responses=len(raw),avg=z.avg.mean(),pass_k=z.passed.mean(),correct=int(z.correct.sum()),
                       acquired=int(z.acquired.sum()),regressed=int(z.regressed.sum()),retained=int(z.retained.sum()),initial_unsolved=fail,initial_solved=success,
                       acquisition_rate=z.acquired.mean()*n/fail if fail else np.nan,retention_rate=z.retained.mean()*n/success if success else np.nan,
                       regression_rate=z.regressed.mean()*n/success if success else np.nan,natural=z.natural.mean(),cap=z.cap.mean(),parseable=z.parseable.mean(),
                       conditional_accuracy=raw.loc[raw.parseable,'reward'].mean(),mean_length=raw.tokens.mean(),median_length=raw.tokens.median(),
                       p10_length=raw.tokens.quantile(.1),p90_length=raw.tokens.quantile(.9))
                summ.append(summary)
                if label=='validation':continue
                mixed=z.g8_mixed.gt(0);previous=z.initial_g8_mixed.gt(0);initial_zero=z.initial_pass.eq(0)
                row=dict(cohort=label,group=group,checkpoint=cp,questions=n,g8_groups=2*n,
                         questions_with_mixed=int(mixed.sum()),initial_zero=int(initial_zero.sum()),initial_with_mixed=int(previous.sum()),
                         zero_to_mixed=int((initial_zero&mixed).sum()),lost_mixed=int((previous&~mixed).sum()),
                         newly_mixed_from_any_nonmixed=int((~previous&mixed).sum()),
                         lost_to_two_zero=int((previous&z.g8_zero.eq(2)).sum()),lost_to_two_one=int((previous&z.g8_one.eq(2)).sum()),
                         lost_to_one_zero_one_one=int((previous&z.g8_zero.eq(1)&z.g8_one.eq(1)).sum()))
                for c in ['g8_zero','g8_mixed','g8_one']:
                    row[c+'_groups']=int(z[c].sum());row[c+'_rate']=z[c].sum()/(2*n)
                signal.append(row)
            metrics=['avg','passed','acquisition_rate','retention_rate','cap','parseable','mean_length']+(['g8_mixed'] if label!='validation' else [])
            for metric in metrics:
                restricted=g
                field=metric
                if metric in ('acquisition_rate','retention_rate'):
                    restricted=g[g.initial_pass.eq(int(metric=='retention_rate'))]
                    field='passed'
                if restricted.empty:continue
                w=restricted.pivot(index='id',columns='checkpoint',values=field)
                if metric=='g8_mixed':w=w/2
                rng=np.random.default_rng(42);ix=rng.integers(len(w),size=(10000,len(w)))
                for cp in OTHER:
                    v=(w[ARM]-w[cp]).to_numpy();lo,hi=np.quantile(v[ix].mean(1),[.025,.975])
                    paired.append(dict(cohort=label,group=group,metric=metric,first=ARM,second=cp,N=len(w),difference=v.mean(),lower95=lo,upper95=hi))
    return csvout('subgroup_results.csv',summ),csvout('learning_signal_transitions.csv',signal),csvout('paired_contrasts.csv',paired)

NAMES={'Initial':'Initial','primitive_opsd':'Primitive OPSD','relation_opsd':'Relation OPSD',
       'full_solution_opsd':'Full-solution OPSD','full_solution_sft':'Full-solution SFT'}
COLORS=['#555555','#178457','#377eb8','#ce6826','#8054a5']
DISPLAY=('Initial',ARM,'relation_opsd','full_solution_opsd','full_solution_sft')

def figures(s,t,p):
    folder=OUT/'figures';folder.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        for ext in ('pdf','png'):fig.savefig(folder/f'{name}.{ext}',dpi=250,bbox_inches='tight')
        plt.close(fig)
    for cohort_name,groups,title in [('all461',['overall','A','B1','B2','C'],'NuminaMath · question-only K16'),
                                     ('validation',['overall',*sorted(s.loc[(s.cohort=='validation')&(s.group!='overall'),'group'].unique())],'Omni-MATH Validation · question-only K8')]:
        fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
        for ax,metric,title2 in zip(axes,['avg','pass_k'],['Correct responses','Questions solved at least once']):
            for j,cp in enumerate(DISPLAY):
                z=s[(s.cohort==cohort_name)&(s.checkpoint==cp)].set_index('group').loc[groups]
                ax.bar(np.arange(len(groups))+(j-2)*.16,z[metric]*100,width=.153,color=COLORS[j],label=NAMES[cp])
            ax.set_xticks(range(len(groups)),[x.title() if x=='overall' else x for x in groups]);ax.set_ylabel(title2+' (%)');ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
        fig.suptitle(title);axes[0].legend(frameon=False,fontsize=8);save(fig,cohort_name+'_performance')
    metrics=['avg','passed','acquisition_rate','retention_rate']
    fig,axes=plt.subplots(1,3,figsize=(12.5,3.4),sharey=True,layout='constrained')
    for ax,label,title in zip(axes,['all461','trained_subset','validation'],['All Numina','Primitive training subset','Omni-MATH Validation']):
        ax.axvline(0,linewidth=.8,color='gray')
        for j,cp in enumerate(['relation_opsd','full_solution_opsd']):
            z=p[(p.cohort==label)&(p.group=='overall')&(p.second==cp)].set_index('metric').loc[metrics]
            y=np.arange(len(metrics))+(j-.5)*.2
            ax.hlines(y,z.lower95*100,z.upper95*100,color=COLORS[j+2]);ax.scatter(z.difference*100,y,s=23,color=COLORS[j+2],label='vs '+NAMES[cp])
        ax.set_yticks(range(4),['Accuracy','Pass','Acquisition','Retention']);ax.set_title(title);ax.set_xlabel('Primitive difference (pp)');ax.grid(axis='x',alpha=.15)
    axes[0].legend(fontsize=8,frameon=False);save(fig,'paired_differences')
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.8),layout='constrained')
    for ax,metric,title in zip(axes,['zero_to_mixed','lost_mixed'],['Initially all-zero → any mixed G8','Initially mixed → no mixed G8']):
        groups=['A','B1','B2','C']
        for j,cp in enumerate(DISPLAY[1:]):
            z=t[(t.cohort=='all461')&(t.checkpoint==cp)].set_index('group').loc[groups]
            ax.bar(np.arange(4)+(j-1.5)*.20,z[metric],width=.19,color=COLORS[j+1],label=NAMES[cp])
        ax.set_xticks(range(4),groups);ax.set_ylabel('Questions');ax.set_title(title)
    axes[0].legend(fontsize=8,frameon=False);save(fig,'learning_signal_transitions')

def mdtable(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
                     ['| '+' | '.join(map(str,r))+' |' for r in rows])
def pct(v):return '—' if pd.isna(v) else f'{100*v:.2f}%'
def report(s,t,p,cost,q):
    doc=[]
    def heading(t):doc.append('## '+t)
    def lookup(frame,label,group,cp):
        return frame[(frame.cohort==label)&(frame.group==group)&(frame.checkpoint==cp)].iloc[0]
    def interval(label,metric,cp):
        r=p[(p.cohort==label)&(p.group=='overall')&(p.metric==metric)&(p.second==cp)].iloc[0]
        return f'{100*r.difference:+.2f} [{100*r.lower95:+.2f}, {100*r.upper95:+.2f}]'
    doc.append('# Phase 3 · Primitive-OPSD')
    common=lookup(s,'trained_subset','overall',ARM)
    full=lookup(s,'trained_subset','overall','full_solution_opsd')
    r=lookup(s,'trained_subset','overall','relation_opsd')
    doc.append(f'On the 452 common training questions, Primitive acquired {int(common.acquired)} of {int(common.initial_unsolved)} fresh Initial failures. Relation acquired {int(r.acquired)} and Full-solution OPSD acquired {int(full.acquired)}. The paired acquisition difference versus Full-solution OPSD was {interval("trained_subset","acquisition_rate","full_solution_opsd")} percentage points. Neither comparator showed a clear retention difference from Primitive. Full-solution SFT created the most new mixed-reward questions on Numina, while Full-solution OPSD had the highest held-out response accuracy.')
    heading('Experiment and analysis population')
    val=lookup(s,'validation','overall',ARM)
    doc.append(f'We generated 7,376 Numina and 800 Omni responses at epoch 2 and reused all four archived comparators. Each question, seed and question-only prompt was matched. Null grades remain in the raw records. For performance we require all K grades for every checkpoint. The joint Omni comparison includes {int(val.N)}/100 roster questions. For the new checkpoint the frozen grader returned ungradable_reference on all eight draws for each of the 12 omitted Omni questions. Gradeability per ID, including excluded IDs, is available in [question-level results](question_level_results.csv).')
    heading('Question-only performance')
    for label,k,title in [('all461',16,'Full Numina roster'),('trained_subset',16,'Eligible Primitive training subset'),('validation',8,'Held-out Omni-MATH Validation')]:
        doc.append('### '+title)
        lines=[]
        for cp in DISPLAY:
            r=lookup(s,label,'overall',cp)
            lines.append([NAMES[cp],int(r.N),pct(r.avg),pct(r.pass_k),f'{r.acquired:.0f}/{r.initial_unsolved:.0f}',f'{r.retained:.0f}/{r.initial_solved:.0f}',int(r.regressed),pct(r.natural),pct(r.cap),pct(r.parseable),f'{r.mean_length:.0f} / {r.median_length:.0f}'])
        doc.append(mdtable(['Checkpoint','Questions',f'Avg@{k}',f'Pass@{k}','Acquired / initially unsolved','Retained / initially solved','Regressed','Natural stop','Token cap','Parseable','Length mean / median'],lines))
    doc.append('Pass requires at least one correct response. Acquisitions and regressions compare observed pass status to fresh Initial on identical draws. Natural termination and parseability are measured separately from correctness.')
    heading('Subgroups')
    doc.append(mdtable(['Roster','Group','N']+[NAMES[c]+' Avg / Pass' for c in DISPLAY],[
        [label,group,int(g.N.iloc[0])]+[pct(lookup(s,label,group,c).avg)+' / '+pct(lookup(s,label,group,c).pass_k) for c in DISPLAY]
        for (label,group),g in s[s.group!='overall'].groupby(['cohort','group'])]))
    heading('Paired differences and uncertainty')
    doc.append('Entries are Primitive minus comparator in percentage points, with 95% percentile intervals from 10,000 paired whole-question bootstrap draws (seed 42). Acquisition conditions on fresh Initial failures and retention on fresh Initial successes. Each resampled question carries all responses from every arm. Intervals reflect question sampling variability in this single training run. Small strata, particularly B2, have wide or discrete intervals.')
    doc.append(mdtable(['Roster','Comparator','Avg','Pass','Acquisition','Retention'],[
        [label,NAMES[c]]+[interval(label,m,c) for m in ['avg','passed','acquisition_rate','retention_rate']]
        for label in ['all461','trained_subset','validation'] for c in ['relation_opsd','full_solution_opsd']]))
    heading('Autonomous reward availability')
    doc.append('Each K16 question contributed two fixed G8 groups using indices 0–7 and 8–15. A mixed group has 1–7 correct responses. A newly activated question had zero fresh Initial successes across all 16 and at least one mixed group after training. A question lost diversity if it went from any mixed group to none.')
    lines=[]
    for group in ['overall','A','B1','B2','C']:
        for cp in DISPLAY:
            r=lookup(t,'all461',group,cp)
            lines.append([group,NAMES[cp],int(r.g8_groups),pct(r.g8_zero_rate),pct(r.g8_mixed_rate),pct(r.g8_one_rate),int(r.questions_with_mixed),f'{r.zero_to_mixed:.0f}/{r.initial_zero:.0f}',f'{r.lost_mixed:.0f}/{r.initial_with_mixed:.0f}'])
    doc.append(mdtable(['Group','Checkpoint','G8 groups','All zero','Mixed','All one','Any mixed (questions)','Activated / initially zero','Lost / initially mixed'],lines))
    doc.append('The [transition data](learning_signal_transitions.csv) also report the eligible-subset analysis and distinguish losses to two all-zero groups, two all-one groups, or one of each.')
    heading('Compute and guidance extraction')
    prev=pd.read_csv(P2/'compute_costs.csv')
    tr=cost[cost.stage=='training'].iloc[0]
    doc.append(mdtable(['New work','Responses','Generated tokens','GPU-hours'],[[r.stage,int(r.responses),f'{r.generated_tokens:,}',f'{r.gpu_hours:.3f}'] for r in cost.itertuples()]))
    doc.append(f'Training used {int(tr.teacher_forward_tokens):,} frozen-teacher input and response tokens ({tr.teacher_forward_tokens/tr.responses:,.0f} per presentation). Phase 2 used '+', '.join(f'{r.teacher_forward_tokens/r.presentations:,.0f} per presentation for {NAMES[r.arm]}' for r in prev[(prev.stage=='training')&prev.arm.str.endswith('opsd')].itertuples())+'. GPU-hours follow the Phase 2 accounting boundary of timed optimizer updates across both devices and timed evaluation chunks on each device, including engine initialization in each worker’s first chunk. CPU grading, preflight and time outside those boundaries are excluded.')
    doc.append('Phase 3 made zero external API calls. The archived 500-question extraction and review consumed 1,178 joint calls and 3,940,669 tokens across Strategy, Primitive and Relation. The records do not identify a separate marginal cost for Primitive. Existing reference solutions required no equivalent extraction call. See the [original receipts summary](../../guidance_extension_v2/QUALITY_REPORT.md).')
    heading('Implications for the curriculum experiment')
    for label,title in [('all461','Numina acquisition and retention'),('validation','Held-out acquisition and retention')]:
        doc.append(title+' relative to Relation were '+interval(label,'acquisition_rate','relation_opsd')+' and '+interval(label,'retention_rate','relation_opsd')+' pp. Relative to Full-solution OPSD the corresponding differences were '+interval(label,'acquisition_rate','full_solution_opsd')+' and '+interval(label,'retention_rate','full_solution_opsd')+' pp.')
    for group in ['overall','C']:
        rates=[lookup(t,'all461',group,c) for c in DISPLAY[1:]]
        doc.append(f'For {group} (fresh Initial all-zero denominator {int(rates[0].initial_zero)}), newly activated / previously mixed lost were '+', '.join(f'{NAMES[c]} {int(r.zero_to_mixed)} / {int(r.lost_mixed)}' for c,r in zip(DISPLAY[1:],rates))+'.')
    doc.append('These are observed opportunities for outcome-reward training under the sampled question-only policy. Whether subsequent updates exploit those opportunities requires a controlled curriculum experiment. Historical C membership and fresh Initial all-zero status are separate measurements. All Numina comparisons measure in-cohort acquisition or retention. Only the Omni Validation comparison measures held-out performance.')
    primary=p[(p.cohort=='trained_subset')&(p.group=='overall')&p.second.isin(['relation_opsd','full_solution_opsd'])&p.metric.isin(['acquisition_rate','retention_rate'])]
    clear=primary[(primary.lower95>0)|(primary.upper95<0)]
    if clear.empty:
        doc.append('On questions shared by the training cohorts, the paired acquisition and retention intervals each include zero against both OPSD comparators. These data do not establish an advantage from replacing the relation or full solution with a primitive.')
    else:
        doc.append('On the common training subset, the following paired acquisition or retention intervals exclude zero: '+', '.join(f'{r.metric} against {NAMES[r.second]} ({100*r.difference:+.2f} pp)' for r in clear.itertuples())+'. The comparison still includes different training cohorts and one seed per arm.')
    best=t[(t.cohort=='all461')&(t.group=='overall')&(t.checkpoint!='Initial')].nlargest(1,'zero_to_mixed').iloc[0]
    held=s[(s.cohort=='validation')&(s.group=='overall')&~s.checkpoint.isin(['Initial',best.checkpoint])].nlargest(1,'avg').iloc[0]
    lead=lookup(s,'validation','overall',best.checkpoint)
    doc.append(f'For the next curriculum study, {NAMES[best.checkpoint]} is the acquisition comparator: it activated {int(best.zero_to_mixed)} previously all-zero questions, the largest observed count, with held-out Avg@8 of {pct(lead.avg)}. Compare it with {NAMES[held.checkpoint]} ({pct(held.avg)} held-out Avg@8). Evaluate fresh, question-only reward diversity and held-out retention before and after curriculum training, preserving the same question IDs and fixed groups. A rise in mixed groups alone cannot establish transfer.')
    if (primary.lower95>0).any():
        doc.append('The favorable Primitive contrast above supports retaining the existing extracted fields as a comparator. The study did not measure incremental Primitive-only extraction cost or replicate the gain across seeds, so its cost effectiveness on new data remains open.')
    else:
        doc.append('For new data with a reference solution already available, the common-subset acquisition and retention comparisons supply no clear positive case for paying for separate Primitive extraction. The existing frozen fields can be reused at zero additional API cost.')
    heading('Artifacts and reproduction')
    doc.append('The [paired contrasts](paired_contrasts.csv) include subgroup, completion, output-length and G8 comparisons. [Subgroup results](subgroup_results.csv) include output-length quantiles and conditional accuracy. The [figures](figures/) show performance, paired intervals and G8 transitions. Run `HF_HUB_OFFLINE=1 ${KBAT_PYTHON} -B analysis.py` from this directory to reproduce the tables and figures from the archived Phase 2 responses and saved Phase 3 chunks and grades.')
    atomic(OUT/'PHASE3_PRIMITIVE_OPSD_REPORT.md','\n\n'.join(doc)+'\n')

if __name__=='__main__':
    df=collect();c=training_cost(df);q=question_summary(df);s,t,p=summarize(q,df);figures(s,t,p);report(s,t,p,c,q)
