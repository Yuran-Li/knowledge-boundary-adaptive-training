"""Phase 2 paired, question-clustered analyses. All tasks are validated before aggregation."""
from settings import *
from evaluate import CHECKPOINTS, sets, chunks
from grade import numina
import numpy as np
import pandas as pd
from itertools import combinations
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import re

def frame(name,rs):
    d=pd.DataFrame(rs);d.to_csv(OUT/name,index=False);return d
def table(df):
    return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in [df.columns,['---']*len(df.columns),*df.round(4).fillna('—').itertuples(index=False,name=None)])
def training(byid):
    updates=[];cost=[];group_losses=[]
    tmp=OUT/'training_rollouts.partial'
    with tmp.open('w') as f:
        for arm in ARMS:
            tids=[];tokens=sft=teacher=0;elapsed=0.;peak=0
            for step,b in enumerate(order(),1):
                r=json.loads((OUT/arm/f'step-{step:03}.json').read_text())
                rec=r.pop('records');assert [q['id'] for q in rec]==[list(byid)[j] for j in b]
                assert r['step']==step and r['arm']==arm
                tids.extend(q['id'] for q in rec)
                if arm!=ARMS[-1]:
                    dest=OUT/arm/f'diagnostic-{step:03}.json'
                    if not dest.exists():dump(dest,numina(rec,byid))
                    for q,g in zip(rec,json.loads(dest.read_text()),strict=True):
                        f.write(json.dumps(dict(arm=arm,step=step,**q,**g),ensure_ascii=False)+'\n')
                tokens+=sum(q.get('generated_tokens',0) for q in rec)
                sft+=sum(q.get('supervised_tokens',0) for q in rec)
                teacher+=sum(q.get('teacher_forward_tokens',0) for q in rec)
                elapsed+=r['elapsed_seconds'];peak=max(peak,r['peak_train_gpu_bytes'])
                for q in rec:group_losses.append(dict(arm=arm,step=step,group=q['group'],loss=q['loss']))
                updates.append(dict(**r,ids=json.dumps([q['id'] for q in rec]),groups=json.dumps([q['group'] for q in rec]),
                                    generated_tokens=sum(q.get('generated_tokens',0) for q in rec),target_tokens=sum(q.get('supervised_tokens',0) for q in rec)))
            assert len(tids)==922 and len(set(tids))==461
            cost.append(dict(stage='training',arm=arm,questions=461,presentations=922,updates=116,responses=922 if tokens else 0,
                             generated_tokens=tokens,supervised_tokens=sft,teacher_forward_tokens=teacher,
                             gpu_hours=elapsed*(2 if tokens else 1)/3600,peak_trainer_bytes=peak))
    tmp.replace(OUT/'training_rollouts.jsonl')
    metrics=frame('training_metrics.csv',updates)
    assert metrics.initial_adapter_sha.nunique()==1
    frame('group_training_loss.csv',group_losses)
    return metrics,cost

def evaluation(data,cost):
    lite=[];tmp=OUT/'evaluation_rollouts.partial'
    with tmp.open('w') as f:
        for cp,ds,rs,path in chunks(data):
            rr=loadrows(path);gs=loadrows(path.with_suffix('.grades'));k=16 if ds=='numina' else 8
            assert [(r['id'],r['sample_index']) for r in rr]==[(q['id'],j) for q in rs for j in range(k)]
            for r,g in zip(rr,gs,strict=True):
                assert (r['id'],r['sample_index'])==(g['id'],g['sample_index']) and r['seed']==(30000 if k==16 else 31000)+r['sample_index']
                assert r['checkpoint']==cp and r['dataset']==ds and r['generated_tokens']==len(r['token_ids'])
                f.write(json.dumps(dict(r,**{a:v for a,v in g.items() if a not in r}),ensure_ascii=False)+'\n')
                lite.append(dict(id=r['id'],cp=cp,dataset=ds,region=r['region'],seed=r['seed'],reward=g['reward'],
                            parseable=g['parseable'],grade=g['grade'],tokens=r['generated_tokens'],length=r['finish_reason']=='length',
                            natural=r['finish_reason']=='stop'))
    tmp.replace(OUT/'evaluation_rollouts.jsonl')
    df=pd.DataFrame(lite);assert len(df)==32704
    for (ds,cp),g in df.groupby(['dataset','cp']):
        seconds=sum(float(p.read_text()) for p in (OUT/'evaluation'/cp/ds).glob('*.seconds'))
        cost.append(dict(stage=ds+'_evaluation',arm=cp,questions=g.id.nunique(),responses=len(g),generated_tokens=g.tokens.sum(),gpu_hours=seconds/3600))
    return df

def quality_exclusions():
    # Reuse existing recorded issues; no regrading. Match explicit reference/solution criticisms only.
    patt=re.compile(r'(?:reference|solution).{0,70}(?:incorrect|invalid|wrong|flaw|error|mistak|inconsisten|unjustif|does not follow|not justified)|(?:incorrect|flawed|invalid|erroneous).{0,12}(?:reference|solution)',re.I)
    excluded={}
    for r in loadrows(EXP/'guidance_extension_v2/merged_manifest_v2.jsonl'):
        for flag in r['flags'].values():
            for reason in [flag.get('reason',''),*flag.get('checks',{}).values()]:
                if patt.search(reason):excluded[r['id']]=reason
    for suffix in json.loads(Path(os.environ['KBAT_FLAGS']).read_text()):
        for q in rows():
            if q['id'].endswith(':'+suffix):excluded[q['id']]='Previously documented pilot reference concern.'
    dump(OUT/'reference_sensitivity_flags.json',excluded)
    return excluded

def summarize(df,byid):
    flags=quality_exclusions()
    qr=df.groupby(['dataset','id','region','cp']).agg(correct=('reward','sum'),scored=('reward','count'),draws=('reward','size'),
                  acc=('reward','mean'),parseable=('parseable','mean'),length=('length','mean'),natural=('natural','mean'),
                  mean_tokens=('tokens','mean'),median_tokens=('tokens','median')).reset_index()
    qr['complete']=qr.scored.eq(qr.draws)
    qr['pass_k']=(qr.correct>0).astype(float).where(qr.complete)
    qr['valid_all']=qr.groupby(['dataset','id']).complete.transform('all')
    qr['reliance']=qr.id.map({i:v['question_reliance'] for i,v in byid.items()})
    qr['verdict']=qr.id.map({i:v['verdict'] for i,v in byid.items()})
    qr['protocol']=qr.id.map({i:v['protocol'] for i,v in byid.items()})
    qr['reference_flag']=qr.id.isin(flags)
    base=qr[qr.cp=='Initial'].set_index('id')
    qr['base_pass']=qr.id.map(base.pass_k)
    qr['gain']=qr.acc-qr.id.map(base.acc)
    qr['acquired']=qr.pass_k.eq(1)&qr.base_pass.eq(0)
    qr['regressed']=qr.pass_k.eq(0)&qr.base_pass.eq(1)
    qr['retained']=qr.pass_k.eq(1)&qr.base_pass.eq(1)
    qr.to_csv(OUT/'question_level_results.csv',index=False)
    frame('grading_exclusions.csv',qr[~qr.valid_all].to_dict('records'))
    results=[];contrasts=[];interactions=[];correlations=[]
    for ds,d in qr[qr.valid_all].groupby('dataset'):
        sensitivities={'all':d}
        if ds=='numina':
            sensitivities.update(ok=d[d.verdict=='ok'],pilot_v1=d[d.protocol=='pilot_v1'],extension_v2=d[d.protocol=='extension_v2'],without_flagged=d[~d.reference_flag])
        for sens,sub in sensitivities.items():
            groups={'overall':sub,**{k:g for k,g in sub.groupby('region')}}
            if ds=='numina':groups['B']=sub[sub.region.isin(['B1','B2'])]
            for name,g in groups.items():
                if g.empty:continue
                for cp,z in g.groupby('cp'):
                    n=len(z);solved=int(z.base_pass.sum());fail=n-solved;draws=z.draws.sum();pars=round((z.parseable*z.draws).sum())
                    results.append(dict(dataset=ds,sensitivity=sens,group=name,checkpoint=cp,N=n,draws=draws,correct=int(z.correct.sum()),
                          avg=z.acc.mean(),gain=z.gain.mean(),pass_k=z.pass_k.mean(),acquired=z.acquired.sum(),regressed=z.regressed.sum(),retained=z.retained.sum(),
                          initial_unsolved=fail,initial_solved=solved,acquisition_rate=z.acquired.sum()/fail if fail else None,
                          regression_rate=z.regressed.sum()/solved if solved else None,retention_rate=z.retained.sum()/solved if solved else None,
                          net=z.acquired.sum()-z.regressed.sum(),length_limit=z.length.mean(),natural=z.natural.mean(),parseable=pars/draws,
                          conditional_accuracy=z.correct.sum()/pars if pars else None,mean_length=z.mean_tokens.mean()))
                for metric in ['acc','pass_k']:
                    w=g.pivot(index='id',columns='cp',values=metric)
                    ix=np.random.default_rng(42).integers(len(w),size=(10000,len(w)))
                    for a,b in combinations(CHECKPOINTS,2):
                        diff=(w[b]-w[a]).to_numpy();lo,hi=np.quantile(diff[ix].mean(1),[.025,.975])
                        contrasts.append(dict(dataset=ds,sensitivity=sens,group=name,metric=metric,first=b,second=a,n=len(diff),
                                              difference=diff.mean(),lower95=lo,upper95=hi))
            if ds=='numina' and len(groups.get('B',[])) and len(groups.get('C',[])):
                for metric in ('acc','pass_k'):
                    for a,b in ((ARMS[0],ARMS[1]),(ARMS[1],ARMS[2])):
                        rng=np.random.default_rng(42);bv=[];mv=[]
                        for name in ('B','C'):
                            w=groups[name].pivot(index='id',columns='cp',values=metric);v=(w[a]-w[b]).to_numpy()
                            bv.append(v[rng.integers(len(v),size=(10000,len(v)))].mean(1));mv.append(v.mean())
                        lo,hi=np.quantile(bv[0]-bv[1],[.025,.975])
                        interactions.append(dict(sensitivity=sens,metric=metric,first=a,second=b,nB=groups['B'].id.nunique(),nC=groups['C'].id.nunique(),
                                             diff_B=mv[0],diff_C=mv[1],interaction=mv[0]-mv[1],lower95=lo,upper95=hi))
        if ds=='numina':
            z=d[d.reliance.notna()];w=z.pivot(index='id',columns='cp',values='acc');x=z.groupby('id').reliance.first().reindex(w.index).to_numpy()
            for a,b in [(a,'Initial') for a in ARMS]+[(ARMS[0],ARMS[1]),(ARMS[0],ARMS[2])]:
                y=(w[a]-w[b]).to_numpy();rng=np.random.default_rng(42)
                ix=rng.integers(len(y),size=(10000,len(y)));xx=x[ix];yy=y[ix]
                xx-=xx.mean(1,keepdims=True);yy-=yy.mean(1,keepdims=True)
                denom=np.sqrt((xx**2).sum(1)*(yy**2).sum(1))
                v=(xx*yy).sum(1)[denom>0]/denom[denom>0];lo,hi=np.quantile(v,[.025,.975]) if len(v) else (np.nan,np.nan)
                correlations.append(dict(first=a,second=b,n=len(y),pearson=np.corrcoef(x,y)[0,1],lower95=lo,upper95=hi))
    return qr,frame('subgroup_results.csv',results),frame('paired_contrasts.csv',contrasts),frame('interaction_analysis.csv',interactions),frame('reliance_associations.csv',correlations)
def figures(qr,sub,ct,inter,training):
    d=OUT/'figures';d.mkdir(exist_ok=True)
    names=dict(zip(CHECKPOINTS,['Initial','Relation OPSD','Solution OPSD','Solution SFT']))
    def save(fig,name):
        fig.tight_layout()
        for ext in ('pdf','png'):fig.savefig(d/f'{name}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)
    main=sub.query("sensitivity=='all' and dataset=='numina'");groups=['overall','A','B','B1','B2','C']
    def plotmetric(g,metric,labels):
        ax=g.pivot(index='group',columns='checkpoint',values=metric).reindex(index=labels,columns=CHECKPOINTS).rename(columns=names).plot.bar(rot=0)
        ax.set(xlabel='Frozen group',ylabel=metric);return ax
    save(plotmetric(main,'avg',groups).figure,'independent_accuracy')
    gain=ct.query("dataset=='numina' and sensitivity=='all' and metric=='acc' and second=='Initial'")
    fig,ax=plt.subplots(figsize=(8,4));x=np.arange(len(groups))
    for j,arm in enumerate(ARMS):
        v=gain[gain['first']==arm].set_index('group').loc[groups]
        ax.errorbar(x+(j-1)*.16,v.difference,yerr=np.vstack((v.difference-v.lower95,v.upper95-v.difference)).clip(min=0),fmt='o',capsize=2,label=names[arm])
    ax.axhline(0,color='gray',lw=.8);ax.set(xticks=x,xticklabels=groups,ylabel='Avg@16 gain vs Initial');ax.legend();save(fig,'accuracy_gains')
    for a,b,title in [(ARMS[0],ARMS[1],'information'),(ARMS[1],ARMS[2],'mechanism')]:
        fig,ax=plt.subplots()
        for c in [a,b]:
            v=main[main.checkpoint==c].set_index('group').loc[['B','C']]
            ax.plot(['B','C'],v.avg,'o-',label=names[c])
        stat=inter.query("sensitivity=='all' and metric=='acc'").set_index('first').loc[a]
        ax.set(ylabel='Avg@16',xlabel='Recoverability group',title=f"Interaction {stat.interaction:+.3f} [{stat.lower95:+.3f}, {stat.upper95:+.3f}]")
        ax.legend();save(fig,title+'_interaction')
    s=main[main.group=='overall'].set_index('checkpoint').loc[list(ARMS)]
    ax=s[['acquired','regressed']].rename(index=names).plot.bar(rot=0);ax.set(xlabel='',ylabel='Training questions');save(ax.figure,'acquisition_regression')
    h=sub.query("dataset=='omni' and sensitivity=='all'")
    save(plotmetric(h,'avg',['overall','zero','partial','high']).figure,'heldout_regions')
    fig,axs=plt.subplots(1,3,figsize=(11,3.5))
    for ax,m in zip(axs,['natural','parseable','conditional_accuracy']):
        main[main.group=='overall'].set_index('checkpoint').loc[list(CHECKPOINTS),m].rename(index=names).plot.bar(ax=ax,rot=45)
        ax.set(ylabel=m,xlabel='')
    save(fig,'completion')
    z=qr.query("dataset=='numina' and valid_all").dropna(subset=['reliance'])
    w=z.pivot(index='id',columns='cp',values='acc')
    x=z.groupby('id').reliance.first().reindex(w.index)
    fig,axs=plt.subplots(2,3,figsize=(11,7))
    for ax,(a,b) in zip(axs.flat,[(a,'Initial') for a in ARMS]+[(ARMS[0],ARMS[1]),(ARMS[0],ARMS[2])]):
        ax.scatter(x,w[a]-w[b],alpha=.5,s=14);ax.set(xlabel='Reliance (nats/token)',ylabel='Avg@16 difference',title=f'{names[a]} − {names[b]}')
    axs.flat[-1].axis('off');save(fig,'reliance_gains')
    fig,axs=plt.subplots(2,2,figsize=(10,6))
    for arm,g in training.groupby('arm'):
        j=int(arm==ARMS[-1])
        axs[0,j].plot(g.step,g.loss,label=names[arm]);axs[1,j].plot(g.step,g.gradient_norm,label=names[arm])
    for j in (0,1):
        axs[0,j].set(ylabel=['Reverse KL','Cross-entropy'][j]);axs[0,j].legend()
        axs[1,j].set(ylabel='Gradient norm',xlabel='Optimizer update')
    save(fig,'training_diagnostics')
def main():
    data=sets();byid={r['id']:r for r in data['numina']}
    training_metrics,cost=training(byid)
    df=evaluation(data,cost);qr,sub,ct,inter,cor=summarize(df,byid)
    compute=frame('compute_costs.csv',cost)
    lengths=frame('length_distributions.csv',df.groupby(['dataset','cp','region']).tokens.describe(percentiles=[.1,.25,.5,.75,.9]).reset_index().to_dict('records'))
    figures(qr,sub,ct,inter,training_metrics)
    primary=inter.query("sensitivity=='all'")
    main=sub.query("sensitivity=='all' and dataset=='numina'")
    h=sub.query("sensitivity=='all' and dataset=='omni'")
    def lookup(g,arm,measure):
        return main.set_index(['group','checkpoint']).loc[(g,arm),measure]
    def effect(name,a,b):
        z=ct.query("dataset=='numina' and sensitivity=='all' and metric=='acc' and group==@name and first==@a and second==@b").iloc[0]
        return f"{z.difference*100:+.2f} pp [{z.lower95*100:+.2f}, {z.upper95*100:+.2f}]"
    def interaction(a):
        z=primary.query("metric=='acc' and first==@a").iloc[0]
        return f"{100*z.interaction:+.2f} pp [{100*z.lower95:+.2f}, {100*z.upper95:+.2f}]"
    examples=[]
    w=qr.query("dataset=='numina' and valid_all").pivot(index='id',columns='cp',values='correct')
    for a,b in [(ARMS[0],ARMS[1]),(ARMS[2],ARMS[1])]:
        k=(w[a]-w[b]).idxmax()
        examples.append(f"- {k} ({byid[k]['subgroup']}), {byid[k]['question']} Correct counts out of 16: "+', '.join(f'{cp} {int(w.loc[k,cp])}' for cp in CHECKPOINTS)+'. Examples selected for the largest observed pairwise differences.')
    report=['# Controlled OPSD and LoRA-SFT training on 461 questions',
        '## Design and implementation','The three independently initialized rank-64 adapters received two identical shuffled epochs (922 presentations, 116 optimizer updates), including each five-question tail. Both OPSD arms sampled fresh question-only trajectories from the current adapter before every update. The frozen backbone scored the same tokens with privileged context and the adapter disabled. Distillation used full-vocabulary FP32 token reverse KL averaged per response. SFT used masked per-response cross-entropy on stored reference solutions. The optimizer used constant rates of 5e-6 (OPSD) and 5e-5 (LoRA-SFT). Epoch 2 was fixed before training. Full-solution OPSD versus SFT changes both objective and trajectory source.',
        'See preflight_report.md and experiment_config.yaml for the hash, context lengths, environment and implementation checks. Fresh Initial K16 and fresh Omni Validation K8 were generated once. Archived Initial keys do not match the prespecified 31000–31007 held-out seeds. Only the historical Validation roster was evaluated. Each analysis uses questions gradeable across all four checkpoints; null grades are retained in raw data.',
        '## Independent performance and acquisition',table(main[['group','checkpoint','N','avg','gain','pass_k','acquired','regressed','retained','net']]),
        '## Primary interactions',table(primary),'## Held-out Validation performance',table(h[['group','checkpoint','N','avg','gain','pass_k','acquired','regressed','retained','length_limit','parseable','conditional_accuracy']]),
        '## Completion and accuracy among parseable draws',table(main[['group','checkpoint','length_limit','natural','parseable','conditional_accuracy','mean_length']]),
        '## Interpretation',
        f"1. In B, Relation-OPSD versus fresh Initial changed independent Avg@16 by {effect('B',ARMS[0],'Initial')}.",
        f"2. In C, Full-solution OPSD versus Initial changed Avg@16 by {effect('C',ARMS[1],'Initial')}.",
        '3. The B-minus-C information interaction was '+interaction(ARMS[0])+'. A reversal is not required for this contrast.',
        '4–5. The B-minus-C mechanism interaction was '+interaction(ARMS[1])+f". SFT versus Full-solution OPSD in C was {effect('C',ARMS[2],ARMS[1])}. The within-C SFT gain over Initial was {effect('C',ARMS[2],'Initial')}.",
        '6–7. High-region held-out acquisition, retention and regression counts are shown below for the same initially solved denominator. This distinguishes newly acquired questions from changes on previously solved ones.',table(h.query("group=='high'")[['checkpoint','N','initial_solved','acquired','retained','regressed','gain']]),
        '8. Among the 11 historical B2 questions (all-one guided rewards in Phase 1C), independent gains were '+', '.join(f"{arm}: {effect('B2',arm,'Initial')}" for arm in ARMS)+'. B2 is exploratory.',
        '9. Pearson correlations with defined pretraining question reliance and whole-question bootstrap intervals follow. Unsuccessful guided questions have undefined reliance.',table(cor),
        '10. Changes versus Initial in the fraction parseable and conditional correctness, respectively: '+', '.join(f"{arm}: {100*(lookup('overall',arm,'parseable')-lookup('overall','Initial','parseable')):+.2f} pp, {100*(lookup('overall',arm,'conditional_accuracy')-lookup('overall','Initial','conditional_accuracy')):+.2f} pp" for arm in ARMS)+'. These are descriptive associations.',
        '11–13. The two primary contrasts quantify region-dependent complementarity. Before using either contrast to design a recoverability-aware method, replicate it across training seeds and an untouched transfer roster. In a future guided RLVR comparison, match question exposure, log response-level budgets, preserve the distinction between all-zero and all-one rewards, and compare acquisition with retention against a fresh Initial baseline. Sparse group-relative rewards, limited draw budgets, same-model guidance review and unequal trajectory/compute budgets limit mechanism identification. This experiment does not test a routing policy.',
        '## Sensitivity and limitations','Per-protocol, ok-only, and previous-reference-flag sensitivities appear in interaction_analysis.csv, paired_contrasts.csv and subgroup_results.csv. Filtering evaluation retains each excluded question’s influence on training. Existing explicit reference criticisms and pilot flags are listed in reference_sensitivity_flags.json. No new reference audit. The intervals resample questions 10,000 times (B/C independently for interactions), conditional on a single training seed. Directly trained questions measure unassisted learning on those items. Validation transfer is exploratory; unknown references remain excluded.',
        '## Examples','\n'.join(examples),'## Measured costs',table(compute),'Training GPU-hours sum per-update wall seconds times allocated GPUs (including sampling and adapter synchronization); evaluation hours sum worker chunk durations. Startup outside measured updates, CPU grading and smoke tests are excluded. Peak trainer memory is the CUDA allocator peak. Token exposure differs across arms.',
        '## Reproduction','From this experiment directory with the frozen resources available, run the following commands. Evaluation and grading can run concurrently once preflight has passed.',
        '```bash\nexport HF_HOME=${HF_HOME} HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1\npy=${KBAT_PYTHON}\n"$py" -B preflight_cpu.py\nbash launch_train.sh 0 1 2 3 4\nbash launch_eval.sh 0 1 2 3 4 5 6 7\n"$py" -B grade.py\n"$py" -B analyze.py\n```']
    atomic(OUT/'PHASE2_LEARNING_COMPARISON_REPORT.md','\n\n'.join(report)+'\n')
    dump(OUT/'implementation_sha256.json',{p.name:digest(p) for p in sorted(OUT.iterdir()) if p.suffix in ('.py','.sh')})
if __name__=='__main__':main()
