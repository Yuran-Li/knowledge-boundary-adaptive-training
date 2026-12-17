from evaluation5 import *
import math,itertools
import pandas as pd
from collections import Counter
TAGS=['Initial',*CHECKS]
def csv(name,records):
    frame=pd.DataFrame(records);frame.to_csv(OUT/(name+'.csv'),index=False);return frame
def summarize_group(rr):
    n=len(rr);assert n in (4,8);rw=[r['reward'] for r in rr]
    parsed=[r.get('parseable',r['extracted_answer'] is not None) for r in rr];p=sum(v is True for v in parsed)
    assert all(r['sample_index']==j for j,r in enumerate(rr)) and all(r['id']==rr[0]['id'] for r in rr)
    complete=all(v in (0,1) for v in rw);s=sum(rw) if complete else np.nan
    return dict(id=rr[0]['id'],k=n,n_graded=sum(v is not None for v in rw),correct=s,avg=s/n,passed=float(s>0) if complete else np.nan,
        zero=float(s==0) if complete else np.nan,mixed=float(0<s<n) if complete else np.nan,mastered=float(s==n) if complete else np.nan,
        expected_g4=1-(math.comb(int(s),4)+math.comb(n-int(s),4))/math.comb(n,4) if complete else np.nan,
        length=np.mean([r.get('output_tokens',r.get('generated_tokens')) for r in rr]),cap=np.mean([r['finish_reason']=='length' for r in rr]),
        parseable=p/sum(v is not None for v in parsed) if any(v is not None for v in parsed) else np.nan,parsed_n=p,correct_parsed=sum(v==1 and bool(b) for v,b in zip(rw,parsed)))
def eval_data():
    q=[];sources=[];by={r['id']:r for g in data().values() for r in g}
    def add(tag,domain,rs):
        sets=seeds(domain);n=len(sets)
        for k in range(0,len(rs),n):
            rr=rs[k:k+n];i=rr[0]['id']
            assert [r['seed'] for r in rr]==list(sets) and all(r['prompt']==by[i]['prompt'] for r in rr)
            q.append(dict(checkpoint=tag,domain=domain,stratum=by[i]['region'],**summarize_group(rr)))
            if domain!='Omni':q.append(dict(checkpoint=tag,domain='All Numina common K4',stratum=domain,**summarize_group(rr[:4])))
    def merged(f):
        rr=read(f);gs=read(f.with_suffix('.grades'))
        for r,g in zip(rr,gs,strict=True):
            assert (g['id'],g['sample_index'])==(r['id'],r['sample_index']);r.update(g)
        return rr
    z=collections.defaultdict(list);f=ARCHIVE/'expanded_characterization/expanded_rollouts.jsonl'
    for r in read(f):
        if r['condition']=='C0':z[r['id']].append(r)
    for rr in z.values():add('Initial','Zero',sorted(rr,key=lambda r:r['sample_index']))
    sources.append(dict(checkpoint='Initial',domain='Zero',file=str(f),condition='C0'))
    for dom,path in [('Mixed',ARCHIVE/'phase4b_boundary_dynamics/evaluation/0/mixed'),('All-correct',ARCHIVE/'phase4b_boundary_dynamics/evaluation/0/high'),('Omni',ARCHIVE/'phase2_learning_comparison_461/evaluation/Initial/omni')]:
        for f in sorted(path.glob('*.jsonl')):
            add('Initial',dom,merged(f));sources.append(dict(checkpoint='Initial',domain=dom,file=str(f),grades=str(f.with_suffix('.grades'))))
    for name,d,rs,f in jobs():
        rr=merged(f);assert [r['id'] for r in rr]==[r['id'] for r in rs for _ in seeds(d)]
        add(name,d,rr);sources.append(dict(checkpoint=name,domain=d,file=str(f),grades=str(f.with_suffix('.grades'))))
    dump(OUT/'eval_sources.json',sources);q=pd.DataFrame(q)
    assert not q.duplicated(['id','checkpoint','domain']).any()
    q['matched']=q.groupby(['id','domain']).avg.transform('count').eq(6)
    q.to_csv(OUT/'independent_question_metrics.csv',index=False);return q
def perf(q):
    summaries=[];contrasts=[]
    scopes={k:g for k,g in q[q.matched].groupby('domain')}
    scopes.update({'Omni '+s:g for s,g in scopes['Omni'].groupby('stratum')})
    for dom,g in scopes.items():
        by={t:a.set_index('id').sort_index() for t,a in g.groupby('checkpoint')};base=by['Initial'];n=len(base)
        for tag in TAGS:
            a=by[tag];assert a.index.equals(base.index);fail=base.passed==0;sol=~fail
            summaries.append(dict(domain=dom,checkpoint=tag,n=n,k=int(a.k.iloc[0]),**a[['avg','passed','zero','mixed','mastered','expected_g4','length','cap','parseable']].mean().to_dict(),
                conditional_accuracy=a.correct_parsed.sum()/a.parsed_n.sum() if a.parsed_n.sum() else np.nan,
                newly_mixed=int((fail&(a.mixed==1)).sum()),initial_solved=int(sol.sum()),initial_unsolved=int(fail.sum()),acquired=int(a.loc[fail,'passed'].sum()),
                retained=int(a.loc[sol,'passed'].sum()),regressed=int((1-a.loc[sol,'passed']).sum())))
        rng=np.random.default_rng(42)
        for a,b in [('B3','A3'),('B2','A2'),*[(t,'Initial') for t in TAGS[1:]],*[(t,'R1') for t in ['A2','B2','A3','B3']]]:
            x,y=by[a],by[b]
            for metric in ['avg','passed','mixed','mastered','expected_g4','acquisition','retention','regression','emerging_mixed','length','cap','parseable']:
                if metric in ['acquisition','retention','regression','emerging_mixed']:
                    mask=y.passed.eq(0 if metric in ['acquisition','emerging_mixed'] else 1) if b in ['Initial','R1'] else base.passed.eq(0 if metric in ['acquisition','emerging_mixed'] else 1)
                    field='mixed' if metric=='emerging_mixed' else 'passed';v=(x.loc[mask,field]-y.loc[mask,field]).to_numpy()
                    if metric=='regression':v=-v
                else:v=(x[metric]-y[metric]).to_numpy()
                if len(v):
                    samples=np.concatenate([v[rng.integers(len(v),size=(250,len(v)))].mean(1) for _ in range(40)]);lo,hi=np.quantile(samples,[.025,.975])
                else:lo=hi=np.nan
                contrasts.append(dict(domain=dom,first=a,second=b,metric=metric,n=len(v),difference=v.mean() if len(v) else np.nan,lower95=lo,upper95=hi))
    return csv('checkpoint_performance',summaries),csv('retention_ablation',contrasts)
def training():
    by={r['id']:region(r) for r in manifest()};order=json.loads((OUT/'cache/order.json').read_text())
    steps=[];components=[];grad=[];pool=[];vis=[];allseq={};trans=[];findings=[];raw_uses=[];costs=[]
    for arm in ['shared','A','B']:
        files=sorted((OUT/'formal'/arm/'batches').glob('*/metrics.json'));assert len(files)==(250 if arm=='shared' else 500)
        for f in files:
            m=json.loads(f.read_text());r=m['round'];b=m['batch'];vs=m['visits'];pos=(b-1)%250*8
            assert list(vs)==order[r-1][pos:pos+8]
            counts=Counter(v['action'] for v in vs.values());assert r!=1 or not counts['SFT']
            assert not m['retention'] if arm!='B' else len(m['retention'])==((counts['SFT']+1)//2 if m['pool_size'] else 0)
            steps.append(dict(arm=arm,round=r,batch=b,updates=m['optimizer_updates'],active=m['active'],grad_norm=m['grad_norm'],tokens=m['generated_tokens'],step_seconds=m['seconds'],
                         **{k:counts[k] for k in ['OPSD','RLVR','SFT','SKIP']}))
            picks=m['retention'];pool.append(dict(arm=arm,round=r,batch=b,active_pool=m['pool_size'],sampled=len(picks),unique_sampled=len(set(i for i,j in picks)),duplicate=len(picks)-len(set(i for i,j in picks)),empty=m['pool_empty']))
            raw_uses.extend(dict(arm=arm,round=r,batch=b,id=i,trajectory_index=j) for i,j in picks)
            total=0
            for kind,(loss,pg,kl,weighted,tok,n) in m['components'].items():
                total+=weighted;components.append(dict(arm=arm,round=r,batch=b,objective=kind,examples=int(n),tokens=int(tok),
                         mean_unweighted=loss/n if n else np.nan,unweighted_sum=loss,weighted_loss=weighted,
                         pg=pg/n if n else np.nan,grpo_ref_kl=kl/n if n and kind=='RLVR' else np.nan))
            steps[-1]['total_loss']=total
            grad.extend(dict(arm=arm,round=r,batch=b,objective=k,weighted_gradient_l2=v,preclip_joint=m['grad_norm']) for k,v in m['grad_by_objective'].items())
            for i,v in vs.items():vis.append(dict(arm=arm,id=i,historical_region=by[i],round=r,batch=b,**v))
    csv('training_step_metrics',steps);csv('loss_components',components);csv('gradient_diagnostics',grad);csv('retention_pool_history',pool)
    pd.DataFrame(raw_uses,columns=['arm','round','batch','id','trajectory_index']).to_csv(OUT/'retention_draws.csv',index=False);atomic(OUT/'routing_history.jsonl',''.join(json.dumps(v)+'\n' for v in vis))
    v=pd.DataFrame(vis)
    for arm in ['A','B']:
        t=v[v.arm.isin(['shared',arm])].copy()
        assert not t.duplicated(['id','round']).any() and len(t)==6000
        for i,g in t.sort_values('round').groupby('id'):
            visits=g.to_dict('records');a=[s['action'] for s in visits];k=[s['state'] for s in visits];h=g.iloc[0].historical_region
            for j,row in enumerate(visits):
                from routing import action
                assert (row['state'],row['action'])==action(row['rewards'],a[:j].count('OPSD'))
            def first(mask):return next((j+1 for j,val in enumerate(mask) if val),None)
            allseq[arm,i]=dict(arm=arm,id=i,historical_region=h,current_round=3,visit_count=3,success_count_history=[s['correct'] for s in visits],reward_history=[s['rewards'] for s in visits],
                state_history=k,action_history=a,num_opsd_updates=a.count('OPSD'),num_sft_updates=a.count('SFT'),num_rlvr_updates=a.count('RLVR'),num_skip=a.count('SKIP'),
                first_independent_success_round=first([s!='ZERO' for s in k]),first_mixed_round=first([s=='MIXED' for s in k]),last_supervision_type=a[-1],
                first_zero=k[0]=='ZERO',sft_ever='SFT' in a,mixed_before_sft=k[0]=='ZERO' and 'RLVR' in a[:a.index('SFT') if 'SFT' in a else 3],
                sft_to_rlvr=any(x=='SFT' and y=='RLVR' for x,y in zip(a,a[1:])),opsd_to_rlvr=any(x=='OPSD' and y=='RLVR' for x,y in zip(a,a[1:])),
                repeated_sft=a.count('SFT')>=2,mastered_regression=any(x=='MASTERED' and y!='MASTERED' for x,y in zip(k,k[1:])))
        for r in [1,2]:
            left=t[t['round']==r].set_index('id');right=t[t['round']==r+1].set_index('id').loc[left.index]
            for action_ in ['OPSD','SFT','RLVR','SKIP']:
                subset=left.action==action_
                for state in ['ZERO','MIXED','MASTERED']:
                    n=int((subset&right.state.eq(state)).sum());den=int(subset.sum())
                    trans.append(dict(arm=arm,from_round=r,to_round=r+1,action=action_,next_state=state,count=n,denominator=den,rate=n/den if den else np.nan))
        frame=pd.DataFrame([r for (a,i),r in allseq.items() if a==arm])
        findings.append(dict(arm=arm,first_zero=frame.first_zero.sum(),first_zero_eventually_sft=(frame.first_zero&frame.sft_ever).sum(),mixed_before_sft=frame.mixed_before_sft.sum(),
            sft_to_rlvr=frame.sft_to_rlvr.sum(),opsd_to_rlvr=frame.opsd_to_rlvr.sum(),repeated_sft=frame.repeated_sft.sum(),mastered_regression=frame.mastered_regression.sum()))
    csv('question_state_history',allseq.values());csv('knowledge_state_transitions',trans);csv('supervision_transition_analysis',findings)
    costs=[dict(stage='engineering' if 'formal' not in r['tag'] else 'training',**r) for p in (OUT/'logs').glob('cost-*.json') for r in [json.loads(p.read_text())]]
    for cp in CHECKS:
        rs=[json.loads(p.read_text()) for p in (OUT/'evaluation'/cp).glob('*/*.timing')]
        costs.append(dict(stage='evaluation',tag=cp,seconds=sum(r['seconds'] for r in rs),gpu_hours=sum(r['seconds'] for r in rs)/3600,
                          responses=sum(r['responses'] for r in rs),tokens=sum(r['tokens'] for r in rs),returncode=0))
    return v,csv('compute_costs',costs)
def drift():
    import torch
    from safetensors.torch import load_file
    from peft import get_peft_model_state_dict
    root=OUT/'formal';paths={'Initial':root/'shared/initial_adapter',**{t:root/arm/f'round{r}_adapter' for t,(arm,r) in CHECKS.items()}}
    refs=load_file(str(paths['Initial']/'adapter_model.safetensors'));out=[]
    for t,path in paths.items():
        actual=load_file(str(path/'adapter_model.safetensors'))
        delta=sum((actual[k]-ref).square().sum().item() for k,ref in refs.items())
        eff=0.
        for k,a in actual.items():
            if '.lora_A.' not in k:continue
            b=actual[k.replace('.lora_A.','.lora_B.')].double();a=a.double();eff+=4*((b.T@b)*(a@a.T)).sum().item()
        out.append(dict(checkpoint=t,adapter_drift_l2=math.sqrt(delta),effective_weight_change_frobenius=math.sqrt(max(0,eff))))
    return csv('parameter_drift',out)
if __name__=='__main__':
    perf(eval_data());training();drift()
