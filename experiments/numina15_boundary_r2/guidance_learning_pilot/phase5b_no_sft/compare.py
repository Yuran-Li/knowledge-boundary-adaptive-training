"""Phase 5B independent paired evaluation and audit. Source artifacts are read only."""
from evaluation5 import *
import pandas as pd
from collections import Counter
D=R1_INPUTS
sys.path.append(str(P/'phase5a_kbat'))
from analysis5 import summarize_group
tags=['Initial','R1','A2','A3','B2','B3','C2','C3']
def table(cols,rows):
    return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in [cols,['---']*len(cols),*rows])
def audit():
    fork=json.loads((OUT/'formal/C/fork.json').read_text())
    for arm in 'AB':
        old=json.loads((D/f'formal/{arm}/fork.json').read_text())
        assert all(fork[k]==old[k] for k in ['adapter','sha','updates'])
    order=json.loads((R1_INPUTS/'cache/order.json').read_text())
    by={r['id']:region(r) for r in manifest()}
    hist={};cost=[];summary=[];rows=[]
    for arm in ['shared','A','B','C']:
        root=OUT if arm=='C' else D
        steps=0 if arm=='shared' else 250
        for rnd in ([1] if arm=='shared' else [2,3]):
            acts=Counter();ret=toks=updates=0
            for j in range((rnd-1)*250+1,rnd*250+1):
                folder=root/f'formal/{arm}/batches/{j:04}'
                m=json.loads((folder/'metrics.json').read_text());vs=m['visits'];pos=(j-1)%250*8
                assert list(vs)==order[rnd-1][pos:pos+8] and m['round']==rnd and m['batch']==j
                if j==251:assert m['sha']==json.loads((D/'formal/A/batches/0251/metrics.json').read_text())['sha']
                if arm=='C':
                    assert m['retention']==[] and not any(m['components']['RET']+m['components']['SFT'])
                    assert m['components']['OPSD'][5]==8*sum(v['correct']==0 for v in vs.values())
                    assert m['components']['RLVR'][5]==8*sum(0<v['correct']<8 for v in vs.values())
                    for r in range(4):
                        raw=json.loads((folder/f'roll-{r}.json').read_text());g=json.loads((folder/f'grades-{r}.json').read_text())
                        assert raw['sha']==m['sha'] and raw['ids']==list(vs)
                        for s,y,z,o in zip(range(r,64,4),raw['seeds'],g,raw['responses'],strict=True):
                            assert y==seed(rnd-1,pos//8,s) and z['score']==vs[raw['ids'][s//8]]['rewards'][s%8] and 0<len(o['token_ids'])<=4096
                for i,v in vs.items():
                    n=sum(v['rewards']);assert n==v['correct']
                    if arm=='C':assert v['action']==('SKIP' if n==8 else 'OPSD' if not n else 'RLVR')
                    hist[arm,rnd,i]=v;acts[v['action']]+=1
                ret+=len(m['retention']);toks+=m['generated_tokens'];updates+=int(m['active']>0)
                assert m['optimizer_updates']==steps+updates
            steps+=updates
            summary.append([arm,rnd,*[acts[k] for k in ('RLVR','OPSD','SFT','SKIP')],ret,updates,toks])
    for a in 'ABC':
        for i in by:
            vs=[hist['shared',1,i],hist[a,2,i],hist[a,3,i]]
            rows.append(dict(arm=a,id=i,domain=by[i],**{f'{k}{r}':v[k] for r,v in enumerate(vs,1) for k in ('action','correct','state')}))
    h=pd.DataFrame(rows);h.to_csv('routing_paths.csv',index=False)
    tr=[]
    for a,g in h.groupby('arm'):
        for r in [1,2]:
            for prev,t in g[g[f'correct{r}']==0].groupby(f'action{r}'):
                dest=t[f'action{r+1}']
                tr.append([a,r,prev,len(t),dest.isin(['OPSD','SFT']).sum(),dest.eq('RLVR').sum(),dest.eq('SKIP').sum()])
    return summary,tr
def evaluation():
    q=[];cost=pd.read_csv(D/'compute_costs.csv');cost=cost[cost.stage!='engineering'].to_dict('records')
    for f in sorted((OUT/'logs').glob('cost-formal-C-*.json')):cost.append(dict(stage='training',**json.loads(f.read_text())))
    timings=collections.defaultdict(Counter)
    for tag,dom,rs,f in jobs():
        timings[tag].update(json.loads(f.with_suffix('.timing').read_text()))
        rr=read(f);gg=read(f.with_suffix('.grades'));k=len(seeds(dom))
        assert len(rr)==len(gg)==len(rs)*k
        for j,r in enumerate(rs):
            group=[]
            for idx,s in enumerate(seeds(dom)):
                o=rr[j*k+idx];g=gg[j*k+idx]
                assert (g['id'],g['sample_index'])==(o['id'],o['sample_index'])==(r['id'],idx)
                assert o['prompt']==r['prompt'] and o['seed']==s and o['checkpoint']==tag and o['domain']==dom and len(o['token_ids'])==o['output_tokens']
                group.append(dict(o,**g))
            q.append(dict(checkpoint=tag,domain=dom,stratum=r['region'],**summarize_group(group)))
            if dom!='Omni':q.append(dict(checkpoint=tag,domain='All Numina common K4',stratum=dom,**summarize_group(group[:4])))
    for key,c in timings.items():
        assert c['responses']==10800
        cost.append(dict(stage='evaluation',tag=key,returncode=0,gpu_hours=c['seconds']/3600,**c))
    costs=pd.DataFrame(cost);costs.to_csv('compute_costs.csv',index=False)
    return pd.concat([pd.read_csv(D/'independent_question_metrics.csv'),pd.DataFrame(q)],ignore_index=True),costs
def compare(q,tags=tags):
    assert not q.duplicated(['checkpoint','domain','id']).any()
    assert q.groupby(['domain','id']).size().eq(len(tags)).all()
    q['matched']=q.groupby(['domain','id']).avg.transform('count').eq(len(tags))
    scopes=dict(tuple(q[q.matched].groupby('domain')))
    scopes.update({'Omni '+s:g for s,g in scopes['Omni'].groupby('stratum')})
    summ=[];contr=[];dyn=[]
    rng=np.random.default_rng(42)
    for dom,g in scopes.items():
        by={t:g[g.checkpoint==t].set_index('id').sort_index() for t in tags}
        ini=by['Initial'];r1=by['R1']
        for t,y in by.items():
            assert y.index.equals(ini.index)
            row=dict(domain=dom,checkpoint=t,n=len(y),k=y.k.iloc[0],**y[['avg','passed','mastered','mixed','length','cap','parseable']].mean().to_dict())
            for b,base_ in [('Initial',ini),('R1',r1)]:
                fail=base_.passed.eq(0);win=y.passed.eq(1)
                row.update({b+'_fail':int(fail.sum()),b+'_gain':int((fail&win).sum()),b+'_loss':int((~fail&~win).sum())})
            summ.append(row)
        arms=[a for a in 'ABC' if a+'2' in by]
        for a in arms:
            w=by[a+'2'].passed.eq(1);z=by[a+'3'].passed.eq(1)
            for b in ['Initial','R1']:
                f=by[b].passed.eq(0)
                dyn.append(dict(domain=dom,arm=a,base=b,n=len(w),base_failed=f.sum(),gained_r2=(f&w).sum(),persistent=(f&w&z).sum(),lost_new=(f&w&~z).sum(),late=(f&~w&z).sum(),regressed_r3=(~f&~z).sum()))
        def vectors(t):
            y=by[t];f=ini.passed.eq(0)
            v={k:y[k] for k in ['avg','passed','mastered','mixed','length','cap','parseable']}
            v.update(acquisition=y.passed[f],regression=1-y.passed[~f])
            if t.endswith('3'):v['persistent']=(by[t[0]+'2'].passed*y.passed)[f]
            return v
        pairs=[(a+str(r),b+str(r)) for a,b in [('A','C'),('B','A'),('B','C')] if a in arms and b in arms for r in [2,3]]
        for a,b in pairs:
            x,y=vectors(a),vectors(b)
            for field in x:
                v=(x[field]-y[field]).dropna().to_numpy();n=len(v)
                if not n:continue
                # Multinomial resampling of empirical paired differences is identical in law to resampling question IDs.
                values,cnt=np.unique(v,return_counts=True)
                if len(values)<50:boot=rng.multinomial(n,cnt/n,size=10000)@values/n
                else:boot=np.concatenate([v[rng.integers(n,size=(250,n))].mean(1) for _ in range(40)])
                lo,hi=np.quantile(boot,[.025,.975])
                contr.append(dict(domain=dom,first=a,second=b,metric=field,n=n,difference=v.mean(),lo=lo,hi=hi))
    return pd.DataFrame(summ),pd.DataFrame(contr),pd.DataFrame(dyn)
def report(q,costs,s,t,v,route,trans):
    domains=['Zero','Mixed','All-correct','All Numina common K4','Omni','Omni high','Omni partial','Omni zero','Omni unknown']
    def ci(a,b,domain,metric='avg'):
        x=t[(t.domain==domain)&(t['first']==a)&(t['second']==b)&(t.metric==metric)].iloc[0]
        return f'{100*x.difference:+.2f} [{100*x.lo:+.2f}, {100*x.hi:+.2f}]'
    lines=['# Phase 5B · 持续 Full-solution OPSD 对照','## 主要比较']
    for a,b,title in [('A','C','SFT 升级相对持续 OPSD'),('B','A','加入 Retention KL'),('B','C','同时改变升级和保留')]:
        lines.append(f"**{title}（{a}3−{b}3）**。历史 Zero Avg@8 差 {ci(a+'3',b+'3','Zero')}，All-correct Avg@4 差 {ci(a+'3',b+'3','All-correct')}，Omni Avg@8 差 {ci(a+'3',b+'3','Omni')}，单位为百分点。")
    lines+=['## 设计与核验','冻结 Initial 和 Shared R1 均复用。C 从同一完整 R1 分叉，含 250 步 AdamW、LoRA、题目历史、池和各 rank 的 RNG。两轮共 500 批，按原顺序每批 8 题每题 8 条。只将持续零分改为继续 Full-solution OPSD，混合分用 RLVR，全对跳过，SFT 与 RET 均为零。沿用 rank 64、学习率 1e−5、裁剪 1、温度 0.7、top-p 0.8、top-k 20、上限 4096 及原评分器。逐批核对顺序、训练种子、评分、工作量与更新步数。三臂第 251 批起始权重相同，实际 0/8 题数分别为 2、3、4。相同种子没有保证不同运行产生相同回答。跨臂差异描述完整训练策略，包含后续路由反馈和单次运行随机性。',
    table(['臂','轮','RLVR','OPSD','SFT','SKIP','RET 抽样','更新','生成 tokens'],route),
    '## 训练 G8 从 Zero 到 Mixed 后立即使用 RLVR',table(['臂','起始轮','原动作','零分题','下轮零分','下轮 RLVR','下轮全对'],trans),
    '## 独立 question-only 评估','复用六个历史检查点及原评分，C2/C3 各生成 10,800 条，按题和种子配对。每个范围取八个 checkpoint 全部 K 条均有评分的交集。缺失评分不计为错。Numina 汇总只取各题前四条。全对为 K/K，截断按 finish_reason，解析率沿用历史定义。Omni 是 Validation，含历史分区未知题。各率均为 %。新增和回退均用 Pass@K 相对新鲜 Initial 或 R1 计算。']
    for dom in domains:
        z=s[s.domain==dom]
        lines+=['### '+dom,table(['检查点','n','K','Avg','Pass','全对','长度','截断','可解析','新增 I','回退 I','新增 R1','回退 R1'],[[r.checkpoint,r.n,r.k,*[f'{100*x:.2f}' for x in [r.avg,r.passed,r.mastered]],f'{r.length:.0f}',f'{100*r.cap:.2f}',f'{100*r.parseable:.2f}',r.Initial_gain,r.Initial_loss,r.R1_gain,r.R1_loss] for r in z.itertuples()])]
    lines+=['## 持续获取','起点未过、R2 与 R3 都过算持续获取。表中起点为 Initial，R1 口径另见 acquisition.csv。末轮回退分母为起点通过题。',
    table(['范围','臂','起点未过','R2 新增','持续','新增后失去','R3 才过','末轮回退'],[[r.domain,r.arm,r.base_failed,r.gained_r2,r.persistent,r.lost_new,r.late,r.regressed_r3] for r in v[v.base=='Initial'].itertuples()]),
    '## 题级配对差与 95% CI','按题有放回 bootstrap 10,000 次，种子 42，每次保留题内所有采样的聚合量。区间只体现题目抽样波动，未校正多重比较。其他指标、条件分母与逐题结果见 paired_bootstrap.csv 和 independent_question_metrics.csv。']
    lines.append(table(['范围','n','对比','ΔAvg (pp)','ΔPass (pp)','Δ全对 (pp)'],[[r.domain,r.n,r.first+'−'+r.second,*[ci(r.first,r.second,r.domain,k) for k in ['avg','passed','mastered']]] for r in t[t.metric=='avg'].itertuples()]))
    lines+=['## 成本','训练按进程耗时乘实际设备数，含重启尝试。评估为生成分片计时之和，不含离线评分。R1 共享只计一次。未提供单卡单价。',table(['阶段','对象','GPU h'],[[k,a,f'{g.gpu_hours.sum():.3f}'] for (k,a),g in costs.groupby(['stage','tag'])])]
    if (OUT/'logs/recovery-0537.json').exists():
        recovery=json.loads((OUT/'logs/recovery-0537.json').read_text())
        assert recovery['matched_original']==63 and recovery['agreement']==64
        assert recovery['input_sha']==[base.digest(OUT/f'formal/C/batches/0537/roll-{r}.json') for r in range(4)]
    atomic(OUT/'PHASE5B_NO_SFT_REPORT.md','\n\n'.join(lines)+'\n')
if __name__=='__main__':
    route,trans=audit();q,cost=evaluation();s,t,v=compare(q)
    for name,df in [('independent_question_metrics',q),('summary',s),('paired_bootstrap',t),('acquisition',v)]:df.to_csv(name+'.csv',index=False)
    report(q,cost,s,t,v,route,trans)
    dump(OUT/'completion.json',dict(checkpoints=tags,new_evaluations=21600,sha=base.digest(OUT/'PHASE5B_NO_SFT_REPORT.md')))
