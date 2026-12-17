"""Phase 6A paired analysis, no model loading."""
from evaluation5 import *
from reporting import strata
from protocol import *
import pandas as pd
from collections import Counter,defaultdict
def paired(v):
    v=np.asarray(v,dtype=float)
    if not len(v):return [np.nan]*3
    x,n=np.unique(v,return_counts=True);rng=np.random.default_rng(42)
    means=rng.multinomial(len(v),n/len(v),size=10000)@x/len(v)
    lo,hi=np.quantile(means,[.025,.975])
    return [100*v.mean(),100*lo,100*hi]
def group(rr,k):
    assert len(rr)==k and [r['sample_index'] for r in rr]==list(range(k))
    good=[r['reward'] for r in rr if r['reward'] in (0,1)];s=sum(good)
    p=[float(r['parseable']) for r in rr if r['parseable'] is not None]
    return dict(graded=len(good),unknown=k-len(good),observed_correct=int(s),correct=int(s) if len(good)==k else np.nan,
        avg=s/k if len(good)==k else np.nan,passed=float(s>0) if len(good)==k else np.nan,
        repeat=s*(s-1)/(k*(k-1)) if len(good)==k else np.nan,parseable=sum(p)/len(p) if len(p)==k else np.nan,
        parseable_n=int(sum(p)),parse_known=len(p),unknown_seeds=' '.join(str(r['seed']) for r in rr if r['reward'] is None))
def collect():
    db=defaultdict(dict);timings=[];hashes=load(OUT/'c2_cache_sha.json')
    def add(name,dom,f,tasks,original):
        gr=f.with_suffix('.grades')
        if original:
            for p in (f,gr):assert base.digest(p)==hashes[str(p)]
        else:
            rec=load(f.with_suffix('.timing'));assert rec['responses']==len(tasks)
            timings.append(dict(stage='independent',tag=name,domain=f.parent.name,gpu_hours=rec['seconds']/3600 if rec['seconds'] is not None else np.nan,**rec))
        for r,g,(q,j,s) in zip(read(f),read(gr),tasks,strict=True):
            key=name,r['id'];assert j not in db[key]
            assert r['prompt']==q['prompt'] and r['id']==q['id']==g['id'] and r['sample_index']==j==g['sample_index']
            assert r['domain']==dom and r['checkpoint']==name and r['seed']==s and len(r['token_ids'])==r['output_tokens']
            assert g['reward'] in (0,1,None)
            db[key][j]=dict(r,**g)
    for dom,qs in data().items():
        for pos in range(0,len(qs),16):
            f=C_INPUTS/'evaluation/C2'/dom/f'{pos:04}.jsonl'
            add('C2',dom,f,[(q,j,s) for q in qs[pos:pos+16] for j,s in enumerate(seeds(dom))],True)
    for name,dom,rs,f in jobs():add(name,dom,f,tasks_for(name,dom,rs,f),False)
    assert sum(len(d) for d in db.values())==22584 and sum(r['responses'] for r in timings)==11784
    return db,timings
def aggregate(t):
    result=[]
    for name,g in t.groupby('scope',sort=False):
        k=int(g.k.iloc[0]);assert g.k.eq(k).all()
        r=dict(scope=name,n=len(g),K=k)
        for arm in ['C2','D2']:
            a=g[arm+'_correct'].dropna()
            r[arm+'_n']=len(a);r[arm+'_unknown_draws']=int(g[arm+'_unknown'].sum())
            r[arm+'_graded_draws']=int(g[arm+'_graded'].sum())
            r[arm+'_distribution']=json.dumps([int((a==j).sum()) for j in range(k+1)])
            r[arm+'_parsed']=int(g[arm+'_parseable_n'].sum());r[arm+'_parse_known']=int(g[arm+'_parse_known'].sum())
        for metric in ['avg','passed','repeat','parseable']:
            c=g['C2_'+metric];d=g['D2_'+metric];mask=c.notna()&d.notna()
            r[metric+'_paired_n']=int(mask.sum())
            for arm,v in [('C2',c),('D2',d)]:
                r[arm+'_'+metric+'_pct']=100*v.mean();r[arm+'_'+metric+'_paired_pct']=100*v[mask].mean()
            for label,value in zip(['delta_pp','lo_pp','hi_pp'],paired((d-c)[mask])):r[metric+'_'+label]=value
        result.append(r)
    return pd.DataFrame(result).set_index('scope')
def main():
    gate=roster_ids();audit=load(OUT/'tests/training.json');assert audit['passed']
    hit=set(audit['triggered']);changed=set(audit['changed']);assert changed<=hit<=gate
    control=set()
    for j in range(251,501):
        v=load(C_INPUTS/'formal/C/batches'/f'{j:04}/metrics.json')['visits']
        control.update(i for i,o in v.items() if i in gate and o['action']=='RLVR')
    assert len(control)==99
    labels, verified_control = strata.verify()
    assert set(labels)==gate and control==verified_control
    db,times=collect();rows=[];unknown=[]
    for dom,qs in data().items():
        for q in qs:
            i=q['id'];k0=len(seeds(dom));n=8 if i in gate else k0
            rr={}
            for arm in ['C2','D2']:
                rr[arm]=[db[arm,i][j] for j in range(n)]
                for item in rr[arm]:
                    if item['reward'] is None:unknown.append({k:item[k] for k in ['checkpoint','id','domain','seed','sample_index','grade','finish_reason']})
            assert [z['seed'] for z in rr['C2']]==[z['seed'] for z in rr['D2']]
            for scope,k in [(dom,k0)]+([('Primary',8)] if i in gate else []):
                row=dict(id=i,scope=scope,k=k,region=q['region'],in_roster=i in gate,C2_trigger=i in control,D2_trigger=i in hit,D2_nonconstant=i in changed)
                for arm in rr:row.update({arm+'_'+key:v for key,v in group(rr[arm][:k],k).items()})
                for key in ['avg','passed','repeat','parseable']:row['delta_'+key]=row['D2_'+key]-row['C2_'+key]
                rows.append(row)
    t=pd.DataFrame(rows);assert not t.duplicated(['scope','id']).any() and len(t)==2670
    t['stratum']=t.id.map(labels)
    t['C2_nonconstant']=False
    pri=t[t.scope=='Primary'];assert len(pri)==570 and set(pri.id)==gate
    t.to_csv('paired_questions.csv',index=False)
    pd.DataFrame(unknown,columns=['checkpoint','id','domain','seed','sample_index','grade','finish_reason']).to_csv('unknown_grades.csv',index=False)
    s=aggregate(t).loc[['Primary','Zero','Mixed','All-correct','Omni']]
    sub,contrast=strata.compute(pri,aggregate,paired)
    pd.testing.assert_series_equal(sub.loc['Primary',s.columns],s.loc['Primary'])
    sub.to_csv('stratified_results.csv')
    contrast.to_csv('stratum_contrasts.csv')
    s.to_csv('results.csv')
    hist=Counter((o.C2_trigger,o.D2_trigger) for o in pri.itertuples())
    costs=[dict(stage='smoke' if 'gpu-test' in f.name else 'training',**load(f)) for f in sorted((OUT/'logs').glob('cost-*.json'))]+times
    costs=pd.DataFrame(costs);costs.to_csv('costs.csv',index=False)
    hours=costs.groupby('stage').gpu_hours.sum()
    p=s.loc['Primary'];om=s.loc['Omni'];ac=s.loc['All-correct']
    rule=load(OUT/'protocol.json')['evaluation']['rules_pp']
    yes=p.avg_delta_pp>=rule['primary_min'] and p.repeat_delta_pp>=rule['repeat_min'] and om.avg_delta_pp>=rule['omni_min'] and ac.avg_delta_pp>=rule['all_correct_min']
    sign='正向但未确认' if p.avg_delta_pp>0 and p.avg_lo_pp<=0 else '不确定' if p.avg_lo_pp<=0<=p.avg_hi_pp else '区间未跨零'
    verdict='达到' if yes else '未达到'
    def delta(r,k):
        return f"{r[k+'_delta_pp']:+.2f} [{r[k+'_lo_pp']:+.2f}, {r[k+'_hi_pp']:+.2f}]"
    lines=[f'**{verdict}本周工程决策规则。** 单训练种子，570 题中 D2 触发 {len(hit)} 题，实际非恒定加权 {len(changed)} 题（{len(changed)/570:.1%}）。主终点{sign}。'+('建议次周独立验证。' if yes else '不建议追加训练。'),
        '## Phase 6A · 首次混合奖励后的推理 token 加权',
        '主终点为冻结的 R1 训练 0/8 且已接受 OPSD 的全部 570 题。C2 复用原缓存，对清单中 123 道 Mixed 每臂各补 4 条。学生独立评估均无提示。表中两臂均值使用共同完整评分题，差为 D2−C2，单位为百分点。括号为按题配对 bootstrap 95% 区间，10,000 次，种子 42。',
        '|范围|K|配对/总题|C2 Avg %|D2 Avg %|ΔAvg [95% CI]|C2 / D2 Pass %|C2 / D2 可解析 %|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for label,v in s.iterrows():
        lines.append(f'|{label}|{int(v.K)}|{int(v.avg_paired_n)}/{int(v.n)}|{v.C2_avg_paired_pct:.2f}|{v.D2_avg_paired_pct:.2f}|{delta(v,"avg")}|{v.C2_passed_paired_pct:.2f} / {v.D2_passed_paired_pct:.2f}|{v.C2_parseable_paired_pct:.2f} / {v.D2_parseable_paired_pct:.2f}|')
    stats=audit['stats']
    lines+=['',f'主清单同一 checkpoint 两次无放回均正确的估计 s(s−1)/56 为 C2 {p.C2_repeat_paired_pct:.2f}%、D2 {p.D2_repeat_paired_pct:.2f}%，差 {delta(p,"repeat")} pp。这只衡量当次重复成功。门槛为主均值差至少 +1 pp、重复成功不下降，Omni Validation 和 All-correct 各自不低于 −1 pp。该规则仅用于筛选。','',
        f'主清单 C2、D2 完整题分母分别为 {int(p.C2_n)}、{int(p.D2_n)}，未知回答数为 {int(p.C2_unknown_draws)}、{int(p.D2_unknown_draws)}。未知不记错。各臂分母、成功数 0 至 K 的题数及其他区间见 results.csv，未评分记录见 unknown_grades.csv。','',
        f'C2 触发 / 未触发为 {len(control)} / {len(gate)-len(control)}，D2 为 {len(hit)} / {570-len(hit)}。两臂都触发 {hist[True,True]}，仅 C2 {hist[True,False]}，仅 D2 {hist[False,True]}，都未触发 {hist[False,False]}。这些是事后描述。正确命中回答中 {stats.get("changed",0)} 条权重发生变化，原因计数 {audit["reasons"]}。覆盖不足时不能判定机制无效。','',
        f'匹配学生 16,000 条 rollout 和 250 个批次，D2 实际更新 {audit["updates"]} 次。额外教师前向 {stats.get("extra_forward",0)} 次，计分累计 {stats.get("seconds",0):.1f} 卡秒，训练峰值 {audit["peak_trainer_bytes"]/2**30:.2f} GiB/卡。训练 {hours["training"]:.2f} GPU h，独立生成分片 {hours["independent"]:.2f} GPU h，隔离测试 {hours["smoke"]:.2f} GPU h。额外计算不匹配。','',
        '概率差只是参考解答影响的代理，不能识别知识来源、步骤正确性或历史门控的独立贡献。若进入后续验证，优先在同一门控和同一回答内打乱权重位置。未启动下一轮。']
    lines[-1:-1]=strata.section(sub,contrast)
    atomic(OUT/'REPORT.md','\n'.join(lines)+'\n')
    dump(OUT/'completion.json',dict(engineering_pass=bool(yes),checkpoint=audit['adapter'],sha256={f:base.digest(OUT/f) for f in ['results.csv','paired_questions.csv','REPORT.md','costs.csv','unknown_grades.csv','stratified_results.csv','stratum_contrasts.csv','strata_verification.json','strata_manifest.csv','reporting/strata.py','analysis6.py']}))
if __name__=='__main__':main()
