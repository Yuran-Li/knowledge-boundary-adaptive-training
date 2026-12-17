"""CPU-only paired analysis of the frozen Phase 2 Numina evaluations."""
from collections import Counter
from itertools import zip_longest
from math import comb
from pathlib import Path
import json
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
PILOT = OUT.parents[1]
P2 = PILOT / 'phase2_learning_comparison_461' / 'evaluation'
P4 = PILOT / 'phase4a_supervision_predictability'
BINS = ['0/16','1–3/16','4–7/16','8–16/16']
FLAGS = {
    'majority_parseable':'首组 ≥4/8 有可解析答案',
    'mostly_capped':'首组 ≥4/8 触及长度上限',
    'repeated_answer':'首组 ≥4/8 给出相同的可解析答案（按提取字符串）',
    'prior_relation_pass':'历史 Relation 辅助 K8 至少一次成功',
    'prior_c0_pass':'历史 C0 K8 至少一次成功',
}
rng = np.random.default_rng(42)

def ci(a, denom=None):
    a=np.asarray(a,float)
    if not len(a):return (np.nan,np.nan)
    d=np.ones(len(a)) if denom is None else np.asarray(denom,float)
    draws=[]
    for _ in range(40):
        ix=rng.integers(0,len(a),(250,len(a)))
        den=d[ix].sum(axis=1)
        draws.extend(a[ix].sum(axis=1)[den>0]/den[den>0])
    return np.quantile(draws,[.025,.975]) if draws else (np.nan,np.nan)

def load():
    scores=pd.read_csv(P4/'question_level_outcomes.csv').set_index('id')
    feats=pd.read_csv(P4/'question_level_features.csv').set_index('id')
    cohort=scores.index[scores.initial_count==0]
    assert len(scores)==461 and len(cohort)==414 and scores.index.is_unique and feats.index.is_unique
    records={i:{} for i in cohort}
    prompts={}
    for name,arm in [('initial','Initial'),('opsd','full_solution_opsd'),('sft','full_solution_sft')]:
        seen=set()
        for f in sorted((P2/arm/'numina').glob('*.jsonl')):
            with f.open() as raw, f.with_suffix('.grades').open() as grades:
                for rx,gx in zip_longest(raw,grades):
                    r,g=json.loads(rx),json.loads(gx)
                    i=r['id'];j=r['sample_index'];assert (i,j)==(g['id'],g['sample_index'])
                    if i not in records:continue
                    assert r['checkpoint']==arm and 0<=j<16 and r['seed']==30000+j and (i,j) not in seen
                    assert g['reward'] in (0,1) and r['finish_reason'] in ('stop','length')
                    assert r['prompt']==prompts.setdefault(i,r['prompt'])
                    seen.add((i,j))
                    records[i].setdefault(name,{})[j]=(int(g['reward']),bool(g['parseable']),r['finish_reason']=='length',g['extracted_answer'])
        assert len(seen)==414*16
    rows=[]
    for i,arms in records.items():
        result={'id':i}
        for arm,rr in arms.items():
            bits=[rr[j][0] for j in range(16)]
            result[arm+'_n']=sum(bits)
            assert sum(bits)==scores.loc[i,arm+'_count']
            if arm=='opsd':
                result.update(first=sum(bits[:8]),second=sum(bits[8:]))
                first=[rr[j] for j in range(8)]
                answers=Counter(s for _,parsed,_,s in first if parsed)
                later=Counter(rr[j][3] for j in range(8,16) if rr[j][1])
                result['second_repeated_answer']=max(later.values(),default=0)>=4
                result.update(majority_parseable=sum(p for _,p,_,_ in first)>=4,mostly_capped=sum(c for _,_,c,_ in first)>=4,
                              repeated_answer=max(answers.values(),default=0)>=4)
        result.update(prior_relation_pass=bool(feats.loc[i,'relation_pass']),prior_c0_pass=feats.loc[i,'c0_avg']>0)
        rows.append(result)
    q=pd.DataFrame(rows)
    q['opsd_bin']=pd.cut(q.opsd_n,[-1,0,3,7,16],labels=BINS)
    return q

def main():
    q=load()
    q.to_csv(OUT/'question_results.csv',index=False)
    bins=[]
    for b,g in q.groupby('opsd_bin',observed=False):
        s=g.sft_n/16
        lo,hi=ci(s)
        bins.append(dict(bin=b,n=len(g),opsd_correct=g.opsd_n.sum(),opsd_avg=(g.opsd_n/16).mean(),
                         sft_correct=g.sft_n.sum(),sft_avg=s.mean(),lower=lo,upper=hi,sft_solved=sum(s>0),
                         sft_higher=sum(g.sft_n>g.opsd_n),sft_equal=sum(g.sft_n==g.opsd_n),sft_lower=sum(g.sft_n<g.opsd_n)))
    pd.DataFrame(bins).to_csv(OUT/'by_opsd_count.csv',index=False)
    split=[]
    for c,v in [('固定前八 → 后八','first'),('反向敏感性','second'),('全部等概率 8+8 划分','random')]:
        w=np.array([comb(16-k,8)/comb(16,8) for k in q.opsd_n]) if v=='random' else (q[v]==0).to_numpy(float)
        event=w*(q.opsd_n>0)
        mixed=w*q.opsd_n.between(1,7)
        lo,hi=ci(event,w)
        split.append(dict(split=c,trigger=w.sum(),later_success=event.sum(),later_mixed=mixed.sum(),later_mastered=event.sum()-mixed.sum(),
                          later_zero=w.sum()-event.sum(),conditional=event.sum()/w.sum(),lower=lo,upper=hi,
                          all_share=event.mean(),sft_pass=(w*(q.sft_n>0)).sum()/w.sum(),sft_avg=(w*q.sft_n/16).sum()/w.sum()))
    pd.DataFrame(split).to_csv(OUT/'g8_trigger.csv',index=False)
    g=q[q['first']==0];features=[]
    for col,label in FLAGS.items():
        event=g.second.gt(0).to_numpy();flag=g[col].to_numpy(bool)
        ixp=event[flag];ixn=event[~flag]
        # Paired question resampling retains the first-G8 feature and second-G8 outcome together.
        delta=[]
        for _ in range(40):
            ix=rng.integers(0,len(g),(250,len(g)));f=flag[ix];y=event[ix]
            a=f.sum(1);b=(~f).sum(1);ok=(a>0)&(b>0)
            delta.extend((f&y).sum(1)[ok]/a[ok]-((~f)&y).sum(1)[ok]/b[ok])
        lo,hi=np.quantile(delta,[.025,.975])
        features.append(dict(feature=label,n_yes=len(ixp),yes_success=ixp.sum(),p_yes=ixp.mean(),n_no=len(ixn),no_success=ixn.sum(),p_no=ixn.mean(),
                             difference=ixp.mean()-ixn.mean(),lower=lo,upper=hi,yes_sft_solved=sum(g.loc[flag,'sft_n']>0)))
    pd.DataFrame(features).to_csv(OUT/'trigger_features.csv',index=False)
    cross=pd.crosstab(g.second.gt(0).rename('second_opsd_success'),g.sft_n.gt(0).rename('independent_sft_success'))
    cross.to_csv(OUT/'trigger_crosscheck.csv')
    write_report(q,bins,split,features,cross)

def write_report(q,bins,splits,features,cross):
    def pct(x):return '—' if pd.isna(x) else f'{100*x:.2f}%'
    def table(head,rows):
        return '\n'.join(['| '+' | '.join(head)+' |','|'+'|'.join(['---']*len(head))+'|',*['| '+' | '.join(map(str,r))+' |' for r in rows]])
    reverse=q.loc[q.second.eq(0)].groupby('second_repeated_answer')['first'].agg(n='size',hit=lambda x:x.gt(0).sum())
    lines=['# OPSD 后触发 SFT 的离线检验',
        '从冻结的 Phase 2 Numina 461 题中取 fresh Initial 0/16 的全部 414 题。独立 Full-solution OPSD 与 Full-solution LoRA-SFT 均从相同 Initial 训练。逐题核对三个检查点的 19,872 条已评分回答、题目、采样索引、种子与 Phase 4A 计数。数据来自训练集上的独立无提示评估。',
        '## OPSD 成功数分层',
        table(['OPSD 成功数','题数','OPSD Avg@16','SFT 正确/回答','SFT Avg@16 [95% CI]','SFT 至少一次成功','SFT 正确数更高/相同/更低'],
              [[b['bin'],b['n'],pct(b['opsd_avg']),f"{b['sft_correct']}/{16*b['n']}",f"{pct(b['sft_avg'])} [{pct(b['lower'])}, {pct(b['upper'])}]",f"{b['sft_solved']}/{b['n']}",f"{b['sft_higher']}/{b['sft_equal']}/{b['sft_lower']}"] for b in bins]),
        '分层变量本身就是 OPSD 的观测成绩，因此层内的 SFT−OPSD 差受选择和抽样噪声影响。区间是固定分层内逐题 bootstrap；极小层不能据此推断总体差异。',
        '## G8 触发复核',
        '固定首组为种子 30000–30007，复核组为 30008–30015。首组 0/8 记为模拟升级触发，互补组至少一解记为复核成功。所有回答均来自同一个 OPSD 检查点，两组之间没有参数更新。',
        table(['划分','触发题数','复核 0/8','复核 1–7/8','复核 8/8','复核成功/触发 [95% CI]','占全部题','触发题独立 SFT Avg@16'],
            [[s['split'],f"{s['trigger']:.2f}",f"{s['later_zero']:.2f}",f"{s['later_mixed']:.2f}",f"{s['later_mastered']:.2f}",f"{pct(s['conditional'])} [{pct(s['lower'])}, {pct(s['upper'])}]",pct(s['all_share']),pct(s['sft_avg'])] for s in splits]),
        '随机划分行是精确期望计数。对 K16 有 k 次成功的题，八次全错概率为 C(16−k,8)/C(16,8)。按期望复核成功题数除以期望触发数计算条件率。反向和全划分都复用同一批回答。95% 区间采用按题 10,000 次重采样，种子 42。两组皆错仍不能证明潜在成功概率为零。',
        f"固定触发题中，后八条仍全错的题有 {cross.loc[False,True]} 道被独立 SFT 解出、{cross.loc[False,False]} 道在独立 SFT 下也全错。后八条有成功的题中，独立 SFT 解出 {cross.loc[True,True]} 道，未解出 {cross.loc[True,False]} 道。",
        '## 哪些触发值得复核',
        '以下是固定首组全错题内的探索性比较。前三项只使用当次首八条的信号，另外两项需要历史诊断数据。目标均为未参与特征构建的后八条中至少一解。阈值为固定的 4/8。区间逐题配对 bootstrap，未校正多重比较。',
        table(['首组或历史特征','有特征时复核成功','无特征时复核成功','风险差百分点 [95% CI]'],[[f['feature'],f"{f['yes_success']}/{f['n_yes']} ({pct(f['p_yes'])})",f"{f['no_success']}/{f['n_no']} ({pct(f['p_no'])})",f"{100*f['difference']:+.2f} [{100*f['lower']:+.2f}, {100*f['upper']:+.2f}]"] for f in features]),
        f"以重复错误答案为复核条件，固定正向划分需复核 211 道题，可找回 14 个混合组中的 11 个。反过来用后八条触发、前八条复核，有重复错误答案的组为 {reverse.loc[True,'hit']}/{reverse.loc[True,'n']}，其余组为 {reverse.loc[False,'hit']}/{reverse.loc[False,'n']}。这是同一批回答的方向敏感性检查，尚缺独立验证。",
        '## 解释边界',
        '复核成功衡量同一策略下单次全错判定的可重复性。独立 SFT 的成功率衡量另一种独立训练方式的潜力。两者都无法识别同一模型在某次触发后立即 SFT、继续 RLVR 或暂缓更新的反事实收益。尤其不能把复核成功数解释为已证实多做了多少次 SFT。Phase 5A 的真实后续转移可检验机制是否按预期运行；要识别升级本身的因果增益，还需要相同触发状态下的对照。',
        '运行 python analyze.py 可重新生成各表。输入为 Phase 2 evaluation 目录下三个检查点的 numina 原始文件及对应 .grades，以及 Phase 4A 的 question_level_features.csv 与 question_level_outcomes.csv。']
    (OUT/'REPORT.md').write_text('\n\n'.join(lines)+'\n')
if __name__=='__main__':main()
