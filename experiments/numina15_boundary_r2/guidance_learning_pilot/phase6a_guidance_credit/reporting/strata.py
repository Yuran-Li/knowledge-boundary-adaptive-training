"""Offline only. Freeze membership before joining arm actions or outcomes."""
from pathlib import Path
from collections import Counter, defaultdict
import csv, hashlib, io, json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import os
PREV = Path(os.environ['KBAT_HISTORY'])/'experiments/numina15_boundary_r2/guidance_learning_pilot'
C = PREV / 'phase5b_no_sft'
D = PREV / 'phase5d_error_consistency'
DIAG = PREV / 'phase6a_transition_diagnostic/questions.csv'
LABELS = ROOT / 'strata_manifest.csv'
SEAL = ROOT / 'strata_verification.json'
METRICS = ('avg', 'passed', 'repeat', 'mixed', 'nonconstant')


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def rows(file):
    with file.open(encoding='utf-8-sig') as stream:
        yield from csv.DictReader(stream)


def keyed(records):
    out = {}
    for row in records:
        assert row['id'] not in out
        out[row['id']] = row
    return out


def fixed(path, text):
    if path.exists():
        assert path.read_bytes() == text.encode(), path
    else:
        with path.open('x') as stream:
            stream.write(text)


def verify():
    roster = ROOT / 'r1_opsd.jsonl'
    seal = json.loads((ROOT/'cohort_seal.json').read_text())
    assert sha(roster) == seal['sha256']
    gate = keyed(map(json.loads, roster.read_text().splitlines()))
    assert len(gate) == 570
    assert all(q['correct']==0 and q['action']=='OPSD' and q['optimizer_update']==q['batch'] for q in gate.values())
    zero = {i for i,q in gate.items() if q['region']=='Zero'}
    assert len(zero)==447 and all(gate[i]['region']=='Mixed' for i in gate.keys()-zero)
    cohort = D/'cohort.csv'
    assert sha(cohort) == json.loads((D/'verification.json').read_text())['sha256'][cohort.name]
    c1 = keyed(rows(cohort))
    assert all(q['route']=='OPSD' and all(float(q[k])==0 for k in ['historical','initial','train_r1'])
               and int(q['batch'])==gate[i]['batch'] and int(q['update'])==gate[i]['optimizer_update'] for i,q in c1.items())
    p = {i for i,q in c1.items() if float(q['R1'])==0}
    assert len(p)==402 and p < gate.keys()
    r = gate.keys()-p
    assert len(r)==168 and not p&r and p|r==gate.keys()
    eval_file = PREV/'phase5a_kbat/independent_question_metrics.csv'
    prior = [q for q in rows(eval_file) if q['domain']=='Zero' and q['id'] in zero]
    zeros = {}
    for arm in ['Initial','R1']:
        armrows = keyed(q for q in prior if q['checkpoint']==arm)
        assert armrows.keys()==zero and all(q['k']==q['n_graded']=='8' for q in armrows.values())
        zeros[arm] = {i for i,q in armrows.items() if float(q['correct'])==0}
    assert zeros['Initial']==c1.keys() and zeros['Initial'] & zeros['R1']==p
    labels = {i:('P' if i in p else 'R') for i in sorted(gate)}
    buf = io.StringIO()
    writer = csv.writer(buf,lineterminator='\n')
    writer.writerow(['id','region','stratum'])
    for i,group in labels.items():
        writer.writerow([i,gate[i]['region'],group])
    fixed(LABELS,buf.getvalue())

    # Only after fixing membership: compare C2 G8 actions and the previous diagnostic.
    prior_c = keyed(q for q in rows(DIAG) if q['arm']=='C')
    assert prior_c.keys()==p
    actions = {}
    logs = hashlib.sha256()
    for batch in range(251,501):
        data = (C/f'formal/C/batches/{batch:04}/metrics.json').read_bytes()
        logs.update(hashlib.sha256(data).digest())
        m = json.loads(data)
        assert m['batch']==batch and m['round']==2 and len(m['visits'])==8
        for i,v in m['visits'].items():
            assert i not in actions and len(v['rewards'])==8 and set(v['rewards'])<={0,1}
            s = sum(v['rewards'])
            assert s==v['correct'] and v['action']==('RLVR' if 0<s<8 else 'OPSD' if s==0 else 'SKIP')
            if i in p:
                q = prior_c[i]
                assert q['r2_train_action']==v['action'] and int(q['r2_train_g8'])==s and int(q['r2_train_batch'])==batch
            actions[i] = v['action']
    assert len(actions)==2000 and gate.keys()<=actions.keys()
    sets = {'Primary':set(gate),'P':p,'R':r}
    counts = {g:dict(Counter(actions[i] for i in ids)) for g,ids in sets.items()}
    assert [counts[g]['RLVR'] for g in sets]==[99,15,84]
    receipt = dict(sha256={f.name:sha(f) for f in [roster,cohort,eval_file,DIAG,LABELS]},
                   C2_metrics_ordered_hashes_sha256=logs.hexdigest(),C2_actions=counts,
                   sizes={g:len(ids) for g,ids in sets.items()},R_composition={
                       'historical_Mixed':len(r-zero),'Zero_initial_pass':len(zero-zeros['Initial']),
                       'Zero_initial_zero_R1_pass':len(zeros['Initial']-p)})
    fixed(SEAL,json.dumps(receipt,sort_keys=True,indent=2)+'\n')
    return labels, {i for i in gate if actions[i]=='RLVR'}


def snapshot_c2(labels, control):
    """Show K8 only where all eight draws exist for every ID. Never extrapolate K4."""
    hashes = json.loads((ROOT/'c2_cache_sha.json').read_text())
    scores = defaultdict(dict)
    for domain in ['Zero','Mixed']:
        for file in sorted((C/'evaluation/C2'/domain).glob('*.grades')):
            assert sha(file)==hashes[str(file)]
            for line in file.read_text().splitlines():
                q=json.loads(line)
                i,j=q['id'],q['sample_index']
                if i in labels:
                    assert j not in scores[i] and q['reward'] in (None,0,1)
                    scores[i][j]=q['reward']
    assert scores.keys()==labels.keys()
    for q in rows(DIAG):
        if q['arm']=='C':
            assert [scores[q['id']][j] for j in range(8)]==json.loads(q['r2_eval_score'])
    table=[]
    for group in ['Primary','P','R']:
        ids=[i for i in labels if group=='Primary' or labels[i]==group]
        assert all(set(scores[i])==set(range(len(scores[i]))) and len(scores[i]) in (4,8) for i in ids)
        eight=[scores[i] for i in ids if len(scores[i])==8]
        s=np.array([sum(v.values()) for v in eight if None not in v.values()])
        out=dict(scope=group,n=len(ids),C2_mixed_n=len(control.intersection(ids)),C2_nonconstant_n=0,
                 K4_only=len(ids)-len(eight),K8_complete=len(s),K8_unknown_questions=len(eight)-len(s))
        if len(eight)==len(ids) and len(s):
            out.update(C2_avg_pct=100*s.mean()/8,C2_passed_pct=100*(s>0).mean(),C2_repeat_pct=100*(s*(s-1)).mean()/56)
        table.append(out)
    df=pd.DataFrame(table)
    df.to_csv(ROOT/'reporting/c2_original_cache.csv',index=False)
    print(df.to_string(index=False))


if __name__=='__main__':
    snapshot_c2(*verify())


def contrasts(parts):
    """Independent paired-question resampling within P and R, fixed stratum sizes."""
    rng = np.random.default_rng(42)
    result = []
    for metric in METRICS:
        row = dict(metric=metric, contrast='(D2-C2)_P - (D2-C2)_R')
        boot = {}
        for key in ('P','R'):
            x = parts[key]['delta_'+metric].dropna().to_numpy(dtype=float)
            assert np.isfinite(x).all()
            row[key+'_paired_n'] = len(x)
            row[key+'_delta_pp'] = x.mean()*100 if len(x) else np.nan
            # Multinomial over empirical differences is exact resampling of paired IDs.
            if len(x):
                values, counts = np.unique(x,return_counts=True)
                boot[key] = (rng.multinomial(len(x),counts/len(x),size=10000) @ values)*100/len(x)
        row['difference_pp'] = row['P_delta_pp']-row['R_delta_pp']
        row['lo_pp'],row['hi_pp'] = (np.quantile(boot['P']-boot['R'],[.025,.975])
                                     if len(boot)==2 else (np.nan,np.nan))
        result.append(row)
    return pd.DataFrame(result).set_index('metric')


def compute(primary, aggregate, paired):
    assert primary.id.is_unique and len(primary)==570 and primary.k.eq(8).all()
    assert primary.stratum.value_counts().to_dict()=={'P':402,'R':168}
    assert not (primary.D2_nonconstant & ~primary.D2_trigger).any()
    t = primary.copy()
    for arm in ['C2','D2']:
        t[arm+'_mixed'] = t[arm+'_trigger'].astype(int)
        t[arm+'_nonconstant'] = t[arm+'_nonconstant'].astype(int)
    for metric in METRICS:
        t['delta_'+metric] = t['D2_'+metric]-t['C2_'+metric]
    parts = {'Primary':t, **{g:t[t.stratum==g].assign(scope=g) for g in ('P','R')}}
    summary = aggregate(pd.concat(parts.values(),ignore_index=True))
    for key, frame in parts.items():
        for metric in ('mixed','nonconstant'):
            for arm in ('C2','D2'):
                v = frame[arm+'_'+metric]
                summary.loc[key,arm+'_'+metric+'_n'] = v.sum()
                summary.loc[key,arm+'_'+metric+'_pct'] = 100*v.mean()
            summary.loc[key,metric+'_paired_n'] = len(frame)
            for suffix,value in zip(('delta_pp','lo_pp','hi_pp'),paired(frame['delta_'+metric])):
                summary.loc[key,metric+'_'+suffix] = value
    for col in summary.filter(regex='_(mixed|nonconstant)_n$|_paired_n$'):
        summary[col] = summary[col].astype(int)
    return summary,contrasts(parts)


def section(summary, comparison):
    def entry(x,m):
        if not x[m+'_paired_n']:
            return '缺失'
        return (f'{x["C2_"+m+"_paired_pct"]:.2f} / {x["D2_"+m+"_paired_pct"]:.2f} · '
                f'{x[m+"_delta_pp"]:+.2f} [{x[m+"_lo_pp"]:+.2f}, {x[m+"_hi_pp"]:+.2f}]')
    def rate(x,m):
        return ' / '.join(f'{int(x[a+"_"+m+"_n"])} ({x[a+"_"+m+"_pct"]:.2f}%)' for a in ('C2','D2'))
    text=['','### 探索性分层 · 不参与工程判定','',
          'P 为 Phase 5D 队列 2，历史 Zero 且 fresh Initial 和 R1 独立评估均为 0/8。R 是其余 45 道历史 Zero 和 123 道历史 Mixed，不能视作原已掌握。固定分组不依赖两臂触发或评估结果。','',
          '|队列|配对/总题|Avg@8|Pass@8|重复成功|训练 Mixed|实际非恒定加权|',
          '|---|---:|---:|---:|---:|---:|---:|']
    for key,x in summary.iterrows():
        cells=[key, f'{int(x.avg_paired_n)}/{int(x.n)}', *(entry(x,m) for m in METRICS[:3]),
               rate(x,'mixed'),rate(x,'nonconstant')]
        text.append('|'+'|'.join(cells)+'|')
    labels=['Avg@8','Pass@8','重复成功']
    effects=[]
    for name,m in zip(labels,METRICS):
        x=comparison.loc[m]
        effects.append(f'{name} {x.difference_pp:+.2f} [{x.lo_pp:+.2f}, {x.hi_pp:+.2f}]' if x.P_paired_n and x.R_paired_n else name+' 缺失')
    text.extend(['','前三项为 C2 / D2（%）及配对差 [95% 区间]（百分点）。后两列为 C2 / D2 题数及占各自整队列比例，C2 未使用非恒定权重。详见 stratified_results.csv。','',
                 '**组间差（P 的 D2−C2 减 R 的 D2−C2）** 为'+'、'.join(effects)+' 个百分点。按题在两组内独立配对重抽 10,000 次，种子 42。正值表示 P 的增量较大。组间差也可能反映干预覆盖差异，不能归因于历史能力状态。',''])
    return text
