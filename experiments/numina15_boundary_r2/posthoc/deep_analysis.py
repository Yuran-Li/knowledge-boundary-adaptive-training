"""CPU-only summaries of frozen post-training artifacts. Run from any directory."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
EXP=OUT.parent
ROOT=EXP.parents[1]
RESULT=EXP/'results'
TEST=ROOT/'results/section1_omni_math_test_confirmation_v1/k32_v1'
MODELS=['Initial','sft','rlvr']
STATES=['A','B','C','D','E','S-only','U']
SEED=20261210

def rows(p):
    with p.open() as f:
        yield from map(json.loads,f)

def csv(name):return pd.read_csv(RESULT/(name+'.csv'))
def save(d,name):d.to_csv(OUT/(name+'.csv'),index=False)
def digest(text):return hashlib.sha256(text.encode()).hexdigest()

def terminal_integer(t):
    # Single, explicitly introduced integer at the very end. Never use a last-number fallback.
    tail=t[-400:].strip()
    m=re.search(r'(?:\b(?:final\s+)?answer\s*(?:is\b|=|:)|\banswer\s+equals\b)\s*[*: ]*(?:\$+|\\\(|\\\[)?\s*([+-]?\d+)\s*(?:\$+|\\\)|\\\])?[.*\s]*\Z',tail,re.I)
    return int(m[1]) if m else None

def read_draws():
    sys.path.insert(0,str(ROOT))
    from src.recovery_matrix.math_regrade import load_regrade_golds
    gold=load_regrade_golds()
    hist=csv('independent_pairs').set_index('problem_id')
    grades={(r['problem_id'],r['sample_index']):r for p in (TEST/'graded').glob('*.jsonl') for r in rows(p)}
    records=[]
    paths={'Initial':sorted((TEST/'raw').glob('*.jsonl')),**{m:sorted((EXP/'evaluation'/m/'k32').glob('[0-9]*.jsonl')) for m in MODELS[1:]}}
    for model,files in paths.items():
        for f in files:
            for r in rows(f):
                q=r['problem_id'];j=r['sample_index']
                if hist.at[q,'split']!='Test':continue
                g=grades[q,j] if model=='Initial' else r
                t=r['raw_generation']
                assert digest(t)==g['output_sha256'] and g['prompt_sha256']==r['prompt_sha256'] and g['seed']==42+j
                b=g['grading_details']; parsed=b['pred_parsed'];correct=g['is_correct']
                explicit=terminal_integer(t) if not parsed else None
                ref=gold[q].strip()
                literal=(explicit is not None and re.fullmatch(r'[+-]?\d+',ref) is not None and explicit==int(ref))
                records.append(dict(model=model,id=q,j=j,stratum=hist.at[q,'initial_stratum'],tokens=r['output_tokens'],
                    finish=r['finish_reason'],status=g['grading_status'],extract=b['extraction_status'],span=b['answer_span'] is not None,
                    parsed=parsed,correct=correct,box=t.count(r'\boxed'),explicit_integer=explicit is not None,
                    extra=correct is False and literal,source=str(f.relative_to(EXP) if f.is_relative_to(EXP) else f.relative_to(ROOT)),
                    tail=t[-320:]))
    df=pd.DataFrame(records)
    assert len(df)==28800 and not df.duplicated(['model','id','j']).any()
    assert set(df.finish)=={'stop','length'}
    return df

def diagnostics(df):
    tab=[];inc=[]
    for (m,),g in df.groupby(['model']):
        for label,h in [('all',g),('gradeable',g.dropna(subset=['correct']))]:
            k=h[h.parsed]; stop=h[h.finish=='stop']
            tab.append(dict(model=m,population=label,n=len(h),mean=h.tokens.mean(),p10=h.tokens.quantile(.1),p25=h.tokens.quantile(.25),
                median=h.tokens.median(),p75=h.tokens.quantile(.75),p90=h.tokens.quantile(.9),stop=len(stop),cap=len(h)-len(stop),
                any_box=(h.box>0).sum(),multiple=(h.box>1).sum(),span=h.span.sum(),parsed=len(k),correct=h.correct.eq(True).sum(),
                correct_if_parsed=k.correct.eq(True).sum()/len(k),stopped_unparsed=(~stop.parsed).sum(),extra=h.extra.sum()))
        h=g.dropna(subset=['correct']).copy()
        assert (~h.parsed & h.correct.eq(True)).sum()==0
        for s,k in h.groupby('stratum'):
            inc.append(dict(model=m,stratum=s,questions=k.id.nunique(),n=len(k),parsed=k.parsed.mean(),
                accuracy=k.correct.astype(float).mean(),conditional=k[k.parsed].correct.astype(float).mean(),median=k.tokens.median(),cap=(k.finish=='length').mean()))
    save(pd.DataFrame(tab),'response_diagnostics');save(pd.DataFrame(inc),'test_regions')
    save(df.groupby(['model','status','finish']).size().reset_index(name='draws'),'grading_outcomes')
    # Exact symmetric decomposition of the product of parsing coverage and conditional accuracy.
    wide=df.dropna(subset=['correct']).groupby(['id','model']).agg(p=('parsed','sum'),c=('correct','sum')).unstack('model')
    ids=np.arange(len(wide)); boot=np.random.default_rng(SEED).choice(ids,(5000,len(ids)),replace=True)
    idx=np.vstack((ids,boot));parts=[]
    for m in MODELS[1:]:
        def rates(method):
            p=wide['p'][method].to_numpy(float)[idx].sum(axis=1); c=wide['c'][method].to_numpy(float)[idx].sum(axis=1)
            return p/(len(ids)*32),c/p
        p0,c0=rates('Initial');p1,c1=rates(m)
        for key,a in [('parsing coverage',(p1-p0)*(c1+c0)/2),('conditional correctness',(c1-c0)*(p1+p0)/2),('total',p1*c1-p0*c0)]:
            parts.append(dict(model=m,term=key,pp=100*a[0],lo=100*np.quantile(a[1:],.025),hi=100*np.quantile(a[1:],.975)))
    save(pd.DataFrame(parts),'accuracy_decomposition')
    fig,axes=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    for m,color in zip(MODELS,['#495968','#bc6136','#147c78']):
        g=df[df.model==m];x=np.sort(g.tokens)
        axes[0].plot(x,100*np.arange(1,len(x)+1)/len(x),label=m.upper() if m!='Initial' else m,color=color)
        t=g.dropna(subset=['correct']);i=MODELS.index(m)
        axes[1].bar(i-.18,100*t.parsed.mean(),.36,color=color);axes[1].bar(i+.18,100*t[t.parsed].correct.astype(float).mean(),.36,color=color,alpha=.52,hatch='//')
    axes[0].set(xlabel='Generated tokens',ylabel='Cumulative draws (%)',title='All 300 Test questions');axes[0].legend()
    axes[1].set(xticks=range(3),xticklabels=['Initial','SFT','RLVR'],ylabel='Percent',ylim=(0,100),title='256 gradeable Test questions')
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color='gray',label='Parsed / all'),Patch(facecolor='lightgray',hatch='//',label='Correct / parsed')],fontsize=8)
    fig.savefig(OUT/'response_diagnostics.png',dpi=170);plt.close(fig)

def matrix(values,states,source,label):
    out=[]
    for (arm,split),g in values:
        for i in states:
            sub=g[g[source]==i]
            for j in states:
                n=(sub['post']==j).sum()
                out.append(dict(arm=arm,split=split,initial=i,post=j,count=n,den=len(sub),pct=100*n/len(sub) if len(sub) else np.nan))
    save(pd.DataFrame(out),label)

def transitions():
    z=csv('fixed_panel_questions').query('panel=="zero"')
    q=z.pivot(index=['split','problem_id'],columns='model',values='state').reset_index()
    groups=[]
    for m in MODELS[1:]:
        for s in ['Val','Test','Val+Test']:
            d=q if s=='Val+Test' else q[q.split==s]
            groups.append(((m,s),d.assign(post=d[m])))
    matrix(groups,STATES,'Initial','fixed_matrices')
    t=csv('independent_questions');groups=[]
    for m in MODELS[1:]:
        d=t[t.model==m].rename(columns={'initial_stratum':'historical','profile':'post'})
        for s in ['Train','Val','Test','All']:
            groups.append(((m,s),d if s=='All' else d[d.split==s]))
    matrix(groups,['zero','partial','high','unknown'],'historical','solvability_matrices')
    f=csv('fixed_error_panel'); rel=q[q.rlvr=='D'].copy()
    records=[]
    for r in rel.itertuples():
        subset=f[(f.problem_id==r.problem_id)&(f.panel=='zero')]
        a=subset[subset.model=='Initial'].set_index('error_id')
        b=subset[subset.model=='rlvr'].set_index('error_id')
        assert (b[['independent','C1','revise0','revise1','C2']]==0).all().all()
        for eid,v in b.iterrows():
            records.append(dict(split=r.split,id=r.problem_id,initial_state=r.Initial,error_id=eid,disclosure=v.disclosure_label,
                 initial_r1=a.at[eid,'R1_frequency'],initial_r2=a.at[eid,'R2_frequency'],rlvr_r1=v.R1_frequency,rlvr_r2=v.R2_frequency,
                 strategy1=v.S1_frequency,strategy2=v.S2_frequency))
    e=pd.DataFrame(records);save(e,'relation_errors')
    summary=[]
    for pid,g in e.groupby('id'):
        clear=g.disclosure.eq('not_flagged')
        a=(g.initial_r1+g.initial_r2)>0;b=(g.rlvr_r1+g.rlvr_r2)>0
        summary.append(dict(id=pid,split=g.split.iloc[0],initial_state=g.initial_state.iloc[0],rlvr_relation_hits=int(4*(g.rlvr_r1+g.rlvr_r2).sum()),
          rlvr_strategy_hits=int(4*(g.strategy1+g.strategy2).sum()),same_hint=(a&b).any(),same_clear_hint=(a&b&clear).any(),
          clear_repeat_same_error=(clear&(g.rlvr_r1>0)&(g.rlvr_r2>0)).any(),
          both_models_repeat_same_clear_hint=(clear&(g.rlvr_r1>0)&(g.rlvr_r2>0)&(g.initial_r1>0)&(g.initial_r2>0)).any()))
    save(pd.DataFrame(summary),'persistent_relations')

def relationships():
    r=csv('initial_recoverability_vs_gain')
    out=[]
    for s,g in [('Val+Test',r),*list(r.groupby('split'))]:
        g=g.reset_index(drop=True);n=len(g)
        rng=np.random.default_rng(SEED)
        idx=np.column_stack([rng.choice(v.index,(5000,len(v)),replace=True) for _,v in g.groupby('split')])
        x=g.R1_frequency.to_numpy()
        for m in MODELS[1:]:
            y=g[m+'_fresh_delta'].to_numpy()
            def measure(x,y):
                a=x-x.mean(axis=-1,keepdims=True);b=y-y.mean(axis=-1,keepdims=True)
                with np.errstate(divide='ignore',invalid='ignore'):
                    slope=(a*b).sum(axis=-1)/(a*a).sum(axis=-1); cor=(a*b).sum(axis=-1)/np.sqrt((a*a).sum(axis=-1)*(b*b).sum(axis=-1))
                return slope,cor
            for k,v,bs in zip(['OLS slope','Pearson r'],measure(x,y),measure(x[idx],y[idx])):
                z=bs[np.isfinite(bs)];out.append(dict(split=s,model=m,metric=k,n=n,estimate=v,lo=np.quantile(z,.025),hi=np.quantile(z,.975),valid_resamples=len(z)))
    save(pd.DataFrame(out),'continuous_gain')
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.5),layout='constrained',sharey=True)
    for ax,m in zip(axes,MODELS[1:]):
        pts=r.groupby(['R1_frequency',m+'_fresh_delta']).size().reset_index(name='n')
        ax.scatter(100*pts.R1_frequency,100*pts[m+'_fresh_delta'],s=16+11*pts.n,alpha=.55,color='#235d77')
        ax.axhline(0,color='gray',lw=.6);ax.set(xlabel='Initial relation success (%)',title=m.upper())
    axes[0].set_ylabel('Independent gain vs fresh Initial (pp)')
    fig.savefig(OUT/'recoverability_gain.png',dpi=170);plt.close(fig)

def sensitivity(df):
    from concurrent.futures import ThreadPoolExecutor
    from src.recovery_matrix.math_regrade import load_regrade_golds,ANSWER_TYPES
    from src.graders.math_grade import grade_math_batch
    gold=load_regrade_golds()
    config=json.loads((TEST/'runtime_config.json').read_text())['grader_config']
    wanted=df[df.correct.eq(False)&~df.parsed&df.finish.eq('stop')&df.box.eq(0)].copy()
    def candidate(t):
        plain=terminal_integer(t)
        if plain is not None:return str(plain)
        # Requires a single short terminal math span, separated from any earlier spans.
        patterns=[r'\\\[([^$]{1,120}?)\\\]',r'\\\(([^$]{1,120}?)\\\)',r'\$\$([^$]{1,120}?)\$\$',r'(?<!\$)\$([^$]{1,120}?)\$']
        for pattern in patterns:
            hit=re.search(pattern+r'[\s.*]*\Z',t)
            if hit:
                span=hit[1].strip()
                if span and not re.search(r'\\[()\[\]]',span):return span
        return None
    wanted['candidate']=wanted['tail'].map(candidate)
    sub=wanted.dropna(subset=['candidate']).copy()
    keys=list(dict.fromkeys(zip(sub.id,sub.candidate)))
    def grade(chunk):
        items=[dict(gold=gold[q],prediction=t,source='answer',truncated=False,answer_type=ANSWER_TYPES.get(q)) for q,t in chunk]
        return [(key,r['is_correct'],r['grading_status']) for key,r in zip(chunk,grade_math_batch(items,config),strict=True)]
    lookup={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for block in pool.map(grade,[keys[i:i+64] for i in range(0,len(keys),64)]):
            for key,ok,status in block:lookup[key]=(ok,status)
    sub['alt_status']=[lookup[k][1] for k in zip(sub.id,sub.candidate)]
    sub['alt_correct']=[lookup[k][0] for k in zip(sub.id,sub.candidate)]
    save(sub[['model','id','j','source','candidate','alt_status','alt_correct']],'unboxed_sensitivity')

def paired_parse(df):
    d=df.dropna(subset=['correct']).pivot(index=['id','j'],columns='model',values=['parsed','correct'])
    out=[]
    for m in MODELS[1:]:
        g=d[d['parsed']['Initial'].eq(True)&d['parsed'][m].eq(True)]
        out.append(dict(model=m,n=len(g),initial_correct=g['correct']['Initial'].sum(),post_correct=g['correct'][m].sum()))
    save(pd.DataFrame(out),'matched_parse')

def relation_evidence():
    records=[]
    for split,folder in [('Test','section1_omni_math_test_confirmation_v1'),('Val','section1_qwen_validation_v1')]:
        d=ROOT/'results'/folder/'zero_formal_v1'
        hints={r['error_id']:r for r in rows(d/'blind_review_inputs.jsonl')}
        initial={(r['error_id'],r['condition'],r['rep']):r for p in sorted(d.glob('outputs_*.jsonl')) for r in rows(p) if r['condition'] in ('R1','R2')}
        panel=EXP/'evaluation/rlvr/panel'/split/'zero'
        fixed=pd.read_csv(OUT/'persistent_relations.csv')
        ids=set(fixed.id)
        for path in sorted(panel.glob('shard_*.jsonl')):
            for r in rows(path):
                if r['problem_id'] not in ids or r['condition'] not in ('R1','R2'):continue
                old=initial[r['error_id'],r['condition'],r['rep']]
                hint=hints[r['error_id']]
                assert all(r[k]==old[k] for k in ('original_sha256','prompt_sha256','hint_sha256','seed'))
                assert digest(hint['hint'])==r['hint_sha256'] and digest(hint['original'])==r['original_sha256']
                records.append(dict(split=split,id=r['problem_id'],error_id=r['error_id'],condition=r['condition'],rep=r['rep'],seed=r['seed'],
                    hint_sha256=r['hint_sha256'],prompt_sha256=r['prompt_sha256'],correct=r['is_correct'],source=str(path.relative_to(EXP))))
    assert len(records)==21*32
    save(pd.DataFrame(records),'matched_hint_receipts')

if __name__=='__main__':
    df=read_draws();diagnostics(df);transitions();relationships();paired_parse(df);relation_evidence();sensitivity(df)
    # Compact locators and output tails for reproducible paired qualitative inspection.
    picks=csv('independent_pairs').query('split=="Test" and initial_stratum!="unknown"')
    loc=[]
    for group in [picks.query('Initial==0 and sft>0'),picks.query('Initial>0 and sft==0')]:
        med=group.sft_delta.median()
        for pid in group.assign(dist=(group.sft_delta-med).abs()).sort_values(['dist','problem_id']).head(2).problem_id:
            g=df[df.id==pid];hit=g.pivot(index='j',columns='model',values='correct')
            seed=min(hit[hit.Initial!=hit.sft].index)
            loc.extend(g[g.j==seed].to_dict('records'))
    save(pd.DataFrame(loc),'paired_examples')
