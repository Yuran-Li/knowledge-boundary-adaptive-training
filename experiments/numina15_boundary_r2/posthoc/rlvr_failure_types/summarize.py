"""Summarize archived grader outcomes and descriptive text measurements."""
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
EXP=OUT.parents[1]
ARMS=['Initial K8','RLVR K4']
REGIONS=['0/8','1–7/8','8/8']
GRADES=['correct','incorrect','unparseable']
COLORS=['#18786d','#cd8845','#694c86']
CATEGORIES=['Four incorrect','Mixed incorrect/unparseable','Four unparseable']
F=pd.read_csv(OUT/'response_features.csv.gz')
F['near_cap']=F.estimated_tokens>=4080
F['repetitive']=F.repeated_tail_share>.5
F['echo_translation']=F.translation_directive & F.verbatim_prompt_excerpt
K=F[F.arm==ARMS[1]].copy()
I=F[F.arm==ARMS[0]].copy()
Q=pd.read_csv(EXP/'posthoc/rlvr_k8_k4_questions.csv').set_index('question_id')
G=Q[(Q.initial_k8==0)&(Q.k4_successes==0)].copy()
G['category']=np.select([G.unparseable==0,G.unparseable==4],[CATEGORIES[0],CATEGORIES[2]],default=CATEGORIES[1])
Z=K[K.qid.isin(G.index)].copy()
Z['category']=Z.qid.map(G.category)
assert len(Z)==1940 and len(G)==485
for q,g in K.groupby('qid'):
    r=Q.loc[q]
    assert list(g.grade)==r.k4_grades.split() and list(g.line)==list(map(int,r.k4_lines.split()))
def pct(n,d):return f'{100*n/d:.2f}%' if d else '—'
def cell(n,d):return f'{n:,} ({pct(n,d)})'
def tab(headers,rows):
    def line(xs):return '| '+' | '.join(map(str,xs))+' |'
    return '\n'.join([line(headers),line(['---']+['---:']*(len(headers)-1)),*(line(r) for r in rows)])
def summary(g):
    n=g.estimated_tokens
    return dict(n=len(g),mean=n.mean(),p10=n.quantile(.1),p25=n.quantile(.25),p50=n.median(),p75=n.quantile(.75),p90=n.quantile(.9),
                near_cap=g.near_cap.sum(),terminal_box=g.terminal_box.sum(),late_box=g.late_box.sum(),complete_last_box=(g.last_box=='complete').sum(),
                any_box=(g.box_calls>0).sum(),malformed_last_box=(~g.last_box.isin(['complete','absent'])).sum(),lexical_loop=g.repetitive.sum(),
                loop_eligible=g.repeated_tail_share.notna().sum(),echo_translation=g.echo_translation.sum())
def quant(g):
    t=g.estimated_tokens.quantile([.25,.5,.75])
    display = [format(t[q], ',.2f').rstrip('0').rstrip('.') for q in [.5, .25, .75]]
    return f'{display[0]} [{display[1]}, {display[2]}]'
def raw(r):
    with (EXP/r.file).open() as f:
        for i,s in enumerate(f,1):
            if i==r.line:return json.loads(s)
def manual():
    # Codes transcribed after reading the sampled endings. Unclear endings stay uncertain.
    # U: unfinished expression/clause/table; Q: reproduces problem/request; E: explicit closing
    # answer; A: ongoing reasoning, no unmistakable break in final clause.
    exceptions={(24,60):'Q',(8,57):'Q',(120,49):'Q',(94,2):'Q',(83,50):'E',
                (101,14):'A',(28,33):'A',(12,1):'A'}
    parsed_ends={(75,47),(111,51),(115,36),(106,46),(11,38),(106,21),(12,37),(66,16),
                 (88,36),(56,49),(92,18),(110,23),(116,49)}
    human=[]
    selections=[(reg,K[(K.region==reg)&(K.grade=='unparseable')],20,4210+j) for j,reg in enumerate(REGIONS)]
    selections.append(('all-zero groups: parsed incorrect',Z[Z.grade=='incorrect'],24,4213))
    for sample,g,n,seed in selections:
        pool=list(g.sort_values(['step','line']).itertuples())
        for r in random.Random(seed).sample(pool,n):
            key=int(r.step),r.line
            code=('E' if key in parsed_ends else 'U') if seed==4213 else exceptions.get(key,'U')
            desc={'E':'explicit closing answer','U':'unfinished expression, clause or table','A':'ongoing work; ending uncertain','Q':'problem/request reproduced'}[code]
            text=raw(r)['output']
            human.append(dict(sample=sample,step=key[0],line=r.line,qid=r.qid,grade=r.grade,seed=seed,
                              observed_ending=desc,estimated_tokens=r.estimated_tokens,excerpt=text[-305:]))
    a=pd.DataFrame(human)
    assert set(exceptions).issubset(set(zip(a.step,a.line)))
    a.to_csv(OUT/'reviewed_endings.csv',index=False)
    return a
def tables():
    levels=[];features=[]
    for arm,g in F.groupby('arm'):
        for scale,groups in [('region',[(reg,g[g.region==reg]) for reg in REGIONS]+[('Total',g)]),
                             ('exact',[(k,g[g.k8==k]) for k in range(9)])]:
            for label,x in groups:
                row=dict(arm=arm,level=scale,stratum=label,responses=len(x))
                counts=x.grade.value_counts()
                for c in GRADES:
                    row[c]=int(counts.get(c,0));row[c+'_pct']=100*row[c]/len(x)
                levels.append(row)
        for reg,x in [('Total',g),*g.groupby('region')]:
            for grade,v in [('All',x),*x.groupby('grade')]:
                features.append(dict(arm=arm,region=reg,grade=grade,**summary(v)))
    pd.DataFrame(levels).to_csv(OUT/'grade_distribution.csv',index=False)
    pd.DataFrame(features).to_csv(OUT/'length_and_text_features.csv',index=False)
    rr=[]
    for cat,g in Z.groupby('category'):
        for grade,v in [('All',g),*g.groupby('grade')]:
            rr.append(dict(category=cat,grade=grade,questions=v.qid.nunique(),**summary(v)))
    pd.DataFrame(rr).to_csv(OUT/'zero_group_lengths.csv',index=False)
    G[['step','category','incorrect','unparseable','k4_lines','k4_file']].to_csv(OUT/'zero_group_membership.csv')
def plots():
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    f,axes=plt.subplots(1,2,sharey=True,figsize=(9,3.5),layout='constrained')
    for arm,a in zip(ARMS,axes):
        ct=pd.crosstab(F[F.arm==arm].k8,F[F.arm==arm].grade,normalize='index').reindex(columns=GRADES,fill_value=0)*100
        base=np.zeros(9)
        for c,col in zip(GRADES,COLORS):
            a.bar(ct.index,ct[c],bottom=base,color=col,width=.78,label=c.capitalize());base+=ct[c].to_numpy()
        a.set(title=arm,xlabel='Original successes out of eight',xticks=range(9),ylim=(0,100))
    axes[0].set_ylabel('Within-stratum responses (%)');axes[0].legend(ncol=3,loc='lower left',bbox_to_anchor=(0,1.13),frameon=False)
    savefig(f,'grading_by_k8')
    f,axes=plt.subplots(2,3,sharex=True,sharey=True,figsize=(9.8,5.4),layout='constrained')
    for i,arm in enumerate(ARMS):
        for j,reg in enumerate(REGIONS):
            ax=axes[i,j];g=F[(F.arm==arm)&(F.region==reg)]
            for c,col in zip(GRADES,COLORS):
                p=np.sort(g[g.grade==c].estimated_tokens)
                if len(p):ax.step(np.r_[0,p],np.r_[0,np.arange(1,len(p)+1)/len(p)],where='post',lw=1.65,color=col,label=c)
            ax.grid(axis='y',alpha=.15);ax.axvline(4096,ls=':',color='.4',lw=.7)
            ax.set(xlim=(0,4250),ylim=(-.02,1.02),xticks=[0,2000,4096])
            if i==0:ax.set_title('Initial '+reg)
            if i==1:ax.set_xlabel('Retokenized response length')
            if j==0:ax.set_ylabel(arm+'\nCumulative fraction')
    from matplotlib.lines import Line2D
    axes[0,0].legend([Line2D([],[],color=c,lw=2) for c in COLORS],[c.capitalize() for c in GRADES],frameon=False,
                     ncol=3,loc='lower left',bbox_to_anchor=(0,1.18))
    savefig(f,'length_ecdf')
def savefig(f,name):
    for ext in ['png','pdf']:f.savefig(OUT/f'{name}.{ext}',dpi=200,bbox_inches='tight',facecolor='white')
    plt.close(f)
if __name__=='__main__':
    tables();manual();plots()
