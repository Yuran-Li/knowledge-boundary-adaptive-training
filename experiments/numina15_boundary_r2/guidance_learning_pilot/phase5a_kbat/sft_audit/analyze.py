from paths import *
import numpy as np, ast
from scipy.stats import spearmanr
TAGS=['Initial','R1','A2','A3','B2','B3']
PAIRS=[('Initial','R1'),('R1','A2'),('A2','A3'),('R1','B2'),('B2','B3'),('A3','B3'),('R1','A3'),('R1','B3')]
def gradients():
    keys=['arm','round','batch'];steps=pd.read_csv(D/'training_step_metrics.csv')
    g=pd.read_csv(D/'gradient_diagnostics.csv')
    l=pd.read_csv(D/'loss_components.csv')
    pools=pd.read_csv(D/'retention_pool_history.csv')
    z=g.merge(l,on=keys+['objective'],validate='1:1').merge(steps,on=keys).merge(pools[keys+['sampled']],on=keys)
    z['objective_questions']=z.apply(lambda r:r[r.objective] if r.objective!='RET' else r.sampled,axis=1)
    z['clipped']=z.preclip_joint+1e-6>1;z['postclip_norm_derived']=z.preclip_joint*np.minimum(1,1/(z.preclip_joint+1e-6));z['lr']=1e-5
    z['parameter_update_norm']=np.nan
    z.to_csv(A/'gradient_scale_analysis.csv',index=False)
    ratios=[];piv=z.pivot(index=keys,columns='objective',values='weighted_gradient_l2')
    for k,m in [('SFT','RLVR'),('SFT','OPSD'),('RET','SFT')]:
        for (arm,r,b),v in (piv[k]/piv[m].replace(0,np.nan)).dropna().items():ratios.append(dict(arm=arm,round=r,batch=b,ratio=k+'/'+m,value=v))
    put('paired_ratios.csv',ratios)
    steps['clip']=(steps.grad_norm+1e-6>1);steps.groupby(keys[:2]).agg(batches=('batch','size'),clipped=('clip','sum'),clip_rate=('clip','mean'),mean_tokens=('tokens','mean'),sft_visits=('SFT','sum')).to_csv(A/'step_summary.csv')
def styles(raw,refs,q):
    metrics=[c for c in refs if c not in ('id','region')];out=[]
    def add(g,dom,cp,subset,source,nq):
        for m in metrics+['natural','eos','cap','ratio_ref_over_student']:
            if m not in g:continue
            v=g[m].dropna().astype(float)
            if len(v):
                percent=v.quantile([.1,.25,.5,.75,.9]).tolist()
                out.append(dict(domain=dom,checkpoint=cp,subset=subset,source=source,n_questions=nq,n=len(v),metric=m,mean=v.mean(),p10=percent[0],q25=percent[1],median=percent[2],q75=percent[3],p90=percent[4],iqr=percent[3]-percent[1]))
    for (dom,cp),g0 in raw[raw.domain!='Omni'].groupby(['domain','checkpoint']):
        for subset,g in [('all',g0),('correct',g0[g0.reward==1]),('correct_natural',g0[(g0.reward==1)&g0.natural])]:
            sel=refs.set_index('id').loc[g.id.unique()]
            add(g,dom,cp,subset,'student_draw',len(sel));add(sel,dom,cp,subset,'matched_reference',len(sel))
            paired=g.groupby('id')[[*metrics,'natural','cap','eos']].mean()
            paired['ratio_ref_over_student']=sel.tokens/paired.tokens
            add(paired,dom,cp,subset,'student_question_mean',len(paired))
    put('demonstration_mismatch.csv',out)
    # Features predate the evaluated improvements. Link to existing independent SFT acquisition.
    o=pd.read_csv(P4/'question_level_outcomes.csv');f=pd.read_csv(P4/'question_level_features.csv')
    n=o.merge(f[['id','reference_nll']],on='id').merge(refs[['id','tokens','region']],on='id')
    init=raw[raw.checkpoint.eq('Initial')].groupby('id').tokens.mean()
    n['ref_student_ratio']=n.tokens/n.id.map(init);n=n[n.initial_count.eq(0)].copy()
    out=[]
    for field in ['tokens','ref_student_ratio','reference_nll']:
        z=n.dropna(subset=[field]);res=spearmanr(z[field],z.sft_avg)
        for b,g in z.groupby(pd.qcut(z[field],4,duplicates='drop'),observed=True):
            out.append(dict(feature=field,bin=str(b),n=len(g),acquired=int(g.sft_pass.sum()),rate=g.sft_pass.mean(),sft_avg=g.sft_avg.mean(),rho_all=res.statistic))
    put('mismatch_acquisition.csv',out)
def behavior(raw,q):
    sel=q[q.matched & q.domain.ne('All Numina common K4')][['id','checkpoint']]
    d=raw.merge(sel,on=['id','checkpoint'],validate='m:1')
    regions={k:v for k,v in d.groupby('domain')}
    regions.update({'Omni '+k:v for k,v in regions['Omni'].groupby('region')})
    result=[];perf=[]
    for dom,g in regions.items():
        for cp,t in g.groupby('checkpoint'):
            counts=t.groupby('id').reward.agg(['sum','size']);k=int(counts['size'].iloc[0]);c=counts['sum']
            perf.append(dict(domain=dom,checkpoint=cp,K=k,n=len(counts),draws=len(t),avg=t.reward.mean(),passed=(c>0).mean(),parse=t.parse.mean(),
                conditional=t[t.parse.eq(True)].reward.mean(),cap=t.cap.mean(),length=t.tokens.mean(),correct_length=t[t.reward.eq(1)].tokens.mean(),
                wrong_length=t[t.reward.eq(0)].tokens.mean(),all_correct=(c==k).mean(),repeat_correct=(c*(c-1)).sum()/max(1,(c*(k-1)).sum())))
        for x,y in PAIRS:
            ix=['id','seed','idx'];v=g[g.checkpoint==x].set_index(ix).sort_index();w=g[g.checkpoint==y].set_index(ix).sort_index()
            assert v.index.equals(w.index)
            lost=(v.reward==1)&(w.reward==0);gain=(v.reward==0)&(w.reward==1)
            rec=dict(domain=dom,start=x,end=y,questions=v.index.get_level_values('id').nunique(),draws=len(v),stable_correct=int(((v.reward==1)&(w.reward==1)).sum()),
              stable_incorrect=int(((v.reward==0)&(w.reward==0)).sum()),wrong_to_correct=int(gain.sum()),correct_to_wrong=int(lost.sum()))
            for name,m in [('capped_parsed',w.cap&w.parse.eq(True)),('natural_parsed',w.natural&w.parse.eq(True)),('capped_unparsed',w.cap&w.parse.eq(False)),('natural_unparsed',w.natural&w.parse.eq(False))]:
                rec[name]=int((lost&m).sum())
            rec['gains_from_parsed']=int((gain&v.parse.eq(True)).sum())
            rec['gains_from_unparsed']=int((gain&v.parse.eq(False)).sum())
            rec['net_loss_parsed']=rec['capped_parsed']+rec['natural_parsed']-rec['gains_from_parsed']
            rec['net_loss_unparsed']=rec['capped_unparsed']+rec['natural_unparsed']-rec['gains_from_unparsed']
            assert sum(rec[k] for k in ['capped_parsed','natural_parsed','capped_unparsed','natural_unparsed'])==lost.sum()
            rec['lost_before_length']=v.loc[lost,'tokens'].mean();rec['lost_after_length']=w.loc[lost,'tokens'].mean()
            assert sum(rec[k] for k in ['stable_correct','stable_incorrect','correct_to_wrong','wrong_to_correct'])==len(v)
            result.append(rec)
    put('forgetting_decomposition.csv',result);put('behavior.csv',perf)
def repeated(q):
    h=pd.read_csv(D/'question_state_history.csv');hist=h.action_history.map(ast.literal_eval)
    h['first_sft_round']=hist.map(lambda a:next((i for i,k in enumerate(a,1) if k=='SFT'),None))
    h['repeat_sft_round']=hist.map(lambda a:3 if a.count('SFT')==2 else None)
    h['group']=hist.map(lambda a:'G0' if 'SFT' not in a else 'G3' if a.index('SFT')==2 else {'RLVR':'G1','SFT':'G2'}.get(a[2],'other'))
    h.to_csv(A/'exposure_membership.csv',index=False)
    nll=pd.read_csv(P4/'question_level_features.csv').set_index('id').reference_nll
    out=[]
    for (arm,group,reg),g in h.groupby(['arm','group','historical_region']):
        for dom in [reg,'All Numina common K4']:
            v=q[q.id.isin(g.id)&q.domain.eq(dom)&q.matched];by={cp:s.set_index('id').sort_index() for cp,s in v.groupby('checkpoint')}
            if not len(v):continue
            for x,y in [('R1',arm+'2'),(arm+'2',arm+'3')]:
                s=by[x];t=by[y];assert s.index.equals(t.index)
                rec=dict(arm=arm,group=group,region=reg,domain=dom,roster=len(g),n=len(t),K=int(t.k.iloc[0]),start=x,end=y)
                for field in ['avg','passed','mixed','parseable','length','cap']:
                    rec[field+'_start']=s[field].mean();rec[field+'_end']=t[field].mean();rec[field+'_change']=(t[field]-s[field]).mean()
                rec.update(unsolved=int((s.passed==0).sum()),solved=int(s.passed.sum()),new_acquired=int(((s.passed==0)&(t.passed==1)).sum()),regressed=int(((s.passed==1)&(t.passed==0)).sum()),
                       n_initial_nll=int(nll.reindex(t.index).count()),mean_initial_nll=nll.reindex(t.index).mean())
                out.append(rec)
    put('repeated_sft_analysis.csv',out)
if __name__=='__main__':
    raw=pd.read_csv(A/'draw_features.csv.gz',low_memory=False);q=pd.read_csv(D/'independent_question_metrics.csv');refs=pd.read_csv(A/'reference_features.csv')
    raw['reward']=pd.to_numeric(raw.reward.replace({'True':1,'False':0}));raw['parse']=raw['parse'].map({True:True,False:False,'True':True,'False':False})
    assert len(raw)==64800 and not raw.duplicated(['id','checkpoint','seed']).any()
    raw.groupby(['domain','region','checkpoint']).agg(questions=('id','nunique'),draws=('reward','size'),known=('reward','count')).to_csv(A/'coverage.csv')
    gradients();styles(raw,refs,q);behavior(raw,q);repeated(q)
