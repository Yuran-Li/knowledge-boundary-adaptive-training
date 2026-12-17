"""Cached token ROUGE-L proxy; paired extension on the original five-by-five folds."""
from prepare import A,X,W,read,obj,sha
from stats5d import assoc,interval,pctmodel,weights
from controls import partial
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import pandas as pd,numpy as np,json
def bitmasks(tokens):
    m={}
    for j,x in enumerate(tokens):m[x]=m.get(x,0)|(1<<j)
    return m
def lcs(mask,seq):
    s=0
    for x in seq:
        v=mask.get(x,0)|s
        s=v&~(v-((s<<1)|1))
    return s.bit_count()
def similarity(df):
    from tokenizers import Tokenizer
    cfg=obj(X/'experiment_config.yaml');tok=Tokenizer.from_file(cfg['model']+'/tokenizer.json')
    eos=tok.token_to_id('<|im_end|>');end=tok.token_to_id('<|endoftext|>')
    z={}
    for r in read(A/'pilot_training_manifest.jsonl'):
        i=r['id']
        if i in df.index:
            ref=tok.encode(r['solution'],add_special_tokens=False).ids
            assert len(ref)==df.at[i,'reference_tokens'] and len(ref)>0
            z[i]=bitmasks(ref)
    rows=[]
    for name,files in [('I',[X/'expanded_rollouts.jsonl']),('R',sorted((A/'evaluation/R1/Zero').glob('*.jsonl')))]:
        for f in files:
            for o in read(f):
                i=o['id']
                if i not in z or o.get('condition','C0')!='C0':continue
                y=o['token_ids'];assert len(y)==o['output_tokens'] and o['seed']==2042+o['sample_index']
                strip=bool(y and y[-1] in {eos,end})
                if strip:y=y[:-1]
                n=df.at[i,'reference_tokens'];common=lcs(z[i],y)
                rows.append(dict(id=i,checkpoint=name,sample_index=o['sample_index'],seed=o['seed'],terminal_removed=strip,length=len(y),reference_tokens=n,lcs=common,rouge_l_f1=2*common/(len(y)+n)))
    t=pd.DataFrame(rows);assert len(t)==len(df)*16 and not t.duplicated(['id','checkpoint','sample_index']).any()
    assert t.groupby(['id','checkpoint']).size().eq(8).all()
    t.to_csv('rollout_reference_similarity.csv',index=False)
    return t
def run():
    df=pd.read_csv('question_level_error_features.csv').set_index('id')
    t=similarity(df)
    for k in ['I','R']:
        df[k+'_diversity']=df[k+'_distinct']/df[k+'_n'].replace(0,np.nan)
        df[k+'_kappa']=df[k+'_dominant']
        df[k+'_similarity']=t[t.checkpoint==k].groupby('id').rouge_l_f1.mean()
        assert df[k+'_similarity'].between(0,1).all()
    df.to_csv('question_level_error_features.csv')
    x=df[df.cohort2].dropna(subset=['delta_avg3']).sort_index()
    schema=obj(W/'model_features.json')
    models={'Baseline 0':schema['M0']}
    models['Baseline 1']=models['Baseline 0']+['I_diversity','R_diversity','I_kappa','R_kappa','I_pair','R_pair']
    models['Baseline 2']=models['Baseline 1']+['I_similarity','R_similarity']
    models['Proposed']=models['Baseline 2']+['persistence']
    models['Extended']=models['Proposed']+[k for k in schema['M4'] if k not in schema['M3']]
    (W/'supplement_features.json').write_text(json.dumps(models,indent=2))
    orig=pd.read_csv('oof_predictions.csv').query('subset=="primary" and model=="M0"').set_index('id').loc[x.index]
    y=x.delta_avg3.to_numpy();assert np.allclose(orig.target,y)
    fold=orig[[f'fold{k}' for k in range(5)]].to_numpy().T
    rows=[];pred=[];prev=None;last=None
    for name,cols in models.items():
        p=np.full_like(fold,np.nan,dtype=float)
        for j,f in enumerate(fold):
            for k in range(5):
                tr=f!=k;te=f==k
                pipe=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),Ridge(alpha=10.))
                pipe.fit(x.loc[tr,cols],y[tr]);p[j,te]=pipe.predict(x.loc[te,cols])
        assert np.isfinite(p).all()
        score=p.mean(axis=0)
        if prev is None:assert np.allclose(score,orig.oof,rtol=1e-10,atol=1e-12)
        m=pctmodel(score,y);rec=dict(subset='supplement',model=name,n=len(x),compared_to=last)
        for key,(pt,bs) in m.items():
            lo,hi=interval(bs);rec.update({key:pt,key+'_lo':lo,key+'_hi':hi})
            if prev:
                a,b=prev[key];l,h=interval(bs-b);rec.update({'d_'+key:pt-a,'d_'+key+'_lo':l,'d_'+key+'_hi':h})
        rows.append(rec);last=name;prev=m
        for j,i in enumerate(x.index):pred.append(dict(subset='supplement',id=i,model=name,target=y[j],oof=score[j],**{f'fold{k}':fold[k,j] for k in range(5)},**{f'pred{k}':p[k,j] for k in range(5)}))
    for name,records in [('predictive_analysis',rows),('oof_predictions',pred)]:
        f=pd.read_csv(name+'.csv');pd.concat([f[f.subset!='supplement'],pd.DataFrame(records)],ignore_index=True).to_csv(name+'.csv',index=False)
    rows=[]
    for cohort,base in [('C1',df),('C2',df[df.cohort2])]:
        for k in ['I','R']:
            for v in ['diversity','kappa','pair','similarity']:
                for target in ['delta_avg3','A3_avg','C3_avg','persistence',k+'_length','reference_tokens']:
                    if cohort=='C1' and k=='R' and v=='pair' and target in ['delta_avg3','A3_avg','C3_avg']:continue
                    z=base.dropna(subset=['delta_avg3']) if target in ['A3_avg','C3_avg','delta_avg3'] else base
                    rows.append(dict(cohort=cohort,feature=k+'_'+v,endpoint=target,**assoc(z[k+'_'+v],z[target])))
    pd.DataFrame(rows).to_csv('proxy_associations.csv',index=False)
    basic=[k for k in models['Baseline 0'] if x[k].nunique()>1]
    pd.DataFrame([partial(x,'persistence','delta_avg3',basic+add) for add in [['I_similarity','R_similarity'],models['Baseline 2'][len(models['Baseline 0']):]]]).to_csv('proxy_adjusted_rank.csv',index=False)
    cases=[x[x.transition==s] for s in ['Stable same','Stable switch']]
    assert all((g[['I_dominant','R_dominant']]>.5).all().all() and (g.min_parsed>=2).all() for g in cases)
    rng=np.random.default_rng(42);a,b=cases
    index=[rng.integers(len(g),size=(10000,len(g))) for g in cases]
    out=[]
    for key in ['A3_avg','C3_avg','delta_avg3','I_pair','R_pair','persistence','I_similarity','R_similarity']:
        samples=[g[key].to_numpy()[idx].mean(axis=1) for g,idx in zip(cases,index)]
        vals=[a[key].mean(),b[key].mean()]
        for label,v,s,n in [('A same',vals[0],samples[0],len(a)),('B changed',vals[1],samples[1],len(b)),('B minus A',vals[1]-vals[0],samples[1]-samples[0],len(a)+len(b))]:
            l,h=interval(s);out.append(dict(case=label,n=n,metric=key,mean=v,lo=l,hi=h))
    pd.DataFrame(out).to_csv('case_comparison.csv',index=False)
    print('proxy analysis complete, paired baseline validated',len(x),len(t))
if __name__=='__main__':run()
