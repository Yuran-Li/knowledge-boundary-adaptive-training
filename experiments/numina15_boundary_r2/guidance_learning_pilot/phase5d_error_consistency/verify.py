"""Independent checks of 5D saved artifacts only. No model inference or regrading."""
from prepare import W,read,obj,dump,sha
from supplement import bitmasks,lcs
from stats5d import weights,bootstrap
import numpy as np, pandas as pd, scipy,sklearn,sys,tokenizers,numba,matplotlib,re
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score,r2_score,mean_absolute_error
from PIL import Image
import itertools
def run():
    for f in list(W.glob('*.py')):compile(f.read_text(),str(f),'exec')
    q=pd.read_csv('question_level_error_features.csv').set_index('id')
    t=pd.read_csv('rollout_reference_similarity.csv')
    assert len(q)==431 and q.index.is_unique and q.cohort2.sum()==402 and q.route.eq('OPSD').all()
    assert np.allclose(t.rouge_l_f1,2*t.lcs/(t.length+t.reference_tokens))
    assert t.groupby(['id','checkpoint']).size().eq(8).all() and len(t)==6896
    assert (t.lcs<=t[['length','reference_tokens']].min(axis=1)).all()
    rng=np.random.default_rng(42)
    for _ in range(100):
        a=rng.integers(10,size=45).tolist();b=rng.integers(10,size=38).tolist()
        d=[0]*(len(b)+1)
        for x in a:
            last=d;d=[0]
            for j,y in enumerate(b):d.append(last[j]+1 if x==y else max(d[-1],last[j+1]))
        assert d[-1]==lcs(bitmasks(a),b)
    for key in ['I','R']:
        assert np.allclose(q[key+'_similarity'],t[t.checkpoint==key].groupby('id').rouge_l_f1.mean().loc[q.index])
        assert np.allclose(q[key+'_kappa'],q[key+'_dominant'],equal_nan=True)
        assert np.allclose(q[key+'_diversity'],q[key+'_distinct']/q[key+'_n'],equal_nan=True)
    seen=set()
    for z in read(W/'clustering_records.jsonl'):
        row=q.loc[z['id']];seen.add(z['id'])
        assert all(k in ['parsed','unparseable'] for k in z['status'])
        assert len(z['draws'])==24
        a,b=[[x for x in l if x is not None] for l in (z['IR'][:8],z['IR'][8:])]
        for k,l in [('I',a),('R',b)]:
            pairs=list(itertools.combinations(l,2))
            assert (np.isnan(row[k+'_pair']) if not pairs else np.isclose(row[k+'_pair'],np.mean([i==j for i,j in pairs])))
        if a and b:
            assert np.isclose(row.persistence,np.mean([i==j for i in a for j in b]))
            assert 0<=row.jsd<=np.log(2)+1e-8
        else:assert np.isnan(row.persistence)
    assert seen==set(q.index)
    x=q[q.cohort2].dropna(subset=['delta_avg3'])
    assert len(x)==401 and x.persistence.notna().sum()==324 and x.delta_avg3.eq(0).sum()==341
    assert np.allclose(x.delta_avg3,(x.A3-x.C3)/8)
    h=x.dropna(subset=['persistence'])
    assert np.isclose(spearmanr(h.persistence,h.delta_avg3).statistic,.012723995760805852)
    cases=pd.read_csv('case_comparison.csv')
    for label,k in [('A same','Stable same'),('B changed','Stable switch')]:
        g=x[x.transition==k]
        for row in cases[cases['case']==label].itertuples():assert len(g)==row.n and np.isclose(g[row.metric].mean(),row.mean)
    pred=pd.read_csv('oof_predictions.csv');metrics=pd.read_csv('predictive_analysis.csv')
    foldcols=[f'fold{k}' for k in range(5)];folds={}
    for z in metrics.itertuples():
        v=pred[(pred.model==z.model)&(pred.subset==z.subset)].set_index('id').sort_index()
        assert len(v)==z.n and v.index.is_unique and np.allclose(v.target,x.loc[v.index].delta_avg3)
        assert np.allclose(v[[f'pred{k}' for k in range(5)]].mean(axis=1),v.oof)
        tag='primary' if z.subset=='supplement' else z.subset
        assert folds.setdefault(tag,v[foldcols]).equals(v[foldcols])
        assert np.allclose([spearmanr(v.target,v.oof).statistic,r2_score(v.target,v.oof),mean_absolute_error(v.target,v.oof)],[z.rho,z.r2,z.mae])
        if pd.notna(z.compared_to):
            w=metrics[(metrics.model==z.compared_to)&(metrics.subset==z.subset)].iloc[0]
            for k in ['rho','mae','r2']:assert np.isclose(getattr(z,k)-w[k],getattr(z,'d_'+k))
    assert np.allclose(pred.query('subset=="primary" and model=="M0"').oof,pred.query('model=="Baseline 0"').oof)
    k=q.dropna(subset=['I_pair']);v=k.I_pair.to_numpy();y=k.R1_pass.to_numpy();r,a=bootstrap(v,y,True)
    for j,w in enumerate(weights(len(k))[:50]):
        i=np.repeat(np.arange(len(k)),w)
        assert np.isclose(r[j],spearmanr(v[i],y[i]).statistic) and np.isclose(a[j],roc_auc_score(y[i],v[i]))
    md=(W/'PHASE5D_ERROR_CONSISTENCY_REPORT.md').read_text()
    assert '## Incremental Value Beyond Existing Error-Based Signals' in md
    assert all((W/f).exists() for f in re.findall(r'\]\(([^)]+)\)',md))
    for j in range(1,7):
        assert (W/f'figures/fig{j}.pdf').read_bytes()[:4]==b'%PDF'
        with Image.open(W/f'figures/fig{j}.png') as im:assert im.width>=1600 and im.getpixel((0,0))[:3]==(255,255,255)
    files=[f for pat in ['*.py','*.csv','*.md','*.sh','*.jsonl','figures/*','*features.json','flow.json','design.json','input_sha256.json'] for f in W.glob(pat)]
    receipt=dict(cohort1=len(q),cohort2=int(q.cohort2.sum()),primary_scored=len(x),observed_persistence=len(h),proxy_responses=len(t),inputs=len(obj(W/'input_sha256.json')),checks='passed',python=sys.version,versions={m.__name__:m.__version__ for m in [np,pd,scipy,sklearn,tokenizers,numba,matplotlib]},sha256={str(f.relative_to(W)):sha(f) for f in sorted(set(files))})
    dump(W/'verification.json',receipt);print({k:v for k,v in receipt.items() if k not in ['sha256','python','versions']})
if __name__=='__main__':run()
