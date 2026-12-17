"""Pure CPU cross-check from immutable input archives, receipts, paired question data and final exports."""
from prepare import *
import numpy as np, pandas as pd
B=C.parent/'phase5b_no_sft'
def verify_b():
    assert d.base.digest(B/'PHASE5B_NO_SFT_REPORT.md')==load(B/'completion.json')['sha']
    q=pd.read_csv(B/'independent_question_metrics.csv')
    summary=pd.read_csv(B/'summary.csv')
    for row in summary.itertuples():
        sub=q[(q.checkpoint==row.checkpoint)&q.matched]
        if row.domain.startswith('Omni '):sub=sub[(sub.domain=='Omni')&(sub.stratum==row.domain.split()[1])]
        else:sub=sub[sub.domain==row.domain]
        assert sub.id.nunique()==row.n==len(sub)
        assert np.isclose(sub.correct.mean()/row.k,row.avg)
        assert np.isclose((sub.correct>0).mean(),row.passed) and np.isclose((sub.correct==row.k).mean(),row.mastered)
    for tag in ['C2','C3']:
        jobs=sorted((B/'evaluation'/tag).glob('*/*.grades'))
        assert len(jobs)==134 and sum(len(d.read(f)) for f in jobs)==10800
    return True
def verify_c():
    ids=load(C/'probe_manifest.json')['rows']
    m=pd.read_csv(C/'counterfactual_metrics.csv')
    a=pd.read_csv(C/'autonomous_interference.csv')
    g=pd.read_csv(C/'gradient_gram_matrix.csv')
    for spec in load(C/'replay_manifest.json')['specs']:
        key=spec['key'];r=load(C/'receipts'/f'{key}.json')
        if 'skipped' in r:
            assert not (m.key==key).any()
            if key=='B253':assert not r['chain'][-1]['post_exact']
            else:assert r['diagnostic']['norm_rel_err']>.005 or load(C/'receipts'/f'{key}-first-failure.json')['norm_rel_err']>.005
            continue
        assert r['validation']['pre']==spec['pre']
        y=m[m.key==key].set_index('alpha');assert set(y.index)=={0.,.1,1.}
        assert len(a[a.key==key])==3*len(ids)
        assert set(x['id'] for x in ids).isdisjoint(set(spec['actions'])|{i for i,_ in spec['retention']})
        gram=g[g.key==key].pivot(index='left',columns='right',values='dot')
        assert np.linalg.eigvalsh(gram).min()>-max(1e-7,1e-6*gram.values.max())
        for idx,alpha in enumerate([0,.1,1]):
            correct=collections.defaultdict(list);demo=[];wrong=collections.defaultdict(list)
            for row in r['records']:
                z=row['segments']['all'];delta=z[2+idx]-z[2]
                if row['kind']=='demo':demo.append(-delta)
                else:(correct if row['kind']=='correct' else wrong)[row['id']].append(delta)
                assert z[5+idx]>-1e-6 and z[8+idx]>-1e-6
            assert len(correct)==24 and len(wrong)==13
            assert np.allclose([np.mean(demo),np.mean([np.mean(v) for v in correct.values()]),np.mean([np.mean(v)-np.mean(correct[k]) for k,v in wrong.items()])],y.loc[alpha,['G_demo','D_old','delta_M']].to_numpy(dtype=float),atol=1e-11)
    assert np.isfinite(m[['G_demo','D_old','delta_M','KL_0','KL_pre','delta_norm','norm']]).all().all()
    assert d.base.digest(C/'PHASE5C_SFT_MECHANISM_REPORT.md')==load(C/'completion.json')['sha']
    for ext in ['png','pdf']:
        files=list((C/'figures').glob('*.'+ext));assert len(files)==6 and all(f.stat().st_size>3000 for f in files)
    assert load(C/'completion.json')['n_batches']==m.key.nunique() and load(C/'completion.json')['n_branches']==len(m)
    return dict(rows=len(m),prestates=m.state.nunique(),batches=m.key.nunique())
if __name__=='__main__':
    print('Phase 5B checks:',verify_b())
    print('Phase 5C checks:',verify_c())
