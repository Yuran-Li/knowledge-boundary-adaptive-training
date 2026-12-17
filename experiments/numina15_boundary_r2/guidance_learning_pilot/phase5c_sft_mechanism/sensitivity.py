"""Descriptive paired sensitivity. Preserve shared states and crossed, repeated probes."""
import numpy as np
import pandas as pd
def resample(m,qr,mp):
    rng=np.random.default_rng(52026)
    order=m[m.alpha==1].sort_values('key').set_index('key').state
    cluster=pd.get_dummies(order,dtype=float).to_numpy()
    n=cluster.shape[1]
    w=rng.multinomial(n,np.full(n,1/n),size=10000)@cluster.T
    w=w/w.sum(axis=1,keepdims=True)
    rows=[]
    def summarize(name,point,boot):
        for k,mu,y in [('0.1-0',point[0],boot[:,0]),('1-0',point[1],boot[:,1]),('0.1-1',point[0]-point[1],boot[:,0]-boot[:,1])]:
            lo,hi=np.quantile(y,[.025,.975])
            rows.append(dict(metric=name,contrast=k,mean=mu,p025=lo,p975=hi,n_states=n,n_batches=len(order)))
    for k in ['G_demo','delta_norm','KL_0']:
        v=m.pivot(index='key',columns='alpha',values=k).loc[order.index,[.1,1]].to_numpy()
        summarize(k,v.mean(axis=0),w@v)
    for name,df,k in [('D_old',qr,'delta'),('delta_M',mp,'change_vs_0')]:
        ids=df[['domain','id']].drop_duplicates().sort_values(['domain','id'])
        weights=np.concatenate([rng.multinomial(len(z),np.full(len(z),1/len(z)),size=len(w)) for _,z in ids.groupby('domain')],axis=1)/len(ids)
        vals=np.stack([df[df.alpha==a].pivot(index='key',columns='id',values=k).loc[order.index,ids.id].to_numpy() for a in [.1,1]])
        assert np.isfinite(vals).all()
        summarize(name,vals.mean(axis=(1,2)),np.stack([((w@v)*weights).sum(axis=1) for v in vals],axis=1))
    return pd.DataFrame(rows)
