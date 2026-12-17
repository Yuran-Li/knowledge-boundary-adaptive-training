"""Whole-question bootstrap with exact tied midranks recomputed in each resample."""
from features import *
from scipy.stats import spearmanr
B=10000
def limits(v):
    v=np.asarray(v);v=v[np.isfinite(v)]
    return np.quantile(v,[.025,.975]) if len(v) else [np.nan,np.nan]
def weighted_ranks(x,w):
    order=np.argsort(x,kind='stable');xs=x[order];starts=np.r_[0,np.where(xs[1:]!=xs[:-1])[0]+1]
    counts=np.add.reduceat(w[:,order],starts,axis=1)
    mid=np.cumsum(counts,axis=1)-counts/2
    bins=np.cumsum(np.r_[0,xs[1:]!=xs[:-1]])
    return mid[:,bins][:,np.argsort(order)]
def calculate(d,feature):
    z=d.dropna(subset=[feature]);x=z[feature].to_numpy();n=len(z)
    targets=CONT+BINARY;result=[]
    vals={y:[] for y in targets}
    if n and len(set(x))>1:
        rng=np.random.default_rng(42)
        for i in range(0,B+1,250):
            size=min(250,B+1-i)
            w=rng.multinomial(n,np.ones(n)/n,size=size)
            if i==0:w[0]=1
            rx=weighted_ranks(x,w)-n/2
            w_rx=w*rx;std_x=np.sum(w_rx*rx,axis=1)
            for y in targets:
                v=z[y].to_numpy(dtype=float)
                with np.errstate(divide='ignore',invalid='ignore'):
                    if y in CONT:
                        ry=weighted_ranks(v,w)-n/2
                        a=np.sum(w_rx*ry,axis=1)/np.sqrt(std_x*np.sum(w*ry*ry,axis=1))
                    else:
                        pos=w@v
                        a=.5+(w_rx@v)/(pos*(n-pos))
                vals[y].extend(a)
    for y in targets:
        a=vals[y];lo,hi=limits(a[1:])
        result.append(dict(feature=feature,outcome=y,metric='spearman' if y in CONT else 'auroc',n=n,missing=len(d)-n,
                           positives=int(z[y].sum()) if y in BINARY else np.nan,value=a[0] if a else (.5 if n and y in BINARY and z[y].nunique()>1 else np.nan),
                           lower95=lo,upper95=hi,valid_boot=sum(np.isfinite(a[1:]))))
    return result

def bins(s):
    z=s.dropna()
    if z.empty:return pd.Series(dtype=int)
    counts=z.value_counts().sort_index()
    if len(counts)<=4:
        return z.map(dict(zip(counts.index,range(1,len(counts)+1))))
    # Place boundaries nearest the 25%, 50%, 75% cumulative counts; require nonempty bins.
    c=counts.cumsum().values[:-1];cuts=sorted(set(np.argmin(abs(c-len(z)*f)) for f in [.25,.5,.75]))
    return pd.Series(np.searchsorted(counts.index.to_numpy()[cuts],z,side='left')+1,index=z.index)

def strata(d,feature):
    records=[];x=d[feature]
    b=bins(x)
    for num in sorted(b.unique()):
        g=d.loc[b[b==num].index]
        values=['initial_avg','opsd_avg','sft_avg',*CONT,*BINARY,'opsd_fixed_mixed','sft_fixed_mixed']
        arr=g[values].to_numpy();n=len(g)
        w=np.random.default_rng(42).multinomial(n,np.ones(n)/n,size=B)
        means=w@arr/n;lo,hi=np.quantile(means,[.025,.975],axis=0)
        rec=dict(feature=feature,bin=num,n=n,missing=x.isna().sum(),mean_feature=g[feature].mean(),minimum=g[feature].min(),maximum=g[feature].max())
        for j,k in enumerate(values):rec.update({k:arr[:,j].mean(),k+'_lo':lo[j],k+'_hi':hi[j]})
        records.append(rec)
    return records

def run(df,cols,dest):
    aa=[];ss=[];dist=[]
    for label,d in cohorts(df).items():
        for feat in cols:
            aa.extend(dict(cohort=label,**r) for r in calculate(d,feat))
            ss.extend(dict(cohort=label,**r) for r in strata(d,feat))
            if label.startswith('primary'):
                for group,g in d.groupby('acquisition_class'):
                    v=g[feat].dropna()
                    dist.append(dict(cohort=label,category=group,feature=feat,n=len(v),missing=len(g)-len(v),mean=v.mean(),median=v.median(),q25=v.quantile(.25),q75=v.quantile(.75)))
    for name,rs in [('feature_associations',aa),('feature_stratified_results',ss),('feature_distributions',dist)]:
        pd.DataFrame(rs).to_csv(dest/(name+'.csv'),index=False)
