import numpy as np,pandas as pd
from scipy.stats import rankdata,spearmanr
from sklearn.metrics import roc_auc_score
from numba import njit
from functools import lru_cache
N=10000
@lru_cache(maxsize=5)
def weights(n):
    r=np.random.default_rng(42)
    a=r.integers(n,size=(N,n),dtype=np.int32)
    b=np.zeros((N,n),dtype=np.int16)
    for j,x in enumerate(a):b[j]=np.bincount(x,minlength=n)
    return b
@njit
def ranks(c,w):
    n=len(c);g=c.max()+1;v=np.empty(g,dtype=np.float64)
    result=np.empty(w.shape,dtype=np.float64)
    for i in range(len(w)):
        v[:]=0.
        for j in range(n):v[c[j]]+=w[i,j]
        t=0.
        for j in range(g):
            cnt=v[j];v[j]=t+(cnt-n)/2;t+=cnt
        for j in range(n):result[i,j]=v[c[j]]
    return result
@njit
def rho_auc(a,b,x,y,w,binary):
    n=len(x);rho=np.full(len(w),np.nan);auc=np.full(len(w),np.nan)
    for i in range(len(w)):
        xx=yy=xy=pos=sm=0.
        for j in range(n):
            k=w[i,j];u=a[i,j];v=b[i,j];xx+=k*u*u;yy+=k*v*v;xy+=k*u*v
            if binary and y[j]==1:pos+=k;sm+=k*u
        if xx>0 and yy>0:rho[i]=xy/np.sqrt(xx*yy)
        if binary and 0<pos<n:auc[i]=.5+sm/(pos*(n-pos))
    return rho,auc
def bootstrap(x,y,binary=False):
    n=len(x);w=weights(n)
    a,b=[ranks(np.unique(v,return_inverse=True)[1],w) for v in [x,y]]
    return rho_auc(a,b,x,y,w,binary)
def interval(boot):
    vals=boot[np.isfinite(boot)]
    return list(np.quantile(vals,[.025,.975])) if len(vals) else [np.nan]*2
def assoc(x,y,binary=False):
    x=np.asarray(x,float);y=np.asarray(y,float);ok=np.isfinite(x)&np.isfinite(y);x=x[ok];y=y[ok];n=len(x)
    row=dict(n=n,rho=np.nan,rho_lo=np.nan,rho_hi=np.nan,rho_valid=0,auc=np.nan,auc_lo=np.nan,auc_hi=np.nan)
    if n<3 or np.ptp(y)==0:return row
    if np.ptp(x)>0 or binary:
        r,a=bootstrap(x,y,binary)
        if np.ptp(x)>0:row.update(rho=spearmanr(x,y).statistic,rho_lo=interval(r)[0],rho_hi=interval(r)[1],rho_valid=np.isfinite(r).sum())
        if binary:row.update(auc=roc_auc_score(y,x),auc_lo=interval(a)[0],auc_hi=interval(a)[1],auc_valid=np.isfinite(a).sum())
    return row
def meanstats(v,name):
    v=np.array(v,dtype=float);v=v[np.isfinite(v)]
    mu=lo=hi=np.nan
    if len(v):
        mu=v.mean();lo,hi=interval(weights(len(v))@v/len(v))
    return {name:mu,name+'_lo':lo,name+'_hi':hi}
def bins(x):
    return np.ceil(((x.rank(method='average')-.5)/x.count())*4).clip(1,4) if x.count() else x
def pctmodel(x,y):
    y=np.asarray(y,float);x=np.asarray(x,float);w=weights(len(y));b=bootstrap(x,y)[0]
    err=(y-x)**2;den=w@(y*y)-(w@y)**2/len(y)
    return dict(rho=(spearmanr(x,y).statistic,b),mae=(abs(y-x).mean(),w@abs(y-x)/len(y)),r2=(1-err.sum()/((y-y.mean())**2).sum(),1-(w@err)/np.where(den>0,den,np.nan)))
