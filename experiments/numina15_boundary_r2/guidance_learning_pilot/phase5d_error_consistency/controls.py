"""Descriptive partial rank associations. Refit nuisance regressions in every problem bootstrap."""
import numpy as np,pandas as pd
from stats5d import ranks,weights,interval,meanstats
def partial(d,feat,y,cols):
    d=d.dropna(subset=[feat,y,*cols]);n=len(d);weights0=np.vstack([np.ones((1,n),dtype=np.int16),weights(n)])
    # Weighted midranks, weighted linear projection on all controls, intercept removed by centering.
    X=d[[feat,y,*cols]].to_numpy()
    out=[]
    for j in range(0,len(weights0),400):
        w=weights0[j:j+400]
        a=np.stack([ranks(np.unique(v,return_inverse=True)[1],w) for v in X.T],axis=-1)
        gram=a.swapaxes(1,2)@(w[:,:,None]*a)
        r=gram[:,:2,:2]-gram[:,:2,2:]@np.linalg.pinv(gram[:,2:,2:],hermitian=True)@gram[:,2:,:2]
        out.extend(r[:,0,1]/np.sqrt(np.maximum(1e-15,r[:,0,0]*r[:,1,1])))
    lo,hi=interval(np.array(out[1:]))
    return dict(n=n,feature=feat,endpoint=y,controls=' '.join(cols),rho=out[0],lo=lo,hi=hi)
def run():
    q=pd.read_csv('question_level_error_features.csv');x=q[q.cohort2]
    pre=['question_tokens','reference_tokens','I_length','I_trunc','I_parseable']
    both=pre+['R_length','R_trunc','R_parseable']
    rows=[partial(q,'I_pair','R1_avg',pre),partial(q,'I_pair','R1_pass',pre),partial(q,'I_pair','delta_avg3',pre),partial(x,'I_pair','delta_avg3',both),partial(x,'persistence','delta_avg3',both),partial(x,'persistence','delta_avg3',both+['I_pair','R_pair'])]
    pd.DataFrame(rows).to_csv('adjusted_rank.csv',index=False)
    out=[]
    for label,z in [('C1',q),('C2',x),('C2_persistence',x.dropna(subset=['persistence'])),('C2_missing',x[x.persistence.isna()])]:
        for field,suf in [('avg3','3_avg'),('avg2','2_avg'),('pass3','3_pass'),('sustained','_sustained'),('mixed3','3_mixed'),('mixed2','2_mixed')]:
            h=z.dropna(subset=['delta_'+field]);diff=h['delta_'+field]
            out.append(dict(cohort=label,endpoint=field,n=len(h),A_wins=(diff>0).sum(),C_wins=(diff<0).sum(),tied=(diff==0).sum(),both_zero=((h['A'+suf]==0)&(h['C'+suf]==0)).sum(),**meanstats(diff,'difference'),**meanstats(h['A'+suf],'A'),**meanstats(h['C'+suf],'C')))
    pd.DataFrame(out).to_csv('absolute_performance.csv',index=False)
if __name__=='__main__':run()
