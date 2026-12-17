"""Paired question bootstrap. Re-apply each budget to the ranks in each resample."""
from features import *
from associations import limits,B,weighted_ranks
def run(df,pred,dest):
    rr=[]
    for label,frame in cohorts(df).items():
        d=frame.sort_values('id').reset_index(drop=True);n=len(d)
        p=pred[(pred.cohort==label)&(pred.model=='D')&(pred.outcome=='advantage')].set_index('id').loc[d.id,'oof']
        ctrl=pred[(pred.cohort==label)&(pred.model=='A')&(pred.outcome=='advantage')].set_index('id').loc[d.id,'oof']
        tie=np.random.default_rng(219).permutation(n)
        orders={'Model D':np.lexsort((tie,-p.values)),'Controls':np.lexsort((tie,-ctrl.values)), 'Oracle':np.lexsort((tie,-d.advantage.values))}
        metrics=['avg','pass','fixed_mixed','expected_g4','expected_g8']
        a=d[['opsd_'+x for x in metrics]].to_numpy();delta=d[['sft_'+x for x in metrics]].to_numpy()-a
        rng=np.random.default_rng(153)
        w=np.vstack([np.ones((1,n),int),rng.multinomial(n,np.ones(n)/n,size=B)])
        base=w@a/n;end=w@delta/n
        for budget in [.10,.25,.5,.75,1.]:
            k=int(math.floor(n*budget+.5))
            results={'All OPSD':base,'All SFT':base+end,'Random':base+k/n*end}
            for name,order in orders.items():
                weights=w[:,order]
                selected=np.minimum(weights,np.maximum(0,k-weights.cumsum(axis=1)+weights))
                assert (selected.sum(1)==k).all()
                results[name]=base+selected@delta[order]/n
            for policy,v in results.items():
                for j,metric in enumerate(metrics):
                    rec=dict(cohort=label,n=n,budget=budget,allocated_sft=0 if policy=='All OPSD' else n if policy=='All SFT' else k,
                             policy=policy,metric=metric,estimate=v[0,j])
                    rec['lower95'],rec['upper95']=limits(v[1:,j])
                    for comp,other in results.items():
                        if comp=='Model D':continue
                        key=comp.lower().replace(' ','_')
                        diff=v[:,j]-other[:,j];rec['vs_'+key]=diff[0]
                        rec['vs_'+key+'_lo'],rec['vs_'+key+'_hi']=limits(diff[1:])
                    rr.append(rec)
    pd.DataFrame(rr).to_csv(dest/'selective_supervision_analysis.csv',index=False)

def increments(pred,dest):
    rs=[]
    for (cohort,target),g in pred.groupby(['cohort','outcome']):
        wide=g.pivot(index='id',columns='model',values='oof');y=g.drop_duplicates('id').set_index('id').loc[wide.index,'target'].to_numpy()
        n=len(y);rng=np.random.default_rng(42);keys=['A','C','D','D_without_NLL','D_without_token_entropy']
        for k in list(keys):
            if k not in wide:keys.remove(k)
        vals={k:[] for k in keys}
        for start in range(0,B+1,250):
            w=rng.multinomial(n,np.ones(n)/n,size=min(250,B+1-start))
            if start==0:w[0]=1
            for k in keys:
                v=wide[k].to_numpy()
                if target=='advantage':
                    rx=weighted_ranks(v,w)-n/2;ry=weighted_ranks(y,w)-n/2
                    value=(rx*ry*w).sum(1)/np.sqrt((w*rx**2).sum(1)*(w*ry**2).sum(1))
                else:
                    rx=weighted_ranks(v,w)-n/2;pos=w@y
                    with np.errstate(invalid='ignore',divide='ignore'):value=.5+(w*rx)@y/(pos*(n-pos))
                vals[k].extend(value)
        for k in keys:
            if k=='D':continue
            val=np.array(vals['D'])-np.array(vals[k]);lo,hi=limits(val[1:])
            rs.append(dict(cohort=cohort,outcome=target,metric='spearman' if target=='advantage' else 'auroc',contrast='D minus '+k,estimate=val[0],lower95=lo,upper95=hi))
    pd.DataFrame(rs).to_csv(dest/'predictive_increments.csv',index=False)
