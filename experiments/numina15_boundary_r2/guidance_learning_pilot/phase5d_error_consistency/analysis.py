from features import *
from stats5d import *
from sklearn.model_selection import RepeatedKFold
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from scipy.stats import rankdata
import json
def csv(fname,rows):
    t=pd.DataFrame(rows);t.to_csv(fname+'.csv',index=False);return t
def learning(df):
    ass=[];strata=[];groups=[];counts=[]
    for cohort,x in [('C1',df),('C2',df[df.cohort2])]:
        for f in ['I_pair','R_pair','persistence','mode_retention','jsd','pair_change','entropy_change','mode_disjoint','mode_changed','I_dominant','I_entropy']:
            if cohort=='C1' and f=='R_pair':continue
            if f=='I_pair' and cohort=='C1':
                for y in ['R1_avg','R1_pass','R1_mixed']:
                    ass.append(dict(cohort=cohort,feature=f,endpoint=y,**assoc(x[f],x[y],y!='R1_avg')))
                for k,d in x.groupby(bins(x[f])):
                    rec=dict(cohort=cohort,feature=f,endpoint='R1',quartile=k,n=len(d),xmin=d[f].min(),xmax=d[f].max(),xmean=d[f].mean())
                    for y in ['R1_avg','R1_pass','R1_mixed']:rec.update(meanstats(d[y],y))
                    strata.append(rec)
            for name,field in [('avg3','3_avg'),('pass3','3_pass'),('avg2','2_avg'),('sustained','_sustained'),('mixed3','3_mixed'),('mixed2','2_mixed')]:
                y='delta_'+name;a='A'+field;c='C'+field
                dd=x.dropna(subset=[y]);d=dd.dropna(subset=[f])
                if f=='I_pair':counts.append(dict(cohort=cohort,endpoint=name,n=len(dd),**{key:int(dd[key].notna().sum()) for key in ['I_pair','R_pair','persistence','pair_change','jsd','mode_retention','relation']}))
                row=dict(cohort=cohort,feature=f,endpoint=name,**assoc(d[f],d[y]))
                for l,v in [('A',a),('C',c)]:
                    res=assoc(d[f],d[v],name not in ['avg3','avg2'])
                    row.update({l+'_'+k:r for k,r in res.items()})
                ass.append(row)
                if f not in ['I_pair','persistence','R_pair']:continue
                for k,h in d.groupby(bins(d[f])):
                    rec=dict(cohort=cohort,feature=f,endpoint=name,quartile=k,n=len(h),xmin=h[f].min(),xmax=h[f].max(),xmean=h[f].mean())
                    for l,v in [('A',a),('C',c),('delta',y)]:rec.update(meanstats(h[v],l))
                    strata.append(rec)
        for k,h in x.groupby('transition'):
            v=h.dropna(subset=['delta_avg3'])
            rec=dict(cohort=cohort,transition=k,total=len(h),n=len(v))
            for l in ['I_pair','R_pair','persistence','A3_avg','C3_avg','delta_avg3','A3_pass','C3_pass','delta_pass3']:rec.update(meanstats(v[l],l))
            groups.append(rec)
    csv('error_transition_analysis',groups);csv('learning_advantage_analysis',ass);csv('strata',strata);csv('endpoint_counts',counts)
def predict(df):
    base=['question_tokens','reference_tokens','I_length','R_length','I_parseable','R_parseable','I_trunc','R_trunc','historical','initial','train_r1','R1_avg']
    fs=[base,['I_pair'],['R_pair'],['persistence'],['mode_retention','mode_disjoint','mode_tied','jsd','pair_change','entropy_change']]
    final=[];allpred=[];schema={}
    primary=df[df.cohort2].dropna(subset=['delta_avg3'])
    for tag,z in [('primary',primary),('observed',primary.dropna(subset=['I_pair','R_pair','persistence'])),('relation',primary.dropna(subset=['relation']))]:
        z=z.sort_index();folds=list(RepeatedKFold(n_splits=5,n_repeats=5,random_state=42).split(z))
        y=z.delta_avg3.to_numpy();metrics={};spec={f'M{k}':sum(fs[:k+1],[]) for k in range(5)}
        if tag=='relation':spec.update({k+'+R':spec[k]+['relation'] for k in ['M0','M2','M3','M4']})
        for key,cols in spec.items():
            schema[key]=cols;pred=np.empty((5,len(z)));fold=np.full_like(pred,-1,dtype=int)
            for j,(train,test) in enumerate(folds):
                pipe=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),Ridge(alpha=10.))
                pipe.fit(z.iloc[train][cols],y[train]);pred[j//5,test]=pipe.predict(z.iloc[test][cols]);fold[j//5,test]=j%5
            assert (fold>=0).all()
            score=pred.mean(axis=0);metrics[key]=pctmodel(score,y)
            for j,i in enumerate(z.index):allpred.append(dict(subset=tag,id=i,model=key,target=y[j],oof=score[j],**{f'fold{k}':fold[k,j] for k in range(5)},**{f'pred{k}':pred[k,j] for k in range(5)}))
        for key,v in metrics.items():
            baseline=key[:2] if '+' in key else 'M'+str(int(key[1])-1) if key!='M0' else None
            row=dict(subset=tag,model=key,n=len(z),compared_to=baseline)
            for met,(point,b) in v.items():
                lo,hi=interval(b);row.update({met:point,met+'_lo':lo,met+'_hi':hi})
                if baseline:
                    p0,b0=metrics[baseline][met];l,h=interval(b-b0);row.update({'d_'+met:point-p0,'d_'+met+'_lo':l,'d_'+met+'_hi':h})
            final.append(row)
    csv('predictive_analysis',final);csv('oof_predictions',allpred)
    (W/'model_features.json').write_text(json.dumps(schema,indent=2))
def permutation(d,pairs):
    # Random label matching, conditional on union support, with frequencies unchanged including zero cells.
    rng=np.random.default_rng(42);draws=[];expected=[];target=[];observed=[]
    for i,x,y in pairs:
        if i not in d.index or not x or not y:continue
        u=sorted(set(x)|set(y));p=np.array([x.count(k) for k in u]);q=np.array([y.count(k) for k in u])
        sim=rng.permuted(np.tile(q,(10000,1)),axis=1)@p/(len(x)*len(y))
        draws.append(sim);expected.append(1/len(u));target.append(d.at[i,'delta_avg3']);observed.append(d.at[i,'persistence'])
    null=np.stack(draws,axis=1);expected=np.array(expected);observed=np.array(observed)
    yr=rankdata(target);yr=(yr-yr.mean())/np.linalg.norm(yr-yr.mean());rows=[]
    for name,mu in [('persistence',0),('excess',expected)]:
        r=rankdata(null-mu,axis=1);r-=r.mean(1,keepdims=True)
        dist=(r@yr)/np.linalg.norm(r,axis=1);val=assoc(observed-mu,target)
        rows.append(dict(feature=name,**val,null_mean=dist.mean(),null_p025=np.quantile(dist,.025),null_p975=np.quantile(dist,.975),p_upper=(1+sum(dist>=val['rho']))/10001,p_lower=(1+sum(dist<=val['rho']))/10001,p_two=min(1,2*(1+min(sum(dist>=val['rho']),sum(dist<=val['rho'])))/10001)))
    csv('identity_permutation',rows)
def robust(df,pairs):
    x=df[df.cohort2];d=x.dropna(subset=['delta_avg3']);rows=[]
    def add(k,v,f='persistence',y='delta_avg3',section='sensitivity'):
        rr=v.dropna(subset=[f,y])
        rows.append(dict(section=section,variant=k,feature=f,endpoint=y,**assoc(rr[f],rr[y]),**meanstats(rr[f],'feature_mean'),**meanstats(rr[y],'endpoint_mean')))
    for m in [1,2,4,6,8]:
        q=d[d.min_parsed>=m]
        for v in ['persistence','I_pair','R_pair']:add('N>='+str(m),q,v)
    for s in ['raw','equal4','natural','boxed']:
        for f in ['persistence','left_pair','right_pair']:add(s,d,s+'_'+f)
    for f in ['I_parsed','R_parsed','mean_parsed','min_parsed','I_trunc','R_trunc','mean_trunc','I_length','R_length','mean_length','I_pair','R_pair','question_tokens','reference_tokens','relation']:
        add(f,x,'persistence',f,'confounding')
    for cohort,z in [('C1',df),('C2',x)]:
        for v in ['persistence','jsd','mode_retention','pair_change','entropy_change','mode_disjoint']:
            a=z.dropna(subset=[v,'ref_'+v]).copy();a['shift']=a[v]-a['ref_'+v]
            rows.append(dict(section='reference',variant=cohort,feature=v,endpoint='IR minus HI',**assoc(a[v],a['ref_'+v]),**meanstats(a[v],'feature_mean'),**meanstats(a['ref_'+v],'reference'),**meanstats(a['shift'],'shift')))
    for v in ['ref_persistence','ref_jsd','excess','chance','I_raw_pair']:
        add(v,d,v)
    # Within-count controls on common support.
    common=d.dropna(subset=['persistence','raw_persistence','I_pair','R_pair'])
    for v in ['persistence','raw_persistence','I_pair','I_raw_pair']:add('same-support',common,v)
    for v in ['I_pair','I_raw_pair','equal4_left_pair']:
        add('H1',df,v,'R1_avg','H1')
    csv('robustness_analysis',rows);permutation(d,pairs)
if __name__=='__main__':
    df,pairs=make()
    print('features ready',len(df),flush=True)
    predict(df);print('models ready',flush=True)
    robust(df,pairs);print('sensitivity ready',flush=True)
    learning(df);print('paired estimates ready',flush=True)
