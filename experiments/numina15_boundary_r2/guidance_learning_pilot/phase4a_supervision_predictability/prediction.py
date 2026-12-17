from features import *
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.metrics import mean_absolute_error,r2_score,roc_auc_score,average_precision_score
from scipy.stats import spearmanr

def run(df,cols,dest):
    rec=[];metrics=[]
    models={'Constant':[],'A':BASIC,'B':BASIC+ANSWER,'C':BASIC+REL,'D':cols}
    if 'reference_nll' in cols:
        models['D_without_NLL']=[x for x in cols if x!='reference_nll']
        models['D_without_token_entropy']=[x for x in cols if x not in ENT]
    for label,d in cohorts(df).items():
        d=d.reset_index(drop=True);folds=list(RepeatedKFold(n_splits=5,n_repeats=5,random_state=42).split(d))
        for y in ['advantage','sft_acquired','opsd_acquired']:
            v=d[y].to_numpy();binary=y!='advantage'
            for name,fs in models.items():
                predictions=np.empty((5,len(d)));assignment=np.empty_like(predictions,dtype=int)
                for k,(train,test) in enumerate(folds):
                    if not fs:p=np.full(len(test),v[train].mean())
                    else:
                        est=LogisticRegression(C=1,max_iter=1000) if binary else Ridge(alpha=10)
                        pipe=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),est)
                        pipe.fit(d.loc[train,fs],v[train])
                        p=pipe.predict_proba(d.loc[test,fs])[:,1] if binary else pipe.predict(d.loc[test,fs])
                    predictions[k//5,test]=p;assignment[k//5,test]=k%5
                row=dict(cohort=label,model=name,outcome=y,n=len(d));scores=predictions.mean(0)
                if binary:row.update(auroc=roc_auc_score(v,scores),auprc=average_precision_score(v,scores),prevalence=v.mean())
                else:row.update(spearman=spearmanr(v,scores).statistic,mae=mean_absolute_error(v,scores),r2=r2_score(v,scores))
                metrics.append(row)
                for j,p in enumerate(scores):rec.append(dict(cohort=label,id=d.id[j],model=name,outcome=y,target=v[j],oof=p,
                       folds=' '.join(map(str,assignment[:,j])),repeat_predictions=' '.join(map(str,predictions[:,j]))))
    pred=pd.DataFrame(rec)
    pred.to_csv(dest/'out_of_fold_predictions.csv',index=False);pd.DataFrame(metrics).to_csv(dest/'predictive_analysis.csv',index=False)
    return pred
