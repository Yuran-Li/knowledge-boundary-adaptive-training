"""Check final tables and freeze fingerprints of the actual inputs."""
from data import *
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
def main():
    inputs=[phase2.MANIFEST,P2/'experiment_config.yaml',P3/'learning_signal_transitions.csv',PILOT/'expanded_characterization/experiment_config.yaml',
            ROOT/'src/graders/math_grade.py',PILOT/'extract.py',PILOT.parent/'scripts/verify_worker.py']
    for f in chunks():
        inputs.append(f)
        inputs.extend(P2/'evaluation'/cp/'numina'/f.with_suffix('.grades').name for cp in ARMS.values())
    inputs+=[Path(CFG['model'])/v for v in list(CFG['model_weights'])+['config.json','tokenizer.json']]
    hashes={str(p):phase2.digest(p) for p in inputs}
    for name,h in CFG['model_weights'].items():assert hashes[str(Path(CFG['model'])/name)]==h
    assert hashes[str(phase2.MANIFEST)]==phase2.HASH
    write_json(OUT/'input_hashes.json',hashes)
    f=pd.read_csv(OUT/'question_level_features.csv');o=pd.read_csv(OUT/'question_level_outcomes.csv');d=f.merge(o)
    assert len(d)==461 and len(d.id.unique())==461 and len(d[d.initial_count==0])==414
    p=d[d.initial_count==0]
    a=pd.read_csv(OUT/'feature_associations.csv')
    for row in a[a.cohort=='primary414'].itertuples():
        g=p.dropna(subset=[row.feature]);x=g[row.feature];y=g[row.outcome]
        ref=spearmanr(x,y).statistic if row.metric=='spearman' else roc_auc_score(y,x)
        assert np.isclose(row.value,ref,equal_nan=True) and len(g)==row.n
    z=pd.read_csv(OUT/'selective_supervision_analysis.csv')
    for (_,_,m),g in z.groupby(['cohort','budget','metric']):
        assert len(g)==6 and g.estimate.between(-1e-10,1+1e-10).all()
        t=g.set_index('policy').estimate
        if m=='avg':assert t['Oracle']>=t.max()-1e-12 or t['Oracle']>=max(t['Model D'],t['Random'])-1e-12
        if g.budget.iloc[0]==1:assert all(np.isclose(t[k],t['All SFT']) for k in ['Oracle','Random','Model D'])
    pred=pd.read_csv(OUT/'out_of_fold_predictions.csv')
    assert pred.oof.notna().all()
    assert (pred.groupby(['cohort','id']).folds.nunique()==1).all()
    assert all((OUT/'figures'/f'{stem}.{ext}').stat().st_size>1000 for stem in ['01_overlap','02_acquisition_feature_distributions','03_associations','04_gain_by_bin','05_advantage_by_bin','06_budget_curves'] for ext in ['pdf','png'])
    assert (OUT/'PHASE4A_SUPERVISION_PREDICTABILITY_REPORT.md').stat().st_size>2000
    print('Verified cohort, frozen checkpoint, matched grades, association statistics, folds, allocation policies and figures.')
if __name__=='__main__':main()
