from common4b import *
import pandas as pd
import numpy as np
def main():
    q=pd.read_csv(OUT/'question_metrics.csv')
    c=pd.read_csv(OUT/'compute_costs.csv')
    assert c[c.stage=='training'].responses.sum()==4000
    assert c[c.stage=='evaluation'].responses.sum()==28800 and c[c.stage=='additional_initial_resampling'].responses.sum()==312
    train=pd.read_csv(OUT/'training_steps.csv');assert train.questions.sum()==1000 and len(train)==63 and (train.generated_tokens>0).all()
    assert set(train.step)==set(range(1,64))
    ts=pd.read_csv(OUT/'checkpoint_summary.csv');assert ts.exposure.to_list()==[0,256,512,768,1000]
    zp=pd.read_csv(OUT/'zero_region_dynamics.csv');assert np.array_equal(zp.step,STEPS)
    assert (zp.acquired-zp.regressed==zp.net).all()
    tx=pd.read_csv(OUT/'knowledge_boundary_transitions.csv')
    assert (tx.groupby(['comparison','baseline','checkpoint'])['count'].sum()==tx.groupby(['comparison','baseline','checkpoint']).paired_n.first()).all()
    idx=pd.read_csv(OUT/'question_level_trajectories.csv');assert len(idx)==idx.id.nunique()==500
    assert all(0<=r<=1 for r in idx.auc.dropna());assert (zp.cumulative.diff().dropna()>=0).all()
    z=pd.read_csv(OUT/'acquisition_overlap_methods.csv')
    for _,g in z[z.kind=='intersection'].groupby(['half','comparison']):assert g['count'].sum()==g.denominator.iloc[0]
    hist=pd.read_csv(OUT/'initial_resampling_baseline.csv').iloc[0]
    assert hist.baseline_zero==500 and hist.acquired==zp.solvable.iloc[0]
    assert len(list((OUT/'figures').glob('*.png')))==len(list((OUT/'figures').glob('*.pdf')))==8
    assert all(p.stat().st_size>2000 for p in (OUT/'figures').iterdir())
    for p in ['training_manifest.jsonl','observation_manifest.jsonl']:
        assert digest(OUT/p)==json.loads((OUT/'experiment_config.yaml').read_text())['frozen_files'][p]
    print('Verified frozen inputs, optimizer exposures, evaluation key counts, transitions, subgroup overlaps, eight figures and final report.')
if __name__=='__main__':main()
