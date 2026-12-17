from paths import *
import numpy as np
def main():
    files='SFT_AUDIT_REPORT.md implementation_comparison.csv loss_mask_examples.jsonl loss_normalization_tests.csv gradient_scale_analysis.csv demonstration_mismatch.csv forgetting_decomposition.csv repeated_sft_analysis.csv gpu_followup_plan.md reproduction.sh'.split()
    assert all((A/f).stat().st_size>0 for f in files)
    assert len(list((A/'figures').glob('*.pdf')))==len(list((A/'figures').glob('*.png')))==6
    for f in (A/'figures').glob('*.pdf'):assert f.read_bytes().startswith(b'%PDF')
    weights=pd.read_csv(A/'loss_normalization_tests.csv');assert len(weights)==34 and weights.grad_abs.max()<2e-6
    assert len(list(lines(A/'loss_mask_examples.jsonl')))==10 and len(pd.read_csv(A/'sample_review.csv'))==24
    beh=pd.read_csv(A/'behavior.csv');p=pd.read_csv(D/'checkpoint_performance.csv')
    merged=beh.merge(p,on=['checkpoint','domain'],suffixes=('','_old'),validate='1:1')
    assert len(merged)==len(beh)
    for k,old in [('avg','avg_old'),('passed','passed_old'),('cap','cap_old'),('length','length_old'),('parse','parseable'),('conditional','conditional_accuracy')]:
        np.testing.assert_allclose(merged[k],merged[old],atol=1e-9,rtol=1e-9)
    cov=pd.read_csv(A/'coverage.csv');assert cov.draws.sum()==64800
    q=pd.read_csv(A/'exposure_membership.csv');assert len(q)==4000 and set(q.group)=={'G0','G1','G2','G3'}
    g=pd.read_csv(A/'gradient_scale_analysis.csv');assert len(g)==len(pd.read_csv(D/'gradient_diagnostics.csv'))
    assert len(pd.read_csv(A/'implementation_comparison.csv'))==5 and len(pd.read_csv(A/'available_update_norms.csv'))==119
    print('Verified all required outputs, six figure pairs, toy gradients, roster counts and checkpoint-level behavioral parity.')
if __name__=='__main__':main()
