"""Synthetic unit checks only, no evaluation outputs written."""
import analysis6 as a
import pandas as pd
import numpy as np
def run():
    def fake(seq):
        return a.group([dict(sample_index=j,reward=s,parseable=(None if s is None else True),seed=2030+j) for j,s in enumerate(seq)],len(seq))
    rows=[]
    for c,d in [([1]*4+[0]*4,[1]*6+[0]*2),([0]*8,[None]*1+[0]*7),([1]*8,[1]*8)]:
        x=dict(scope='toy',k=8)
        for key,values in [('C2',c),('D2',d)]:x.update({key+'_'+m:v for m,v in fake(values).items()})
        rows.append(x)
    z=a.aggregate(pd.DataFrame(rows)).loc['toy']
    assert z.C2_n==3 and z.D2_n==z.avg_paired_n==2 and z.D2_unknown_draws==1
    assert np.isclose(z.avg_delta_pp,12.5) and np.isclose(z.repeat_delta_pp,100*(30-12)/112)
    assert np.isclose(z.avg_lo_pp,0) and np.isclose(z.avg_hi_pp,25)
    assert z.passed_delta_pp==0 and z.C2_distribution=='[1, 0, 0, 0, 1, 0, 0, 0, 1]'
    print('Synthetic analysis checks passed')
if __name__=='__main__':run()
