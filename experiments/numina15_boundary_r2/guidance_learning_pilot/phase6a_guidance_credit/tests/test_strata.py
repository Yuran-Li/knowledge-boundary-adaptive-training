"""CPU checks. Uses genuine sealed IDs/C2 actions, synthetic D2 and evaluation data only in memory."""
import json
import numpy as np
import pandas as pd
import analysis6 as a
from reporting import strata as st


def run():
    labels,control=st.verify()
    assert sum(labels[i]=='P' for i in control)==15 and len(control)==99
    records=[]
    for i,g in labels.items():
        p=g=='P'
        row=dict(id=i,stratum=g,scope='Primary',k=8,C2_trigger=i in control,
                 D2_trigger=p,C2_nonconstant=False,D2_nonconstant=p and i in control)
        for arm,s in [('C2',0 if p else 4),('D2',2 if p else 0)]:
            result=a.group([dict(sample_index=j,seed=j,reward=int(j<s),parseable=True) for j in range(8)],8)
            row.update({arm+'_'+k:v for k,v in result.items()})
        records.append(row)
    t=pd.DataFrame(records)
    old=a.aggregate(t)
    summary,contrast=st.compute(t,a.aggregate,a.paired)
    pd.testing.assert_series_equal(summary.loc['Primary',old.columns],old.loc['Primary'])
    assert summary.at['P','D2_nonconstant_n']==15 and summary.at['R','D2_nonconstant_n']==0
    assert np.isclose(summary.at['P','D2_nonconstant_pct'],100*15/402)
    assert summary.at['R','C2_mixed_pct']==50
    for m,value in [('avg',75),('passed',200),('repeat',100*14/56)]:
        for k in ['difference_pp','lo_pp','hi_pp']:
            assert np.isclose(contrast.at[m,k],value)
    assert '75.00' in '\n'.join(st.section(summary,contrast))
    # Missing evaluation draws never remove an ID from training totals.
    j=t.index[t.stratum=='P'][0]
    t.loc[j,['D2_correct','D2_avg','D2_passed','D2_repeat']]=np.nan
    t.loc[j,['D2_graded','D2_unknown']]=[7,1]
    t.loc[t.index[t.stratum=='R'][0],'D2_avg']=1
    z,c=st.compute(t,a.aggregate,a.paired)
    assert z.at['P','avg_paired_n']==401 and z.at['P','C2_n']==402
    assert z.at['P','D2_mixed_n']==402 and c.at['mixed','P_paired_n']==402
    assert c.at['avg','P_paired_n']==401 and c.at['avg','R_paired_n']==168
    assert c.at['avg','lo_pp']<c.at['avg','difference_pp']<c.at['avg','hi_pp']
    pd.testing.assert_frame_equal(c,st.compute(t,a.aggregate,a.paired)[1])
    assert all(st.sha(st.ROOT/file)==digest for file,digest in json.loads((st.ROOT/'frozen_code.json').read_text()).items())
    print('PASS: sealed IDs, Diagnostic match, C2 G8, primary invariance, coverage, paired contrasts, missingness, deterministic bootstrap, frozen code hashes')


if __name__=='__main__':
    run()
