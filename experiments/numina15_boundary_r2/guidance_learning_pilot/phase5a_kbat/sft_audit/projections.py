"""Compute identifiable joint projections only, never impute pairwise cosines."""
from paths import *
def main():
    rows=[]
    for (arm,b),g in pd.read_csv(A/'gradient_scale_analysis.csv').groupby(['arm','batch']):
        n=len(g);joint=g.preclip_joint.iloc[0];assert (g.preclip_joint==joint).all()
        for r in g.itertuples():
            if n==1:dot=joint**2
            elif n==2:
                other=g.loc[g.objective.ne(r.objective),'weighted_gradient_l2'].item()
                dot=(joint**2+r.weighted_gradient_l2**2-other**2)/2
            else:dot=None
            rows.append(dict(arm=arm,batch=b,objective=r.objective,n_components=n,joint_l2=joint,
                dot_joint=dot,projection_on_joint_unit=dot/joint if dot is not None else None,
                fraction_joint_squared=dot/joint**2 if dot is not None else None))
    put('identifiable_joint_projections.csv',rows)
if __name__=='__main__':main()
