from paths import *
import numpy as np
from omegaconf import OmegaConf
def main():
    run=OmegaConf.to_container(OmegaConf.load(E/'runs/sft_pilot/hydra/.hydra/config.yaml'),resolve=True)
    ref=OmegaConf.to_container(OmegaConf.load(E/'configs/sft_pilot.yaml'),resolve=True)
    assert run==ref
    kl=OmegaConf.to_container(OmegaConf.load(E/'sft_kl_0p1/formal/resolved.yaml'),resolve=True)
    for k in ['optim','model','data']:assert kl[k]==run[k]
    q=pd.read_csv(D/'independent_question_metrics.csv')
    h=pd.read_csv(A/'exposure_membership.csv')
    out=[];rng=np.random.default_rng(42)
    for (arm,gr),hh in h.groupby(['arm','group']):
        for dom in ['All Numina common K4','Zero','Mixed','All-correct']:
            z=q[q.domain.eq(dom)&q.matched&q.id.isin(hh.id)].pivot(index='id',columns='checkpoint',values='avg')
            if not len(z):continue
            vals=np.c_[z[arm+'2']-z.R1,z[arm+'3']-z[arm+'2']]
            vals=np.c_[vals,vals[:,1]-vals[:,0]]
            draws=np.concatenate([vals[rng.integers(len(z),size=(100,len(z)))].mean(1) for _ in range(100)])
            for j,k in enumerate(['R2-R1','R3-R2','second_minus_first_gain']):
                lo,hi=np.quantile(draws[:,j],[.025,.975]);out.append(dict(arm=arm,group=gr,domain=dom,contrast=k,n=len(z),delta=vals[:,j].mean(),lo=lo,hi=hi))
    put('exposure_contrasts.csv',out)
    notes=[
    'Ellipse solution derives the fixed point and maximum; escaped subscripts and typesetting noise.',
    'Question contains a translation instruction repeated in student output. OCR damages the O/0 sign and the printed 24; final count of 10 is legible.',
    'Combinatorial reference gives the final binomial square; ordering of the selected corners is described informally.',
    'Equal-angle derivation explicitly subtracts 300 degrees and divides by five; readable complete example.',
    'Refers to a Diagram section and ends with an author signature. Calculation survives without the signature.',
    'Algebra jumps from xy=1 or 3 to discarding 3; the real-root discriminant condition is implicit.',
    'Contest item number and stray system macro appear in the reference. Several inequalities compressed.',
    'Only an Answer line is provided. No sample-space argument; autonomous correct response gives a derivation.',
    'Answer first, followed by algebra for the complex-number identity; textbook numbering.',
    'Verified invalid intermediate algebra: step 8 does not follow from step 7; a small-boundary approximation does not establish the final exact 1025. Gold agreement alone cannot validate the argument.',
    'Dense functional-equation proof with a final instruction about assumptions. Sampled Initial completion was not graded correct.',
    'Leading answer has a split decimal (“8. $75…”); intact final inequality appears again.',
    'Verified malformed enumeration: last listed cut has nine entries summing to 147, although ten pieces totaling 150 are required. The stated maximum is a separate claim.',
    'Short functional-equation argument includes a converse; student gives a longer elaboration.',
    'AM–GM derivation includes a square root in the printed cube-root line; cubing the preceding product calls for a cube root. Question also contains untranslated material.',
    'Modular argument and witness 36; answer appears at the beginning.',
    'Numbered units-digit calculation, explicit conclusion and a boxed answer.',
    'Multiple subparts in both responses; scalar archived gold concerns the last subpart.',
    'Reference converts parametric line to a distance problem, then gives a boxed answer.',
    'Reference works the base conversion, boxes 62 and repeats it in prose.',
    'Reference states 30% twice, once boxed; self-contained percentage calculation.',
    'Number theory derivation uses divisibility to pin down q; textbook numbering.',
    'Short substitution proof, answer before and after it, without a box.',
    'Only “Reference answer: 5”; no pile-count equations supplied. Correct student output checks the constraints.']
    ex=list(lines(A/'matched_examples.jsonl'));assert len(notes)==len(ex)==24
    put('sample_review.csv',[dict(example=r['example'],id=r['id'],region=r['region'],student_correct=r['correct'],note=note) for r,note in zip(ex,notes,strict=True)])
if __name__=='__main__':main()
