"""Extract native optimizer, checkpoint, supervision, and rollout diagnostics without model execution."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from deep_analysis import EXP, OUT, rows, save

def main():
    config=json.loads((EXP/'configs/protocol.json').read_text()); initial=Path(config['model'])
    opt=pd.read_json(EXP/'runs/sft_pilot/step_metrics.jsonl',lines=True)
    assert opt.step.tolist()==list(range(1,126))
    cols=['train/loss','train/grad_norm','train/lr(1e-3)']
    assert np.isfinite(opt[cols].values).all()
    targets=list(rows(EXP/'manifests/training.jsonl'))
    lengths=[r['target_tokens'] for r in targets]
    ck=[]
    for arm in ('sft','rlvr'):
        for step in (63,125):
            view=EXP/f'runs/{arm}_pilot/eval_step_{step}'
            for name in ('tokenizer.json','tokenizer_config.json','generation_config.json'):
                assert (view/name).read_bytes()==(initial/name).read_bytes()
            a=list(rows(EXP/f'evaluation/{arm}_{step}/selection/grades.jsonl'))
            g=[r for r in a if r['is_correct'] is not None]
            assert len(a)==400 and len(g)==352
            ck.append(dict(model=arm,step=step,median_tokens=np.median([r['output_tokens'] for r in a]),
                stop=sum(r['finish_reason']=='stop' for r in a)/len(a),parsed=sum(r['grading_details']['pred_parsed'] for r in g)/len(g),
                accuracy=sum(r['is_correct'] for r in g)/len(g)))
    save(pd.DataFrame(ck),'checkpoint_behavior')
    gr=pd.read_csv(EXP/'runs/rlvr_pilot/training_groups.csv').set_index('id')
    for f in (EXP/'runs/rlvr_pilot/rollouts').glob('*.jsonl'):
        d=pd.DataFrame(rows(f));g=d.groupby('question_id').score
        assert (g.size()==4).all()
        assert (gr.loc[g.sum().index,'rlvr_correct']==g.sum()).all()
    result=dict(target_tokens_quantiles=dict(zip(['p10','p25','median','p75','p90'],np.quantile(lengths,[.1,.25,.5,.75,.9]).tolist())),
        supervised_targets=len(lengths),targets_boxed=sum(r'\boxed' in r['solution'] for r in targets),
        native_sft={c:dict(first=opt[c].iloc[0],median=opt[c].median(),last=opt[c].iloc[-1],min=opt[c].min(),max=opt[c].max(),
        early10=opt[c].iloc[:10].mean(),late10=opt[c].iloc[-10:].mean()) for c in cols},
        steps_above_clip=int((opt[cols[1]]>1).sum()),mixed_training_groups=int(gr.mixed.sum()),
        mixed_k8zero=int(gr[gr.initial_k8==0].mixed.sum()),k8zero=int((gr.initial_k8==0).sum()))
    (OUT/'training_evidence.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
