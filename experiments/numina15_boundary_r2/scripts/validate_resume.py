"""Verify native optimizer/dataloader restoration by continuing the first real smoke checkpoint."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import torch
from ray_metrics import capture

EXP=Path(__file__).resolve().parents[1]


def cursor(folder):
    d=torch.load(folder/'data.pt',map_location='cpu',weights_only=False)
    if '_snapshot' in d:return d['_snapshot']['_snapshot_step']+d['_steps_since_snapshot']
    return d.get('_num_yielded')


def main(arm):
    source=EXP/'runs'/f'{arm}_smoke/checkpoints/global_step_1'
    out=EXP/'runs'/f'{arm}_resume_smoke'
    restored=out/'checkpoints/global_step_2'
    assert (out/'checkpoints/latest_checkpointed_iteration.txt').read_text().strip()=='2'
    assert source.is_dir() and restored.is_dir() and not (out/'checkpoints/global_step_1').exists()
    logs=sorted(out.glob('run-*.log'))
    logs+=capture(out) if arm=='rlvr' else []
    text='\n'.join(p.read_text(errors='replace') for p in logs)
    assert 'exit_code=0' in text and str(source) in text
    assert not re.search('No dataloader state found',text,re.I)
    stepmetrics=re.findall(r'\bstep:(\d+) - [^\n]+',text)
    assert set(stepmetrics)=={'2'},stepmetrics
    for folder in [source,restored]:
        loc=folder/'actor' if arm=='rlvr' else folder
        for kind in ['model','optim','extra_state']:
            shards=list(loc.glob(kind+'_world_size_4_rank_*.pt'))
            assert len(shards)==4 and all(f.stat().st_size for f in shards)
    c1,c2=cursor(source),cursor(restored)
    if arm=='rlvr':
        assert 'Setting global step to 1' in text or 'Resuming from '+str(source) in text
        def membership(path):
            return Counter(r['question_id'] for r in map(json.loads,path.read_text().splitlines()))
        ids=membership(out/'rollouts/2.jsonl')
        assert len(ids)==4 and set(ids.values())=={4}
        assert ids==membership(EXP/'runs/rlvr_smoke/rollouts/2.jsonl')
        assert not (out/'rollouts/1.jsonl').exists()
    else:
        assert 'Successfully loaded dataloader state' in text
    assert (c1,c2)==(1,2),(c1,c2)
    result=dict(arm=arm,restored_step=1,completed_step=2,optimizer_shards=4,data_cursor_before=c1,
                data_cursor_after=c2,observed_metric_steps=sorted(set(stepmetrics)),checkpoint=str(source),
                resumed_checkpoint=str(restored),logs=[str(x.relative_to(EXP)) for x in logs])
    (out/'validated.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',choices=['sft','rlvr']);main(p.parse_args().arm)
