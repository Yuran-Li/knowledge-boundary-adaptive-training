"""Validate real smoke rollouts, grouped by archived question ID."""
import json
import statistics
from reward import evaluate_batch
from collections import defaultdict
from pathlib import Path

exp = Path(__file__).resolve().parents[1]
expected = {json.loads(line)['id'] for line in (exp/'manifests/smoke_ids.jsonl').read_text().splitlines()}
groups = defaultdict(list)
by_id={r['id']:r['answer'] for r in map(json.loads,(exp/'manifests/training.jsonl').read_text().splitlines())}
for step in [1,2]:
    rows = (exp/'runs/rlvr_smoke/rollouts'/f'{step}.jsonl').read_text().splitlines()
    assert len(rows)==16
    records=[json.loads(line) for line in rows]
    replay=evaluate_batch([dict(answer=by_id[r['question_id']], text=r['output']) for r in records])
    assert all(r['score']==v['score'] for r,v in zip(records,replay,strict=True))
    for line in rows:
        r=json.loads(line)
        assert r['score'] in [0,1] and r['step']==step
        groups[r['question_id']].append(r['score'])
assert set(groups)==expected and all(len(v)==4 for v in groups.values())
scores=[v for draws in groups.values() for v in draws]
mixed=sum(0<sum(v)<4 for v in groups.values())
print(json.dumps(dict(groups={k:dict(rewards=v,mean=statistics.mean(v),std=statistics.stdev(v)) for k,v in groups.items()},
   all_zero=sum(sum(v)==0 for v in groups.values()),all_one=sum(sum(v)==4 for v in groups.values()),
   mixed=mixed,zero_variance=len(groups)-mixed,mean=statistics.mean(scores),std=statistics.stdev(scores)),indent=2))
if mixed == 0:
    raise SystemExit('Smoke gate open: no questions supplied mixed outcome rewards.')
