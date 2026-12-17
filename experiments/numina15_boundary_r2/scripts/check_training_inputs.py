"""Tie native trainer files to the frozen list and record the input file digests."""
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

exp=Path(__file__).resolve().parents[1]
manifest=exp/'manifests/training.jsonl'
raw=manifest.read_bytes();rows=[json.loads(s) for s in raw.splitlines()]
a=json.loads((exp/'manifests/audit.jsonl').read_text())
assert len(rows)==len({r['id'] for r in rows})==2000
assert hashlib.sha256(raw).hexdigest()==a['artifacts']['training.jsonl']
by_id={r['id']:r for r in rows}
smoke=[json.loads(line)['id'] for line in (exp/'manifests/smoke_ids.jsonl').read_text().splitlines()]
assert len(smoke)==len(set(smoke))==8
report={}
for stage,cohort in [('smoke',[by_id[q] for q in smoke]),('pilot',rows)]:
    p1=exp/'inputs'/f'{stage}_sft.parquet'
    p2=exp/'inputs'/f'{stage}_rlvr.parquet'
    sft=pq.read_table(p1).to_pylist();rlvr=pq.read_table(p2).to_pylist()
    for r,x,y in zip(cohort,sft,rlvr,strict=True):
        assert x['id']==y['extra_info']['id']==r['id']
        assert y['prompt']==x['messages'][:-1]
        assert [d['role'] for d in y['prompt']]==['system','user']
        assert y['prompt'][1]['content']==r['question']
        assert x['messages'][-1]=={'role':'assistant','content':r['solution']}
        assert y['reward_model']['ground_truth']==r['answer'] and y['data_source']=='numina15'
        assert 0 <= r['k8_correct'] <= 8
    for f in (p1,p2):report[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
print(json.dumps(report,indent=2))
