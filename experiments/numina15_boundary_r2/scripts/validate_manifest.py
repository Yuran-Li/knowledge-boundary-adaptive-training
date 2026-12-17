"""Validate source identity and supervision of every frozen row without re-solving any problem."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import unicodedata
import numpy as np
import pyarrow.parquet as pq
import yaml
from k8 import CFG, EXP, SEEDS, digest, read
from prompt import SYSTEM


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC',text).casefold().replace('$','').split())


def main():
    m=EXP/'manifests'
    a=json.loads((m/'audit.jsonl').read_text())
    rows=read(m/'training.jsonl')
    assert all(digest(m/p)==h for p,h in a['artifacts'].items())
    assert len(rows)==len({r['id'] for r in rows})==len({norm(r['question']) for r in rows})==2000
    protected=read(m/'protected.jsonl')
    assert len({x['id'] for x in protected})==950
    assert not {norm(r['question']) for r in rows}&{norm(r['question']) for r in protected}
    assert SYSTEM==CFG['system_prompt']
    members={r['id']:r for r in rows}
    ledger={}
    for p in sorted(m.glob('exclusions-*.jsonl')):
        for r in read(p):
            if r['id'] in members:
                assert r['reason']=='eligible' and r['id'] not in ledger
                ledger[r['id']]=r
    assert set(ledger)==set(members)
    counts=Counter(r['k8_correct'] for r in rows)
    assert (counts[0],sum(counts[k] for k in range(1,8)),counts[8])==(500,1000,500)
    by_shard=defaultdict(list)
    for r in rows:
        by_shard[r['shard']].append(r)
    tree={Path(r['path']).name:r for r in json.loads((EXP/'source/tree.json').read_text())}
    for shard,group in by_shard.items():
        path=EXP/'source'/shard
        assert digest(path)==tree[shard]['lfs']['oid']
        f=pq.ParquetFile(path)
        ends=np.cumsum([f.metadata.row_group(i).num_rows for i in range(f.num_row_groups)])
        groups=defaultdict(list)
        for r in group:
            idx=r['row']
            shard_index=int(re.fullmatch(r'train-(\d+)-of-\d+\.parquet',shard)[1])
            assert r['id']==f"numina15-{CFG['revision']}:train:{shard_index}:{idx}"
            groups[int(np.searchsorted(ends,idx,side='right'))].append(r)
        for i,items in groups.items():
            start=int(ends[i-1]) if i else 0
            originals=f.read_row_group(i).take([r['row']-start for r in items]).to_pylist()
            for r,orig in zip(items,originals,strict=True):
                assert r['question']==orig.pop('problem')
                assert all(orig[k]==r[k] for k in orig)
                assert r['question_type']=='math-word-problem' and r['solution_is_valid']==r['problem_is_valid']=='Yes'
                assert r['prompt_tokens']<=1024 and r['prompt_tokens']+r['target_tokens']<=2048
    for name in ('smoke','pilot'):
        c=yaml.safe_load((EXP/f'configs/rlvr_{name}.yaml').read_text())
        rollout=c['actor_rollout_ref']['rollout']
        assert (rollout['n'],rollout['max_model_len'],rollout['response_length'],rollout['prompt_length'])==(4,5120,4096,1024)
        assert (rollout['temperature'],rollout['top_p'],rollout['top_k'])==(.7,.8,20)
        assert c['custom_reward_function']['path']==str(EXP/'scripts/reward.py') and c['data']['truncation']=='error'
        assert c['algorithm']['adv_estimator']=='grpo' and c['actor_rollout_ref']['model']['path']==CFG['model']
        sc=yaml.safe_load((EXP/f'configs/sft_{name}.yaml').read_text())
        assert sc['model']['partial_pretrain']==CFG['model'] and sc['data']['max_length']==2048 and sc['data']['truncation']=='error'
    print(json.dumps(dict(verified_source_rows=len(rows),protected=len(protected),
          manifest_sha256=digest(m/'training.jsonl'),selected_histogram=counts,
          verifier_and_prompt=json.loads((EXP/'configs/verifier_decision.json').read_text())['implementation'],
          native_config_sha256={p.name:digest(p) for p in sorted((EXP/'configs').glob('*.yaml'))}),indent=2))


if __name__=='__main__':main()
