"""Generate trainer-native files and prove both data paths preserve the frozen examples."""
import hashlib
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from omegaconf import OmegaConf
from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset
from verl.utils.dataset.rl_dataset import RLHFDataset

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
sys.path.insert(0, str(ROOT))
from prompt import math_messages
runtime = json.loads((ROOT/'results/section1_omni_math_test_confirmation_v1/k32_v1/runtime_config.json').read_text())
tok = AutoTokenizer.from_pretrained(runtime['model']['path'],local_files_only=True)
def check_split(out,split,subset,provenance=None):
    out.mkdir(exist_ok=True,parents=True)
    common = [dict(id=r['id'],prompt=math_messages(r['question'])) for r in subset]
    versions = dict(sft=[dict(id=p['id'],messages=p['prompt']+[dict(role='assistant',content=r['solution'])]) for r,p in zip(subset,common)],
                    rlvr=[dict(prompt=p['prompt'],data_source='numina15',reward_model=dict(ground_truth=r['answer'],style='rule'),
                               extra_info=dict(id=r['id'],index=i)) for i,(r,p) in enumerate(zip(subset,common))])
    for arm,records in versions.items():
        path = out/f'{split}_{arm}.parquet'
        table = pa.Table.from_pylist(records)
        if path.exists():
            assert pq.read_table(path).to_pylist() == table.to_pylist()
        else:
            pq.write_table(table,path)
    cfg = OmegaConf.create(dict(max_length=2048,max_prompt_length=1024,truncation='error',filter_overlong_prompts=False))
    sft = MultiTurnSFTDataset(str(out/f'{split}_sft.parquet'),tok,cfg)
    rl = RLHFDataset(str(out/f'{split}_rlvr.parquet'),tok,cfg)
    assert len(sft)==len(rl)==len(subset)
    for i,r in enumerate(subset):
        prompt = tok.apply_chat_template(math_messages(r['question']), tokenize=True,add_generation_prompt=True)
        if provenance is not None:
            receipt=provenance[r['id']]
            rendered=tok.apply_chat_template(math_messages(r['question']),tokenize=False,add_generation_prompt=True)
            assert hashlib.sha256(rendered.encode()).hexdigest()==receipt['prompt_sha256']
            assert hashlib.sha256(json.dumps(prompt,separators=(',',':')).encode()).hexdigest()==receipt['prompt_ids_sha256']
        item,rollout = sft[i],rl[i]
        assert list(rollout['raw_prompt_ids']) == prompt and rollout['extra_info']['id']==r['id']
        mask = item['loss_mask'].bool()
        ids = item['input_ids']
        target = tok.decode(ids[mask],skip_special_tokens=False)
        assert ids[:len(prompt)].tolist()==prompt and mask[:len(prompt)].sum()==0
        assert not mask[~item['attention_mask'].bool()].any()
        assert target==r['solution']+tok.eos_token+'\n'
        assert item['attention_mask'].sum() == len(prompt)+mask.sum()
    print(split,len(subset),'all SFT masks and RL prompt token IDs checked',flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--candidate-check']:
        candidates=sorted((EXP/'manifests').glob('candidates-*.jsonl'))
        for path in candidates:
            records=list(map(json.loads,path.read_text().splitlines()))
            check_split(EXP/'inputs/loader_preflight',path.stem,records)
    else:
        manifest = EXP / 'manifests'
        audit = json.loads((manifest / 'audit.jsonl').read_text())
        for name, checksum in audit['artifacts'].items():
            assert hashlib.sha256((manifest / name).read_bytes()).hexdigest() == checksum
        rows = [json.loads(line) for line in (manifest/'training.jsonl').read_text().splitlines()]
        smoke_ids = [json.loads(line)['id'] for line in (manifest/'smoke_ids.jsonl').read_text().splitlines()]
        by_id={r['id']:r for r in rows}
        assert len(smoke_ids)==len(set(smoke_ids))==8
        file=EXP/'results/selected_k8_provenance.jsonl'
        provenance={r['id']:r for r in map(json.loads,file.read_text().splitlines())}
        assert provenance.keys()==by_id.keys()
        check_split(EXP/'inputs','smoke',[by_id[i] for i in smoke_ids],provenance)
        check_split(EXP/'inputs','pilot',rows,provenance)
