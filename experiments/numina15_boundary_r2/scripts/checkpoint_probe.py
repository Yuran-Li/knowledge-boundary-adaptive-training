"""Check loadability, changed weights and deterministic inference on two fixed Validation IDs."""
import os as _kbat_os
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
sys.path.insert(0,str(ROOT))
from src.datasets.math import math_messages

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', type=Path)
parser.add_argument('--device',choices=['cpu','cuda'], default='cpu')
args = parser.parse_args()
torch.set_num_threads(4)
archive = ROOT/'results/section1_omni_math_test_confirmation_v1'
meta = json.loads((archive/'zero_formal_v1/zero_runtime_config.json').read_text())
base = Path(meta['model']['path'])
path = args.checkpoint or base
tok = AutoTokenizer.from_pretrained(base,local_files_only=True)
assert hashlib.sha256((base/'tokenizer_config.json').read_bytes()).hexdigest()==meta['tokenizer_config_sha256']
for shard in sorted(base.glob('*.safetensors')):
    with shard.open('rb') as stream:
        checksum = hashlib.file_digest(stream,'sha256').hexdigest()
    assert checksum==shard.resolve().name and shard.stat().st_size==meta['snapshot_files'][shard.name]['size']
    print('verified',shard.name,checksum,flush=True)
model = AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16,local_files_only=True,attn_implementation='sdpa').to(args.device).eval()
if args.checkpoint:
    original = json.loads((base/'model.safetensors.index.json').read_text())['weight_map']
    changed = {}
    for name in ['model.layers.0.self_attn.q_proj.weight','model.layers.18.mlp.down_proj.weight','model.layers.35.self_attn.v_proj.weight']:
        with safe_open(base/original[name],framework='pt') as handle:
            before = handle.get_tensor(name).float()
        after = model.get_parameter(name).detach().cpu().float()
        diff = (after-before).abs()
        assert diff.isfinite().all()
        changed[name] = dict(max_abs=diff.max().item(),different=int(diff.count_nonzero()))
    assert any(v['different'] for v in changed.values()), 'No changes on sampled tensors after BF16 reload'
    print(json.dumps(changed))
roster = [json.loads(s) for s in (ROOT/'results/section1_multistudent_800_v1/roster.jsonl').read_text().splitlines()]
source = Path(_kbat_os.environ['HF_HOME'] + '/hub/datasets--KbsdJames--Omni-MATH/snapshots')/json.loads((archive/'k32_v1/runtime_config.json').read_text())['dataset_revision']/'test.jsonl'
questions = [json.loads(line)['problem'] for line in source.read_text().splitlines()]
for r in [r for r in roster if r['split']=='Val'][:2]:
    text = tok.apply_chat_template(math_messages(questions[r['source_index']]),tokenize=False,add_generation_prompt=True)
    ids = tok.encode(text,return_tensors='pt',add_special_tokens=False).to(args.device)
    with torch.inference_mode():
        logits = model(ids,logits_to_keep=1).logits
        assert torch.isfinite(logits).all()
        seq = model.generate(ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=16,pad_token_id=tok.pad_token_id)
    out = seq[0,ids.shape[1]:].tolist()
    assert out
    print(json.dumps(dict(id=r['problem_id'],prompt_hash=hashlib.sha256(text.encode()).hexdigest(),output_ids=out,text=tok.decode(out))),flush=True)
