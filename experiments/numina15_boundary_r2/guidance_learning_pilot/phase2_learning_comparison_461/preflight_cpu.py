from settings import *
import importlib.metadata as meta
from transformers import AutoConfig, AutoTokenizer
import torch
r=rows();orders=order()
assert len(orders)==116 and all(sorted(sum(orders[i:i+58],[]))==list(range(461)) for i in (0,58))
tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
ctx=AutoConfig.from_pretrained(MODEL).max_position_embeddings
maxima={}
for arm in ARMS:
    lengths=[]
    for q in r:
        x,h=encoded(tok,q,arm)
        lengths.append(len(x)+len(h) if arm==ARMS[-1] else max(len(x),len(h))+4096)
    assert max(lengths)<=ctx
    maxima[arm]=max(lengths)
cfg=dict(manifest=str(MANIFEST),sha256=HASH,model=MODEL,model_config_sha256=digest(Path(MODEL)/'config.json'),
    tokenizer_sha256=digest(Path(MODEL)/'tokenizer.json'),model_weights={p.name:digest(p) for p in Path(MODEL).glob('*.safetensors')},
    arm_order=ARMS,training_seed=42,global_question_batch=8,epochs=2,updates=116,lr=[5e-6,5e-6,5e-5],
    sft_lr_reason='Historical Numina SFT used full-parameter optimization (lora_rank=0). Using the protocol LoRA default.',
    schedule='constant',adamw_betas=[.9,.95],weight_decay=.01,eps=1e-8,clip_norm=1.,lora=dict(rank=64,alpha=128,dropout=0.,targets=MODULES),
    prompt='Phase 1C C0; teacher context uses Phase 1C guidance suffix.',sft_target='Stored assistant solution verbatim, followed by template EOS and newline; no additional boxing.',
    precision='BF16 backbone, FP32 trainable adapters and reduction',rollout=dict(temperature=.7,top_p=.8,top_k=20,max_new_tokens=4096),
    training_rollout_seeds='100000 + 8 * zero-based update + slot',numina_eval_seeds=list(range(30000,30016)),omni_eval_seeds=list(range(31000,31008)),
    context_window=ctx,max_required_positions=maxima,packages={s:meta.version(s) for s in ('torch','transformers','peft','safetensors','vllm')},
    numina_grader={s:digest(EXP/'scripts'/s) for s in ('reward.py','verify_worker.py','dynamic_k8.py')},
    omni_grader=digest(ROOT/'src/recovery_matrix/math_regrade.py'))
dump(OUT/'experiment_config.yaml',cfg)
dump(OUT/'question_order.json',[[r[i]['id'] for i in b] for b in orders])
print(maxima,flush=True)
