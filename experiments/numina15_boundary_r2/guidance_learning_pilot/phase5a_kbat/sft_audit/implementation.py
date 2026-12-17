from paths import *
import hashlib,sys
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    cfg=js(P2/'experiment_config.yaml');native=CURE/'verl/trainer/fsdp_sft_trainer.py'
    files={E/'scripts/sft.py',native,CURE/'verl/utils/dataset/multiturn_sft_dataset.py',E/'configs/sft_pilot.yaml',E/'scripts/train.sh',E/'scripts/prompt.py'}
    evidence=[]
    for ln in (E/'logs/phase0_effective_sources.sha256').read_text().splitlines():
        orig,loc=ln.split(None,1);p=E/loc.strip()
        if p in files:evidence.append((str(p),orig,digest(p)))
    for k in ['train.py','settings.py','sampler.py']:
        evidence.append((str(P2/k),js(P2/'implementation_sha256.json')[k],digest(P2/k)))
    evidence.append((str(Path(MODEL)/'tokenizer.json'),cfg['tokenizer_sha256'],digest(Path(MODEL)/'tokenizer.json')))
    for p in [D/'objectives.py',D/'trainer5.py',D/'generate5.py',E/'sft_kl_0p1/train.py',E/'sft_kl_0p1/objective.py']:
        evidence.append((str(p),None,digest(p)))
    put('source_provenance.csv',[dict(path=p,historical_hash=o,current_hash=v,match=v==o if o else None) for p,o,v in evidence])
    native_params=dict(tuning='full FSDP',rank=0,alpha='inactive',dropout='inactive',target_modules='all trainable weights',lr=2e-5,schedule='cosine',warmup_ratio=0,batch=16,microbatch=1,
         accumulation='4 sequences/rank x 4 ranks; mean',updates=125,epochs=1,precision='FP32 master; BF16 param/autocast; FP32 reduce/buffers',max_sequence=2048,
         response_limit='residual of 2048; error on overflow',normalization='masked-token mean per 1-example microbatch; mean 16',target='native multiturn assistant delta',
         template='system+user; assistant prefix masked; right pad to 2048',eos='im_end + newline supervised',sft_coefficient=1)
    lora=dict(tuning='LoRA',rank=64,alpha=128,dropout=0,target_modules=','.join(cfg['lora']['targets']),schedule='constant',warmup_ratio=0,batch=8,microbatch=1,
         precision='BF16 backbone; FP32 adapter, vocab CE/KL and AdamW state',max_sequence=cfg['context_window'],response_limit='complete reference; 4096 only for generated trajectories',
         normalization='mean target tokens per example; mean questions',target='unmodified reference solution + im_end + newline',
         template='system+user, add_generation_prompt=True; unpadded, one sequence at a time',eos=native_params['eos'],sft_coefficient=1)
    info=[]
    for name,par,extra in [
        ('Standard SFT',native_params,dict(kl='none',run_evidence='runs/sft_pilot/training_audit.json, hydra/.hydra/config.yaml; phase0_effective_sources.sha256')),
        ('Standard SFT+KL',native_params,dict(kl='0.1 forward KL(Initial||student); same gold demo response prefixes',run_evidence='sft_kl_0p1/formal/resolved.yaml, steps.jsonl and logs/formal.done.json; wrapper not hash-pinned')),
        ('Phase2 full SFT',lora,dict(lr=cfg['lr'][2],epochs=2,updates=116,accumulation='8 sequential examples on one trainer; actual denominator 5 on each final partial batch',kl='none',run_evidence='Phase2 implementation_sha256.json, full_solution_sft/step-*.json')),
        *[(f'KBAT {a}',lora,dict(lr=1e-5,epochs=3,updates=750,accumulation='disjoint work items on 4 trainers; globally weighted SUM; optimizer once per active batch',normalization='mean question losses divided by active questions, 8 response means for RLVR/OPSD; 1 target mean for SFT',
         kl='RLVR 0.001 low_var_kl, question-only on-policy; OPSD 1 reverse KL(student||privileged Initial), same student prefixes; '+('RET 0' if a=='A' else 'RET 1 x nSFT/Nactive forward KL(Initial||student), independently correct cached Initial prefixes'),
         run_evidence='completion.json, config.yaml, metrics and fork receipts; trainer/objectives lack historical source digest')) for a in 'AB']]:
        info.append(dict(arm=name,model=MODEL,tokenizer_sha256=cfg['tokenizer_sha256'],optimizer='AdamW beta 0.9/0.95 eps 1e-8',weight_decay=.01,clip=1,**(par|extra)))
    put('implementation_comparison.csv',info)
    enc=js(D/'cache/encoded.json')
    phase2=[js(p) for p in sorted((P2/'full_solution_sft').glob('step-*.json'))]
    assert len(phase2)==116 and sum(len(s['records']) for s in phase2)==922
    for s in phase2:
        assert s['lr']==cfg['lr'][2]
        for r in s['records']:
            x,h,y=enc[r['id']];assert (len(x),len(y))==(r['student_prompt_tokens'],r['supervised_tokens'])
    for p in (D/'formal').glob('*/batches/*/metrics.json'):
        m=js(p);ys=[enc[i][-1] for i,r in m['visits'].items() if r['action']=='SFT']
        assert m['components']['SFT'][4:]==[sum(map(len,ys)),len(ys)]
if __name__=='__main__':main()
