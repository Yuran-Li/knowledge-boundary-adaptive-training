from settings import *
from transformers import AutoTokenizer,AutoConfig
def freeze_file(path,body):
    if path.exists():assert path.read_text()==body
    else:atomic(path,body)
def main():
    data=rows()
    guide_file=EXT/'merged_manifest_v2.jsonl'
    assert digest(guide_file)==json.loads((EXT/'freeze_v2.json').read_text())['files'][guide_file.name]
    guidance={g['id']:g for g in loadrows(guide_file)}
    selected=[];counts=collections.defaultdict(collections.Counter)
    for q in data:
        g=guidance[q['id']]
        flag=g['flags']['P'];v=flag['verdict'];ok=v in ('ok','uncertain')
        assert g['batch']==q['protocol'] and g['fields']['relation']==q['relation']
        for k in ['Overall',q['subgroup']]:counts[k][v]+=1
        if ok:
            core=g['fields']['primitive.core_concept'];assert isinstance(core,str) and core.strip()
            selected.append(dict(**q,primitive_core_concept=core,primitive_verdict=v,primitive_flags=flag))
    dest=OUT/'primitive_training_manifest.jsonl'
    freeze_file(dest,''.join(json.dumps(q,ensure_ascii=False,allow_nan=False)+'\n' for q in selected))
    seal=dict(manifest_sha256=digest(dest),phase2_sha256=HASH,guidance_sha256=digest(guide_file),n=len(selected),phase2_order_sha256=digest(P2/'question_order.json'))
    freeze_file(OUT/'freeze.json',json.dumps(seal,indent=2))
    sched=order()
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    maxlen=0
    for q in selected:
        x,h=encoded(tok,q,ARM); base,priv=texts(q,ARM)
        assert base==math_messages(q['question']) and priv[:-1]==base[:-1]
        assert priv[-1]['content']==q['question']+'\n\nAdditional guidance:\n\n'+q['primitive_core_concept']
        assert len(x)+4096<=5120
        maxlen=max(maxlen,len(h)+4096)
    assert maxlen<=AutoConfig.from_pretrained(MODEL).max_position_embeddings
    cfg=json.loads((P2/'experiment_config.yaml').read_text())
    cfg.update(arm_order=[ARM],lr=[5e-6],manifest=str(dest),sha256=seal['manifest_sha256'],updates=len(sched),
        max_required_positions={ARM:maxlen},epochs=2,train_presentations=2*len(selected),teacher_field='primitive.core_concept',
        numina_eval_n=461,omni_eval_n=100,phase2_source=str(P2),preflight_reference=seal)
    cfg.pop('sft_lr_reason',None);cfg.pop('sft_target',None)
    freeze_file(OUT/'experiment_config.yaml',json.dumps(cfg,indent=2))
    freeze_file(OUT/'question_order.json',json.dumps([[selected[i]['id'] for i in b] for b in sched]))
    header=['# Primitive coverage in the frozen Phase 2 cohort','','Recoverability labels come from Phase 1C fresh C0 and Relation K8. Eligibility requires an ok or uncertain Primitive and a usable core_concept.','','| Group | Source N | OK | Uncertain | Invalid | Unavailable | Eligible | Coverage |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for group in ['Overall','A','B1','B2','C']:
        c=counts[group];n=sum(c.values());e=c['ok']+c['uncertain'];header.append(f"| {group} | {n} | {c['ok']} | {c['uncertain']} | {c['invalid']} | {c['unavailable']} | {e} | {e/n:.1%} |")
    header+=['',f"Frozen training SHA-256: `{digest(dest)}`. All Phase 2 checkpoints trained on 461 questions. The new arm trains on {len(selected)}, maintaining the original within-epoch relative order. All five checkpoints are compared on both evaluation cohorts."]
    atomic(OUT/'primitive_coverage_report.md','\n'.join(header)+'\n')
    print('\n'.join(header))
if __name__=='__main__':main()
