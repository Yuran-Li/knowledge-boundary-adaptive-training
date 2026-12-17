# KBAT patch generator for external verl/CURE. Context fragments under Apache-2.0.
# See LICENSES/CURE-NOTICE.txt and LICENSES/Apache-2.0.txt.
import os as _kbat_os
from common4b import *
import shlex,shutil,subprocess
import yaml
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from pathlib import Path
def main():
    base=EXP/'manifests/training.jsonl';pqt=EXP/'inputs/pilot_rlvr.parquet'
    orig=EXP/'runs/rlvr_pilot'
    audit=json.loads((orig/'training_audit.json').read_text())
    assert digest(base)==audit['training_sha256'] and digest(pqt)==json.loads((EXP/'logs/input_hashes.json').read_text())[pqt.name]
    assert all(digest(Path(MODEL)/k)==v for k,v in CFG['model_weights'].items())
    assert digest(Path(MODEL)/'tokenizer.json')==CFG['tokenizer_sha256']
    for k,v in CFG['numina_grader'].items():assert digest(EXP/'scripts'/k)==v
    m=rows(base);names={r['id']:region(r) for r in m}
    assert len(names)==2000 and collections.Counter(names.values())=={'mixed':1000,'zero':500,'high':500}
    train=[r for r in m if region(r)=='mixed'];obs=[r for r in m if region(r)!='mixed']
    jsonl(OUT/'training_manifest.jsonl',train);jsonl(OUT/'observation_manifest.jsonl',obs)
    t=pq.read_table(pqt);allowed={r['id'] for r in train}
    assert allowed.isdisjoint(r['id'] for r in obs)
    byid={r['id']:r for r in m};mask=[]
    for item in t.to_pylist():
        i=item['extra_info']['id'];r=byid[i];assert item['prompt']==math_messages(r['question']) and item['reward_model']['ground_truth']==r['answer']
        mask.append(i in allowed)
    part=t.filter(pa.array(mask))
    assert [r['extra_info']['id'] for r in part.to_pylist()]==[r['id'] for r in train]
    pq.write_table(part,OUT/'training/mixed.parquet')
    pq.write_table(part.slice(0,4),OUT/'training/inactive_validation.parquet')
    ver=Path(_kbat_os.environ['KBAT_CURE_ROOT'] + '/verl')
    local=OUT/'runtime/verl'
    if not local.exists():shutil.copytree(ver,local,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    changes={}
    for name,old,new in [('trainer/ppo/ray_trainer_cure.py','drop_last=True','drop_last=False'),
        ('workers/actor/dp_actor.py','self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu','len(mini_batch) // self.config.ppo_micro_batch_size_per_gpu')]:
        source=(ver/name).read_text();assert source.count(old)==1
        target=source.replace(old,new)
        if 'ray_trainer' in name:
            marker='for batch_dict in self.train_dataloader:'
            target=target.replace(marker,marker+'\n                assert len(batch_dict["extra_info"]) == (8 if self.global_steps == 63 else 16)\n                assert all(item["id"] in phase4b_training_ids for item in batch_dict["extra_info"])')
            marker='pprint("=== Starting CURE training ===")';target=target.replace(marker,marker+f'\n        import json as boundary_json\n        with open({str(OUT/"training_manifest.jsonl")!r}) as records:\n            phase4b_training_ids = {{boundary_json.loads(line)["id"] for line in records}}')
        (local/name).write_text(target);changes[name]=[digest(ver/name),digest(local/name)]
    orig_cmd=shlex.split(next(orig.glob('run-*.log')).open().readlines()[1])
    replacements={'trainer.total_training_steps':'63','trainer.save_freq':'16','trainer.default_local_dir':str(OUT/'training/checkpoints'),
        'hydra.run.dir':str(OUT/'training/hydra'),'data.train_files':str(OUT/'training/mixed.parquet'),
        'data.val_files':str(OUT/'training/inactive_validation.parquet'),'trainer.rollout_data_dir':str(OUT/'training/rollouts')}
    args=[x.split('=')[0]+'='+replacements[x.split('=')[0]] if x.split('=')[0] in replacements else x for x in orig_cmd]
    assert args[:3]==[_kbat_os.environ['KBAT_CURE_PYTHON'],'-m','verl.trainer.main_ppo']
    if any(a.endswith('.py') and not Path(a.split('=',1)[-1]).resolve().is_relative_to(ROOT) for a in args):
        raise ValueError('Archived command refers to external Python source')
    dump(OUT/'training/command.json',args)
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    zero={r['id']:r for r in obs if region(r)=='zero'};cache={}
    for r in rows(P1/'expanded_rollouts.jsonl'):
        if r['condition']!='C0':continue
        i=r['id'];j=r['sample_index']
        assert i in zero and (i,j) not in cache and r['seed']==2042+j and r['reward'] in (0,1)
        assert tok.apply_chat_template(math_messages(zero[i]['question']),tokenize=False,add_generation_prompt=True)==r['prompt']
        cache[i,j]=r
    assert len(cache)==4000
    baseids={r['id'] for r in rows(P1/'phase2_training_manifest.jsonl')}
    assert len(baseids)==461 and baseids<=zero.keys()
    for f in sorted((P2/'evaluation/Initial/numina').glob('*.jsonl')):
        for r in rows(f):
            j=r['sample_index'];assert r['id'] in baseids and r['seed']==30000+j and cache[r['id'],0]['prompt']==r['prompt']
    conf=dict(prior_training_audit=audit['training_sha256'],model=MODEL,model_weights=CFG['model_weights'],cohorts=collections.Counter(names.values()),
        frozen_files={k:digest(OUT/k) for k in ['training_manifest.jsonl','observation_manifest.jsonl','training/mixed.parquet']},
        local_runtime_changes=changes,training_command=args,training_config_source=str(EXP/'configs/rlvr_pilot.yaml'),
        evaluation=dict(zero_seeds=list(range(2042,2050)),initial_repeat_for_39=list(range(30000,30008)),mixed_high_seeds=list(range(32000,32004)),
            omni_seeds=list(range(31000,31008)),cap=4096,temperature=.7,top_p=.8,top_k=20),
        checkpoints=list(STEPS),exposures=[0,256,512,768,1000],bootstrap=dict(unit='question',resamples=10000,seed=42))
    (OUT/'experiment_config.yaml').write_text(json.dumps(conf,indent=2))
    print('Frozen inputs verified. 62 full batches + 8 questions on the final update. 4000 Initial C0 rollouts compatible.',flush=True)
if __name__=='__main__':main()
