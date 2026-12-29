"""Validate durable evidence before starting any resumed trainer."""
from foundation import Path,uid,sha,load,require,checked,safe
import re

def validate(dest,plan,history=None):
    dest=safe(dest)
    require(not (dest/'complete.json').exists() and not (dest/'pending.pt').exists(),'complete or pending checkpoint')
    require(not (dest/'PAUSE').exists(),'paused marker requires explicit operator review')
    orig=load(dest/'plan.json')
    require(str(dest)==orig['directory'] and orig['mode']=='new','wrong destination')
    volatile={'committed_slots','uncommitted'}
    require({k:v for k,v in orig.items() if k not in volatile}=={k:v for k,v in plan.items() if k not in volatile},'plan mismatch')
    require(orig['committed_slots']==0 and orig['uncommitted']==8192 and orig['steps']==orig['config']['steps']==64,'bad initial plan')
    paths=sorted(dest.glob('commit-*.json'))
    require(1<=len(paths)<=64,'no signed checkpoint or invalid length')
    previous=orig['config']['initial']
    updates=0
    for i,p in enumerate(paths,1):
        tag=f'{i:03}'
        require(p.name=='commit-'+tag+'.json','checkpoint gap')
        c=load(p)
        require(c['step']==i and c['plan']==uid(orig) and c['before']==previous and c['file']==f'state-{tag}.pt','broken chain')
        for key,prefix in [('row','step'),('scoring','graded')]:
            checked(dest/f'{prefix}-{tag}.json',c[key])
        row=load(dest/f'step-{tag}.json')
        grade=load(dest/f'graded-{tag}.json')
        checked(dest/f'auto-{tag}.json',grade['auto'])
        checked(dest/f'bound-{tag}.json',row['binding_sha'])
        require(grade['request']==uid(load(dest/f'score-{tag}.json')) and row['scoring_sha']==c['scoring'],'reward binding')
        require(row['before']==previous and row['post_version']==c['version'] and row['step']==i and row['updated']==c['updated'],'version or row mismatch')
        updates+=int(c['updated'])
        require(row['updates']==updates==c['updates'] and c['updated']==(previous!=c['version']),'invalid update counter')
        require(row['keys']==load(dest/f'bound-{tag}.json')['keys'] and len(set(row['keys']))==128 and row['online']==128,'incomplete roster')
        sync='online/step-%03d/adapter_model.safetensors'%(i+1)
        if history and i<len(paths):
            # Only imported, non-resumable baseline ancestry. Both digests
            # must match the sealed exporter inventory AND the native receipts.
            for rel,key in ((sync,row['sync_sha']),(c['file'],c['sha'])):
                require(history['train/'+rel][0]==key and not (dest/rel).exists(),'wrong historical witness')
        else:
            checked(dest/sync,row['sync_sha'])
            checked(dest/c['file'],c['sha'])
        previous=c['version']
    require(len(list(dest.glob('state-*.pt')))==(1 if history else len(paths)) and len(list(dest.glob('step-*.json')))==len(paths),'unsigned checkpoint or row')
    for claim in (dest/'online').glob('*/*.claim'):
        safe(claim)
        r=load(claim.with_suffix('.json'))
        require(r['record']['key']==claim.stem and uid(r['record'])==r['sha'],'inflight or corrupt rollout')
    return dict(steps=len(paths),updates=updates,version=previous,checkpoint=c['sha'])

def verify_tensors(dest,plan,summary):
    import torch
    from src.kbat.baseline.state import verify_state
    from src.kbat.baseline.runtime import fingerprint
    p=dest/('state-%03d.pt'%summary['steps'])
    ck=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
    verify_state(ck,plan['run_id'],plan['config'],summary['steps'],summary['version'])
    require(ck['updates']==summary['updates'] and fingerprint(ck['adapter'])==summary['version'] and len(ck['ranks'])==3,'adapter or RNG ranks mismatch')
    state=ck['optimizer']['state']
    require((len(state)==len(ck['adapter']) if summary['updates'] else not state) and
            all(s['step'].item()==summary['updates'] and s['exp_avg'].shape==s['exp_avg_sq'].shape for s in state.values()),'optimizer moments or cursor')
    require(all(k in ck for k in ('python','gpu','cpu')),'missing RNG')
