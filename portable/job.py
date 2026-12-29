"""Internal subprocesses. Entrypoints are authorized by a supervised target run."""
import os,sys,time,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foundation import require,source,sha,uid,dump,load,Q,COMMIT,checked,safe
from checkpoint import validate,verify_tensors
from limits import budget

# spawn re-imports this entry for the vLLM engine before unpickling its target.
if __name__ == "__mp_main__" and os.environ.get("KBAT_ENGINE_CHILD") == "1":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.kbat.engine import compatibility
    compatibility()

def receipt(plan,dest,lim,first,second):
    from src.kbat.baseline.state import schedule
    from src.kbat.baseline.core import cfg
    from src.kbat.handoff import WEIGHT,CONFIG,check_adapter
    require(first['phase']=='bounded' and second['phase']=='reload' and
            all(first[k]==second[k] for k in ('steps','updates','version')),'reload differs')
    n=first['steps'];updates=first['updates']
    require(1<=n<=lim['batches'] and updates<=lim['updates'] and n*128+1<=lim['generations'],'smoke overshoot')
    require(not (dest/'complete.json').exists() and not (dest/'final').exists(),'formal marker in smoke')
    require(len(list(dest.glob('online/*/*.claim')))==n*128,'unexpected reuse or extra generations')
    require(len(list(dest.glob('reload-*.json')))==1,'reload receipt missing')
    r=load(next(dest.glob('reload-*.json')))
    require(r['step']==n and r['version']==first['version'] and r['optimizer_equal'] and r['rng_equal'],'incomplete reload')
    actions=collections.Counter();prior=None;ledger=[]
    for i in range(1,n+1):
        j=f'{i:03}'
        row=load(dest/f'step-{j}.json')
        require(len(set(row['sync_ranks']))==4 and len(row['shards'])==4 and row['devices']==8 and row['finite'],'rank or numerical failure')
        require(row['next_lr']==schedule(plan['config'],row['updates'])['lr'] and row['lr']==schedule(plan['config'],row['updates']-int(row['updated']))['lr'],'learning rate drift')
        if prior:
            require(row['rollout_sha']==prior['sync_sha'] and row['before']==prior['post_version'],'sync discontinuity')
        records=[load(dest/'online'/('step-'+j)/(k+'.json'))['record'] for k in row['keys']]
        require({v['pid'] for v in records}==set(row['sync_ranks']) and all(v['adapter_sha']==row['rollout_sha'] for v in records),'rollout binding')
        require((dest/f'graded-4k-{j}.json').is_file(),'missing diagnostics')
        actions.update(row['actions'])
        ledger.append({k:row[k] for k in ['step','updated','updates','lr','next_lr','loss','norm','delta_l2','rollout_sha','sync_sha','sync_ranks','scoring_sha','generated_tokens']})
        prior=row
    path=dest/'online'/f'step-{n+1:03}'
    base=cfg(Q)['base']
    check_adapter(path,base=base,fixed=True)
    files={k:sha(path/k) for k in (WEIGHT,CONFIG)}
    require(files[WEIGHT]==prior['sync_sha'],'final sync mismatch')
    doc=dict(schema='stage0c.smoke-only/1',kind='lora',base=base,files=files,
             weight_id=uid(dict(base=base,adapter=files)),adapter_path=str(path),baseline=dict(model=Q,method=plan['method']))
    branches={k:'COVERED' if actions[k] else 'NOT_COVERED' for k in
              ('OPSD','GRPO','SKIP_ZERO','SKIP_ALL_CORRECT','SKIP_UNRESOLVED','SKIP_SCORER_ERROR')}
    return doc,dict(updates=updates,batches=n,rollout_count=n*128,reload=r,ledger=ledger,actions=dict(actions),
                    coverage=branches,kl=plan['config']['kl_direction'] if actions['OPSD'] else 'NOT_COVERED',
                    backprop='COVERED' if updates else 'NOT_COVERED',
                    updated_rollout='COVERED' if n>1 and ledger[0]['updated'] else 'NOT_COVERED')

def select_eval():
    from src.kbat.baseline.core import cfg,asset
    from src.kbat.baseline.evaluation import compile_inputs
    inputs,pilot=compile_inputs(Q)
    u,j=next(k for k in inputs if k in pilot and k[1]==0 and inputs[k][0]=='MATH500')
    b,_,x=inputs[u,j]
    return b,u,j,x,load(asset('level2/targets.json'))[u],cfg('level1')['scorers'][b]

def evaluate(doc,method):
    from src.kbat.baseline.live import Live,dispatch
    from src.kbat.baseline.core import cfg,snapshot
    from src.kbat.evaluation.protocol import generation
    b,u,j,x,target,rule=select_eval()
    doc['base_path']=str(snapshot(Q,True))
    key=generation(doc,x)
    live=Live(Q)
    require(not live.cache.path.exists() and not live.cache.live and x['cap']==8192,'smoke requires empty isolated cache')
    task=(doc,cfg(Q)['arms'][method],b,u,j,key,x,target,rule)
    dispatch(live,[task],'execute',True)
    now=Live(Q)
    require(set(now.cache.live)=={key} and not now.cache.conflicts,'independent eval count')
    scores=now.existing(key,u,target,rule)
    require(set(scores)=={4096,8192},'missing evaluation views')
    require(all(type(z['row']['correct']) is bool for z in scores.values()),'inconclusive smoke score')
    return dict(selection='first frozen MATH500 pilot draw 0 in Level 2 roster order',id=u,draw=j,
                weight_id=doc['weight_id'],key=key,seed=x['seed'],cap=x['cap'],samples=1,
                views={str(k):v['row'] for k,v in scores.items()})

def main():
    from portable.handoff_wait import install
    install(sys.argv[2])
    from src.kbat.baseline.core import plan,integrity,cfg,private
    from src.kbat.baseline.execution import prepare,execute
    from src.kbat.common import ROOT
    from derive import derive
    attempt=Path(sys.argv[1]);stage=sys.argv[2]
    opts=load(attempt/'request.json')
    require(os.environ.get('KBAT_STAGE0C_JOB')==opts['token'] and opts['confirmed'] and
            os.environ['CUDA_VISIBLE_DEVICES'].split(',')==opts['ids'],'supervised execution required')
    require(ROOT==Path(opts['checkout'])==Path.cwd() and private()==Path(opts['root'])/'stage0c/private','deployment path')
    if opts.get("integrated"):
        require(opts["action"]=="smoke" and not opts["formal"],"bounded only")
        from research import source as current, records
        require(current.describe()["commit"]==opts["commit"],"smoke commit mismatch")
        require(uid(records.config(Q,opts["method"],"level1","vast"))==opts["plan_sha"],"smoke protocol drift")
    else:
        source(ROOT)
    integrity()
    run=opts['family'];method=opts['method']
    p=plan(Q,method,run)
    dest=Path(p['directory'])
    require(p['mode']=='new' and p['steps']==64 and p['online']==8192 and p['config']['steps']==64,'official protocol')
    os.environ['KBAT_1024_MODEL']=Q
    if stage=='formal':
        require(opts['action']=='formal' and opts['formal'] and not opts.get('limits'),'formal permission')
        if opts['resume']:
            verify_tensors(dest,p,validate(dest,p))
        result=execute(p,opts['resume'])
        dump(attempt/'formal-result.json',result)
        return
    require(opts['action']=='smoke' and not opts['formal'] and not opts['resume'] and stage in ('bounded','reload','eval'),'smoke scope')
    parent=ROOT/'src/kbat/baseline'
    require((parent/'stage0c_smoke.py').read_text()==derive(parent/'runtime.py'),'derived trainer differs')
    lim=budget(**opts['limits'])
    require(load(ROOT/'runs/smoke-limits.json')==lim,'budget drift')
    if stage=='bounded':
        require(not dest.exists(),'smoke reuse is prohibited')
        prepare(Q,dest.parent/'preflight',uid(p))
    else:
        summary=validate(dest,p)
        require(summary['steps']<=lim['batches'] and summary['updates']<=lim['updates'],'invalid restart')
        p=load(dest/'plan.json')
        if stage=='eval':
            doc,metrics=receipt(p,dest,lim,load(attempt/'bounded.json'),load(attempt/'reload.json'))
            dump(attempt/'smoke-adapter.json',doc)
            metrics['evaluation']=evaluate(doc,method)
            metrics.update(total_generations=metrics['rollout_count']+1,method=method,commit=opts.get("commit",COMMIT),
                           status='GPU_SMOKE_PASS' if metrics['updates'] else 'NOT_COVERED')
            dump(attempt/'metrics.json',metrics)
            require(metrics['updates']>0,'NOT_COVERED no optimizer update')
            return
        verify_tensors(dest,p,summary)
        os.environ.update(KBAT_DEVICE_LOCKS=str(private()/'runs/locks'),KBAT_WAVE=str(cfg(Q)['wave']),
            KBAT_CHUNK=str(cfg(Q)['effective_chunk']),VLLM_HOST_IP='127.0.0.1',VLLM_WORKER_MULTIPROC_METHOD='spawn')
    from src.kbat.baseline import stage0c_smoke as limited
    result=limited.launch(p,run,stage=='reload')
    require(result['phase']==stage and result['steps']<=lim['batches'] and result['updates']<=lim['updates'],'invalid smoke receipt')
    dump(attempt/(stage+'.json'),result)

if __name__=='__main__':
    sys.path.insert(0,str(Path.cwd()))
    main()
