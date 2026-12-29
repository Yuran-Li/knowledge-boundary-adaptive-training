"""Private device entry. The supervisor dispatches one phase under an exclusive ticket."""
import os,sys,time,json,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
if __name__ in ('__main__','__mp_main__') and os.getenv("KBAT_STAGE0C_JOB"):
    ticket=json.loads((Path(sys.argv[1])/'request.json').read_bytes())
    if ticket.get('integrated'):
        assert ticket['token']==os.environ["KBAT_STAGE0C_JOB"]==Path(sys.argv[1]).name
        sys.path.insert(0,str(Path(ticket["root"])/"tools/portable"))
from foundation import HERE,require,dump,load,sha,safe
from isd_assets import ARM,ID,xdir,train,sealed
def context():
    a=safe(sys.argv[1]);o=load(a/'request.json');tree=safe(o['checkout'])
    require(o['confirmed'] and o['method'] in ('isdpo','isdpo-kbat') and a.name==o['token']==os.environ['KBAT_STAGE0C_JOB'],'not supervised')
    require(o['action'] in ('formal','smoke') and o['formal']==(o['action']=='formal') and (a/'gate.json').exists(),'missing target gate')
    sys.path[:0]=[str(xdir(tree)),str(xdir(tree)/'worktree')]
    return a,o,tree
if __name__=='__mp_main__' and os.getenv('KBAT_ENGINE_CHILD')=='1':
    context()
    from src.kbat.engine import compatibility
    compatibility()
def selection():
    from src.kbat.evaluation.g8_level1 import catalog
    cfg,rows=catalog()
    z,r,x=next((z,r,x) for z,r,x in rows if z['bench']=='MATH500' and z['draw']==0)
    require(x['cap']==8192 and r['pilot'],'frozen MATH500 slot')
    return cfg,z,r,x
def evaluate(a,tree,o):
    from src.kbat.handoff import BASE,snapshot,identity,check_adapter,CONFIG,WEIGHT
    from src.kbat.evaluation.protocol import generation,validate
    from src.kbat.evaluation.runner import generate
    from src.kbat.evaluation.cache import Cache
    from src.kbat.evaluation.prefix import prefix
    from src.kbat.evaluation.score import score
    from tokenizers import Tokenizer
    import orjson
    state=load(a/'verified.json');n=state['steps']
    require(n*128+1<=o['limits']['generations'] and n<=2 and not (a/'eval-claim.json').exists(),'one eval only')
    adapter=train(tree)/'online'/f'step-{n+1:03}'
    check_adapter(adapter)
    files={k:sha(adapter/k) for k in (CONFIG,WEIGHT)}
    require(files[WEIGHT]==state['ledger'][-1]['sync_sha'],'not the synchronized checkpoint')
    doc=dict(weight_id=identity(files),files=files,adapter_path=str(adapter),base=BASE,base_path=str(snapshot()))
    cfg,z,r,x=selection()
    key=generation(doc,x)
    hist=subprocess.check_output(['zstd','-dcq',xdir(tree)/'history-keys.zst'])
    require(len(hist)==264432*64 and key.encode() not in hist,'historical key requires review')
    cache=Cache()
    require(not cache.live and not cache.path.exists() and not cache.records,'isolated cache only')
    dump(a/'eval-claim.json',dict(key=key,slot=z,doc=doc))
    require(generate(cache,doc,[(key,cfg,x)],a.name)==1,'expected one live response')
    cache.close();now=Cache()
    require(set(now.live)=={key} and now.live[key][0]=='done','unexpected live records')
    y=orjson.loads(now.live[key][2]);validate(y,8192);now.close()
    decoder=Tokenizer.from_file(str(snapshot()/'tokenizer.json'));decoder.no_padding();decoder.no_truncation()
    views={}
    for limit in (4096,8192):
        text,end,held=prefix(decoder,y['token_ids'],limit)
        views[limit]=score('MATH500',[[r['target'],r['problem'],text if limit==4096 else y['text'],end]])[0]
        require(type(views[limit]['correct']) is bool,'inconclusive smoke evaluation')
    dump(a/'eval.json',dict(slot=z,key=key,views=views,samples=1,weight_id=doc['weight_id']))
def main():
    a,o,tree=context();phase=sys.argv[2];x=xdir(tree)
    require(os.environ['CUDA_VISIBLE_DEVICES']==','.join(o['ids']) and len(o['ids'])==8,'device assignment')
    smoke=o['action']=='smoke'
    require(phase in (('bounded','reload','eval') if smoke else ('formal',)),'invalid phase')
    sealed(tree,o['revision'],smoke,load(a/'binding.json')['seal'])
    if o.get("integrated"):
        import runpy
        runpy.run_path(str(Path(__file__).with_name("handoff_wait.py")))["install"](phase)
    import common4 as c
    import target_helpers as h
    from monitor import Monitor
    p=c.protocol()
    require(c.plan(ARM)==load(x/(ARM+'.json')) and not (x/'PAUSE').exists(),'plan drift')
    if o.get("integrated"):
        require(p["research_method"]==o["method"] and c.plan(ARM)["config_sha"]==o["recipe_sha"],"cross-method worker")
    h.checked()
    if phase=='eval':
        os.environ['CUDA_VISIBLE_DEVICES']=o['ids'][0]
        evaluate(a,tree,o);return
    h.guard_train(ARM)
    if o.get('continuity',{}).get('restore') and (train(tree)/'complete.json').is_file():
        require(not smoke,'formal checkpoint required')
        h.publish(ARM)
        dump(a/'model.json',load(c.ck(ARM)/'snapshot.json'))
        return
    if smoke:
        from src.kbat import stage0d_limited as rt
        require(not o['resume'] and load(x/'smoke-budget.json')==o['limits'],'smoke limit drift')
    else:
        os.environ['KBAT_PAUSE_REQUEST']=str(a/'PAUSE_REQUEST')
        from src.kbat import stage0d_formal as rt
    if o.get('continuity'):
        require((not smoke and o['formal'] and o['continuity']['identity']['scope']=='formal') or
                (smoke and o.get('split') in ('first','second') and o['method']=='isdpo-kbat'
                 and o['continuity']['identity']['scope']=='split'),'no smoke promotion')
        import runpy
        runpy.run_path(str(Path(__file__).resolve().parents[1]/'research/worker_hook.py'))['attach'](rt,o['continuity'])
    resume=o['resume'] or phase=='reload' or bool(o.get('continuity',{}).get('restore'))
    c.event('training_start',arm=ARM,cards=o['ids'],mode=phase,wait_s=0,attempt=a.name)
    with Monitor('train-'+ARM):
        result=rt.launch(c.plan(ARM),ID+'-'+ARM,resume)
    if smoke:
        require(result['stage']==phase and not (train(tree)/'complete.json').exists(),'forbidden export')
        dump(a/(phase+'.json'),result)
    else:
        if type(result) is dict and 'boundary' in result:
            require((a/'PAUSE_REQUEST').exists() and 1<=result['boundary']<64,'invalid pause')
            dump(a/'boundary.json',result)
            return
        h.publish(ARM)
        dump(a/'model.json',load(c.ck(ARM)/'snapshot.json'))
if __name__=='__main__':main()
