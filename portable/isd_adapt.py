"""Create an explicit deployment binding, retaining the immutable Lab definition."""
import os,sys,hashlib,subprocess,shutil,json,difflib
from pathlib import Path
from foundation import sha,uid,load,dump,require,checked,git,HERE
from isd_assets import ID,QNAME,BASE,ARM,PROTOCOL,KEYS,xdir,cat
from vendor.gpu_probe import GPU_FAMILIES
def sub(s,old,new):
    require(s.count(old)==1,'unknown frozen script boundary '+old[:40])
    return s.replace(old,new)
def limited(src):
    text=src.read_text()
    guard='    fleet = Fleet(\n'
    prefix=text[:text.index('    if smoke and end == smoke["pause"]:')]
    prefix=sub(prefix,guard,'''    from limits import permit,budget
    control=budget(**read(ROOT.parent/'smoke-budget.json'))
    check(g8 and not smoke and end==cfg['steps']==64 and cfg['batch']*cfg['G_route']==128,"strict smoke scope")
    if commits:
        check(1<=len(commits)<=control['batches'] and updates<=control['updates'],"bad reload")
        return dict(stage="reload",steps=len(commits),updates=updates,version=version,ema=bi.fp(ema))
    done=0
'''+guard)
    loop='        for step, batch in enumerate(batches[len(commits) : end], len(commits) + 1):\n'
    prefix=sub(prefix,loop,loop+'''            if not permit(control,done,updates):break
            check(step==done+1 and step<=2,"smoke cursor")
''')
    tail='            version = after\n    finally:\n        fleet.close()\n'
    require(prefix.endswith(tail),'trainer tail changed')
    prefix=sub(prefix,tail,tail.replace('    finally:', '            done=step\n    finally:'))
    out=prefix+'''    check(1<=done<=2 and updates<=2,"bounded run")
    return dict(stage="bounded",steps=done,updates=updates,version=version,ema=bi.fp(ema))
'''
    body=text.split(loop,1)[1].split(tail,1)[0]
    require(body in out and 'opt.step()' in body and 'bi.ema_update' in body and 'save_model(' not in out,'smoke altered math')
    compile(out,'stage0d_limited.py','exec')
    return out
def pausable(src):
    # Stop exclusively between committed transactions. Never interrupt an optimizer step.
    s=src.read_text()
    point='        for step, batch in enumerate(batches[len(commits) : end], len(commits) + 1):\n'
    boundary="""            if history and os.path.isfile(os.environ['KBAT_PAUSE_REQUEST']):
                check(len(history)==step-1 and (dest/f"commit-{step-1:03}.json").is_file(),"pause boundary")
                return dict(boundary=step-1)
"""
    out=sub(s,point,point+boundary)
    require(out.replace(boundary,'')==s,'formal change')
    compile(out,'stage0d_formal.py','exec')
    return out
def adapt(root,tree,m,p,rev,snap,translate,smoke):
    x=xdir(tree);w=x/'worktree';original=x/'frozen-lab';original.mkdir()
    for name in ['protocol.json','preflight.json',ARM+'.json','common4.py','stress.py','level1.py','nm_worker.py','train_score.py','audit.py','verify_grad.py']:
        shutil.copyfile(x/name,original/name)
    shutil.copyfile(w/'models/location.json',original/'model-location.json')
    dump(w/'models/location.json',snap)
    def patch(name,fn):
        s=(x/name).read_text()
        ed=fn(s);compile(ed,name,'exec')
        (x/name).write_text(ed)
    # Keep the original candidate filter and add the same target-specific gate as Stage 0C.
    def common(s):
        a=s.index('def free():');b=s.index('def ck(')
        return s[:a]+'''def free():
 ids=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
 def q(k):return [[t.strip() for t in row.split(',')] for row in sp.check_output(['nvidia-smi','--query-'+k,'--format=csv,noheader,nounits'],text=True).splitlines() if row.strip()]
 families=''' + repr(GPU_FAMILIES) + '''
 cards=q('gpu=index,name')
 models={families.get(name) for i,name in cards}
 if len(cards)!=8 or None in models or len(models)!=1:return []
 eligible={i for i,name in cards}
 available=candidates(q('gpu=index,uuid,memory.used,memory.total,memory.free,utilization.gpu'),q('compute-apps=gpu_uuid,pid'),os.environ)
 return [i for i in ids if i in eligible and i in available]
''' +s[b:]
    patch('common4.py',common)
    def stress(s):
        a=s.index(' while True:',s.index('def main():'))
        b=s.index(" os.environ['CUDA_VISIBLE_DEVICES']",a)
        return s[:a]+''' assert not (X/'PAUSE').exists()
 ids=free()
 assert len(ids)==8 and ids==os.environ['CUDA_VISIBLE_DEVICES'].split(','),'target devices unavailable'
'''+s[b:]
    patch('stress.py',stress)
    def level(s):
        s=sub(s,"card in list('01234567')","card in os.environ['KBAT_ASSIGNED'].split(',')")
        s=sub(s,"card not in '01234567'","card not in os.environ['KBAT_ASSIGNED'].split(',')")
        s=sub(s," cache=Cache()\n try:assert not (keys",''' index=sp.check_output(['zstd','-dcq',X/'history-keys.zst'])
 assert len(index)==264432*64 and digest(index)=='b9f9ca4ed29096f1f3848e4365e7a255ec107ca9daa472e3e4363ac2b8c42135'
 assert not keys.intersection(index[i:i+64].decode() for i in range(0,len(index),64)),'historical match: restore approved evidence before generation'
 cache=Cache()
 try:assert not (keys''')
        s=sub(s," if proc.returncode and not any(x in log.read_text()[-1800:] for x in ('allocation changed','device unavailable','Resource temporarily unavailable')):failed=True"," if proc.returncode:failed=True")
        s=sub(s,'  time.sleep(5)','  if missing and not active:raise RuntimeError("no free evaluation device")\n  time.sleep(5)')
        return s
    patch('level1.py',level)
    # Import only the signed publication and batch-4 reporting helpers, never the Lab scheduler.
    src=(x/'controller.py').read_text()
    helpers='from common4 import *\nfrom src.kbat.g8 import route\n'+src[src.index('def snapshot(a):'):src.index('def position(a):')]
    compile(helpers,'target_helpers.py','exec')
    (x/'target_helpers.py').write_text(helpers)
    shutil.copyfile(cat(root)/'history-keys.zst',x/'history-keys.zst')
    dump(x/'reward-paths.json',{f:str(translate(f)) for f in load(x/'reward_pin.json')['files']})
    # Native-Minimal itself and its signed B80 import are byte-for-byte originals.
    # Frozen isolation expects 3 absent Lab-only paths. Use 3 existing disallowed
    # project files for its negative tests. Keep all Landlock and seccomp calls.
    def worker(s):
        s=sub(s,'import native_minimal as n',"""import types
iso=nm.parent.parent/'qwen1024-auto-reward-v3-cpu-v1/isolation.py'
isrc=iso.read_text();start=isrc.index(' for p in [O.parent/');end=isrc.index('  try:os.stat(p)',start)
isrc=isrc[:start]+\" for p in [O/'inputs.json',O/'benchmark.py',O/'cache/B80/config.json']:\\n\"+isrc[end:]
mod=types.ModuleType('isolation');mod.__file__=str(iso);sys.modules['isolation']=mod
exec(compile(isrc,str(iso),'exec'),mod.__dict__)
import native_minimal as n""")
        return sub(s,"sha(Path(f))==h","sha(Path(read(X/'reward-paths.json')[f]))==h")
    shutil.copyfile(x/'nm_worker.py',x/'nm_worker_target.py')
    patch('nm_worker_target.py',worker)
    def scorer(s):
        s=sub(s,"str(X/'nm_worker.py')","str(X/'nm_worker_target.py')")
        s=sub(s,"  for k,*_ in reqs:\n   p=old/(k+'.json')",'''  bank={v['visible']:v for v in lines(X.parents[2]/'@phase2-rewards.jsonl')}
  assert len(bank)==33446
  for k,*_ in reqs:
   p=old/(k+'.json')
   if k in bank and not (cache/p.name).exists():
    v=bank[k];assert v['rule']==rule and v['visible']==k
    try:freeze(cache/p.name,v)
    except FileExistsError:assert read(cache/p.name)==v''')
        s=sub(s,' p=protocol();assert p',' limit=int(os.environ.get("KBAT_BOUNDED_BATCHES","64"));assert limit in (1,2,64)\n p=protocol();assert p')
        s=sub(s,'for i in range(1,65):','for i in range(1,limit+1):')
        s=sub(s,'if n==128*len(ARMS):return','if n==limit*2*len(ARMS):return')
        return s
    patch('train_score.py',scorer)
    # An independent receipt for a reboot is required, preserve initial chronology.
    patch('verify_grad.py',lambda s:sub(s,"prior=datetime.datetime.fromisoformat(pre['time']).timestamp()","prior=datetime.datetime.fromisoformat(rd(X/'first-target-preflight.json')['time']).timestamp()"))
    patch('audit.py',lambda s:sub(s,"assert all(sha(Path(k))==v for k,v in p['external_pins'].items())","assert all(sha(Path(k))==v for k,v in p['external_pins'].items())\n assert read(X/'migration.json')['original_protocol']=="+repr(PROTOCOL)))
    src=w/'src/kbat/runtime.py'
    extra='stage0d_limited.py' if smoke else 'stage0d_formal.py'
    src.with_name(extra).write_text(limited(src) if smoke else pausable(src))
    (w/'.git/info').mkdir(exist_ok=True)
    (w/'.git/info/exclude').write_text('/src/kbat/'+extra+'\n')
    plan=load(original/(ARM+'.json'));plan['code']=rev
    if rev!=BASE:
        from research import get_revision
        binding=get_revision(root,rev)
        plan=binding['plan']
        dump(x/(ARM+'.json'),plan)
        p['training'][ARM]=plan['config']
    p['commit']=rev
    p['topology']=dict(p['topology'],eligible=sorted(set(GPU_FAMILIES.values())))
    p['unit']='stage0d.supervisor'
    p['chain']=['explicit target gates','real I-SDPO stress','train','Level 1 on final student','CPU audit','release']
    p['external_pins']={str(translate(f)):v for f,v in p['external_pins'].items()}
    p['pins']={f:sha(x/f) for f in p['pins']}
    p['pins'].update({k:sha(x/k) for k in ['history-keys.zst','reward-paths.json','nm_worker_target.py','target_helpers.py']})
    p['code']={f:sha(w/f) for f in p['code']}
    p['code']['src/kbat/'+extra]=sha(src.with_name(extra))
    if rev!=BASE and (w/'configs/isdpo_research.json').is_file():
        p['code']['configs/isdpo_research.json']=sha(w/'configs/isdpo_research.json')
        p['research_config_sha']=p['code']['configs/isdpo_research.json']
    dump(x/'protocol.json',p)
    data=dict(schema='isdpo.deployment/1',original_protocol=PROTOCOL,original_commit=BASE,revision=rev,
        original_topology=load(original/'protocol.json')['topology'],target_topology=p['topology'],
        research_change=rev!=BASE,smoke=smoke,tools=sha(HERE/'PACKAGE.sha256'),protocol_sha=sha(x/'protocol.json'))
    dump(x/'migration.json',data)
    dump(x/'preflight.json',dict(scope='PORTABLE_BINDING_ONLY',weights=load(original/'preflight.json')['weights'],
         protocol_sha=data['protocol_sha'],gpu='GPU_RUNTIME_PENDING'))
    require(not git(w,'status','--porcelain'),'unexpected untracked checkout change')
