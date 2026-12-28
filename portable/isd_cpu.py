"""Independent restore acceptance. No device query or historical scoring."""
import sys,os,json,tempfile,time,subprocess,traceback,contextlib,shutil,difflib,fcntl
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from isd_assets import *
from limits import budget,timeline
from cpu_isolate import restrict
from foundation import require
import research
def mark(name,**items):
    report['checks'][name]=dict(status='CPU_PASS',**items)
    print('PASS',name,round(time.monotonic()-begin,2),flush=True)
def reject(fn):
    try:fn()
    except (ValueError,Blocked,AssertionError,FileNotFoundError,subprocess.CalledProcessError):return
    raise AssertionError('unexpected acceptance')
def cli(*args,code=0):
    p=subprocess.run([HERE/'kbatctl','--root',root,*args],capture_output=True,text=True,timeout=600)
    assert p.returncode==code,(args,p.returncode,p.stderr[-1500:])
    return json.loads(p.stdout) if code==0 else p.stderr
def interface():
    for method in ['grpo','m1','m1-f','isdpo']:
        o=cli('smoke','--name','check','--method',method)
        assert not o['run'] and o['status']=='DRY_RUN' and o['request']['limits']==budget() and o['request']['timeout']==7200
    assert o['request']['max_training_slots']==256 and o['request']['max_live_training']==128
    assert cli('formal','--name','fresh','--method','isdpo')['request']['mode']=='A'
    assert cli('formal','--name','fresh','--method','isdpo','--resume')['request']['mode']=='B'
    for flag,val in [('--timeout','7201'),('--max-updates','3'),('--max-batches','3'),('--max-generations','258'),('--max-generations','128'),('--train-gpus','0,1,2,4')]:
        cli('smoke','--name','bad','--method','isdpo',flag,val,code=3)
    cli('formal','--name','bad','--method','isdpo','--execute-formal',code=3)
    cli('formal','--name','bad','--method','isdpo','--family','sibling',code=3)
    cli('smoke','--name','bad','--method','isdpo','--execute-smoke',code=3)
    cli('smoke','--name','bad','--method','isdpo','--resume',code=2)
    assert timeline(budget(),[False]*64)==(2,0,257)
    assert timeline(budget(),[True]*64)==(2,2,257)
    assert timeline(budget(updates=1),[True]*64)==(1,1,129)
    assert timeline(budget(generations=256),[False]*64)==(1,0,129)
    assert timeline(budget(batches=1),[False]*64)==(1,0,129)
    mark('four_dry_runs_modes_guards_limits',limits=budget(),first_live='NOT_COVERED',actual_gpu='GPU_RUNTIME_PENDING')
def increments():
    w=work/'edit';checkout(root,w)
    assert not research.status(w)['dirty']
    f=w/'src/kbat/bikl.py';f.write_text(f.read_text()+'\n# Offline reproducibility fixture; no change to arithmetic.\n')
    dirty=research.status(w);dump(work/'changes.json',dirty)
    pkg=work/'revision.json';reject(lambda:research.export(w,pkg))
    assert dirty['dirty'] and not pkg.exists()
    git(w,'add','--','src/kbat/bikl.py')
    git(w,'-c','user.name=CPU Test','-c','user.email=test@localhost','-c','commit.gpgsign=false','commit','-q','-m','Local fixture')
    r=research.export(w,pkg);p=load(pkg)
    reject(lambda:research.install(root,pkg,'0'*64,work/'tests'))
    reject(lambda:research.inspect(w,p|dict(files={'requirements.txt':'new'})))
    reject(lambda:research.inspect(w,p|dict(files={'src/kbat/bikl.py':'import nonexisting_vendor'})))
    reject(lambda:research.inspect(w,p|dict(binding={})))
    fd=lock(root/'stage0c/control.lock')
    try:reject(lambda:research.install(root,pkg,r['sha256'],work/'tests'))
    finally:os.close(fd)
    info=research.install(root,pkg,r['sha256'],work/'tests')
    new=work/'updated';checkout(root,new)
    research.apply(new,load(work/'tests'/(r['revision']+'.json')))
    assert research.status(new)['revision']==r['revision'] and sha(new/'src/kbat/bikl.py')==sha(f)
    old=work/'rollback';checkout(root,old)
    assert research.status(old)['revision']==BASE and sha(old/'src/kbat/bikl.py')!=sha(f)
    mark('incremental_dirty_dependency_asset_lock_hash_roundtrip_rollback',delta=r,fixture=info)
def test():
    interface()
    increments()
    plan=cli('isd-plan');dump(work/'plan.json',plan)
    assert plan['steps']==64 and plan['presentations']==1024 and plan['logical']==8192 and plan['code']==BASE
    assert cli('isd-assets')['files']==4343
    ref=cat(root)/'reference'
    assert not train(ref).exists() and not list((xdir(ref)/'reward_cache').glob('*.json'))
    # Execute just the injected control clause against synthetic filesystem state.
    import ast,types
    src=xdir(ref)/'worktree/src/kbat/runtime.py'
    formal=src.with_name('stage0d_formal.py')
    from isd_adapt import pausable
    assert formal.read_text()==pausable(src)
    (work/'formal.diff').write_text(''.join(difflib.unified_diff(src.read_text().splitlines(True),formal.read_text().splitlines(True),'runtime.py','stage0d_formal.py')))
    boundary,=[n for n in ast.walk(ast.parse(formal.read_text())) if isinstance(n,ast.If) and 'KBAT_PAUSE_REQUEST' in ast.unparse(n.test)]
    scope=dict(os=types.SimpleNamespace(path=os.path,environ={'KBAT_PAUSE_REQUEST':str(work/'request')}),check=require)
    exec('def pause(history,step,dest):\n'+__import__('textwrap').indent(ast.unparse(boundary),'    '),scope)
    pause=scope['pause']
    assert pause([1],2,work)==None
    (work/'request').touch()
    assert pause([],1,work)==None
    reject(lambda:pause([1],2,work))
    (work/'commit-001.json').touch()
    assert pause([1],2,work)==dict(boundary=1)
    mark('committed_boundary_pause_gate')
    mark('fresh_protocol_plan_no_resume',plan=plan['config_sha'],slots=plan['logical'])
    full=(cat(root)/'resume.json').exists()
    if full:
        cross=cli('cross-check')
        assert cross['steps']==cross['updates']==2 and cross['next_batch']==3 and cross['ledger'][0]['reused']==128 and cross['ledger'][1]['physical']==128
        dump(work/'resume.json',cross)
        mark('real_checkpoint_1_2',sha256=cross['checkpoint'],next_batch=3)
    else:
        cli('cross-check',code=3)
        report['checks']['real_checkpoint_1_2']=dict(status='BLOCKED',reason='optional snapshot absent')
    old=work/'lab-source';new=work/'target-source'
    before=make(root,old,original=True);x=make(root,new,smoke=True)
    assert not train(new).exists()
    diff=[]
    for name in ('common4.py','stress.py','train_score.py','level1.py','audit.py','verify_grad.py','nm_worker.py'):
        f=x/('nm_worker_target.py' if name=='nm_worker.py' else name)
        diff.extend(difflib.unified_diff((before/name).read_text().splitlines(keepends=True),f.read_text().splitlines(keepends=True),name,f.name))
    (work/'adaptation.diff').write_text(''.join(diff))
    runtime=x/'worktree/src/kbat/runtime.py';limited=runtime.with_name('stage0d_limited.py')
    diff=difflib.unified_diff(runtime.read_text().splitlines(True),limited.read_text().splitlines(True),'runtime.py','stage0d_limited.py')
    (work/'bounded.diff').write_text(''.join(diff))
    code=limited.read_text()
    assert 'not permit(control,done,updates)' in code and 'save_model(' not in code and 'return dict(stage="reload"' in code
    assert (before/'worktree/src/kbat/runtime.py').read_bytes()==runtime.read_bytes()
    assert load(x/'migration.json')['smoke']
    seal=sealed(new,BASE,True)
    bad=x/'untracked_test.py';bad.write_text('# reject')
    reject(lambda:sealed(new,BASE,True,seal))
    bad.unlink()
    reject(lambda:sealed(new,BASE,False,seal))
    mark('source_integrity_formal_smoke_separation',runtime_sha=sha(runtime),smoke_sha=sha(limited))
    py=root/'runtime/env/bin/python'
    def run(*args):
        subprocess.run([py,'-IBu',*args],check=True,cwd=x,stdin=subprocess.DEVNULL,timeout=420)
    # No code path can invoke an uncached historical judgement in this test.
    run('-c',"""import sys,runpy
sys.path.insert(0,sys.argv[1]);import train_score
def forbid(*a,**kw):raise AssertionError('uncached historical score')
train_score.execute=forbid
runpy.run_path(sys.argv[1]+'/reuse.py',run_name='__main__')
""",x)
    run(x/'audit.py','--wiring');run(x/'test_cpu.py');run(x/'test_offline.py')
    (work/'empty.json').write_text('[]')
    run(x/'nm_worker_target.py',work/'empty.json','0')
    run('-c',"""import sys
sys.path[:0]=sys.argv[1:];import common4,target_helpers,level1,stress
from src.kbat import runtime,stage0d_limited
import torch
assert not torch.cuda.is_initialized() and common4.protocol()['commit']==common4.commit()
assert stage0d_limited.loop is not runtime.loop
""",x,x/'worktree',HERE)
    mark('offline_reference_tests',historical_answers=128,rewards=256,views=11840,judgements=0)
    for folder,n in [(old,'original'),(new,'portable')]:
        z=readcheck(root,folder,'science')
        dump(work/(n+'.json'),z)
        if n=='original':o=z
    assert o==z and len(o['schedule'])==65 and o['evaluation_count']==1480
    dump(work/'comparison.json',{k:dict(original_sha=uid(o[k]),portable_sha=uid(z[k]),exact=o[k]==z[k],max_abs_difference=0 if o[k]==z[k] else None) for k in o})
    mark('exact_science',fields=len(o),digest=uid(o))
    if full:
        # Check independent unbound branch reads the same two committed transactions.
        items=read_index(cat(root),'resume')['files']
        for k,v in items.items():
            f=old/k;f.parent.mkdir(exist_ok=True,parents=True)
            assert not f.exists()
            shutil.copyfile(obj(root,v),f);checked(f,v['sha'])
        orig=readcheck(root,old,'state');dump(work/'resume-original.json',orig)
        assert all(orig[k]==cross[k] for k in orig)
        d=train(old)
        for path in [d/'pending.pt',d/'PAUSE',d/'state-003.pt',d/'online/step-003/orphan.claim']:
            path.touch()
            try:reject(lambda:restart_guard(d))
            finally:path.unlink()
        reject(lambda:checked(d/'state-002.pt','0'*64))
        mark('resume_comparison_and_interrupted_transaction_rejection',ledger=uid(orig),steps=2)
    report['status']='CPU_PASS'
if __name__=='__main__':
    from isd_verify import restart_guard
    root=safe(sys.argv[1]);probes=os.getenv('KBAT_DENY_PROBES','')
    work=Path(tempfile.mkdtemp(dir=root,prefix='isd-cpu-'))
    print('ISD_CPU_REPORT',work,flush=True)
    begin=time.monotonic()
    report=dict(status='CPU_FAIL',checks={},gpu='GPU_RUNTIME_PENDING',Gemma='BLOCKED',training=0,generations=0,regraded=0)
    try:
        os.chdir(work);clean=env(root,work);os.environ.clear();os.environ.update(clean)
        report['landlock']=restrict(root,HERE,work)
        n=0
        for p in probes.split(':'):
            if not p:continue
            try:os.close(os.open(p,os.O_RDONLY))
            except PermissionError:n+=1
            else:raise AssertionError('external read succeeded')
        report['denied_probes']=n
        test()
    except BaseException:
        report['error']=traceback.format_exc();traceback.print_exc()
    finally:
        report['seconds']=round(time.monotonic()-begin,3)
        dump(work/'acceptance.json',report);print(report['status'],report['seconds'],flush=True)
    sys.exit(0 if report['status']=='CPU_PASS' else 1)
