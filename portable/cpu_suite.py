"""Real CPU acceptance. No GPU controls are exercised, even when CUDA is installed."""
from pathlib import Path
import os,sys,signal,time,subprocess,traceback,socket,ast,tempfile,json,shutil,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foundation import *
from limits import budget,permit,timeline
from derive import derive,diff
from workflow import stages
from checkpoint import validate
from memory_probe import capacity,exchange,validate as validate_memory
from hardware import inspect_cards,port_free
from cpu_isolate import restrict

def reject(fn):
    try:fn()
    except (Blocked,ValueError,FileNotFoundError):return
    raise AssertionError('unexpected success')

def criterion(name,**data):
    result['checks'][name]=dict(status='CPU_PASS',**data)
    print('CPU_PASS',name,flush=True)

def cli(*args,rc=0,limit=90):
    p=subprocess.run([HERE/'kbatctl','--root',root,'--output',out,*args],capture_output=True,text=True,timeout=limit)
    assert p.returncode==rc,(args,p.returncode,p.stdout[-600:],p.stderr[-600:])
    return p.stdout

def path(name):
    d=out/'runs'/name
    return d/'attempts'/load(d/'current.json')['token']

def wait(name,desired,timeout=20):
    stop=time.monotonic()+timeout
    while time.monotonic()<stop:
        try:
            r=load(path(name)/'status.json')
            if r['status']==desired:
                if 'ended' in r:assert r['children_clean'] and r['retries']==0
                return r
            if 'ended' in r:raise AssertionError(r)
        except (Blocked,FileNotFoundError):pass
        time.sleep(.1)
    raise AssertionError('status timeout '+name+' '+desired)

def test_supervisor():
    assert not out.exists()
    for method in METHODS:
        x=json.loads(cli('smoke','--name','explicit','--method',method))
        assert x['status']=='DRY_RUN' and x['request']['limits']==budget() and not x['run']
    assert json.loads(cli('formal','--name','prod','--method','m1'))['status']=='DRY_RUN'
    assert json.loads(cli('shm'))['status']=='DRY_RUN'
    assert not out.exists()
    for args in (['--max-updates','3'],['--max-batches','3'],['--max-generations','258'],['--max-generations','128'],
                 ['--timeout','0'],['--rollout-gpus','3,4,5,6'],['--train-gpus','2,1,0'],['--execute-smoke'],['--confirm-exclusive-gpu']):
        cli('smoke','--name','deny','--method','grpo',*args,rc=3)
    cli('smoke','--name','deny','--method','m1','--execute-formal',rc=2)
    cli('formal','--name','deny','--method','m1','--execute-formal',rc=3)
    cli('simulate','--name','../escape',rc=3)
    assert not out.exists()
    criterion('default_dry_run_and_invalid_parameters')
    opts=['simulate','--name','detached','--duration','4','--start-cpu','--background']
    # This process owns a new session. Hang it up after its detached launcher returned.
    client=subprocess.Popen(['/usr/bin/python3','-IB','-c',
        'import subprocess,sys,time;subprocess.run(sys.argv[1:],check=True);print("READY",flush=True);time.sleep(20)',
        HERE/'kbatctl','--root',root,'--output',out,*opts],start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    try:
        assert 'supervisor' in client.stdout.readline()
        assert client.stdout.readline().strip()=='READY'
        first=wait('detached','RUNNING')
        assert os.getsid(first['pid'])==first['pid']!=client.pid
        client.send_signal(signal.SIGHUP)
        assert client.wait(timeout=5)==-signal.SIGHUP
        cli('simulate','--name','overlap','--start-cpu',rc=3)
        time.sleep(1.15)
        after=wait('detached','RUNNING')
        assert after['heartbeat']>first['heartbeat']
        end=wait('detached','SUCCEEDED')
    finally:
        if client.poll() is None:client.kill();client.wait()
    assert 'CPU DUMMY END' in cli('logs','--name','detached') and 'SUCCEEDED' in cli('status','--name','detached')
    assert [json.loads(s)['event'] for s in (path('detached')/'events.jsonl').read_text().splitlines()]==['started','exit']
    cli(*opts,rc=3)
    criterion('ssh_hangup_detach_heartbeat_mutex_duplicate_and_log',elapsed=end['elapsed'])
    # A stale lock inode with a fake PID is not a held kernel lock.
    lf=root/'stage0c/control.lock'
    # Never edit the live lock. Check the retained inode and a separate stale fixture.
    stale=work/'stale.lock';stale.write_text('old process')
    holder=subprocess.Popen(['/usr/bin/python3','-IB','-c','import fcntl,sys,time;f=open(sys.argv[1]);fcntl.flock(f,fcntl.LOCK_EX);print("locked",flush=True);time.sleep(30)',stale],stdout=subprocess.PIPE)
    assert holder.stdout.readline().strip()==b'locked'
    try:reject(lambda:lock(stale))
    finally:holder.kill();holder.wait()
    os.close(lock(stale));assert lf.is_file()
    cli('simulate','--name','crash','--test-case','fail','--start-cpu',rc=1)
    assert wait('crash','FAILED')['returncode']!=0
    assert 'controlled CPU dummy failure' in cli('logs','--name','crash')
    cli('simulate','--name','orphan','--test-case','orphan','--start-cpu',rc=1)
    wait('orphan','FAILED')
    assert not Path('/proc',str(load(path('orphan')/'child.json')['pid'])).exists()
    criterion('crash_subreaper_orphan_and_stale_lock')
    guard=subprocess.Popen(['/usr/bin/python3','-IB','-c','import time;time.sleep(60)'],start_new_session=True)
    try:
        for name,end in [('cancel','STOPPED'),('bounded','TIMED_OUT')]:
            cli('simulate','--start-cpu','--background','--test-case','descendants','--duration','30',
                '--name',name,'--timeout','2' if name=='bounded' else '15')
            wait(name,'RUNNING')
            expire=time.monotonic()+5
            while not (path(name)/'child.json').exists() and time.monotonic()<expire:time.sleep(.05)
            kid=load(path(name)/'child.json')['pid']
            if name=='cancel':
                time.sleep(.25);cli('stop','--name',name)
            wait(name,end)
            assert guard.poll() is None and not Path('/proc',str(kid)).exists()
            cli('stop','--name',name,rc=3)
        cli('simulate','--name','after','--start-cpu')
        wait('after','SUCCEEDED')
    finally:
        guard.terminate();guard.wait()
    criterion('safe_stop_timeout_descendants_unrelated_survives_lock_release')

def test_ckpt():
    d=work/'checkpoint-fixture';d.mkdir()
    cfg={'steps':64,'initial':'initial'}
    plan=dict(config=cfg,steps=64,mode='new',directory=str(d),committed_slots=0,uncommitted=8192)
    dump(d/'plan.json',plan)
    reject(lambda:validate(d,plan))
    keys=[str(i) for i in range(128)]
    def put(f,x):
        dump(d/f,x);return sha(d/f)
    score=dict(step=1)
    put('score-001.json',score)
    reward=put('graded-001.json',dict(auto=put('auto-001.json',{}),request=uid(score)))
    row=put('step-001.json',dict(keys=keys,step=1,updated=True,updates=1,online=128,scoring_sha=reward,
        binding_sha=put('bound-001.json',dict(keys=keys)),sync_sha=put('online/step-002/adapter_model.safetensors',{'fixture':'no tensors'}),
        before='initial',post_version='new'))
    c=dict(step=1,file='state-001.pt',sha=put('state-001.pt',{'fixture':'not a real checkpoint'}),
           version='new',before='initial',row=row,plan=uid(plan),updated=True,updates=1,scoring=reward)
    put('commit-001.json',c)
    assert validate(d,plan)['updates']==1
    for field,v in [('before','wrong'),('sha','0'*64),('row','0'*64),('scoring','wrong'),('plan','wrong'),('file','../other.pt')]:
        put('commit-001.json',c|{field:v});reject(lambda:validate(d,plan))
    put('commit-001.json',c)
    reject(lambda:validate(d,plan|{'config':{}}))
    for f in ['pending.pt','complete.json','step-002.json','commit-003.json','online/step-001/lost.claim']:
        put(f,{});reject(lambda:validate(d,plan));(d/f).unlink()
    (d/'state-001.pt').write_bytes(b'changed')
    reject(lambda:validate(d,plan))
    criterion('checkpoint_chain_and_negative_fixtures',real_tensor_reload='GPU_RUNTIME_PENDING')

def test_limits():
    a=budget();assert timeline(a,[True]*64)==(2,2,257)
    assert timeline(a,[False]*64)==(2,0,257)
    assert timeline(budget(1,2,257),[True]*64)==(1,1,129)
    assert timeline(budget(1,2,257),[False,True]*32)==(2,1,257)
    assert timeline(budget(2,1,257),[False]*64)==(1,0,129)
    assert timeline(budget(2,2,256),[True]*64)==(1,1,129)
    assert stages('smoke')==('bounded','reload','eval') and 'formal' not in stages('smoke')
    f=root/'repo/kbat/src/kbat/baseline/runtime.py'
    src=derive(f);tree=ast.parse(src)
    loop=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='loop')
    batches=next(x for x in ast.walk(loop) if isinstance(x,ast.For) and 'enumerate(batches' in ast.unparse(x.iter))
    assert 'not permit' in ast.unparse(batches.body[0]) and isinstance(batches.body[0].body[0],ast.Break)
    assert 'opt.step()' in ast.unparse(batches) and 'diagnostics(dest, cfg, completed)' in src
    assert 'return dict(phase="reload"' in src and 'write(dest / "complete.json"' not in src
    assert 'end = len(batches)' in src and 'schedule(cfg, updates)' in src
    (work/'smoke.diff').write_text(diff(f))
    criterion('smoke_budgets_early_exit_and_no_formal_export',production_schedule_steps=64)

def test_devices():
    assert [capacity(n*GIB) for n in (95,96,127,128)]==['BLOCKED','RECHECK','RECHECK','CAPACITY_ONLY']
    m=dict(shm_free=96*GIB,headroom=104*GIB,cgroup=[True],shm_inodes=100)
    validate_memory(m,72*GIB)
    for bad in [dict(shm_free=95*GIB),dict(headroom=103*GIB),dict(cgroup=[])]:reject(lambda:validate_memory(m|bad,72*GIB))
    ids=list('01234567');lines=[[i,'uuid'+i,'L40S','pci'+i,'46000','45800','200','550.54.15','8.9','0'] for i in ids]
    assert len(inspect_cards(lines,[],ids,{}))==8
    reject(lambda:inspect_cards(lines,[['uuid0','1']],ids,{}))
    reject(lambda:inspect_cards(lines,[],ids,{'CUDA_VISIBLE_DEVICES':'0,1'}))
    for k,v in [(2,'wrong'),(4,'12000'),(5,'128'),(7,'535.10'),(8,'8.0'),(9,'1')]:
        bad=[r[:] for r in lines];bad[0][k]=v;reject(lambda:inspect_cards(bad,[],ids,{}))
    with socket.socket() as s:
        s.bind(('127.0.0.1',0));port=s.getsockname()[1]
        reject(lambda:port_free(port))
    port_free(port)
    initial=len(os.listdir('/proc/self/fd'))
    result_ipc=exchange()
    reject(lambda:exchange(timeout=.15,stall=True))
    assert len(os.listdir('/proc/self/fd'))==initial
    criterion('synthetic_device_rules_ports_capacity_4MiB_IPC_timeout_cleanup',ipc=result_ipc)

def run():
    test_supervisor()
    test_ckpt();test_limits();test_devices()
    from hardware import ticket,need
    example=work/'gate-fixture'
    report=dict(binding='synthetic-only')
    reject(lambda:need(example,report,['shm']))
    for gate in ('shm','gpu','nccl'):ticket(example,gate,report,dict(fixture=True))
    need(example,report,['shm','gpu','nccl'])
    reject(lambda:need(example,dict(binding='different'),['gpu']))
    seal=example/'stage0c/checks/shm.json'
    dump(seal,load(seal)|dict(time=0))
    reject(lambda:need(example,report,['shm']))
    criterion('reject_missing_changed_expired_gate_fixtures')
    report=json.loads(cli('preflight'))
    assert report['gpu']=='GPU_RUNTIME_PENDING' and not report['device_queries'] and report['identity']['verified']==2297
    dump(work/'cpu-preflight.json',report)
    criterion('real_CPU_preflight_no_device_query',stage0a_capacity_return=report['stage0a'])
    repo=work/'checkout'
    checkout(repo)
    child=env(root,work)
    child['KBAT_DATA_ROOT']=str(private_view(root))
    subprocess.run([root/'runtime/env/bin/python','-IB',HERE/'identity_test.py',work],check=True,env=child,cwd=repo,timeout=150)
    evidence=load(work/'identity.json')
    assert len(evidence['plans'])==3
    criterion('real_3_plans_model_identity_original_handoff_and_eval_selection',commit=evidence['commit'])
    assert not (out/'formal').exists() and not (out/'smoke').exists()
    result.update(status='CPU_PASS',gpu='GPU_RUNTIME_PENDING',Gemma='BLOCKED',gpu_smoke='NOT_COVERED')

if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    os.umask(0o077)
    base=safe(root/'stage0c')
    base.mkdir(mode=0o700,exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix='portable-cpu-',dir=root))
    out=work/'sandbox'
    start=time.monotonic()
    result=dict(status='CPU_FAIL',checks={},directory=str(work),real_training=0,real_generations=0)
    print('CPU_REPORT',work,flush=True)
    try:
        from cpu_isolate import restrict
        # Only this test installation and public system dependencies remain accessible.
        probes=os.getenv('KBAT_DENY_PROBES','')
        os.chdir(work);clean=env(root,work)
        os.environ.clear();os.environ.update(clean)
        result['landlock']=restrict(root,HERE,work)
        negatives=[]
        for x in probes.split(':'):
            if not x:continue
            try:os.close(os.open(x,os.O_RDONLY))
            except PermissionError:negatives.append('EACCES')
            else:raise AssertionError('unexpected access')
        result['negative_probes']=negatives
        run()
    except BaseException:
        result['error']=traceback.format_exc()
        traceback.print_exc()
    finally:
        result['seconds']=round(time.monotonic()-start,3)
        dump(work/'acceptance.json',result);print(result['status'],result['seconds'],flush=True)
    sys.exit(0 if result['status']=='CPU_PASS' else 1)
