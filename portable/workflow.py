"""The supervisor owns this process and every child. No fallback to full training."""
import sys,os,subprocess,signal,time,ctypes,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foundation import HERE,Q,load,dump,event,require,env,checkout,private_view,source,safe,Blocked
from limits import budget
from derive import derive

def dummy(attempt,opts):
    print('CPU DUMMY START',opts['test_case'],flush=True)
    case=opts['test_case']
    if case=='fail':raise RuntimeError('controlled CPU dummy failure')
    if case in ('descendants','orphan'):
        child=subprocess.Popen(['/usr/bin/python3','-IB','-c',
              'import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN);print("DUMMY GRANDCHILD",flush=True);time.sleep(60)'],start_new_session=True)
        dump(attempt/'child.json',dict(pid=child.pid))
        if case=='orphan':
            time.sleep(.2)
            raise RuntimeError('controlled parent failure')
    time.sleep(opts['duration'])
    print('CPU DUMMY END',flush=True)

def stages(action):
    if action=='smoke':return ('bounded','reload','eval')
    if action=='formal':return ('formal',)
    raise Blocked('unknown job type')

def main(attempt):
    opts=load(attempt/'request.json')
    require(os.getenv('KBAT_STAGE0C_JOB')==opts['token']==attempt.name,'invalid job ticket')
    parent=os.getppid()
    require(ctypes.CDLL(None).prctl(1,signal.SIGKILL,0,0,0)==0 and os.getppid()==parent and parent>1,'missing supervisor')
    action=opts['action']
    if action=='simulate':
        require(not os.environ.get('CUDA_VISIBLE_DEVICES'),'GPU visible to dummy')
        dummy(attempt,opts);return
    require(opts['confirmed'] and action in ('preflight','gpu','shm','nccl','formal','smoke'),'explicit target confirmation')
    root=Path(opts['root'])
    if opts.get("integrated"):
        require((action=="formal" and opts['formal'] and not opts.get('limits')) or
                (action=="smoke" and not opts['formal'] and not opts['resume'] and opts.get('limits') and opts['platform']=='vast'),'wrong authorization')
        script=HERE.parent/'research/job.py'
        os.execv(opts['python'],[opts['python'],'-IB',str(script),str(attempt)])
    from hardware import gate
    result=gate(root,attempt,opts)
    dump(attempt/'gate.json',result)
    print('target check',action, result,flush=True)
    if action not in ('formal','smoke'):return
    if opts.get('method')=='isdpo':
        from isd_run import run
        run(root,attempt,opts)
        return
    private=private_view(root)
    repo=safe(opts['checkout'])
    repo.parent.mkdir(parents=True,exist_ok=True)
    checkout(repo)
    if action=='smoke':
        lim=budget(**opts['limits'])
        runtime=repo/'src/kbat/baseline/runtime.py'
        code=derive(runtime)
        with runtime.with_name('stage0c_smoke.py').open('x') as f:f.write(code)
        dump(repo/'runs/smoke-limits.json',lim)
    else:
        require(opts['formal'] and not opts['limits'],'explicit formal only')
    local=env(root,attempt,opts['ids'])
    local.update(KBAT_STAGE0C_JOB=opts['token'],KBAT_DATA_ROOT=str(private))
    for phase in stages(action):
        require(not (attempt/'STOP').exists(),'stop requested')
        event(attempt/'events.jsonl','phase',phase=phase)
        print('PHASE',phase,flush=True)
        p=subprocess.run([root/'runtime/env/bin/python','-IB',HERE/'job.py',attempt,phase],cwd=repo,env=local)
        if p.returncode:
            if (attempt/'metrics.json').exists() and load(attempt/'metrics.json')['status']=='NOT_COVERED':sys.exit(4)
            raise RuntimeError('stage failed '+phase+' exit '+str(p.returncode))
    if action=='smoke':
        metrics=load(attempt/'metrics.json')
        require(metrics['total_generations']<=lim['generations'] and metrics['updates']<=lim['updates'] and
                metrics['batches']<=lim['batches'] and metrics['status']=='GPU_SMOKE_PASS','invalid smoke evidence')
    else:require((attempt/'formal-result.json').is_file(),'missing final export')

if __name__=='__main__':
    try:main(Path(sys.argv[1]))
    except Blocked as exc:
        print('BLOCKED',exc,flush=True);sys.exit(3)
