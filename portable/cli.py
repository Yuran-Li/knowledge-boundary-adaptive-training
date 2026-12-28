"""KBAT Stage 0D CLI. Public default is a read-only inspection or a plan."""
import os,sys,subprocess,json,time,secrets,argparse,signal,re,fcntl
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foundation import *
from limits import budget
import isd_assets as ia

def verify_tool():
    rows=(HERE/'PACKAGE.sha256').read_text().splitlines()
    for line in rows:
        h,f=line.split('  ')
        require((HERE/f).resolve().is_relative_to(HERE),'unsafe tool path')
        checked(HERE/f,h)
    require(len(rows)>15,'incomplete kit')

def parser():
    ap=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    ap.add_argument('--root',required=True,type=Path,help='restored Stage 0B deployment')
    ap.add_argument('--output',type=Path,help='separate experiment root (default ROOT/experiments)')
    actions=ap.add_subparsers(dest='action',required=True)
    for k in ('isd-assets','isd-plan','cross-check','isd-cpu'):
        p=actions.add_parser(k,allow_abbrev=False)
        if k=='isd-plan':p.add_argument('--revision',default=ia.BASE)
    p=actions.add_parser('research',allow_abbrev=False)
    ops=p.add_subparsers(dest='op',required=True)
    for op in ('checkout','status','export','install'):
        q=ops.add_parser(op,allow_abbrev=False)
        if op!='install':q.add_argument('--source',required=True,type=Path)
        if op in ('export','install'):q.add_argument('--package',required=True,type=Path)
        if op=='install':q.add_argument('--sha256',required=True)
        if op=='checkout':q.add_argument('--revision',default=ia.BASE)
    for k in ('preflight','shm','gpu','nccl','smoke','formal','simulate','status','logs','pause','stop','cpu','check-resume'):
        p=actions.add_parser(k,allow_abbrev=False)
        if k=='cpu':
            p.add_argument('--kit',type=Path,required=True,help='Stage 0B kit (including inputs/stage0a)')
            continue
        if k in ('status','logs','pause','stop','check-resume','formal','smoke','simulate'):
            p.add_argument('--name',required=True)
        if k in ('status','logs'):
            p.add_argument('--follow',action='store_true')
        if k in ('status','logs','pause','stop','check-resume'):continue
        p.add_argument('--background',action='store_true')
        p.add_argument('--timeout',type=int,default={'smoke':7200,'formal':0,'simulate':20}.get(k,1200))
        if k=='simulate':
            p.add_argument('--start-cpu',action='store_true')
            p.add_argument('--test-case',choices=['ok','fail','descendants','orphan'],default='ok')
            p.add_argument('--duration',type=float,default=.2)
            continue
        p.add_argument('--train-gpus',default='0,1,2,3')
        p.add_argument('--rollout-gpus',default='4,5,6,7')
        p.add_argument('--port',type=int,default=29537)
        p.add_argument('--confirm-exclusive-gpu',action='store_true',help='target only, enables device checks')
        if k in ('smoke','formal'):
            p.add_argument('--method',required=True,choices=(*METHODS,'isdpo'))
            p.add_argument('--revision')
            p.add_argument('--execute-'+k,action='store_true')
        if k=='smoke':
            p.add_argument('--max-updates',type=int,default=2)
            p.add_argument('--max-batches',type=int,default=2)
            p.add_argument('--max-generations',type=int,default=257)
        if k=='formal':
            p.add_argument('--resume',action='store_true')
            p.add_argument('--family',help='optional shared formal run ID for sibling arms')
    return ap

def valid_name(x):
    require(re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]{0,62}',x) and x not in ('qwen1024-phase2-native-minimal-b-g8-8k-level1-v1',),'invalid/reserved run name')
    return x

def current(folder):
    p=load(folder/'current.json')
    require(re.fullmatch('[a-f0-9]{32}',p['token']),'corrupt pointer')
    return safe(folder/'attempts'/p['token'])

def status(attempt):
    opts=load(attempt/'request.json')
    state=load(attempt/'status.json') if (attempt/'status.json').exists() else dict(status='STARTING',heartbeat=opts['submitted'])
    state['attempt']=str(attempt)
    if opts.get('checkout'):
        dest=Path(opts['checkout'])/'runs/train/1024'/opts.get('model',Q)/opts['family']/opts['method']
        if opts['method'] in ('isdpo','isdpo-kbat'):dest=ia.train(Path(opts['checkout']))
        commits=sorted(dest.glob('commit-???.json'))
        state['committed_batches']=len(commits)
        if commits:
            c=load(commits[-1]);state['updates']=c['updates'];state['checkpoint']=c['file']
        state['directory']=str(dest)
    if 'ended' not in state and time.time()-state['heartbeat']>15:
        state['warning']='STALE_HEARTBEAT'
    return state

def observe(a,folder):
    attempt=current(folder)
    if a.action=='pause':
        opts=load(attempt/'request.json')
        require(opts['action']=='formal' and opts['method']=='isdpo' and 'ended' not in status(attempt)
                and status(attempt)['committed_batches']<64,'only an active formal I-SDPO trainer')
        dump(attempt/'PAUSE_REQUEST',dict(time=time.time(),token=attempt.name))
        print('Requested a pause on the next committed boundary. Verify PAUSED before resuming.');return 0
    if a.action=='stop':
        require('ended' not in status(attempt),'already terminated')
        dump(attempt/'STOP',dict(requested=time.time(),token=attempt.name))
        print('Stop requested for this attempt only. The cloud instance keeps running.',attempt)
        return 0
    if a.action=='check-resume':
        opts=load(attempt/'request.json')
        require(opts['action']=='formal' and 'ended' in status(attempt),'only inactive formal jobs')
        if opts['method']=='isdpo':
            from isd_run import inspect_resume
            require(opts['root']==str(safe(a.root)),'wrong deployment')
            print(json.dumps(inspect_resume(safe(a.root),attempt,opts)));return 0
        from checkpoint import validate
        d=Path(status(attempt)['directory'])
        source(Path(opts['checkout']))
        print(json.dumps(validate(d,load(d/'plan.json'))));return 0
    offset=0
    while True:
        state=status(attempt)
        if a.action=='logs':
            with safe(attempt/'console.log').open(errors='replace') as f:
                f.seek(offset);print(f.read(),end='',flush=True);offset=f.tell()
        else:print(json.dumps(state,sort_keys=True),flush=True)
        if not a.follow or 'ended' in state:break
        time.sleep(1)
    return 0

def launch(root,out,options,bg):
    folder=safe(out/'runs'/options['name'])
    ctrl=safe(root/'stage0c')
    ctrl.mkdir(exist_ok=True,mode=0o700)
    fd=lock(ctrl/'control.lock')
    runfd=None
    try:
        folder.mkdir(mode=0o700,parents=True,exist_ok=True)
        runfd=lock(folder/'run.lock')
        if options['resume']:
            prev=current(folder)
            prior=load(prev/'request.json')
            require(prior['action']=='formal' and all(prior[k]==options[k] for k in ('method','family','root','checkout','ids')),'different job or deployment')
            old=status(prev)
            require(old['status']!='SUCCEEDED' and ('ended' in old or old.get('warning')=='STALE_HEARTBEAT'),'not an inactive formal run')
            from checkpoint import validate
            d=Path(old['directory'])
            if options.get('integrated'):
                require(prior.get('integrated') and all(prior.get(k)==options.get(k) for k in ('revision','platform','assets','model','python','operation','source','plan_sha')),'deployment drift')
                options['previous']=str(prev)
            elif prior['method']=='isdpo':
                from isd_run import inspect_resume
                require(prior['revision']==options['revision'],'revision mismatch')
                options['prior_state']=inspect_resume(root,prev,options)
                options['prior_seal']=load(prev/'binding.json')['seal']
                options['prior_device']=load(prev/'capacity.json')['binding']
            else:validate(d,load(d/'plan.json'))
        else:
            require(not (folder/'current.json').exists() and not (folder/'attempts').exists(),'duplicate run name, never auto-resumed')
        attempt=safe(folder/'attempts'/options['token'])
        attempt.mkdir(mode=0o700,parents=True)
        dump(attempt/'request.json',options)
        lab=options.get('integrated') and options.get('platform')=='lab'
        if lab and options['method'] not in ('isdpo','isdpo-kbat'):
            # A Lab worktree can be much longer than the AF_UNIX path limit.
            childenv=env(root,attempt)
            childenv['CUDA_VISIBLE_DEVICES']=','.join(options['ids'])
            childenv['TMPDIR']=tempfile.mkdtemp(prefix='kbat-',dir='/tmp')
            childenv.pop('KBAT_RUNTIME',None)
            for k in ('LD_LIBRARY_PATH','SLURM_JOB_GPUS','SLURM_STEP_GPUS','NVIDIA_VISIBLE_DEVICES'):
                if k in os.environ:childenv[k]=os.environ[k]
            if 'NVIDIA_VISIBLE_DEVICES' not in os.environ:childenv['NVIDIA_VISIBLE_DEVICES']='all'
        else:
            childenv=env(root,attempt,options['ids'])
        childenv['KBAT_TICKET']=options['token']
        if options['ids'] and 'CUDA_VISIBLE_DEVICES' in os.environ:
            childenv['KBAT_ORIGINAL_CUDA']=os.environ['CUDA_VISIBLE_DEVICES']
        cmd=['/usr/bin/python3','-IB',str(HERE/'supervise.py'),str(attempt),str(fd),str(runfd)]
        with (attempt/'console.log').open('xb') as log:
            dump(folder/'current.json',dict(token=attempt.name))
            try:
                proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                    cwd=attempt,start_new_session=True,pass_fds=(fd,runfd),env=childenv)
            except BaseException:
                dump(attempt/'status.json',dict(status='FAILED_TO_START',ended=time.time(),heartbeat=time.time()))
                raise
        print(json.dumps(dict(name=options['name'],attempt=str(attempt),supervisor=proc.pid)),flush=True)
    finally:
        if runfd is not None:os.close(runfd)
        os.close(fd)
    if bg:
        for _ in range(80):
            if proc.poll() is not None:break
            if (attempt/'status.json').exists():return 0
            time.sleep(.05)
        if proc.poll() is None:return 0
    try:rc=proc.wait()
    except KeyboardInterrupt:
        print('Supervisor remains detached. Use stop --name '+options['name']);return 130
    if (attempt/'status.json').exists():print(json.dumps(status(attempt),sort_keys=True))
    if (attempt/'gate.json').exists() and options['action'] in ('preflight','gpu','nccl','shm'):print(json.dumps(load(attempt/'gate.json'),sort_keys=True))
    return rc

def main():
    os.umask(0o077)
    verify_tool()
    flags=[x.split('=')[0] for x in sys.argv[1:] if x.startswith('--')]
    require(len(set(flags))==len(flags),'duplicate option')
    a=parser().parse_args()
    root=safe(a.root);out=safe(a.output or root/'experiments')
    require((root/'.kbat-stage0b').read_text().strip()==str(root),'not a restored deployment')
    for protected in (root/'runtime',root/'repo',root/'releases',root/'stage0c',HERE):
        require(not out.is_relative_to(protected) and not protected.is_relative_to(out),'overlaps protected data or tools')
    k=a.action
    if k=='research':
        from research import command
        for attr in ['source','package']:
            v=getattr(a,attr,None)
            if v:require(not any(safe(v).is_relative_to(base) for base in (root,out,HERE)),'use a separate development directory')
        command(root,a);return 0
    if k in ('isd-plan','isd-assets','cross-check'):
        tree=ia.reference(root,k=='cross-check')
        if k=='isd-assets':
            r=dict(status='CPU_PASS',files=len(ia.verify(root)),protocol=ia.PROTOCOL,revision=ia.BASE)
        elif k=='cross-check':
            r=ia.readcheck(root,tree,'state')
            r.update(scope='inspection only',cross_execution='BLOCKED',target='GPU_RUNTIME_PENDING')
        else:
            r=ia.readcheck(root,tree)
            if a.revision!=ia.BASE:
                from research import get_revision
                entry=get_revision(root,a.revision)
                require(entry['plan']['config_sha']==r['config_sha'],'alien configuration')
                r.update(code=a.revision,variant=True,changed=list(entry['files']),variant_package=entry['source_sha256'])
        print(json.dumps(r,sort_keys=True));return 0
    if k=='isd-cpu':return subprocess.call(['/usr/bin/python3','-IBu',HERE/'isd_cpu.py',root])
    if k=='cpu':
        kit=safe(a.kit)
        require(sha(kit/'SHA256SUMS.qwen')=='37c155917ac698ec50db085220be7101380d22ebf456d08c7199168557731e2d','unverified Stage 0B manifest')
        for line in (kit/'SHA256SUMS.qwen').read_text().splitlines():
            h,f=line.split('  ')
            if not f.startswith(('artifacts/','inputs/stage0a/artifacts/')):checked(kit/f,h)
        for step in ('verify_assets','verify_portable_cpu'):
            subprocess.run(['/bin/bash',kit/'scripts'/(step+'.sh'),'--root',root,'--mode','qwen'],check=True)
        subprocess.run(['/usr/bin/python3','-IB',HERE/'cpu_suite.py',root],check=True)
        if ia.cat(root).exists():return subprocess.call(['/usr/bin/python3','-IBu',HERE/'isd_cpu.py',root])
        return 0
    if k in ('status','pause','stop','logs','check-resume'):return observe(a,safe(out/'runs'/valid_name(a.name)))
    name=valid_name(getattr(a,'name',k+'-'+str(time.time_ns())))
    actual=getattr(a,'confirm_exclusive_gpu',False)
    ids=[] if k=='simulate' else gpu_ids(a.train_gpus,a.rollout_gpus)
    timeout=a.timeout
    require(timeout>0 or (k=='formal' and timeout==0),'positive time bound required')
    require(k!='smoke' or timeout<=10800,'smoke hard maximum is three hours')
    if k=='simulate':require(0<=a.duration<=60,'bad dummy duration')
    else:require(1024<=a.port<65536,'invalid port')
    if k in ('formal','smoke'):
        execute=getattr(a,'execute_'+k)
        require(execute==actual,'use both explicit execution and exclusive target confirmation')
    if k=='preflight' and not actual:
        from hardware import preflight
        print(json.dumps(preflight(root,out if out.exists() else root,ids,a.port,False),sort_keys=True));return 0
    family=valid_name(getattr(a,'family',None) or name)
    repo=out/k/family/'kbat' if k in ('smoke','formal') else None
    if repo:safe(repo)
    config=dict(root=str(root),output=str(out),name=name,family=family,action=k,checkout=str(repo) if repo else None,
        method=getattr(a,'method',None),formal=getattr(a,'execute_formal',False),resume=getattr(a,'resume',False),
        ids=ids,port=getattr(a,'port',None),confirmed=actual,timeout=timeout or None,grace=1 if k=='simulate' else 20,
        limits=budget(a.max_updates,a.max_batches,a.max_generations) if k=='smoke' else None)
    if config['method']=='isdpo':
        require(ia.cat(root).is_dir() and not getattr(a,'family',None),'I-SDPO assets and private run required')
        require(k!='smoke' or timeout<=7200,'I-SDPO hard maximum is two hours')
        config['revision']=a.revision or ia.BASE
        if config['revision']!=ia.BASE:
            from research import get_revision
            config['research_sha256']=get_revision(root,config['revision'])['source_sha256']
        config['mode']='B' if config['resume'] else 'A'
        config['first_shared']=128
        if k=='smoke':
            config['max_training_slots']=min(a.max_batches,(a.max_generations-1)//128)*128
            config['max_live_training']=config['max_training_slots']-128
    else:require(not getattr(a,'revision',None),'research commit only valid for I-SDPO')
    if k=='simulate':config.update(duration=a.duration,test_case=a.test_case)
    if not actual and not getattr(a,'start_cpu',False):
        print(json.dumps(dict(status='DRY_RUN',request=config,run=False,gpu='GPU_RUNTIME_PENDING'),sort_keys=True))
        return 0
    config.update(token=secrets.token_hex(16),submitted=time.time(),command=sys.argv[1:])
    return launch(root,out,config,a.background)

if __name__=='__main__':
    try:sys.exit(main())
    except (Blocked,FileNotFoundError) as e:print('BLOCKED',e,file=sys.stderr);sys.exit(3)
    except Exception as e:print('CPU_FAIL' if 'cpu' in sys.argv else 'FAILED',type(e).__name__,e,file=sys.stderr);sys.exit(1)
