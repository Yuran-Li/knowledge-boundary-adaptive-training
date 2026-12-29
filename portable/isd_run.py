"""Single-attempt workflow. Lab snapshots support inspection only, never implicit resume."""
import sys,os,subprocess,time,shutil
from pathlib import Path
from foundation import HERE,env,sha,dump,event,load,require,Blocked,safe
from isd_assets import ARM,BASE,train,xdir,cat,reference,verify,make,sealed,readcheck
from limits import budget
def inspect_resume(root,previous,options):
    tree=safe(options['checkout']);revision=options['revision']
    b=load(previous/'binding.json')
    require(b['revision']==revision and b['root']==str(root) and b['ids']==options['ids'],'incompatible binding')
    verify(root);sealed(tree,revision,False,b['seal'])
    x=xdir(tree);first=load(x/'first-target-preflight.json')
    require(first['status']=='PASS' and first['protocol_sha']==sha(x/'protocol.json') and first['commit']==revision and
            first['generated']==first['optimizer_steps']==0 and first['restored'],'missing first stress evidence')
    require(readcheck(root,tree)['code']==revision,'changed plan')
    return readcheck(root,tree,'state')
def run(root,attempt,opts):
    smoke=opts['action']=='smoke';tree=safe(opts['checkout']);x=xdir(tree);w=x/'worktree';d=train(tree)
    require(opts['method'] in ('isdpo','isdpo-kbat') and opts['confirmed'] and opts['formal']==(not smoke),'bad action')
    require(opts['action'] in ('formal','smoke') and opts['family']==opts['name'],'dedicated experiment only')
    rev=opts['revision'];py=root/'runtime/env/bin/python'
    if smoke:
        lim=budget(**opts['limits'])
        require(not opts['resume'] and 0<opts['timeout']<=7200,'bounded fresh smoke only')
    if opts['resume']:
        require(opts['prior_state']['status']=='CPU_PASS','missing CPU validation')
        sealed(tree,rev,False,opts['prior_seal'])
        require(load(attempt/'capacity.json')['binding']==opts['prior_device'],'local resume requires same target')
    else:
        make(root,tree,rev,smoke=smoke)
        if smoke:dump(x/'smoke-budget.json',lim)
        dump(x/'TAKEOVER.json',dict(ts=time.time(),supervisor=attempt.name,protocol_sha=sha(x/'protocol.json'),scope=opts['action'],revision=rev))
    require(readcheck(root,tree)['code']==rev,'invalid target plan')
    dump(attempt/'binding.json',dict(revision=rev,root=str(root),ids=opts['ids'],seal=sealed(tree,rev,smoke)))
    device=env(root,attempt,opts['ids'])
    if opts.get("split") == "second":
        cache = safe(Path(opts["output"]) / ".compiler")
        require(cache.is_dir() and attempt.is_relative_to(cache.parent), "missing isolated cache")
        device.update(XDG_CACHE_HOME=str(cache), VLLM_CACHE_ROOT=str(cache/"vllm"),
                      TRITON_CACHE_DIR=str(cache/"jit"), TORCHINDUCTOR_CACHE_DIR=str(cache/"torch"),
                      CUDA_CACHE_PATH=str(cache/"cuda"))
    device.update(KBAT_STAGE0C_JOB=opts['token'],KBAT_ASSIGNED=','.join(opts['ids']),KBAT_CHUNK='128',KBAT_WAVE='16')
    cpu=dict(device,CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='void')
    def spawn(cmd,host=False):
        require(not (attempt/'STOP').exists(),'stop requested')
        event(attempt/'events.jsonl','phase',command=list(map(str,cmd)),cpu=host)
        print('PHASE',*cmd,flush=True)
        return subprocess.Popen([py,'-IBu',*cmd],cwd=w,env=cpu if host else device)
    def step(cmd,host=False,peer=None):
        p=spawn(cmd,host)
        while p.poll() is None:
            if peer and peer.poll() not in (None,0):raise RuntimeError('scorer failed')
            time.sleep(1)
        require(p.returncode==0,'phase failure '+str(cmd))
    for f in ['PREFLIGHT.json','PREFLIGHT.md','evidence/stress.json']:
        if (x/f).exists():
            require(opts['resume'],'unexpected previous target receipt')
            (x/f).rename(attempt/('previous-'+Path(f).name))
    step([x/'stress.py'])
    pre=load(x/'PREFLIGHT.json')
    require(pre['protocol_sha']==sha(x/'protocol.json') and pre['status']=='PASS' and pre['restored'] and
        pre['optimizer_steps']==pre['scheduler_steps']==pre['generated']==0 and pre['commit']==rev and
        all(v['min_free']>=4096*1024**2 for v in pre['driver'].values()) and pre['direct']['cosine']>.9995 and
        pre['direct']['error']<=3e-7+.03*pre['direct']['reference_norm'] and pre['probability_max_error']<.8 and pre['probability_mean_error']<.16,
        'insufficient real stress evidence')
    if not opts['resume']:shutil.copyfile(x/'PREFLIGHT.json',x/'first-target-preflight.json')
    if opts.get("continuity",{}).get("restore"):
        # Stage data only after a clean make(), seal and fresh stress. Never reuse device tickets.
        step([Path(__file__).resolve().parents[1]/'research/continuity.py','install-isd','--attempt',attempt],True)
        if not (d/'commit-064.json').exists():require(readcheck(root,tree,'state')['status']=='CPU_PASS','restored transactions')
        step([Path(__file__).resolve().parents[1]/'research/continuity.py','install-tail','--attempt',attempt],True)
    if smoke:cpu['KBAT_BOUNDED_BATCHES']=str(min(lim['batches'],(lim['generations']-1)//128))
    peer=spawn([x/'train_score.py'],True)
    step([Path(__file__).with_name('isd_device.py'),attempt,'bounded' if smoke else 'formal'],peer=peer)
    if smoke:
        before=load(attempt/'bounded.json');n=before['steps']
        require(1<=n<=lim['batches'] and 0<=before['updates']<=lim['updates'] and n*128+1<=lim['generations'],'smoke overrun')
        deadline=time.monotonic()+300
        while not all((d/f'graded-4k-{i:03}.json').exists() for i in range(1,n+1)):
            require(peer.poll() is None and time.monotonic()<deadline,'4k drain failed')
            time.sleep(1)
        if n<int(cpu['KBAT_BOUNDED_BATCHES']) and peer.poll() is None:
            peer.terminate();require(peer.wait(15) in (-15,0),'score exit')
        else:require(peer.wait(30)==0,'score exit')
        state=readcheck(root,tree,'state',True);dump(attempt/'verified.json',state)
        if opts.get("split")=="first":
            require(n==1 and len(list(d.glob('commit-*.json')))==1 and not (d/'bound-002.json').exists()
                    and state['ledger'][0]['reused']==128 and not (d/'complete.json').exists(),"wrong pause")
            dump(attempt/'metrics.json',dict(status="BOUNDARY",batches=1,updates=before['updates'],
                distillation="COVERED" if state['ledger'][0]['D'] else "NOT_COVERED",
                optimizer="COVERED" if before["updates"] else "NOT_COVERED"))
            return
        if opts.get("split")=="second":
            ack=load(d/'recovery-sync-002.json')
            require(n==2 and ack['ranks']==4 and ack["step"]==2 and ack['sync_sha']==state['ledger'][0]['sync_sha']
                    and ack['version']==load(d/'commit-001.json')['version'] and
                    state['ledger'][1]['physical']==128 and state['ledger'][1]['rollout_sha']==ack['sync_sha'],"split LoRA continuity")
            prior,=d.glob("reload-001-*.json")
            first=load(prior)
            require(first["cursor"]==1 and first["rng_equal"] and first["optimizer_equal"] and
                    first["checkpoint"]==load(d/"commit-001.json")["sha"] and first["schedule"]["lr"]==load(d/"step-002.json")["lr"],"first reload failed")
            dump(attempt/'resume-proof.json',dict(sync=ack,reload=first,step=2,first_seed=100128,last_seed=100255))
        step([Path(__file__).with_name('isd_device.py'),attempt,'reload'])
        after=load(attempt/'reload.json');proof,=d.glob(f'reload-{n:03}-*.json');v=load(proof)
        require(v['rng_equal'] and v['optimizer_equal'] and v['checkpoint']==state['checkpoint'] and
            all(after[k]==before[k]==state[k] for k in ('steps','updates','version')) and
            before['ema']==after['ema']==state['ledger'][-1]['ema_sha'],'reload drift')
        step([Path(__file__).with_name('isd_device.py'),attempt,'eval'])
        ev=load(attempt/'eval.json')
        rows=state['ledger'];physical=sum(z['physical'] for z in rows)
        require(not (d/'complete.json').exists() and rows[0]['reused']==128 and ev['samples']==1 and n*128+1<=lim['generations'],'budget or artifact violation')
        flags=dict(SDPO=any(z['D'] for z in rows),GRPO=any(z['R'] for z in rows),
            teacher_KL_probability=any(z['raw_read'] for z in rows),live_training=physical>0,
            post_update=(n==2 and rows[0]['updated'] and rows[1]['physical']==128),EMA_optimizer=state['updates']>0)
        if opts.get("split")=="second":flags.update(first_update=rows[0]["updated"],first_distill=bool(rows[0]["D"]))
        result='GPU_SMOKE_PASS' if all(flags.values()) else 'NOT_COVERED'
        dump(attempt/'metrics.json',dict(status=result,batches=n,updates=state['updates'],training_slots=128*n,physical_training=physical,
            total_generations=physical+1,first_live='NOT_COVERED',branches={k:'COVERED' if v else 'NOT_COVERED' for k,v in flags.items()},
            evaluation=ev,reload=v,release='see supervisor status and released.json'))
        if result=='NOT_COVERED':sys.exit(4)
        return
    if (attempt/'boundary.json').exists():
        limit=load(attempt/'boundary.json')['boundary']
        deadline=time.monotonic()+3600
        while not all((d/f'graded-4k-{j:03}.json').is_file() for j in range(1,limit+1)):
            require(peer.poll() is None and time.monotonic()<deadline,'scorer did not drain')
            time.sleep(1)
        peer.terminate()
        require(peer.wait(30) in (-15,0),'score exit')
        state=readcheck(root,tree,'state')
        require(limit==state['steps'],'unexpected checkpoint')
        dump(attempt/'paused.json',state)
        sys.exit(5)
    require(opts['formal'] and peer.wait(14400)==0,'training scores incomplete')
    step(['-c','import sys;sys.path.insert(0,sys.argv[1]);import target_helpers as h;h.snapshot(sys.argv[2])',x,ARM],True)
    # Same Level 1 scope as the Lab controller, without its daemon or retry loop.
    peer=spawn([x/'level1.py','score',ARM],True)
    for stage in ('omni','first','rest'):
        if not (opts.get('continuity') and (x/'eval'/ARM/(stage+'.done')).exists()):step([x/'level1.py','generate',ARM,stage],peer=peer)
        if stage=='omni':
            flash=x/'eval'/ARM/'flash.json';until=time.monotonic()+14400
            while not flash.exists():
                require(peer.poll() is None and time.monotonic()<until,'Omni drain failed')
                time.sleep(2)
            (x/'QUICK.md').write_text('# Omni 500 首抽（计入 K）\n'+flash.read_text())
    require(peer.wait(14400)==0 and load(x/'eval'/ARM/'auto.done')['count']==2960,'Level 1 incomplete')
    for cmd in [['analysis.py'],['audit.py','--record'],['report.py'],['audit.py','--final']]:
        step([x/cmd[0],*cmd[1:]],True)
    require(load(x/'VALIDATION.json')['status']=='PASS','missing final evidence')
    dump(attempt/'formal-result.json',dict(validation=sha(x/'VALIDATION.json'),model=load(attempt/'model.json'),revision=rev))
