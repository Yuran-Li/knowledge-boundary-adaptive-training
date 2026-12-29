#!/usr/bin/python3
"""Single node Vast Stage 1 smoke only. Default: CPU plan. No queue, no formal action."""
import argparse,csv,fcntl,json,math,os,shutil,signal,socket,subprocess as sp,sys,time,traceback
from pathlib import Path
BASE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(BASE))
from research import source,accept,split,journal as journal
KIT=Path(sys.argv[sys.argv.index('--kit')+1]).resolve()
accept.kitcheck(KIT)
sys.path[:0]=[str(KIT),str(KIT/'portable')]
CURRENT=source.inspect()["commit"]
import preflight as early
from foundation import Blocked,require,safe,load,dump,sha,checked,event,GIB,Q
from cli import verify_tool
from isd_assets import train
from hardware import inventory
from memory_probe import memory,validate
ISD=sys.argv[sys.argv.index("--isdpo-method")+1]
METHODS={"grpo":1,"m1":1,"m1-f":2,ISD:2}
GATES=('preflight','shm','gpu','nccl')
CAP=dict(preflight=300,shm=760,gpu=420,nccl=450,grpo=3600,m1=3600,**{'m1-f':3600,ISD:3600})
MIN=dict(grpo=820,m1=630,**{'m1-f':1050,ISD:1100})
KEYS=list('01234567')
def parser():
    ap=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    ap.add_argument('--kit',required=True,type=Path)
    ap.add_argument('--isdpo-method',required=True,choices=['isdpo','isdpo-kbat'])
    ap.add_argument('command' ,nargs='?',default='plan',choices=['plan','run','status','stop'])
    ap.add_argument('--root',required=True,type=Path)
    ap.add_argument('--output',required=True,type=Path)
    ap.add_argument('--target-report',type=Path,help='JSON from preflight.py --target')
    ap.add_argument('--split-resume',choices=['first','second'])
    ap.add_argument('--smoke-id')
    ap.add_argument('--lab-copy',type=Path)
    ap.add_argument('--lab-receipt')
    ap.add_argument('--execute-smoke',action='store_true')
    ap.add_argument('--confirm-exclusive-gpu',action='store_true')
    ap.add_argument('--max-seconds',type=int,default=7200)
    ap.add_argument('--skip-isdpo-reason',help='explicit reason only if the I-SDPO-specific check cannot run')
    return ap
def parse(argv):
    flags=[k.split('=')[0] for k in argv if k.startswith('--')]
    require(len(set(flags))==len(flags),'duplicate flags')
    a=parser().parse_args(argv)
    require(a.root.is_absolute() and a.output.is_absolute(),'absolute paths required')
    a.root=safe(a.root);a.output=safe(a.output)
    for k in [a.root,KIT]:
        require(not a.output.is_relative_to(k) and not k.is_relative_to(a.output),'overlapping output')
    require(not KIT.is_relative_to(a.root) and not a.root.is_relative_to(KIT),'separate deployment and inputs')
    require(len(str(a.root).encode())<=56,'use a short deployment root for IPC')
    require(300<=a.max_seconds<=7200,'wall time must be 300..7200 seconds')
    if a.skip_isdpo_reason is not None:require(0<len(a.skip_isdpo_reason.strip())<=256,'missing/long I-SDPO reason')
    if a.split_resume:
        require(ISD==split.ARM and not a.skip_isdpo_reason and a.smoke_id,"split requires isdpo-kbat and Lab smoke id")
        journal.h(a.smoke_id)
        require(bool(a.lab_copy)==bool(a.lab_receipt) and
                (a.split_resume=="second" or not a.lab_copy) and
                (a.command!="run" or a.split_resume=="first" or a.lab_copy),"return arguments")
        if a.lab_copy:safe(a.lab_copy);journal.h(a.lab_receipt)
    else:require(not (a.lab_copy or a.lab_receipt or a.smoke_id),"explicit split mode required")
    if a.command=='run':
        require(a.execute_smoke and a.confirm_exclusive_gpu and a.target_report,'run requires both confirmations and --target-report')
        require(socket.gethostname().split('.')[0].lower()!='brandon','Lab GPU authorization revoked')
    else:require(not (a.execute_smoke or a.confirm_exclusive_gpu or a.target_report),'execution flags require run')
    return a
def plan(a):
    source.check_layer_pair(a.root, KIT)
    require((a.root/'.stage0d').read_text().strip()=='fresh' and (a.root/'.kbat-stage0b').read_text().strip()==str(a.root),'need fresh restored kit')
    verify_tool()
    jobs={k:dict(max_batches=v,max_updates=v,slots=128*v,training_live_max=128*v-(128 if k==ISD else 0),
                 history=128 if k==ISD else 0,eval_count=1,resume='reload after bounded batches')
          for k,v in METHODS.items() if not (a.skip_isdpo_reason and k==ISD)}
    if a.split_resume:
        jobs[ISD].update(resume="1 + Lab VERIFIED + 1",segment_limit=1,only_step=1 if a.split_resume=="first" else 2)
    n=sum(v['max_batches'] for v in jobs.values())
    require(n<=6,'invalid budget')
    return dict(**(dict(split=a.split_resume,smoke_id=a.smoke_id,remaining_batch_ceiling=5 if a.split_resume=="first" else 1) if a.split_resume else {}),commit=CURRENT,status='GPU_RUNTIME_PENDING',gates=GATES,methods=jobs,max_batches=n,max_updates=n,max_seconds=a.max_seconds,method_cap_seconds=3600,
                skip_reason=a.skip_isdpo_reason,formal=False,retries=0,train=[0,1,2,3],rollout=[4,5,6,7],
                prompt_count=16,answers_each=8,max_new_tokens=8192,temperature=1.0,top_p=.95,top_k=20,full_schedule_steps=64,
                root=str(a.root),output=str(a.output),cpu_receipt=(a.root/'.stage1-cpu.json').is_file())
def command(a,k,seconds,execute=False):
    require(k in GATES or k in METHODS,'unknown stage')
    if k in METHODS:
        return [sys.executable,"-IB",str(BASE/"research/smoke.py"),str(a.root),str(a.output),k,
                str(seconds),"execute" if execute else "plan",CURRENT,str(KIT)]
    cmd=['/bin/bash',str(KIT/'portable/kbatctl'),'--root',str(a.root),'--output',str(a.output),k]
    if execute:cmd+=['--confirm-exclusive-gpu']
    return cmd+['--timeout',str(seconds)]
def cpu_receipt(t):
    return accept.fixed_receipt(t)
def admission(a):
    require(a.command=='run' and a.execute_smoke and a.confirm_exclusive_gpu,'explicit run only')
    require(socket.gethostname().split('.')[0].lower()!='brandon','Lab execution prohibited')
    r=load(a.target_report)
    require(r.get('schema')=='kbat.preflight/1' and r.get('target') is True and r.get('status')=='TARGET_CAPACITY_PASS'
            and r.get('device_queries') and not r['errors'] and r['device_inventory']=='PASS','missing target capacity pass')
    require(0<=time.time()-r['time']<86400,'stale capacity check')
    require(r['system']['boot']==Path('/proc/sys/kernel/random/boot_id').read_text().strip() and
            r['system']['namespaces']=={k:os.readlink('/proc/self/ns/'+k) for k in ('mnt','ipc','pid','net')},'changed host or container')
    early.check_cards(r['cards'],[],os.environ)
    return {v[0]:(v[1],v[6]) for v in r['cards']}
def resources(a,want):
    m=memory();validate(m,72*GIB)
    require(shutil.disk_usage(a.output).free>=30*GIB,'insufficient disk')
    cards=inventory(KEYS)
    require({i:(v['uuid'],v['driver']) for i,v in cards.items()}==want,'device/driver binding changed')
    require(all(v['free']>0 for v in cards.values()),'framebuffer')
    return dict(memory=m,cards=cards,at=time.time())
def budget(key,left):
    available=min(CAP[key],int(left)-105)
    require(available>=MIN.get(key,120),'insufficient remaining wall time')
    return available
def stamp(t,o):
    # A failed/partial session consumes this admission. Never replay committed batches.
    require(not o.exists() and not (t/'.stage1-started').exists(),'deployment already used or output exists')
    o.mkdir(parents=True,mode=0o700,exist_ok=False)
    with (t/'.stage1-started').open('x') as f:json.dump(dict(output=str(o),time=time.time()),f)
def stop_active(o):
    for f in (o/'runs').glob('*/attempts/*/status.json'):
        if 'ended' not in load(f):
            require(safe(f).is_relative_to(o),'foreign attempt')
            (f.parent/'STOP').touch(exist_ok=True)
def sample(a,mainpid):
    todo=[str(mainpid)];seen=set();pss=0
    while todo:
        pid=todo.pop()
        if pid in seen:continue
        seen.add(pid)
        d=Path('/proc',pid)
        try:
            todo.extend((d/'task'/pid/'children').read_text().split())
            for line in (d/'smaps_rollup').read_text().splitlines():
                if line.startswith('Pss:'):pss+=int(line.split()[1]);break
        except OSError:pass
    return dict(time=time.time(),pss_kib=pss or None,shm_bytes=shutil.disk_usage('/dev/shm').used,
                gpu_mib={i:int(v) for i,v in early.query('gpu=index,memory.used')})
def summary(a,k,path):
    s=load(path/'status.json')
    r=dict(stage=k,attempt=str(path),status=s['status'],seconds=s['elapsed'],children_clean=s['children_clean'])
    require('ended' in s and s['children_clean'] and not s.get('release_error'),'cleanup unverified')
    if k in METHODS:
        if (path/'metrics.json').is_file():r['metrics']=load(path/'metrics.json')
        req=load(path/'request.json')
        require(req["method"]==k and req["commit"]==CURRENT and req["action"]=="smoke" and not req["formal"],"legacy or wrong arm")
        repo=Path(req['checkout'])
        dest=train(repo) if k==ISD else repo/'runs/train/1024'/Q/('s1-'+k)/k
        require(not (dest/'complete.json').exists() and not (dest/'final').exists(),'formal artifact in smoke')
        r['claims']=len(list(dest.glob('online/*/*.claim')))
        r['entered']=len(list(dest.glob('bound-*.json')))
        steps=[]
        for c in sorted(dest.glob('commit-???.json')):
            item=load(c);p=dest/('step-%03d.json'%item['step']);checked(p,item['row'])
            x=load(p)
            require(x['finite'] and all(math.isfinite(x[f]) for f in ['lr','norm','delta_l2']) and
                    (x['loss'] is None or math.isfinite(x['loss'])) and x['devices']==8 and x['online']==128,'invalid committed step')
            steps.append({n:x[n] for n in ['step','lr','next_lr','updated','updates','actions','before','post_version','rollout_sha','sync_sha','loss','norm','delta_l2','generation_s','update_s','generated_tokens','finite']})
        n=len(steps);u=sum(int(v['updated']) for v in steps)
        require(u<=n<=METHODS[k] and r['entered']<=METHODS[k] and r['claims']<=128*(METHODS[k]-int(k==ISD)),'budget violation')
        r.update(batches=n,updates=u,steps=steps,rollout_s=sum(v['generation_s'] for v in steps),update_s=sum(v['update_s'] for v in steps))
        if s['status']=='SUCCEEDED':
            m=r['metrics']
            if k==ISD and a.split_resume=="first":
                require(n==m["batches"]==1 and m["status"]=="BOUNDARY" and m["updates"]==u and r["claims"]==0 and
                        (path/"released.json").is_file() and len(load(path/"verified.json")["ledger"])==1,"invalid split boundary")
                return r
            require(m['status']=='GPU_SMOKE_PASS' and m['updates']==u and n==m['batches']==METHODS[k] and
                    r['claims']==128*(n-int(k==ISD)) and (path/'released.json').is_file(),'missing smoke evidence')
            if n==2:require(m['evaluation']['samples']==1 and m['reload']['optimizer_equal'] and m['reload']['rng_equal'],'eval/reload')
            if k==ISD:
                v=load(path/'verified.json')
                require(v['ledger'][0]['reused']==128 and v['ledger'][1]['physical']==128,'I-SDPO provenance')
            if u<n or (k in ('m1','m1-f') and not all(m['actions'].get(z) for z in ('GRPO','OPSD'))):r['status']='NOT_COVERED'
    return r
def account(state):
    stages=dict(state["stages"])
    if "boundary_stage" in state and stages.get(ISD,{}).get("batches",0)<1:
        stages[ISD]=state["boundary_stage"]
    for k in METHODS:
        row=stages.get(k,{})
        require(0<=row.get("updates",0)<=row.get("batches",0)<=METHODS[k],"budget overrun")
    state["batches_committed"]=sum(z.get("batches",0) for z in stages.values())
    state["updates_committed"]=sum(z.get("updates",0) for z in stages.values())
    require(state["batches_committed"]<=6 and state["updates_committed"]<=6,"overrun")


def released(probe, remaining, blocked):
    # Only the post-exit NVML snapshot may settle. Never relaunch a job.
    until=time.monotonic()+min(30,max(0,remaining()-12))
    while True:
        try:
            return probe()
        except blocked as exc:
            if not str(exc).startswith('busy or low framebuffer ') or time.monotonic()+2>until:
                raise
            time.sleep(2)


def perform(a,k,want,state,remaining):
    o=a.output;log=o/'logs';e=o/'evidence';stage=e/k;stage.mkdir()
    require(not (o/'STOP').exists(),'stopped')
    dump(stage/'before.json',resources(a,want))
    timeout=budget(k,remaining())
    cmd=command(a,k,timeout,True)
    dump(stage/'command.json',cmd)
    # kbatctl detaches its own supervisor. The CLI waits for the verified terminal state.
    with (log/(k+'.out')).open('x') as out,(log/(k+'.err')).open('x') as err,(stage/'samples.jsonl').open('x') as sm:
        child=sp.Popen(cmd,stdout=out,stderr=err,stdin=sp.DEVNULL,start_new_session=True)
        peaks={};path=None;last_change=time.monotonic();last_size=-1
        while child.poll() is None:
            if (o/'STOP').exists() or remaining()<=85:stop_active(o)
            if remaining()<10:raise Blocked('deadline, supervisor has been asked to stop')
            if memory()['headroom']<32*GIB:(o/'STOP').touch();stop_active(o)
            if path is None:
                lines=(log/(k+'.out')).read_text().splitlines()
                if lines:
                    path=safe(json.loads(lines[0])['attempt'])
                    require(path.is_relative_to(o/'runs'),'invalid child output')
                    state['current_log']=str(path/'console.log')
            if path is not None:
                size=(path/'console.log').stat().st_size
                if size!=last_size:
                    last_size=size;last_change=time.monotonic()
                state['console_bytes']=size
                st=path/'status.json'
                if st.exists() and time.time()-load(st)['heartbeat']>90:
                    (o/'STOP').touch();stop_active(o);state['error']='stale supervisor heartbeat'
            state.update(remaining_seconds=int(remaining()),heartbeat=time.time());dump(o/'status.json',state)
            try:
                v=sample(a,child.pid);print(json.dumps(v),file=sm,flush=True)
                if any(v['gpu_mib'].values()) and v['gpu_mib']!=state.get('last_gpu_mib'):
                    last_change=time.monotonic()
                state.update(last_gpu_mib=v['gpu_mib'],quiet_seconds=int(time.monotonic()-last_change))
                if state['quiet_seconds']>1200:
                    (o/'STOP').touch();stop_active(o);state['error']='no device or log progress'
                for label,val in [('train_mib',max(v['gpu_mib'][str(i)] for i in range(4))),('rollout_mib',max(v['gpu_mib'][str(i)] for i in range(4,8))),
                                  ('shm_gib',v['shm_bytes']/2**30),('pss_gib',v['pss_kib']/2**20 if v['pss_kib'] else None)]:
                    if val is not None:peaks[label]=max(peaks.get(label,0),val)
            except Exception as ex:print('telemetry unavailable',ex,file=err,flush=True)
            try:child.wait(3)
            except sp.TimeoutExpired:pass
    if path is None:
        lines=(log/(k+'.out')).read_text().splitlines()
        require(lines,'launcher did not return an attempt, inspect logs/'+k+'.err')
        path=safe(json.loads(lines[0])['attempt'])
        require(path.is_relative_to(o/'runs'),'invalid attempt path')
    d=summary(a,k,path);d['peaks']=peaks;d['returncode']=child.returncode
    if (path/'gate.json').is_file() and k in GATES:dump(stage/'gate.json',load(path/'gate.json'))
    if (path/'released.json').is_file():dump(stage/'released.json',load(path/'released.json'))
    # Commit accounting before probing release. A post-exit NVML exception
    # must not erase a controller-verified transaction.
    d['released']=False
    state['stages'][k]=d
    account(state)
    dump(stage/'result.json',d);dump(o/'status.json',state)
    require(child.returncode==0 or d['status']!='SUCCEEDED','unconfirmed launcher exit')
    dump(stage/'after.json',released(lambda:resources(a,want),remaining,Blocked))
    d['released']=True;dump(stage/'result.json',d)
    return d
def finish(a,s):
    o=a.output
    s.update(ended=time.time(),seconds=time.monotonic()-s['start_monotonic'])
    account(s)
    dump(o/'status.json',s);dump(o/'GPU_RUNTIME_RESULTS.json',s)
    with (o/'GPU_MEMORY_AND_SPEED.csv').open('x') as f:
        w=csv.writer(f);w.writerow('stage status seconds batches updates rollout_s update_s train_mib rollout_mib pss_gib shm_gib released'.split())
        lines=['|方法|状态|已提交批次|更新|资源释放|','|---|---|---|---|---|']
        for k in (*GATES,*METHODS):
            v=s['stages'].get(k,{});status=v.get('status','BLOCKED')
            w.writerow([k,status,*[v.get(t) for t in ['seconds','batches','updates','rollout_s','update_s']],*[v.get('peaks',{}).get(t) for t in ['train_mib','rollout_mib','pss_gib','shm_gib']],v.get('released')])
            if k in METHODS:lines.append('|'+k+'|'+status+'|'+str(v.get('batches','—'))+'|'+str(v.get('updates','—'))+'|'+str(v.get('released','—'))+'|')
    lines+=['','Stage 1 结束状态为 '+s['status']+'。仅统计已核实步骤。方法级回执、采样峰值及未覆盖分支见 GPU_RUNTIME_RESULTS.json 和 evidence。','本次仅限 smoke，不能据此推断完整训练统计等价。',s.get('error','')]
    (o/'STAGE1_REPORT.md').write_text('\n'.join(lines)+'\n')
    files=[o/n for n in ['status.json','GPU_RUNTIME_RESULTS.json','GPU_MEMORY_AND_SPEED.csv','STAGE1_REPORT.md','plan.json']]
    files+=[p for p in (o/'evidence').rglob('*') if p.is_file()]
    files+=[p for p in (o/'runs').glob('*/attempts/*/*') if p.is_file() and p.suffix in ('.json','.jsonl','.log')]
    (o/'RESULTS.sha256').write_text(''.join(sha(f)+'  '+str(f.relative_to(o))+'\n' for f in sorted(files)))
def execute(a,p):
    t=a.root;o=a.output
    cpu=cpu_receipt(t);want=admission(a)
    proof=load(t/"v2-cpu"/(CURRENT+".json"))
    checked(Path(proof["path"]),proof["sha256"])
    doc=load(Path(proof["path"]))
    require(doc["source"]["commit"]==CURRENT and doc["status"]=="CPU_PASS" and
            set(doc["components"]["plans"])=={"grpo","m1","m1-f","isdpo","isdpo-kbat"},"v2 CPU acceptance required")
    if a.split_resume!="second":require(not (t/'.stage1-started').exists(),'already admitted')
    with (t/'.s1-validation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return transaction(a,p,cpu,want)
def transaction(a,p,cpu,want):
    t=a.root;o=a.output
    early_report=load(a.target_report)
    second=a.split_resume=="second"
    if a.split_resume:
        require(o.parent==Path("/workspace") and t.parent==Path("/workspace"),"split needs separate direct /workspace children")
        if second:
            budget_doc=journal.get(split.HOME/"budget")
            require((budget_doc["id"],budget_doc["root"],budget_doc["out"],budget_doc["commit"],budget_doc["allocation"])==
                    (a.smoke_id,str(t),str(o),CURRENT,json.loads(json.dumps(want))),"moved deployment or device")
            anchor=journal.get(split.HOME/"boundary")
            require(load(t/'.stage1-started')["output"]==str(o) and not (o/'STOP').exists() and
                    load(o/'status.json')["status"]=="WAIT_LAB_VERIFIED" and not (split.HOME/"slot-5").exists(),"not resumable")
            split.inactive(Path(anchor["attempt"]))
            split.check_return(budget_doc,anchor,a.lab_copy,a.lab_receipt)
            previous=load(o/"status.json")["stages"]
            require(sum(r.get("batches",0) for r in previous.values())==5 and len(previous)==8,"missing receipts")
            a.output=Path(str(o)+".return")
            a.output.mkdir(mode=0o700,exist_ok=False)
            journal.put(split.HOME/"resumed",dict(receipt=a.lab_receipt,point=anchor["point"]),True)
            cache=a.output/".compiler"
            cache.mkdir(mode=0o700)
            split.isolate(o,[t,BASE,KIT,split.HOME,a.output,a.lab_copy],cache)
            o=a.output
        else:
            budget_doc=split.create(split.HOME,a.smoke_id,t,o,CURRENT,a.max_seconds,json.loads(json.dumps(want)))
            stamp(t,o)
    else:stamp(t,o)
    for k in ('logs','evidence'):(o/k).mkdir()
    dump(o/'plan.json',p);dump(o/'evidence/cpu.json',cpu);dump(o/'evidence/preflight.json',early_report)
    start=time.monotonic();s=dict(status='RUNNING',started=time.time(),start_monotonic=start,max_seconds=a.max_seconds,stages={},pid=os.getpid())
    remaining=lambda:a.max_seconds-(time.monotonic()-start)
    if a.split_resume:
        s.update(split=a.split_resume,smoke_id=a.smoke_id,started=budget_doc["started"],
                 start_monotonic=budget_doc["start_monotonic"],deadline=budget_doc["deadline"],max_seconds=budget_doc["max_seconds"])
        remaining=lambda:min(s["deadline"]-time.time(),s["max_seconds"]+s["start_monotonic"]-time.monotonic())
        if second:
            s["boundary_stage"]=previous[ISD]
            s.update(original_output=budget_doc["out"],point=anchor["point"],receipt=a.lab_receipt,restore=str(a.lab_copy),
                     stages={k:r for k,r in previous.items() if k!=ISD})
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    for sig in [signal.SIGINT,signal.SIGTERM]:signal.signal(sig,lambda *_:(o/'STOP').touch())
    try:
        for k in ((ISD,) if second else (*GATES,*p['methods'])):
            s.update(current=k,current_log=None,heartbeat=time.time());dump(o/'status.json',s)
            d=perform(a,k,want,s,remaining);s['stages'][k]=d
            if k == 'preflight' and d['status'] == 'SUCCEEDED':
                from research.runtime_gate import smoke_start
                smoke_start(t, o, KIT/'portable', load(Path(d['attempt'])/'capacity.json'))
            dump(o/'status.json',s)
            if (o/'STOP').exists():s['status']='STOPPED';break
            if a.split_resume and k!=ISD and d["status"]=="NOT_COVERED" and d.get("released") and d.get("batches")==METHODS.get(k) and d.get("metrics",{}).get("status")=="GPU_SMOKE_PASS":continue
            if d['status']!='SUCCEEDED':
                s['status']=d['status'];break
        else:
            s['status']='PASS' if len(s['stages'])==8 and all(r['status']=='SUCCEEDED' for r in s['stages'].values()) else 'PARTIAL'
            if a.split_resume=="first":
                anchor=split.close_first(Path(d["attempt"]),o/"exports")
                journal.put(split.HOME/"boundary",anchor,True)
                s.update(status="WAIT_LAB_VERIFIED",lab=anchor)
            if a.split_resume:split.remaining(budget_doc)
    except BaseException as ex:
        s.update(status='BLOCKED' if isinstance(ex,Blocked) else 'FAILED',error=str(ex))
        stop_active(o);(o/'logs/exception.txt').write_text(traceback.format_exc())
    finally:finish(a,s)
    print(s['status'],o/'STAGE1_REPORT.md',flush=True)
    return 0 if s['status'] in ('PASS','WAIT_LAB_VERIFIED') else 3
def main(argv):
    os.umask(0o077);a=parse(argv)
    if a.command in ('status','stop'):
        require(load(a.root/'.stage1-started')['output']==str(a.output),'unrelated output')
        s=load(a.output/'status.json')
        if a.command=='stop':
            require('ended' not in s,'already ended')
            (a.output/'STOP').touch();stop_active(a.output)
            print('Stop requested for this Stage 1 run only. The instance remains billable.')
        else:print(json.dumps({k:v for k,v in s.items() if k!='stages'}|{'stages':{k:v['status'] for k,v in s['stages'].items()}},indent=2))
        return 0
    p=plan(a)
    if a.command=='plan':
        for k in p['methods']:
            doc=json.loads(sp.check_output(command(a,k,CAP[k]),text=True))
            p["methods"][k].update(mixed=doc["request"]["mixed"],scientific_id=doc["request"]["scientific_id"])
            require(doc['status']=='DRY_RUN' and not doc['run'] and not doc['request']['formal'],'unsafe plan')
        print(json.dumps(p,indent=2));return 0
    return execute(a,p)
if __name__=='__main__':
    try:sys.exit(main(sys.argv[1:]))
    except (Blocked,OSError,ValueError,KeyError,sp.SubprocessError) as exc:
        print('BLOCKED',exc,file=sys.stderr);sys.exit(3)
