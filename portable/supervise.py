"""One detached Linux subreaper per attempt. No daemon, service, queue or retry."""
import sys,os,ctypes,signal,subprocess,time,traceback,fcntl
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foundation import load,dump,event,require,HERE,Blocked

def children(parent):
    result=set()
    for f in Path('/proc',str(parent),'task').glob('*/children'):
        try:result.update(map(int,f.read_text().split()))
        except (FileNotFoundError,ProcessLookupError):pass
    return result

def owned():
    todo=[os.getpid()];found=set()
    while todo:
        for p in children(todo.pop()):
            if p not in found:
                found.add(p);todo.append(p)
    return found

def signal_owned(sig):
    # Pin the kernel task first. Reconfirm descent after opening the pidfd.
    for pid in sorted(owned(),reverse=True):
        try:
            fd=os.pidfd_open(pid)
            try:
                if pid in owned():
                    signal.pidfd_send_signal(fd,sig)
            finally:os.close(fd)
        except ProcessLookupError:pass

def drain():
    until=time.monotonic()+12
    while True:
        try:
            while os.waitpid(-1,os.WNOHANG)[0]:pass
        except ChildProcessError:return
        if time.monotonic()>until:raise RuntimeError('children still running after SIGKILL')
        signal_owned(signal.SIGKILL)
        time.sleep(.1)

def run(attempt,fd,runfd):
    opts=load(attempt/'request.json');token=opts['token']
    require(attempt.name==token and os.environ.pop('KBAT_TICKET',None)==token,'launcher ticket')
    for num,p in [(fd,Path(opts['root'])/'stage0c/control.lock'),(runfd,attempt.parent.parent/'run.lock')]:
        require(os.path.samestat(os.fstat(num),p.stat()),'wrong lock descriptor')
        fcntl.flock(num,fcntl.LOCK_EX|fcntl.LOCK_NB)
    require(ctypes.CDLL(None).prctl(36,1,0,0,0)==0,'Linux child subreaper required')
    require(hasattr(os,'pidfd_open') and hasattr(signal,'pidfd_send_signal'),'pidfd support required')
    probe=os.pidfd_open(os.getpid());os.close(probe)
    start=time.monotonic();stop=[];heart=attempt/'status.json'
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    for s in (signal.SIGTERM,signal.SIGINT):
        signal.signal(s,lambda *_:stop.append('signal'))
    state=dict(name=opts['name'],action=opts['action'],pid=os.getpid(),token=token,started=time.time(),status='STARTING',
               runtime='CPU_SIMULATION' if opts['action']=='simulate' else 'TARGET',retries=0)
    def pulse(**update):
        state.update(update,heartbeat=time.time(),elapsed=round(time.monotonic()-start,3))
        dump(heart,state)
    pulse()
    events=attempt/'events.jsonl'
    event(events,'started',pid=os.getpid(),timeout=opts['timeout'])
    proc=None;reason=None;rc=1;clean=False;final='FAILED'
    try:
        cmd=['/usr/bin/python3','-IB',str(HERE/'workflow.py'),str(attempt)]
        proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,env=dict(os.environ,KBAT_STAGE0C_JOB=token),
                              pass_fds=(fd,runfd),start_new_session=True)
        pulse(status='RUNNING',worker=proc.pid)
        soft=None;nextbeat=0
        while proc.poll() is None:
            now=time.monotonic()
            if reason is None:
                if stop or (attempt/'STOP').exists():reason='STOPPED'
                elif opts['timeout'] is not None and now-start>=opts['timeout']:reason='TIMED_OUT'
                if reason:
                    pulse(status='STOPPING',reason=reason)
                    event(events,'stopping',reason=reason)
                    soft=now
                    signal_owned(signal.SIGTERM)
            if reason and now-soft>=opts['grace']:signal_owned(signal.SIGKILL)
            if now>=nextbeat:
                pulse();nextbeat=now+1
            time.sleep(.1)
        rc=proc.returncode
        final=reason or ('SUCCEEDED' if rc==0 else 'BLOCKED' if rc==3 else 'NOT_COVERED' if rc==4 else 'PAUSED' if rc==5 and opts.get('method') in ('isdpo','isdpo-kbat') and (attempt/'paused.json').is_file() else 'FAILED')
    except BaseException:
        traceback.print_exc()
        if proc and proc.poll() is None:
            signal_owned(signal.SIGKILL)
            proc.wait(timeout=10)
    finally:
        try:
            drain()
            require(not owned(),'unreaped descendants')
            clean=True
        except Exception:
            final='CLEANUP_FAILED';traceback.print_exc()
        if opts['action'] in ('formal','smoke','gpu','nccl') and (attempt/'capacity.json').exists() and opts.get('platform')!='lab':
            try:
                from hardware import inventory
                # A failed resource release never authorizes a follow-up run.
                last=None
                for _ in range(6):
                    try:
                        actual=inventory(opts['ids'])
                        require({k:v['uuid'] for k,v in actual.items()}=={k:v['uuid'] for k,v in load(attempt/'capacity.json')['cards'].items()},'device mapping changed')
                        dump(attempt/'released.json',actual)
                        last=None;break
                    except Exception as e:
                        last=e;time.sleep(2);pulse(status='RELEASING')
                if last:raise last
            except Exception as exc:
                state['release_error']=str(exc)
                if final in ('SUCCEEDED','PAUSED'):final='RELEASE_UNVERIFIED'
        if final=='SUCCEEDED' and opts['action'] in ('gpu','shm','nccl'):
            try:
                from hardware import ticket
                ticket(Path(opts['root']),opts['action'],load(attempt/'capacity.json'),load(attempt/'gate.json'))
            except Exception:
                traceback.print_exc()
                final='FAILED'
        event(events,'exit',returncode=rc,status=final,children_clean=clean)
        pulse(status=final,ended=time.time(),returncode=rc,children_clean=clean)
    return 0 if final in ('SUCCEEDED','PAUSED') else 3 if final=='BLOCKED' else 4 if final=='NOT_COVERED' else 1

if __name__=='__main__':
    sys.exit(run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])))
