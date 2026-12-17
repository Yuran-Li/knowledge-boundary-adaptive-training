"""Opt-in monitor for one sealed D2 worktree. Never attach to legacy services."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
LOG=ROOT/'logs'
STATE=LOG/'recovery.json'
HOLD=ROOT/'recovery/PAUSE'
UNIT=None
DELAYS=(60,180,600)
# Never propagate the login environment, API credentials or a development PYTHONPATH.
ENV_KEYS=("PATH HF_HOME KBAT_PYTHON KBAT_RUN_DIR KBAT_ROOT KBAT_RUNS KBAT_HISTORY "
          "KBAT_MODEL KBAT_DATA KBAT_SHARED_R1 KBAT_VERIFIER KBAT_VERIFY_PYTHON "
          "KBAT_REFERENCE_REVIEW KBAT_REFERENCE_FIXES KBAT_ROSTER KBAT_OMNI "
          "KBAT_OMNI_GRADER KBAT_SMOKE_ID KBAT_FLAGS KBAT_BIN KBAT_TMP").split()

def identity():
    tree=ROOT.parents[3]
    run=tree.parent
    if (tree.name!='workspace' or not (tree/'.git').is_file() or
        run.parent!=Path(os.environ['KBAT_RUNS']).resolve() or
        tree.is_relative_to(Path(os.environ['KBAT_HISTORY']).resolve()) or
        any(Path(os.environ[k]).resolve()!=tree for k in ['KBAT_RUN_DIR','KBAT_ROOT'])):
        raise ValueError('not an isolated worktree')
    receipt=json.loads((run/'run.json').read_text())
    if (receipt['run_id']!=run.name or receipt['arm']!='D2' or receipt['dirty'] or
        receipt['workspace']!='workspace' or receipt['config_sha256']!=hashfile(ROOT/'config.yaml') or
        receipt['commit']!=command('git','-C',str(tree),'rev-parse','HEAD').strip() or
        command('git','-C',str(tree),'status','--porcelain','--','*.py','*.sh').strip()):
        raise ValueError('D2 run receipt or code mismatch')
    return 'kbat-d2-'+hashlib.sha256(str(tree).encode()).hexdigest()[:24]+'.service'

def check_live(u):
    if (u.get('WorkingDirectory')!=str(ROOT) or
        not re.fullmatch('[0-9a-f]{32}',u.get('InvocationID','')) or
        not u.get('MainPID','').isdigit() or int(u['MainPID'])<=0):
        raise ValueError('not this D2 service')
    proc=Path('/proc')/u['MainPID']
    if (proc/'cwd').resolve(strict=True)!=ROOT or not any(
        f.resolve()==ROOT/'run.lock' for f in (proc/'fd').iterdir()):
        raise ValueError('service does not own this worktree lock')
    argv=(proc/'cmdline').read_bytes().decode().rstrip('\0').split('\0')
    if len(argv)<2 or argv[-1]!='run5.py' or Path(argv[0]).resolve()!=Path(os.environ['KBAT_PYTHON']).resolve():
        raise ValueError('unexpected entry point')
    env=dict(v.split('=',1) for v in (proc/'environ').read_bytes().decode().split('\0') if '=' in v)
    if any(env.get(k)!=os.environ.get(k) for k in ENV_KEYS) or 'CUDA_VISIBLE_DEVICES' in env or any(
            env.get(k) for k in ('PYTHONPATH','PYTHONHOME')):
        raise ValueError('service environment mismatch or restricted GPU allocation')

def write(file,data):
    tmp=file.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
    tmp.replace(file)

def note(state,event,**info):
    rec=dict(time=time.strftime('%Y-%m-%d %H:%M:%S %Z'),event=event,**info)
    with (LOG/'recovery.jsonl').open('a') as stream:
        print(json.dumps(rec),file=stream)
    state.update(last=rec)
    write(STATE,state)
    print(rec,flush=True)

def command(*argv):
    return subprocess.check_output(argv,text=True,timeout=30,stderr=subprocess.STDOUT)

def unit():
    fields=command('systemctl','--user','show',UNIT,'-p','ActiveState,InvocationID,MainPID,SubState,LoadState,WorkingDirectory')
    return dict(line.split('=',1) for line in fields.splitlines() if '=' in line)

def snapshot():
    return {p.name:p.stat().st_size for p in LOG.glob('*.log')}

def evidence(offsets):
    chunks={}
    for p in LOG.glob('*.log'):
        size=p.stat().st_size
        start=offsets.get(p.name,0)
        if start==size:continue
        with p.open('rb') as f:
            f.seek(max(start if start<size else 0,size-131072))
            chunks[p.name]=f.read().decode(errors='replace')
    return chunks

def progress():
    # Never infer a committed update from metrics, which precede the atomic .pt replace.
    ck=ROOT/'formal/D/latest.pt'
    return [int((ROOT/'tests/gpu.json').exists()),ck.stat().st_mtime_ns if ck.exists() else 0,
            int((ROOT/'tests/training.json').exists()),
            sum(1 for _ in (ROOT/'evaluation').glob('*/*/*.timing')),
            sum(1 for _ in (ROOT/'evaluation').glob('*/*/*.grades'))]

def classify(logs,journal):
    if re.search(r'\b(?:Stopping|Stopped)\b|status=15/TERM|status=2/INT',journal):
        return 'stopped'
    if "Failed with result '" not in journal:
        return 'unconfirmed_exit'
    text='\n'.join(logs.values())
    # Only the exact frozen evaluation/smoke device assertion is admission control.
    pat=r"assert os\.environ\['CUDA_VISIBLE_DEVICES'\] in available\(\)\s*(?:[\^~ ]+\n)?AssertionError(?=\n|$)"
    clean=re.sub(pat,'GPU_RECHECK_BUSY',text)
    if re.search(r'AssertionError|nonfinite|non-finite|NaN detected|FloatingPointError|JSONDecodeError|UnpicklingError|invalid checkpoint|size mismatch|data corruption|PermissionError|illegal memory access|device-side assert|checksum mismatch|hash mismatch|SyntaxError|ModuleNotFoundError|KeyError|IndexError|TypeError|NameError',clean,re.I):
        return 'integrity_or_code'
    if 'GPU_RECHECK_BUSY' in clean or 'generation GPU was acquired by another workload' in clean:
        return 'device_race'
    if 'nvidia-smi' in clean and 'CalledProcessError' in clean:
        return 'driver'
    if re.search(r'CUDA out of memory|CUDA error: out of memory|No available memory for the cache blocks|free memory on device.*less than desired|CUDA-capable device\(s\) is/are busy',clean,re.I):
        return 'gpu_memory'
    if re.search(r'Address already in use|EADDRINUSE|DistNetworkError|NCCL.*(?:timed out|timeout|connection reset)|Connection reset by peer|Connection refused|socket timeout',clean,re.I):
        return 'distributed'
    if re.search(r'(?:triton|torchinductor|vllm/torch_compile_cache).{0,250}(?:file too short|invalid ELF header|bad marshal data|corrupt)',clean,re.I):
        return 'compiler_cache'
    if re.search(r'No space left on device|Disk quota exceeded|Stale file handle|Resource temporarily unavailable|Temporary failure in name resolution|Too many open files',clean,re.I):
        return 'system_resources'
    if "Failed with result 'oom-kill'" in journal:
        return 'host_memory'
    return 'unknown'

RECOVERABLE={'device_race','driver','gpu_memory','distributed','compiler_cache','system_resources','host_memory'}

def hashfile(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def seal():
    frozen=json.loads((ROOT/'frozen_code.json').read_text())
    expected_names={p.name for p in ROOT.glob('*.py') if p.name not in ['analysis6.py','training_audit.py','run5.py']}
    if not frozen or set(frozen)!=expected_names:
        raise ValueError('frozen file set changed')
    for name,expected in frozen.items():
        if hashfile(ROOT/name)!=expected:raise ValueError('frozen hash failed: '+name)
    history=Path(os.environ['KBAT_HISTORY'])/'experiments/numina15_boundary_r2/guidance_learning_pilot/phase5a_kbat'
    files={'r1_freeze':hashfile(history/'freeze.json'),'receipt':hashfile(ROOT.parents[3].parent/'run.json'),
           'environment':hashlib.sha256(json.dumps([os.environ[k] for k in ENV_KEYS]).encode()).hexdigest()}
    return files | {name:hashfile(ROOT/name) for name in ['run5.py','reproduce.sh','launch_eval.sh','protocol.json','frozen_code.json','cohort_seal.json','r1_opsd.jsonl','tests/cpu.json','config.yaml','c2_cache_sha.json']}

def unlocked():
    with (ROOT/'run.lock').open('r') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return False
        return True

def safe_to_resume(state):
    if identity()!=UNIT or state['unit']!=UNIT:raise ValueError('run identity changed')
    if not re.fullmatch('[0-9a-f]{32}',state['invocation']):raise ValueError('bad invocation')
    if not (0<=state['attempts']<len(DELAYS) and 0<=state['total']<12 and state['reason'] in RECOVERABLE):
        raise ValueError('retry not authorized')
    if any(a<b for a,b in zip(progress(),state['progress'])):raise ValueError('progress regressed')
    if state['seal']!=seal():raise ValueError('launch or protocol hash changed')
    if not unlocked():raise ValueError('existing D2 lock')
    d=ROOT/'formal/D'
    if (d/'latest.pt').exists() and not (ROOT/'tests/gpu.json').exists():raise ValueError('missing smoke receipt')
    if not (d/'latest.pt').exists() and (state['progress'][1] or any(d.glob('periodic-*.pt')) or
        (d/'round2.pt').exists() or any(p.parent.name!='0251' for p in d.glob('batches/*/metrics.json'))):
        raise ValueError('committed training progress without latest.pt')
    if (ROOT/'tests/training.json').exists() and not (d/'round2.pt').exists():
        raise ValueError('training receipt without final checkpoint')
    if (ROOT/'tests/gpu.json').exists():
        g=json.loads((ROOT/'tests/gpu.json').read_text())
        if not g['passed'] or not g['restored'] or g['fork']!=json.loads((ROOT/'protocol.json').read_text())['checkpoint_sha']:
            raise ValueError('invalid smoke receipt')

def launch(state):
    # Reuse the exact sealed entry point, its flock and all admission checks.
    argv=['systemd-run','--user','--unit='+UNIT,'--collect','--description=Phase 6A D2 recovery',
          '--working-directory='+str(ROOT),'--property=UMask=0077',
          '--setenv=PYTHONPATH=','--setenv=PYTHONHOME=', *['--setenv='+k for k in ENV_KEYS]]
    if state.get('private_cache'):
        if not re.fullmatch(r'cache-[0-9]+',state['private_cache']):raise ValueError('bad cache path')
        folder=ROOT/'recovery'/state['private_cache']
        if folder.is_symlink():raise ValueError('unsafe cache path')
        folder.mkdir(exist_ok=True)
        for var,name in [('TRITON_CACHE_DIR','triton'),('TORCHINDUCTOR_CACHE_DIR','inductor'),('VLLM_CACHE_ROOT','vllm')]:
            argv.append('--setenv='+var+'='+str(folder/name))
    argv.extend(['/bin/bash',str(ROOT/'reproduce.sh'),'full'])
    return command(*argv).strip()

def journal(since,invocation):
    if not re.fullmatch('[0-9a-f]{32}',invocation):raise ValueError('bad invocation')
    return command('journalctl','--user','--no-pager','--since','@'+str(since),'-o','cat',
                   '_SYSTEMD_INVOCATION_ID='+invocation,'+','USER_INVOCATION_ID='+invocation,
                   '+','INVOCATION_ID='+invocation)

def loop():
    if (ROOT/'completion.json').exists() or HOLD.exists():return
    if STATE.exists():
        s=json.loads(STATE.read_text())
        if not re.fullmatch('[0-9a-f]{32}',s['invocation']):raise ValueError('bad invocation')
        if s['unit']!=UNIT or s['seal']!=seal():raise ValueError('guard state mismatch')
        if s['last']['event'] in ('blocked','stopped','complete'):return
    else:
        u=unit()
        if u.get('ActiveState')!='active' or not u.get('InvocationID') or unlocked():
            raise RuntimeError('cannot attach to live D2')
        check_live(u)
        s=dict(unit=UNIT,invocation=u['InvocationID'],since=int(time.time()),offsets=snapshot(),progress=progress(),
               attempts=0,total=0,seal=seal(),next_try=0)
        note(s,'attached',pid=u['MainPID'],unit=UNIT)
    while True:
        if HOLD.exists():note(s,'stopped',reason='PAUSE flag');return
        if (ROOT/'completion.json').exists():note(s,'complete');return
        u=unit()
        if u.get('ActiveState') in ('active','activating','deactivating','reloading'):
            if u.get('InvocationID') and u['InvocationID']!=s['invocation']:
                if not s.get('launching'):note(s,'stopped',reason='external replacement');return
                if u.get('ActiveState')!='active':
                    time.sleep(2);continue
                check_live(u)
                s.update(invocation=u['InvocationID'],launching=False,next_try=0)
                note(s,'resumed',pid=u.get('MainPID'))
            time.sleep(30)
            continue
        if u.get('ActiveState') not in ('inactive','failed'):
            raise RuntimeError('cannot establish service state')
        if not s['next_try']:
            if s.get('launching'):
                note(s,'blocked',reason='relaunch could not be confirmed');return
            logs=evidence(s['offsets'])
            j=journal(s['since'],s['invocation'])
            reason=classify(logs,j)
            pr=progress()
            if any(a<b for a,b in zip(pr,s['progress'])):
                note(s,'blocked',reason='progress regressed');return
            if pr!=s['progress']:s['attempts']=0
            s['progress']=pr
            file=LOG/f"incident-{s['invocation']}.json"
            write(file,dict(reason=reason,logs=sorted(logs),progress=pr))
            if reason=='stopped':note(s,'stopped',reason=reason);return
            if reason not in RECOVERABLE or s['attempts']>=len(DELAYS) or s['total']>=12:
                note(s,'blocked',reason=reason,incident=file.name,attempts=s['attempts']);return
            s['reason']=reason
            s['next_try']=time.time()+DELAYS[s['attempts']]
            note(s,'backoff',reason=reason,delay=DELAYS[s['attempts']],incident=file.name)
        if time.time()<s['next_try']:
            time.sleep(max(0,min(30,s['next_try']-time.time())));continue
        if s['reason']=='system_resources' and shutil.disk_usage(ROOT).free<10*1024**3:
            time.sleep(120);continue
        try:safe_to_resume(s)
        except (KeyError,OSError,ValueError) as exc:
            note(s,'blocked',reason=str(exc));return
        if HOLD.exists() or (ROOT/'completion.json').exists():continue
        if unit().get('LoadState')!='not-found':
            note(s,'blocked',reason='prior unit still loaded');return
        s['attempts']+=1
        s['total']+=1
        if s['reason']=='compiler_cache':s['private_cache']='cache-'+str(s['total'])
        s.update(launching=True,since=int(time.time()),offsets=snapshot(),next_try=0)
        note(s,'relaunch',reason=s['reason'],attempt=s['attempts'])
        launch(s)
        time.sleep(2)

def main():
    import argparse
    global UNIT
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--unit-name',action='store_true',help='print only, no service calls')
    mode.add_argument('--attach',action='store_true',help='monitor this active D2 unit and enable bounded recovery')
    args=p.parse_args()
    os.umask(0o077)
    UNIT=identity()
    if args.unit_name:
        print(UNIT);return
    if not all(os.environ.get(k) for k in ENV_KEYS):
        raise ValueError('incomplete run environment')
    if any(os.environ.get(k) for k in ('PYTHONHOME','PYTHONPATH')) or 'CUDA_VISIBLE_DEVICES' in os.environ:
        raise ValueError('implicit imports or device restrictions require manual recovery')
    if LOG.is_symlink() or (ROOT/'recovery').is_symlink():raise ValueError('unsafe run directories')
    with (LOG/'guard.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        loop()

if __name__=='__main__':
    main()
