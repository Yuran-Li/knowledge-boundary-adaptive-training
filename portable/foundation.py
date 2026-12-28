"""Stage 0C portable primitives. No Torch, CUDA or device queries on import."""
import os, sys, hashlib, json, re, time, subprocess, tempfile, fcntl, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS = HERE/'pins'
COMMIT = '92ec4ff0b90fe65f2336efc46e64b637d283abff'
Q = 'qwen3-4b'
METHODS = ('grpo','m1','m1-f')
GIB = 1 << 30

class Blocked(RuntimeError):
    pass

def require(ok, why):
    if not ok:
        raise Blocked(why)

def sha(p):
    h = hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda: f.read(4194304), b''):
            h.update(chunk)
    return h.hexdigest()

def load(p):
    p = Path(p)
    require(p.resolve()==p.absolute() and p.is_file(), 'missing or linked file '+str(p))
    return json.loads(p.read_bytes())

def uid(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def dump(path,obj):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False,mode='w') as f:
        json.dump(obj,f,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,path)

def event(path,kind,**data):
    with path.open('a') as out:
        print(json.dumps(dict(time=time.time(),event=kind,**data),sort_keys=True),file=out,flush=True)

def safe(path):
    p=Path(path).absolute()
    require(p==p.resolve() and p!=Path('/') and re.fullmatch(r'/[a-zA-Z0-9._+/-]+',str(p)) and '..' not in p.parts,'unsafe or linked path '+str(p))
    return p

def checked(p,h):
    require(p.is_file() and p.resolve()==p and sha(p)==h,'digest mismatch or symlink '+str(p))

def lock(path):
    safe(path)
    fd=os.open(path,os.O_CLOEXEC|os.O_NOFOLLOW|os.O_RDWR|os.O_CREAT,0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return fd
    except BlockingIOError:
        os.close(fd)
        raise Blocked('busy, no queue: '+str(path))

def git(repo,*args,data=None):
    return subprocess.check_output(['git','--no-optional-locks','-C',repo,*args],input=data,timeout=60)

def source(repo):
    spec=load(PINS/'source.json')
    require(spec['commit']==COMMIT and git(repo,'rev-parse','HEAD').decode().strip()==COMMIT,'source commit mismatch')
    for t,h in spec['files'].items():
        checked(repo/t,h)
    require(len(spec['files'])==399,'source inventory')
    return spec

def checkout(dest):
    """Materialize only pinned objects, with neither remotes nor shared objects."""
    dest=safe(dest)
    if dest.exists():
        source(dest)
        return
    tmp=Path(tempfile.mkdtemp(prefix='.src-',dir=dest.parent))
    pack=PINS/'kbat_source.pack'
    checked(pack,load(PINS/'source.json')['sha256'])
    git(tmp,'init','--quiet','--template=')
    git(tmp,'index-pack','--stdin',data=pack.read_bytes())
    (tmp/'.git/shallow').write_text(COMMIT+'\n')
    git(tmp,'update-ref','HEAD',COMMIT)
    git(tmp,'read-tree',COMMIT)
    git(tmp,'checkout-index','-a')
    source(tmp)
    tmp.rename(dest)

def assets(root):
    """Check the Qwen closure independent of production paths and the Gemma gap."""
    a=load(PINS/'assets.json')
    priv=root/'releases/qwen'
    expected={k:v['sha256'] for k,v in a['files'].items() if not v['layer'].startswith('gemma')}
    for group,items in a['software'].items():
        if group!='gemma':
            expected.update(items)
    for t,h in expected.items():
        checked(priv/t,h)
    require(load(priv/'models/location.json')=={'snapshot':str(priv/'models/qwen'/a['revision'])},'model location')
    for p in [priv/'data',priv/'third_party',priv/'models']:
        for f in p.rglob('*'):
            require(not f.is_symlink() and (f.is_dir() or str(f.relative_to(priv)) in expected or f==priv/'models/location.json'),'foreign asset '+str(f))
    rt=root/'runtime'
    require((rt/'.ready').read_text().strip()=='916c29cca581bf2c4a06dba26f0daf331cedaa9cc28097e07cfadfa1b1b418f1 '+str(rt),'runtime identity')
    source(root/'repo/kbat')
    return dict(source=COMMIT,revision=a['revision'],inventory=uid(expected),verified=len(expected)+1,
                runtime=sha(rt/'env/bin/python'),ready=sha(rt/'.ready'),implementation=load(PINS/'reference.json')['implementation'])

def env(root,workspace,ids=None):
    rt=root/'runtime'
    for p in ['home','tmp','jit','cache']:
        safe(workspace/p).mkdir(exist_ok=True,parents=True)
    result=dict(LANG='C.UTF-8',PATH=str(rt/'env/bin')+':/usr/local/cuda/bin:/usr/local/nvidia/bin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',
        HOME=str(workspace/'home'),TMPDIR=str(workspace/'tmp'),XDG_CACHE_HOME=str(workspace/'cache'),
        TRITON_CACHE_DIR=str(workspace/'jit'),TORCHINDUCTOR_CACHE_DIR=str(workspace/'cache/torch'),
        GPU_RUNTIME='PENDING',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
        KBAT_RUNTIME=str(rt),KBAT_DATA_ROOT=str(root/'releases/qwen'),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',
        GIT_CONFIG_NOSYSTEM='1',GIT_OPTIONAL_LOCKS='0',GIT_ALLOW_PROTOCOL='file',
        CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=','.join(ids or []),NVIDIA_VISIBLE_DEVICES='void')
    if ids:
        ipc=safe(root/'tmp'/('ipc-'+uid(str(workspace))[:12]))
        require(len(str(ipc).encode())<=72,'choose a shorter deployment root for AF_UNIX IPC')
        ipc.mkdir(mode=0o700,parents=True,exist_ok=True)
        result['TMPDIR']=str(ipc)
        for k in ('NVIDIA_VISIBLE_DEVICES','SLURM_JOB_GPUS','SLURM_STEP_GPUS','NVIDIA_DRIVER_CAPABILITIES'):
            if k in os.environ:result[k]=os.environ[k]
        if 'NVIDIA_VISIBLE_DEVICES' not in os.environ:result['NVIDIA_VISIBLE_DEVICES']='all'
        # Keep the container's injected driver path, never import a login shell's Python packages.
        if os.getenv('LD_LIBRARY_PATH'):result['LD_LIBRARY_PATH']=os.environ['LD_LIBRARY_PATH']
    return result

def gpu_ids(train,rollout):
    parts=[s.split(',') for s in (train,rollout)]
    ids=parts[0]+parts[1]
    require([len(x) for x in parts]==[4,4] and len(set(ids))==8 and all(re.fullmatch(r'0|[1-9][0-9]{0,2}',i) for i in ids),'need 4 + 4 distinct numeric device IDs')
    return ids

def private_view(root):
    """Keep newly saved PEFT adapter paths compatible with the locked handoff reader."""
    work=safe(root/'stage0c')
    work.mkdir(exist_ok=True,mode=0o700)
    source_dir=root/'releases/qwen'
    dest=safe(work/'private')
    a=load(PINS/'assets.json')
    model='models/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/'+a['revision']
    old='models/qwen/'+a['revision']
    pairs={k:(k.replace(old,model),v['sha256']) for k,v in a['files'].items() if not v['layer'].startswith('gemma')}
    for group,items in a['software'].items():
        if group!='gemma':pairs.update({k:(k,h) for k,h in items.items()})
    fd=lock(work/'layout.lock')
    try:
        if not dest.exists():
            tmp=Path(tempfile.mkdtemp(dir=work,prefix='.incoming-'))
            for t,(rel,h) in pairs.items():
                p=tmp/rel
                p.parent.mkdir(parents=True,exist_ok=True)
                f=source_dir/t
                require(f.resolve()==f and f.is_file(),'missing source '+t)
                # Source is a freshly restored local release, never the Lab worktree.
                try:os.link(f,p,follow_symlinks=False)
                except OSError:shutil.copyfile(f,p)
                checked(p,h)
            dump(tmp/'models/location.json',dict(snapshot=str(dest/model)))
            (tmp/'runs/locks').mkdir(parents=True)
            tmp.rename(dest)
        else:
            for t,(rel,h) in pairs.items():checked(dest/rel,h)
        require(load(dest/'models/location.json')==dict(snapshot=str(dest/model)),'deployment location drift')
        allow={rel for rel,h in pairs.values()}|{'models/location.json'}
        for top in ('models','third_party','data'):
            for p in (dest/top).rglob('*'):
                require(not p.is_symlink() and (p.is_dir() or str(p.relative_to(dest)) in allow),'unexpected view member')
        safe(dest/'runs/locks')
    finally:os.close(fd)
    return dest
