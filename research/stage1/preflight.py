#!/usr/bin/python3
"""Self-contained KBAT pre-upload admission check. No model imports. Linux x86_64."""
import argparse,ctypes as C,errno,fcntl,hashlib,json,mmap,os,platform,re,resource,shutil,signal,socket,subprocess as sp,sys,tempfile,time
from pathlib import Path
GiB=1<<30
def need(v,msg):
    if not v:raise RuntimeError(msg)
def memory():
    fields={k:int(v.split()[0])*1024 for k,v in (line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())}
    limits=[];cpus=[len(os.sched_getaffinity(0))]
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        _,ct,path=line.split(':',2)
        if '..' in Path(path).parts:continue
        if not ct or 'memory' in ct.split(','):
            root=Path('/sys/fs/cgroup')/('memory' if ct else '')
            lm,cur=('memory.limit_in_bytes','memory.usage_in_bytes') if ct else ('memory.max','memory.current')
            d=root/path.lstrip('/')
            while d.is_relative_to(root):
                if (d/lm).is_file() and (d/cur).is_file():
                    n=(d/lm).read_text().strip();used=int((d/cur).read_text())
                    lim=None if n=='max' or int(n)>=1<<60 else int(n)
                    limits.append(dict(path=str(d),limit=lim,current=used,remaining=None if lim is None else max(0,lim-used)))
                if (d/'cpu.max').is_file():
                    q,p=(d/'cpu.max').read_text().split()
                    if q!='max':cpus.append(int(q)/int(p))
                if d==root:break
                d=d.parent
        if ct and 'cpu' in ct.split(','):
            for name in ['cpu','cpu,cpuacct']:
                root=Path('/sys/fs/cgroup')/name;d=root/path.lstrip('/')
                while d.is_relative_to(root):
                    if (d/'cpu.cfs_quota_us').is_file():
                        q=int((d/'cpu.cfs_quota_us').read_text())
                        if q>0:cpus.append(q/int((d/'cpu.cfs_period_us').read_text()))
                    if d==root:break
                    d=d.parent
    free=min([fields['MemAvailable']]+[a['remaining'] for a in limits if a['remaining'] is not None])
    shm=os.statvfs('/dev/shm')
    return dict(cpu_affinity=cpus[0],effective_cores=min(cpus),host_ram=fields['MemTotal'],available=fields['MemAvailable'],
                cgroup=limits,headroom=free,shm_free=shm.f_bavail*shm.f_frsize,shm_inodes=shm.f_favail)
def check_memory(m):
    need(m['cgroup'],'no visible cgroup memory accounting')
    need(m['shm_free']>=96*GiB and m['shm_inodes']>32,'insufficient /dev/shm (minimum 96 GiB free)')
    need(m['headroom']>=104*GiB,'need >=104 GiB available after host and visible cgroup limits')
    need(m['effective_cores']>=8,'need >=8 effective CPU cores for this deployment')
def child_check():
    lib=C.CDLL(None,use_errno=True)
    def ok(n):
        if n<0:raise OSError(C.get_errno(),os.strerror(C.get_errno()))
        return n
    ok(lib.prctl(36,1,0,0,0))
    fd=os.pidfd_open(os.getpid());signal.pidfd_send_signal(fd,0);os.close(fd)
    need(Path('/proc/self/task',str(os.getpid()),'children').exists(),'proc children')
    abi=ok(lib.syscall(444,0,0,1))
    mask=(1<<(13+int(abi>=2)+int(abi>=3)))-1
    rules=ok(lib.syscall(444,C.byref(C.c_uint64(mask)),8,0))
    class Rule(C.Structure):
        _pack_=1
        _fields_=[('access',C.c_uint64),('parent',C.c_int32)]
    fd=os.open('/usr',os.O_PATH|os.O_CLOEXEC)
    ok(lib.syscall(445,rules,1,C.byref(Rule(13,fd)),0));os.close(fd)
    sec=C.CDLL('libseccomp.so.2');sec.seccomp_init.restype=C.c_void_p
    ctx=C.c_void_p(sec.seccomp_init(0x7fff0000));need(ctx.value,'seccomp init')
    for name in (b'connect',b'sendto',b'sendmsg',b'sendmmsg'):
        nr=sec.seccomp_syscall_resolve_name(name)
        need(nr>=0 and sec.seccomp_rule_add(ctx,0x50000|errno.EPERM,nr,0)==0,'seccomp rules')
    ok(lib.prctl(38,1,0,0,0));ok(lib.syscall(446,rules,0));os.close(rules)
    need(sec.seccomp_load(ctx)==0,'seccomp load');sec.seccomp_release(ctx)
    try:os.close(os.open('/proc/self/status',os.O_RDONLY))
    except PermissionError:pass
    else:raise RuntimeError('Landlock negative probe failed')
    print(abi,flush=True)
def ipc(port):
    with socket.socket() as s:s.bind(('127.0.0.1',port))
    fd=os.open('/dev/shm',os.O_TMPFILE|os.O_RDWR|os.O_CLOEXEC,0o600)
    try:
        os.ftruncate(fd,1<<20)
        with mmap.mmap(fd,1<<20) as m:
            m[0]=42
            code='import os,sys,mmap; m=mmap.mmap(int(sys.argv[1]),1<<20); assert m[0]==42; m[-1]=87; m.close()'
            sp.run(['/usr/bin/python3','-IB','-c',code,str(fd)],check=True,pass_fds=(fd,),timeout=10)
            need(m[-1]==87,'IPC echo failed')
    finally:os.close(fd)
    return dict(port=port,bytes=1<<20,anonymous_tmpfs=True,large_shm='GPU_RUNTIME_PENDING')
def query(key):
    data=sp.check_output(['nvidia-smi','--query-'+key,'--format=csv,noheader,nounits'],text=True,timeout=20)
    return [[p.strip() for p in line.split(',')] for line in data.splitlines() if line.strip()]
# Single-file upload: keep this block in sync with the sealed PyTorch probe.
GPU_FAMILIES = {
    "L40S": "NVIDIA L40S",
    "NVIDIA L40S": "NVIDIA L40S",
    "NVIDIA RTX 6000 Ada Generation": "NVIDIA RTX 6000 Ada Generation",
    "RTX 6000 Ada Generation": "NVIDIA RTX 6000 Ada Generation",
    "NVIDIA RTX 6000 Ada": "NVIDIA RTX 6000 Ada Generation",
    "RTX 6000 Ada": "NVIDIA RTX 6000 Ada Generation",
}


def same_model(names):
    names = list(names)
    families = {GPU_FAMILIES.get(name) for name in names}
    return len(names) == 8 and None not in families and len(families) == 1


def check_cards(rows,apps,env):
    need(len(rows)==8 and len({r[1] for r in rows})==8 and {r[0] for r in rows}==set('01234567'),'need exactly eight distinct GPUs 0..7')
    need(not apps,'other compute processes present or visibility unknown')
    need(same_model(row[2] for row in rows),'require eight matching L40S or RTX 6000 Ada Generation GPUs')
    for i,uuid,name,total,free,used,drv,sm,util in rows:
        need(sm=='8.9' and int(total)>=45000,'SM89 / VRAM mismatch on '+i)
        need(tuple(map(int,drv.split('.')))>=(550,54,15),'driver gate 550.54.15')
        need(int(free)>=.82*int(total)+4096 and int(util)==0 and int(used)<512,'busy card '+i)
        for k in ('CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES','SLURM_JOB_GPUS','SLURM_STEP_GPUS'):
            v=env.get(k,'all')
            need(v=='all' or i in v.split(',') or uuid in v.split(','),'not assigned via '+k)
def run(path,target,port):
    errors=[];warnings=[]
    d=dict(schema='kbat.preflight/1',time=time.time(),path=str(path),target=target,errors=errors,warnings=warnings,
           gpu_runtime='GPU_RUNTIME_PENDING',device_queries=False)
    def probe(name,fn):
        try:d[name]=fn()
        except Exception as ex:errors.append(name+' '+str(ex)[:380])
    def system():
        need(sys.platform=='linux' and platform.machine()=='x86_64','need Linux x86_64')
        need(sys.version_info>=(3,10) and Path('/usr/bin/python3').exists(),'system Python >=3.10')
        libc,version=platform.libc_ver()
        need(libc=='glibc' and tuple(map(int,version.split('.'))) >= (2,35),'need glibc >=2.35')
        return dict(distro=platform.freedesktop_os_release().get('PRETTY_NAME'),kernel=platform.release(),arch=platform.machine(),
          python=sys.version.split()[0],libc=version,memlock=resource.getrlimit(resource.RLIMIT_MEMLOCK),
          container_hint=Path('/.dockerenv').exists() or Path('/run/.containerenv').exists(),boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
          namespaces={n:os.readlink('/proc/self/ns/'+n) for n in ['mnt','ipc','pid','net']})
    probe('system',system)
    tools='bash git tar gzip zstd perl awk cut sha256sum df flock realpath ld readelf as gcc ldconfig rsync'.split()
    d['tools']={k:shutil.which(k,path='/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin') for k in tools}
    errors.extend('missing tool '+k for k,v in d['tools'].items() if not v)
    for lib in ['libstdc++.so.6','libseccomp.so.2','libfribidi.so.0','libgcc_s.so.1','libdl.so.2','libpthread.so.0','librt.so.1']:
        probe(lib,lambda:C.CDLL(lib)._name)
    def storage():
        need(path.is_absolute() and path.resolve()==path and path.is_dir(),'choose existing absolute work directory without symlinks')
        v=os.statvfs(path);left=v.f_frsize*v.f_bavail
        d.update(disk_free=left,disk_free_inodes=v.f_favail)
        need(left>=150*GiB and v.f_favail>=150000,'minimum free 150 GiB and 150000 inodes before transfer')
        need(not v.f_flag & os.ST_NOEXEC,'noexec filesystem')
        with tempfile.TemporaryDirectory(dir=path,prefix='.kbat-check-') as td:
            td=Path(td);sample=td/'test';link=td/'alias'
            sample.write_text('#!/bin/sh\nexit 0\n');sample.chmod(0o700)
            with sample.open() as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            os.link(sample,link);sp.run([link],check=True,timeout=5)
            sp.run(['gcc','-x','c','-o',td/'probe','-'],input=b'#include <stdlib.h>\nint main(void){return 0;}',env=dict(os.environ,TMPDIR=str(td)),timeout=20,check=True)
            sp.run([td/'probe'],check=True,timeout=5)
        return 'PASS'
    probe('storage',storage);probe('resources',memory)
    if 'resources' in d:
        m=d['resources'];probe('minimums',lambda:check_memory(m) or 'PASS')
        for k,floor in [('effective_cores',32),('headroom',256*GiB),('shm_free',128*GiB)]:
            if m[k]<floor:warnings.append(k+' below recommendation')
        d['shm_class']='BLOCKED' if m['shm_free']<96*GiB else 'RECHECK' if m['shm_free']<128*GiB else 'CAPACITY_ONLY'
        if m['shm_free']>=16<<20:probe('ipc',lambda:ipc(port))
    if 'system' in d:
        def isolation():
            p=sp.run(['/usr/bin/python3','-IB',Path(__file__).resolve(),'--isolation-child'],timeout=15,capture_output=True,text=True)
            need(not p.returncode,'Landlock/seccomp/pidfd unavailable '+p.stderr[-200:])
            return int(p.stdout.strip())
        probe('landlock_abi',isolation)
    if target:
        def devices():
            need(socket.gethostname().split('.')[0].lower()!='brandon','Lab GPU use revoked')
            d['device_queries']=True
            for lib in ['libnvidia-ml.so.1','libcuda.so.1']:C.CDLL(lib)
            d['card_fields']='index uuid name total_MiB free_MiB used_MiB driver compute_cap utilization_pct'.split()
            d['cards']=query('gpu=index,uuid,name,memory.total,memory.free,memory.used,driver_version,compute_cap,utilization.gpu')
            d['compute_process_count']=len(apps:=query('compute-apps=gpu_uuid,pid'))
            check_cards(d['cards'],apps,os.environ)
            return 'PASS'
        probe('device_inventory',devices)
    d['status']='BLOCKED' if errors else ('TARGET_CAPACITY_PASS' if target else 'CPU_ONLY_PASS')
    return d
def main():
    if sys.argv[1:]==['--isolation-child']:child_check();return 0
    a=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);a.add_argument('--path',type=Path,default=Path.cwd())
    g=a.add_mutually_exclusive_group();g.add_argument('--target',action='store_true',help='Vast only, read NVIDIA inventory')
    g.add_argument('--cpu-only',action='store_true',help='default, no NVIDIA queries')
    a.add_argument('--port',type=int,default=29537);a.add_argument('--save',type=Path);p=a.parse_args()
    os.umask(0o077)
    if not 1024<=p.port<=65535:a.error('invalid port')
    d=run(p.path,p.target,p.port);s=json.dumps(d,indent=2,sort_keys=True)
    print(s)
    if p.save:
        with p.save.open('x') as f:print(s,file=f)
    return 3 if d['errors'] else 0
if __name__=='__main__':sys.exit(main())
