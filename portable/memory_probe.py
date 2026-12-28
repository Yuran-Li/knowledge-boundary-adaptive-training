"""Anonymous cross-process tmpfs capacity test. Full size only after the target-only gate."""
import os,sys,mmap,signal,time,tempfile,resource,select
from pathlib import Path
from foundation import GIB,require,Blocked

def capacity(free):
    return 'BLOCKED' if free<96*GIB else 'RECHECK' if free<128*GIB else 'CAPACITY_ONLY'

def memory():
    info={k:int(v.split()[0])*1024 for k,v in (r.split(':',1) for r in Path('/proc/meminfo').read_text().splitlines())}
    limits=[];cpus=[]
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        _,controllers,where=line.split(':',2)
        if '..' in Path(where).parts:continue
        if controllers and 'memory' not in controllers.split(','):continue
        root=Path('/sys/fs/cgroup')/('memory' if controllers else '')
        lim,used=('memory.limit_in_bytes','memory.usage_in_bytes') if controllers else ('memory.max','memory.current')
        d=root/where.lstrip('/')
        while d.is_relative_to(root):
            if (d/lim).exists() and (d/used).exists():
                s=(d/lim).read_text().strip()
                bound=None if s=='max' or int(s)>=(1<<60) else int(s)
                value=int((d/used).read_text())
                limits.append(dict(limit=bound,current=value,remaining=None if bound is None else max(0,bound-value)))
            if (d/'cpu.max').exists():
                q,period=(d/'cpu.max').read_text().split()
                if q!='max':cpus.append(int(q)/int(period))
            if d==root:break
            d=d.parent
    v=os.statvfs('/dev/shm')
    left=min([info['MemAvailable']]+[e['remaining'] for e in limits if e['remaining'] is not None])
    return dict(host_bytes=info['MemTotal'],available=info['MemAvailable'],cgroup=limits,headroom=left,
                shm_free=v.f_frsize*v.f_bavail,shm_inodes=v.f_favail,cpu_affinity=len(os.sched_getaffinity(0)),cpu_quota=min(cpus,default=None))

def validate(m,n):
    require(n==72*GIB and m['cgroup'] and m['headroom']>=n+32*GIB,'need visible cgroup and 32 GiB RAM reserve beyond 72 GiB')
    require(capacity(m['shm_free'])!='BLOCKED' and m['shm_free']>=n+16*GIB and m['shm_inodes']>32,'shm capacity or inodes')

def exchange(real=False,timeout=20,stall=False):
    size=72*GIB if real else 4<<20
    require(0<timeout<=900,'bad IPC timeout')
    m=memory()
    if real:
        validate(m,size)
        require(hasattr(os,'O_TMPFILE'),'O_TMPFILE not supported')
        fd=os.open('/dev/shm',os.O_TMPFILE|os.O_RDWR|os.O_CLOEXEC,0o600)
    else:
        require(m['headroom']>256<<20,'too little free CPU memory')
        fd=os.memfd_create('kbat-cpu-4MiB',flags=os.MFD_CLOEXEC)
    start=time.monotonic();kids=set()
    def child(reader):
        import ctypes
        parent=os.getpid()
        pid=os.fork()
        if pid:
            kids.add(pid)
            return pid
        try:
            signal.signal(signal.SIGTERM,signal.SIG_DFL)
            if ctypes.CDLL(None).prctl(1,signal.SIGKILL,0,0,0) or os.getppid()!=parent:os._exit(4)
            if stall:time.sleep(30)
            with mmap.mmap(fd,size,flags=mmap.MAP_SHARED,prot=mmap.PROT_READ|mmap.PROT_WRITE) as buf:
                chunk=32<<20
                for pos in range(0,size,chunk):
                    if real and pos%(512<<20)==0:
                        cur=memory()
                        require(cur['cgroup'] and cur['headroom']>=32*GIB and cur['shm_free']>=16*GIB,'IPC safety reserve reached')
                    end=min(pos+chunk,size)
                    value=1+((pos//chunk)%250)
                    b=bytes([value])*(end-pos)
                    if not reader:buf[pos:end]=b
                    else:
                        require(buf[pos:end]==b,'IPC cross-process mismatch')
                        buf[pos]=255-value
        except BaseException:os._exit(5)
        os._exit(0)
    try:
        os.ftruncate(fd,size)
        for reader in (False,True):
            pid=child(reader)
            while True:
                w,rc=os.waitpid(pid,os.WNOHANG)
                if w:
                    kids.remove(pid)
                    require(rc==0,'IPC worker error/SIGBUS '+str(rc))
                    break
                require(time.monotonic()-start<timeout,'IPC timeout')
                time.sleep(.025)
        for pos in range(0,size,32<<20):
            require(os.pread(fd,1,pos)==bytes([254-(pos//(32<<20))%250]),'IPC acknowledgement')
        allocated=os.fstat(fd).st_blocks*512
        require(allocated>=size,'sparse allocation')
        return dict(kind='shm' if real else 'cpu_memfd',bytes=size,allocated=allocated,workers=2,seconds=round(time.monotonic()-start,3))
    finally:
        for pid in kids:
            try:os.kill(pid,signal.SIGKILL)
            except ProcessLookupError:pass
            os.waitpid(pid,0)
        os.close(fd)
