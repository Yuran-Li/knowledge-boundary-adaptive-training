"""Read-only capacity gate. Nothing here allocates shared memory or starts a GPU workload."""
import os,sys,ctypes,platform,shutil,subprocess,re,resource,socket
from pathlib import Path
root=Path(sys.argv[1]);target=sys.argv[2]=='--target';Gi=1<<30
blocks=[];pending=[]
def check(ok,label,kind='BLOCKED'):
 print('PASS' if ok else kind,label)
 if not ok:(blocks if kind=='BLOCKED' else pending).append(label)
def cap(free):
 return 'BLOCKED' if free<96*Gi else 'RECHECK' if free<128*Gi else 'PASS'
def read(p):return Path(p).read_text().strip()
def out(*cmd):return subprocess.check_output(cmd,timeout=20,text=True,stderr=subprocess.DEVNULL).strip()
def library(name):
 try:ctypes.CDLL(name);return True
 except OSError:return False
def cpu():
 check(sys.platform=='linux' and platform.machine()=='x86_64','Linux x86_64')
 libc=platform.libc_ver()
 check(libc[0]=='glibc' and tuple(map(int,libc[1].split('.')[:2]))>=(2,35),'Ubuntu 22.04-compatible glibc '+str(libc))
 print('CPU affinity',len(os.sched_getaffinity(0)),'load',os.getloadavg(),'memlock',resource.getrlimit(resource.RLIMIT_MEMLOCK))
 for tool in ['bash','perl','zstd','tar','gzip','git','flock','sha256sum','readelf','ld','ldconfig','as']:
  check(bool(shutil.which(tool) or Path('/sbin',tool).is_file()),'tool '+tool)
 cc=shutil.which('gcc') or shutil.which('clang')
 check(bool(cc) and Path('/usr/include/stdlib.h').is_file(),'Triton C compiler and development headers '+str(cc))
 for lib in ['libstdc++.so.6','libseccomp.so.2','libfribidi.so.0','libgcc_s.so.1','libc.so.6','libdl.so.2','libpthread.so.0','librt.so.1']:
  check(library(lib),'system '+lib)
 fs=os.statvfs(root)
 free=fs.f_bavail*fs.f_frsize
 check(os.access(root,os.R_OK|os.W_OK|os.X_OK) and not fs.f_flag&os.ST_NOEXEC,'writable executable root')
 check(free>=25*Gi,f'free disk {free/Gi:.2f} GiB (software planning minimum only)')
 check(fs.f_favail>=75000,f'free inodes {fs.f_favail}')
 print('OS memory',read('/proc/meminfo').splitlines()[:3])
 shm=Path('/dev/shm')
 if shm.exists():
  fs=os.statvfs(shm);free=fs.f_bavail*fs.f_frsize
  check(os.access(shm,os.R_OK|os.W_OK|os.X_OK) and fs.f_favail>32 and hasattr(socket,'AF_UNIX'),'POSIX shm access, inodes and AF_UNIX')
  state=cap(free);check(state=='PASS',f'/dev/shm actual free {free/Gi:.3f} GiB, capacity only',state)
 else:check(False,'missing /dev/shm')
 # Evaluate visible leaf and ancestor ceilings. Docker can hide parent limits.
 cg=Path('/sys/fs/cgroup')
 found=False
 for line in read('/proc/self/cgroup').splitlines():
  _,controllers,path=line.split(':',2)
  if '..' in Path(path).parts:continue
  if controllers and 'memory' not in controllers.split(','):continue
  base=cg/'memory' if controllers else cg
  names=('memory.limit_in_bytes','memory.usage_in_bytes') if controllers else ('memory.max','memory.current')
  d=base/path.lstrip('/')
  while d.is_relative_to(base):
   if (d/names[0]).exists() and (d/names[1]).exists():
    found=True;limit=read(d/names[0]);current=int(read(d/names[1]))
    remaining=None if limit=='max' or int(limit)>=(1<<60) else max(0,int(limit)-current)
    print('cgroup',d,'limit',limit,'current',current,'headroom',remaining)
    if remaining is not None:check(remaining>=96*Gi,'cgroup headroom >= 96 GiB (necessary, not sufficient)')
   if (d/'cpu.max').is_file():print('cpu.max',read(d/'cpu.max'))
   if d==base:break
   d=d.parent
 check(found,'cgroup memory visibility','RECHECK')
 avail=int(re.search(r'MemAvailable:\s+(\d+)',read('/proc/meminfo'))[1])*1024
 check(avail>=96*Gi,f'host available {avail/Gi:.2f} GiB')
 print('NCCL settings present',sorted(k for k in os.environ if k.startswith('NCCL_')))
 check(Path('/sys/class/net/lo').exists() and Path('/sys/bus/pci/devices').exists(),'loopback and PCI sysfs')
 if (root/'.ready').exists():
  site=root/'env/lib/python3.12/site-packages'
  for item in ('nvidia/nccl/lib/libnccl.so.2','nvidia/cuda_runtime/lib/libcudart.so.12','triton/backends/nvidia/bin/ptxas'):
   check((site/item).is_file(),item)
  check((root/'env/include/python3.12/Python.h').is_file(),'Python.h')
 else:print('PENDING after restore: NCCL, cu124, Python.h, Triton ptxas')
def gpus():
 sys.path.insert(0,str(Path(__file__).resolve().parent))
 from gpu_probe import same_model
 for lib in ('libcuda.so.1','libnvidia-ml.so.1'):check(library(lib),lib)
 check(any(Path(p).is_dir() for p in ('/dev/nvidia-caps','/proc/driver/nvidia')) or Path('/dev/nvidiactl').exists(),'NVIDIA device interface')
 check(bool(shutil.which('nvidia-smi')),'NVIDIA utility capability')
 csv=out('nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.free,driver_version,compute_cap','--format=csv,noheader,nounits')
 cards=[[v.strip() for v in line.split(',')] for line in csv.splitlines()]
 check(len(cards)==len({r[1] for r in cards})==8,'8 distinct physical GPUs via NVML')
 check(same_model(row[2] for row in cards),'homogeneous NVIDIA L40S or RTX 6000 Ada Generation')
 for i,uuid,name,total,free,drv,sm in cards:
  check(int(total)>=45000 and sm=='8.9',f'GPU {i} {name} total/free MiB {total}/{free} SM {sm}')
  check(tuple(map(int,drv.split('.'))) >= (550,54,15),'conservative CUDA 12.4.1 driver gate '+drv)
  check(int(free)>=44000,'free framebuffer >= 44000 MiB (planning)','RECHECK')
 vis=os.environ.get('CUDA_VISIBLE_DEVICES')
 if vis is not None:check(len(set(vis.split(',')))==8 and all(vis.split(',')),'CUDA_VISIBLE_DEVICES has eight distinct entries')
 print('PENDING actual CUDA enumeration, NCCL collectives, IPC sharing, longest context and weight ACKs')
if __name__=='__main__':
 try:
  cpu()
  if target:gpus()
  else:print('GPU_RUNTIME_PENDING')
 except Exception as e:
  print('BLOCKED',type(e).__name__,str(e)[:180]);sys.exit(3)
 print('BLOCKED' if blocks else 'RECHECK' if pending else 'PASS capacity preflight only')
 sys.exit(3 if blocks else 4 if pending else 0)
