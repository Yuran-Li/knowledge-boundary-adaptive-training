"""Local target inspection only. No cloud APIs. Explicit target mode required for NVML."""
import os,sys,ctypes,subprocess,socket,time,shutil,platform,resource
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foundation import HERE,GIB,Path,require,assets,uid,load,dump,sha,Blocked
from memory_probe import capacity,memory,validate,exchange

def out(*cmd):
    return subprocess.check_output(cmd,timeout=25,text=True,stderr=subprocess.STDOUT).strip()

def inventory(ids):
    def query(s):
        return [[f.strip() for f in r.split(',')] for r in out('nvidia-smi','--query-'+s,'--format=csv,noheader,nounits').splitlines() if r.strip()]
    lines=query('gpu=index,uuid,name,pci.bus_id,memory.total,memory.free,memory.used,driver_version,compute_cap,utilization.gpu')
    apps=query('compute-apps=gpu_uuid,pid')
    return inspect_cards(lines,apps,ids,os.environ)

def inspect_cards(lines,apps,ids,env):
    require(len(lines)==8 and len({r[1] for r in lines})==8 and set(ids)=={r[0] for r in lines},'expected eight assigned devices with distinct UUIDs')
    require(not apps,'existing compute processes or unverifiable process list')
    from vendor.gpu_probe import same_model
    require(same_model(r[2] for r in lines),'expected eight matching L40S or RTX 6000 Ada Generation GPUs')
    cards={}
    for i,uuid,name,bus,total,free,used,drv,sm,util in lines:
        require(int(total)>=45000 and sm=='8.9','wrong SM/VRAM '+i)
        require(tuple(map(int,drv.split('.')))>=(550,54,15),'driver below cu124 conservative gate')
        require(int(free)>=.82*int(total)+4096 and int(util)==0,'busy or low framebuffer '+i)
        for k in ('KBAT_ORIGINAL_CUDA','CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES','SLURM_JOB_GPUS','SLURM_STEP_GPUS'):
            v=env.get(k,'all')
            require(v=='all' or i in v.split(',') or uuid in v.split(','),'not assigned by '+k)
        cards[i]=dict(uuid=uuid,pci=bus,model=name,total=int(total),free=int(free),driver=drv,compute=sm)
    return cards

def cuda_mapping(cards,ids,rt):
    lib=ctypes.CDLL(str(rt/'env/lib/python3.12/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12'))
    n=ctypes.c_int()
    require(lib.cudaGetDeviceCount(ctypes.byref(n))==0 and n.value==8,'CUDA enumeration failed')
    for ordinal,i in enumerate(ids):
        buf=ctypes.create_string_buffer(40)
        require(lib.cudaDeviceGetPCIBusId(buf,len(buf),ordinal)==0,'cannot read CUDA PCI ID')
        def pci(x):return tuple(int(v,16) for v in x.replace('.',':').split(':'))
        require(pci(buf.value.decode())==pci(cards[i]['pci']),'CUDA/NVML renumbering mismatch on '+i)

def port_free(port):
    with socket.socket() as s:
        try:s.bind(('127.0.0.1',port))
        except OSError as e:raise Blocked('rendezvous port occupied or unavailable') from e

def preflight(root,output,ids,port,target,formal=False):
    rt=root/'runtime'
    require((rt/'.ready').exists(),'restore the software first')
    m=memory()
    p=subprocess.run(['/bin/bash',HERE/'vendor/target_preflight.sh',rt,'--target' if target else '--cpu-only'],
                     text=True,capture_output=True,timeout=90)
    measured=dict(stage0a=p.returncode,stage0a_log=p.stdout.splitlines()+p.stderr.splitlines(),memory=m,
                  capacity=capacity(m['shm_free']),cpu=platform.processor(),memlock=resource.getrlimit(resource.RLIMIT_MEMLOCK),
                  port=port,train=ids[:4],rollout=ids[4:],gpu='GPU_RUNTIME_PENDING',device_queries=target)
    disk=shutil.disk_usage(output).free
    measured['disk_free']=disk
    measured['disk_minimum']=(200 if formal else 30)*GIB
    site=rt/'env/lib/python3.12/site-packages'
    libs=[site/'nvidia/nccl/lib/libnccl.so.2',site/'nvidia/cuda_runtime/lib/libcudart.so.12',site/'triton/backends/nvidia/bin/ptxas',rt/'env/include/python3.12/Python.h']
    measured['toolchain']={x.name:sha(x) if x.is_file() else None for x in libs}
    measured['identity']=assets(root)
    measured['software']=software(rt)
    if not target:
        measured.update(status='GPU_RUNTIME_PENDING',note='CPU observation only, no device query, no GPU permission issued')
        return measured
    print(p.stdout,flush=True)
    require(p.returncode in (0,4),'Stage 0A preflight blocked')
    require(disk>=measured['disk_minimum'],'insufficient experiment disk space')
    validate(m,72*GIB)
    require(all(measured['toolchain'].values()) and os.access(libs[2],os.X_OK),'missing CUDA/NCCL/Triton development files')
    require(os.access(output,os.W_OK|os.X_OK) and not os.statvfs(output).f_flag&os.ST_NOEXEC,'non-executable or read-only output')
    for lib in libs[:2]:ctypes.CDLL(str(lib))
    port_free(port)
    first=inventory(ids)
    time.sleep(5)
    cards=inventory(ids)
    require(all(cards[k]['uuid']==first[k]['uuid'] for k in ids),'device ownership changed')
    # Do not retain a CUDA context in the workflow parent.
    subprocess.run(['/usr/bin/python3','-IB',HERE/'hardware.py','map',rt,','.join(ids),__import__('json').dumps(cards)],check=True,timeout=45)
    topo=out('nvidia-smi','topo','-m')
    require(all('GPU'+i in topo for i in ids),'incomplete GPU topology')
    measured.update(cards=cards,topology=topo,device_queries=True,status='CAPACITY_ONLY')
    measured['binding']=uid(dict(root=str(root),boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        namespaces=[os.readlink('/proc/self/ns/'+k) for k in ('ipc','mnt','pid','net')],ids=ids,
        cards=[(cards[i]['uuid'],cards[i]['pci'],cards[i]['driver']) for i in ids],software=measured['software'],
        port=port,tools=measured['toolchain'],identity=measured['identity'],package=sha(HERE/'PACKAGE.sha256')))
    return measured

def software(rt):
    check="""import sys,os,json,importlib.metadata as m
from pathlib import Path
d=json.load(open(sys.argv[1]))
assert sys.version_info[:3]==(3,12,9) and Path(sys.prefix)==Path(sys.argv[2])
assert all(m.version(k).split('+')[0]==v for k,v in d['env'].items())
print(json.dumps({k:m.version(k) for k in sorted(d['env'])}))"""
    import json
    res=subprocess.check_output([rt/'env/bin/python','-IB','-c',check,rt.parent/'repo/kbat/configs/kbat1024/qwen3-4b.json',rt/'env'],
                                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='void'),timeout=45,text=True)
    return json.loads(res)

def ticket(root,kind,report,detail):
    dump(root/'stage0c/checks'/(kind+'.json'),dict(time=time.time(),binding=report['binding'],kind=kind,detail=detail,status='PASS'))

def need(root,report,kinds):
    for k in kinds:
        record=load(root/'stage0c/checks'/(k+'.json'))
        require(record['kind']==k and record['status']=='PASS' and record['binding']==report['binding'] and
                0<=time.time()-record['time']<=86400,'missing or stale target evidence '+k)

def gate(root,work,opts):
    kind=opts['action'];ids=opts['ids'];port=opts['port']
    if kind in ('shm','gpu','nccl'):
        dump(root/'stage0c/checks'/(kind+'.json'),dict(kind=kind,status='PENDING',time=time.time()))
    report=preflight(root,work,ids,port,True,kind=='formal')
    dump(work/'capacity.json',report)
    rt=root/'runtime';py=rt/'env/bin/python';probe=HERE/'vendor/gpu_probe.py'
    if kind=='preflight':return report
    if kind=='shm':
        detail=exchange(real=True,timeout=600)
    else:
        need(root,report,['shm'])
        if kind=='gpu':
            subprocess.run([py,'-IB',probe,'inventory'],check=True,timeout=300)
            detail=dict(devices=8,stack='cu124',ipc=True)
        else:
            need(root,report,['gpu'])
            if kind=='nccl':
                subprocess.run([py,'-IB','-m','torch.distributed.run','--nnodes=1','--nproc-per-node=8',
                    '--master-addr=127.0.0.1','--master-port='+str(port),'--max-restarts=0',probe,'rank'],check=True,timeout=300)
                detail=dict(ranks=8,all_reduce=36)
            else:
                need(root,report,['nccl'])
                return report
    return detail

if __name__=='__main__':
    require(sys.argv[1]=='map' and os.getenv('KBAT_STAGE0C_JOB'),'target workflow only')
    cuda_mapping(__import__('json').loads(sys.argv[4]),sys.argv[3].split(','),Path(sys.argv[2]))
