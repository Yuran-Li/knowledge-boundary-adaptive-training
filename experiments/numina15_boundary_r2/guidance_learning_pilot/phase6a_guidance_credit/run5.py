import os as _kbat_os
from protocol import *
import subprocess,time,fcntl,shutil
PYTHON=_kbat_os.environ['KBAT_PYTHON']
def idle_devices():
    query=lambda args: subprocess.check_output(['nvidia-smi',*args,'--format=csv,noheader,nounits'],text=True).splitlines()
    busy={line.strip() for line in query(['--query-compute-apps=gpu_uuid'])}
    allowed=[]
    for line in query(['--query-gpu=index,uuid,memory.used,utilization.gpu']):
        i,uuid,used,util=(v.strip() for v in line.split(','))
        if i in set('01234567') and uuid not in busy and int(used)<200 and int(util)==0:allowed.append(i)
    return allowed
def available():
    # The frozen smoke program calls this before loading a model. Only the
    # scheduler's smoke subprocess carries this candidate, never the trainer.
    idle=idle_devices()
    candidate=os.environ.get('PHASE6A_SMOKE_CANDIDATE')
    if candidate is not None:
        if candidate!=os.environ['CUDA_VISIBLE_DEVICES']:
            raise RuntimeError('mismatched smoke device')
        if candidate not in idle:
            print('GPU recheck busy:',candidate,time.ctime(),flush=True)
            raise SystemExit(os.EX_TEMPFAIL)
    return idle
def devices(n):
    print("Waiting for",n,"idle GPUs",flush=True)
    last=None
    while True:
        ds=available()
        if len(ds)>=n:
            chosen=ds[:n]
            time.sleep(5)
            if set(chosen)<=set(available()):return chosen
            print('GPU selection changed during recheck; returning to queue.',flush=True)
        if last!=ds:
            print(time.ctime(),f'Queue: {len(ds)}/{n} idle GPUs, polling every 30s',flush=True)
            last=ds
        time.sleep(30)
class DeviceBusy(RuntimeError):
    pass
def run(tag,cmd,ds,env):
    print(tag,ds,'starting',time.ctime(),flush=True)
    start=time.time()
    with (OUT/'logs'/f'{tag}.log').open('a') as f:
        rc=subprocess.run(cmd,env=dict(os.environ,**env),cwd=OUT,stdout=f,stderr=subprocess.STDOUT).returncode
    record=dict(tag=tag,returncode=rc,devices=ds,seconds=time.time()-start,gpu_hours=(time.time()-start)*len(ds)/3600)
    dump(OUT/'logs'/f'cost-{tag}-{time.time_ns()}.json',record)
    if tag=='gpu-test' and rc==os.EX_TEMPFAIL:raise DeviceBusy(ds)
    if rc:raise RuntimeError(f'{tag} failed; see logs/{tag}.log')
def smoke_test():
    while True:
        ds=devices(1)
        try:
            run('gpu-test',[PYTHON,'-Bu','gpu_test.py'],ds,
                dict(CUDA_VISIBLE_DEVICES=ds[0],PHASE6A_SMOKE_CANDIDATE=ds[0]))
            return
        except DeviceBusy:
            print(time.ctime(),'Smoke GPU busy at recheck; requeue in 30s.',flush=True)
            time.sleep(30)
def train(stage,arm,w,limit=None):
    tag=f'{stage}-{arm}'+(f'-through{limit}' if limit else '')
    gen_logs=[OUT/'logs'/f'{stage}-{arm}-gen-{rank}.log' for rank in range(w)]
    cmd=[PYTHON,'-B','-m','torch.distributed.run','--standalone',f'--nproc_per_node={w}',str(OUT/'trainer5.py'),stage,arm]+([str(limit)] if limit else [])
    cache_failures=0
    while True:
        ds=devices(2*w)
        offsets=[p.stat().st_size if p.exists() else 0 for p in gen_logs]
        try:
            run(tag,cmd,ds,dict(CUDA_VISIBLE_DEVICES=','.join(ds[:w]),GEN_GPUS=','.join(ds[w:])))
            return
        except RuntimeError:
            busy=cache_error=False
            for path,offset in zip(gen_logs,offsets):
                if path.exists():
                    with path.open('rb') as stream:
                        stream.seek(offset)
                        for line in stream:
                            busy |= b'generation GPU was acquired by another workload during startup' in line
                            cache_error |= b'No available memory for the cache blocks' in line
            if cache_error:
                cache_failures+=1
                if cache_failures>=3:raise
            elif not busy:raise
            print(f'{tag}: sampling GPU unavailable at startup. Waiting before rechecking idle devices.',flush=True)
            time.sleep(60)
def launch():
    os.chdir(OUT)
    def cpu(script):
        subprocess.run([PYTHON,'-Bu',script],check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    cpu('protocol.py')
    cpu('check6.py')
    assert load(OUT/'tests/cpu.json')['passed']
    seal={f.name:base.digest(f) for f in sorted(OUT.glob('*.py')) if f.name not in ['analysis6.py','training_audit.py','run5.py']}
    fixed(OUT/'frozen_code.json',seal)
    smoke=OUT/'tests/gpu.json'
    if not smoke.exists():smoke_test()
    assert load(smoke)['passed'] and load(smoke)['fork']==load(OUT/'protocol.json')['checkpoint_sha']
    if not (OUT/'tests/training.json').exists():
        train('formal','D',4)
        cpu('training_audit.py')
    assert load(OUT/'tests/training.json')['passed']
    subprocess.run(['bash',str(OUT/'launch_eval.sh')],check=True)
    cpu('analysis6.py')
    print('Phase 6A complete',time.ctime(),flush=True)
if __name__=='__main__':
    if OUT.resolve().parents[3] != Path(os.environ['KBAT_RUN_DIR']).resolve():
        raise RuntimeError('Use an isolated run worktree')
    with (OUT/'run.lock').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'completion.json').exists():launch()
