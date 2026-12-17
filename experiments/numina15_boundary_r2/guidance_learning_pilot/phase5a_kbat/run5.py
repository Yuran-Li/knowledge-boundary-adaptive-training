import os as _kbat_os
from data5 import *
import subprocess,time,fcntl,shutil
PYTHON=_kbat_os.environ['KBAT_PYTHON']
def available():
    query=lambda args: subprocess.check_output(['nvidia-smi',*args,'--format=csv,noheader,nounits'],text=True).splitlines()
    busy={line.strip() for line in query(['--query-compute-apps=gpu_uuid'])}
    allowed=[]
    for line in query(['--query-gpu=index,uuid,memory.used,utilization.gpu']):
        i,uuid,used,util=(v.strip() for v in line.split(','))
        if uuid not in busy and int(used)<200 and int(util)==0:allowed.append(i)
    return allowed
def devices(n):
    while True:
        ds=available()
        if len(ds)>=n:return ds[:n]
        time.sleep(30)
def run(tag,cmd,ds,env):
    start=time.time()
    with (OUT/'logs'/f'{tag}.log').open('a') as f:
        rc=subprocess.run(cmd,env=dict(os.environ,**env),cwd=OUT,stdout=f,stderr=subprocess.STDOUT).returncode
    record=dict(tag=tag,returncode=rc,devices=ds,seconds=time.time()-start,gpu_hours=(time.time()-start)*len(ds)/3600)
    dump(OUT/'logs'/f'cost-{tag}-{time.time_ns()}.json',record)
    if rc:raise RuntimeError(f'{tag} failed; see logs/{tag}.log')
def train(stage,arm,w,limit=None):
    tag=f'{stage}-{arm}'+(f'-through{limit}' if limit else '')
    gen_logs=[OUT/'logs'/f'{stage}-{arm}-gen-{rank}.log' for rank in range(w)]
    cmd=[PYTHON,'-B','-m','torch.distributed.run','--standalone',f'--nproc_per_node={w}',str(OUT/'trainer5.py'),stage,arm]+([str(limit)] if limit else [])
    for attempt in range(3):
        ds=devices(2*w)
        offsets=[p.stat().st_size if p.exists() else 0 for p in gen_logs]
        try:
            run(tag,cmd,ds,dict(CUDA_VISIBLE_DEVICES=','.join(ds[:w]),GEN_GPUS=','.join(ds[w:])))
            return
        except RuntimeError:
            transient=False
            for path,offset in zip(gen_logs,offsets):
                if path.exists():
                    with path.open('rb') as stream:
                        stream.seek(offset)
                        transient |= any(b'No available memory for the cache blocks' in line or
                                         b'generation GPU was acquired by another workload during startup' in line for line in stream)
            if not transient or attempt==2:raise
            print(f'{tag}: sampling GPU unavailable at startup. Waiting before rechecking idle devices.',flush=True)
            time.sleep(60)
def engineering():
    passed=OUT/'engineering/passed.json'
    if passed.exists():
        assert json.loads(passed.read_text())['config']==base.digest(OUT/'config.yaml')
        return
    assert '\nOK' in (OUT/'logs/unit-tests.log').read_text()
    atomic(OUT/'unit_test_report.md','# CPU validation\n\n'+(OUT/'logs/unit-tests.log').read_text()+'\n')
    if not (OUT/'engineering/objectives.json').exists():
        ds=devices(1);run('gpu-objectives',[PYTHON,'-Bu',str(OUT/'smoke5.py')],ds,dict(CUDA_VISIBLE_DEVICES=ds[0]))
    for arm,stop in [('shared',None),('A',2),('A',None),('B',None)]:
        target=1 if arm=='shared' else stop or 3
        if not (OUT/f'engineering/{arm}/round{target}.pt').exists():train('engineering',arm,4,stop)
    subprocess.run([PYTHON,'-B',str(OUT/'gate5.py')],check=True)
def formal():
    assert (OUT/'engineering/passed.json').exists()
    for arm,last in [('shared',1),('A',3),('B',3)]:
        if not (OUT/f'formal/{arm}/round{last}_adapter/adapter_model.safetensors').exists():train('formal',arm,4)
if __name__=='__main__':
    if OUT.resolve().parents[3] != Path(os.environ['KBAT_RUN_DIR']).resolve():
        raise RuntimeError('Use an isolated run worktree')
    with (OUT/'run.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);engineering()
        if sys.argv[1]=='full':
            formal()
            subprocess.run(['bash',str(OUT/'launch_eval.sh')],check=True)
            subprocess.run(['bash',str(OUT/'reproduce.sh')],check=True)
