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
def check():
    from routing import plan, initial
    archive=R1_INPUTS
    seal=json.loads((R1_INPUTS/'freeze.json').read_text())
    assert base.digest(OUT/'config.yaml')==seal['config']
    for key in ['bank','encoded','order']:
        assert base.digest(R1_INPUTS/'cache'/f'{key}.json')==seal[key]
    assert base.digest(SHARED_R1)==json.loads((archive/'completion.json').read_text())['shared_fork_sha256']
    assert len(manifest())==2000
    assert schedule([v['id'] for v in manifest()])==json.loads((R1_INPUTS/'cache/order.json').read_text())
    st=initial(['q'],[])
    for hist in [[],[{'action':'OPSD'}],[{'action':'OPSD'}]*2]:
        st['history']['q']=hist
        for n in range(9):
            v,_,_,picks=plan(st,['q'],{'q':[1]*n+[0]*(8-n)},{},'C',42)
            assert not picks and v['q']['action']==('SKIP' if n==8 else 'RLVR' if n else 'OPSD')
    print('Shared R1 state, frozen inputs and 27 C routing cases verified',flush=True)
if __name__=='__main__':
    if OUT.resolve().parents[3] != Path(os.environ['KBAT_RUN_DIR']).resolve():
        raise RuntimeError('Use an isolated run worktree')
    with (OUT/'run.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check()
        if sys.argv[1]=='full':
            if not (OUT/'formal/C/round3_adapter/adapter_model.safetensors').exists():train('formal','C',4)
            subprocess.run(['bash',str(OUT/'launch_eval.sh')],check=True)
            subprocess.run([PYTHON,'-B','compare.py'],check=True)
