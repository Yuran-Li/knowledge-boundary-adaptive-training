import os as _kbat_os
from evaluate4b import *
def merge(step):
    dest=OUT/'training'/f'merged_{step}';view=OUT/'training'/f'view_{step}'
    if (view/'inference_provenance.json').exists():return
    src=OUT/'training/checkpoints'/f'global_step_{step}'/'actor'
    assert len(list(src.glob('model_world_size_4_rank_*.pt')))==4
    with (OUT/'logs'/f'merge-{step}.log').open('a') as log:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2')
        cure=_kbat_os.environ['KBAT_CURE_PYTHON']
        subprocess.run([cure,'-m','verl.model_merger','merge','--backend','fsdp','--local_dir',str(src),'--target_dir',str(dest)],check=True,env=env,stdout=log,stderr=subprocess.STDOUT)
        subprocess.run([cure,str(EXP/'scripts/make_eval_view.py'),str(dest),str(view)],env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
def main():
    devices=list(map(int,sys.argv[1:]));active={};work={s:list(jobs(s)) for s in STEPS}
    while True:
        for d,(p,step) in list(active.items()):
            if p.poll() is None:continue
            if p.returncode:raise RuntimeError(f'eval worker GPU {d} step {step} exited {p.returncode}')
            del active[d]
        marker=OUT/'training/checkpoints/latest_checkpointed_iteration.txt'
        latest=int(marker.read_text().strip() or '0') if marker.exists() else 0
        for step in STEPS[1:]:
            if latest>=step:merge(step)
        pending={s:sum(not j[-1].with_suffix('.receipt').exists() for j in jobs_) for s,jobs_ in work.items()}
        if not any(pending.values()) and not active:return
        for d in devices:
            if d in active:continue
            # The first four GPUs belong to training until its process exits.
            if d<4 and not any(json.loads(f.read_text())['returncode']==0 for f in (OUT/'training').glob('timing-*.json')):continue
            possible=[s for s,n in pending.items() if s<=latest and n>sum(x[1]==s for x in active.values())]
            if not possible:continue
            busy=subprocess.check_output(['nvidia-smi','-i',str(d),'--query-compute-apps=pid','--format=csv,noheader'],text=True)
            if busy.strip():continue
            s=possible[0]
            with (OUT/'logs'/f'eval-{s}-{d}.log').open('a') as f:
                p=subprocess.Popen([sys.executable,'-Bu',str(OUT/'evaluate4b.py'),str(s)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(d)),stdout=f,stderr=subprocess.STDOUT)
            active[d]=(p,s)
        time.sleep(15)
if __name__=='__main__':
    with (OUT/'evaluation/launch.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
