import os as _kbat_os
from common4b import *
import fcntl,shutil,subprocess
import yaml
def main():
    cfg=json.loads((OUT/'experiment_config.yaml').read_text())
    for k,h in cfg['frozen_files'].items():assert digest(OUT/k)==h
    for k,(_,h) in cfg['local_runtime_changes'].items():assert digest(OUT/'runtime/verl'/k)==h
    devices=sys.argv[1:]
    assert len(devices)==len(set(devices))==4
    train=OUT/'training';command=cfg['training_command']
    if any(a.endswith('.py') and not Path(a.split('=',1)[-1]).resolve().is_relative_to(ROOT) for a in command):
        raise ValueError('External Python entry in archived command')
    raydir=train/'ray';raydir.mkdir(exist_ok=True)
    socket=Path('/tmp')/f'numina4b-ray-{os.getuid()}'
    if not socket.exists():socket.symlink_to(raydir,target_is_directory=True)
    assert socket.resolve()==raydir
    command=command+[f'+ray_kwargs.ray_init._temp_dir={socket}']
    env=dict(os.environ,HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',PATH=_kbat_os.environ['KBAT_CURE_ENV'] + '/bin:'+os.environ['PATH'],
        PYTHONPATH=str(OUT/'runtime')+':'+str(ROOT),CUDA_VISIBLE_DEVICES=','.join(devices),HYDRA_FULL_ERROR='1',WANDB_MODE='disabled',
        TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2')
    resolved=subprocess.check_output(command+['--cfg','job','--resolve'],cwd=OUT,env=env,text=True)
    conf=yaml.safe_load(resolved[resolved.index('actor_rollout_ref:'):]);orig=yaml.safe_load((EXP/'configs/rlvr_pilot.yaml').read_text())
    def flat(d,pre=''):
        return {k:v for key,val in d.items() for k,v in (flat(val,pre+key+'.').items() if isinstance(val,dict) else [(pre+key,val)])}
    a,b=flat(orig),flat(conf)
    changes={k:[a.get(k),b.get(k)] for k in a.keys()|b.keys() if a.get(k)!=b.get(k)}
    permit={'trainer.total_training_steps','trainer.save_freq','trainer.default_local_dir','data.train_files','data.val_files','trainer.rollout_data_dir','ray_kwargs.ray_init._temp_dir'}
    assert changes.keys()<=permit,changes
    dump(train/'resolved_changes.json',changes);atomic(train/'resolved.yaml',resolved)
    assert subprocess.check_output([command[0],'-c','import verl; print(verl.__file__)'],env=env,cwd=OUT,text=True).strip()==str(OUT/'runtime/verl/__init__.py')
    assert shutil.disk_usage(OUT).free>300*1024**3
    marker=train/'checkpoints/latest_checkpointed_iteration.txt'
    if marker.exists() and int(marker.read_text())==63:return
    for d in devices:
        assert not subprocess.check_output(['nvidia-smi','-i',d,'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),f'occupied GPU {d}'
    stamp=str(time.time_ns());start=time.time()
    with (OUT/'logs'/f'train-{stamp}.log').open('w') as f:
        proc=subprocess.Popen(command,env=env,cwd=OUT,stdout=f,stderr=subprocess.STDOUT)
        peak=0
        while proc.poll() is None:
            txt=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
            sampled=[int(line.split(',')[1]) for line in txt.splitlines() if line.split(',')[0].strip() in devices]
            peak=max(peak,*sampled)
            time.sleep(10)
    dump(train/f'timing-{stamp}.json',dict(start=start,end=time.time(),gpu_hours=(time.time()-start)*4/3600,peak_device_mib=peak,devices=devices,returncode=proc.returncode))
    assert proc.returncode==0
if __name__=='__main__':
    with (OUT/'training/launch.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
