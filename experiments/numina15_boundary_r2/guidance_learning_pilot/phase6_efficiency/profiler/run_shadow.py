"""Explicit, bounded FUTURE benchmark launcher. No default action."""
import os as _kbat_os
from pathlib import Path
import argparse,os,sys,subprocess,time,threading,csv
def monitor(dst,stop,period):
    with dst.open('x',newline='') as fp:
        w=csv.writer(fp);w.writerow(['monotonic_ns','index','uuid','util_pct','memory_used_MiB','power_W'])
        while not stop.is_set():
            try:
                data=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],text=True,timeout=5)
                t=time.monotonic_ns()
                for line in data.splitlines():w.writerow([t,*[v.strip() for v in line.split(',')]])
                fp.flush()
            except (OSError,subprocess.SubprocessError) as exc:print(str(exc),file=sys.stderr)
            stop.wait(period)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('--execute-shadow',action='store_true')
    p.add_argument('--batches',type=int,default=12,choices=range(1,26))
    p.add_argument('--sample-seconds',type=int,default=0)
    args=p.parse_args()
    if not args.execute_shadow:p.error('disabled by default')
    root=Path(__file__).resolve().parents[1]/'bench'
    dest=(root/args.name).resolve()
    if root.is_symlink() or dest.parent!=root or not dest.is_dir():p.error('invalid run')
    arm=(dest/'arm').read_text()
    on=(dest/'mode').read_text()=='on'
    if arm not in ('A','B','C') or (dest/'formal'/arm).exists() or (dest/'formal').is_symlink():p.error('requires unused, prepared directory')
    if args.sample_seconds and (not on or args.sample_seconds<2):p.error('sampling needs instrumented mode and >= 2 s')
    # Use a new interpreter to avoid touching CUDA in this launcher.
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HOME=_kbat_os.environ['HF_HOME'],PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
    idle=subprocess.check_output([sys.executable,'-B','-c',"from run5 import available;print(','.join(available()))"],cwd=dest,env=env,text=True).strip().splitlines()[-1:]
    if idle!=['0,1,2,3,4,5,6,7']:p.error('all eight dedicated devices must be idle; no wait or retry')
    trace=dest/'trace';trace.mkdir(exist_ok=False)
    env.update(CUDA_VISIBLE_DEVICES='0,1,2,3',GEN_GPUS='4,5,6,7',EFF_PROFILE=str(int(on)),EFF_TRACE=str(trace))
    stop=threading.Event();thread=None
    if args.sample_seconds:
        thread=threading.Thread(target=monitor,args=(trace/'devices.csv',stop,args.sample_seconds),daemon=True);thread.start()
    try:
        with (dest/'logs'/'shadow.log').open('x') as fp:
            subprocess.run([sys.executable,'-B','-m','torch.distributed.run','--standalone','--nproc_per_node=4',str(dest/'trainer5.py'),'formal',arm,str(250+args.batches)],env=env,cwd=dest,stdout=fp,stderr=subprocess.STDOUT,check=True)
    finally:
        stop.set()
        if thread:thread.join(7)
    if on:subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('summarize.py')),str(trace)],check=True)
if __name__=='__main__':main()
