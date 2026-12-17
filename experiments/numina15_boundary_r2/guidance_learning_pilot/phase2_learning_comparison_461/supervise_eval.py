"""Dispatch only pending endpoint evaluation tasks, retaining per-chunk atomic results."""
from settings import *
from evaluate import sets,chunks,ready
import subprocess
import time
import fcntl

def main():
    joblist=list(chunks(sets()))
    active={}
    devices=list(map(int,sys.argv[1:]))
    assert len(set(devices))==len(devices) and all(0<=v<=7 for v in devices)
    while not (OUT/'preflight_report.md').exists():time.sleep(10)
    while True:
        for dev,p in list(active.items()):
            if p.poll() is None:continue
            if p.returncode:raise RuntimeError(f"Evaluation worker {dev} failed. See logs/eval-{dev}.log")
            del active[dev]
        pending=[t for t in joblist if not t[3].exists()]
        if not pending and not active:break
        if any(ready(t[0]) for t in pending):
            for dev in devices:
                if dev in active:continue
                busy=subprocess.check_output(['nvidia-smi','-i',str(dev),'--query-compute-apps=pid','--format=csv,noheader'],text=True)
                if busy.strip():continue
                # Leave designated training devices alone until the trainer has committed the final checkpoint.
                assigned={0:ARMS[0],1:ARMS[0],2:ARMS[1],3:ARMS[1],4:ARMS[2]}
                if dev in assigned and not (OUT/assigned[dev]/'checkpoint-116/adapter_config.json').is_file():continue
                with (OUT/'logs'/f'eval-{dev}.log').open('a') as log:
                    active[dev]=subprocess.Popen([sys.executable,'-Bu',str(OUT/'evaluate.py')],stdout=log,stderr=subprocess.STDOUT,
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(dev),HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false'))
        time.sleep(20)
if __name__=='__main__':
    with (OUT/'evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
