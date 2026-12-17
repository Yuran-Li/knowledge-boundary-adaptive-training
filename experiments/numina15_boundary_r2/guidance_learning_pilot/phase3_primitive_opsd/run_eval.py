"""Run only the fixed Primitive endpoint, distributing atomic chunks across idle devices."""
from settings import *
from evaluate import chunks,sets,ENDPOINT
import subprocess
import time
import fcntl

def main():
    jobs=list(chunks(sets()));active={};devices=list(map(int,sys.argv[1:]))
    assert devices and len(set(devices))==len(devices) and all(0<=d<=7 for d in devices)
    assert (OUT/ARM/f'checkpoint-{ENDPOINT}/adapter_model.safetensors').is_file()
    assert json.loads((OUT/ARM/f'step-{ENDPOINT:03}.json').read_text())['step']==ENDPOINT
    while True:
        for d,p in list(active.items()):
            if p.poll() is None:continue
            if p.returncode:raise RuntimeError(f"GPU {d} evaluation worker failed; inspect logs/eval-{d}.log")
            del active[d]
        pending=[p for _,_,_,p in jobs if not p.exists()]
        if not pending and not active:break
        for d in devices:
            if d in active or len(active)>=len(pending):continue
            busy=subprocess.check_output(['nvidia-smi','-i',str(d),'--query-compute-apps=pid','--format=csv,noheader'],text=True)
            if busy.strip():continue
            with (OUT/'logs'/f'eval-{d}.log').open('a') as f:
                active[d]=subprocess.Popen([sys.executable,'-Bu',str(OUT/'evaluate.py')],stdout=f,stderr=subprocess.STDOUT,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(d)))
        time.sleep(10)
if __name__=='__main__':
    with (OUT/'evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
