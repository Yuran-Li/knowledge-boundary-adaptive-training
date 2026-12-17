from prepare import *
import subprocess,os,fcntl,time
from run5 import available
B=C.parent/'phase5b_no_sft'
def ready():
    for key in ['C2','C3']:
        files=list((B/'evaluation'/key).glob('*/*.timing'))
        if len(files)!=134 or sum(load(f)['responses'] for f in files)!=10800:return False
    return True
if __name__=='__main__':
    with open(C/'queue.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print('Waiting for C2 and C3 generation.',flush=True)
        while not ready():time.sleep(120)
        while len(ds:=available())<4:time.sleep(60)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(ds[:4]))
        print('Replay on',ds[:4],flush=True)
        t=time.time()
        run=subprocess.run([sys.executable,'-B','-m','torch.distributed.run','--standalone','--nproc_per_node=4','replay.py'],cwd=C,env=env)
        d.dump(C/'receipts'/f'cost-{time.time_ns()}.json',dict(devices=ds[:4],seconds=time.time()-t,returncode=run.returncode))
        run.check_returncode()
        subprocess.run([sys.executable,'-B','analyze.py'],cwd=C,check=True)
