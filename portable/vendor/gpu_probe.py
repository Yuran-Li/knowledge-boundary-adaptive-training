"""Future target probes only. No checkpoint, model engine, sampling or training."""
import sys,os,datetime,multiprocessing as mp
from multiprocessing import shared_memory
# Single-file upload: keep this block in sync with the sealed PyTorch probe.
GPU_FAMILIES = {
    "L40S": "NVIDIA L40S",
    "NVIDIA L40S": "NVIDIA L40S",
    "NVIDIA RTX 6000 Ada Generation": "NVIDIA RTX 6000 Ada Generation",
    "RTX 6000 Ada Generation": "NVIDIA RTX 6000 Ada Generation",
    "NVIDIA RTX 6000 Ada": "NVIDIA RTX 6000 Ada Generation",
    "RTX 6000 Ada": "NVIDIA RTX 6000 Ada Generation",
}


def same_model(names):
    names = list(names)
    families = {GPU_FAMILIES.get(name) for name in names}
    return len(names) == 8 and None not in families and len(families) == 1


def echo(name):
 b=shared_memory.SharedMemory(name=name)
 try:
  assert b.buf[0]==31
  b.buf[-1]=73
 finally:b.close()
def run():
 import torch
 assert torch.cuda.device_count()==8
 assert same_model(torch.cuda.get_device_name(i) for i in range(8)), 'unsupported or mixed GPU models'
 assert all(torch.cuda.get_device_capability(i)==(8,9) for i in range(8))
 if sys.argv[1]=='inventory':
  assert torch.version.cuda=='12.4'
  import vllm,triton,xformers
  import vllm._C,vllm.vllm_flash_attn._vllm_fa2_C
  print(torch.__version__,vllm.__version__,triton.__version__,xformers.__version__)
  b=shared_memory.SharedMemory(create=True,size=8<<20)
  try:
   b.buf[0]=31
   p=mp.get_context('spawn').Process(target=echo,args=(b.name,));p.start();p.join(30)
   assert p.exitcode==0 and b.buf[-1]==73
  finally:b.close();b.unlink()
 else:
  assert sys.argv[1]=='rank' and int(os.environ['WORLD_SIZE'])==8
  import torch.distributed as dist
  i=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(i)
  dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=90))
  try:
   with torch.no_grad():
    x=torch.full((64,64),float(i+1),device='cuda')
    dist.all_reduce(x)
    assert (x==36).all().item()
    torch.cuda.synchronize()
    print('rank PASS',i)
  finally:dist.destroy_process_group()
if __name__=='__main__':run()
