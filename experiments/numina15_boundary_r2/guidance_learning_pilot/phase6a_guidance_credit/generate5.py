from data5 import *
import subprocess,signal,time
from safetensors.torch import load_file
from peft import get_peft_model_state_dict
import torch
def sync(m,folder):
    m.save_pretrained(folder,save_embedding_layers=False)
    file=folder/'adapter_model.safetensors';saved=load_file(str(file))
    live=get_peft_model_state_dict(m);assert live.keys()==saved.keys() and all(torch.equal(live[k].detach().cpu(),v) for k,v in saved.items())
    return base.digest(file)
class Generator:
    def __init__(self,folder,gpu,log):
        import tempfile
        self.tmp=tempfile.TemporaryDirectory(dir=folder);self.dir=Path(self.tmp.name)
        self.log=log.open('a');self.gpu=gpu
        env={k:v for k,v in os.environ.items() if k not in {'RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT','GROUP_RANK','ROLE_RANK','ROLE_WORLD_SIZE'} and not k.startswith('TORCHELASTIC_')}
        self.p=subprocess.Popen([sys.executable,'-Bu',__file__,'serve',str(self.dir),str(os.getpid())],start_new_session=True,
           env=dict(env,CUDA_VISIBLE_DEVICES=str(gpu),VLLM_WORKER_MULTIPROC_METHOD='fork'),stdout=self.log,stderr=subprocess.STDOUT)
    def generate(self,adapter,sha,xs,seeds,cap,version):
        dump(self.dir/'request.json',dict(adapter=str(adapter),sha=sha,xs=xs,seeds=seeds,cap=cap,version=version))
        p=self.dir/'response.json'
        while not p.exists():
            if self.p.poll() is not None:raise RuntimeError(f'generator exited on GPU {self.gpu}: {self.p.returncode}')
            time.sleep(.1)
        result=json.loads(p.read_text());p.unlink()
        assert result['sha']==sha and result['version']==version
        return result['records']
    def close(self):
        if self.p.poll() is None:
            os.killpg(self.p.pid,signal.SIGTERM)
            try:self.p.wait(timeout=15)
            except subprocess.TimeoutExpired:os.killpg(self.p.pid,signal.SIGKILL);self.p.wait()
        self.log.close();self.tmp.cleanup()
def serve(folder,parent):
    # The service checked all devices before launch. Check the generation device again after
    # checkpoint restoration, since an unrelated experiment can acquire it in the interim.
    from run5 import available
    if os.environ['CUDA_VISIBLE_DEVICES'] not in available():
        raise RuntimeError('generation GPU was acquired by another workload during startup')
    from sampler import LLM,LoRARequest,SamplingParams
    llm=LLM(model=MODEL,dtype='bfloat16',enable_lora=True,max_lora_rank=64,max_loras=1,max_cpu_loras=1,max_model_len=5120,gpu_memory_utilization=.82,seed=42)
    c=config()
    while os.getppid()==parent:
        p=folder/'request.json'
        if not p.exists():time.sleep(.1);continue
        r=json.loads(p.read_text());p.unlink();version=r['version']
        assert base.digest(Path(r['adapter'])/'adapter_model.safetensors')==r['sha']
        req=LoRARequest(f'current-{version}',version,r['adapter'])
        outputs=llm.generate([{'prompt_token_ids':x} for x in r['xs']],[SamplingParams(seed=s,temperature=c['temperature'],top_p=c['top_p'],top_k=c['top_k'],max_tokens=r['cap']) for s in r['seeds']],lora_request=req,use_tqdm=False)
        assert set(llm.llm_engine.list_loras())=={version};records=[]
        for x,o in zip(r['xs'],outputs,strict=True):
            assert x==list(o.prompt_token_ids);y=o.outputs[0];assert 0<len(y.token_ids)<=r['cap'] and y.finish_reason in ('stop','length')
            records.append(dict(token_ids=list(y.token_ids),text=y.text,finish_reason=y.finish_reason))
        dump(folder/'response.json',dict(version=version,sha=r['sha'],records=records))
if __name__=='__main__':serve(Path(sys.argv[2]),int(sys.argv[3]))
