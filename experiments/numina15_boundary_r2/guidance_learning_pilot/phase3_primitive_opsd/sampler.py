"""Persistent on-policy inference process. A different verified adapter ID per update."""
from settings import *
import time
from transformers import PreTrainedTokenizerBase
if not hasattr(PreTrainedTokenizerBase,'all_special_tokens_extended'):
    PreTrainedTokenizerBase.all_special_tokens_extended=property(lambda self:self.all_special_tokens)
# vLLM 0.8.4 calls the old cachetools 5.x LRU touch method name.
import cachetools
if not hasattr(cachetools.LRUCache,'_LRUCache__update'):
    cachetools.LRUCache._LRUCache__update=cachetools.LRUCache._LRUCache__touch
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

def main():
    folder=Path(sys.argv[1]);parent=int(sys.argv[2])
    llm=LLM(model=MODEL,dtype='bfloat16',enable_lora=True,max_lora_rank=64,max_loras=1,max_cpu_loras=1,
            max_model_len=5120,gpu_memory_utilization=.8,seed=42)
    out=folder/'result.json'
    while os.getppid()==parent:
        path=folder/'request.json'
        if not path.exists():
            time.sleep(.1);continue
        r=json.loads(path.read_text());path.unlink()
        assert digest(folder/'adapter_model.safetensors')==r['adapter_sha']
        req=LoRARequest(f"step-{r['version']}",r['version'],str(folder))
        params=[SamplingParams(temperature=.7,top_p=.8,top_k=20,seed=s,max_tokens=r['cap']) for s in r['seeds']]
        outs=llm.generate([{'prompt_token_ids':v} for v in r['xs']],params,lora_request=req,use_tqdm=False)
        assert set(llm.llm_engine.list_loras())=={req.lora_int_id}
        records=[]
        for o,x in zip(outs,r['xs'],strict=True):
            assert list(o.prompt_token_ids)==x
            y=o.outputs[0]
            records.append(dict(token_ids=list(y.token_ids),text=y.text,finish_reason=y.finish_reason))
        dump(out,dict(version=r['version'],adapter_sha=r['adapter_sha'],outputs=records))
if __name__=='__main__':main()
