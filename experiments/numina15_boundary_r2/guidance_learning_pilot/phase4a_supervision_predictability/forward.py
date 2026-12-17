"""Frozen Initial teacher forcing only. One atomic cache file per question."""
from data import *
import fcntl
import subprocess
import time
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer

@torch.inference_mode()
def score(model,x,y,reference=False):
    assert y and x
    seq=torch.tensor([x+y],device='cuda')
    hidden=model.model(input_ids=seq,use_cache=False).last_hidden_state[0,len(x)-1:-1]
    assert hidden.shape[0]==len(y)
    early=(len(y)+4)//5
    values=[]
    for start in range(0,len(y),128):
        logits=model.lm_head(hidden[start:start+128]).float()
        logp=logits.log_softmax(-1)
        if reference:
            tokens=seq[0,len(x)+start:len(x)+start+len(logp)]
            values.append(-logp.gather(1,tokens[:,None]).flatten())
        else:values.append(-(logp.exp()*logp).sum(-1))
    v=torch.cat(values)
    result=[v.mean().item(),v[:early].mean().item()]
    assert np.isfinite(result).all() and min(result)>=0
    return result

def worker():
    from transformers import logging
    logging.set_verbosity_error()
    before=time.monotonic()
    m=AutoModelForCausalLM.from_pretrained(CFG['model'],dtype=torch.bfloat16,local_files_only=True,attn_implementation='sdpa').to('cuda').eval()
    m.requires_grad_(False)
    tok=AutoTokenizer.from_pretrained(CFG['model'],local_files_only=True)
    manifest={r['id']:r for r in phase2.rows()}
    folder=OUT/'cache/forward';folder.mkdir(exist_ok=True)
    init=time.monotonic()-before;completed=0
    for path in chunks():
        groupfile=folder/(path.stem+'.done')
        if groupfile.exists():continue
        with (folder/(path.stem+'.lock')).open('a') as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if groupfile.exists():continue
            rs=rows(path)
            for j in range(0,len(rs),16):
                group=rs[j:j+16];qid=group[0]['id'];out=folder/(qid+'.json')
                if out.exists():continue
                begin=time.monotonic();r=manifest[qid]
                prompt,train_ref=phase2.encoded(tok,r,'full_solution_sft')
                ref=tok.encode(r['reference_solution'],add_special_tokens=False)
                assert tok.decode(ref,clean_up_tokenization_spaces=False)==r['reference_solution'] and train_ref[:len(ref)]==ref
                ref_nll=score(m,prompt,ref,True)[0]
                rr=[]
                for i,item in enumerate(group):
                    assert item['id']==qid and item['checkpoint']=='Initial' and item['sample_index']==i and item['seed']==30000+i
                    y=item['token_ids']
                    assert len(y)==item['generated_tokens'] and tok.encode(item['prompt'],add_special_tokens=False)==prompt
                    overall,early=score(m,prompt,y)
                    rr.append(dict(sample_index=i,length=len(y),early_length=(len(y)+4)//5,overall=overall,early=early,ratio=early/overall))
                torch.cuda.synchronize()
                write_json(out,dict(id=qid,reference_nll=ref_nll,reference_tokens=len(ref),trajectories=rr,gpu_seconds=time.monotonic()-begin,
                                    startup_seconds=init if completed==0 else 0,device=os.environ['CUDA_VISIBLE_DEVICES']))
                completed+=1
            groupfile.write_text('complete\n')
    print('questions completed',completed,flush=True)

def launch(devices):
    workers=[]
    for gpu in devices:
        busy=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-compute-apps=pid','--format=csv,noheader'],text=True)
        if busy.strip():continue
        f=(OUT/'logs'/f'forward-{gpu}.log').open('a')
        with f:
            workers.append(subprocess.Popen([sys.executable,'-Bu',__file__,'worker'],stdout=f,stderr=subprocess.STDOUT,
                 env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1')))
    assert workers,'no idle devices'
    codes=[p.wait() for p in workers]
    assert not any(codes),codes
    assert len(list((OUT/'cache/forward').glob('*.done')))==len(chunks())
if __name__=='__main__':
    if sys.argv[1]=='worker':worker()
    else:launch(sys.argv[1:])
