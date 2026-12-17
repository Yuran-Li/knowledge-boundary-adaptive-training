from settings import *
import shutil
import subprocess
import tempfile
import time
import torch
from torch.nn import functional as F
from peft import get_peft_model,LoraConfig,get_peft_model_state_dict,set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoTokenizer,AutoModelForCausalLM

def setup():
    torch.manual_seed(42)
    base=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,local_files_only=True).to('cuda')
    base.eval()
    probe=torch.tensor([[42,43]],device='cuda')
    with torch.no_grad(): ref=base(probe).logits.detach()
    model=get_peft_model(base,LoraConfig(r=64,lora_alpha=128,target_modules=MODULES,lora_dropout=0.,bias='none',task_type='CAUSAL_LM'))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    with model.disable_adapter(),torch.no_grad():
        assert torch.equal(model(probe).logits,ref)
    for n,p in model.named_parameters():assert p.requires_grad==('lora_' in n)
    params=[p for p in model.parameters() if p.requires_grad]
    assert all(p.dtype==torch.float32 for p in params)
    return model,params,probe,ref

def fingerprint(model):
    h=hashlib.sha256()
    for n,v in sorted(get_peft_model_state_dict(model).items()):
        h.update(n.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def reverse(z,t):
    a=F.log_softmax(z.float(),dim=-1);b=F.log_softmax(t.detach().float(),dim=-1)
    return (a.exp()*(a-b)).sum(-1)

def hidden(model,x,y):
    backbone=model.get_base_model().model
    h=backbone(input_ids=torch.tensor([x+y],device='cuda'),use_cache=False).last_hidden_state
    return h[0,len(x)-1:len(x)+len(y)-1]

def update_question(model,x,h,y,distill,denom):
    model.eval()
    if distill:
        with torch.no_grad(),model.disable_adapter(): teacher=hidden(model,h,y)
    model.train()
    student=hidden(model,x,y)
    # Backpropagate through small vocabulary-logit blocks, then through the backbone once.
    leaf=student.detach().requires_grad_()
    head=model.get_output_embeddings()
    total=0.
    for start in range(0,len(y),128):
        sl=slice(start,start+128)
        z=head(leaf[sl])
        if distill:
            with torch.no_grad():t=head(teacher[sl])
            loss=reverse(z,t).sum()/len(y)
        else:
            loss=F.cross_entropy(z.float(),torch.tensor(y[sl],device='cuda'),reduction='sum')/len(y)
        (loss/denom).backward()
        total+=loss.detach().item()
    student.backward(leaf.grad)
    return total

class Sampler:
    def __init__(self,dest):
        self.temp=tempfile.TemporaryDirectory(dir=dest)
        self.path=Path(self.temp.name)
        self.log=(dest/'sampler.log').open('a')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=os.environ['ROLLOUT_GPU'])
        self.proc=subprocess.Popen([sys.executable,'-Bu',str(OUT/'sampler.py'),str(self.path),str(os.getpid())],env=env,stdout=self.log,stderr=subprocess.STDOUT)
    def generate(self,model,xs,seeds,cap,step):
        model.save_pretrained(self.path,save_embedding_layers=False)
        checksum=digest(self.path/'adapter_model.safetensors')
        # Verify serialized trainable values against live tensors for each optimizer batch.
        live=get_peft_model_state_dict(model)
        saved=load_file(str(self.path/'adapter_model.safetensors'))
        assert saved.keys()==live.keys() and all(torch.equal(v,live[k].detach().cpu()) for k,v in saved.items())
        dump(self.path/'request.json',dict(xs=xs,seeds=seeds,cap=cap,version=step,adapter_sha=checksum))
        p=self.path/'result.json'
        while not p.exists():
            if self.proc.poll() is not None:raise RuntimeError('Rollout worker exited; inspect '+str(self.log.name))
            time.sleep(.2)
        r=json.loads(p.read_text());p.unlink()
        assert r['version']==step and r['adapter_sha']==checksum
        return r['outputs'],checksum
    def close(self):
        self.proc.terminate();self.proc.wait();self.log.close();self.temp.cleanup()

def train(arm,smoke):
    dest=OUT/('smoke' if smoke else '')/arm;dest.mkdir(exist_ok=True,parents=True)
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    model,params,probe,ref=setup();count=sum(p.numel() for p in params)
    assert arm==ARM
    initial=fingerprint(model)
    assert initial==json.loads((P2/"smoke_verified.json").read_text())["checks"]["relation_opsd"]["initial"]
    config=json.loads((OUT/'experiment_config.yaml').read_text())
    lr=config['lr'][ARMS.index(arm)]
    optim=torch.optim.AdamW(params,lr=lr,betas=(.9,.95),weight_decay=.01)
    rs=cohort();batches=order();epoch_updates=len(batches)//2
    if smoke:batches=[[0,1],[2]]
    state=dest/'resume.pt'
    begin=0
    if state.exists():
        ck=torch.load(state,map_location='cpu',weights_only=True)
        assert ck['initial']==initial
        set_peft_model_state_dict(model,ck['adapter'])
        optim.load_state_dict(ck['optimizer']);begin=ck['step'];del ck
    distill=arm!='full_solution_sft'
    sampler=Sampler(dest) if distill and begin<len(batches) else None
    try:
        for step in range(begin,len(batches)):
            torch.cuda.synchronize();t0=time.monotonic();torch.cuda.reset_peak_memory_stats()
            batch=[rs[i] for i in batches[step]]
            xh=[encoded(tok,r,arm) for r in batch]
            if distill:
                seeds=[100000+8*step+j for j in range(len(batch))]
                outputs,checksum=sampler.generate(model,[x for x,h in xh],seeds,16 if smoke else 4096,step+1)
            optim.zero_grad(set_to_none=True);records=[]
            for j,(r,(x,h)) in enumerate(zip(batch,xh,strict=True)):
                y=outputs[j]['token_ids'] if distill else h
                assert y and len(x)+len(y)<=model.config.max_position_embeddings
                loss=update_question(model,x,h,y,distill,len(batch))
                item=dict(id=r['id'],group=r['subgroup'],loss=loss,student_prompt_tokens=len(x))
                if distill:
                    item.update(**outputs[j],seed=seeds[j],generated_tokens=len(y),teacher_context_tokens=len(h),
                                teacher_forward_tokens=len(h)+len(y),adapter_sha256=checksum)
                else:item.update(supervised_tokens=len(y))
                records.append(item)
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item()
            old=[p.detach().clone() for p in params];optim.step()
            delta=torch.stack([torch.linalg.vector_norm(p.detach()-v).square() for p,v in zip(params,old)]).sum().sqrt().item();del old
            assert norm>0 and delta>0
            if smoke:
                model.eval()
                with torch.no_grad():
                    changed=model(probe).logits
                    with model.disable_adapter():restored=model(probe).logits
                    assert torch.equal(restored,ref) and not torch.equal(changed,ref)
                assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
            torch.cuda.synchronize()
            row=dict(arm=arm,step=step+1,initial_adapter_sha=initial,records=records,loss=sum(r['loss'] for r in records)/len(records),
                gradient_norm=norm,lr=lr,trainable=count,adapter_delta_l2=delta,elapsed_seconds=time.monotonic()-t0,
                allocated_gpus=2 if distill else 1,peak_train_gpu_bytes=torch.cuda.max_memory_allocated())
            dump(dest/f'step-{step+1:03}.json',row)
            if step+1 in (epoch_updates,2*epoch_updates) or smoke:
                model.save_pretrained(dest/f'checkpoint-{step+1}',save_embedding_layers=False)
                saved=load_file(str(dest/f'checkpoint-{step+1}'/'adapter_model.safetensors'))
                assert all(torch.equal(v,get_peft_model_state_dict(model)[k].detach().cpu()) for k,v in saved.items())
            ck=dict(initial=initial,step=step+1,adapter={k:v.detach().cpu() for k,v in get_peft_model_state_dict(model).items()},optimizer=optim.state_dict())
            tmp=dest/'resume.partial';torch.save(ck,tmp);tmp.replace(state);del ck
            print(arm,step+1,len(batch),row['loss'],flush=True)
        if smoke:
            # Maximum-length loss stress, separate from optimizer updates.
            optim.zero_grad(set_to_none=True)
            x,h=max((encoded(tok,r,arm) for r in rs),key=lambda v:len(v[1]))
            y=([tok.eos_token_id]*4096 if distill else h)
            loss=update_question(model,x,h,y,distill,1);assert torch.isfinite(torch.tensor(loss))
            dump(dest/'passed.json',dict(initial=initial,peak_bytes=torch.cuda.max_memory_allocated(),max_length_loss=loss))
    finally:
        if sampler:sampler.close()
if __name__=='__main__':train(sys.argv[1],len(sys.argv)>2 and sys.argv[2]=='smoke')
