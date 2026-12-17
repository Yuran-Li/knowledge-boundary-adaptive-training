from data5 import *
from objectives import backward,hidden,kl
from train import setup,fingerprint
import torch,copy
from safetensors.torch import load_file
from peft import set_peft_model_state_dict,get_peft_model_state_dict
from generate5 import sync
def main():
    from routing import initial
    c=config();rs=manifest();ids=[]
    for label,k in [('Zero',2),('Mixed',4),('All-correct',2)]:
        ids+=random.Random(42).sample([r['id'] for r in rs if region(r)==label],k)
    dump(OUT/'engineering/test_ids.json',ids)
    enc=json.loads((OUT/'cache/encoded.json').read_text())
    bank=json.loads((OUT/'cache/bank.json').read_text())
    i=ids[-1];x,h,y=enc[i];y0=bank[i][0]['tokens'][:48]
    m,params,probe,ref=setup();params=list(params);m.train()
    initial_hash=fingerprint(m);assert initial_hash==json.loads((ARCHIVE/'phase2_learning_comparison_461/smoke_verified.json').read_text())['checks']['relation_opsd']['initial']
    frozen={k:p._version for k,p in m.named_parameters() if not p.requires_grad}
    def ret():
        with torch.no_grad():
            with m.disable_adapter():t=m.get_output_embeddings()(hidden(m,x,y0))
            a=m.get_output_embeddings()(hidden(m,x,y0))
            return kl(a,t,True).mean().item()
    before=ret();assert abs(before)<1e-6
    with torch.no_grad():
        for k,p in m.named_parameters():
            if 'lora_B' in k:p.normal_(0,.012)
    changed=ret();assert changed>1e-5
    opt=torch.optim.AdamW(params,lr=1e-5,betas=tuple(c['betas']),weight_decay=.01)
    # Test a local descent direction; the formal AdamW rate is independently tested in the joint step.
    backward(m,x,x,y0,'RET',0.,1,c)
    original=[p.detach().clone() for p in params]
    for local_rate in (.001,.0003,.0001,.00003,.00001):
        with torch.no_grad():
            for p,v in zip(params,original):p.copy_(v).add_(p.grad,alpha=-local_rate)
        after=ret()
        if after<changed:break
    assert after<changed,(before,changed,after)
    del original
    opt.zero_grad()
    norms={}
    for kind in ['RLVR','OPSD','SFT','RET']:
        gs=[None if p.grad is None else p.grad.clone() for p in params]
        v=backward(m,x,h,y[:48] if kind=='SFT' else y0,kind,1.,.25,c)
        assert torch.isfinite(v).all()
        norms[kind]=float(torch.stack([(p.grad if a is None else p.grad-a).norm()**2 for p,a in zip(params,gs)]).sum().sqrt());assert norms[kind]>0
    torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step();opt.zero_grad()
    with m.disable_adapter(),torch.no_grad():assert torch.equal(m(probe).logits,ref)
    assert all(p.grad is None and p._version==frozen[k] for k,p in m.named_parameters() if not p.requires_grad)
    import tempfile
    with tempfile.TemporaryDirectory(dir=OUT/'engineering') as folder:
        sync(m,Path(folder));weight=load_file(str(Path(folder)/'adapter_model.safetensors'))
        prev=fingerprint(m);set_peft_model_state_dict(m,weight);assert fingerprint(m)==prev!=initial_hash
    dump(OUT/'engineering/objectives.json',dict(retention_initial=before,perturbed=changed,after_update=after,gradient_norms=norms,diagnostic_sgd_lr=local_rate,
         initial_sha=initial_hash,peak_bytes=torch.cuda.max_memory_allocated()))
if __name__=='__main__':main()
