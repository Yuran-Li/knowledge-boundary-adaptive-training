"""One fixed, isolated numerical comparison on the original full R1 checkpoint."""
from check6 import *
import checkpoint5 as ck
from train import setup,fingerprint
from torch.nn.attention import sdpa_kernel,SDPBackend
def fixed_example():
    # R1 independent engineering example only. It cannot determine the cohort or D updates.
    i=os.environ['KBAT_SMOKE_ID']
    f=ARCHIVE/'phase5a_kbat/evaluation/R1/Zero/0016.jsonl'
    assert i in roster_ids()
    rr=[o for o in read(f) if o['id']==i];gs=[g['reward'] for g in read(f.with_suffix('.grades')) if g['id']==i]
    assert len(rr)==len(gs)==8 and 0<sum(gs)<8 and gs[4]==1 and rr[4]['sample_index']==4
    x,h,_=load(R1_INPUTS/'cache/encoded.json')[i];y=rr[4]['token_ids']
    assert x==tokenizer().encode(rr[4]['prompt'],add_special_tokens=False) and len(y)==139 and boundary(y)
    return i,x,h,y,float(d.advantages(gs)[4]),sum(gs)
def l2(v):return float(torch.stack([x.norm().square() for x in v]).sum().sqrt())
def main():
    from run5 import available
    assert os.environ['CUDA_VISIBLE_DEVICES'] in available()
    i,x,h,y,adv,k=fixed_example();c=config();seal=load(R1_INPUTS/'freeze.json')
    m,ps,_,_=setup();m.train();opt=torch.optim.AdamW(ps,lr=c['lr'],betas=tuple(c['betas']),eps=c['eps'],weight_decay=c['weight_decay'])
    state=ck.load(R1,m,opt,load(R1_INPUTS/'cache/order.json'),seal['manifest'],seal['config'],0)
    assert fingerprint(m)==load(OUT/'protocol.json')['r1_adapter']
    assert trigger(state['history'][i][0],k,True)
    initial=[p.detach().clone() for p in ps];moments=copy.deepcopy(opt.state_dict());rng=ck.rng_state()
    frozen=[(q,q._version) for q in m.parameters() if not q.requires_grad]
    def run(fn,**kw):
        with torch.no_grad():torch._foreach_copy_(ps,initial)
        opt.load_state_dict(copy.deepcopy(moments));ck.restore_rng(rng);opt.zero_grad(set_to_none=True)
        loss=fn(m,x,h,y,'RLVR',adv,1/64,c,**kw)
        assert all(q.grad is None and q._version==v for q,v in frozen)
        grad=[p.grad.detach().clone() for p in ps]
        torch.nn.utils.clip_grad_norm_(ps,c['clip'],error_if_nonfinite=True);opt.step()
        assert all(int(o['step'])==251 for o in opt.state.values())
        return loss,grad,[p.detach()-q for p,q in zip(ps,initial)]
    # Isolate equality of the objectives from nondeterministic fused attention reductions.
    with sdpa_kernel(SDPBackend.MATH):
        ref=run(old.backward)
        def compare(test):
            return dict(loss_err=float((ref[0]-test[0]).abs().max()),kl_err=abs(float(ref[0][2]-test[0][2])),
                grad_rel=l2(torch._foreach_sub(ref[1],test[1]))/l2(ref[1]),step_rel=l2(torch._foreach_sub(ref[2],test[2]))/l2(ref[2]))
        off=compare(run(d.backward));one=compare(run(d.backward,force_ones=True))
        for v in [off,one]:assert v['loss_err']<1e-5 and v['kl_err']<1e-6 and max(v['grad_rel'],v['step_rel'])<.01,v
        record={};on=compare(run(d.backward,record=record))
        assert record['changed'] and on['grad_rel']>max(1e-6,5*one['grad_rel']) and on['kl_err']<1e-6,on
        mask,cut=eligible(y)
        expected=phase6_weights(True,0,k,True,record['h_logp'],record['p_logp'],[True]*len(y),mask)
        assert max(abs(a-b) for a,b in zip(expected,record['weights']))<1e-7
        with torch.no_grad(),m.disable_adapter():
            for prefix,key in [(x,'p_logp'),(h,'h_logp')]:
                seq=torch.tensor([prefix+y],device='cuda')
                hidden=m.get_base_model().model(input_ids=seq,use_cache=False).last_hidden_state
                positions=torch.arange(len(y),device='cuda')+len(prefix)-1
                v=hidden[0,positions]
                logits=torch.cat([m.get_output_embeddings()(s).float().log_softmax(-1) for s in v.split(128)])
                assert torch.allclose(logits[torch.arange(len(y)),y].cpu(),torch.tensor(record[key]),atol=1e-5,rtol=1e-5)
    # Exercise actual production kernel and reload from disk after discarding the step.
    prod={};val=run(d.backward,record=prod)
    assert prod['changed'] and torch.isfinite(val[0]).all() and l2(val[1])>0
    path=OUT/'tests/isolated.pt'
    ck.save(path,m,opt,dict(smoke=True),[ck.rng_state()],[],seal['manifest'],seal['config'])
    ck.load(R1,m,opt,load(R1_INPUTS/'cache/order.json'),seal['manifest'],seal['config'],0)
    assert all(torch.equal(p,q) for p,q in zip(ps,initial)) and all(int(o['step'])==250 for o in opt.state.values())
    path.unlink()
    dump(OUT/'tests/gpu.json',dict(passed=True,id=i,sample=4,group_correct=k,off=off,ones=one,on=on,production_credit=prod,
        original_loss=ref[0].tolist(),peak_bytes=torch.cuda.max_memory_allocated(),fork=base.digest(R1),restored=True))
    print('GPU smoke passed',off,one,on,flush=True)
if __name__=='__main__':main()
