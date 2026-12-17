from credit import *
import importlib.util,copy,types,contextlib
import objectives as d
from routing import action,plan,initial
from torch.nn.utils import clip_grad_norm_
spec=importlib.util.spec_from_file_location('original_objectives',B/'objectives.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
def checks():
    st=initial(['a','b','c'],[]);r={'a':[0]*8,'b':[0,1,0,1,0,1,0,0],'c':[1]*8}
    visits,_,_,picks=plan(st,list(r),r,{},'D',42)
    assert not picks and [v['action'] for v in visits.values()]==['OPSD','RLVR','SKIP']
    n=0
    for prev in ['OPSD','SKIP','RLVR']:
        for cnt in range(9):
            for k in range(9):
                rewards=[1]*k+[0]*(8-k)
                assert action(rewards,0)[1]==('OPSD' if not k else 'SKIP' if k==8 else 'RLVR')
                for correct in [0,1]:
                    g=dict(action=prev,correct=cnt)
                    on=trigger(g,k,correct);h=[.12,3.,-1.,.4];p=[0.]*4
                    w=phase6_weights(prev=='OPSD',cnt,k,correct,h,p,[1]*4,[1,1,1,0])
                    assert on==(max(w)>1) and w[-1]==1;n+=1
    torch.manual_seed(42)
    for j in range(80):
        a=torch.randn(j,requires_grad=True);b=torch.randn(j,requires_grad=True);pm=torch.rand(j)>.1;el=torch.rand(j)>.2
        w=normalize(a,b,pm&el);v=phase6_weights(True,0,3,True,a.detach().tolist(),b.detach().tolist(),pm,el)
        assert not w.requires_grad and torch.allclose(w,torch.tensor(v),atol=1e-7,rtol=0)
        assert (w[~(pm&el)]==1).all() and (w>=.5).all() and (w<=2.).all()
        if (pm&el).any():assert abs(float(w[pm&el].double().mean())-1)<1e-6
    for diff in [-4.,0.,.1,1.,1e30]:
        assert (normalize(torch.full((5,),diff),torch.zeros(5),torch.ones(5,dtype=torch.bool))==1).all()
    for v in [float('inf'),float('nan')]:
        try:normalize(torch.tensor([v,1.]),torch.zeros(2),torch.ones(2,dtype=torch.bool))
        except ValueError:pass
        else:raise AssertionError('nonfinite')
    t=tokenizer()
    for s in [r'no box',r'bad \boxed{3',r'bad \boxed{}',r'\boxed{1} incomplete \boxed{4']:
        assert boundary(t.encode(s,add_special_tokens=False)) is None
    for s in [r'Greek π 中文 \boxed{\frac{2}{3}} end',r'first \boxed{1} then \boxed{22}',r'abc \boxed {x^{2}} xxx',r'abc<|im_end|> reasoning \boxed{1}']:
        y=t.encode(s,add_special_tokens=False)+[t.eos_token_id]
        mask,cut=eligible(y)
        assert cut and not any(mask[cut:]) and not mask[-1] and all(not mask[i] for i,v in enumerate(y) if v in special())
        assert len(t.decode(y[:cut]))<=s.rindex('\\boxed')<len(t.decode(y[:cut+1]))
    for n0 in [2,11,16]:
        seq=torch.arange(n0+5).view(1,-1,1)
        assert d.response(seq,n0,5).flatten().tolist()==list(range(n0-1,n0+4))
    return dict(truth_table=n,normalization_trials=80,boundary_tests=8)
class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__();self.offset=torch.nn.Parameter(torch.tensor([.03,-.01,.02]))
        self.head=torch.nn.Linear(3,32,bias=False);self.head.weight.requires_grad_(False)
        self.config=types.SimpleNamespace(max_position_embeddings=4096);self.disabled=False
    def get_base_model(self):return self
    def get_output_embeddings(self):return self.head
    @contextlib.contextmanager
    def disable_adapter(self):
        self.disabled=True
        try:yield
        finally:self.disabled=False
    def model(self,input_ids,use_cache=False):
        q=input_ids.float().cumsum(-1)/10
        v=torch.stack([q.sin(),q.cos(),q.tanh()],-1)
        return types.SimpleNamespace(last_hidden_state=v if self.disabled else v+self.offset)
def tiny_test():
    torch.manual_seed(42);m=Tiny();x=[1,3];h=[8,6,7,3,2];y=[1,2,3,4,5,6];c=config()
    def run(fn,**kw):
        m.offset.data.copy_(torch.tensor([.03,-.01,.02]));opt=torch.optim.AdamW([m.offset],lr=c['lr'],betas=tuple(c['betas']),eps=c['eps'],weight_decay=c['weight_decay'])
        opt.zero_grad()
        val=fn(m,x,h,y,'RLVR',1.2,1/24,c,**kw);grad=m.offset.grad.clone();opt.step()
        assert m.head.weight.grad is None
        return val,grad,m.offset.detach().clone()
    v=run(old.backward)
    for w in [run(d.backward),run(d.backward,force_ones=True)]:
        assert all(torch.equal(a,b) for a,b in zip(v,w))
    fallback={};w=run(d.backward,record=fallback)
    assert fallback['reason']=='no_reliable_box' and all(torch.equal(a,b) for a,b in zip(v,w))
    from unittest.mock import patch
    rec={}
    with patch('credit.eligible',return_value=([True]*4+[False]*2,4)):
        u=run(d.backward,record=rec)
    assert rec['changed'] and not torch.equal(v[1],u[1]) and v[0][2]==u[0][2]
    for prefix,key in [(x,'p_logp'),(h,'h_logp')]:
        with torch.no_grad(),m.disable_adapter():
            z=m.head(m.model(torch.tensor([prefix+y])).last_hidden_state)[0].log_softmax(-1)
            assert torch.allclose(z[torch.arange(len(y))+len(prefix)-1,y],torch.tensor(rec[key]))
    m.config.max_position_embeddings=8;rec={};w=run(d.backward,record=rec)
    assert rec['reason']=='context_limit' and all(torch.equal(a,b) for a,b in zip(v,w))
    return dict(loss_kl_grad_adamw_equal=True,policy_grad_change=float((v[1]-u[1]).norm()),mask_and_shift=True)
def cache_plan():
    from evaluation5 import jobs,tasks_for,data,seeds
    cache=set();planned=set();files={}
    for dname,qs in data().items():
        info={r['id']:r for r in qs}
        for f in sorted((C_INPUTS/'evaluation/C2'/dname).glob('*.jsonl')):
            g=f.with_suffix('.grades')
            for a,b in zip(read(f),read(g),strict=True):
                j=a['sample_index'];i=a['id'];s=a['seed'];key=('C2',i,s)
                assert key not in cache and a['checkpoint']=='C2' and a['prompt']==info[i]['prompt'] and s==seeds(dname)[j]
                assert (i,j)==(b['id'],b['sample_index'])
                cache.add(key)
            files[str(f)]=base.digest(f);files[str(g)]=base.digest(g)
    for name,dom,rs,f in jobs():
        for r,j,s in tasks_for(name,dom,rs,f):
            key=(name,r['id'],s)
            assert key not in planned and key not in cache
            planned.add(key)
    assert len(cache)==10800 and len(planned)==11784
    allkeys=cache|planned;ids=roster_ids()
    for dom,qs in data().items():
        for q in qs:
            i=q['id'];ss=set(seeds(dom))
            if i in ids and dom!='Zero':ss.update(range(32004,32008))
            for name in ['C2','D2']:assert all((name,i,s) in allkeys for s in ss)
    fixed(OUT/'c2_cache_sha.json',files)
    return dict(new=len(planned),reused=len(cache),C2_new=sum(k[0]=='C2' for k in planned),primary_n=len(ids))
def cpu():
    assert not torch.cuda.is_initialized()
    r=dict(cpu=checks(),tiny=tiny_test(),plan=cache_plan(),passed=True)
    assert not torch.cuda.is_initialized()
    print(r,flush=True);dump(OUT/'tests/cpu.json',r)
if __name__=='__main__':cpu()
