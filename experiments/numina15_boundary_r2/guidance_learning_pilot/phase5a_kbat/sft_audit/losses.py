"""Run the serialized production functions on deterministic synthetic CPU tensors."""
from paths import *
import ast,copy,sys
from types import SimpleNamespace as NS
from contextlib import nullcontext,contextmanager
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(D))
import objectives as obj
sys.path.insert(0,str(E/'sft_kl_0p1'))
from objective import losses
torch.set_num_threads(1);torch.manual_seed(42)
def function(file,name,env,redirect=False):
    nodes=[n for n in ast.walk(ast.parse(file.read_text())) if isinstance(n,ast.FunctionDef) and n.name==name]
    assert len(nodes)==1
    node=nodes[0]
    if redirect:
        for c in ast.walk(node):
            if isinstance(c,ast.Constant) and c.value=='cuda':c.value='cpu'
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(file),'exec'),env)
    return env[name]
class Toy(nn.Module):
    def __init__(self):
        super().__init__();self.base=torch.randn(19,19)*.3;self.delta=nn.Parameter(torch.randn(19,19)*.12);self.off=False
    def get_base_model(self):return NS(model=self.encode)
    def get_output_embeddings(self):return nn.Identity()
    def encode(self,input_ids,use_cache):
        state=input_ids.cumsum(1)%19
        return NS(last_hidden_state=self.base[state] if self.off else (self.base+self.delta)[state])
    @contextmanager
    def disable_adapter(self):
        self.off=True
        try:yield
        finally:self.off=False
results=[]
def compare(label,a,b,g,h):
    ae=float((g-h).abs().max());scale=float(h.abs().max())
    le=abs(float(a)-float(b))
    results.append(dict(test=label,loss=float(a),reference=float(b),loss_abs=le,loss_rel=le/max(abs(float(b)),1e-8),grad_abs=ae,grad_rel_linf=ae/max(scale,1e-8),atol=2e-6,rtol=2e-5))
    torch.testing.assert_close(g,h.to(g),atol=2e-6,rtol=2e-5)
    assert le<2e-6+2e-5*abs(float(b))
def oracle(m,x,h,y,k,adv,c):
    def logits(p,ref):
        ix=(torch.tensor(p+y).cumsum(0)%19)[len(p)-1:-1];return (m.base if ref else m.base+m.delta)[ix].double()
    z=logits(x,False);v=logits(h if k=='OPSD' else x,True)
    if k=='RLVR':z=z/c['temperature'];v=v/c['temperature']
    a=z-z.logsumexp(1,keepdim=True);b=v-v.logsumexp(1,keepdim=True)
    pos=torch.arange(len(y));lp=a[pos,y]
    if k=='SFT':return -lp.mean()
    if k=='OPSD':return (a.exp()*(a-b)).sum(1).mean()
    if k=='RET':return (b.exp()*(b-a)).sum(1).mean()
    d=b[pos,y]-lp
    return (-adv*(lp-lp.detach()).exp()+c['kl_coef']*(d.exp()-1-d)).mean()
def joint():
    c=js(D/'config.yaml');weights=obj.weights
    examples=function(D/'trainer5.py','examples',dict(weights=weights,advantages=obj.advantages))
    cases=[['SFT'],['RLVR'],['OPSD'],['SFT','RLVR','OPSD','SKIP'],['SFT','RLVR','SFT','OPSD','RET','SKIP'],['SKIP']*3+['SFT'],['SFT','SFT','SFT','RLVR','OPSD','RET','RET']]
    for number,kinds in enumerate(cases):
        v={};enc={};roll={};bank={};picks=[];expected=[]
        active=sum(k not in ('SKIP','RET') for k in kinds)
        for i,k in enumerate(kinds):
            x=[1,2,3][:1+i%3];h=x+[6,3];demo=[4]*(1 if i%2 else 137)+[2,1]
            enc[i]=(x,h,demo);rr=[1,0,0,1,0,0,0,0] if k=='RLVR' else [0]*8
            if k=='RET':
                bank[i]=[dict(tokens=demo)];picks.append((i,0));expected.append((k,x,x,demo,0,kinds.count('SFT')/(active*kinds.count('RET'))));continue
            v[i]=dict(action=k,rewards=rr)
            if k=='SFT':expected.append((k,x,x,demo,0,1/active))
            if k not in ('RLVR','OPSD'):continue
            roll[i]=[dict(token_ids=[j+1]*(j+1)+[2]) for j in range(8)]
            z=torch.tensor(rr,dtype=torch.double);sd=((z-z.mean()).square().sum()/7).sqrt()
            for j,o in enumerate(roll[i]):expected.append((k,x,h,o['token_ids'],float((z[j]-z.mean())/(sd+1e-6)),1/(8*active)))
        work=examples(v,picks,roll,enc,bank,c);m=Toy()
        val=sum(w*oracle(m,x,h,y,k,ad,c) for k,x,h,y,ad,w in expected);val.backward()
        for ranks,partition in [(1,1),(2,1),(4,1),(4,3)]:
            grads=[];total=0
            for rank in range(ranks):
                worker=copy.deepcopy(m);worker.zero_grad()
                shard=work[rank::ranks];local=torch.zeros_like(worker.delta)
                for begin in range(0,len(shard),partition):
                    worker.zero_grad()
                    for k,i,x,h,y,adv,w in shard[begin:begin+partition]:
                        total+=w*obj.backward(worker,x,h,y,k,adv,w,c)[0].item()
                    local+=worker.delta.grad
                grads.append(local)
            compare('KBAT '+'+'.join(kinds)+' shard='+str(ranks)+' partition='+str(partition),total,val.detach(),sum(grads),m.delta.grad)
def native():
    src=CURE/'verl/trainer/fsdp_sft_trainer.py'
    fn=function(src,'_compute_loss_and_backward',dict(torch=torch,nn=nn,nullcontext=nullcontext))
    for sizes in [[(3,1)],[(2,5),(7,131)]]:
        xmax=max(x+y for x,y in sizes)+3;ids=torch.randint(0,19,(len(sizes),xmax))
        mask=torch.zeros_like(ids);att=mask.clone()
        for j,(x,y) in enumerate(sizes):mask[j,x:x+y]=1;att[j,:x+y]=1
        z=torch.randn(*ids.shape,19,requires_grad=True);t=torch.randn_like(z)
        self=NS(use_remove_padding=False,device_name='cpu',config=NS(data=NS(balance_dp_token=False)),model=NS(config=NS(vocab_size=19)),fsdp_model=lambda **kw:NS(logits=z))
        batch=dict(input_ids=ids,loss_mask=mask,attention_mask=att,position_ids=att.cumsum(1)-1)
        n=int(mask.sum());q=z.double().log_softmax(-1);ref=t.double().log_softmax(-1)
        ce=-sum(q[j,l-1,ids[j,l]] for j,(x,y) in enumerate(sizes) for l in range(x,x+y))/n
        kval=sum((ref[j,l-1].exp()*(ref[j,l-1]-q[j,l-1])).sum() for j,(x,y) in enumerate(sizes) for l in range(x,x+y))/n
        for label in ['standard','standard+KL']:
            if label=='standard':value=fn(self,batch.copy());target=ce
            else:
                a,b=losses(z,t,ids,mask);value=a+.1*b;value.backward();target=ce+.1*kval
            compare(label+str(sizes),value.detach(),target.detach(),z.grad,torch.autograd.grad(target,z,retain_graph=True)[0]);z.grad=None
    m=Toy();env=dict(torch=torch,F=F)
    function(P2/'train.py','hidden',env,True)
    fn=function(P2/'train.py','update_question',env,True)
    for y in [[2],[1]*134+[2]]:
        m.zero_grad();val=fn(m,[1,2],[],y,False,1);g=m.delta.grad.clone();m.zero_grad();ref=oracle(m,[1,2],[],y,'SFT',0,{})
        ref.backward();compare('Phase2 SFT CPU device redirection length '+str(len(y)),val,ref.detach(),g,m.delta.grad)
if __name__=='__main__':
    native();joint();put('loss_normalization_tests.csv',results)
