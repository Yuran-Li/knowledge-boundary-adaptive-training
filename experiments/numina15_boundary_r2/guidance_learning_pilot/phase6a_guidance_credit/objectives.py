import torch
from torch.nn import functional as F
def advantages(rewards):
    r=torch.as_tensor(rewards,dtype=torch.float32)
    return (r-r.mean())/(r.std()+1e-6)
def kl(z,t,forward):
    a=z.float().log_softmax(-1);b=t.detach().float().log_softmax(-1)
    return (b.exp()*(b-a)).sum(-1) if forward else (a.exp()*(a-b)).sum(-1)
def grpo(lp,old,ref,adv):
    ratio=(lp-old.detach()).clamp(-20,20).exp()
    pg=torch.maximum(-adv*ratio,-adv*ratio.clamp(.8,1.2))
    pg=torch.where(adv<0,torch.minimum(pg,-adv*3),pg)
    d=(ref.detach()-lp).clamp(-20,20)
    return pg,(d.exp()-d-1).clamp(-10,10)
def response(h,n,t):return h[0,n-1:n+t-1]
def weights(actions,picks,c):
    n=sum(a!='SKIP' for a in actions);s=actions.count('SFT')
    if not n:return dict(RLVR=0.,OPSD=0.,SFT=0.,RET=0.)
    return dict(RLVR=1/n,OPSD=c['lambda_opsd']/n,SFT=c['lambda_sft']/n,RET=c['lambda_ret']*s/(n*len(picks)) if picks else 0.)
def hidden(m,x,y):
    seq=torch.tensor([x+y],device=next(m.parameters()).device);return response(m.get_base_model().model(input_ids=seq,use_cache=False).last_hidden_state,len(x),len(y))
def backward(m,x,h,y,kind,adv,scale,c,record=None,force_ones=False):
    # Native actor uses one on-policy PPO minibatch, detached current log p, and low_var_kl.
    # One microbatch is one unpadded response. Each question's eight microbatch means carry equal weight.
    head=m.get_output_embeddings();t=None
    if kind!='SFT':
        with torch.no_grad(),m.disable_adapter():t=hidden(m,h if kind=='OPSD' else x,y)
    w=None
    if record is not None:
        from credit import credit
        assert kind=='RLVR' and adv>0
        w=credit(m,x,h,y,t,record)
    if force_ones:w=torch.ones(len(y),device=t.device)
    s=hidden(m,x,y);leaf=s.detach().requires_grad_();token=torch.tensor(y,device=s.device)
    values=torch.zeros(3,device=s.device)
    for i in range(0,len(y),128):
        sl=slice(i,i+128);z=head(leaf[sl]).float()
        if t is not None:
            with torch.no_grad():v=head(t[sl]).float()
        if kind=='SFT':loss=F.cross_entropy(z,token[sl],reduction='sum')/len(y)
        elif kind=='RLVR':
            idx=token[sl,None];lp=(z/c['temperature']).log_softmax(-1).gather(1,idx).flatten()
            ref=(v/c['temperature']).log_softmax(-1).gather(1,idx).flatten()
            pg,k=grpo(lp,lp.detach(),ref,torch.as_tensor(adv,device=s.device))
            if w is not None:pg=pg*w[sl].detach()
            pg=pg.sum()/len(y);k=k.sum()/len(y)
            loss=pg+c['kl_coef']*k;values[1:]+=torch.stack([pg.detach(),k.detach()])
        else:loss=kl(z,v,kind=='RET').sum()/len(y)
        (scale*loss).backward();values[0]+=loss.detach()
    s.backward(leaf.grad);return values.detach()
