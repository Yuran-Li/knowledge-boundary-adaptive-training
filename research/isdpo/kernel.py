"""I-SDPO kernels from bec386b. Embedded in the signed research revision."""
import math
import torch
TOL=dict(prob=2e-5,kl_abs=2e-5,kl_rel=2e-5,entropy=3e-6,sq_abs=1e-16,sq_rel=5e-6,clip_abs=2e-7,clip_rel=1e-5,near=1e-12,direct_rel=.03,direct_param_rel=.08,direct_abs=3e-7,prefill_abs=0.8,prefill_mean=0.16)
def directions(logq,logp):
 q=logq.detach().exp();p=logp.exp()
 f=(q*(logq.detach()-logp)).sum(-1)
 r=(p*(logp-logq.detach())).sum(-1)
 d=0.5*f+0.5*r
 check=0.5*((q-p)*(logq.detach()-logp)).sum(-1)
 return f,r,d,check
def ratio(log, limit=2.0):
 return torch.exp(torch.minimum(log.detach(),log.new_tensor(math.log(limit))))
def rl(lp,adv):
 r=(lp-lp.detach()).exp()
 return -torch.minimum(r*adv,r.clamp(.8,1.2)*adv),r
def target(t):
 t=t.detach().float()
 vals,idx=t.topk(128,dim=-1,sorted=True)
 assert idx.size(1)==128 and (idx.sort(1).values.diff(dim=1)>0).all()
 assert torch.equal(t.gather(1,idx),vals)
 lq=t.log_softmax(-1);H=-(lq.exp()*lq).sum(-1)
 return idx,vals,t.logsumexp(-1),H
def terms(t,z,old,roll,diag=False,*,is_max=2.0,entropy_beta=1.0):
 assert 0 < is_max <= 2 and 0 <= entropy_beta <= 1
 idx,qraw,qden,H=t
 z=z.float();s=z.gather(1,idx);sden=z.detach().logsumexp(-1)
 def compare(q,p):
  lq=q.detach().log_softmax(-1);lp=p.log_softmax(-1)
  f,r,d,check=directions(lq,lp)
  with torch.no_grad():
   assert max((lq.exp().sum(-1)-1).abs().max(),(lp.exp().sum(-1)-1).abs().max())<TOL['prob']
   assert torch.allclose(d,check,atol=TOL['kl_abs'],rtol=TOL['kl_rel'])
   mq=(q.logsumexp(-1)-qden).exp();mp=(p.logsumexp(-1)-sden).exp()
   assert max(mq.max(),mp.max())<=1+TOL['prob']
  return f,r,d,check,mq,mp
 f,r,d,ch,mq,mp=compare(qraw,s)
 u=(-H*entropy_beta).exp().detach();log=(old-roll).detach();w=ratio(log,is_max)
 cost=u*w*d
 with torch.no_grad():
  v=[f,r,d,ch,H,u,old,roll,log,log.exp(),w,mq,mp,cost]
  if diag:
   f0,r0,d0,_,q0,p0=compare(qraw[:,:100],s[:,:100])
   for a,b in ((q0,mq),(p0,mp)):assert (a>=0).all() and (a<=b+TOL['prob']).all()
   v.extend([q0,p0,f0,r0,d0])
  vec=torch.stack(v,1)
  assert torch.isfinite(vec).all() and w.max()<=2 and not any(v.requires_grad for v in (H,idx,w,u,old,roll))
 return cost,vec
def ema_update(ema,student,alpha=.05):
 assert 0 < alpha <= 1
 assert ema.data_ptr()!=student.data_ptr() and not ema.requires_grad
 ema.mul_(1-alpha).add_(student,alpha=alpha)
