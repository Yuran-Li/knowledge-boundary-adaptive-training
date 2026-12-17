"""Frozen one-step replay. Does not write to training directories."""
from prepare import *
import os, math, time, tempfile, datetime, copy, gc
import torch, torch.distributed as dist
import trainer5 as tr, objectives as obj, checkpoint5 as ck, routing
import torch.nn.functional as F
from peft import set_peft_model_state_dict
from torch.nn.utils import clip_grad_norm_
M=load(C/'replay_manifest.json'); T=M['tolerances']
probe=load(C/'probe_manifest.json')
cfg=d.config()
def sync_hash():
    h=None
    if rank==0:
        with tempfile.TemporaryDirectory(dir=C) as td:h=tr.sync(model,Path(td))
    return tr.gather(h)[0]
def save(name,x):
    if rank==0:d.dump(C/'receipts'/f'{name}.json',x)
    dist.barrier()
def dot(a,b):
    return torch.stack([torch.dot(x.flatten(),y.flatten()) for x,y in zip(a,b,strict=True)]).double().sum().item()
def norm(a):return math.sqrt(dot(a,a))
def clone(a):return [p.detach().clone() for p in a]
def grads():return [p.grad for p in ps]
def zero():
    for p in ps:p.grad=torch.zeros_like(p)
def clip(n):return min(1.,cfg['clip']/(n+1.e-6))
def validate(work):
    s=sorted([x for x in work if x[0]=='SFT'],key=lambda v:len(v[4]))
    rr=[]
    for _,i,x,h,y,_,w in [s[0],s[-1]]:
        assert y[-2:]==[probe['eos'],198] and w==1/6 and h==x
        n=len(x);seq=torch.tensor([x+y],device='cuda');labels=seq.clone();labels[:,:n]=-100
        assert labels[0,1:].ne(-100).nonzero().flatten().tolist()==list(range(n-1,n+len(y)-1))
        zero();loss=obj.backward(model,x,h,y,'SFT',0,w,cfg);g=clone(grads());zero()
        z=model(input_ids=seq,use_cache=False).logits[0,:-1].float()
        with torch.no_grad():
            hh=obj.hidden(model,x,y);head=model.get_output_embeddings()
            err=max(float((head(hh[k:k+128]).float()-z[n-1+k:n-1+k+128]).abs().max()) for k in range(0,len(y),128))
            zz=F.linear(hh[:8].float(),head.weight.float()).requires_grad_();yy=seq[0,n:n+8]
            ref=F.cross_entropy(zz,yy);alt=-zz.log_softmax(1)[range(len(yy)),yy].mean()
            fp_err=abs(float(ref-alt))
        ce=F.cross_entropy(z,labels[0,1:]);(w*ce).backward()
        diff=norm(torch._foreach_sub(g,grads()))/norm(g)
        delta=abs(float(loss[0])-float(ce.detach()))
        row=dict(id=i,prompt_tokens=n,response_tokens=len(y),first=y[0],last=y[-2:],weight=w,loss=float(loss[0]),direct=float(ce.detach()),ce_error=delta,logit_error=err,rel_grad=diff,fp32_error=fp_err)
        assert err<=T['logit_abs'] and delta<T['ce_abs'] and diff<T['gradient_relative'] and fp_err<1e-5,row
        rr.append(row);del z,g,hh,ce
    # A true four-rank disjoint SUM compared with one locally computed gradient.
    if rank:zero()
    tr.sum_grads(grads());reduced=clone(grads());zero();obj.backward(model,x,h,y,'SFT',0,w,cfg)
    e=norm(torch._foreach_sub(reduced,grads()))/norm(reduced)
    assert e<T['gradient_relative']
    save('validation',dict(checks=rr,rank_sum_error=e))
def gradients(work,alpha,measure=False,cache=None):
    zero();parts={};metrics={}
    if cache:
        torch._foreach_copy_(grads(),cache[0]);ck.restore_rng(cache[1])
    for k in ['RLVR','OPSD','SFT','RET']:
        if cache and k in ['RLVR','OPSD']:continue
        has=any(v[0]==k for v in work)
        if measure and has:prev=clone(grads())
        s=torch.zeros(6,device='cuda')
        for kind,i,x,h,y,adv,scale in work[rank::4]:
            if kind!=k:continue
            coef=scale*(alpha if kind=='SFT' else 1.)
            v=obj.backward(model,x,h,y,k,adv,coef,cfg)
            s[:3]+=v;s[3]+=v[0]*coef;s[4]+=len(y);s[5]+=1
        dist.all_reduce(s);metrics[k]=s.tolist()
        if measure and has:
            torch._foreach_neg_(prev);torch._foreach_add_(prev,grads());tr.sum_grads(prev);parts[k]=prev
        if measure and k=='OPSD':prefix=(clone(grads()),ck.rng_state())
    tr.sum_grads(grads())
    if measure:parts['joint']=clone(grads())
    return metrics,parts,prefix if measure else None
def step():
    gn=float(clip_grad_norm_(ps,cfg['clip'],error_if_nonfinite=True));opt.step()
    return gn
def validate_original(a,j,m,s,gn,pre,post):
    loss=lambda x:sum(v[3] for v in x.values())
    diff=max(abs(v[3]-m['components'][k][3]) for k,v in s.items())
    rel=abs(gn/m['grad_norm']-1)
    assert pre==m['sha'] and diff<=T['loss_abs'] and rel<=T['norm_relative'],(a,j,gn,m['grad_norm'],diff)
    return dict(key=a+str(j),pre=pre,post=post,expected_post=metric(a,j+1)['sha'],post_exact=post==metric(a,j+1)['sha'],loss=loss(s),original_loss=loss(m['components']),component_max_abs=diff,grad_norm=gn,original_norm=m['grad_norm'],norm_rel_err=rel,clip=clip(gn),original_clip=clip(m['grad_norm']),components=s)
def work_for(a,j,state):
    m,roll=batch(a,j);vs=m['visits'];r,b=divmod(j-1,250)
    got,pool,cursor,picks=routing.plan(state,list(vs),{i:v['rewards'] for i,v in vs.items()},bank,a,d.seed(r,b,0)+987654)
    assert got==vs and [list(x) for x in picks]==m['retention'] and state['updates']+1==m['optimizer_updates']
    routing.commit(state,got,pool,cursor,m['round'],True)
    work=tr.examples(vs,picks,roll,enc,bank,cfg)
    for k,i,x,h,y,adv,w in work:
        assert math.isclose(w,{'RLVR':1/8,'OPSD':1/8,'SFT':1,'RET':sum(v['action']=='SFT' for v in vs.values())/max(1,len(picks))}[k]/m['active'])
    return m,work
@torch.no_grad()
def forward(rows):
    return [obj.hidden(model,enc[o['id']][0],o['y']).cpu() for o in rows]
@torch.no_grad()
def measure(rows,hs):
    records=[]
    for j,o in enumerate(rows):
        y=o['y'];n=len(y);t=torch.tensor(y,device='cuda')
        values=[]
        for start in range(0,n,128):
            sl=slice(start,start+128)
            lp=[model.get_output_embeddings()(state[j][sl].cuda()).float().log_softmax(-1) for state in hs]
            vs=[-l.gather(1,t[sl,None]).flatten() for l in lp]
            for k in [0,1]:
                for l in lp[1:]:vs.append((lp[k].exp()*(lp[k]-l)).sum(-1))
            values.append(torch.stack(vs,1).cpu())
        v=torch.cat(values).double()
        regions={'all':range(n),'early':range(n//5),'middle':range(n//5,4*n//5),'final':range(4*n//5,n),'box':o.get('box',[]),'eos':o.get('eos',[])}
        rec={k:o[k] for k in ('id','domain','source','kind','seed')};rec['segments']={}
        for name,idx in regions.items():
            if len(idx):rec['segments'][name]=[len(idx)]+v[list(idx)].mean(0).tolist()
        records.append(rec)
    return records
def replay(spec):
    a=spec['arm'];j=spec['batch'];key=spec['key'];t=time.time()
    torch.cuda.reset_peak_memory_stats()
    assert all(d.base.digest(path(a,j)/p)==h for p,h in spec['files'].items())
    if rank==0:assert d.base.digest(Path(spec['checkpoint']))==spec['checkpoint_sha']
    state=ck.load(Path(spec['checkpoint']),model,opt,order,M['freeze']['manifest'],M['freeze']['config'],rank)
    chain=[]
    for b in spec['chain']:
        pre=sync_hash();m,w=work_for(a,b,state)
        s,_,_=gradients(w,1.);gn=step();post=sync_hash()
        v=validate_original(a,b,m,s,gn,pre,post);chain.append(v)
        if not v['post_exact']:
            save(key,dict(skipped='nonidentical predecessor',chain=chain,seconds=time.time()-t));return
    pre=sync_hash();assert pre==spec['pre'] and state['progress']==j-1
    m,work=work_for(a,j,state)
    start=ck.rng_state();initial=[p.detach().clone() for p in ps];os0=copy.deepcopy(opt.state_dict())
    assert all(int(v['step'])==m['optimizer_updates']-1 for v in os0['state'].values()) and opt.param_groups[0]['lr']==cfg['lr']
    def reset():
        with torch.no_grad():torch._foreach_copy_(ps,initial)
        opt.load_state_dict(copy.deepcopy(os0));ck.restore_rng(start)
    if key=='B251':validate(work)
    rows=probe['rows']+[dict(id=i,domain='demo',source='reference',kind='demo',seed=-1,y=y) for k,i,x,h,y,adv,w in work if k=='SFT']
    local=rows[rank::4]
    before=forward(local)
    reset();s,parts,prefix=gradients(work,1.,True);gn=step();post=sync_hash()
    diagnostic=dict(key=key,pre=pre,post=post,grad_norm=gn,original_norm=m['grad_norm'],norm_rel_err=abs(gn/m['grad_norm']-1),component_max_abs=max(abs(v[3]-m['components'][k][3]) for k,v in s.items()),original_components=m['grad_by_objective'],component_norms={k:norm(v) for k,v in parts.items()})
    if (C/'receipts'/f'{key}-first-failure.json').exists() or diagnostic['norm_rel_err']>T['norm_relative']:
        save(key,dict(skipped='gradient norm tolerance failure',diagnostic=diagnostic,seconds=time.time()-t))
        if not rank:print('quarantined',diagnostic,flush=True)
        return
    val=validate_original(a,j,m,s,gn,pre,post)
    if not rank:print(key,'historical update',val['post_exact'],val['component_max_abs'],val['norm_rel_err'],flush=True)
    save(key+'-validation',val)
    states={1:forward(local)}
    def displacement():return [p.detach()-p0 for p,p0 in zip(ps,initial)]
    u={1:displacement()};gns={1:gn}
    # Cached local RLVR and OPSD prefix is the exact FP32 accumulator from this pre-state.
    for alpha in (0,.1):
        reset();gradients(work,alpha,cache=prefix);gns[alpha]=step()
        u[alpha]=displacement();states[alpha]=forward(local)
    del prefix,os0
    with torch.no_grad():torch._foreach_copy_(ps,initial)
    ck.restore_rng(start);zero()
    counts=collections.Counter(o['id'] for o in rows if o['kind']=='correct')
    for o in local:
        if o['kind']=='correct':
            x=enc[o['id']][0];obj.backward(model,x,x,o['y'],'SFT',0.,1/(len(counts)*counts[o['id']]),cfg)
    tr.sum_grads(grads());parts['old']=grads()
    gram={k:{l:dot(g,h) for l,h in parts.items()} for k,g in parts.items()}
    dis=[]
    for alpha in (0,.1,1):
        du=torch._foreach_sub(u[alpha],u[0])
        dis.append(dict(alpha=alpha,norm=norm(u[alpha]),delta_norm=norm(du),cos0=dot(u[alpha],u[0])/norm(u[alpha])/norm(u[0]),
            grad_norm=gns[alpha],clip=clip(gns[alpha]),**{k+'_dot_delta':dot(g,du) for k,g in parts.items()}))
    recs=[o for part in tr.gather(measure(local,[before,states[0],states[.1],states[1]])) for o in part]
    assert len(recs)==len(rows)
    save(key,dict(validation=val,chain=chain,displacement=dis,gram=gram,records=recs,seconds=time.time()-t,peak=max(tr.gather(torch.cuda.max_memory_allocated()))))
    if not rank:print('completed',key,time.time()-t,flush=True)
if __name__=='__main__':
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=30))
    assert dist.get_world_size()==4 and d.base.digest(C/'probe_manifest.json')==M['probe_hash'] and cfg['dropout']==0
    model,ps,_,_=tr.setup();model.train()
    assert not model.get_output_embeddings().weight.requires_grad
    opt=torch.optim.AdamW(ps,lr=cfg['lr'],betas=tuple(cfg['betas']),eps=cfg['eps'],weight_decay=cfg['weight_decay'])
    enc=load(D/'cache/encoded.json');bank=load(D/'cache/bank.json');order=load(D/'cache/order.json')
    for spec in M['specs']:
        if not tr.gather((C/'receipts'/f"{spec['key']}.json").exists())[0]:
            replay(spec);gc.collect();torch.cuda.empty_cache()
    dist.destroy_process_group()
