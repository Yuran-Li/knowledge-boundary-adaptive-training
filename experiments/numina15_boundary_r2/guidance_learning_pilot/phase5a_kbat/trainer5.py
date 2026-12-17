from data5 import *
from routing import initial,plan,commit
from objectives import advantages,weights,backward
import checkpoint5 as ck
from generate5 import Generator,sync
import datetime,math,time
import numpy as np
import torch,torch.distributed as dist
from train import setup,fingerprint
from reward import evaluate_batch
from torch.nn.utils import clip_grad_norm_

def gather(v):
    out=[None]*dist.get_world_size();dist.all_gather_object(out,v);return out
def sum_grads(gr):
    # Sum across the disjoint response shards. The caller already applied global objective weights.
    buf=[];n=0
    def reduce():
        v=torch._utils._flatten_dense_tensors(buf);dist.all_reduce(v);torch._foreach_copy_(buf,torch._utils._unflatten_dense_tensors(v,buf))
    for g in gr:
        if n>=8_000_000:reduce();buf=[];n=0
        buf.append(g);n+=g.numel()
    if buf:reduce()
def examples(vertices,picks,roll,enc,bank,c):
    acts=[v['action'] for v in vertices.values()];w=weights(acts,picks,c);work=[]
    for i,v in vertices.items():
        a=v['action'];x,h,y=enc[i]
        if a in ('RLVR','OPSD'):
            av=advantages(v['rewards']).tolist()
            work.extend((a,i,x,h,o['token_ids'],av[j],w[a]/8) for j,o in enumerate(roll[i]))
        if a=='SFT':work.append((a,i,x,x,y,0.,w[a]))
    for i,pos in picks:
        x=enc[i][0];work.append(('RET',i,x,x,bank[i][pos]['tokens'],0.,w['RET']))
    return work
def training(stage,arm,limit=None):
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE']);torch.cuda.set_device(rank)
    dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=45));cfg=config();formal=stage=='formal'
    dest=OUT/stage/arm;dest.mkdir(exist_ok=True,parents=True);log=OUT/'logs'
    model,params,probe,ref=setup();params=list(params);model.train()
    init_sha=fingerprint(model);original=json.loads((ARCHIVE/'phase2_learning_comparison_461/smoke_verified.json').read_text())['checks']['relation_opsd']['initial'];assert init_sha==original
    opt=torch.optim.AdamW(params,lr=cfg['lr'],betas=tuple(cfg['betas']),eps=cfg['eps'],weight_decay=cfg['weight_decay'])
    rs=manifest();by={r['id']:r for r in rs};enc=json.loads((OUT/'cache/encoded.json').read_text());bank=json.loads((OUT/'cache/bank.json').read_text())
    if formal:ids=list(by)
    else:
        ids=json.loads((OUT/'engineering/test_ids.json').read_text());by={i:by[i] for i in ids};bank={i:v for i,v in bank.items() if i in by}
    assert all(i in by for i in bank)
    order=schedule(ids);nb=math.ceil(len(ids)/8);seal=json.loads((OUT/'freeze.json').read_text())
    active=initial(ids,[i for i in ids if region(by[i])=='All-correct']);latest=dest/'latest.pt'
    origin=latest if latest.exists() else OUT/stage/'shared'/'round1.pt' if arm!='shared' else None
    if origin:
        active=ck.load(origin,model,opt,order,seal['manifest'],seal['config'],rank)
        if origin!=latest:
            assert active['progress']==nb and all(v['action']!='SFT' for h in active['history'].values() for v in h)
            if rank==0:dump(dest/'fork.json',dict(path=str(origin),sha=base.digest(origin),adapter=fingerprint(model),updates=active['updates']))
    else:
        rr=gather(ck.rng_state())
        if not rank:
            ck.save(dest/'initial.pt',model,opt,active,rr,order,seal['manifest'],seal['config']);sync(model,dest/'initial_adapter')
    assert len(set(gather(fingerprint(model))))==1
    end=nb if arm=='shared' else 3*nb
    if limit:end=min(end,limit)
    last=active['progress']
    if rank==0 and origin==latest and last:
        if last%cfg['periodic']==0:ck.link(latest,dest/f'periodic-{last}.pt')
        if last%nb==0:
            ck.link(latest,dest/f'round{last//nb}.pt');sync(model,dest/f'round{last//nb}_adapter')
    if active['progress']>=end:
        dist.destroy_process_group();return
    gpus=os.environ['GEN_GPUS'].split(',');assert len(gpus)==world
    gen=Generator(dest,gpus[rank],log/f'{stage}-{arm}-gen-{rank}.log')
    try:
        for b in range(active['progress'],end):
            tick=time.monotonic();rnd,within=divmod(b,nb);batch=order[rnd][8*within:8*within+8];assert len(batch)==8
            folder=dest/'batches'/f'{b+1:04d}';folder.mkdir(parents=True,exist_ok=True)
            torch.cuda.reset_peak_memory_stats()
            adapter=dest/'rollout_adapter';sha=sync(model,adapter) if not rank else None;msg=[sha];dist.broadcast_object_list(msg,src=0);sha=msg[0]
            slots=list(range(rank,8*len(batch),world));file=folder/f'roll-{rank}.json'
            seeds=[seed(rnd,within,s) for s in slots];xs=[enc[batch[s//8]][0] for s in slots]
            if file.exists():
                raw=json.loads(file.read_text());assert raw['sha']==sha and raw['seeds']==seeds and raw['ids']==batch
                outputs=raw['responses']
            else:
                outputs=gen.generate(adapter,sha,xs,seeds,cfg['cap'],b+1)
                dump(file,dict(sha=sha,seeds=seeds,ids=batch,responses=outputs))
            grades_file=folder/f'grades-{rank}.json'
            if grades_file.exists():grades=json.loads(grades_file.read_text())
            else:
                items=[dict(answer=by[batch[s//8]]['answer'],text=o['text']) for s,o in zip(slots,outputs,strict=True)]
                try:grades=evaluate_batch(items)
                except RuntimeError as exc:
                    if 'math_verify.errors.TimeoutException' not in str(exc):raise
                    from dynamic_k8 import grade_attempts
                    attempts=[dict(id=batch[s//8],seed=t,text=o['text']) for s,t,o in zip(slots,seeds,outputs,strict=True)]
                    grades=grade_attempts(attempts,items,log/f'{stage}-{arm}-stock-grader-timeouts.jsonl')
                assert all(g['score'] in (0,1) and g['grade'] in ('correct','incorrect','unparseable') for g in grades),grades
                dump(grades_file,grades)
            packed=gather([(s,o,int(g['score'])) for s,o,g in zip(slots,outputs,grades,strict=True)])
            allitems=sorted([item for part in packed for item in part],key=lambda item:item[0])
            assert [s for s,o,g in allitems]==list(range(64));roll={i:[] for i in batch};rewards={i:[] for i in batch}
            for s,o,g in allitems:
                i=batch[s//8];roll[i].append(o);rewards[i].append(g)
            vertices,pool,cursor,picks=plan(active,batch,rewards,bank,arm,seed(rnd,within,0)+987654)
            if rnd==0:assert all(v['action']!='SFT' for v in vertices.values())
            work=examples(vertices,picks,roll,enc,bank,cfg);opt.zero_grad(set_to_none=True)
            for p in params:p.grad=torch.zeros_like(p)
            diagnostics={};metrics={};diag=b%cfg['diag_every']==0 or not formal
            mine=work[rank::world]
            for kind in ['RLVR','OPSD','SFT','RET']:
                subset=[item for item in mine if item[0]==kind]
                has=any(item[0]==kind for item in work)
                before=[p.grad.clone() for p in params] if diag and has else []
                sums=torch.zeros(6,device='cuda');count=0
                for _,i,x,h,y,adv,scale in subset:
                    vals=backward(model,x,h,y,kind,adv,scale,cfg);sums[:3]+=vals;sums[3]+=vals[0]*scale;sums[4]+=len(y);count+=1
                sums[5]=count;dist.all_reduce(sums)
                metrics[kind]=sums.tolist()
                if before:
                    for g,p in zip(before,params):g.neg_().add_(p.grad)
                    sum_grads(before);diagnostics[kind]=float(torch.stack([a.norm()**2 for a in before]).sum().sqrt());del before
            norm=0.
            if work:
                sum_grads([p.grad for p in params]);norm=float(clip_grad_norm_(params,cfg['clip'],error_if_nonfinite=True));opt.step()
            commit(active,vertices,pool,cursor,rnd+1,bool(work))
            rr=gather(ck.rng_state());peaks=gather(torch.cuda.max_memory_allocated())
            if not rank:
                dump(folder/'metrics.json',dict(batch=b+1,round=rnd+1,visits=vertices,retention=picks,pool_size=len(pool),pool_empty=not pool,
                    optimizer_updates=active['updates'],active=sum(v['action']!='SKIP' for v in vertices.values()),grad_norm=norm,grad_by_objective=diagnostics,components=metrics,
                    seconds=time.monotonic()-tick,devices=2*world,generated_tokens=sum(len(o['token_ids']) for _,o,_ in allitems),peak_trainer_bytes=max(peaks),sha=sha))
                ck.save(latest,model,opt,active,rr,order,seal['manifest'],seal['config'])
                if (b+1)%cfg['periodic']==0:ck.link(latest,dest/f'periodic-{b+1}.pt')
                if (b+1)%nb==0:
                    ck.link(latest,dest/f'round{rnd+1}.pt');sync(model,dest/f'round{rnd+1}_adapter')
                print(stage,arm,b+1,'/',end,'updates',active['updates'],'seconds',round(time.monotonic()-tick,1),flush=True)
            dist.barrier()
    finally:gen.close();dist.destroy_process_group()
if __name__=='__main__':training(sys.argv[1],sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else None)
