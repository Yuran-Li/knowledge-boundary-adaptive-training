"""CPU-only replay and restart inspection. Never requests an answer or a new score."""
import sys,os,math,random,collections,json,gc,hashlib,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foundation import load,sha,checked,uid,dump,require,safe,git,HERE,Blocked
from isd_assets import ID,ARM,BASE,PROTOCOL,xdir,train,QNAME,KEYS
def digest_tensor(t):
    return hashlib.sha256(memoryview(t.detach().cpu().contiguous().numpy()).cast('B')).hexdigest()
def weight_id(a):
    h=hashlib.sha256()
    for name,t in sorted(a.items()):
        h.update(name.encode());h.update(memoryview(t.contiguous().numpy()).cast('B'))
    return h.hexdigest()
def inspect_tensor(d,c,plan,previous):
    import torch
    from safetensors.torch import load_file
    from src.kbat.state import verify_state
    ck=torch.load(d/c['file'],map_location='cpu',weights_only=True,mmap=True)
    u=c['updates'];i=c['step']
    verify_state(ck,ID+'-'+ARM,plan['config'],i,c['version'])
    assert u==ck['ema_updates']==ck['updates'] and digest_tensor(ck['ema'])==c['ema_after']
    assert weight_id(ck['adapter'])==c['version']
    assert len(ck['ranks'])==3 and all(isinstance(v,bytes) and len(v)>0 for r in ck['ranks'] for v in (r['gpu'],r['cpu']))
    for state in [ck,*ck['ranks']]:random.Random().setstate(state['python'])
    assert ck['cpu'].dtype==ck['gpu'].dtype==torch.uint8 and ck['gpu'].numel()>0
    torch.Generator(device='cpu').set_state(ck['cpu'])
    for r in ck['ranks']:torch.Generator(device='cpu').set_state(torch.tensor(list(r['cpu']),dtype=torch.uint8))
    st=ck['optimizer'];group,=st['param_groups'];cfg=plan['config']
    assert group['lr']==ck['schedule']['lr'] and group['eps']==cfg['eps'] and group['weight_decay']==cfg['weight_decay']
    assert list(group['betas'])==list(cfg['adamw_betas']) and group['fused']
    assert len(st['state'])==(len(ck['adapter']) if u else 0)
    assert len(group['params'])==len(ck['adapter'])==504
    if previous is None:
        old=load_file(str(d/'online/step-001/adapter_model.safetensors'))
        assert weight_id(old)==cfg['initial']
        previous=torch.cat([old[n].view(-1) for n in ck['adapter']])
    assert digest_tensor(previous)==load(d/f'step-{i:03}.json')['bikl']['ema_before']
    sync=load_file(str(d/f'online/step-{i+1:03}/adapter_model.safetensors'))
    assert weight_id(sync)==c['version']
    off=0;maxerr=0.
    for n,(name,a) in zip(group['params'],ck['adapter'].items(),strict=True):
        assert torch.equal(a,sync[name]) and a.dtype==torch.float32 and torch.isfinite(a).all()
        if u:
            m=st['state'][n]
            assert m['step'].item()==u and all(m[k].shape==a.shape and torch.isfinite(m[k]).all() for k in ['exp_avg','exp_avg_sq'])
        pos=off+a.numel()
        y=previous[off:pos]
        test=y.mul(.95).add_(a.flatten(),alpha=.05) if c['updated'] else y
        val=ck['ema'][off:pos]
        assert torch.allclose(test,val,atol=1e-8,rtol=2e-6)
        maxerr=max(maxerr,float((test-val).abs().max()));off=pos
    assert off==ck['ema'].numel()==132120576 and not torch.cuda.is_initialized()
    return ck['ema'],dict(max_ema_error=maxerr,ema_sha=c['ema_after'],optimizer_states=len(st['state']),rank_rng=3,cpu_rng_bytes=ck['cpu'].numel(),cuda_rng_bytes=ck['gpu'].numel(),lr=group['lr'],checkpoint=c['sha'])
def restart_guard(d):
    n=len(list(d.glob('commit-*.json')))
    assert 1<=n<=64 and not (d/'PAUSE').exists() and not (d/'pending.pt').exists()
    assert not list(d.rglob('*.partial')) and not list(d.rglob('*.tmp'))
    assert not any(f.is_symlink() for f in d.rglob('*'))
    assert {p.name for p in d.glob('state-*.pt')}=={f'state-{i:03}.pt' for i in range(1,n+1)}
    assert not list((d/'online'/f'step-{n+1:03}').glob('*.claim'))
def validate(tree,complete=False,smoke=False):
    restart_guard(train(tree))
    import numpy as np,torch
    from src.kbat.state import schedule,trajectory_key
    from src.kbat.g8 import jobs,divisors
    from src.kbat.rawprob import missing
    from src.kbat.handoff import check_adapter
    from src.kbat.train import plan,dataset
    from src.kbat.methods import method
    from src.kbat.common import lines
    from transformers import AutoTokenizer
    from src.kbat.handoff import snapshot
    import train_score as score
    x=xdir(tree);d=train(tree)
    assert not (x/'PAUSE').exists() and not (d/'pending.pt').exists() and not (d/'PAUSE').exists()
    assert not list(d.rglob('*.partial')) and not (x/'SCORER_DOWN.json').exists()
    p=plan(ARM);cfg=p['config']
    assert load(d/'plan.json')==p==load(x/(ARM+'.json'))
    commits=sorted(d.glob('commit-*.json'));n=len(commits)
    assert 1<=n<=64 and (not smoke or n<=2)
    assert (d/'complete.json').exists()==complete and (n==64 if complete else (n<64 or smoke))
    for stem in ('state-*.pt','step-*.json','bound-*.json','score-*.json','graded-4k-*.json','auto-4k-*.json'):
        assert len(list(d.glob(stem)))==n,stem
    assert len(list(d.glob('graded-*.json')))==len(list(d.glob('auto-*.json')))==n*2
    assert len(list((d/'gates').glob('*')))==n
    assert {q.name for q in (d/'online').iterdir()}=={f'step-{i:03}' for i in range(1,n+2)}
    tail=d/f'online/step-{n+1:03}'
    assert {f.name for f in tail.iterdir()}<={'README.md','adapter_config.json','adapter_model.safetensors'}
    prev=cfg['initial'];ema=None;steps=[];updates=0;counts=collections.Counter()
    rows,order,_=dataset(cfg);enc=AutoTokenizer.from_pretrained(str(snapshot()),local_files_only=True)
    roster=list(lines(x/'train_slots.jsonl'));policy=method(cfg)
    for i,file in enumerate(commits,1):
        s=f'{i:03}';c=load(file)
        assert file.name==f'commit-{s}.json' and c['step']==i and c['file']==f'state-{s}.pt'
        assert c['plan']==uid(p) and c['before']==prev and c['updated']==(prev!=c['version'])
        for f,h in [(c['file'],c['sha']),('step-'+s+'.json',c['row']),('graded-'+s+'.json',c['scoring'])]:checked(d/f,h)
        row=load(d/f'step-{s}.json');z=row['bikl']
        assert row['before']==prev and row['updated']==c['updated'] and row['post_version']==c['version']==z['after']
        assert row['lr']==schedule(cfg,updates)['lr']
        updates+=int(c['updated'])
        assert updates==row['updates']==c['updates']==z['updates'] and row['next_lr']==schedule(cfg,updates)['lr']
        assert row['finite'] and row['devices']==8 and len(row['shards'])==len(set(row['sync_ranks']))==4
        assert row['step']==i and row['batch']==order[i-1] and len(set(row['keys']))==128 and row['online']==128
        gate=d/'gates'/c['attempt']
        assert gate.parent==d/'gates' and c['attempt']==z['attempt']
        checked(gate/'gate.json',c['gate_sha'])
        assert z['status'] in ('PASS','PASS_WITH_WARNING') and z['gate_sha']==c['gate_sha']
        assert all(z[k]==v for k,v in load(gate/'gate.json').items())
        assert z['ema_after']==c['ema_after'] and z['rank_ack']==4
        assert z['order']==row['trained_slots'] and z['denominators']==row['divisors']
        folder=d/'online'/('step-'+s)
        checked(folder/'adapter_model.safetensors',row['rollout_sha'])
        checked(d/f'online/step-{i+1:03}/adapter_model.safetensors',row['sync_sha'])
        check_adapter(folder);check_adapter(d/f'online/step-{i+1:03}')
        assert not steps or row['rollout_sha']==steps[-1]['sync_sha']
        checked(d/f'bound-{s}.json',row['binding_sha'])
        bound=load(d/f'bound-{s}.json')
        assert bound==dict(step=i,version=prev,adapter=row['rollout_sha'],behavior=cfg['behavior'],roster=uid(roster[(i-1)*128:i*128]),keys=row['keys'])
        req=load(d/f'score-{s}.json')
        assert req==dict(step=i,version=prev,batch=row['batch'],keys=row['keys'],fp=row['rollout_sha'])
        batch=[rows[k] for k in row['batch']['index']]
        pairs=[policy.encode(enc,r) for r in batch]
        ys=[];claims=set();lpkeys=set()
        for idx,k in enumerate(row['keys']):
            prompt=pairs[idx//8][0];data=load(folder/(k+'.json'));r=data['record']
            assert k==trajectory_key(ID+'-'+ARM,cfg,i,prev,idx,prompt)==r['key'] and uid(r)==data['sha']
            assert r['prompt_sha']==uid(prompt) and r['seed']==100000+(i-1)*128+idx and r['lora_id']==i and r['adapter_sha']==row['rollout_sha']
            y=r['token_ids'];ys.append(y)
            assert 0<len(y)<=8192 and r['cap']==8192 and not set(y[:-1])&{151645,151643}
            claim=folder/(k+'.claim')
            if claim.exists():
                claims.add(k)
                assert load(claim)==dict(seed=r['seed'],version=prev,prompt=uid(prompt),step=i)
                assert r['pid'] in row['sync_ranks']
            if (folder/(k+'.lp')).exists():
                lp=load(folder/(k+'.lp'));lpkeys.add(k)
                assert lp['ids']==uid(y) and lp['prompt']==uid(prompt) and lp['key']==k and lp['adapter']==r['adapter_sha']
                assert len(lp['lp'])==len(y) and all(math.isfinite(t) and t<=1e-5 for t in lp['lp'])
            if i==1:
                origin=x.parent/QNAME/'worktree/runs/train'/(QNAME+'-M1-1024')/'online/step-001'
                assert load(origin/(k+'.json'))==data and not claim.exists()
        assert claims=={f.stem for f in folder.glob('*.claim')} and lpkeys=={f.stem for f in folder.glob('*.lp')}
        assert {f.stem for f in folder.glob('*.json')}==set(row['keys'])|{'adapter_config'}
        if i>1:assert len(claims)==128 and claims==lpkeys
        for cap,suf in [(4096,'-4k'),(8192,'')]:
            auto=d/f'auto{suf}-{s}.json';grade=load(d/f'graded{suf}-{s}.json')
            checked(auto,grade['auto']);doc=load(auto)
            assert uid(req)==grade['request']==doc['request'] and len(doc['slots'])==128
            for idx,(k,sl) in enumerate(zip(row['keys'],doc['slots'],strict=True)):
                r=batch[idx//8];vis=score.request(r['problem'],score.targets[r['id']],ys[idx],cap)[0]
                assert vis==sl['visible'] and sl['key']==k and sl['output']==load(folder/(k+'.json'))['sha']
                assert load(x/'reward_cache'/(vis+'.json')).items()<=sl.items()
            assert json.loads(json.dumps(score.receipt(doc['slots'],ARM))).items()<=grade.items()
        assert row['rewards']==grade['rewards'] and row['actions']==grade['actions'] and row['scoring_sha']==c['scoring']
        todo=jobs(cfg,pairs,ys,grade['rewards']);den=divisors(todo)
        assert [j[0] for j in todo]==row['trained_slots'] and {str(k):v for k,v in den.items()}==row['divisors']
        vals,src,_,_=missing([],folder,row['rollout_sha'],i,todo,row['keys'])
        assert {str(k):v for k,v in src.items()}==z['sources']
        err=0.
        if vals:
            checked(gate/'positions.npy',z['positions_sha'])
            q=np.load(gate/'positions.npy',allow_pickle=False).astype(float)
            assert q.shape[0]==z['D_tokens'] and np.isfinite(q).all()
            F,R,B,Hc,H,u,old,roll,lr,raw,ratio,mq,mp,loss=q[:,:14].T
            assert np.allclose((F+R)/2,B,atol=2e-5) and np.allclose(Hc,B,atol=2e-5,rtol=2e-5)
            assert np.allclose(np.exp(-H),u) and np.allclose(old-roll,lr,atol=1e-6)
            assert np.allclose(np.exp(lr),raw,rtol=2e-6) and np.allclose(np.minimum(2,raw),ratio)
            err=float(np.max(np.abs(u*ratio*B-loss)))
            assert np.allclose(u*ratio*B,loss,atol=1e-7)
            assert np.array_equal(np.array([t for k in sorted(vals) for t in vals[k]],dtype=np.float32),roll.astype(np.float32))
        members=[r for sh in row['shards'] for r in sh['members']]
        for typ,name in [('SDPO','D_loss'),('GRPO','R_loss')]:
            total=sum(r['loss']/r['divisor'] for r in members if r['branch']==typ)
            assert math.isclose(total,z[name],abs_tol=2e-7,rel_tol=1e-5)
        ema,info=inspect_tensor(d,c,p,ema)
        counts.update(row['actions'])
        steps.append(dict(step=i,physical=len(claims),reused=128-len(claims),raw_files=len(lpkeys),raw_read=len(vals),
            prefilled=z['prefilled'],gate_status=z['status'],D=z['D'],R=z['R'],D_loss=z['D_loss'],R_loss=z['R_loss'],
            weighted_abs_error=err,sync_sha=row['sync_sha'],rollout_sha=row['rollout_sha'],updated=c['updated'],**info))
        prev=c['version'];gc.collect()
    assert not torch.cuda.is_initialized()
    return dict(status='CPU_PASS',steps=n,updates=updates,next_batch=n+1,version=prev,actions=dict(counts),
        ledger=steps,checkpoint=c['sha'],gpu='GPU_RUNTIME_PENDING')
def science(tree):
    import torch,numpy as np
    from src.kbat import bikl as b
    from src.kbat.g8 import decision,divisors
    from src.kbat.state import schedule,trajectory_key
    from src.kbat.train import plan,dataset
    from src.kbat.handoff import snapshot,validate_base
    from src.kbat.methods import method
    from src.kbat.evaluation.g8_level1 import catalog
    from src.kbat.common import lines
    from transformers import AutoTokenizer
    import train_score as sc
    x=xdir(tree);p=plan(ARM);cfg=p['config']
    assert p==load(x/(ARM+'.json')) and p['steps']==64 and p['online']==8192 and p['presentations']==1024
    assert cfg==load(x/'protocol.json')['training'][ARM]
    rows,order,files=dataset(cfg);tok=AutoTokenizer.from_pretrained(str(snapshot()),local_files_only=True)
    evidence={r['id']:r for r in lines(x/'evidence.jsonl')}
    policy=method(cfg);tokens=[];pairs={}
    for r in rows:
        student,teacher=policy.encode(tok,r)
        ev=evidence[r['id']]
        assert uid(student)==ev['prompt_sha'] and uid(teacher)==ev['teacher_sha']
        tokens.append([uid(student),uid(teacher)]);pairs[r['id']]=student
    slots=list(lines(x/'train_slots.jsonl'))
    assert len(slots)==8192
    for j,r in enumerate(slots):
        i,s=divmod(j,128);rid=order[i]['ids'][s//8]
        assert r['step']==i+1 and r['slot']==s and r['seed']==100000+j and r['prompt_sha']==uid(pairs[rid])
    q=x.parent/QNAME;src=q/'worktree/runs/train'/(QNAME+'-M1-1024')
    keys=load(src/'bound-001.json')['keys'];audit=[]
    for cap,suf in [(8192,''),(4096,'-4k')]:
        a=load(src/('auto'+suf+'-001.json'))['slots']
        for idx,k in enumerate(keys):
            row=rows[order[0]['index'][idx//8]];prompt=pairs[row['id']]
            assert trajectory_key(ID+'-'+ARM,cfg,1,cfg['initial'],idx,prompt)==k
            z=load(src/'online/step-001'/(k+'.json'))
            assert uid(z['record'])==z['sha']==a[idx]['output']
            val=sc.request(row['problem'],sc.targets[row['id']],z['record']['token_ids'],cap)
            assert val[0]==a[idx]['visible'] and load(q/'reward_cache'/(val[0]+'.json')).items()<=a[idx].items()
        receipt=sc.receipt(a,ARM)
        assert receipt['rewards']==load(src/('graded'+suf+'-001.json'))['rewards']
        audit.append(dict(actions=receipt['actions'],receipt=uid(receipt),slots=uid(a)))
    cfg1,cat=catalog()
    from src.kbat.evaluation.score import distribution
    from isd_device import selection
    assert selection()[0]==cfg1 and distribution('mv080').is_dir() and distribution('mv090').is_dir()
    from src.kbat.handoff import validate_base
    validate_base(tokenizer_only=True)
    assert cfg1==load(x/'level1.json') and [r[0] for r in cat]==list(lines(x/'whitelist.jsonl'))
    torch.set_num_threads(1);torch.manual_seed(42)
    t=torch.randn(17,257);s=torch.randn(17,257,requires_grad=True);old=torch.linspace(-3.,-1.,17);roll=torch.linspace(-1.,-3.,17)
    target=b.target(t);cost,trace=b.terms(target,s,old,roll,True)
    grad=torch.autograd.grad(cost.mean()/trace[:,5].mean(),s)[0]
    ema=torch.arange(257,dtype=torch.float32);b.ema_update(ema,ema.clone()+2.)
    lp=torch.tensor([-.5,-1.1],requires_grad=True);rl,ratio=b.rl(lp,torch.tensor([.5,-.5]))
    g=torch.autograd.grad(rl.mean(),lp)[0]
    assert not torch.cuda.is_initialized()
    return dict(plan=uid(p),config=p['config_sha'],order=uid(order),data=uid(rows),prompts=uid(tokens),slots=uid(slots),reward=audit,
        evaluation=uid(cat),evaluation_count=len(cat),eval_config=uid(cfg1),schedule=[schedule(cfg,k)['lr'] for k in range(65)],
        divisors=divisors([(v,) for v in [0,1,2,8,9]]),teacher_top128=uid(target[0].tolist()),kl_entropy_is=trace.tolist(),loss=cost.tolist(),
        gradient=digest_tensor(grad),gradient_norm=grad.norm().item(),grpo=g.tolist(),ema=ema.tolist())
def main():
    op=sys.argv[1];tree=Path(sys.argv[2]);x=xdir(tree);w=x/'worktree'
    sys.path[:0]=[str(x),str(w)]
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and sys.flags.isolated and __debug__
    from src.kbat.train import plan
    from src.kbat.evaluation.g8_level1 import catalog
    if op=='science':result=science(tree)
    elif op=='state':result=validate(tree,smoke='--smoke' in sys.argv)
    elif op=='plan':
        import common4
        proto=common4.protocol();p=plan(ARM)
        import importlib.metadata as md
        assert all(md.version(k)==v for k,v in proto['versions'].items())
        assert proto['scorers']['reward_fp']==uid(load(x/'reward_pin.json'))
        assert load(x/'INTEGRATION.json')['status']=='PASS'
        assert not (x/'PAUSE').exists()
        assert p==load(x/(ARM+'.json')) and p['config']==proto['training'][ARM]
        assert catalog()[0]==proto['eval']
        result=dict(status='CPU_PASS',gpu='GPU_RUNTIME_PENDING',method=ARM,code=p['code'],config=p['config'],config_sha=p['config_sha'],order=p['order_sha'],steps=p['steps'],logical=p['online'],presentations=p['presentations'],first_shared=128,upper_new=8064,updates_max=64,external_slots=1480,protocol=sha(x/'protocol.json'))
    elif op=='variant-plan':result=plan(ARM)
    else:raise Blocked('unknown operation')
    print(json.dumps(result,sort_keys=True,allow_nan=False))
if __name__=='__main__':main()
