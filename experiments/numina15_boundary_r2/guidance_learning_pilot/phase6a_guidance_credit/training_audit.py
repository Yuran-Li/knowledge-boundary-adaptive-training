from protocol import *
import math
def audit():
    from credit import eligible,phase6_weights
    import torch
    ids=roster_ids();order=load(R1_INPUTS/'cache/order.json')[1]
    folder=OUT/'formal/D'
    fork=load(folder/'fork.json');cfg=load(OUT/'protocol.json')
    assert fork['sha']==cfg['checkpoint_sha'] and fork['updates']==250 and fork['adapter']==cfg['r1_adapter']
    obj=torch.load(folder/'round2.pt',weights_only=False,map_location='cpu',mmap=True)
    state=obj['state'];assert state['progress']==500 and len(obj['rng'])==4 and obj['order'][1]==order
    assert all(int(v['step'])==state['updates'] for v in obj['optimizer']['state'].values())
    from safetensors.torch import load_file
    saved=load_file(str(folder/'round2_adapter/adapter_model.safetensors'))
    assert set(saved)==set(obj['adapter']) and all(torch.equal(v,saved[k]) for k,v in obj['adapter'].items())
    stats=collections.Counter();reasons=collections.Counter();hit=set();touched=set();steps=250;peak=0
    for j in range(251,501):
        f=folder/f'batches/{j:04}';m=load(f/'metrics.json')
        vs=m['visits'];batch=list(vs);pos=j-251
        assert m['batch']==j and m['round']==2 and batch==order[8*pos:8*pos+8]
        assert not m['retention'] and not any(m['components']['SFT']+m['components']['RET'])
        assert m['active']==sum(v['action']!='SKIP' for v in vs.values())
        steps+=bool(m['active']);assert m['optimizer_updates']==steps
        if j==251:assert m['sha']==base.digest(R1.parent/'round1_adapter/adapter_model.safetensors')
        expected=set()
        for i,v in vs.items():
            n=sum(v['rewards']);assert n==v['correct'] and len(v['rewards'])==8 and v['action']==('SKIP' if n==8 else 'OPSD' if n==0 else 'RLVR')
            h0,h1=state['history'][i];assert all(h1[k]==v[k] for k in v) and (i in ids)==(h0['action']=='OPSD' and h0['correct']==0)
            stats[v['action']]+=1
            if i in ids and 0<n<8:
                hit.add(i);expected.update((i,s) for s,r in enumerate(v['rewards']) if r)
        assert set(m['triggered'])=={i for i,s in expected}
        for kind in ['RLVR','OPSD']:assert m['components'][kind][5]==8*sum(v['action']==kind for v in vs.values())
        seen=set()
        for rank in range(4):
            raw=load(f/f'roll-{rank}.json');grade=load(f/f'grades-{rank}.json')
            assert raw['sha']==m['sha'] and raw['ids']==batch
            for slot,o,g,s in zip(range(rank,64,4),raw['responses'],grade,raw['seeds'],strict=True):
                assert s==seed(1,pos,slot) and g['score']==vs[batch[slot//8]]['rewards'][slot%8]
                stats['rollouts']+=1;stats['tokens']+=len(o['token_ids'])
            path=f/f'credit-{rank}.json'
            if not path.exists():continue
            for r in load(path):
                i=r['id'];s=r['sample'];slot=8*batch.index(i)+s
                assert (i,s) in expected-seen and slot%4==rank and r['seed']==seed(1,pos,slot)
                seen.add((i,s));y=raw['responses'][slot//4]['token_ids']
                mask,k=eligible(y);assert k==r['cut'] and len(y)==r['tokens'] and sum(mask)==r['eligible']
                assert r['scale']==1/m['active']/8 and r['adv']>0
                if r['reason']=='context_limit':w=[1.]*len(y)
                else:
                    assert len(r['h_logp'])==len(r['p_logp'])==len(y)
                    w=phase6_weights(True,0,vs[i]['correct'],1,r['h_logp'],r['p_logp'],[True]*len(y),mask)
                assert len(r['weights'])==len(y) and max(abs(a-b) for a,b in zip(w,r['weights']))<1e-7
                changed=len(set(r['weights']))>1
                assert changed==r['changed']
                if changed:touched.add(i)
                reasons[r['reason'] or 'nonconstant']+=1
                for field in ['seconds','extra_forward','extra_teacher_input_tokens','eligible','positive','changed']:stats[field]+=r[field]
        assert seen==expected
        peak=max(peak,m['peak_trainer_bytes'])
    assert stats['rollouts']==16000 and steps==state['updates'] and stats['RLVR']+stats['OPSD']+stats['SKIP']==2000
    result=dict(passed=True,updates=steps-250,peak_trainer_bytes=peak,triggered=sorted(hit),changed=sorted(touched),reasons=dict(reasons),stats=dict(stats),adapter=base.digest(folder/'round2_adapter/adapter_model.safetensors'))
    dump(OUT/'tests/training.json',result)
    print('verified',len(hit),len(touched),steps,dict(stats),flush=True)
if __name__=='__main__':audit()
