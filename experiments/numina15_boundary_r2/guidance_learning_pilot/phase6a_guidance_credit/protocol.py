from data5 import *
B=P/'phase5b_no_sft'
R1=SHARED_R1
COHORT=OUT/'r1_opsd.jsonl'
def load(f):return json.loads(Path(f).read_text())
def fixed(f,x):
    if f.exists():assert load(f)==x,f
    else:dump(f,x)
def roster_ids():
    assert base.digest(COHORT)==load(OUT/'cohort_seal.json')['sha256']
    ids={r['id'] for r in read(COHORT)};assert len(ids)==570
    return ids
def freeze():
    import torch
    m=manifest();idx={r['id']:r for r in m};assert len(m)==len(idx)==2000
    seal=load(R1_INPUTS/'freeze.json')
    assert base.digest(OUT/'config.yaml')==seal['config']==base.digest(B/'config.yaml')
    for n in ['order','bank','encoded']:assert base.digest(R1_INPUTS/'cache'/f'{n}.json')==seal[n]
    order=schedule(list(idx));assert order==load(R1_INPUTS/'cache/order.json')
    sha=base.digest(R1);assert sha==load(ARCHIVE/'phase5a_kbat/completion.json')['shared_fork_sha256']
    obj=torch.load(R1,map_location='cpu',weights_only=False,mmap=True)
    state=obj['state']
    assert state['progress']==state['updates']==250 and len(obj['rng'])==4 and obj['order']==order
    assert all(obj[k]==seal[k] for k in ['manifest','config'])
    assert all(int(v['step'])==250 for v in obj['optimizer']['state'].values())
    rows=[];seen=set();hashes={}
    for j in range(1,251):
        f=R1.parent/'batches'/f'{j:04}'/'metrics.json';s=load(f);hashes[str(j)]=base.digest(f)
        assert s['batch']==s['optimizer_updates']==j and s['round']==1 and s['grad_norm']>0
        assert list(s['visits'])==order[0][(j-1)*8:j*8] and s['components']['OPSD'][5]==sum(v['action']=='OPSD' for v in s['visits'].values())*8
        for i,v in s['visits'].items():
            assert i not in seen;seen.add(i)
            h,=state['history'][i];assert all(h[k]==v[k] for k in v)
            assert len(v['rewards'])==8 and sum(v['rewards'])==v['correct']
            if v['correct']==0:
                assert v['action']=='OPSD' and h['optimizer_update']==j
                rows.append(dict(id=i,region=region(idx[i]),batch=j,correct=0,action='OPSD',optimizer_update=j))
    assert len(seen)==2000 and len(rows)==570
    if COHORT.exists():assert read(COHORT)==rows
    else:atomic(COHORT,''.join(json.dumps(r)+'\n' for r in rows))
    fixed(OUT/'cohort_seal.json',dict(sha256=base.digest(COHORT),n=len(rows),regions=dict(collections.Counter(r['region'] for r in rows)),r1_sha=sha,log_sha256=hashes))
    # No C2 trajectories, routing or rewards are inputs to the frozen gate.
    ids=roster_ids()
    control=load(C_INPUTS/'formal/C/fork.json');assert control['sha']==sha
    count=0
    for j in range(251,501):
        c=load(C_INPUTS/'formal/C/batches'/f'{j:04}'/'metrics.json')
        assert list(c['visits'])==order[1][(j-251)*8:(j-250)*8]
        count+=sum(i in ids and v['action']=='RLVR' for i,v in c['visits'].items())
    assert count==99
    fixed(OUT/'protocol.json',dict(cohort_sha=base.digest(COHORT),checkpoint_sha=sha,r1_adapter=control['adapter'],c_trigger_count_only=count,
        training=dict(stage='formal',arm='D',batches=[251,500],round=2,world=4,generators=4,student_rollouts=16000,settings=config(),rounds_to_run=1,stop_progress=500),
        credit=dict(teacher='Initial, adapter disabled',h='original full_solution_opsd',p='question only',temperature=1.,clip_nats=[0.,1.],min_eligible=2,normalization='per response eligible mean',position='before final closed boxed, no specials',loss='clipped policy term only'),
        evaluation=dict(primary='R1 OPSD roster mean paired D2-C2 Avg@8',K=8,zero=list(range(2042,2050)),nonzero=list(range(32000,32004)),extra=list(range(32004,32008)),omni=list(range(31000,31008)),bootstrap=10000,seed=42,
          missing='retain all rows; endpoint-specific complete K per arm and paired complete K for contrasts',rules_pp=dict(primary_min=1.,repeat_min=0.,omni_min=-1.,all_correct_min=-1.)),
        c_adapter=base.digest(C_INPUTS/'formal/C/round2_adapter/adapter_model.safetensors'),source={n:base.digest(B/n) for n in ['trainer5.py','routing.py','objectives.py','evaluation5.py','generate5.py','checkpoint5.py','grade_numina5.py','run5.py']}))
    print('frozen',len(ids),base.digest(COHORT),load(OUT/'cohort_seal.json')['regions'],'C2 trigger check',count)
if __name__=='__main__':freeze()
