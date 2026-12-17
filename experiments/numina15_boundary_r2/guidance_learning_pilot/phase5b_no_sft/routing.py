import math,random
def action(rewards,opsd):
    if len(rewards)!=8 or any(v not in (0,1) for v in rewards):raise ValueError('expected eight valid binary scores')
    n=sum(rewards)
    return ('MASTERED','SKIP') if n==8 else ('MIXED','RLVR') if n else ('ZERO','OPSD')
def initial(ids,high):
    return dict(history={i:[] for i in ids},pool=sorted(high),cursor={},progress=0,updates=0)
def plan(state,ids,rewards,bank,arm,seed):
    assert arm=='C'
    h=state['history'];pool=set(state['pool']);visits={}
    for i in ids:
        k,a=action(rewards[i],sum(row['action']=='OPSD' for row in h[i]))
        visits[i]=dict(state=k,action=a,rewards=rewards[i],correct=sum(rewards[i]))
        if k=='MASTERED' and bank.get(i):pool.add(i)
        else:pool.discard(i)
    ns=sum(v['action']=='SFT' for v in visits.values());choices=sorted(pool);picks=[]
    n=math.ceil(ns/2) if arm=='B' else 0
    rng=random.Random(seed);cursor=state['cursor'].copy()
    if n and choices:
        selected=rng.sample(choices,n) if n<=len(choices) else rng.choices(choices,k=n)
        for i in selected:
            assert i in h and (i not in visits or visits[i]['action']=='SKIP')
            pos=cursor.get(i,0);picks.append((i,pos%len(bank[i])));cursor[i]=pos+1
    return visits,sorted(pool),cursor,picks
def commit(state,visits,pool,cursor,rnd,updated):
    active=any(v['action']!='SKIP' for v in visits.values())
    if updated!=active:raise ValueError('cannot commit failed or inconsistent update')
    for i,row in visits.items():
        state['history'][i].append(dict(**row,round=rnd,optimizer_update=state['updates']+1 if row['action']!='SKIP' else None))
    state.update(pool=pool,cursor=cursor,progress=state['progress']+1,updates=state['updates']+int(updated))
