from prepare import W,read
import pandas as pd, numpy as np, math
from collections import Counter
nan=np.nan
def stats(v):
    c=Counter(v);n=len(v)
    return dict(n=n,distinct=len(c) if n else nan,dominant=max(c.values())/n if n else nan,
        pair=sum(x*(x-1) for x in c.values())/(n*(n-1)) if n>=2 else nan,
        entropy=-sum((x/n)*math.log(x/n) for x in c.values()) if n else nan)
def modes(c):return set(k for k,v in c.items() if v==max(c.values()))
def transition(x,y):
    a,b=Counter(x),Counter(y);f,g=stats(x),stats(y)
    out={'left_n':len(x),'right_n':len(y),'left_pair':f['pair'],'right_pair':g['pair'],'transition':'Insufficient','mode_status':'missing'}
    if not a or not b:return out
    m,n=modes(a),modes(b);u=set(a)|set(b)
    p=np.array([a[k]/len(x) for k in u]);q=np.array([b[k]/len(y) for k in u]);r=(p+q)/2
    kl=lambda t:np.sum(t[t>0]*np.log(t[t>0]/r[t>0]))
    pers=float(sum(a[k]*b[k] for k in u)/(len(x)*len(y)))
    change='disjoint' if not m&n else 'same unique' if len(m)==len(n)==1 else 'tie overlap'
    out.update(persistence=pers,mode_retention=sum(b[k] for k in m)/(len(y)*len(m)),mode_status=change,mode_disjoint=int(not m&n),
        mode_tied=int(max(len(m),len(n))>1),mode_changed=int(m!=n) if len(m)==len(n)==1 else nan,jsd=(kl(p)+kl(q))/2,
        pair_change=g['pair']-f['pair'],entropy_change=g['entropy']-f['entropy'],chance=1/len(u),excess=pers-1/len(u),
        left_modes=len(m),right_modes=len(n))
    if min(len(x),len(y))>=2:
        c,d=f['dominant']>.5,g['dominant']>.5
        out['transition']=('Stable same' if m==n else 'Stable switch') if c and d else 'Dispersed after' if c else 'Concentrated after' if d else 'Dispersed both'
    return out
def make():
    df=pd.read_csv('cohort.csv').set_index('id');allrows=[];pairs=[]
    for z in read('clustering_records.jsonl'):
        i=z['id'];row=dict(id=i);draws=z['draws']
        def put(prefix,vals):row.update({prefix+k:v for k,v in vals.items()})
        def nonempty(v):return [x for x in v if x is not None]
        for name,k,lab in [('I',0,'I'),('R',8,'R'),('H',16,None)]:
            d=draws[k:k+8];count=sum(a['parsed'] for a in d)
            put(name+'_',dict(parsed=count,parseable=count/8,trunc=sum(a['stop']=='length' for a in d)/8,length=sum(a['length'] for a in d)/8,
                parsed_trunc=sum(a['parsed'] and a['stop']=='length' for a in d)))
            if lab:
                put(name+'_',stats(nonempty(z[lab] or [])))
                put(name+'_raw_',stats([z['raw'][k+j] for j,o in enumerate(d) if o['reward']==0 and z['raw'][k+j]!=None]))
        put('R_all_',stats(nonempty(z['R_all'] or [])))
        for tag,labs,j in [('main',z['IR'],8),('reference',z['IH'],16),('raw',z['raw'][:16],8),('equal4',z['IR'],8),('natural',z['IR'],8),('boxed',z['IR'],8)]:
            if not labs:labs=[None]*16
            def side(ll,start):
                v=[k for h,k in enumerate(ll,start) if k is not None and draws[h]['reward']==0 and (tag!='natural' or draws[h]['stop']=='stop') and (tag!='boxed' or z['boxed'][h])]
                return v if tag!='equal4' else v[:4] if len(v)>=4 else []
            x=side(labs[:8],0);y=side(labs[8:],j);tr=transition(x,y)
            if tag=='main':
                put('',tr);pairs.append((i,x,y))
            elif tag=='reference':
                # Independent historical -> fresh Initial, preserving temporal direction of modes.
                put('ref_',transition(y,x));put('H_joint_',stats(y))
            else:put(tag+'_',tr)
        allrows.append(row)
    df=df.join(pd.DataFrame(allrows).set_index('id'),validate='1:1')
    for t in ['R1','A2','A3','B2','B3','C2','C3']:
        x=df[t]
        for k,v in [('avg',x/8),('pass',(x>0).astype(float)),('mixed',((x>0)&(x<8)).astype(float))]:df[t+'_'+k]=v.where(x.notna())
    for a in 'ABC':df[a+'_sustained']=(df[a+'2_pass']*df[a+'3_pass'])
    for tag,f in [('avg3','3_avg'),('pass3','3_pass'),('avg2','2_avg'),('sustained','_sustained'),('mixed3','3_mixed'),('mixed2','2_mixed')]:
        df['delta_'+tag]=df['A'+f]-df['C'+f]
    df['cohort2']=df.R1.eq(0)
    df['min_parsed']=df[['I_parsed','R_parsed']].min(axis=1)
    df['mean_parsed']=df[['I_parsed','R_parsed']].mean(axis=1)
    df['mean_trunc']=df[['I_trunc','R_trunc']].mean(axis=1)
    df['mean_length']=df[['I_length','R_length']].mean(axis=1)
    df.to_csv('question_level_error_features.csv')
    return df,pairs
