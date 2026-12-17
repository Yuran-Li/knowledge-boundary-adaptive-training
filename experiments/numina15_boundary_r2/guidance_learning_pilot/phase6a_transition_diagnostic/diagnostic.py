#!/usr/bin/env python3
"""Run with python3 -B diagnostic.py. Read only Phase 5A, 5B and 5D.
Python >=3.11, NumPy, libcairo and Noto Sans CJK SC. No inference or scoring.
All outputs are siblings of this file. Inputs are checked before aggregation.
CSV arrays use sample_index 0..7. Empty totals and null scores are unknown.
RLVR participation is audited from component counts and committed steps.
The per-question policy-gradient field stays empty on RLVR visits.
split_joint_* stores per-ID expectations of discovery times each outcome.
Within each set of sorted IDs, bootstrap rows share both arms and all outcomes.
No checkpoints or code from the experiments are loaded for execution.
"""
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
import csv, hashlib, json, math, os, re
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np

OUT=Path(__file__).resolve().parent
A,C,D=[OUT.parent / p for p in ('phase5a_kbat','phase5b_no_sft','phase5d_error_consistency')]
ARMS='AC'
B=10000
SEED=42
def obj(f):
    return json.loads(f.read_bytes())
def records(f):
    with f.open('rb') as stream:
        for line in stream:
            yield json.loads(line)
def sha(f):
    with f.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()
def save(name, rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

hashes=obj(D/'input_sha256.json')
def check5d(f):
    assert sha(f)==hashes[str(f)], f
def fixed_inputs():
    assert sha(D/'cohort.csv')==obj(D/'verification.json')['sha256']['cohort.csv']
    with (D/'cohort.csv').open() as f:
        cohort=[q for q in csv.DictReader(f) if float(q['R1'])==0]
    assert all(q['route']=='OPSD' and not any(float(q[k]) for k in ('historical','initial','train_r1')) for q in cohort)
    ids=sorted(q['id'] for q in cohort)
    assert len(ids)==len(set(ids))==obj(D/'flow.json')['C2']==402
    seal=obj(A/'freeze.json')
    for base in [A,C]:
        for k,file in [('config','config.yaml'),('order','cache/order.json'),('manifest','pilot_training_manifest.jsonl')]:
            assert sha(base/file)==seal[k]
        cfg=obj(base/'config.yaml')
        assert [cfg[k] for k in ('temperature','top_p','top_k','cap','G')]==[.7,.8,20,4096,8]
        src=(base/'evaluation5.py').read_text()
        assert "range(2042,2050) if d=='Zero'" in src
        assert "SamplingParams(temperature=c['temperature'],top_p=c['top_p'],top_k=c['top_k'],max_tokens=4096,seed=s)" in src
        files=list((base/'logs').glob('eval-?.log'))
        assert len(files)==8
        for f in files:
            logs=[l for l in f.read_text().splitlines() if 'Initializing a V1' in l and 'max_seq_len=5120,' in l]
            assert logs and all(all(k in l for k in ['v0.8.4','Qwen3-4B-Instruct-2507','cdbee75f17c01a7cc42f958dc650907174af0554','dtype=torch.bfloat16','seed=42,']) for l in logs)
    zero={q['id'] for q in records(A/'pilot_training_manifest.jsonl') if q['k8_correct']==0}
    assert set(ids)<=zero and len(zero)==500
    return ids,{q['id']:q for q in cohort},zero

def training(ids,pre):
    forks=[obj(base/f'formal/{a}/fork.json') for a,base in zip(ARMS,[A,C])]
    assert all(forks[0][k]==forks[1][k] for k in ['sha','adapter','updates'])
    assert forks[0]['sha']==obj(A/'completion.json')['shared_fork_sha256'] and forks[0]['updates']==250
    order=obj(A/'cache/order.json')
    visits={}
    for arm,base,start,end in [('shared',A,1,250),('A',A,251,750),('C',C,251,750)]:
        log=(base/f'logs/formal-{arm}.log').read_text()
        done=re.findall(rf'formal {arm} (\d+) / (\d+) updates (\d+)',log)
        assert [tuple(map(int,x)) for x in done]==[(b,end,b) for b in range(start,end+1)],arm
        codes=[obj(f)['returncode'] for f in sorted((base/'logs').glob(f'cost-formal-{arm}-*.json'))]
        assert codes==([1,0] if arm=='C' else [0])
        parent=base/f'formal/{arm}/batches'
        assert sorted(p.name for p in parent.iterdir() if p.is_dir())==[f'{b:04d}' for b in range(start,end+1)]
        for b in range(start,end+1):
            folder=parent/f'{b:04d}'
            f=folder/'metrics.json'
            if arm=='shared': check5d(f)
            m=obj(f)
            rnd,within=divmod(b-1,250)
            r=rnd+1
            batch=order[rnd][8*within:8*within+8]
            assert m['batch']==m['optimizer_updates']==b and m['round']==r
            assert list(m['visits'])==batch and len(batch)==8 and not m['retention']
            counts=Counter(v['action'] for v in m['visits'].values())
            assert m['active']==8-counts['SKIP']>0 and 0<m['grad_norm']<math.inf
            for k,n in [('OPSD',8),('RLVR',8),('SFT',1),('RET',1)]:
                assert m['components'][k][5]==counts[k]*n
            # Interleave already-graded rank shards. No trainer or verifier imports.
            shards=[obj(folder/f'grades-{j}.json') for j in range(4)]
            assert all(len(sh)==16 for sh in shards)
            grades=[shards[j%4][j//4]['score'] for j in range(64)]
            for index,i in enumerate(batch):
                v=m['visits'][i]
                y=v['rewards']
                assert y==grades[8*index:8*index+8] and set(y)<={0,1} and sum(y)==v['correct']
                assert v['action'] in (['RLVR'] if 0<sum(y)<8 else ['SKIP'] if sum(y)==8 else ['SFT','OPSD'])
                key=(arm,r,i)
                assert key not in visits
                visits[key]=dict(batch=b,update=m['optimizer_updates'] if v['action']!='SKIP' else None,
                                 g8=sum(y),action=v['action'],slot=index)
    assert len(visits)==10000
    receipt=obj(C/'logs/recovery-0537.json')
    folder=C/'formal/C/batches/0537'
    assert receipt['input_sha']==[sha(folder/f'roll-{j}.json') for j in range(4)]
    assert (receipt['matched_original'],receipt['agreement'],receipt['batch'],receipt['slot'],receipt['seed'])==(63,64,537,62,1034366)
    assert obj(folder/'grades-2.json')[-1]==receipt['recovered']==dict(grade='incorrect',score=0.)
    timed=list(records(C/'logs/formal-C-stock-grader-timeouts.jsonl'))
    assert len(timed)==1 and timed[0]['seed']==receipt['seed']
    target=visits['C',3,timed[0]['id']]
    assert target['batch']==537 and target['slot']==7 and timed[0]['id'] in ids
    for i in ids:
        v=visits['shared',1,i]
        assert (v['batch'],v['update'],v['action'],v['g8'])==(int(pre[i]['batch']),int(pre[i]['update']),'OPSD',0)
    origin=[i for i in order[0] if visits['shared',1,i]['g8']==0 and visits['shared',1,i]['action']=='OPSD']
    opp=Counter(visits['C',2,i]['action'] for i in origin)
    print('Separate shared R1 train-zero OPSD -> C2:',len(origin),opp)
    assert len(origin)==570 and opp==Counter(OPSD=467,RLVR=99,SKIP=4)
    return visits

def evaluation(ids,pre,zero):
    results={}
    prompts={}
    for tag in ['R1','A2','C2','A3','C3']:
        d=(C if tag[0]=='C' else A)/'evaluation'/tag/'Zero'
        expected={f'{j:04d}' for j in range(0,500,16)}
        for suffix in ('.jsonl','.grades','.timing'):
            assert {p.stem for p in d.glob('*'+suffix)}==expected
        seen=defaultdict(dict)
        for f in sorted(d.glob('*.jsonl')):
            g=f.with_suffix('.grades')
            check5d(f)
            check5d(g)
            t=obj(f.with_suffix('.timing'))
            ntok=n=0
            for x,y in zip(records(f),records(g),strict=True):
                i,j=x['id'],x['sample_index']
                assert (i,j)==(y['id'],y['sample_index']) and j not in seen[i]
                assert x['checkpoint']==tag and x['domain']==x['region']=='Zero'
                assert x['seed']==2042+j and 0<=j<8 and x['prompt']==prompts.setdefault(i,x['prompt'])
                assert x['finish_reason'] in ('length','stop') and 0<x['output_tokens']==len(x['token_ids'])<=4096
                ntok+=x['output_tokens']
                n+=1
                assert y['reward']=={'correct':1,'incorrect':0,'unparseable':0,'grading_failure':None}[y['grade']]
                assert (y['parseable'] is False)==(y['grade']=='unparseable')
                seen[i][j]=(x['seed'],None if y['reward'] is None else int(y['reward']),x['finish_reason'],y['grade'],y['parseable'])
            assert (n,ntok)==(t['responses'],t['tokens'])
        assert set(seen)==zero and all(len(q)==8 for q in seen.values())
        for i in ids:
            seed,score,stop,grade,parsed=zip(*(seen[i][j] for j in range(8)))
            total=None if None in score else sum(score)
            ref=pre[i][tag]
            assert total==(int(float(ref)) if ref else None),(i,tag,total,ref)
            results[tag,i]=dict(seed=seed,score=score,s=total,unknown=score.count(None),
                                truncated=stop.count('length'),unparseable=parsed.count(False),
                                parse_unknown=parsed.count(None),grade=grade,stop=stop)
        print(tag, 'valid questions, unknown, length, unparseable, parse unknown:',
              sum(results[tag,i]['s'] is not None for i in ids),
              *[sum(results[tag,i][k] for i in ids) for k in ['unknown','truncated','unparseable','parse_unknown']])
    return results

def branch(v):
    if v['g8']==0: return '0/8'
    if v['g8']==8: return '8/8'
    return 'RLVR' if v['action']=='RLVR' and v['update'] else '其他或未知'

# Each discovery four-set defines its ordered complement, including both orientations.
FOURS=list(combinations(range(8),4))
assert len(FOURS)==70
def split(e2,e3):
    a,b=[dict(zip(e['seed'],e['score'])) for e in (e2,e3)]
    assert a.keys()==b.keys() and len(a)==8 and None not in (*a.values(),*b.values())
    seeds=sorted(a)
    sums=Counter()
    for subset in FOURS:
        first={seeds[j] for j in subset}
        rest=set(seeds)-first
        if not any(a[j] for j in first): continue
        sums['discover']+=1
        for r,x in [('r2',a),('r3',b)]:
            h=sum(x[j] for j in rest)
            sums[r+'_avg']+=h/4
            sums[r+'_pass']+=int(h>0)
    assert sums['discover']==70-math.comb(8-e2['s'],4)
    assert sums['discover']-sums['r2_pass']==math.comb(8-e2['s'],4)*(e2['s']>0)
    return {k:sums[k]/70 for k in ['discover','r2_avg','r3_avg','r2_pass','r3_pass']}

def assemble(ids,v,e):
    paired={r:[i for i in ids if all(e[a+str(r),i]['s'] is not None for a in ARMS)] for r in [2,3]}
    cross=sorted(set(paired[2])&set(paired[3]))
    assert all((a,r,i) in v for a in ARMS for r in (2,3) for i in ids)
    anchors=[len(paired[2]),len(paired[3]),len(cross)]
    for a in ARMS:
        y=[e[a+'3',i]['s'] for i in paired[3]]
        anchors.extend([sum(x>0 for x in y),sum(0<x<8 for x in y),sum(y),
                        sum(0<e[a+'2',i]['s']<8 for i in paired[2]),
                        sum(e[a+'2',i]['s']>0 and e[a+'3',i]['s']>0 for i in cross)])
    print('Phase 5D anchors:',anchors)
    assert anchors==[400,401,399,44,44,73,37,16,32,29,74,24,13],anchors
    rows=[]
    for i in ids:
        for a in ARMS:
            q=dict(id=i,arm=a,r1_train_batch=v['shared',1,i]['batch'],r1_train_action='OPSD',
                   r1_eval_s=e['R1',i]['s'],paired_r2=int(i in paired[2]),paired_r3=int(i in paired[3]),paired_cross=int(i in cross))
            for r in (2,3):
                train=v[a,r,i]
                prefix=f'r{r}_train_'
                for k in ('batch','update','g8','action'):
                    q[prefix+k]=train[k]
                if r==3:
                    q[prefix+'participation']='参与 RLVR' if train['action']=='RLVR' else '未参与 RLVR'
                    q[prefix+'nonzero_individual_pg']=None if train['action']=='RLVR' else '不适用'
                    q[prefix+'recovery_slot62']=int(a=='C' and train['batch']==537 and train['slot']==7)
                x=e[a+str(r),i]
                for k,val in x.items():
                    q[f'r{r}_eval_{k}']=json.dumps(val,separators=(',',':')) if isinstance(val,tuple) else val
            hit=q['r2_eval_s']
            q['path']=None if hit is None else ('有成功' if hit else '全错')+' → '+branch(v[a,3,i])
            z=split(e[a+'2',i],e[a+'3',i]) if i in cross else {}
            for k in ('discover','r2_avg','r3_avg','r2_pass','r3_pass'):
                q['split_joint_'+k]=z.get(k)
            rows.append(q)
    return paired,cross,rows

def safe_ratio(num,den):
    return np.divide(num,den,out=np.full_like(num,np.nan,dtype=float),where=den!=0)
def value(x):
    if not np.isfinite(x): return 'NA'
    x=round(float(x),6)
    return int(x) if x.is_integer() else x

class Table:
    """One resampling matrix per fixed ID set, shared by every arm, time and path."""
    def __init__(self,rows):
        self.q={(q['id'],q['arm']):q for q in rows}
        self.rows=[]
        self.weights={}
        self.summary={}
    def select(self,ids):
        self.ids=ids
        self.n=n=len(ids)
        key=tuple(ids)
        if key not in self.weights:
            rng=np.random.default_rng(SEED)
            picks=rng.integers(0,n,size=(B,n))
            # Row 0 is the point estimate. Later rows are question multiplicities.
            self.weights[key]=np.vstack([np.ones(n),*[np.bincount(p,minlength=n) for p in picks]])
        self.w=self.weights[key]
    def field(self,k):
        return np.array([[self.q[i,a][k] for a in ARMS] for i in self.ids])
    def add(self,section,label,x,unit='题',den=None,note='',code=None):
        x=np.asarray(x,dtype=float)
        assert x.shape==(self.n,2)
        est=self.w@x
        if den is None:
            d=np.full(2,self.n)
        else:
            denom=self.w@np.broadcast_to(den,x.shape).astype(float)
            d=denom[0]
            est=safe_ratio(est,denom)
        delta=est[:,0]-est[:,1]
        valid=np.isfinite(delta[1:])
        def ci(a):
            sample=a[1:][np.isfinite(a[1:])]
            return np.quantile(sample,[.025,.975]) if len(sample) else (np.nan,np.nan)
        diff_ci=ci(delta)
        row=[section,label,self.n,unit,*map(value,(*est[0],delta[0],*diff_ci,*d,*ci(est[:,0]),*ci(est[:,1]))),
             int(valid.sum()),note]
        self.rows.append(dict(zip(['阶段','指标','配对题数','单位（百分比差为百分点）','A','C','A−C','差下限95%','差上限95%',
                                   'A有效分母','C有效分母','A下限95%','A上限95%','C下限95%','C上限95%','差有效重抽次数','口径'],row,strict=True)))
        if code:
            self.summary[code]=row[4:15]
            print(code,row[4:15])
    def pct(self,sec,label,x,den=1.,**kw):
        self.add(sec,label,100.*x,'%',den,**kw)

def report(ids,paired,cross,rows):
    t=Table(rows)
    t.select(ids)
    for r in (2,3):
        sec=f'R{r}｜记录核验'
        t.add(sec,'训练到访可确认',t.field(f'r{r}_train_batch')>0)
        for action in ('RLVR','SFT','OPSD','SKIP'):
            t.add(sec,'训练实际 '+action,t.field(f'r{r}_train_action')==action)
        t.add(sec,'独立评估评分完整',t.field(f'r{r}_eval_unknown')==0)
        for k,label in [('unknown','评分未知'),('truncated','长度截断'),('unparseable','无法解析'),('parse_unknown','解析状态未知')]:
            t.add(sec,'独立评估 / '+label,t.field(f'r{r}_eval_'+k),'条',note='每臂 402×8 条，标记可重叠。已有二元评分照录，未知不补零。')
    for r in (2,3):
        t.select(paired[r])
        sec=f'R{r}｜轮末独立评估'
        s=t.field(f'r{r}_eval_s')
        hit=s>0
        mixed=hit&(s<8)
        full=s==8
        rep=np.maximum(s-1,0)
        assert np.array_equal(s,hit+rep) and np.array_equal(rep,mixed*rep+7*full)
        t.add(sec,'至少一次成功',hit,code=f'pass{r}')
        t.pct(sec,'Pass@8',hit)
        t.add(sec,'混合（1–7 次）',mixed)
        t.add(sec,'全对（8 次）',full)
        t.add(sec,'正确总次数',s,'次',code=f'total{r}')
        t.pct(sec,'Avg@8',s,8.,code=f'avg{r}')
        t.add(sec,'首次以外的正确次数',rep,'次',note='逐题 s = 1[s>0] + max(s−1,0)，两臂逐题均通过')
        t.add(sec,'其中混合题重复',mixed*rep,'次')
        t.add(sec,'其中全对题重复',7*full,'次')
        t.pct(sec,'不放回抽两条均正确',s*(s-1)/56,code=f'double{r}',note='全配对集 mean[s(s−1)/56]，含零分题')
        for k in range(9):
            t.add(f'R{r}｜频数',f's = {k}',s==k)
        for label,mask in [('1–3 次',(s>=1)&(s<=3)),('4–7 次',(s>=4)&(s<=7)),('8 次',full)]:
            t.add(f'R{r}｜分数贡献',label+'正确的题贡献',s*mask,'次')
    t.select(cross)
    x=t.field('r2_eval_s')
    y=t.field('r3_eval_s')
    action=t.field('r3_train_action')
    g=t.field('r3_train_g8')
    hit=x>0
    later=y>0
    rl=action=='RLVR'
    assert np.array_equal(rl,(g>0)&(g<8))
    sec='跨轮｜同一组题'
    for k in ('SFT','OPSD','RLVR','SKIP'):
        t.add(sec,'R2 训练实际 '+k,t.field('r2_train_action')==k)
    def event(label,mask,code):
        t.add(sec,label,mask,code=code)
        t.pct(sec,label+' / 全配对集',mask,code=code+'pct')
    event('R2 评估有成功',hit,'found')
    t.add(sec,'R2 评估混合 → R3 参与 RLVR',(x>0)&(x<8)&rl)
    t.add(sec,'R2 评估全对 → R3 参与 RLVR',(x==8)&rl)
    t.add(sec,'R2 评估全对 → R3 训练全对跳过',(x==8)&(g==8))
    event('R3 训练参与 RLVR（全部来源）',rl,'rl')
    event('R2 有成功 → R3 参与 RLVR',hit&rl,'reach')
    for prev in ('SFT','OPSD','RLVR','SKIP'):
        t.add(sec,'其中 R2 训练为 '+prev,hit&rl&(t.field('r2_train_action')==prev),note='仅分解 R2 有成功且 R3 参与 RLVR 的题，分母仍为 399')
    event('R2 全错 → R3 参与 RLVR',~hit&rl,'reverse')
    event('R2 有成功 → R3 参与 RLVR → 轮末有成功',hit&rl&later,'triple')
    t.add(sec,'R2 有成功 → R3 参与 RLVR → 轮末全错',hit&rl&~later)
    event('两轮评估均有成功（不限路由）',hit&later,'both')
    t.add(sec,'R3 评估有成功（不限路径）',later)
    t.add(sec,'R3 评估正确总次数',y,'次',code='crossTotal')
    t.pct(sec,'R3 评估 Avg@8',y,8.)
    masks=[]
    paths=[]
    for start,cond in [('R2 有成功',hit),('R2 全错',~hit)]:
        for lab,route in [('0/8',g==0),('1–7/8 且参与 RLVR',rl),('8/8 跳过',g==8),('其他或未知',~((g==0)|rl|(g==8)))]:
            path=start+' → R3 '+lab
            m=cond&route
            masks.append(m)
            paths.append((path,m))
    assert np.all(np.sum(masks,axis=0)==1)
    assert np.array_equal(sum(m*y for m in masks),y)
    for label,unit,fn in [('到访题数','题',lambda m:m),('到访占比','%',lambda m:m),
                          ('R3 轮末有成功','题',lambda m:m&later),('R3 正确贡献','次',lambda m:m*y)]:
        for path,m in paths:
            name='路径｜'+label
            if unit=='%': t.pct(name,path,m,note='占全部 399 题，路径按 R2 独立评估与 R3 训练划分')
            else: t.add(name,path,fn(m),unit,note='R2 为独立评估，箭头后为训练到访')
    t.add('路径｜R3 正确贡献','八条互斥路径合计',sum(m*y for m in masks),'次',note='逐题相加恢复 R3 评估正确数')
    sec='4+4｜抽样波动'
    get=lambda k:t.field('split_joint_'+k)
    d=get('discover')
    miss=d-get('r2_pass')
    t.add(sec,'R2 前四有成功的有效题数',d,'题当量',note='每题 70 个有序切分先取均值，再求和',code='den')
    t.pct(sec,'R2 前四有成功且后四全错（联合）',miss,code='joint')
    t.pct(sec,'R2 后四全错（条件）',miss,d,code='miss',note='条件为本臂 R2 前四有成功，有效分母为题当量')
    for k,label in [('avg','Avg@4'),('pass','Pass@4')]:
        for j,lab,z in [('2','R2 后四',get('r2_'+k)),('3','R3 对应后四',get('r3_'+k)),
                        ('change','R3 − R2',get('r3_'+k)-get('r2_'+k))]:
            t.add(sec,lab+' '+label+'（条件）',100*z,'百分点' if j=='change' else '%',d,
                  '按本臂 R2 前四成功加权，复测只用互补 seed。重抽后重算分子与分母，零分母为 NA。',k+'4_'+j)
    return t

def main():
    ids,pre,zero=fixed_inputs()
    v=training(ids,pre)
    e=evaluation(ids,pre,zero)
    paired,cross,rows=assemble(ids,v,e)
    t=report(ids,paired,cross,rows)
    assert len(rows)==804 and len(t.q)==804
    save('questions.csv',rows)
    save('main_table.csv',t.rows)

if __name__=='__main__':
    main()
