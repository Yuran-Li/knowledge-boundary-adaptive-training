from pathlib import Path
import sys, json, hashlib, random, collections
C=Path(__file__).resolve().parent
D=C.parent/'phase5a_kbat'
sys.path.insert(0,str(D))
import data5 as d
def load(p):return json.loads(Path(p).read_text())
def path(a,j):return D/'formal'/a/'batches'/f'{j:04}'
def metric(a,j):return load(path(a,j)/'metrics.json')
def checkpoint(a,j):
    return D/'formal'/('shared/round1.pt' if j<=253 else f'{a}/periodic-{j-1}.pt')
def save_fixed(f,obj):
    if f.exists():assert load(f)==obj,f
    else:d.dump(f,obj)
def batch(a,j):
    f=path(a,j);m=metric(a,j);ids=list(m['visits']);slots=[None]*64
    r,b=divmod(j-1,250)
    assert ids==load(D/'cache/order.json')[r][b*8:b*8+8] and m['batch']==j
    for rank in range(4):
        raw=load(f/f'roll-{rank}.json');g=load(f/f'grades-{rank}.json')
        assert raw['sha']==m['sha'] and raw['ids']==ids
        for s,seed,o,grade in zip(range(rank,64,4),raw['seeds'],raw['responses'],g,strict=True):
            assert seed==d.seed(r,b,s) and grade['score']==m['visits'][ids[s//8]]['rewards'][s%8]
            assert 0<len(o['token_ids'])<=4096
            slots[s]=o
    return m,{i:slots[k*8:k*8+8] for k,i in enumerate(ids)}
def box(y,tok):
    text=tok.decode(y,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    k=text.rfind('\\boxed{')
    if k<0:return []
    bal=1
    for e in range(k+7,len(text)):
        if text[e] in '{}' and text[e-1]!='\\':bal+=1 if text[e]=='{' else -1
        if bal==0:
            t=tok(text,return_offsets_mapping=True,add_special_tokens=False)
            if t.input_ids==y:return [j for j,(u,v) in enumerate(t.offset_mapping) if u<e+1 and v>k]
            return []
    return []
def main():
    from transformers import AutoTokenizer
    t=AutoTokenizer.from_pretrained(d.MODEL,local_files_only=True)
    seal=load(D/'freeze.json')
    for k in ['encoded','order','bank']:assert d.base.digest(D/f'cache/{k}.json')==seal[k]
    enc=load(D/'cache/encoded.json')
    exclude=set();specs=[];hashes={}
    for a,j in [('B',251),('B',253),('A',251),('A',501),('B',501),('A',301),('B',351),('A',601),('B',601)]:
        m,_=batch(a,j)
        if j==253:batch(a,252)
        exclude.update(m['visits']);exclude.update(i for i,_ in m['retention'])
        ck=checkpoint(a,j)
        if ck not in hashes:hashes[ck]=d.base.digest(ck)
        specs.append(dict(key=a+str(j),arm=a,batch=j,rnd=m['round'],checkpoint=str(ck),checkpoint_sha=hashes[ck],
            chain=[251,252] if j==253 else [],pre=m['sha'],post=metric(a,j+1)['sha'],actions={i:v['action'] for i,v in m['visits'].items()},
            retention=m['retention'],active=m['active'],files={p.name:d.base.digest(p) for p in sorted(path(a,j).glob('*.json'))}))
    groups=collections.defaultdict(list)
    for s in load(D/'eval_sources.json'):
        src,dom=s['checkpoint'],s['domain']
        if src not in ('Initial','R1') or dom not in ('Zero','Mixed','All-correct'):continue
        gs=iter(d.read(s['grades'])) if 'grades' in s else None
        for line in open(s['file']):
            o=json.loads(line)
            if s.get('condition') and o['condition']!=s['condition']:continue
            g=next(gs) if gs else o
            i=o['id']
            assert (i,o['sample_index'])==(g['id'],g['sample_index'])
            if i in exclude or g['reward'] not in (0,1) or o['finish_reason']!='stop':continue
            assert len(o['token_ids'])==o['output_tokens'] and t.encode(o['prompt'],add_special_tokens=False)==enc[i][0]
            groups[dom,i].append(dict(id=i,domain=dom,source=src,kind='correct' if g['reward'] else 'wrong',grade=g['grade'],seed=o['seed'],sample=o['sample_index'],y=o['token_ids'],source_file=s['file']))
        if gs:assert next(gs,None) is None
    rng=random.Random(52026);rows=[]
    for dom in ['All-correct','Mixed','Zero']:
        ids=sorted(i for (r,i),vs in groups.items() if r==dom and any(o['kind']=='correct' for o in vs))
        for i in rng.sample(ids,8):
            vs=groups[dom,i];rng.shuffle(vs)
            yes=[o for o in vs if o['kind']=='correct'];no=[o for o in vs if o['grade']=='incorrect']
            pick=yes[:1]
            if len(yes)>1:pick.append(next((o for o in yes if o['source']!=yes[0]['source']),yes[1]))
            for o in pick+no[:1]:
                o['box']=box(o['y'],t);o['eos']=[k for k,v in enumerate(o['y']) if v==t.eos_token_id];rows.append(o)
    assert len({o['id'] for o in rows})==24
    save_fixed(C/'probe_manifest.json',dict(seed=52026,excluded=sorted(exclude),eos=t.eos_token_id,rows=rows))
    save_fixed(C/'replay_manifest.json',dict(specs=specs,alphas=[0,.1,1],probe_hash=d.base.digest(C/'probe_manifest.json'),freeze=seal,
        rule='Direct pre-state, two per arm/round (earliest SFT-bearing, plus 601 in R3). B253 only on exact chain. No outcome selection.',
        tolerances=dict(loss_abs=1e-4,norm_relative=.005,ce_abs=1e-4,gradient_relative=.01,logit_abs=.125)))
    print(len(rows),collections.Counter((o['source'],o['kind']) for o in rows),sum(len(o['y']) for o in rows))
if __name__=='__main__':main()
