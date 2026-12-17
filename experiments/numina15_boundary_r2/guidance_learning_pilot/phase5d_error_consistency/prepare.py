import os as _kbat_os
from pathlib import Path
import json,os,hashlib,sys,collections,subprocess,concurrent.futures
import numpy as np,pandas as pd
W=Path(__file__).resolve().parent;P=W.parent;E=P.parent;A=P/'phase5a_kbat';B=P/'phase5b_no_sft';X=P/'expanded_characterization';F=P/'phase4a_supervision_predictability'
def read(f):
    with open(f) as stream:
        for line in stream:yield json.loads(line)
def sha(f):
    with open(f,'rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def dump(f,data):
    tmp=Path(str(f)+'.partial');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=1));tmp.replace(f)
def obj(f):return json.loads(f.read_text())
def run():
    paths=set()
    def use(f):paths.add(f);return f
    for f in [E/'scripts/verify_worker.py',E.parents[1]/'src/graders/math_grade.py',F/'semantic.py',F/'prediction.py',P/'extract.py',A/'config.yaml',W/'design.json']:use(f)
    cfg=obj(use(X/'experiment_config.yaml'))
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(use(Path(cfg['model'])/'tokenizer.json')))
    ids={r['id']:r for r in read(use(A/'pilot_training_manifest.jsonl')) if r['k8_correct']==0}
    assert len(ids)==500
    ev=collections.defaultdict(dict);byid=collections.defaultdict(dict)
    f=use(X/'expanded_rollouts.jsonl')
    for r in read(f):
        if r['condition']!='C0':continue
        i=r['id'];assert i in ids and r['sample_index'] not in ev[i]
        ev[i][r['sample_index']]=r
    z=[i for i in ids if len(ev[i])==8 and all(x['reward']==0 for x in ev[i].values())]
    train={}
    for f in sorted((A/'formal/shared/batches').glob('*/metrics.json')):
        m=obj(use(f))
        for i,v in m['visits'].items():
            if i not in ids:continue
            assert i not in train and m['round']==1
            if v['action']=='OPSD':assert m['active']>0 and m['components']['OPSD'][5]==8*sum(z['action']=='OPSD' for z in m['visits'].values()) and m['grad_norm']>0
            train[i]=dict(route=v['action'],train_r1=sum(v['rewards'])/8,update=m['optimizer_updates'],batch=m['batch'])
    assert set(train)==set(ids)
    cohort=[i for i in z if train[i]['route']=='OPSD']
    prov={r['id']:r for r in read(use(E/'results/selected_k8_provenance.jsonl')) if r['id'] in cohort}
    def package(r,g):
        return dict(text=r['text'],seed=r['seed'],stop=r['finish_reason'],length=r['output_tokens'],reward=g.get('reward',g.get('score')),parsed=g['grade'] in ['correct','incorrect'],**({'raw':g['extracted_answer']} if 'extracted_answer' in g else {}))
    prompts={}
    for i in cohort:
        for j in range(8):
            r=ev[i][j];assert r['seed']==2042+j and hashlib.sha256(r['prompt'].encode()).hexdigest()==prov[i]['prompt_sha256']
            prompts[i]=r['prompt'];byid[i][j]=package(r,r)
    hs=collections.defaultdict(list)
    for i in cohort:hs[prov[i]['raw_file']].append(i)
    for path,subset in hs.items():
        f=use(E/path);meta=prov[subset[0]];g=use(E/meta['grade_file'])
        setups=[obj(use(file)) for file in sorted(f.parent.glob('settings*.json'))]
        match=[x for x in setups if x['signature']==ids[subset[0]]['k8_signature']]
        assert match and all(x['model']['path']==cfg['model'] and x['model']['dtype']==cfg['dtype'] and x['model']['max_model_len']==cfg['max_model_len'] and x['sampling']['max_tokens']==4096 and all(x['sampling'][k]==v for k,v in cfg['sampling'].items()) and x['seeds']==list(range(1042,1050)) for x in match)
        for r,grade in zip(read(f),read(g),strict=True):
            i=r['id']
            if i not in subset:continue
            assert (i,r['seed'])==(grade['id'],grade['seed']) and grade['score']==0 and r['prompt_sha256']==prov[i]['prompt_sha256'] and r['signature']==ids[i]['k8_signature']
            byid[i][16+r['seed']-1042]=package(r,grade)
    # Read only historical Zero independent evaluations, never other datasets.
    outcomes=collections.defaultdict(dict)
    for name in ['R1','A2','A3','B2','B3','C2','C3']:
        base=B if name.startswith('C') else A
        buf=collections.defaultdict(list)
        for f in sorted((base/'evaluation'/name/'Zero').glob('*.jsonl')):
            for r,g in zip(read(use(f)),read(use(f.with_suffix('.grades'))),strict=True):
                i=r['id'];j=r['sample_index']
                if i not in cohort:continue
                assert (i,j)==(g['id'],g['sample_index']) and r['seed']==2042+j and r['prompt']==prompts[i] and r['checkpoint']==name
                assert j==len(buf[i]);buf[i].append(g['reward'])
                if name=='R1':byid[i][8+j]=package(r,g)
        for i in cohort:
            a=buf[i];assert len(a)==8
            outcomes[i][name]=sum(a) if all(x in (0,1) for x in a) else None
    relation={r.id:r.accuracy for r in pd.read_csv(use(X/'question_metrics.csv')).itertuples() if r.condition=='R' and r.R_graded_draws==8}
    meta=[];work=[]
    for i in sorted(cohort):
        items=[byid[i][j] for j in range(24)]
        assert len({x['seed'] for x in items})==16
        if outcomes[i]['R1'] is None:continue
        r=ids[i];meta.append(dict(id=i,**train[i],question_tokens=len(tok.encode(r['question'],add_special_tokens=False).ids),reference_tokens=len(tok.encode(r['solution'],add_special_tokens=False).ids),historical=0,initial=0,relation=relation.get(i),**outcomes[i]))
        work.append(dict(id=i,items=items))
    pd.DataFrame(meta).to_csv('cohort.csv',index=False)
    dump(W/'flow.json',dict(historical_zero=len(ids),fresh_graded=sum(all(v['reward'] in (0,1) for v in ev[i].values()) for i in ids),fresh_zero=len(z),actual_OPSD=len(cohort),C1=len(meta),C2=sum(x['R1']==0 for x in meta)))
    print('cohorts',obj(W/'flow.json'),flush=True)
    cache=W/'clusters';cache.mkdir(exist_ok=True)
    def job(group):
        todo=[];out=[]
        for q in group:
            fp=hashlib.sha256((sha(W/'worker.py')+json.dumps(q)).encode()).hexdigest()
            fn=cache/(fp+'.json');out.append(fn)
            if not fn.exists():todo.append((q,fn))
        if todo:
            result=subprocess.run(['prlimit','--as=1073741824','--',_kbat_os.environ['KBAT_VERIFY_PYTHON'],'-IB',str(W/'worker.py')],input=''.join(json.dumps(q)+'\n' for q,fn in todo),text=True,capture_output=True,timeout=500)
            if result.returncode:raise RuntimeError(result.stderr[-1500:])
            for (q,fn),line in zip(todo,result.stdout.splitlines(),strict=True):
                x=json.loads(line);assert x['id']==q['id']
                x['draws']=[{k:v for k,v in a.items() if k not in ['text','raw']} for a in q['items']]
                dump(fn,x)
        return out
    with concurrent.futures.ThreadPoolExecutor(6) as ex:
        jobs=[ex.submit(job,work[j:j+12]) for j in range(0,len(work),12)]
        files=[f for task in jobs for f in task.result()]
    with open('clustering_records.jsonl','w') as stream:
        for f in files:print(json.dumps(obj(f),ensure_ascii=False),file=stream)
    print('clustering complete',len(files),flush=True)
    with concurrent.futures.ThreadPoolExecutor(3) as ex:
        keys=sorted(paths);hashes=dict(zip(map(str,keys),ex.map(sha,keys)))
    for v in prov.values():assert hashes[str(E/v['raw_file'])]==v['raw_sha256'] and hashes[str(E/v['grade_file'])]==v['grade_sha256']
    if (W/'input_sha256.json').exists():assert obj(W/'input_sha256.json')==hashes, 'Source fingerprint changed'
    dump(W/'input_sha256.json',hashes)
if __name__=='__main__':run()
