from pathlib import Path
import collections,hashlib,json,os,random,sys
OUT=Path(__file__).resolve().parent
P=OUT.parent
ARCHIVE=Path(os.environ['KBAT_HISTORY'])/'experiments/numina15_boundary_r2/guidance_learning_pilot'
R1_INPUTS=ARCHIVE/'phase5a_kbat'
C_INPUTS=ARCHIVE/'phase5b_no_sft'
SHARED_R1=Path(os.environ['KBAT_SHARED_R1'])
E=P.parent
P2=P/'phase2_learning_comparison_461'
P4=P/'phase4b_boundary_dynamics'
sys.path.insert(0,str(P2))
import settings as base
MODEL=base.MODEL
def read(p):return [json.loads(l) for l in Path(p).open()]
def atomic(p,content):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.partial');tmp.write_text(content);tmp.replace(p)
def dump(p,obj):atomic(p,json.dumps(obj,allow_nan=False,ensure_ascii=False))
def config():return json.loads((OUT/'config.yaml').read_text())
def region(r):return 'Zero' if r['k8_correct']==0 else 'All-correct' if r['k8_correct']==8 else 'Mixed'
def schedule(ids,seed=42):
    result=[]
    for j in range(3):
        a=list(ids);random.Random(seed+j).shuffle(a);result.append(a)
    return result
def seed(r,b,slot):return 1000000+(r*250+b)*64+slot
def manifest():
    path=OUT/'pilot_training_manifest.jsonl'
    if not path.exists():path=Path(os.environ['KBAT_DATA'])
    if not path.exists():path=Path(os.environ['KBAT_DATA'])
    assert base.digest(path)=='401e52ccb32a250fe8f450505aa1cb8444fc99902cdfda9950ae642a0b802f4b'
    return read(path)
def formatted(tok,r):
    row=dict(question=r['question'],reference_solution=r['solution'])
    x,h=base.encoded(tok,row,'full_solution_opsd');xs,y=base.encoded(tok,row,'full_solution_sft');assert x==xs
    return x,h,y

def prepare():
    import shutil
    from transformers import AutoTokenizer
    shutil.copyfile(Path(os.environ['KBAT_DATA']),OUT/'pilot_training_manifest.jsonl')
    rs=manifest();by={r['id']:r for r in rs};assert len(by)==2000
    high=[r for r in rs if region(r)=='All-correct'];assert len(high)==500
    atomic(OUT/'retention_monitor_manifest.jsonl',''.join(json.dumps(dict(id=r['id'],historical_region='All-correct',in_training=True))+'\n' for r in high))
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    encoded={i:formatted(tok,r) for i,r in by.items()}
    assert max(len(x) for x,h,y in encoded.values())+4096<=5120
    dump(OUT/'cache/encoded.json',encoded)
    bank=collections.defaultdict(list)
    def add(r,g,src):
        if g['reward']!=1:return
        i=r['id'];x=encoded[i][0]
        assert tok.encode(r['prompt'],add_special_tokens=False)==x and g['grade']=='correct'
        bank[i].append(dict(tokens=r['token_ids'],seed=r['seed'],source=src))
    for ds in ['mixed','high']:
        for f in sorted((ARCHIVE/'phase4b_boundary_dynamics/evaluation/0'/ds).glob('*.jsonl')):
            for r,g in zip(read(f),read(f.with_suffix('.grades')),strict=True):
                assert r['step']==0 and r['id']==g['id'] and r['sample_index']==g['sample_index'];add(r,g,str(f))
    for r in read(ARCHIVE/'expanded_characterization/expanded_rollouts.jsonl'):
        if r['condition']=='C0':add(r,r,'phase1c C0')
    for f in sorted((ARCHIVE/'phase2_learning_comparison_461/evaluation/Initial/numina').glob('*.jsonl')):
        for r,g in zip(read(f),read(f.with_suffix('.grades')),strict=True):
            assert r['checkpoint']=='Initial' and r['id']==g['id'] and r['sample_index']==g['sample_index'];add(r,g,str(f))
    assert all(bank[r['id']] for r in high)
    dump(OUT/'cache/bank.json',bank)
    dump(OUT/'cache/order.json',schedule(by))
    conf=config()
    cfg=json.loads((P2/'experiment_config.yaml').read_text());assert all(base.digest(Path(MODEL)/k)==v for k,v in cfg['model_weights'].items())
    dump(OUT/'freeze.json',dict(manifest=base.digest(OUT/'pilot_training_manifest.jsonl'),config=base.digest(OUT/'config.yaml'),model_weights=cfg['model_weights'],
        bank=base.digest(OUT/'cache/bank.json'),encoded=base.digest(OUT/'cache/encoded.json'),order=base.digest(OUT/'cache/order.json'),pool_ids=len(bank),eligible_high=500))
if __name__=='__main__':prepare()
