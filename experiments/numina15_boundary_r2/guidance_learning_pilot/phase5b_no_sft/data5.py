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
