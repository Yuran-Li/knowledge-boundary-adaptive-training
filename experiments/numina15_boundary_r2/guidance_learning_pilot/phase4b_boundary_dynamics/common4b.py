import os as _kbat_os
from pathlib import Path
import collections,hashlib,json,os,sys,time
OUT=Path(__file__).resolve().parent
PILOT=OUT.parent
EXP=PILOT.parent
ROOT=EXP.parents[1]
P2=PILOT/'phase2_learning_comparison_461'
P4=PILOT/'phase4a_supervision_predictability'
P1=PILOT/'expanded_characterization'
CFG=json.loads((P2/'experiment_config.yaml').read_text())
CFG['model'] = _kbat_os.environ['KBAT_MODEL']
MODEL=CFG['model']
STEPS=(0,16,32,48,63)
sys.path[:0]=[str(EXP/'scripts'),str(ROOT)]
from prompt import math_messages
def rows(p):
    with Path(p).open() as f:return [json.loads(l) for l in f]
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def atomic(p,s):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.partial');tmp.write_text(s);tmp.replace(p)
def dump(p,obj):atomic(p,json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2))
def jsonl(p,rs):atomic(p,''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rs))
def region(r):
    k=r['k8_correct'];return 'zero' if k==0 else 'high' if k==8 else 'mixed'
def mixed():return rows(OUT/'training_manifest.jsonl')
def observations():return rows(OUT/'observation_manifest.jsonl')
