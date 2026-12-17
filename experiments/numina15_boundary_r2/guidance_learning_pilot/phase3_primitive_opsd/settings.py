import collections
import hashlib
import json
import os
from pathlib import Path
import random
import sys

OUT=Path(__file__).resolve().parent
PILOT=OUT.parent
EXP=PILOT.parent
ROOT=EXP.parents[1]
sys.path[:0]=[str(PILOT),str(EXP/'scripts'),str(ROOT)]
from common import CFG, messages
from prompt import math_messages

MANIFEST=PILOT/'expanded_characterization/phase2_training_manifest.jsonl'
HASH='a0b820298058f892868e4d8368b144ae3b95a9e74e5613b21e23a0171afdb9ef'
P2=PILOT/'phase2_learning_comparison_461'
EXT=EXP/'guidance_extension_v2'
ARM='primitive_opsd'
ARMS=(ARM,)
MODULES='q_proj k_proj v_proj o_proj gate_proj up_proj down_proj'.split()
MODEL=CFG['model']
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def loadrows(p):
    with Path(p).open() as f:return [json.loads(l) for l in f]
def atomic(p,body):
    tmp=p.with_suffix('.partial')
    tmp.write_text(body);tmp.replace(p)
def dump(p,obj):atomic(p,json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
def jsonl(p,items):atomic(p,''.join(json.dumps(i,ensure_ascii=False,allow_nan=False)+'\n' for i in items))
def rows():
    assert digest(MANIFEST)==HASH
    rs=loadrows(MANIFEST);assert len(set(r['id'] for r in rs))==len(rs)==461
    assert collections.Counter(r['subgroup'] for r in rs)=={'A':34,'B1':56,'B2':11,'C':360}
    return rs
def cohort():
    path=OUT/'primitive_training_manifest.jsonl'
    assert digest(path)==json.loads((OUT/'freeze.json').read_text())['manifest_sha256']
    return loadrows(path)
def order():
    index={r['id']:i for i,r in enumerate(cohort())}
    prev=json.loads((P2/'question_order.json').read_text());batches=[]
    for epoch in (0,1):
        seq=[index[i] for batch in prev[epoch*58:(epoch+1)*58] for i in batch if i in index]
        assert sorted(seq)==list(range(len(index)))
        batches.extend(seq[i:i+8] for i in range(0,len(seq),8))
    return batches
def texts(r,arm):
    assert arm==ARM
    return math_messages(r['question']),messages(r,'P',r['primitive_core_concept'])
def ids(tok,msgs,generation):
    s=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=generation)
    return tok.encode(s,add_special_tokens=False)
def encoded(tok,r,arm):
    a,b=texts(r,arm)
    return ids(tok,a,True),ids(tok,b,True)
