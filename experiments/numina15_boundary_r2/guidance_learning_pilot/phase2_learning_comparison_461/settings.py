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
ARMS=('relation_opsd','full_solution_opsd','full_solution_sft')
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
def order():
    rng=random.Random(42);orders=[]
    for epoch in (1,2):
        seq=list(range(461));rng.shuffle(seq)
        orders.extend(seq[i:i+8] for i in range(0,461,8))
    return orders
def texts(r,arm):
    base=math_messages(r['question'])
    if arm=='full_solution_sft':return base,base+[dict(role='assistant',content=r['reference_solution'])]
    return base,messages(r,'R',r['relation' if arm=='relation_opsd' else 'reference_solution'])
def ids(tok,msgs,generation):
    s=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=generation)
    return tok.encode(s,add_special_tokens=False)
def encoded(tok,r,arm):
    a,b=texts(r,arm)
    x=ids(tok,a,True);h=ids(tok,b,arm!='full_solution_sft')
    if arm=='full_solution_sft':
        target=r['reference_solution']+tok.eos_token+'\n'
        h=tok.encode(target,add_special_tokens=False)
        assert tok.decode(h,skip_special_tokens=False,clean_up_tokenization_spaces=False)==r['reference_solution']+tok.eos_token+'\n'
    return x,h
