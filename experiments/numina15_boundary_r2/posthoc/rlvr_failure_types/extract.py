"""Measure archived response text. Original grades are read verbatim; no grader or model runs."""
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

OUT = Path(__file__).resolve().parent
EXP = OUT.parents[1]
RUN = EXP / 'runs/rlvr_pilot'
BOX = re.compile(r'\\boxed\b')
# A complete final box may be followed by closing math delimiters, Markdown or punctuation.
CLOSERS = re.compile(r'(?:\s|[.$*!#`~。，。]|\\[)\]]|\\end\{(?:equation\*?|align\*?|displaymath|center)\})*\Z')
FINAL = re.compile(r'(?:\b(?:the\s+)?(?:final\s+)?answer\s*(?:is\b|=|:)|\bfinal\s+answer\b\s*[:*#\s]*|^\s*answer\s*:)',re.I|re.M)

def records(p):
    with p.open() as f:
        yield from map(json.loads,f)

def evidence(t):
    boxes=list(BOX.finditer(t))
    terminal=False
    late_box=False
    last_status='absent'
    for b in boxes[-1:]:
        start=b.end()
        while start<len(t) and t[start].isspace(): start+=1
        last_status='missing opening brace'
        if start<len(t) and t[start]=='{':
            depth=1
            last_status='unclosed'
            for i in range(start+1,len(t)):
                if t[i] not in '{}':continue
                n=i-1
                while n>=0 and t[n]=='\\':n-=1
                if (i-1-n)%2:continue
                depth += 1 if t[i]=='{' else -1
                if depth==0:
                    last_status='complete' if t[start+1:i].strip() else 'empty'
                    late_box=last_status=='complete' and len(t[i+1:].strip())<=200
                    terminal=last_status=='complete' and bool(CLOSERS.fullmatch(t[i+1:]))
                    break
    markers=list(FINAL.finditer(t))
    # A marker is lexical evidence only. Inspect the candidate text before calling it an answer.
    near_marker=bool(markers and len(t)-markers[-1].end()<240)
    tail=t[-1024:]
    repeat=None
    if len(tail)==1024:
        windows=[tail[i:i+32] for i in range(993)]
        repeat=1-len(set(windows))/len(windows)
    return dict(box_calls=len(boxes),last_box=last_status,terminal_box=terminal,late_box=late_box,
                marker_near_end=near_marker,repeated_tail_share=repeat)

def main():
    cfg=json.loads((EXP/'configs/protocol.json').read_text())
    tok=AutoTokenizer.from_pretrained(cfg['model'],local_files_only=True,use_fast=True)
    assert tok.is_fast
    manifest=EXP/'manifests/training.jsonl'
    assert hashlib.sha256(manifest.read_bytes()).hexdigest()=='401e52ccb32a250fe8f450505aa1cb8444fc99902cdfda9950ae642a0b802f4b'
    frozen={r['id']:r for r in records(manifest)}
    prov=list(records(EXP/'results/selected_k8_provenance.jsonl'))
    assert len(frozen)==len(prov)==2000
    shards=defaultdict(dict)
    for r in prov:shards[r['raw_file'],r['grade_file']][r['id']]=r
    meta=[];batch=[]
    def flush():
        if not batch:return
        toks=tok([t for _,t in batch],add_special_tokens=False,truncation=False,padding=False,return_attention_mask=False,return_length=True)
        for (row,t),n in zip(batch,toks['length'],strict=True):
            question=frozen[row['qid']]['question']
            directive=bool(re.search(r'\btranslat(?:e|ion)\b.{0,110}?\bEnglish\b',question,re.I|re.S))
            visible=' '.join(t.strip().strip('`').strip().split())
            echo=len(visible)>=40 and visible in ' '.join(question.split())
            meta.append({**row,'translation_directive':directive,'verbatim_prompt_excerpt':echo,'region':region(row['k8']),'estimated_tokens':n,**evidence(t)})
        batch.clear()
    def add(row,t):
        assert t.strip() and row['grade'] in ['correct','incorrect','unparseable']
        batch.append((row,t))
        if len(batch)>=64:flush()
    for (raw,grade),receipts in sorted(shards.items()):
        for key,path in [('raw_sha256',raw),('grade_sha256',grade)]:
            assert {x[key] for x in receipts.values()}=={hashlib.sha256((EXP/path).read_bytes()).hexdigest()}
        for line,(a,b) in enumerate(zip(records(EXP/raw),records(EXP/grade),strict=True),1):
            q=a['id']
            if q not in receipts:continue
            assert all(a[k]==b[k] for k in ['id','seed','signature','output_tokens','finish_reason'])
            assert a['prompt_sha256']==receipts[q]['prompt_sha256'] and a['signature']==frozen[q]['k8_signature']
            assert b['score']==int(b['grade']=='correct')
            add(dict(arm='Initial K8',qid=q,k8=frozen[q]['k8_correct'],grade=b['grade'],file=raw,line=line,
                     seed=a['seed'],native_tokens=a['output_tokens'],finish=a['finish_reason']),a['text'])
    for step in range(1,126):
        file=RUN/'rollouts'/f'{step}.jsonl'
        for line,r in enumerate(records(file),1):
            q=r['question_id']
            assert r['step']==step and r['gts']==frozen[q]['answer'] and r['score']==int(r['grade']=='correct')
            add(dict(arm='RLVR K4',qid=q,k8=frozen[q]['k8_correct'],grade=r['grade'],file=str(file.relative_to(EXP)),
                     line=line,step=step),r['output'])
    flush()
    df=pd.DataFrame(meta)
    for arm,k in [('Initial K8',8),('RLVR K4',4)]:
        part=df[df.arm==arm]
        assert part.qid.nunique()==2000 and part.groupby('qid').size().eq(k).all()
        assert not part.duplicated(['file','line']).any()
        if k==8:
            assert part.groupby('qid').seed.nunique().eq(8).all()
            assert ((part.grade=='correct').groupby(part.qid).sum()==part.groupby('qid').k8.first()).all()
        else:
            assert part.groupby('qid').step.nunique().eq(1).all()
            assert part.grade.value_counts().to_dict()=={'correct':3605,'incorrect':2177,'unparseable':2218}
    df.to_csv(OUT/'response_features.csv.gz',index=False)
    print(df.groupby(['arm','grade']).estimated_tokens.describe().round(1))
def region(k):return '0/8' if k==0 else '8/8' if k==8 else '1–7/8'
if __name__=='__main__':main()
