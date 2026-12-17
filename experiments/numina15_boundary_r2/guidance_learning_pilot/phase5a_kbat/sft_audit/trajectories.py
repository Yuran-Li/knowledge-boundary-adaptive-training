from paths import *
from itertools import zip_longest
import re, random, gzip,csv
from collections import Counter
import numpy as np

mathpat=re.compile(r'[=+×÷∑∫√≤≥≈≠^_$]|\\[a-zA-Z]+')
tex=re.compile(r'\\[A-Za-z]+')
final=re.compile(r'\\boxed\s*\{|\b(?:final answer|the answer is|answer\s*:)',re.I)
check=re.compile(r'\b(?:double.check|verify|verification|check (?:that|if|whether)|sanity check|alternatively|let.s try|another approach)\b',re.I)
def style(t,n):
    ll=[s.strip() for s in t.splitlines() if s.strip()]
    return dict(tokens=n,steps=len(ll),newlines=t.count('\n'),paragraphs=len(re.split(r'\n\s*\n',t.strip())) if t.strip() else 0,
      math_per100chars=100*len(mathpat.findall(t))/max(1,len(t)),latex=bool(tex.search(t)),boxed=bool(re.search(r'\\boxed\s*\{',t)),final_marker=bool(final.search(t)),
      repeat_lines=(len(ll)-len(set(ll)))/max(1,len(ll)),explore=bool(check.search(t)),cjk=bool(re.search(r'[\u3400-\u9fff]',t)),
      template_literal=bool(re.search(r'<\|(?:im_start|im_end|endoftext)\|>|</?think>',t)))
def main():
    ids=list(lines(D/'pilot_training_manifest.jsonl'));refs={r['id']:r for r in ids};enc=js(D/'cache/encoded.json')
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    rm=[]
    for i,r in refs.items():rm.append(dict(id=i,region=reg(r),**style(r['solution'],len(tok.encode(r['solution'],add_special_tokens=False)))))
    put('reference_features.csv',rm)
    picked={};sample={};examples=[];evprefix={};rng=random.Random(42)
    for d in ['Mixed','All-correct','Zero']:
        sample[d]=rng.sample(sorted(i for i,r in refs.items() if reg(r)==d),{'Mixed':10,'All-correct':10,'Zero':4}[d])
    with gzip.open(A/'draw_features.csv.gz','wt') as out:
        writer=None
        for src in js(D/'eval_sources.json'):
            raw=lines(Path(src['file']));grades=lines(Path(src['grades'])) if 'grades' in src else None
            for r,g in zip_longest(raw,grades) if grades is not None else ((v,v) for v in raw if v['condition']=='C0'):
                i=r['id'];assert (i,r['sample_index'])==(g['id'],g['sample_index'])
                dom=src['domain'];tag=src['checkpoint'];ids_=r['token_ids']
                row=dict(id=i,domain=dom,region=r['region'] if dom=='Omni' else dom,checkpoint=tag,seed=r['seed'],idx=r['sample_index'],
                    reward=g['reward'],parse=g.get('parseable',g['extracted_answer'] is not None),cap=r['finish_reason']=='length',
                    natural=r['finish_reason']=='stop',eos=ids_[-1]==tok.eos_token_id,**style(r['text'],len(ids_)))
                if writer is None:writer=csv.DictWriter(out,fieldnames=list(row));writer.writeheader()
                writer.writerow(row)
                if dom!='Omni':
                    if i not in evprefix:
                        assert tok.encode(r['prompt'],add_special_tokens=False)==enc[i][0];evprefix[i]=r['prompt']
                    else:assert r['prompt']==evprefix[i]
                    if tag=='Initial' and i in sample[dom] and (i not in picked or (g['reward']==1 and picked[i]['correct']!=1)):
                        picked[i]=dict(id=i,region=dom,question=refs[i]['question'],gold=refs[i]['answer'],reference=refs[i]['solution'],student=r['text'],seed=r['seed'],correct=g['reward'],finish=r['finish_reason'])
    assert len(evprefix)==2000 and len(picked)==24
    with (A/'matched_examples.jsonl').open('w') as f:
        for i,x in enumerate(picked.values(),1):print(json.dumps(dict(example=i,**x),ensure_ascii=False),file=f)
if __name__=='__main__':main()
