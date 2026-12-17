"""Draw one new source-balanced batch from the pinned release, before any student output."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import unicodedata

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoTokenizer
from reward import evaluate_batch

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP.parents[1]))
from prompt import math_messages

CFG = json.loads((EXP / 'configs/protocol.json').read_text())
M = EXP / 'manifests'
PROTECTED = M / 'protected.jsonl'
OPTIONS = re.compile(r'(?:^|[\s$])(?:\(?[A-D]\)|[A-D][.：:])\s*')
IMAGE = re.compile(r'!\[[^\]]*\]\(|<img\b|\[(?:image|diagram)\]|\bas shown (?:in|on) the (?:following |accompanying )?(?:figure|diagram|picture)\b', re.I)
MC_LABEL = re.compile(r'^(?:\\text\{)?[A-D](?:\})?$')


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().replace('$', '').split())


def draw(batch):
    files = sorted((EXP/'source').glob('*.parquet'))
    tree = json.loads((EXP/'source/tree.json').read_text())
    assert len(files) == len(tree) == 3
    sources = defaultdict(list)
    groups = []
    for shard, (path, meta) in enumerate(zip(files,tree,strict=True)):
        assert path.name == Path(meta['path']).name and hashlib.file_digest(path.open('rb'),'sha256').hexdigest() == meta['lfs']['oid']
        f = pq.ParquetFile(path)
        bounds = np.cumsum([f.metadata.row_group(i).num_rows for i in range(f.num_row_groups)])
        groups.append((f,bounds))
        for row, source in enumerate(f.read(columns=['source'])['source'].to_pylist()):
            sources[source].append((shard,row))
    rng = random.Random(CFG['candidate_seed'])
    for name in sorted(sources):
        rng.shuffle(sources[name])
    picked = []
    order = 0
    size = CFG['draws_per_batch']
    while sources and len(picked) < size:
        cycle = sorted(sources)
        rng.shuffle(cycle)
        for name in cycle:
            key = sources[name].pop()
            if not sources[name]:
                del sources[name]
            if order >= batch * size:
                picked.append(key)
            order += 1
            if len(picked) == size:
                break
    if not picked:
        raise RuntimeError("Pinned source exhausted")
    locations = defaultdict(list)
    for idx,(s,i) in enumerate(picked):
        f,bounds = groups[s]
        g = int(np.searchsorted(bounds,i,side='right'))
        locations[s,g].append((idx, i-int(bounds[g-1]) if g else i))
    rows = [None]*len(picked)
    for (s,g),indices in locations.items():
        table = groups[s][0].read_row_group(g).take([j for _,j in indices])
        for (idx,_),record in zip(indices,table.to_pylist(),strict=True):
            row = picked[idx][1]
            rows[idx] = dict(id=f"numina15-{CFG['revision']}:train:{s}:{row}", shard=files[s].name,
                             row=row, question=record.pop('problem'), **record)
    return rows


def basic_reason(r):
    if r['question_type'] != 'math-word-problem':
        return 'question_type:'+str(r['question_type'])
    for k in ['problem_is_valid','solution_is_valid']:
        if r[k] != 'Yes':
            return k+':'+str(r[k])
    for k in ['source','question','solution','answer']:
        if not r[k] or r[k].strip().casefold() in {'','nan','notfound','proof'}:
            return 'missing_or_sentinel:'+k
    if len(set(OPTIONS.findall(r['question']))) >= 3 and all(re.search(r'(?:^|[\s$(])'+x+r'[.)：:]',r['question']) for x in 'ABC'):
        return 'explicit_choice_list'
    if IMAGE.search(r['question']):
        return 'referenced_image'
    a = r['answer'].strip()
    if MC_LABEL.fullmatch(a) and re.search(r'option|choice|which of the following',r['question'],re.I):
        return 'choice_key'
    if re.search(r'[①-⑳]|(?:\([a-c]\)|[1-3]\))\s*.*(?:\([b-d]\)|[2-4]\))',a):
        return 'ambiguous_or_indexed_key'
    if re.fullmatch(r'[A-Za-z]+(?:[ ,;-]+[A-Za-z]+)*',a) and len(a)>1:
        return 'text_only_key' if ' ' in a or len(a)>3 else None
    if re.search(r'\\text\{[^{}]*\s+[^{}]*\}',a) and not re.search(r'[0-9=<>]',a):
        return 'text_only_key'
    return None


def save(path,rows):
    data = ''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows)
    if path.exists():
        assert path.read_text()==data, f"Existing batch differs: {path}"
        return
    temp=path.with_suffix('.partial')
    temp.write_text(data)
    temp.replace(path)


def main(batch):
    previous = []
    for i in range(batch):
        previous.extend(read(M/f'candidates-{i:04}.jsonl'))
    prot = read(PROTECTED)
    assert len({r['id'] for r in prot}) == len(prot) == 950
    rows=draw(batch)
    tok=AutoTokenizer.from_pretrained(CFG['model'],local_files_only=True)
    spot_checks = json.loads((EXP/'results/spot_checks.json').read_text())
    excluded = {r['id']:r['note'] for r in spot_checks if r['disposition']=='exclude'}
    reasons={}
    audit={}
    eligible=[]
    for r in rows:
        rid=r['id']
        reasons[rid]='concrete_spot_check' if rid in excluded else basic_reason(r)
        if reasons[rid]:
            continue
        msgs=math_messages(r['question'])
        prefix=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
        p=tok.encode(prefix,add_special_tokens=False)
        full=tok.apply_chat_template(msgs+[dict(role='assistant',content=r['solution'])],tokenize=False)
        assert full.startswith(prefix)
        target=full[len(prefix):]
        assert target==r['solution']+tok.eos_token+'\n'
        whole=p+tok.encode(target,add_special_tokens=False)
        r.update(prompt_tokens=len(p),target_tokens=len(whole)-len(p))
        if len(p)>CFG['prompt_limit'] or len(whole)>CFG['sft_full_limit']:
            reasons[rid]='over_prompt_context' if len(p)>CFG['prompt_limit'] else 'over_sft_context'
            continue
        eligible.append(r)
    grades=evaluate_batch([dict(answer=r['answer']) for r in eligible])
    for r,v in zip(eligible,grades,strict=True):
        if v['grade']!='supported_gold':
            reasons[r['id']]=v['grade']
    candidate=[r for r in eligible if reasons[r['id']] is None]
    corpus=prot+previous+candidate
    texts=[normalized(r['question']) for r in corpus]
    matrix=TfidfVectorizer(analyzer='char',ngram_range=(3,4),lowercase=False,dtype=np.float32).fit_transform(texts)
    protected_end=len(prot); start=protected_end+len(previous)
    kept=list(range(protected_end,start)); seen={t:i for i,t in enumerate(texts[:start])}
    accepted=[]
    for idx in range(start,len(corpus)):
        r=corpus[idx]; rid=r['id']; query=matrix[idx]
        witness=seen.get(texts[idx])
        if witness is not None:
            reasons[rid]='duplicate_text';audit[rid]=dict(match=corpus[witness]['id'],cosine=1.)
            continue
        for name,indices,threshold in [('protected_near',range(protected_end),CFG['near_duplicate']['protected']),
                                       ('candidate_near',kept,CFG['near_duplicate']['within'])]:
            if len(indices)==0: continue
            scores=(matrix[indices]@query.T).toarray().ravel()
            pos=int(scores.argmax())
            if scores[pos]>=threshold:
                reasons[rid]=name;audit[rid]=dict(match=corpus[indices[pos]]['id'],cosine=float(scores[pos]))
                break
        if reasons[rid] is None:
            seen[texts[idx]]=idx;kept.append(idx);accepted.append(r)
    ledger=[dict(id=r['id'],source=r['source'],domain=r['problem_type'],shard=r['shard'],row=r['row'],
                 reason=reasons[r['id']] or 'eligible',prompt_tokens=r.get('prompt_tokens'),
                 target_tokens=r.get('target_tokens'),**audit.get(r['id'],{})) for r in rows]
    save(M/f'exclusions-{batch:04}.jsonl',ledger)
    save(M/f'candidates-{batch:04}.jsonl',accepted)
    print(json.dumps(dict(batch=batch,rows=len(rows),accepted=len(accepted),reasons=Counter(x['reason'] for x in ledger),
                          eligible_sources=Counter(r['source'] for r in accepted)),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('batch',type=int)
    main(parser.parse_args().batch)
