"""Bind an already approved manifest to archived observations without selecting or grading questions."""
from collections import Counter
from math import comb
import statistics
import hashlib
import json
from pathlib import Path
from transformers import AutoTokenizer
from k8 import CFG, EXP, SEEDS, digest, read
from prompt import math_messages

APPROVED = '401e52ccb32a250fe8f450505aa1cb8444fc99902cdfda9950ae642a0b802f4b'
archive = EXP.with_name('numina15_boundary')
proposal = archive / 'results/phase1_hold'
m = EXP / 'manifests'

def save(path, data):
    temp = path.with_suffix('.partial')
    temp.write_text(data)
    temp.replace(path)

def lines(records):
    return ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records)

def main():
    assert digest(m/'training.jsonl') == digest(proposal/'proposed_training.jsonl') == APPROVED
    rows = read(m/'training.jsonl')
    current = {r['id']:r for r in rows}
    original = {r['id']:r for r in read(archive/'manifests/training.jsonl')}
    changes = json.loads((proposal/'proposed_membership_changes.json').read_text())
    added, removed = current.keys()-original.keys(), original.keys()-current.keys()
    retained = current.keys() & original.keys()
    assert len(rows) == len(current) == 2000 and len(retained) == 1988
    assert len(added) == len(removed) == 12 and added == set(changes['added_ids']) and removed == set(changes['removed_ids'])
    assert all(current[k] == original[k] for k in retained)
    validated = json.loads((proposal/'proposed_input_validation.json').read_text())
    assert all(digest(EXP/'inputs'/p) == h for p,h in validated['native_file_sha256'].items())
    smoke = [r['id'] for r in rows if 2 <= r['k8_correct'] <= 6][:8]
    assert smoke == validated['smoke_ids']
    save(m/'smoke_ids.jsonl', lines([dict(id=q) for q in smoke]))
    tokenizer = AutoTokenizer.from_pretrained(CFG['model'],local_files_only=True)
    receipts = {}
    for grade in sorted((EXP/'runs/k8').glob('batch-*/grades-*.jsonl')):
        graded = read(grade)
        if not any(r['id'] in current for r in graded):continue
        raw = grade.with_name(grade.name.replace('grades-', 'raw-'))
        outputs = read(raw)
        assert len(outputs) == len(graded) and len(outputs)%8 == 0
        files = dict(raw_file=str(raw.relative_to(EXP)),grade_file=str(grade.relative_to(EXP)),
                     raw_sha256=digest(raw),grade_sha256=digest(grade))
        for i in range(0,len(graded),8):
            group = graded[i:i+8]
            key = group[0]['id']
            if key not in current:continue
            r = current[key]
            assert key not in receipts and sorted(x['seed'] for x in group) == sorted(SEEDS)
            assert all(x['id']==key and x['signature']==r['k8_signature'] and x['score'] in (0,1) for x in group)
            assert sum(x['score'] for x in group)==r['k8_correct']
            rendered=tokenizer.apply_chat_template(math_messages(r['question']),tokenize=False,add_generation_prompt=True)
            prompt_hash=hashlib.sha256(rendered.encode()).hexdigest()
            ids=tokenizer.encode(rendered,add_special_tokens=False)
            assert len(ids)==r['prompt_tokens']
            for x,y in zip(group,outputs[i:i+8],strict=True):
                assert y['prompt_sha256']==prompt_hash and all(x[k]==y[k] for k in ('seed','id','signature','finish_reason','output_tokens'))
            receipts[key]=dict(id=key,**files,prompt_sha256=prompt_hash,
                               prompt_ids_sha256=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest())
    assert receipts.keys()==current.keys()
    save(EXP/'results/selected_k8_provenance.jsonl', lines([receipts[k] for k in current]))
    h = Counter(r['k8_correct'] for r in rows)
    assert (h[0],sum(h[i] for i in range(1,8)),h[8])==(500,1000,500)
    audit=json.loads((archive/'manifests/audit.jsonl').read_text())
    sizes=[r['target_tokens'] for r in rows]
    audit.update(artifacts={p:digest(m/p) for p in ['training.jsonl','smoke_ids.jsonl']},
        selected_histogram=h,source_counts=Counter(r['source'] for r in rows),domain_counts=Counter(r['problem_type'] for r in rows),
        target_length_tokens=dict(min=min(sizes),median=statistics.median(sizes),max=max(sizes)),
        expected_mixed_at_G4=sum(n*(1-(comb(k,4)+comb(8-k,4))/comb(8,4)) for k,n in h.items())/len(rows),
        config_hashes={p.name:digest(p) for p in (EXP/'configs').glob('*')})
    save(m/'audit.jsonl',lines([audit]))
    result=dict(manifest_sha256=APPROVED,retained=len(retained),added=sorted(added),removed=sorted(removed),
                sample_receipts=len(receipts)*8,native_file_sha256=validated['native_file_sha256'],histogram=h)
    save(EXP/'results/revision_regression.json',json.dumps(result,indent=2)+'\n')
    print('Approved membership, all 16,000 K8 observations and four native inputs verified.')

if __name__=='__main__':main()
