"""Freeze exactly the requested questions, after checking each individual K8 draw."""
from collections import Counter, defaultdict, deque
import hashlib
import json
from pathlib import Path
import os
import random
import statistics

from k8 import CFG, EXP, ROOT, SEEDS, complete, digest, read

M = EXP/'manifests'


def immutable(path, data):
    if isinstance(data,str):
        data=data.encode()
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError(f"Existing frozen artifact differs: {path}")
        return
    tmp=path.with_name(f'.{path.name}.{os.getpid()}')
    with tmp.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    tmp.chmod(0o444)
    try:
        os.link(tmp,path)
    finally:
        tmp.unlink()


def lines(rows):
    return ''.join(json.dumps(r,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n' for r in rows)


def diverse(rows,rng):
    buckets=defaultdict(list)
    for r in rows:
        buckets[r['source'],r['problem_type']].append(r)
    for group in buckets.values():
        rng.shuffle(group)
    while buckets:
        keys=sorted(buckets);rng.shuffle(keys)
        for k in keys:
            yield buckets[k].pop()
            if not buckets[k]:
                del buckets[k]


def main():
    from math import comb
    from transformers import AutoTokenizer
    from prompt import math_messages
    tok=AutoTokenizer.from_pretrained(CFG['model'],local_files_only=True)
    implementation=json.loads((EXP/'configs/verifier_decision.json').read_text())['implementation']
    runs=EXP/'runs/k8'
    rng=random.Random(CFG['selection_seed'])
    hist=defaultdict(list);witnesses={};graded_ids=set();all_candidates=set()
    outcome=Counter(); finish=Counter(); joint=Counter(); stats=Counter(); incomplete=[]
    for batch in sorted(M.glob('candidates-*.jsonl')):
        candidates=read(batch);ids={r['id'] for r in candidates}
        assert len(ids)==len(candidates) and ids.isdisjoint(all_candidates)
        all_candidates.update(ids)
        run=runs/batch.stem.replace('candidates','batch')
        if not run.exists():continue
        specs={}
        for spec_path in sorted(run.glob('settings*.json')):
            spec=json.loads(spec_path.read_text())
            assert spec['sampling']==dict(temperature=0.7,top_p=0.8,top_k=20,max_tokens=4096,seed=42)
            assert spec['seeds']==CFG['seeds'] and spec['model']['path']==CFG['model'] and spec['model']['max_model_len']==5120
            assert all(spec['hashes'][str((EXP/name).relative_to(ROOT))]==h for name,h in implementation.items())
            specs[spec['signature']]=spec
            for path,value in spec['hashes'].items():
                current=ROOT/path
                archived=EXP/'source/code_snapshots'/value/current.name
                assert digest(current)==value or (archived.is_file() and digest(archived)==value), path
            assert spec['signature']==hashlib.sha256(json.dumps(spec['hashes'],sort_keys=True).encode()).hexdigest()
        assert sorted(run.glob('raw-*.jsonl'))==[p.with_name(p.name.replace('grades-','raw-')) for p in sorted(run.glob('grades-*.jsonl'))]
        for grades in sorted(run.glob('grades-*.jsonl')):
            raw=grades.with_name(grades.name.replace('grades-','raw-'))
            start=int(grades.stem.split('-')[1])
            from k8 import CHUNK
            chunk=candidates[start:start+CHUNK]
            spec=specs[read(grades)[0]['signature']]
            original=complete(raw,chunk,spec['signature'],False)
            scores=complete(grades,chunk,spec['signature'],True)
            stats['summed_batch_wall_seconds']+=original[0]['batch_wall_seconds']
            for a,b in zip(original,scores,strict=True):
                assert b.get('grading_execution_signature',b['signature']) in specs
                assert all(a[k]==b[k] for k in ['id','seed','signature','finish_reason','output_tokens','prompt_tokens'])
                stats['outputs']+=1;stats['output_tokens']+=a['output_tokens'];stats['prompt_tokens']+=a['prompt_tokens']
            file_receipt=dict(grade_file=str(grades.relative_to(EXP)),raw_file=str(raw.relative_to(EXP)),
                              grade_sha256=digest(grades),raw_sha256=digest(raw))
            for i,q in enumerate(chunk):
                rendered=tok.apply_chat_template(math_messages(q['question']),tokenize=False,add_generation_prompt=True)
                expected=hashlib.sha256(rendered.encode()).hexdigest()
                assert all(r['prompt_sha256']==expected for r in original[i*8:(i+1)*8])
                group=scores[i*8:(i+1)*8]
                assert q['id'] not in graded_ids
                for r in group:
                    outcome[r['grade']]+=1;finish[r['finish_reason']]+=1;joint[r['finish_reason']+' / '+r['grade']]+=1
                if any(r['score'] is None for r in group):
                    incomplete.append(dict(id=q['id'],ungraded_seeds=[r['seed'] for r in group if r['score'] is None],
                        grade_file=str(grades.relative_to(EXP))))
                    continue
                graded_ids.add(q['id'])
                k=int(sum(r['score'] for r in group))
                hist[k].append(dict(**q,k8_correct=k,k8_signature=spec['signature']))
                ids=tok.encode(rendered,add_special_tokens=False)
                assert len(ids)==q['prompt_tokens']
                witnesses[q['id']]=dict(**file_receipt,prompt_sha256=expected,
                    prompt_ids_sha256=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest())
    available={str(k):len(hist[k]) for k in range(9)}
    if min(len(hist[0]),len(hist[8]))<500 or sum(len(hist[k]) for k in range(1,8))<1000:
        raise SystemExit(f'Quotas outstanding. Measured histogram {available}')
    ordered={k:deque(diverse(hist[k],rng)) for k in range(9)}
    final=[ordered[0].popleft() for _ in range(500)]+[ordered[8].popleft() for _ in range(500)]
    while len(final)<2000:
        keys=list(range(1,8));rng.shuffle(keys)
        for k in keys:
            if ordered[k]:
                final.append(ordered[k].popleft())
            if len(final)==2000:break
    rng.shuffle(final)
    selected=Counter(r['k8_correct'] for r in final)
    assert len(set(r['id'] for r in final))==len(final)==2000
    assert selected[0]==selected[8]==500 and sum(selected[k] for k in range(1,8))==1000
    # A seeded common smoke subset emphasizes mixed draws without changing any cohort memberships.
    mixed=[r for r in final if 2<=r['k8_correct']<=6]
    mixed.extend(r for r in final if r['k8_correct'] in (1,7))
    smoke=[dict(id=r['id']) for r in mixed[:8]]
    artifacts={'training.jsonl':lines(final),'smoke_ids.jsonl':lines(smoke)}
    g=CFG['grpo_group']
    expected=sum(1-(comb(k,g)+comb(8-k,g))/comb(8,g) for k in (r['k8_correct'] for r in final))/len(final)
    audit=dict(dataset=CFG['dataset'],revision=CFG['revision'],split=CFG['split'],config=CFG['config'],
               artifacts={n:hashlib.sha256(v.encode()).hexdigest() for n,v in artifacts.items()},
               measured_histogram=available,selected_histogram={k:selected[k] for k in range(9)},
               eligible_candidates=len(all_candidates),measured=len(graded_ids),incomplete_k8_groups=incomplete,finish_reason=finish,
               grades=outcome,joint_outcomes=joint,sampling_costs=stats,
               source_counts=Counter(r['source'] for r in final),domain_counts=Counter(r['problem_type'] for r in final),
               target_length_tokens=dict(min=min(r['target_tokens'] for r in final),
               median=statistics.median(r['target_tokens'] for r in final),max=max(r['target_tokens'] for r in final)),
               expected_mixed_at_G4=expected,estimator='Average fraction of four-draw subsets of each observed K8 group with both rewards; retrospective and selection-conditioned.',
               selection_seed=CFG['selection_seed'],verifier_hash=digest(EXP/'scripts/verify_worker.py'),
               config_hashes={p.name:digest(p) for p in sorted((EXP/'configs').glob('*')) if p.is_file()})
    for filename,data in artifacts.items():
        immutable(M/filename,data)
    immutable(M/'audit.jsonl',lines([audit]))
    immutable(EXP/'results/selected_k8_provenance.jsonl',lines([dict(id=r['id'],**witnesses[r['id']]) for r in final]))
    import subprocess, sys
    result=subprocess.check_output([sys.executable,'-B',str(EXP/'scripts/validate_manifest.py')],text=True)
    immutable(EXP/'results/manifest_validation.json',result)
    print(json.dumps(audit,indent=2))


if __name__=='__main__':
    main()
