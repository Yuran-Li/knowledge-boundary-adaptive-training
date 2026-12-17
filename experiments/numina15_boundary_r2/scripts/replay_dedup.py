"""Independently replay the declared per-batch lexical audit from original shard text."""
from collections import defaultdict, Counter
import json
import re
import unicodedata
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from k8 import EXP, CFG, read, digest


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC',text).casefold().replace('$','').split())


def from_source(rows):
    texts={}
    shards=defaultdict(list)
    for r in rows:shards[r['shard']].append(r)
    for shard,items in shards.items():
        f=pq.ParquetFile(EXP/'source'/shard)
        bounds=np.cumsum([f.metadata.row_group(i).num_rows for i in range(f.num_row_groups)])
        groups=defaultdict(list)
        for r in items:
            idx=r['row'];i=int(np.searchsorted(bounds,idx,side='right'));groups[i].append(r)
            assert r['id']==f"numina15-{CFG['revision']}:train:{int(shard.split('-')[1])}:{idx}"
        for i,collection in groups.items():
            column=f.read_row_group(i,columns=['problem'])['problem']
            for r in collection:texts[r['id']]=normalize(column[r['row']-(int(bounds[i-1]) if i else 0)].as_py())
    return texts


def main():
    m=EXP/'manifests';roster=read(m/'protected.jsonl')
    repo=EXP.parents[1];source_hash=json.loads((EXP/'logs/protected_sources.json').read_text())
    for name,h in source_hash.items():assert digest(repo/name)==h
    original=next(Path(p) for p in source_hash if p.endswith('/test.jsonl'))
    questions=[r['problem'] for r in read(original)]
    assert all(r['question']==questions[int(r['id'].split('-')[1])] for r in roster)
    assert Counter(r['role'] for r in roster)=={'router_train':400,'router_validation':100,'final_holdout':300,'existing_development':50,'confirmation':100}
    protected=[normalize(r['question']) for r in roster];pro_ids={r['id'] for r in roster}
    assert len(pro_ids)==len(roster)==950
    accepted={};out=[];reports=EXP/'results/dedup_replay';reports.mkdir(exist_ok=True)
    for batch in sorted(m.glob('candidates-*.jsonl')):
        ledger=m/batch.name.replace('candidates-','exclusions-');candidate=read(batch)
        ids=[r['id'] for r in candidate];assert len(set(ids))==len(ids) and set(ids).isdisjoint(accepted) and set(ids).isdisjoint(pro_ids)
        entry=reports/(batch.stem+'.json')
        config_key=dict(candidate_sha256=digest(batch),ledger_sha256=digest(ledger),protected_sha256=digest(m/'protected.jsonl'),
                        previous_ids_sha256=__import__('hashlib').sha256('\n'.join(accepted).encode()).hexdigest(),replay_sha256=digest(Path(__file__)))
        if entry.exists() and json.loads(entry.read_text())['input']==config_key:
            out.append(json.loads(entry.read_text()))
            accepted.update({r['id']:normalize(r['question']) for r in candidate});continue
        rows=[r for r in read(ledger) if r['reason'] in {'eligible','duplicate_text','protected_near','candidate_near'}]
        texts=from_source(rows);all_text=protected+list(accepted.values())+[texts[r['id']] for r in rows]
        n=len(protected);start=n+len(accepted)
        x=TfidfVectorizer(analyzer='char',ngram_range=(3,4),lowercase=False,dtype=np.float32).fit_transform(all_text)
        seen=set(all_text[:start]);kept=list(range(n,start));replayed=[];max_external=0.;max_internal=0.
        for base in range(0,len(rows),16):
            scores=(x@x[start+base:start+base+16].T).toarray()
            for j,r in enumerate(rows[base:base+16]):
                idx=start+base+j;t=all_text[idx]
                ext=float(scores[:n,j].max());intr=float(scores[kept,j].max()) if kept else 0.
                reason=('duplicate_text' if t in seen else 'protected_near' if ext>=CFG['near_duplicate']['protected']
                        else 'candidate_near' if intr>=CFG['near_duplicate']['within'] else 'eligible')
                assert reason==r['reason'],(r['id'],reason,r['reason'],ext,intr)
                if reason=='eligible':
                    replayed.append(r['id']);seen.add(t);kept.append(idx)
                    max_external=max(max_external,ext);max_internal=max(max_internal,intr)
        assert replayed==ids and all(normalize(r['question'])==texts[r['id']] for r in candidate)
        report=dict(batch=batch.stem,input=config_key,retained=len(ids),replayed_near_stage=len(rows),
                    max_retained_cosine_to_protected=max_external,max_retained_cosine_to_earlier_candidate=max_internal)
        entry.write_text(json.dumps(report,indent=2));out.append(report)
        accepted.update({r['id']:texts[r['id']] for r in candidate})
    final=m/'training.jsonl'
    summary=dict(protected_counts=Counter(r['role'] for r in roster),batches=out,total_eligible_rechecked=len(accepted),
                 final_manifest_sha256=digest(final) if final.exists() else None)
    if final.exists():
        train=read(final);assert len(train)==2000 and all(q['id'] in accepted and normalize(q['question'])==accepted[q['id']] for q in train)
        summary['final_rows_covered']=len(train)
    target=EXP/'results/dedup_replay.json';tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(summary,indent=2));tmp.replace(target)
    print('Replayed',len(accepted),'candidate admissions against 950 protected IDs and earlier retained questions.')


if __name__=='__main__':main()
