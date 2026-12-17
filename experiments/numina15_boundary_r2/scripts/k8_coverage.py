"""Summarize real completed K8 groups, finishes and estimated occupied GPU time."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import statistics

from k8 import CFG, EXP, SEEDS, read, digest


def distribution(values):
    if not values:return {}
    ranked=sorted(values)
    return dict(min=ranked[0],p50=statistics.median(ranked),p95=ranked[round(.95*(len(ranked)-1))],max=ranked[-1])


def calculate():
    hist=Counter()
    sources=defaultdict(Counter)
    domains=defaultdict(Counter)
    outcomes=Counter(); finishes=Counter(); joint=Counter(); sampled=set()
    tokens=Counter();incomplete=[]
    protected=read(EXP/'manifests/protected.jsonl')
    source_draws=Counter();reasons=Counter()
    selected_by_id={}
    for p in sorted((EXP/'manifests').glob('exclusions-*.jsonl')):
        for r in read(p):
            reasons[r['reason']]+=1;source_draws[r['source']]+=1
    for p in sorted((EXP/'manifests').glob('candidates-*.jsonl')):
        selected_by_id.update((r['id'],r) for r in read(p))
    for p in sorted((EXP/'runs/k8').glob('batch-*/grades-*.jsonl')):
        records=read(p)
        for r in records:
            outcomes[r['grade']]+=1;finishes[r['finish_reason']]+=1;joint[r['finish_reason']+' / '+r['grade']]+=1
            for k in ('prompt_tokens','output_tokens'):tokens[k]+=r[k]
        for i in range(0,len(records),8):
            group=records[i:i+8]
            ids={r['id'] for r in group}
            assert len(ids)==1 and {r['seed'] for r in group}==set(SEEDS)
            q=selected_by_id[group[0]['id']]
            assert q['id'] not in sampled
            if any(r['score'] is None for r in group):
                incomplete.append(q['id']);continue
            sampled.add(q['id']);k=sum(int(r['score']) for r in group)
            hist[k]+=1;sources[q['source']][k]+=1;domains[q['problem_type']][k]+=1
    spans=[]
    for p in sorted((EXP/'logs').glob('k8-*-gpu*.log')):
        m=re.fullmatch(r'k8-(\d+|queue)-(\d{8}T\d{6}Z)-gpu(\d+)\.log',p.name)
        if not m:continue
        t=datetime.strptime(m[2],'%Y%m%dT%H%M%SZ').replace(tzinfo=timezone.utc).timestamp()
        spans.append(dict(batch=m[1],gpu=int(m[3]),log=p.name,
                          observed_log_span_seconds=max(0,round(p.stat().st_mtime-t,2))))
    return dict(as_of=datetime.now(timezone.utc).isoformat(),source_draws=source_draws,total_draws=sum(source_draws.values()),
        ledger_dispositions=reasons,protected_counts=Counter(x['role'] for x in protected),eligible=len(selected_by_id),
        measured=len(sampled),incomplete_group_ids=incomplete,attempted=sum(outcomes.values()),graded_attempts=sum(outcomes.values())-outcomes['grading_failure'],k8_histogram={k:hist[k] for k in range(9)},
        strata=dict(zero=hist[0],mixed=sum(hist[k] for k in range(1,8)),all_correct=hist[8]),outcomes=outcomes,
        finish_reasons=finishes,joint_outcomes=joint,tokens=tokens,source_k8=sources,domain_k8=domains,
        observed_worker_log_gpu_hours=sum(s['observed_log_span_seconds'] for s in spans)/3600,worker_logs=spans,
        gpu_cost_definition='Each worker uses one GPU. Elapsed from launcher timestamp to last worker log modification, including model startup and grading, excluding any time after its last log entry.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--save',action='store_true');args=p.parse_args()
    data=calculate()
    if args.save:
        out=EXP/'results/k8_coverage.json'
        tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(out)
    print(json.dumps({k:data[k] for k in ('total_draws','eligible','measured','graded_attempts','k8_histogram','strata','finish_reasons','outcomes','tokens','observed_worker_log_gpu_hours')}))


if __name__=='__main__':main()
