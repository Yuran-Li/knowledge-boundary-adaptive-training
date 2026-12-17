"""Read archived decisions; retain historical and paired Initial measurements separately."""
from collections import defaultdict
import json
from pathlib import Path
import pandas as pd
import numpy as np

OUT=Path(__file__).resolve().parent
EXP=OUT.parent
R=EXP.parents[1]/'results'
TRAIN=R/'feedback_form_reference_math_train_extension_v1/scope_v5'
ARCH={'Val':R/'section1_qwen_validation_v1','Test':R/'section1_omni_math_test_confirmation_v1'}
REGRADE=R/'recovery_matrix/regrade/math_verify_0.9.0_boxed_reference_v3'
MODELS=['Initial','SFT','RLVR']
def rows(p):
    with p.open() as f:
        yield from map(json.loads,f)

def independent():
    h=pd.read_csv(R/'section1_qwen_split_integration_v1/k32_questions.csv').set_index('problem_id')
    m=EXP/'evaluation'
    test=sorted((ARCH['Test']/'k32_v1/graded').glob('*.jsonl'))
    sources={'Historical':[REGRADE/'k32_train_val_samples.jsonl',*test],
             'Initial':[m/'Initial/initial_dev/grades.jsonl',*test],
             'SFT':[m/'sft/k32/grades.jsonl'],'RLVR':[m/'rlvr/k32/grades.jsonl'],
             'Fresh':[m/'Initial/fresh_zero/grades.jsonl']}
    match={}
    for name,paths in sources.items():
        data=defaultdict(dict)
        for p in paths:
            for r in rows(p):
                pid,j=r['problem_id'],r['sample_index']
                assert pid in h.index and j not in data[pid]
                value=r.get('new_is_correct',r.get('is_correct'))
                if r.get('grading_status') in {'ungradable_reference','reference_parse_failure','grading_error','prompt_too_long','sandbox_error'}:value=None
                data[pid][j]=value
                if name in MODELS:
                    sig=(r['seed'],r['prompt_sha256'],value is None)
                    if name=='Initial':match[pid,j]=sig
                    else:assert sig==match[pid,j]
        expected=h.index[h.stratum=='zero'] if name=='Fresh' else h.index
        assert set(data)==set(expected)
        for pid,g in data.items():
            assert set(g)==set(range(32))
            n=sum(v is None for v in g.values())
            assert n in [0,32]
            h.at[pid,name]=np.nan if n else sum(g.values())
    assert len(h)==800 and h.Historical.fillna(0).eq(h.correct).all()
    assert len(h.dropna(subset=MODELS))==708
    assert h.Initial.isna().equals(h.Historical.isna())
    h.to_csv(OUT/'independent_questions.csv')
    return h

def recovery(h):
    # One row per four-draw error block, condition and checkpoint.
    data={}; reviews={}; fixed=set(); partial_legacy=set()
    def add(m,p,e,c,flags):
        if p not in h.index or pd.isna(h.at[p,'Historical']):return
        assert len(flags)==4
        k=m,p,e,c
        v=tuple(flags)
        if k in data:assert data[k]==v,(k,data[k],v)
        data[k]=v
    def verdict(m,p,e,v,raw):
        k=m,p,e,v
        normalized=raw if raw in ['INCORRECT','CORRECT'] else 'UNPARSEABLE'
        if k in reviews:assert reviews[k]==normalized
        reviews[k]=normalized
    for split,archive in ARCH.items():
        for panel,file in [('zero','zero_formal_v1/error_level.jsonl'),('partial','partial_review_v1/error_replay.jsonl')]:
            for r in rows(archive/file):
                p,e=r['problem_id'],r['error_id']
                fixed.add((p,e))
                if panel=='zero':
                    for c in ['independent','C1','C2','revise0','revise1','S1','R1','S2','R2']:add('Initial',p,e,c,r[c])
                    for j in [0,1]:verdict('Initial',p,e,j,r[f'verdict{j}'])
                else:
                    add('Initial',p,e,'revise0',r['revision_correct'])
                    verdict('Initial',p,e,0,r['verdict'])
                    partial_legacy.add(e)
            for model in MODELS[1:]:
                gs=defaultdict(dict)
                for r in rows(EXP/'evaluation'/model.lower()/'panel'/split/panel/'summary.jsonl'):
                    p,e,c=r['problem_id'],r['error_id'],r['condition']
                    assert (p,e) in fixed
                    if c.startswith('review'):verdict(model,p,e,int(c[-1]),r['verdict'])
                    else:
                        assert r['rep'] not in gs[p,e,c]
                        gs[p,e,c][r['rep']]=r['is_correct']
                for (p,e,c),g in gs.items():
                    add(model,p,e,c,[v for _,v in sorted(g.items())])
                    if c=='independent' and min(g)==0:add(model,p,'first-four','C0',list(dict(sorted(g.items())).values()))
        # First four independent retries count once per question, for cross-split C0.
        labels={r['error_id']:r['rank'] for r in rows(archive/'zero_formal_v1/blind_labels.jsonl')}
        for r in rows(archive/'zero_formal_v1/error_level.jsonl'):
            if labels[r['error_id']]==0:add('Initial',r['problem_id'],'first-four','C0',r['independent'])
    for variant,folder in enumerate(['student_self_review_math_train_v1','student_self_review_math_train_diagnostic_v1']):
        for r in rows(R/folder/'response_metrics.jsonl'):
            if r['original_is_correct'] is not False:continue
            p,e=r['problem_id'],r['response_id']
            add('Initial',p,e,f'revise{variant}',r['revision_correct'])
            verdict('Initial',p,e,variant,r['verdict'])
    extra=R/'section1_multistudent_800_v1/qwen_partial'
    g=defaultdict(dict)
    for r in rows(extra/'revision_grades.jsonl'):g[r['response_id']][r['rep']]=r['is_correct']
    for r in rows(extra/'student/shard_0/outputs.jsonl'):
        if r['stage']=='review':
            p,e=r['problem_id'],r['response_id']
            add('Initial',p,e,'revise0',[g[e][j] for j in range(4)])
            verdict('Initial',p,e,0,r['verdict'])
    with (TRAIN/'section1_evidence_audit_v1/self_review_errors.csv').open() as f:
        import csv
        partial_legacy.update(r['error_id'] for r in csv.DictReader(f))
    for r in rows(TRAIN/'run_v1/error_results.jsonl'):
        for c,d in r['arms'].items():
            if c=='open_gpt_C4':continue
            c={'strategy_with_ref':'S1','relation_with_ref':'R1'}.get(c,c)
            add('Initial',r['problem_id'],r['error_id'],c,d['flags'])
    for r in rows(TRAIN/'s_r_repeatability_v1/error_level.jsonl'):
        for c,key in [('R1','old_R'),('S1','old_S'),('R2','new_R'),('S2','new_S')]:
            add('Initial',r['problem_id'],r['error_id'],c,r[key+'_flags'])
    for r in rows(R/'recovery_matrix/multi_error_k4_seed42_reference_v3/error_level.jsonl'):
        for c in ['C1','C2']:add('Initial',r['problem_id'],r['initial_trajectory_id'],c,r['arms'][c])
    g=defaultdict(dict)
    for r in rows(REGRADE/'guidance_vote_keys.jsonl'):
        if r['condition']=='C0' and r['problem_id'] in h.index:
            g[r['problem_id']][r['sample_index']]=r['is_correct']
    for p,dd in g.items():add('Initial',p,'first-four','C0',[dd[j] for j in range(4)])
    out=[]
    for (m,p,e,c),vs in data.items():
        out.append(dict(model=m,pid=p,split=h.at[p,'split'],region=h.at[p,'stratum'],eid=e,condition=c,
                        fixed=(p,e) in fixed,valid=sum(x is not None for x in vs),hits=sum(x is True for x in vs),
                        flags=''.join('?' if x is None else str(int(x)) for x in vs)))
    d=pd.DataFrame(out)
    v=pd.DataFrame([dict(model=m,pid=p,eid=e,variant=j,verdict=v,legacy_partial=e in partial_legacy)
                    for (m,p,e,j),v in reviews.items()])
    d.to_csv(OUT/'recovery_blocks.csv',index=False);v.to_csv(OUT/'review_verdicts.csv',index=False)
    return d,v

if __name__=='__main__':
    h=independent()
    recovery(h)
