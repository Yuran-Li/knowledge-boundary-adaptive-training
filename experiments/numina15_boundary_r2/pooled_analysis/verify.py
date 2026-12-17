"""Check raw generations, paired decisions, panel flags and frozen deliverables without rescoring."""
import hashlib
import json
import re
from collections import Counter,defaultdict
from pathlib import Path
import pandas as pd
from records import OUT,EXP,ARCH,MODELS,rows

def main():
    h=pd.read_csv(OUT/'independent_questions.csv',index_col='problem_id')
    test=ARCH['Test']/'k32_v1'
    seen_counts={}
    for name,folders in [('Initial',[EXP/'evaluation/Initial/initial_dev',test]),('Fresh',[EXP/'evaluation/Initial/fresh_zero']),
                         ('SFT',[EXP/'evaluation/sft/k32']),('RLVR',[EXP/'evaluation/rlvr/k32'])]:
        seen=set();score=Counter()
        for folder in folders:
            grades=sorted((test/'graded').glob('*.jsonl')) if folder==test else [folder/'grades.jsonl']
            ref={(r['problem_id'],r['sample_index']):(r['prompt_sha256'],r['seed'],r['output_sha256'],r['is_correct']) for p in grades for r in rows(p)}
            files=sorted((test/'raw').glob('*.jsonl')) if folder==test else sorted(folder.glob('[0-9]*.jsonl'))
            n=0
            for p in files:
                for r in rows(p):
                    k=r['problem_id'],r['sample_index'];sig=ref[k]
                    assert k not in seen and sig[:3]==(r['prompt_sha256'],r['seed'],hashlib.sha256(r['raw_generation'].encode()).hexdigest())
                    if folder!=test:assert r['is_correct']==sig[3]
                    seen.add(k);n+=1;score[k[0]]+=int(sig[3] is True)
            assert n==len(ref)
        assert len(seen)==(8352 if name=='Fresh' else 25600)
        assert all(score[p]==v for p,v in h[name].dropna().items())
        seen_counts[name]=len(seen)
    data=pd.read_csv(OUT/'recovery_blocks.csv',dtype={'flags':str})
    for split,base in ARCH.items():
        for m in MODELS:
            if m=='Initial':
                sources=[(base/'zero_formal_v1/grades.jsonl',False),(base/'partial_review_v1/revision_grades.jsonl',True)]
            else:sources=[(p,False) for p in (EXP/'evaluation'/m.lower()/'panel'/split).glob('*/shard_*.jsonl')]
            g=defaultdict(dict)
            for p,partial in sources:
                for r in rows(p):
                    c='revise0' if partial else r['condition']
                    if c.startswith('review'):continue
                    eid=r['response_id'] if partial else r['error_id']
                    k=eid,c
                    assert r['rep'] not in g[k]
                    g[k][r['rep']]=r['is_correct']
            sub=data[(data.split==split)&(data.model==m)&data.fixed]
            # Some legacy Initial controls outside the post-training battery also occur on these questions.
            lookup=sub.set_index(['eid','condition'])['flags']
            for k,draws in g.items():
                flags=''.join(str(int(v)) if v is not None else '?' for _,v in sorted(draws.items()))
                assert flags==lookup.at[k]
    for f in ['roster_state_transitions','state_transitions','independent_matrices']:
        d=pd.read_csv(OUT/(f+'.csv'))
        sums=d.groupby(['split','model','initial']).agg(total=('n','sum'),expected=('den','first'))
        assert sums.total.eq(sums.expected).all()
        assert all(x==(56 if f=='state_transitions' else 800) for x in d[d.split=='Pool'].groupby('model').n.sum())
    verdict=pd.read_csv(OUT/'verification.csv')
    ge=verdict.pivot(index=['split','region','variant','cohort','model','den'],columns='metric',values='num').reset_index()
    assert (ge.recognized+ge.accepted+ge.unparsed==ge.den).all() and (ge.gate<=ge.repaired).all()
    receipts=json.loads((EXP/'results/phase3_deliverables.json').read_text())['sha256']
    for p,digest in receipts.items():assert hashlib.sha256((EXP/p).read_bytes()).hexdigest()==digest
    links=0
    for p in [EXP/'POST_TRAINING_POOLED_ANALYSIS.md',OUT/'APPENDIX.md']:
        for ref in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            assert (p.parent/ref).exists(),ref
            links+=1
    print(dict(raw_independent_draws_verified=seen_counts,unchanged_phase3_hashes=len(receipts),links=links))
if __name__=='__main__':main()
