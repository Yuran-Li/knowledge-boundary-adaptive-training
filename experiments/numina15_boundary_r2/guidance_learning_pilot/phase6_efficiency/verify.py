"""Cross-check outputs against the archived cost tables. Never use a GPU."""
from pathlib import Path
import csv, math, re, struct
from collections import Counter
O=Path(__file__).resolve().parent
def rows(f):
    with (O/f).open(encoding='utf-8-sig') as st:return list(csv.DictReader(st))
def close(x,y,tol=.0001):
    assert abs(float(x)-float(y))<tol,(x,y)
b=rows('batch_latency.csv');r=rows('rank_workload.csv');ps=rows('pipeline_breakdown.csv')
s={x['phase']:x for x in rows('round_summary.csv')}
ref=rows('../phase5b_no_sft/compute_costs.csv')
assert len(b)==1750 and len(r)==7000 and len(set((x['phase'],x['batch'],x['rank']) for x in r))==7000
assert Counter(x['flag'] for x in b)=={'cold':4,'normal':1744,'restart_warmup':1,'recovery_only':1}
for q in b:
    if q['flag']!='recovery_only':
        close(sum(float(q[k]) for k in ['pre_marker_s','rollout_window_s','reward_tail_s','update_window_s']),q['tick_s'])
    close(q['train_tokens'],sum(int(q[k+'_tokens']) for k in ['RLVR','SFT','OPSD','RET']))
    assert int(q['simulated_dp8_capped_ranks'])<=8
    assert (int(q['simulated_dp8_capped_ranks'])>0)==(int(q['len_max'])==4096)
for phase in s:
    st=[x for x in ps if x['phase']==phase and x['stage'] in ['pre_marker_s','rollout_window_s','reward_tail_s','update_window_s','post_gap_s','process_residual']]
    close(sum(float(x['process_pct']) for x in st),100)
    z=[x for x in r if phase in ('ALL',x['phase'])]
    close(sum(int(x['gen_tokens']) for x in z),s[phase]['generated_tokens'])
    close(sum(int(x['train_tokens']) for x in z),s[phase]['train_tokens'])
for arm,ph in [('shared',['R1']),('A',['A2','A3']),('B',['B2','B3']),('C',['C2','C3'])]:
    close(sum(float(s[k]['gpu_h']) for k in ph),sum(float(x['gpu_hours']) for x in ref if x['tag']=='formal-'+arm))
shards=rows('evaluation_shards.csv')
assert len({(x['phase'],x['domain'],x['shard']) for x in shards})==len(shards)==938
for x in ref:
    if x['stage']=='evaluation':
        zs=[q for q in shards if q['phase']==x['tag']]
        close(sum(float(q['seconds']) for q in zs),x['seconds'],.001)
        close(sum(int(q['tokens']) for q in zs),x['tokens'])
        close(sum(int(q['responses']) for q in zs),x['responses'])
assert len(rows('optimization_candidates.csv'))==20
for f in O.rglob('*.py'):compile(f.read_text(),str(f),'exec')
md=(O/'TRAINING_EFFICIENCY_REPORT.md').read_text()
for fn in re.findall(r'\]\(([^)]+)\)',md):assert (O/fn).is_file(),fn
assert len(list((O/'figures').glob('*.png')))==6
for f in (O/'figures').glob('*.png'):
    assert min(struct.unpack('>II',f.read_bytes()[16:24]))>500
    assert f.with_suffix('.pdf').read_bytes().startswith(b'%PDF')
print('PASS: 1,750 batches / 7,000 rank shards / 938 evaluation shards / 7 rounds / 6 figure pairs / 20 candidates')
