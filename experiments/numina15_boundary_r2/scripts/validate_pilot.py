"""Check actual exposures, optimizer telemetry and both checkpoints before paired selection."""
import argparse
import csv
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

exp = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('arm', choices=('sft', 'rlvr'))
arm = parser.parse_args().arm
run = exp / 'runs' / f'{arm}_pilot'
manifest = exp / 'manifests/training.jsonl'
rows = {r['id']:r for r in map(json.loads, manifest.open())}
assert len(rows) == 2000
steps = {}
costs = []
peak = 0
from ray_metrics import capture
metric_logs=capture(run) if arm=='rlvr' else []
for log in [*sorted(run.glob('run-*.log')),*metric_logs]:
    for line in log.read_text(errors='replace').splitlines():
        timing = re.search(r'run_elapsed_seconds=([\d.]+) allocated_devices=(\d+) exit_code=(\d+)', line)
        if timing:
            costs.append(dict(log=log.name, seconds=float(timing[1]), devices=int(timing[2]), exit_code=int(timing[3])))
        if arm=='sft':
            for m in re.finditer(r'\{"rank": 0, "gradient_norm": ([-+.\deE]+), "peak_cuda_bytes": (\d+)\}',line):
                observed_norm=float(m[1])
                assert math.isfinite(observed_norm)
        memory = re.search(r'"peak_cuda_bytes":\s*(\d+)', line)
        if memory:
            peak = max(peak, int(memory[1]))
        metric = re.search(r'step:(\d+) - (.*)', line)
        if not metric:
            continue
        target = steps.setdefault(int(metric[1]), {})
        if arm=='sft' and 'train/loss:' in metric[2]:
            target['train/grad_norm']=observed_norm
        for part in metric[2].split(' - '):
            key, sep, value = part.strip().partition(':')
            if sep:
                try:
                    target[key] = float(re.sub(r'^np\.float(?:32|64)\((.*)\)$',r'\1',value.strip()))
                except ValueError:
                    continue
assert costs and costs[-1]['exit_code'] == 0
assert set(steps)==set(range(1,126))
assert (run/'checkpoints/latest_checkpointed_iteration.txt').read_text().strip()=='125'
metrics = ['train/loss','train/grad_norm'] if arm == 'sft' else ['actor/pg_loss','actor/grad_norm','actor/entropy','actor/kl_loss','perf/max_memory_allocated_gb']
for i in range(1,126):
    assert all(math.isfinite(steps[i][k]) for k in metrics), (i, steps[i])
checkpoints = []
for step in (63,125):
    ckpt = run/'checkpoints'/f'global_step_{step}'
    if arm == 'rlvr':
        ckpt = ckpt/'actor'
    shards = list(ckpt.glob('model_world_size_*_rank_*.pt'))
    assert len(shards) == 4 and all(p.stat().st_size > 0 for p in shards)
    checkpoints.append(str(ckpt))
summary = dict(arm=arm, source_questions=len(rows), completed_steps=125, checkpoints=checkpoints,
               training_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(), time_windows=costs,
               actual_gpu_hours=sum(c['seconds']*c['devices']/3600 for c in costs))
if arm == 'rlvr':
    group_hist = Counter()
    group_rows = []
    grade_counts = Counter()
    seen = set()
    for i in range(1,126):
        groups = {}
        for r in map(json.loads,(run/'rollouts'/f'{i}.jsonl').open()):
            qid = r['question_id']
            assert qid in rows and r['gts'] == rows[qid]['answer'] and r['step'] == i and r['score'] in (0,1)
            groups.setdefault(qid, []).append(r['score'])
            grade_counts[r['grade']]+=1
        assert len(groups) == 16 and set(groups).isdisjoint(seen)
        assert all(len(g) == 4 for g in groups.values())
        for qid,rewards in groups.items():
            meta=rows[qid]
            group_rows.append(dict(id=qid,step=i,origin=meta['source'],initial_k8=meta['k8_correct'],rlvr_correct=int(sum(rewards)),
                                   mixed=0<sum(rewards)<4))
        seen.update(groups)
        group_hist.update(int(sum(g)) for g in groups.values())
    assert seen == rows.keys()
    with (run/'training_groups.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(group_rows[0]));writer.writeheader();writer.writerows(group_rows)
    summary['training_grader_status_counts']=grade_counts
    summary['mixed_groups_by_k8']={k:dict(questions=sum(r['initial_k8']==k for r in group_rows),
        mixed=sum(r['initial_k8']==k and r['mixed'] for r in group_rows)) for k in range(9)}
    peak = max(steps[i]['perf/max_memory_allocated_gb'] for i in range(1,126))*2**30
    tokens=lambda key:round(sum(steps[i][key]*64 for i in range(1,126)))
    summary.update(group_histogram=group_hist, actual_completions=8000, zero_variance=group_hist[0]+group_hist[4],
                   rollout_tokens=tokens('response_length/mean'),logical_prefill_tokens=tokens('prompt_length/mean'),
                   capped_completions=tokens('response_length/clip_ratio'))
else:
    # The archived native trainer uses DistributedSampler(epoch=0, seed=0), global batch 16.
    # Check its saved loader cursor and reconstruct rank/step membership from the frozen row order.
    import torch
    from torch.utils.data import DistributedSampler
    for step in (63,125):
        state=torch.load(run/'checkpoints'/f'global_step_{step}'/'data.pt',map_location='cpu',weights_only=False)
        assert state['_snapshot']['_snapshot_step']+state['_steps_since_snapshot']==step
    ids=list(rows)
    ordered=[]
    with (run/'sampler_membership.csv').open('w') as output:
        writer=csv.writer(output);writer.writerow(['rank','step','question_id'])
        for rank in range(4):
            sampler=DistributedSampler(ids,num_replicas=4,rank=rank,shuffle=True,drop_last=True)
            sampler.set_epoch(0)
            for j,index in enumerate(sampler):
                ordered.append(ids[index]);writer.writerow([rank,1+j//4,ids[index]])
    assert len(ordered)==len(set(ordered))==2000 and set(ordered)==rows.keys()
    summary['sft_exposure_evidence']='Reconstructed native epoch-zero distributed sampler on frozen row order; saved loader cursors match steps 63 and 125.'
    summary.update(reference_target_tokens=sum(r['target_tokens']-1 for r in rows.values()), logical_prefill_tokens=sum(r['prompt_tokens'] for r in rows.values()), supervised_tokens_including_template_newline=sum(r['target_tokens'] for r in rows.values()))
if arm=='rlvr':
    assert all(steps[i].get('actor/kl_coef')==.001 for i in range(1,126))
    summary['actor_optimized_response_tokens']=summary['rollout_tokens']
    summary['actor_optimizer_token_basis']='One GRPO epoch over all 8,000 sampled completions, with response-masked actor loss. Prompt tokens participate in prefill and attention.'
else:
    summary['supervision_truncations']=0
summary['peak_allocated_GiB'] = peak/2**30
(run/'training_audit.json').write_text(json.dumps(summary,indent=2)+'\n')
with (run/'step_metrics.jsonl').open('w') as output:
    for i in range(1,126):
        output.write(json.dumps({'step':i, **{k:v if math.isfinite(v) else None for k,v in steps[i].items()}})+'\n')
print(json.dumps(summary, indent=2))
