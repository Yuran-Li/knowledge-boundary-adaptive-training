from data5 import *
import shutil,statistics,time
import torch
from routing import action
def main():
    obj=json.loads((OUT/'engineering/objectives.json').read_text())
    assert abs(obj['retention_initial'])<1e-6 and 0<=obj['after_update']<obj['perturbed']
    root=OUT/'engineering';common=root/'shared/round1.pt';sha=base.digest(common)
    ck=torch.load(common,map_location='cpu',weights_only=False);assert ck['state']['progress']==ck['state']['updates']==1
    assert ck['optimizer']['state'] and len(ck['rng'])==4 and len(ck['order'])==3
    assert all(h[0]['action']!='SFT' for h in ck['state']['history'].values());del ck
    metrics=[];raw_size=0
    for arm in ['shared','A','B']:
        folder=root/arm
        if arm!='shared':
            fork=json.loads((folder/'fork.json').read_text());assert fork['sha']==sha and fork['adapter']==json.loads((root/'A/fork.json').read_text())['adapter']
            ck=torch.load(folder/'round3.pt',map_location='cpu',weights_only=False);state=ck['state'];del ck
            assert state['progress']==3 and len(state['history'])==8
            for h in state['history'].values():
                assert len(h)==3
                for j,v in enumerate(h):assert (v['state'],v['action'])==action(v['rewards'],sum(w['action']=='OPSD' for w in h[:j]))
        for f in sorted(folder.glob('batches/*/metrics.json')):
            r=json.loads(f.read_text());metrics.append(r);ret=r['retention']
            assert len(r['visits'])==8 and all(len(v['rewards'])==8 for v in r['visits'].values())
            s=sum(v['action']=='SFT' for v in r['visits'].values())
            assert len(ret)==((s+1)//2 if arm=='B' and r['pool_size'] else 0)
            draws=[]
            for rf in f.parent.glob('roll-*.json'):
                b=json.loads(rf.read_text());assert b['sha']==r['sha'];draws.extend(b['seeds']);raw_size+=rf.stat().st_size
            assert len(set(draws))==64
    assert len(metrics)==5 and len({m['sha'] for m in metrics})>=3
    seconds=sum(m['seconds'] for m in metrics);tokens=sum(m['generated_tokens'] for m in metrics)
    costs=[json.loads(p.read_text()) for p in (OUT/'logs').glob('cost-engineering*.json') if json.loads(p.read_text())['returncode']==0]
    # B's second consecutive batch reuses a warm engine. A's deliberate checkpoint resume starts a new engine.
    warm=json.loads((root/'B/batches/0003/metrics.json').read_text())
    assert any(m['retention'] for m in metrics) and all(obj['gradient_norms'][k]>0 for k in ['SFT','RLVR','OPSD','RET'])
    assert not list((OUT/'formal').glob('*/batches/*/metrics.json'))
    seal=json.loads((OUT/'freeze.json').read_text())
    for name in ['encoded','bank','order']:assert base.digest(OUT/'cache'/f'{name}.json')==seal[name]
    seconds_batch=warm['seconds'];wall_hi=sum(r['seconds'] for r in costs)/5
    estimates=dict(measured_batches=5,measured_training_tokens=tokens,projected_batches=1250,projected_training_completions=80000,
        seconds_per_batch_warm_estimate=seconds_batch,seconds_per_batch_including_test_process_startup=wall_hi,
        warm_observed_batches=1,warm_generated_tokens=warm['generated_tokens'],aggregate_generated_tokens_per_second=tokens/seconds,training_wall_hours=1250*seconds_batch/3600,training_gpu_hours=1250*seconds_batch*8/3600,
        upper_training_wall_hours=1250*wall_hi/3600,upper_training_gpu_hours=1250*wall_hi*8/3600,
        model_state_gib=common.stat().st_size/2**30,estimated_storage_gib=(common.stat().st_size*35+raw_size*250)/2**30+20)
    prev=json.loads((P4/'experiment_config.yaml').read_text());import csv
    old=[r for r in csv.DictReader((ARCHIVE/'phase4b_boundary_dynamics/compute_costs.csv').open()) if r['stage']=='evaluation']
    eval_gh=sum(float(r['gpu_hours']) for r in old)/sum(float(r['responses']) for r in old)*54000
    estimates.update(independent_new_draws=54000,estimated_evaluation_gpu_hours=eval_gh,estimated_evaluation_wall_hours_at_8_gpus=eval_gh/8)
    assert shutil.disk_usage(OUT).free/2**30>estimates['estimated_storage_gib']
    estimates.update(integration_storage_bytes=raw_size,free_storage_gib=shutil.disk_usage(OUT).free/2**30)
    dump(root/'estimate.json',estimates)
    atomic(OUT/'gpu_smoke_test_report.md',f"""# GPU engineering validation

The isolated Qwen3-4B objective smoke produced forward retention KL {obj['retention_initial']:.8f} nats/token at initialization, {obj['perturbed']:.6f} after perturbation and {obj['after_update']:.6f} after an isolated negative-gradient step of length {obj['diagnostic_sgd_lr']}. This directional check used SGD. The separate joint smoke and formal runs use the protocol AdamW optimizer. An earlier retention-only AdamW smoke under a smaller perturbation overshot; this test does not establish that each formal AdamW update reduces retention loss. The four independently measured gradient norms were {obj['gradient_norms']}. Disabling the adapter restored the Initial probe logits exactly. Frozen parameter versions and gradients passed. The shared adapter survived serialization and reload.

Eight stratified engineering questions completed three real routing rounds at G8 with the 4,096-token ceiling. Both branches reused the same optimizer, RNG, histories, pool, schedule and adapter at the fork (SHA-256 {sha}). Arm A stopped at round 2 and reloaded for round 3. Five distinct batches generated {tokens:,} on-policy tokens and 320 responses. All eight per-question labels came from the stock grader. Worker receipts and the saved adapter hash matched for every batch. Peak trainer allocation was {max(max(m['peak_trainer_bytes'] for m in metrics),obj['peak_bytes'])/2**30:.2f} GiB.

The integration measured {tokens/seconds:.0f} generated tokens per second across the complete batch generation, grading and gradient path, averaging {seconds/5:.1f} s/batch across the five engineering batches including warm-up. The single warm batch took {seconds_batch:.1f} s. Extrapolating to 1,250 distinct formal batches across the shared round and the two continuations gives {estimates['training_gpu_hours']:.1f} GPU-hours or {estimates['training_wall_hours']:.1f} wall hours on eight GPUs. Including the engineering process start/exit overhead in every test batch gives a conservative {estimates['upper_training_wall_hours']:.1f} hours. The formal region mix, routing and response lengths may differ. The 54,000 new independent draws add approximately {eval_gh:.1f} GPU-hours based on archived Phase 4B generation receipts. Projected storage is approximately {estimates['estimated_storage_gib']:.1f} GiB, including checkpoints, trajectories and evaluation headroom. See engineering/estimate.json.
""")
    dump(root/'passed.json',dict(initial_sha=obj['initial_sha'],fork_sha=sha,config=base.digest(OUT/'config.yaml'),tests=21,real_batches=5,validated_at=time.time()))
    # Discard only the temporary engineering weights and optimizer states generated by this test.
    for p in root.rglob('*'):
        if p.is_file() and (p.suffix=='.pt' or p.name=='adapter_model.safetensors'):p.unlink()
if __name__=='__main__':main()
