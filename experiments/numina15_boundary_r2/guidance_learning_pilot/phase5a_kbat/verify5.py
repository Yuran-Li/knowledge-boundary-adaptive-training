"""Cross-check formal receipts, checkpoints, independent evaluation counts and the final report."""
import json
from collections import Counter

import numpy as np
import pandas as pd
import torch

from data5 import OUT, base, config, dump, manifest, read, region, seed
from evaluation5 import CHECKS, data, seeds


def verify():
    config_cap = config()['cap']
    roster = manifest()
    counts = Counter(region(row) for row in roster)
    assert counts == {'Zero':500, 'Mixed':1000, 'All-correct':500}
    seal = json.loads((OUT / 'freeze.json').read_text())
    for name in ('bank', 'encoded', 'order'):
        assert base.digest(OUT / 'cache' / (name + '.json')) == seal[name]
    assert base.digest(OUT / 'config.yaml') == seal['config']
    assert {r['id'] for r in read(OUT / 'retention_monitor_manifest.jsonl')} == {
        r['id'] for r in roster if region(r) == 'All-correct'}
    order = json.loads((OUT / 'cache/order.json').read_text())
    root = OUT / 'formal'
    shared_hash = base.digest(root / 'shared/round1.pt')
    fork_a, fork_b = [json.loads((root / arm / 'fork.json').read_text()) for arm in 'AB']
    assert fork_a == fork_b and fork_a['sha'] == shared_hash
    steps = pd.read_csv(OUT / 'training_step_metrics.csv')
    assert steps.groupby('arm').size().to_dict() == {'shared':250,'A':500,'B':500}
    assert steps.loc[steps.arm == 'shared','SFT'].sum() == 0
    assert np.isfinite(steps[['total_loss','grad_norm']]).all().all()
    grads = pd.read_csv(OUT / 'gradient_diagnostics.csv')
    assert set(grads.objective) == {'RLVR','OPSD','SFT','RET'}
    assert np.isfinite(grads.weighted_gradient_l2).all()
    trained = 0
    for arm, group in steps.groupby('arm'):
        for b in group.batch:
            rnd, within = divmod(int(b)-1,250)
            ids = order[rnd][8*within:8*within+8]
            folder = root / arm / 'batches' / f'{b:04d}'
            metrics = json.loads((folder / 'metrics.json').read_text())
            for rank in range(4):
                chunk = json.loads((folder / f'roll-{rank}.json').read_text())
                grades = json.loads((folder / f'grades-{rank}.json').read_text())
                assert chunk['sha'] == metrics['sha'] and chunk['ids'] == ids
                slots = range(rank,64,4)
                assert chunk['seeds'] == [seed(rnd,within,s) for s in slots]
                for s, completion, grade in zip(slots, chunk['responses'], grades, strict=True):
                    assert 0 < len(completion['token_ids']) <= config_cap
                    assert grade['score'] in (0,1)
                    assert grade['score'] == metrics['visits'][ids[s//8]]['rewards'][s%8]
                    trained += 1
    for arm, rnd in CHECKS.values():
        checkpoint = torch.load(root / arm / f'round{rnd}.pt', map_location='cpu', weights_only=False)
        state = checkpoint['state']
        assert state['progress'] == 250*rnd
        assert state['updates'] == steps.loc[(steps.arm==arm)&(steps.batch==250*rnd),'updates'].item()
        assert checkpoint['optimizer']['state'] and len(checkpoint['rng']) == 4
        assert checkpoint['order'] == order and checkpoint['manifest'] == seal['manifest']
        assert all(len(h)==rnd for h in state['history'].values()) and len(state['history'])==2000
        del checkpoint
    assert trained == 80000
    perf = pd.read_csv(OUT / 'independent_question_metrics.csv')
    assert set(perf.checkpoint.unique()) == {'Initial',*CHECKS}
    eval_count = {}
    for tag, g in perf.groupby('checkpoint'):
        rows = g[g.domain!='All Numina common K4']
        assert len(rows)==2100 and len(g)==4100 and not rows.id.duplicated().any()
        for dom, ds in rows.groupby('domain'):
            assert set(ds.id) == {r['id'] for r in data()[dom]}
            assert set(ds.k)=={len(seeds(dom))}
        eval_count[tag]=int(rows.k.sum())
        assert eval_count[tag] == 10800
    assert sum(eval_count.values())==64800
    assert len(list((OUT / 'figures').glob('*.pdf')))==len(list((OUT / 'figures').glob('*.png')))==8
    assert (OUT / 'PHASE5A_KBAT_PILOT_REPORT.md').stat().st_size>1000
    dump(OUT/'completion.json',dict(training_responses=trained, distinct_batches=len(steps),
        evaluation_responses=eval_count, shared_fork_sha256=shared_hash,
        report_sha256=base.digest(OUT/'PHASE5A_KBAT_PILOT_REPORT.md')))


if __name__=='__main__':
    verify()
