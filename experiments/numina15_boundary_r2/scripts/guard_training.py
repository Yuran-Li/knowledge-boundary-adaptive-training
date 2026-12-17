"""Monitor the native pilot, preserve telemetry and stop that arm on an invalid observed update."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from ray_metrics import capture

E=Path(__file__).resolve().parents[1]
METRICS={'train/loss','actor/pg_loss','actor/grad_norm','actor/entropy','actor/kl_loss','critic/score/mean',
         'critic/score/std','response_length/mean','response_length/clip_ratio','perf/max_memory_allocated_gb'}


def main(arm):
    folder=E/'runs'/f'{arm}_pilot'
    folder.mkdir(parents=True,exist_ok=True)
    prior=set(folder.glob('run-*.log'));seen={};groups_seen=set()
    pid=subprocess.Popen(['bash','scripts/train.sh',arm,'pilot'],cwd=E,start_new_session=True)
    out=folder/f'telemetry-{pid.pid}.jsonl'
    def record(row):
        with out.open('a') as f:print(json.dumps({'time':datetime.now(timezone.utc).isoformat(),**row},allow_nan=False),file=f)
    def inspect():
        logs=sorted(set(folder.glob('run-*.log'))-prior)
        paths=list(logs)
        if arm=='rlvr' and logs:paths += [p for p in capture(folder) if any(l.stem in p.name for l in logs)]
        for path in paths:
            for line in path.read_text(errors='replace').splitlines():
                m=re.search(r'\bstep:(\d+) - (.+)',line)
                if not m:continue
                values={}
                for field in m[2].split(' - '):
                    key,_,raw=field.strip().partition(':')
                    if key not in METRICS:continue
                    try:v=float(re.sub(r'^np\.float(?:32|64)\((.*)\)$',r'\1',raw.strip()))
                    except ValueError:continue
                    if not math.isfinite(v):raise ArithmeticError(f'Step {m[1]} nonfinite {key} in {path}')
                    values[key]=v
                sig=(int(m[1]),tuple(sorted(values)))
                if values and seen.get(sig)!=values:record(dict(step=int(m[1]),metrics=values));seen[sig]=values
        for path in sorted((folder/'rollouts').glob('*.jsonl')):
            if path.stem in groups_seen:continue
            try:rows=[json.loads(l) for l in path.read_text().splitlines()]
            except json.JSONDecodeError:continue
            if len(rows)!=64:continue
            groups=defaultdict(list)
            for r in rows:
                if r['score'] not in (0,1) or r['grade'] not in ('correct','incorrect','unparseable') or r['score']!=int(r['grade']=='correct'):
                    raise ArithmeticError(f'Invalid stock reward at step {path.stem}, ID {r["question_id"]}')
                groups[r['question_id']].append(r['score'])
            if len(groups)!=16 or {len(v) for v in groups.values()}!={4}:raise ArithmeticError(f'Group mismatch at step {path.stem}')
            hist=Counter(int(sum(g)) for g in groups.values())
            record(dict(step=int(path.stem),reward_histogram=hist,mixed_groups=sum(hist[i] for i in (1,2,3)),
                        zero_variance=hist[0]+hist[4]));groups_seen.add(path.stem)
    try:
        while pid.poll() is None:
            inspect()
            try:pid.wait(timeout=30)
            except subprocess.TimeoutExpired:pass
        inspect()
        return pid.returncode
    except BaseException as exc:
        record(dict(held=str(exc)))
        if pid.poll() is None:
            # Signal only the native launcher session and its own descendant workers.
            import psutil
            children=psutil.Process(pid.pid).children(recursive=True)
            os.killpg(pid.pid,signal.SIGTERM)
            for child in children:
                try:child.terminate()
                except psutil.NoSuchProcess:pass
            psutil.wait_procs(children,timeout=30)
        raise


if __name__=='__main__':
    if sys.argv[1:] not in (['sft'],['rlvr']):raise ValueError('Expected one formal arm')
    sys.exit(main(sys.argv[1]))
