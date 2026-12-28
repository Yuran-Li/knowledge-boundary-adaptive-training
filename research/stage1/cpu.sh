#!/bin/bash
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void PYTHONDONTWRITEBYTECODE=1
cd -- "$(dirname -- "$0")"
[[ $# == 1 ]] || { echo 'usage: bash cpu.sh /absolute/restored/root'; exit 2; }
root=$1
[[ "$root" == /* && -d "$root" && "$(realpath -e "$root")" == "$root" ]]
[[ $(cat kit/MODE) == fresh && $(cat "$root/.stage0d") == fresh ]]
echo 'fc2d6e3e5c2a272d7e5d0450c05840550e5e996c169dc856c9a307924326d898  kit/SHA256SUMS' | sha256sum -c -
(cd portable && sha256sum --quiet -c PACKAGE.sha256)
exec 9>"$root/.s1-validation.lock"
flock -n 9
[[ ! -e "$root/.stage1-started" && ! -e "$root/.stage1-cpu.json" ]] || { echo 'Use a fresh deployment for a new validation' >&2; exit 3; }
log=$(mktemp "$root/logs/s1-cpu-XXXXXXXX")
bash kit/verify_cpu.sh "$root" 2>&1 | tee "$log"
grep -q '^CPU_JOINT_PASS ' "$log"
for m in grpo m1 m1-f isdpo; do
    case "$m" in grpo|m1) n=1;; *) n=2;; esac
    bash portable/kbatctl --root "$root" smoke --name "s1-$m" --method "$m" --max-batches "$n" --max-updates "$n" --max-generations "$((128*n+1))" > "$log-$m.json"
done
/usr/bin/python3 -IB - "$root" "$log" <<'PY'
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path('portable').resolve()))
import foundation as f
from derive import derive
t,log=map(Path,sys.argv[1:])
def named(prefix):
    p,=[Path(s.split(' ',1)[1]) for s in log.read_text().splitlines() if s.startswith(prefix+' ')]
    assert p.is_relative_to(t)
    return p
q=named('REPORT')/'portable.json'
c=named('CPU_REPORT')/'acceptance.json'
i=named('ISD_CPU_REPORT')/'acceptance.json'
b,a,u=map(f.load,(q,c,i))
assert b['status']=='PASS' and b['commit']==f.COMMIT and not any(b[k] for k in ('generated','trained','regraded'))
assert a['status']==u['status']=='CPU_PASS' and u['checks']['exact_science']['fields']==19 and u['checks']['offline_reference_tests']['historical_answers']==128
assert all(not v['generation_gaps'] and not v['scoring_gaps'] for v in b['evaluation'].values())
for m,n in [('grpo',1),('m1',1),('m1-f',2),('isdpo',2)]:
    d=f.load(str(log)+'-'+m+'.json')
    assert d['status']=='DRY_RUN' and not d['run'] and not d['request']['formal']
    assert d['request']['limits']==dict(batches=n,updates=n,generations=128*n+1)
code=derive(t/'repo/kbat/src/kbat/baseline/runtime.py')
assert 'opt.step()' in code and 'export(' not in code and 'phase=="continue"' in code
f.dump(t/'.stage1-cpu.json',dict(root=str(t),status='CPU_JOINT_PASS',gpu='GPU_RUNTIME_PENDING',completed=time.time(),
  deployment=f.sha(Path('kit/SHA256SUMS')),tools=f.sha(Path('portable/PACKAGE.sha256')),scope='fresh',
  receipts={str(p.relative_to(t)):f.sha(p) for p in (q,c,i,log,t/'runtime/.ready',t/'stage0c/isdpo/reference/inputs.lock')}))
print('STAGE1_CPU_PASS GPU_RUNTIME_PENDING',t/'.stage1-cpu.json')
PY
