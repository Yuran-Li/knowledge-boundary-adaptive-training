#!/usr/bin/env bash
# Validate each formal checkpoint after its own arm has finished its audited epoch.
set -euo pipefail
arm=${1:?expected sft or rlvr}
[[ "$arm" == sft || "$arm" == rlvr ]]
device=${CUDA_VISIBLE_DEVICES:?allocated device required}
exp=$(cd "$(dirname "$0")/.." && pwd)
cd "$exp/../.."
run="$exp/runs/${arm}_pilot"
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 CUDA_VISIBLE_DEVICES="$device"
base=${KBAT_PYTHON}
cure=${KBAT_CURE_PYTHON}
flock -s "$run/supervisor.lock" true
test -s "$run/training_audit.json"
exec 7>"$run/exports.lock"; flock 7
record() { printf '\n%s %s\n' "$(date -Iseconds)" "$*" >> "$exp/POST_TRAINING_STATUS.md"; }
trap 'record "$arm checkpoint validation stopped with status $? at line $LINENO. Native training outputs remain available."' ERR
for step in 63 125; do
  src="$run/checkpoints/global_step_$step"
  if [[ "$arm" == rlvr ]]; then src="$src/actor"; fi
  dest="$run/merged_step_$step"
  view="$run/eval_step_$step"
  stamp=$(date -u +%Y%m%dT%H%M%SZ)
  if [[ ! -s "$dest/reload-passed.log" ]]; then
    record "Phase 1 checkpoint verification for $arm step $step, local supervisor $$ on GPU $device. Merge command: $cure -m verl.model_merger merge --backend fsdp --local_dir $src --target_dir $dest. Reload command: $cure $exp/scripts/checkpoint_probe.py --checkpoint $dest --device cuda."
    "$cure" -m verl.model_merger merge --backend fsdp --local_dir "$src" --target_dir "$dest" > "$run/merge-$step-$stamp.log" 2>&1
    "$cure" -u "$exp/scripts/checkpoint_probe.py" --checkpoint "$dest" --device cuda > "$dest/reload-$stamp.log" 2>&1
    cp "$dest/reload-$stamp.log" "$dest/reload-passed.log"
  fi
  if [[ ! -s "$view/validation.json" ]]; then
    "$base" "$exp/scripts/make_eval_view.py" "$dest" "$view"
    "$cure" -u "$exp/scripts/checkpoint_probe.py" --checkpoint "$view" --device cuda > "$view/reload-$stamp.log" 2>&1
    "$base" - "$dest/reload-passed.log" "$view/reload-$stamp.log" "$view/validation.json" <<'PY'
import hashlib,json,sys
from pathlib import Path
def get(p):
    return {r['id']:r for s in p.read_text().splitlines() if s.startswith('{"id"') for r in [json.loads(s)]}
p,q,out=map(Path,sys.argv[1:])
a,b=get(p),get(q)
assert a.keys()==b.keys() and len(a)==2
assert all(a[i]['prompt_hash']==b[i]['prompt_hash'] for i in a)
record=dict(validated_ids=sorted(a),identical_greedy_prefixes={i:a[i]['output_ids']==b[i]['output_ids'] for i in a},
            native_reload_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),canonical_reload_sha256=hashlib.sha256(q.read_bytes()).hexdigest())
assert all(record['identical_greedy_prefixes'].values()), record
out.write_text(json.dumps(record,indent=2)+'\n')
PY
    record "$arm step $step passed native and canonical checkpoint load, finite-logit validation and changed-weight checks. Evidence in $view/validation.json."
  fi
done
