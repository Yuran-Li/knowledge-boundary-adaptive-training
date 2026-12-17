#!/usr/bin/env bash
# Supply only allocated physical devices. --config just resolves local Hydra options.
set -euo pipefail
arm=${1:?expected sft or rlvr}
stage=${2:-smoke}
mode=${3:-run}
[[ "$stage" == smoke || "$stage" == pilot ]]
if [[ "$stage" == smoke ]]; then
  steps=2; batch=4; frequency=1
else
  steps=125; batch=16; frequency=63
fi
[[ "$mode" == run || "$mode" == --config ]]
exp=$(cd "$(dirname "$0")/.." && pwd)
repo=$(cd "$exp/../.." && pwd)
cd "$repo"
envdir=${KBAT_CURE_ENV}
export PATH="$envdir/bin:$PATH" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 HYDRA_FULL_ERROR=1
model=${KBAT_MODEL}
if [[ "$mode" == --config ]]; then
  ngpu=4
  flags=(--cfg job --resolve)
else
  : "${CUDA_VISIBLE_DEVICES:?provide allocated GPU IDs}"
  : "${BOUNDARY_WALL_MINUTES:?provide authorized wall time in whole minutes}"
  [[ "$BOUNDARY_WALL_MINUTES" =~ ^[1-9][0-9]*$ ]]
  IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
  ngpu=${#devices[@]}
  [[ "$ngpu" == 2 || "$ngpu" == 4 ]]
  "$envdir/bin/python" -c 'import sys,torch; assert torch.cuda.is_available() and torch.cuda.device_count()==int(sys.argv[1]), "assigned devices unavailable"' "$ngpu"
  flags=()
fi
if [[ "$mode" == run ]]; then
  "$envdir/bin/python" "$exp/scripts/check_training_inputs.py" | cmp - "$exp/logs/input_hashes.json"
fi
if [[ "$mode" == run && "$stage" == pilot ]]; then
  [[ "$ngpu" == 4 ]]
  "$envdir/bin/python" -B "$exp/scripts/phase0_audit.py" --verify-gate
  "$envdir/bin/python" -c 'import hashlib,json,sys; from pathlib import Path; e=Path(sys.argv[1]); digest=hashlib.sha256((e/"manifests/training.jsonl").read_bytes()).hexdigest(); assert all(json.loads((e/"runs"/(a+"_smoke")/"gate.json").read_text())["training_hash"]==digest for a in ("sft","rlvr"))' "$exp"
fi
out="$exp/runs/${arm}_${stage}"
resume_options=()
if [[ "${NUMINA15_RESUME_TEST:-0}" == 1 ]]; then
  [[ "$stage" == smoke && "$mode" == run ]]
  export VERL_SFT_LOGGING_LEVEL=INFO
  resume_options=(trainer.resume_mode=resume_path "trainer.resume_from_path=$out/checkpoints/global_step_1")
  out="$exp/runs/${arm}_resume_smoke"
fi
shared=("trainer.n_gpus_per_node=$ngpu" "trainer.logger=[console]" trainer.total_epochs=1
        "trainer.total_training_steps=$steps" "trainer.save_freq=$frequency" trainer.test_freq=-1 "${resume_options[@]}"
        "trainer.default_local_dir=$out/checkpoints" "hydra.run.dir=$out/hydra" hydra.job.chdir=false)
if [[ "$arm" == sft ]]; then
  command=("$envdir/bin/python" "$exp/scripts/sft.py")
  if [[ "$mode" == run ]]; then
    command=("$envdir/bin/torchrun" --standalone "--nproc_per_node=$ngpu" "$exp/scripts/sft.py")
  fi
  args=("model.partial_pretrain=$model" model.strategy=fsdp model.fsdp_config.model_dtype=fp32
        model.enable_gradient_checkpointing=true "data.train_files=$exp/inputs/${stage}_sft.parquet"
        "data.val_files=$exp/inputs/smoke_sft.parquet" data.multiturn.enable=true data.max_length=2048
        data.truncation=error "data.train_batch_size=$batch" data.micro_batch_size_per_gpu=1
        optim.lr=2e-5 optim.warmup_steps_ratio=0 trainer.seed=42)
elif [[ "$arm" == rlvr ]]; then
  command=("$envdir/bin/python" -m verl.trainer.main_ppo)
  args=(algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false
        "data.train_files=$exp/inputs/${stage}_rlvr.parquet" "data.val_files=$exp/inputs/smoke_rlvr.parquet"
        "data.train_batch_size=$batch" data.max_prompt_length=1024 data.max_response_length=4096 +data.seed=42
        data.dataloader_num_workers=0 data.truncation=error "actor_rollout_ref.model.path=$model"
        actor_rollout_ref.model.use_remove_padding=true "actor_rollout_ref.actor.ppo_mini_batch_size=$batch"
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.optim.lr=1e-6
        actor_rollout_ref.actor.use_kl_loss=true actor_rollout_ref.actor.kl_loss_coef=0.001
        actor_rollout_ref.actor.kl_loss_type=low_var_kl actor_rollout_ref.actor.entropy_coeff=0
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=true actor_rollout_ref.ref.fsdp_config.param_offload=true
        actor_rollout_ref.actor.use_torch_compile=false actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
        actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.tensor_model_parallel_size=1
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.rollout.n=4
        actor_rollout_ref.rollout.temperature=0.7 actor_rollout_ref.rollout.top_p=0.8 actor_rollout_ref.rollout.top_k=20
        actor_rollout_ref.rollout.gpu_memory_utilization=0.45 actor_rollout_ref.rollout.enforce_eager=true
        actor_rollout_ref.rollout.max_model_len=5120 actor_rollout_ref.rollout.max_num_batched_tokens=5120
        reward_model.enable=false reward_model.reward_manager=batch "custom_reward_function.path=$exp/scripts/reward.py"
        +trainer.critique=false +trainer.refine=false +trainer.experience_replay=false +trainer.oversample_zeroreward=false
        trainer.val_before_train=false "trainer.rollout_data_dir=$out/rollouts"
        ray_kwargs.ray_init.num_cpus=12 "+ray_kwargs.ray_init.num_gpus=$ngpu" +ray_kwargs.ray_init.address=local)
else
  exit 2
fi
if [[ "$mode" == --config ]]; then
  exec "${command[@]}" "${shared[@]}" "${args[@]}" "${flags[@]}"
fi
mkdir -p "$out"
exec 9>"$out/launch.lock"
if [[ "$stage" == smoke ]]; then
  flock 9
  latest="$out/checkpoints/latest_checkpointed_iteration.txt"
  if [[ -s "$latest" && "$(<"$latest")" == 2 ]] && grep -Eq 'run_elapsed_seconds=.* exit_code=0' "$out"/run-*.log; then
    echo "The concurrent native smoke completed. Proceeding to the checkpoint validation."
    exit 0
  fi
else
  flock -n 9
fi
log="$out/run-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
{
  printf 'visible_devices=%s wall_minutes=%s pid=%s\n' "$CUDA_VISIBLE_DEVICES" "$BOUNDARY_WALL_MINUTES" "$$"
  printf '%q ' "${command[@]}" "${shared[@]}" "${args[@]}"
  printf '\n'
  /usr/bin/time -f "run_elapsed_seconds=%e allocated_devices=$ngpu exit_code=%x" timeout --kill-after=60s "${BOUNDARY_WALL_MINUTES}m" "${command[@]}" "${shared[@]}" "${args[@]}"
} 2>&1 | tee "$log"
