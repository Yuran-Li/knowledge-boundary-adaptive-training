> 本页为历史协议说明。固定 1024 基线的使用方式见 [首页](../README.md) 与 [方法说明](baselines.md)。

# KBAT 研究命令速查

在仓库根目录使用 Bash。[README](../README.md) 给出全部参数、预算和从零准备步骤。研究配置用 [train/study.json](../configs/train/study.json) 和 [eval/study.json](../configs/eval/study.json)，命令行显式选项优先。

## CPU 计划

```bash
python -IB scripts/kbat.py --help
python -IB scripts/kbat.py versions
python -IB scripts/kbat.py plan --arm B1 --global-batch-size 16 --group-size 2 --epochs 3 --max-steps 51
python -IB scripts/kbat.py plan --arm B2 --learning-rate 3e-5 --epochs 1 --lr-scheduler linear --warmup-steps 5 --checkpoint-interval 10
python -IB scripts/kbat.py plan --config configs/train/study.json --train-gpus 2 --rollout-gpus 2
```

第一份训练计划为 51 步、816 题次、1,632 个回答。第二份为 50 步、400 题次、零在线回答。`plan` 不会创建训练目录。运行前检查 `budget`、`logical`、`hardware`，保存实验设计和对照。

## 训练与恢复

本机默认共用项目根目录下的 `runs/locks/`，其他环境可用 `KBAT_DEVICE_LOCKS` 指定共享锁目录。先确认已获分配的物理卡。下列命令中 `train`、`resume` 需要 GPU。B1 先列 4 张训练卡再列 4 张采样卡，B2 只列 4 张训练卡。保留 ID 以便定位产物，恢复时沿用同一 ID 和参数。

```bash
B1_ID="opsd-$(date -u +%Y%m%dT%H%M%S%NZ)"
B2_ID="sft-$(date -u +%Y%m%dT%H%M%S%NZ)"
CUDA_VISIBLE_DEVICES="${B1_GPUS:?指定8张卡}" python -IB scripts/kbat.py train --arm B1 --run "$B1_ID" --approved-gpu
CUDA_VISIBLE_DEVICES="${B2_GPUS:?指定4张卡}" python -IB scripts/kbat.py train --arm B2 --run "$B2_ID" --approved-gpu
```

仅当 B1 中断且未完成时执行。

```bash
CUDA_VISIBLE_DEVICES="${B1_GPUS:?指定8张卡}" python -IB scripts/kbat.py resume --arm B1 --run "${B1_ID:?使用原ID}" --approved-gpu
```

## 评估和比较

`MODEL` 和 `OTHER` 指向原始 `model.json`。ID 或报告目录变化不会清空答案。下列命令全在 CPU 上运行。

```bash
python -IB scripts/kbat.py eval --initial --benchmarks MATH500 --samples 1 --mode report
python -IB scripts/kbat.py eval --adapter models/formal400/B1 --config configs/eval/study.json --mode report
python -IB scripts/kbat.py eval --models "${MODEL:?清单}" --benchmarks Omni MATH500 --samples 2 --mode plan
python -IB scripts/kbat.py eval --models "$MODEL" "${OTHER:?第二份清单}" --benchmarks Omni MATH500 --samples 2 --mode report
```

**增量流程**见 [README 第 7 节](../README.md#7-evaluation)。单模型 `plan --run` → 核准缺口清单 → 同 ID 的 `--mode resume` 只生成批准且仍缺失的回答 → `--mode score` 补判 → `--mode report` 重算。最后两步使用新 ID 或省略 ID。保持模型、Benchmark、解码参数和缓存空间一致。报告看 `directory/report.md`，训练看 `runs/train/<ID>/training.jsonl`，复现先查两端的 `invocation-*.json`。
