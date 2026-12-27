# Knowledge Boundary Adaptive Training

研究问题是，模型独立解题时表现不同，能否据此选择训练信号。当前固定版用 1,024 道题，每题在线生成 8 个回答。已判回答正负俱全时三个方法做相同的 GRPO，八答确定全错时，GRPO-only 跳过，M1 和 M1-F 分别做完整解 Reverse KL 和 Forward KL 蒸馏。Initial 只用于对照。

| 底座 | `--method` | Level 1 · 每模型 660 题 × 变长 K | Level 2 · 每模型 3,006 条目 × 8 |
|---|---|---|---|
| `qwen3-4b` | `initial` 仅外评，`m1`、`m1-f`、`grpo` | 四个封存模型可回放 | 四个封存模型可回放 |
| `gemma3-4b-it` | 同上 | 四个封存模型可回放 | 已有 L1 的 1,480 槽，另缺 22,568 槽 |

本地交付在 `refactor/kbat-1024-baselines` 独立工作树。唯一命令入口是 `scripts/kbat.py`。本文所有命令均从下列目录执行。历史主线、400/512 实验及其控制器保持原状。

## 五分钟开始

在 brandon 上使用现有 Conda base，Python 3.12.9，保留 `-IB`。无需复制权重或设置 PYTHONPATH。私有安装默认由 Git 公共目录定位，也可显式指定其项目根目录。

```bash
cd /data/yuranli/LLM/2026.11/kbat-1024-baselines
export PATH=/data/yuranli/miniconda3/bin:"$PATH"
export KBAT_DATA_ROOT=/data/yuranli/LLM/2026.11/knowledge-boundary-adaptive-training
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -IB scripts/kbat.py --help
python -IB scripts/kbat.py data list
python -IB scripts/kbat.py models list
python -IB scripts/kbat.py diff --model qwen3-4b
python -IB scripts/kbat.py train --model qwen3-4b --method m1 --plan
```

查看全部训练计划和验证输入。`plan` 不申请设备、不加锁、不写任务。省略 `--run-id` 查看固定历史运行及已签收槽数。加上新的 ID 可以查看新任务的目录和未提交预算。历史回执不替代新策略的在线回答。

```bash
for model in qwen3-4b gemma3-4b-it; do
  for method in grpo m1 m1-f; do
    python -IB scripts/kbat.py train --model "$model" --method "$method" --plan
  done
done
python -IB scripts/kbat.py data verify --suite all
python -IB scripts/kbat.py train --model gemma3-4b-it --method grpo --cache-only
```

## 交接已有模型与比较成绩

按固定运行 ID 导出，`--out` 是清单文件。导出器校验真实权重和训练配置，清单用相对位置引用 adapter，移动文件后应重新导出。目录相同、身份相同可以重入。以下命令只读已有成绩。

```bash
run=qwen1024-phase2-native-minimal-b-g8-8k-level1-v1
refs=runs/integration/refs-1024-v1/qwen3-4b
for method in initial m1 m1-f grpo; do
  python -IB scripts/kbat.py export --model qwen3-4b --method "$method" --run-id "$run" --out "$refs/$method.json"
done
python -IB scripts/kbat.py eval --model-manifest "$refs/m1.json" --suite level1 --plan
python -IB scripts/kbat.py eval --model-manifest "$refs/"{initial,m1,m1-f,grpo}.json --suite level2 --cache-only --no-rescore
```

Gemma 的运行 ID 为 `gemma3-4b-it-1024-p1-native-minimal-b-g8-8k-level1-v1`。完整示例和分母见 [外评](docs/evaluation.md)。`summary` 用百分数表示成绩，`*_n` 是各指标有效题数，`*_total` 是正确抽数或覆盖题数。四个原封存模型一起传入时核对全部原表和 `pairs`。有缺口时先查 `models.*.missing`、`score_gaps`，不会把缺失当成零。

## 一键 CPU 回归

```bash
python -IB scripts/kbat.py verify --cpu
# 等价的仓库脚本
bash scripts/verify_train_eval.sh --cpu
```

运行一个即可。每次生成独立的 `runs/integration/1024-*/`，内含 `摘要.md`、`verification.json`、六份解析计划、八份真实清单、四份评估报告、导入和访问记录。会读取完整权重做 SHA-256 校验，耗时取决于私有盘。通过标识是 `CPU_PASS` 和 `GPU_RUNTIME=NOT_RUN`。缺证据或不一致会非零退出。此命令不运行模型、判卷或任何 GPU 预检。

## 将来的训练与外评

下列是**另获设备与计算授权后**的模板，本轮未执行。使用已分配的 8 张空闲卡，`ASSIGNED_GPUS` 是逗号分隔的物理卡号。先检查新 ID 的计划，再逐臂启动。同一底座的三臂用相同组名和不同方法目录，先完成 M1 便于复用首批。每个调用均可作为非交互进程独立运行。

```bash
model=qwen3-4b
name=replica-001
python -IB scripts/kbat.py train --model "$model" --method m1 --run-id "$name" --plan
export CUDA_VISIBLE_DEVICES="${ASSIGNED_GPUS:?需要已分配的八张卡}"
for method in m1 m1-f grpo; do
  python -IB scripts/kbat.py train --model "$model" --method "$method" --run-id "$name" --execute --approved-gpu || break
done
```

改用 Gemma 时选择 `model=gemma3-4b-it`。检查进度用 `--status`。中断时在原命令中以 `--resume` 替换 `--execute`，保留 ID、方法和授权。未完成的派发声明须先核账。完成后可将 `runs/train/1024/$model/$name/m1/final/model.json` 原样交给评估器。

```bash
manifest="runs/train/1024/$model/$name/m1/final/model.json"
python -IB scripts/kbat.py eval --model-manifest "$manifest" --suite level1 --plan
python -IB scripts/kbat.py eval --model-manifest "$manifest" --suite level1 --execute --approved-gpu
python -IB scripts/kbat.py eval --model-manifest "$manifest" --suite level2 --execute --approved-gpu
```

## 研究者索引

- [固定数据与恢复](docs/data.md) · [方法、批次、扩展与源码](docs/baselines.md) · [外评与缓存](docs/evaluation.md) · [验收摘要](docs/acceptance1024.md)
- [配置目录](configs/kbat1024) 中 `common.json`、两份底座配置、三份方法配置和两份评估配置为唯一参数来源。`diff` 查看差异，`train --plan` 查看字段来源、实际分块、波次、指纹和预算。冻结 ID 拒绝临时超参覆盖。
- [生产实现](src/kbat/baseline) 复用 [模型交接](src/kbat/handoff.py)、[设备锁](src/kbat/devices.py)、[外评调度、缓存及统计](src/kbat/evaluation)。[合成与历史回归](tests/regression1024.py)。
- [历史 v1.1 使用说明](README-v1.1.md) · [400 训练](docs/training.md) · [研究进度和 512 实验](docs/experiments.md) · [实验协议](docs/experiment_protocol.md) · [历史环境](docs/environment.md)。旧 CLI 可通过 `python -IB scripts/kbat.py legacy --help` 查看。512 仅保留封存运行的复核路径。历史命令须使用对应版本和私有资源。
