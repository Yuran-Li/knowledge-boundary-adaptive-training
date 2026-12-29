# Knowledge Boundary Adaptive Training

[30 分钟阅读路线](docs/READ_CODE_FIRST.md) · [科研代码导读与五法公式](docs/RESEARCH_CODE_GUIDE.md) · [源码审计](docs/RESEARCH_AUDIT.md) · [新方法与 RQ3](docs/integration/HOW_TO_ADD_NEW_METHOD.md) · [部署与回滚](docs/integration/VAST_DEPLOYMENT_GUIDE.md)

Lab 负责开发和归档，Vast 仅执行核验过的版本。clean 是审阅候选，main 尚未合并。完整包和可信摘要由 Lab 私下保存。首次部署可在该版本源码根执行以下命令。省略 --cpu-only 时只预览。

~~~bash
read -r -p "输入 full 绝对路径 > " FULL
read -r -p "输入独立提供的 SHA256SUMS 摘要 > " H
./kbatctl deploy --target kbat-new --bundle "$FULL" --root /workspace/k --sha256 "$H" --cpu-only
~~~

研究问题是，模型独立解题时表现不同，能否据此选择训练信号。当前固定版用 1,024 道题，每题在线生成 8 个回答。已判回答正负俱全时三个方法做相同的 GRPO，八答确定全错时，GRPO-only 跳过，M1 和 M1-F 分别做完整解 Reverse KL 和 Forward KL 蒸馏。Initial 只用于对照。

| 底座 | `--method` | Level 1 · 每模型 660 题 × 变长 K | Level 2 · 每模型 3,006 条目 × 8 |
|---|---|---|---|
| `qwen3-4b` | `initial` 仅外评，`m1`、`m1-f`、`grpo` | 四个封存模型可回放 | 四个封存模型可回放 |
| `gemma3-4b-it` | 同上 | 四个封存模型可回放 | 已有 L1 的 1,480 槽，另缺 22,568 槽 |

## Vast 断点与 Lab 自动增量备份

首次租机请使用与源码同一提交的独立 full 和随附 FIRST_RENT.md。普通 smoke 保持 fresh-only。新增 [1+1 断点短测](docs/integration/VERIFIED_BACKUP_RESUME.md#受限短测) 需要显式指定 `--split-resume`，只允许 Qwen 的 isdpo-kbat 从 Lab 核验副本接续。运行 `./kbatctl smoke --help` 查看参数。L40S 累计受限验收已验证 Lab 核验后回到同一节点新进程恢复。换机 GPU 恢复和每台新节点的实测仍待验。

新实验可在 train 上显式指定 `--export-root`、`--instance`、`--generation`。Lab 使用 `./kbatctl backup --help`，核验、隔离恢复、接管使用 `./kbatctl recover --help`。先按[部署与恢复手册](docs/integration/VERIFIED_BACKUP_RESUME.md)检查连接、空间、身份、存活状态和许可。训练端不保存 Lab 凭据。普通训练及 smoke 不自动启动备份。旧 adapter 和旧版已暂停两批的 I-SDPO 不具备新版跨机清单。部署身份的一次性回传不替代正式只读备份账号或长期服务验收。

## Research v2 · 统一 GRPO

四臂比较固定为 `grpo`、`m1`、`m1-f`、`isdpo-kbat`。四者的 Mixed 使用相同的 `kbat-grpo-v1`。旧命令 `isdpo` 始终指向仅中心化的 `isdpo-original-v1`，供独立复现。两版都从 B0 开始新实验，禁止跨臂加载训练状态。完整解仅供蒸馏教师使用。见 [方法对照](docs/integration/METHOD_COMPONENT_MATRIX.md)、[变更白名单](docs/integration/experiment_config_diff.md) 和 [目标端指令](docs/integration/STAGE1_CODEX_INSTRUCTIONS.md)。

## 双服务器研究整合分支

本私库的 `clean` 是双服务器开发候选分支，继承 `main` 和 `integration/unified-grpo-v2` 的完整历史。默认分支仍为 main。GitHub 只管理源码、配置、测试及必要文档（含聚合摘要）。软件环境、模型、私有数据、历史回执、断点和实验输出独立保存。请在干净的 clean checkout 使用顶层 `./kbatctl`。下文 `scripts/kbat.py` 保留三基线兼容能力。

|Qwen 入口|Mixed GRPO|八答全错|Teacher 与附加组件|
|---|---|---|---|
|`grpo`|KBAT|跳过|无蒸馏|
|`m1`|KBAT|Reverse KL OPSD|B0 完整解，cap 0.06|
|`m1-f`|KBAT|Forward KL OPSD|B0 完整解，cap 0.06|
|`isdpo-kbat`|KBAT|双向各半 SDPO|EMA 0.05、Top-128、IS 上限 2、熵权，无 cap|
|`isdpo`|原版，仅中心化|同上|同上，供原配方复现|

训练判分固定 Native-Minimal（Math-Verify 0.8.0），外评独立用 0.9.0。Router B/1 只看当前八答。正负俱全只取明确判分，其余含未决组、八答全对和持续评分故障跳过。跳过题不进活跃题分母。KBAT 配方使用样本标准差加 1e−6、负优势 dual-clip 3、裸题 B0 KL 0.001。原版没有这三项。两版 ratio clip 均为 [0.8,1.2]。一轮 64 批，每批 16 题 × 8 答，按实际更新推进调度。冻结版本拒绝任意改参。新臂只有 CPU 一致性证据，尚无新训练成绩。

### Lab 环境与验收

激活已核准的 Python 3.12 环境。按[私有数据说明](docs/data.md)准备含 data、models、runs、third_party 的完整 Lab 资产根。以下命令从仓库根目录运行。

**从 [研究者日常指南](docs/integration/DAILY_RESEARCH_GUIDE.md) 开始。** 另见 [v1 整合历史](docs/integration/PROJECT_INTEGRATION_REPORT.md)、[v1 验收历史](docs/integration/CPU_ACCEPTANCE.md)、[判分和 Router B](docs/integration/ROUTER_B_AUDIT.md)、[方法矩阵](docs/integration/METHOD_COMPONENT_MATRIX.md)、[跨机更新](docs/integration/DUAL_SERVER_WORKFLOW.md)、[部署](docs/integration/VAST_DEPLOYMENT_GUIDE.md)。

```bash
# 在本分支的仓库根目录，Lab 使用现有 Conda base
export KBAT_PYTHON="$(command -v python)"
read -r -p 'Lab 私有资产绝对路径 > ' KBAT_DATA_ROOT
export KBAT_DATA_ROOT="${KBAT_DATA_ROOT:?需要私有资产根}"
export CUDA_VISIBLE_DEVICES=''
./kbatctl methods
./kbatctl plan --config configs/research/example.json
./kbatctl config --method isdpo
./kbatctl config --method isdpo-kbat
./kbatctl plan --method isdpo-kbat
./kbatctl cpu --platform lab
./kbatctl train --model qwen3-4b --method m1-f
```

最后一条默认 dry-run。正式运行需要显式授权、独立八卡、固定代码和新实验 ID。五个入口均冻结 Native-Minimal 0.8.0 和 Router B/1。I-SDPO 是 Qwen 专用研究适配器，全错做 EMA 教师的双向 KL，混合组仅中心化。它需要离线 fresh 资源层，不能用 `scripts/kbat.py train --method isdpo`。Gemma 云端仍 BLOCKED，所有真机项目为 GPU_RUNTIME_PENDING。

|职责|文件|
|---|---|
|模型、LoRA、数据、训练和外评|`configs/kbat1024/{qwen3-4b,gemma3-4b-it,common,level1,level2}.json`、`data.lock.json`|
|方法与实验|`configs/kbat1024/{grpo,m1,m1-f}.json`、`configs/research/{isdpo,isdpo-kbat,methods,example}.json`|
|平台与完整性|`configs/research/{platforms,compatibility,native-b-v1}.json`、`configs/kbat1024/locks.json`|
|执行、索引与源快照|`research/control.py`、`research/records.py`、`research/source.py`、`portable/`|

### Vast 首次部署与 GPU smoke

目标为单机同型号八卡，支持 NVIDIA L40S 或 NVIDIA RTX 6000 Ada Generation（SM 8.9）。保持 0–3 训练、4–7 rollout。两种卡均需通过目标机实测，CPU_PASS 不提供 GPU 授权。驱动须满足 550.54.15 门槛，软件保持 CUDA 12.4。切换到双型号版本时，用匹配的新包恢复至空目录，不复用旧设备回执。设备规则可用 `python -IB tests/ada_admission.py` 在 `CUDA_VISIBLE_DEVICES=''` 下离线复验。

优先在 Lab 使用[新机部署命令](docs/integration/VAST_DEPLOYMENT_GUIDE.md)，执行到 CPU 验收与双段预览为止。下面是已单独完成预检和上传的手动部署路径，与一键命令二选一。

```bash
set -euo pipefail
D=/workspace/kbat-dist
T=/workspace/k
OUT=/workspace/s1-clean
read -r -p '可信 SHA256SUMS 摘要 > ' EXPECTED
(cd "$D" && printf '%s  SHA256SUMS\n' "$EXPECTED" | sha256sum -c - && sha256sum -c --quiet SHA256SUMS)
test "$(git rev-parse HEAD)" = "$(cat "$D/REVISION")"
bash research/restore.sh "$D" "$T"
export KBAT_PYTHON="$T/runtime/env/bin/python"
./kbatctl compat --platform vast --root "$T" --kit "$D/stage1"
./kbatctl cpu --platform vast --root "$T" --kit "$D/stage1"
./kbatctl smoke --platform vast --root "$T" --kit "$D/stage1" --store "$OUT"
```

恢复脚本先验收包内快照，随后 CPU 命令在当前 Git checkout 复验。最后一行只预览。**GPU_RUNTIME_PENDING**。仅在目标机另获独占八卡授权、已按[GPU 计划](docs/integration/STAGE1_CODEX_INSTRUCTIONS.md)完成预检后执行下一段。累计上限 1+1+2+2 批，不转正式训练。Gemma 云端冻结清单问题仍为 BLOCKED。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
./kbatctl smoke --platform vast --root "$T" --kit "$D/stage1" --store "$OUT" \
  --target-report /workspace/early.json --execute-smoke --confirm-exclusive-gpu
```

### 日常同步、开发与结果管理

仅 Lab 需要 GitHub 认证。首次可用 `git clone --branch clean --single-branch --no-tags https://github.com/Yuran-Li/knowledge-boundary-adaptive-training.git kbat-clean`。Vast 只接收核验后的快照。不得在活动实验源码中执行 git pull。人工批准后再将 clean 合入 main。后续方法从稳定 main 的独立 exp/ 工作树开发，见[开发约定](docs/DEVELOPMENT_WORKFLOW.md)。

用独立的 `--store` 管理运行，按 commit、配置摘要、方法与 run ID 区分实验。用 `./kbatctl list --store "$HOME/kbat-records"` 查询，见[结果管理](docs/integration/EXPERIMENT_MANAGEMENT.md)和[双机同步](docs/integration/DUAL_SERVER_WORKFLOW.md)。私有结果另行备份。禁止把原版状态恢复到新臂。

## 原 1024 兼容入口

在 Lab 继续使用上面已激活的环境和私有根，保留 `-IB`。以下命令需要完整 Lab 发布层，Qwen 云端精简包不含 Gemma 资产。

```bash
test -d "${KBAT_DATA_ROOT:?请先设置 Lab 私有根}/data"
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

## 从正式版本开发新方法

双平台新方法从核准的整合提交独立派生，见 [新方法指南](docs/integration/HOW_TO_ADD_NEW_METHOD.md)。精确复现工程起点时使用标签 `kbat-v2.0-cpu-verified`。命令帮助中的 `KBAT 1024 v1` 对应冻结基线标识 `kbat1024/v1`，数据版本仍为 `kbat_1024_three_strata/v1`。

1. 从 `m1`、`m1-f`、`grpo` 选择父基线，保存上面 `diff` 和 `train --plan` 的输出，明确唯一研究变量。
2. 按 [方法扩展说明](docs/baselines.md#新增方法时从哪里开始) 注册独立方法和差异配置。复用固定训练集、六个外评基准、训练循环和模型清单接口，保留三条基线的原配置与锁。
3. 补充 CPU 测试并运行一键回归。新实验使用独立的 `run_id` 和输出目录，评估直接读取训练导出的 `final/model.json`。CPU 验收范围见 [历史回归报告](docs/acceptance1024.md)。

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
